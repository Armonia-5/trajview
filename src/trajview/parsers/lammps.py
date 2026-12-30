"""Lazy byte-offset parser for LAMMPS dump (.lammpstrj / .dump) trajectories."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import TrajectoryReader
from .models import Frame, TrajectoryInfo

_START_MARKER = b"ITEM: TIMESTEP"
_NL_MARKER = b"\nITEM: TIMESTEP"
_MARKER_TERMINATORS = frozenset((9, 10, 13, 32))  # \t, \n, \r, space
_DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024

_COORD_PRIORITY: tuple[tuple[tuple[str, str, str], bool, bool], ...] = (
    (("x", "y", "z"), False, False),
    (("xu", "yu", "zu"), False, True),
    (("xs", "ys", "zs"), True, False),
    (("xsu", "ysu", "zsu"), True, True),
)


def _is_marker_terminated(buf: bytes, end_idx: int, is_eof: bool) -> bool:
    if end_idx < len(buf):
        return buf[end_idx] in _MARKER_TERMINATORS
    return is_eof


class LammpsTrajectoryReader(TrajectoryReader):
    """Random-access reader for LAMMPS dump files using binary byte-offset indexing."""

    def __init__(self, path: str | Path, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> None:
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {self._path}")
        self._chunk_size = max(chunk_size, len(_NL_MARKER) + 1)
        self._file = self._path.open("rb")
        self._closed = False
        self._file_size = os.fstat(self._file.fileno()).st_size
        self._offsets: np.ndarray
        self._info: TrajectoryInfo
        try:
            self._build_index()
        except Exception:
            self.close()
            raise

    def _build_index(self) -> None:
        t0 = time.perf_counter()
        offsets: list[int] = []
        pattern = _NL_MARKER
        pat_len = len(pattern)
        start_len = len(_START_MARKER)
        tail = b""
        file_pos = 0
        first_chunk = True

        self._file.seek(0)
        while True:
            chunk = self._file.read(self._chunk_size)
            is_eof = len(chunk) == 0
            if is_eof:
                if tail and first_chunk is False:
                    # Check if the very end of the file held an unterminated marker
                    search_from = 0
                    while True:
                        idx = tail.find(pattern, search_from)
                        if idx == -1:
                            break
                        end_idx = idx + pat_len
                        if end_idx == len(tail):
                            offsets.append((file_pos - len(tail)) + idx + 1)
                        search_from = idx + 1
                break

            buf = tail + chunk
            buf_offset = file_pos - len(tail)
            buf_len = len(buf)

            if first_chunk:
                if buf.startswith(_START_MARKER) and _is_marker_terminated(
                    buf, start_len, is_eof=False
                ):
                    offsets.append(0)
                first_chunk = False

            search_from = 0
            while True:
                idx = buf.find(pattern, search_from)
                if idx == -1:
                    break
                end_idx = idx + pat_len
                if end_idx < buf_len:
                    if buf[end_idx] in _MARKER_TERMINATORS:
                        offsets.append(buf_offset + idx + 1)
                search_from = idx + 1

            tail = buf[-pat_len:] if buf_len >= pat_len else buf
            file_pos += len(chunk)

        self._offsets = np.asarray(offsets, dtype=np.int64)
        n_atoms_first = self._read_first_frame_n_atoms() if len(self._offsets) > 0 else 0
        elapsed = time.perf_counter() - t0
        self._info = TrajectoryInfo(
            path=str(self._path),
            format="lammpstrj",
            n_frames=int(len(self._offsets)),
            n_atoms_first_frame=n_atoms_first,
            file_size_bytes=self._file_size,
            index_time_sec=elapsed,
        )

    def _read_first_frame_n_atoms(self) -> int:
        end_offset = int(self._offsets[1]) if len(self._offsets) > 1 else self._file_size
        self._file.seek(int(self._offsets[0]))
        while self._file.tell() < end_offset:
            line = self._file.readline()
            if not line:
                break
            if line.startswith(b"ITEM: NUMBER OF ATOMS"):
                count_line = self._file.readline()
                if not count_line:
                    raise ValueError("Truncated LAMMPS header: missing atom count")
                return int(count_line.strip())
        return 0

    def info(self) -> TrajectoryInfo:
        return self._info

    def get_frame(self, index: int) -> Frame:
        if self._closed:
            raise ValueError("Cannot read from a closed TrajectoryReader")
        idx = self._normalize_index(index, self._info.n_frames)
        start = int(self._offsets[idx])
        end = int(self._offsets[idx + 1]) if idx + 1 < self._info.n_frames else self._file_size

        self._file.seek(start)
        raw = self._file.read(end - start)
        lines = raw.splitlines()

        timestep: int | None = None
        n_atoms: int | None = None
        box_origin_64: np.ndarray | None = None
        box_matrix_64: np.ndarray | None = None
        triclinic = False
        box_bounds_flags: list[str] = []

        columns: list[str] = []
        coord_cols: tuple[str, str, str] | None = None
        is_scaled = False
        is_unwrapped = False
        sorted_by_id = False

        positions_64: np.ndarray | None = None
        species: list[str] = []
        atom_ids: np.ndarray | None = None

        i = 0
        n_lines = len(lines)
        while i < n_lines:
            line = lines[i]
            if not line.startswith(b"ITEM: "):
                i += 1
                continue

            header = line[6:].decode("ascii", errors="replace").strip()
            if header == "TIMESTEP" or header.startswith("TIMESTEP "):
                i += 1
                if i >= n_lines:
                    raise ValueError(f"Truncated LAMMPS frame {idx}: missing timestep value")
                timestep = int(lines[i].strip())
                i += 1
            elif header == "NUMBER OF ATOMS" or header.startswith("NUMBER OF ATOMS "):
                i += 1
                if i >= n_lines:
                    raise ValueError(f"Truncated LAMMPS frame {idx}: missing number of atoms")
                n_atoms = int(lines[i].strip())
                i += 1
            elif header == "BOX BOUNDS" or header.startswith("BOX BOUNDS "):
                tokens = header.split()[2:]
                has_tilt_header = (
                    len(tokens) >= 3 and tokens[0] == "xy" and tokens[1] == "xz" and tokens[2] == "yz"
                )
                box_bounds_flags = tokens[3:] if has_tilt_header else tokens
                if i + 3 >= n_lines:
                    raise ValueError(f"Truncated LAMMPS frame {idx}: incomplete BOX BOUNDS")
                b0 = [float(tok) for tok in lines[i + 1].split()]
                b1 = [float(tok) for tok in lines[i + 2].split()]
                b2 = [float(tok) for tok in lines[i + 3].split()]
                i += 4

                is_triclinic = has_tilt_header or (len(b0) >= 3 and len(b1) >= 3 and len(b2) >= 3)
                triclinic = is_triclinic
                if is_triclinic:
                    xlo_b, xhi_b, xy = b0[0], b0[1], b0[2]
                    ylo_b, yhi_b, xz = b1[0], b1[1], b1[2]
                    zlo_b, zhi_b, yz = b2[0], b2[1], b2[2]
                    xlo = xlo_b - min(0.0, xy, xz, xy + xz)
                    xhi = xhi_b - max(0.0, xy, xz, xy + xz)
                    ylo = ylo_b - min(0.0, yz)
                    yhi = yhi_b - max(0.0, yz)
                    zlo = zlo_b
                    zhi = zhi_b
                    box_origin_64 = np.array([xlo, ylo, zlo], dtype=np.float64)
                    box_matrix_64 = np.array(
                        [
                            [xhi - xlo, 0.0, 0.0],
                            [xy, yhi - ylo, 0.0],
                            [xz, yz, zhi - zlo],
                        ],
                        dtype=np.float64,
                    )
                else:
                    xlo, xhi = b0[0], b0[1]
                    ylo, yhi = b1[0], b1[1]
                    zlo, zhi = b2[0], b2[1]
                    box_origin_64 = np.array([xlo, ylo, zlo], dtype=np.float64)
                    box_matrix_64 = np.array(
                        [
                            [xhi - xlo, 0.0, 0.0],
                            [0.0, yhi - ylo, 0.0],
                            [0.0, 0.0, zhi - zlo],
                        ],
                        dtype=np.float64,
                    )
            elif header.startswith("ATOMS ") or header == "ATOMS":
                columns = header.split()[1:]
                col_index = {name: pos for pos, name in enumerate(columns)}

                for candidate, scaled_flag, unwrapped_flag in _COORD_PRIORITY:
                    if all(c in col_index for c in candidate):
                        coord_cols = candidate
                        is_scaled = scaled_flag
                        is_unwrapped = unwrapped_flag
                        break

                if coord_cols is None:
                    raise ValueError(
                        f"LAMMPS frame {idx} has no supported coordinate columns in {columns}"
                    )

                cx, cy, cz = col_index[coord_cols[0]], col_index[coord_cols[1]], col_index[coord_cols[2]]
                spec_col: int | None = None
                if "element" in col_index:
                    spec_col = col_index["element"]
                elif "type" in col_index:
                    spec_col = col_index["type"]
                id_col = col_index.get("id")

                i += 1
                atom_lines: list[bytes] = []
                if n_atoms is not None:
                    taken = 0
                    while i < n_lines and taken < n_atoms:
                        raw_line = lines[i]
                        if raw_line.startswith(b"ITEM: "):
                            break
                        if raw_line.strip():
                            atom_lines.append(raw_line)
                            taken += 1
                        i += 1
                    if taken != n_atoms:
                        raise ValueError(
                            f"LAMMPS frame {idx}: expected {n_atoms} atom lines, found {taken}"
                        )
                else:
                    while i < n_lines and not lines[i].startswith(b"ITEM: "):
                        raw_line = lines[i]
                        if raw_line.strip():
                            atom_lines.append(raw_line)
                        i += 1
                    n_atoms = len(atom_lines)

                count = len(atom_lines)
                positions_64 = np.empty((count, 3), dtype=np.float64)
                species = []
                if id_col is not None:
                    atom_ids = np.empty(count, dtype=np.int32)
                spec_cache: dict[bytes, str] = {}
                max_needed = max(cx, cy, cz, spec_col if spec_col is not None else -1, id_col if id_col is not None else -1)

                for row_idx, atom_line in enumerate(atom_lines):
                    parts = atom_line.split()
                    if len(parts) <= max_needed:
                        raise ValueError(
                            f"LAMMPS frame {idx} atom row {row_idx} has {len(parts)} columns, "
                            f"expected at least {max_needed + 1}"
                        )
                    positions_64[row_idx, 0] = float(parts[cx])
                    positions_64[row_idx, 1] = float(parts[cy])
                    positions_64[row_idx, 2] = float(parts[cz])
                    if spec_col is not None:
                        tok = parts[spec_col]
                        label = spec_cache.get(tok)
                        if label is None:
                            label = tok.decode("utf-8", errors="replace")
                            spec_cache[tok] = label
                        species.append(label)
                    else:
                        species.append("X")
                    if id_col is not None and atom_ids is not None:
                        atom_ids[row_idx] = int(parts[id_col])

                if is_scaled:
                    if box_origin_64 is None or box_matrix_64 is None:
                        raise ValueError(
                            f"LAMMPS frame {idx} uses scaled coordinates {coord_cols} "
                            "without BOX BOUNDS"
                        )
                    positions_64 = box_origin_64 + positions_64 @ box_matrix_64

                if atom_ids is not None:
                    sorted_by_id = True
                    if count > 1 and not bool(np.all(atom_ids[:-1] <= atom_ids[1:])):
                        order = np.argsort(atom_ids, kind="mergesort")
                        atom_ids = atom_ids[order]
                        positions_64 = positions_64[order]
                        species = [species[int(k)] for k in order]
            else:
                # Gracefully skip unknown/optional ITEM blocks (e.g., ITEM: TIME)
                i += 1
                while i < n_lines and not lines[i].startswith(b"ITEM: "):
                    i += 1

        if positions_64 is None:
            if n_atoms == 0:
                positions_64 = np.empty((0, 3), dtype=np.float64)
            else:
                raise ValueError(f"LAMMPS frame {idx} is missing an ITEM: ATOMS section")

        metadata: dict[str, Any] = {
            "columns": columns,
            "coord_columns": list(coord_cols) if coord_cols is not None else [],
            "scaled": is_scaled,
            "unwrapped": is_unwrapped,
            "triclinic": triclinic,
            "box_bounds_flags": box_bounds_flags,
            "sorted_by_id": sorted_by_id,
        }

        return Frame(
            index=idx,
            timestep=timestep,
            positions=positions_64.astype(np.float32, copy=False),
            species=species,
            atom_ids=atom_ids,
            box_matrix=box_matrix_64.astype(np.float32) if box_matrix_64 is not None else None,
            box_origin=box_origin_64.astype(np.float32) if box_origin_64 is not None else None,
            metadata=metadata,
        )

    def close(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True
