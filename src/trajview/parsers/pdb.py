"""Lazy byte-offset parser for single-frame and multi-MODEL PDB files."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .base import TrajectoryReader
from .models import Frame, TrajectoryInfo

_BUFFER_SIZE = 1024 * 1024
_RECORD_TERMINATORS = frozenset((9, 10, 13, 32))  # \t, \n, \r, space
_DIGIT_TRANS = str.maketrans("", "", "0123456789 \t")


def _is_model_record(line: bytes) -> bool:
    return line.startswith(b"MODEL") and (len(line) == 5 or line[5] in _RECORD_TERMINATORS)


def _is_endmdl_record(line: bytes) -> bool:
    return line.startswith(b"ENDMDL") and (len(line) == 6 or line[6] in _RECORD_TERMINATORS)


def _is_atom_record(line: bytes) -> bool:
    return line.startswith(b"ATOM  ") or line.startswith(b"HETATM")


def _parse_cryst1(line: str) -> tuple[np.ndarray, np.ndarray] | None:
    """Parse PDB CRYST1 fixed-column record into (box_matrix, box_origin)."""
    if len(line) < 54:
        return None
    try:
        a = float(line[6:15])
        b = float(line[15:24])
        c = float(line[24:33])
        alpha = float(line[33:40])
        beta = float(line[40:47])
        gamma = float(line[47:54])
    except ValueError:
        return None

    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        return None

    alpha_r = math.radians(alpha)
    beta_r = math.radians(beta)
    gamma_r = math.radians(gamma)

    cos_a = math.cos(alpha_r)
    cos_b = math.cos(beta_r)
    cos_g = math.cos(gamma_r)
    sin_g = math.sin(gamma_r)

    if abs(cos_a) < 1e-12:
        cos_a = 0.0
    if abs(cos_b) < 1e-12:
        cos_b = 0.0
    if abs(cos_g) < 1e-12:
        cos_g = 0.0

    if abs(sin_g) < 1e-12:
        return None

    vec_a = (a, 0.0, 0.0)
    vec_b = (b * cos_g, b * sin_g, 0.0)
    c_x = c * cos_b
    c_y = c * (cos_a - cos_b * cos_g) / sin_g
    c_z_sq = c * c - c_x * c_x - c_y * c_y
    if c_z_sq <= 0.0:
        return None
    c_z = math.sqrt(c_z_sq)
    vec_c = (c_x, c_y, c_z)

    box_matrix = np.array([vec_a, vec_b, vec_c], dtype=np.float32)
    box_origin = np.zeros(3, dtype=np.float32)
    return box_matrix, box_origin


def _extract_species(line: str) -> str:
    element = line[76:78].strip() if len(line) >= 77 else ""
    if element:
        return element
    atom_name = line[12:16] if len(line) >= 13 else ""
    cleaned = atom_name.translate(_DIGIT_TRANS)
    if cleaned:
        return cleaned
    return atom_name.strip() or "X"


class PdbTrajectoryReader(TrajectoryReader):
    """Random-access reader for single-frame and multi-MODEL PDB files."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {self._path}")
        self._file = self._path.open("rb", buffering=_BUFFER_SIZE)
        self._closed = False
        self._file_size = os.fstat(self._file.fileno()).st_size
        self._frame_starts: np.ndarray
        self._frame_ends: np.ndarray
        self._frame_cryst1_offsets: np.ndarray
        self._info: TrajectoryInfo
        try:
            self._build_index()
        except Exception:
            self.close()
            raise

    def _build_index(self) -> None:
        t0 = time.perf_counter()
        starts: list[int] = []
        ends: list[int] = []
        cryst1_offsets: list[int] = []

        saw_model = False
        in_model = False
        current_start = 0
        current_cryst1 = -1
        last_external_cryst1 = -1
        single_frame_atom_count = 0
        first_model_atom_count = 0

        f = self._file
        f.seek(0)
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break

            if _is_model_record(line):
                if in_model:
                    starts.append(current_start)
                    ends.append(pos)
                    cryst1_offsets.append(current_cryst1)
                saw_model = True
                in_model = True
                current_start = pos
                current_cryst1 = last_external_cryst1
            elif _is_endmdl_record(line):
                if in_model:
                    starts.append(current_start)
                    ends.append(f.tell())
                    cryst1_offsets.append(current_cryst1)
                    in_model = False
            elif line.startswith(b"CRYST1") and not in_model:
                last_external_cryst1 = pos
            elif _is_atom_record(line):
                if in_model:
                    if len(starts) == 0:
                        first_model_atom_count += 1
                else:
                    single_frame_atom_count += 1

        if in_model:
            starts.append(current_start)
            ends.append(self._file_size)
            cryst1_offsets.append(current_cryst1)

        if saw_model:
            n_atoms_first = first_model_atom_count
        elif single_frame_atom_count > 0:
            starts.append(0)
            ends.append(self._file_size)
            cryst1_offsets.append(-1)
            n_atoms_first = single_frame_atom_count
        else:
            n_atoms_first = 0

        self._frame_starts = np.asarray(starts, dtype=np.int64)
        self._frame_ends = np.asarray(ends, dtype=np.int64)
        self._frame_cryst1_offsets = np.asarray(cryst1_offsets, dtype=np.int64)

        elapsed = time.perf_counter() - t0
        self._info = TrajectoryInfo(
            path=str(self._path),
            format="pdb",
            n_frames=int(len(self._frame_starts)),
            n_atoms_first_frame=n_atoms_first,
            file_size_bytes=self._file_size,
            index_time_sec=elapsed,
        )

    def info(self) -> TrajectoryInfo:
        return self._info

    def get_frame(self, index: int) -> Frame:
        if self._closed:
            raise ValueError("Cannot read from a closed TrajectoryReader")
        idx = self._normalize_index(index, self._info.n_frames)
        start = int(self._frame_starts[idx])
        end = int(self._frame_ends[idx])

        self._file.seek(start)
        raw = self._file.read(end - start)

        coords: list[tuple[float, float, float]] = []
        species: list[str] = []
        ids: list[int] = []
        has_valid_ids = True
        model_number: int | None = None
        box_result: tuple[np.ndarray, np.ndarray] | None = None

        for raw_line in raw.splitlines():
            if _is_model_record(raw_line):
                parts = raw_line.split()
                if len(parts) >= 2:
                    try:
                        model_number = int(parts[1])
                    except ValueError:
                        model_number = None
            elif raw_line.startswith(b"CRYST1"):
                box_result = _parse_cryst1(raw_line.decode("ascii", errors="replace"))
            elif _is_atom_record(raw_line):
                line = raw_line.decode("ascii", errors="replace")
                if len(line) < 54:
                    raise ValueError(f"Truncated PDB atom line in frame {idx}: {line!r}")
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                coords.append((x, y, z))
                species.append(_extract_species(line))
                if has_valid_ids:
                    serial_str = line[6:11].strip()
                    try:
                        ids.append(int(serial_str))
                    except ValueError:
                        has_valid_ids = False

        if box_result is None:
            ext_offset = int(self._frame_cryst1_offsets[idx])
            if ext_offset >= 0:
                self._file.seek(ext_offset)
                cryst_line = self._file.readline()
                if cryst_line.startswith(b"CRYST1"):
                    box_result = _parse_cryst1(cryst_line.decode("ascii", errors="replace"))

        positions = (
            np.asarray(coords, dtype=np.float32)
            if coords
            else np.empty((0, 3), dtype=np.float32)
        )
        atom_ids = (
            np.asarray(ids, dtype=np.int32)
            if (has_valid_ids and len(ids) == len(coords))
            else None
        )
        box_matrix, box_origin = box_result if box_result is not None else (None, None)

        metadata: dict[str, Any] = {}
        if model_number is not None:
            metadata["model_number"] = model_number

        return Frame(
            index=idx,
            timestep=None,
            positions=positions,
            species=species,
            atom_ids=atom_ids,
            box_matrix=box_matrix,
            box_origin=box_origin,
            metadata=metadata,
        )

    def close(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True
