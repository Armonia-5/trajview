"""Lazy byte-offset parser for multi-frame XYZ trajectories."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .base import TrajectoryReader
from .models import Frame, TrajectoryInfo

_BUFFER_SIZE = 1024 * 1024


class XyzTrajectoryReader(TrajectoryReader):
    """Random-access reader for standard multi-frame XYZ trajectory files."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"Trajectory file not found: {self._path}")
        self._file = self._path.open("rb", buffering=_BUFFER_SIZE)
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
        n_atoms_first = 0
        f = self._file
        f.seek(0)

        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                n_atoms = int(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid XYZ atom count at byte offset {pos}: {stripped!r}"
                ) from exc
            if n_atoms < 0:
                raise ValueError(
                    f"Negative XYZ atom count ({n_atoms}) at byte offset {pos}"
                )

            if not offsets:
                n_atoms_first = n_atoms
            offsets.append(pos)

            # Skip comment line
            comment_line = f.readline()
            if not comment_line:
                raise ValueError(
                    f"Unexpected EOF reading XYZ comment line for frame {len(offsets) - 1}"
                )
            # Skip n_atoms coordinate lines
            for atom_idx in range(n_atoms):
                atom_line = f.readline()
                if not atom_line:
                    raise ValueError(
                        f"Unexpected EOF in XYZ frame {len(offsets) - 1} "
                        f"at atom {atom_idx}/{n_atoms}"
                    )

        self._offsets = np.asarray(offsets, dtype=np.int64)
        elapsed = time.perf_counter() - t0
        self._info = TrajectoryInfo(
            path=str(self._path),
            format="xyz",
            n_frames=int(len(self._offsets)),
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
        self._file.seek(int(self._offsets[idx]))

        count_line = self._file.readline()
        if not count_line:
            raise ValueError(f"Unexpected EOF reading atom count for XYZ frame {idx}")
        n_atoms = int(count_line.strip())

        comment_bytes = self._file.readline()
        comment = comment_bytes.decode("utf-8", errors="replace").rstrip("\r\n")

        positions = np.empty((n_atoms, 3), dtype=np.float32)
        species: list[str] = []
        spec_cache: dict[bytes, str] = {}

        for atom_idx in range(n_atoms):
            line = self._file.readline()
            if not line:
                raise ValueError(
                    f"Unexpected EOF reading XYZ frame {idx} at atom {atom_idx}/{n_atoms}"
                )
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(
                    f"Invalid XYZ line in frame {idx} at atom {atom_idx}: "
                    f"expected at least 4 columns, got {len(parts)}"
                )
            tok = parts[0]
            label = spec_cache.get(tok)
            if label is None:
                label = tok.decode("utf-8", errors="replace")
                spec_cache[tok] = label
            species.append(label)
            positions[atom_idx, 0] = float(parts[1])
            positions[atom_idx, 1] = float(parts[2])
            positions[atom_idx, 2] = float(parts[3])

        return Frame(
            index=idx,
            timestep=None,
            positions=positions,
            species=species,
            atom_ids=None,
            box_matrix=None,
            box_origin=None,
            metadata={"comment": comment},
        )

    def close(self) -> None:
        if not self._closed:
            self._file.close()
            self._closed = True
