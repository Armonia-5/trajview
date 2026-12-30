"""Abstract reader interface and format-dispatch factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from types import TracebackType

from .models import Frame, TrajectoryInfo


class TrajectoryReader(ABC):
    """Abstract base class for random-access trajectory readers."""

    def __enter__(self) -> TrajectoryReader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def __len__(self) -> int:
        return self.info().n_frames

    def _normalize_index(self, index: int, n_frames: int) -> int:
        """Resolve negative Python-style indices and enforce bounds."""
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"Frame index must be an integer, got {type(index).__name__}")
        resolved = index + n_frames if index < 0 else index
        if resolved < 0 or resolved >= n_frames:
            raise IndexError(
                f"Frame index {index} out of range for trajectory with {n_frames} frame(s)"
            )
        return resolved

    @abstractmethod
    def info(self) -> TrajectoryInfo:
        """Return trajectory metadata collected during indexing."""

    @abstractmethod
    def get_frame(self, index: int) -> Frame:
        """Read and return the requested frame (0-based, negative indices allowed)."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying file handle."""


def open_trajectory(path: str | Path) -> TrajectoryReader:
    """Open a trajectory file, detecting its format from the filename extension."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in {".lammpstrj", ".dump"}:
        from .lammps import LammpsTrajectoryReader

        return LammpsTrajectoryReader(file_path)
    if suffix == ".xyz":
        from .xyz import XyzTrajectoryReader

        return XyzTrajectoryReader(file_path)
    if suffix == ".pdb":
        from .pdb import PdbTrajectoryReader

        return PdbTrajectoryReader(file_path)

    raise ValueError(
        f"Unsupported trajectory format {suffix!r} for {file_path.name}. "
        "Supported extensions: .lammpstrj, .dump, .xyz, .pdb"
    )
