"""Common data models for lazy molecular trajectory readers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

TrajectoryFormat = Literal["lammpstrj", "xyz", "pdb"]


@dataclass
class TrajectoryInfo:
    """Summary metadata gathered during lazy indexing of a trajectory file."""

    path: str
    format: TrajectoryFormat
    n_frames: int
    n_atoms_first_frame: int
    file_size_bytes: int
    index_time_sec: float


@dataclass
class Frame:
    """Single trajectory frame with Cartesian coordinates."""

    index: int
    timestep: int | None
    positions: np.ndarray
    species: list[str]
    atom_ids: np.ndarray | None
    box_matrix: np.ndarray | None
    box_origin: np.ndarray | None
    metadata: dict[str, Any] = field(default_factory=dict)
