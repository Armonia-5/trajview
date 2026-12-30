"""TrajView: lightweight lazy trajectory viewer backend for HPC."""

from .parsers import Frame, TrajectoryInfo, TrajectoryReader, open_trajectory

__version__ = "0.1.0"

__all__ = [
    "Frame",
    "TrajectoryInfo",
    "TrajectoryReader",
    "__version__",
    "open_trajectory",
]
