"""Thread-safe trajectory state with bounded LRU cache for TVF1 payloads."""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np

from trajview.parsers.base import TrajectoryReader
from trajview.parsers.models import Frame

from .protocol import encode_batch, encode_frame

DEFAULT_MAX_CACHE_BYTES = 32 * 1024 * 1024
DEFAULT_MAX_CACHE_FRAMES = 256
DEFAULT_MAX_BATCH_FRAMES = 100
DEFAULT_MAX_BATCH_BYTES = 16 * 1024 * 1024


def _unique_species(species: list[str]) -> list[str]:
    seen: dict[str, None] = {}
    for label in species:
        if label not in seen:
            seen[label] = None
    return list(seen.keys())


class TrajectoryState:
    """Thread-safe wrapper around TrajectoryReader with a bounded LRU frame cache."""

    def __init__(
        self,
        reader: TrajectoryReader,
        max_cache_bytes: int = DEFAULT_MAX_CACHE_BYTES,
        max_cache_frames: int = DEFAULT_MAX_CACHE_FRAMES,
    ) -> None:
        if max_cache_bytes < 0:
            raise ValueError(f"max_cache_bytes must be >= 0, got {max_cache_bytes}")
        if max_cache_frames < 0:
            raise ValueError(f"max_cache_frames must be >= 0, got {max_cache_frames}")

        self._reader = reader
        self._lock = threading.Lock()
        self._closed = False
        self._max_cache_bytes = int(max_cache_bytes)
        self._max_cache_frames = int(max_cache_frames)
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_bytes = 0

        self._info = reader.info()
        self._info_dict = self._build_initial_info_dict()

    def _build_initial_info_dict(self) -> dict[str, Any]:
        info = self._info
        basename = Path(info.path).name

        first_timestep: int | None = None
        last_timestep: int | None = None
        first_frame_species: list[str] = []
        has_box = False
        box_origin: list[float] | None = None
        box_matrix: list[list[float]] | None = None
        bbox_min: list[float] | None = None
        bbox_max: list[float] | None = None

        if info.n_frames > 0:
            first_frame = self._reader.get_frame(0)
            first_timestep = (
                int(first_frame.timestep) if first_frame.timestep is not None else None
            )
            first_frame_species = _unique_species(first_frame.species)
            if first_frame.box_matrix is not None:
                has_box = True
                origin_arr = (
                    first_frame.box_origin
                    if first_frame.box_origin is not None
                    else np.zeros(3, dtype=np.float32)
                )
                box_origin = [float(x) for x in origin_arr]
                box_matrix = [[float(v) for v in row] for row in first_frame.box_matrix]

            if first_frame.positions.shape[0] > 0:
                mins = np.min(first_frame.positions, axis=0)
                maxs = np.max(first_frame.positions, axis=0)
                bbox_min = [float(x) for x in mins]
                bbox_max = [float(x) for x in maxs]

            self._store_in_cache_unlocked(0, encode_frame(0, first_frame))

            if info.n_frames == 1:
                last_timestep = first_timestep
            else:
                last_idx = info.n_frames - 1
                last_frame = self._reader.get_frame(last_idx)
                last_timestep = (
                    int(last_frame.timestep) if last_frame.timestep is not None else None
                )
                self._store_in_cache_unlocked(last_idx, encode_frame(last_idx, last_frame))

        return {
            "filename": basename,
            "path": basename,
            "format": info.format,
            "n_frames": int(info.n_frames),
            "n_atoms_first_frame": int(info.n_atoms_first_frame),
            "file_size_bytes": int(info.file_size_bytes),
            "index_time_sec": float(info.index_time_sec),
            "first_timestep": first_timestep,
            "last_timestep": last_timestep,
            "first_frame_species": first_frame_species,
            "has_box": has_box,
            "box_origin": box_origin,
            "box_matrix": box_matrix,
            "bbox_min": bbox_min,
            "bbox_max": bbox_max,
        }

    def _normalize_index(self, index: int) -> int:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError(f"Frame index must be an int, got {type(index).__name__}")
        n_frames = self._info.n_frames
        resolved = index + n_frames if index < 0 else index
        if resolved < 0 or resolved >= n_frames:
            raise IndexError(
                f"Frame index {index} out of range for trajectory with {n_frames} frame(s)"
            )
        return resolved

    def _store_in_cache_unlocked(self, index: int, payload: bytes) -> None:
        size = len(payload)
        if self._max_cache_frames == 0 or self._max_cache_bytes == 0:
            return
        if size > self._max_cache_bytes:
            return

        existing = self._cache.pop(index, None)
        if existing is not None:
            self._cache_bytes -= len(existing)

        while self._cache and (
            len(self._cache) >= self._max_cache_frames
            or self._cache_bytes + size > self._max_cache_bytes
        ):
            _, evicted = self._cache.popitem(last=False)
            self._cache_bytes -= len(evicted)

        self._cache[index] = payload
        self._cache_bytes += size

    def _get_frame_bytes_unlocked(self, resolved_index: int) -> bytes:
        if self._closed:
            raise ValueError("TrajectoryState is closed")
        cached = self._cache.get(resolved_index)
        if cached is not None:
            self._cache.move_to_end(resolved_index, last=True)
            return cached

        frame: Frame = self._reader.get_frame(resolved_index)
        payload = encode_frame(resolved_index, frame)
        self._store_in_cache_unlocked(resolved_index, payload)
        return payload

    def get_info_dict(self) -> dict[str, Any]:
        """Return a copy of the trajectory summary metadata dictionary."""
        return copy.deepcopy(self._info_dict)

    def get_frame_bytes(self, index: int) -> tuple[int, bytes]:
        """Return (normalized_index, tvf1_bytes) for the requested frame."""
        resolved = self._normalize_index(index)
        with self._lock:
            payload = self._get_frame_bytes_unlocked(resolved)
        return resolved, payload

    def get_batch_bytes(
        self,
        start: int,
        count: int,
        stride: int = 1,
        max_batch_frames: int = DEFAULT_MAX_BATCH_FRAMES,
        max_batch_bytes: int = DEFAULT_MAX_BATCH_BYTES,
    ) -> bytes:
        """Read and encode a strided batch of frames as a TVB1 payload."""
        for name, val in (("start", start), ("count", count), ("stride", stride)):
            if not isinstance(val, int) or isinstance(val, bool):
                raise ValueError(f"{name} must be an integer")
        if start < 0:
            raise ValueError(f"start must be >= 0, got {start}")
        if count < 1:
            raise ValueError(f"count must be >= 1, got {count}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if max_batch_frames < 1:
            raise ValueError(f"max_batch_frames must be >= 1, got {max_batch_frames}")
        if max_batch_bytes < 0:
            raise ValueError(f"max_batch_bytes must be >= 0, got {max_batch_bytes}")

        n_frames = self._info.n_frames
        effective_count = min(count, max_batch_frames)
        payloads: list[bytes] = []
        total_bytes = 8  # TVB1 header: magic (4) + n_frames (4)

        with self._lock:
            if self._closed:
                raise ValueError("TrajectoryState is closed")
            for k in range(effective_count):
                idx = start + k * stride
                if idx >= n_frames:
                    break
                frame_bytes = self._get_frame_bytes_unlocked(idx)
                entry_size = 4 + len(frame_bytes)
                if payloads and total_bytes + entry_size > max_batch_bytes:
                    break
                payloads.append(frame_bytes)
                total_bytes += entry_size

        return encode_batch(payloads)

    @property
    def cache_size_bytes(self) -> int:
        with self._lock:
            return self._cache_bytes

    @property
    def cache_len(self) -> int:
        with self._lock:
            return len(self._cache)

    def close(self) -> None:
        """Clear the cache and close the underlying TrajectoryReader."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._cache.clear()
                self._cache_bytes = 0
                self._reader.close()

    def __enter__(self) -> TrajectoryState:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
