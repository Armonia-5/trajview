"""Command-line inspection and benchmark tool for TrajView."""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence

import numpy as np

from .parsers import open_trajectory


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{size} B"
            return f"{value:.2f} {unit} ({size:,} B)"
        value /= 1024.0
    return f"{size} B"


def _get_peak_rss_mb() -> float | None:
    """Return process peak RSS in MiB using stdlib only."""
    try:
        import resource  # type: ignore[import-not-found]

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "darwin":
            return float(rss) / (1024.0 * 1024.0)
        return float(rss) / 1024.0
    except ImportError:
        pass
    except Exception:
        return None

    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            kernel32 = ctypes.windll.kernel32
            psapi = ctypes.windll.psapi
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_ProcessMemoryCounters),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            handle = kernel32.GetCurrentProcess()
            ok = psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            )
            if ok:
                return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        except Exception:
            return None

    return None


def _unique_species_preview(species: list[str], limit: int = 5) -> tuple[list[str], int]:
    seen: dict[str, None] = {}
    for s in species:
        if s not in seen:
            seen[s] = None
    keys = list(seen.keys())
    return keys[:limit], len(keys)


def _cmd_inspect(file_path: str, frame_index: int) -> int:
    try:
        with open_trajectory(file_path) as reader:
            info = reader.info()
            t0 = time.perf_counter()
            frame = reader.get_frame(frame_index)
            read_ms = (time.perf_counter() - t0) * 1000.0
    except (FileNotFoundError, IndexError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    peak_rss = _get_peak_rss_mb()
    preview, total_species = _unique_species_preview(frame.species, limit=5)

    print(f"File:          {info.path}")
    print(f"Format:        {info.format}")
    print(f"Size:          {_format_bytes(info.file_size_bytes)}")
    print(f"Frames:        {info.n_frames}")
    print(f"Atoms (f0):    {info.n_atoms_first_frame}")
    print(
        f"Index time:    {info.index_time_sec * 1000.0:.2f} ms "
        f"({info.index_time_sec:.4f} s)"
    )
    print(f"Frame index:   {frame.index} (requested: {frame_index})")
    print(f"Read time:     {read_ms:.2f} ms")
    print(f"Timestep:      {frame.timestep if frame.timestep is not None else 'N/A'}")
    print(f"Atoms:         {frame.positions.shape[0]}")

    if frame.positions.shape[0] > 0:
        mins = np.min(frame.positions, axis=0)
        maxs = np.max(frame.positions, axis=0)
        print(f"BBox min:      [{mins[0]:.4f}, {mins[1]:.4f}, {mins[2]:.4f}]")
        print(f"BBox max:      [{maxs[0]:.4f}, {maxs[1]:.4f}, {maxs[2]:.4f}]")
    else:
        print("BBox:          empty frame")

    if preview:
        suffix = f" (total unique: {total_species})" if total_species > len(preview) else f" ({total_species})"
        print(f"Species (<=5): {', '.join(preview)}{suffix}")
    else:
        print("Species (<=5): none")

    if frame.box_matrix is not None:
        m = frame.box_matrix
        origin = frame.box_origin if frame.box_origin is not None else np.zeros(3, dtype=np.float32)
        print(
            f"Box origin:    [{origin[0]:.4f}, {origin[1]:.4f}, {origin[2]:.4f}]"
        )
        print(f"Box a:         [{m[0, 0]:.4f}, {m[0, 1]:.4f}, {m[0, 2]:.4f}]")
        print(f"Box b:         [{m[1, 0]:.4f}, {m[1, 1]:.4f}, {m[1, 2]:.4f}]")
        print(f"Box c:         [{m[2, 0]:.4f}, {m[2, 1]:.4f}, {m[2, 2]:.4f}]")
    else:
        print("Box:           None")

    if peak_rss is not None:
        print(f"Peak RSS:      {peak_rss:.2f} MB")
    else:
        print("Peak RSS:      N/A")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trajview",
        description="TrajView CLI for lazy trajectory inspection and benchmarking.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Index a trajectory file and inspect one frame.",
    )
    inspect_parser.add_argument("file", help="Path to trajectory file (.lammpstrj, .dump, .xyz, .pdb)")
    inspect_parser.add_argument(
        "--frame",
        type=int,
        default=0,
        help="Frame index to read (0-based, negative indices allowed; default: 0)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        return _cmd_inspect(args.file, args.frame)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
