"""Command-line inspection and benchmark tool for TrajView."""

from __future__ import annotations

import argparse
import getpass
import signal
import socket
import sys
import threading
import time
from collections.abc import Sequence
from typing import Any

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


def _cmd_serve(file_path: str, host: str, port: int, cache_mb: float) -> int:
    from .server import TrajectoryState, create_server

    if port < 0 or port > 65535:
        print(f"Error: --port must be between 0 and 65535, got {port}", file=sys.stderr)
        return 1
    if cache_mb < 0:
        print(f"Error: --cache-mb must be >= 0, got {cache_mb}", file=sys.stderr)
        return 1

    max_cache_bytes = int(cache_mb * 1024 * 1024)
    try:
        reader = open_trajectory(file_path)
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        state = TrajectoryState(reader, max_cache_bytes=max_cache_bytes)
    except Exception as exc:
        reader.close()
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    try:
        server = create_server(state, host=host, port=port)
    except OSError as exc:
        state.close()
        print(f"Error: could not bind server to {host}:{port}: {exc}", file=sys.stderr)
        return 1

    actual_host, actual_port = server.server_address[:2]
    info = state.get_info_dict()
    try:
        user = getpass.getuser()
    except Exception:
        user = "<user>"
    hostname = socket.gethostname() or "<hostname>"
    tunnel_host = "127.0.0.1" if actual_host == "0.0.0.0" else actual_host

    print("TrajView server ready", flush=True)
    print(f"  File:       {info['filename']} ({info['format']})", flush=True)
    print(
        f"  Frames:     {info['n_frames']}  |  Atoms (f0): {info['n_atoms_first_frame']}",
        flush=True,
    )
    print(
        f"  Index time: {info['index_time_sec'] * 1000.0:.2f} ms  |  Cache cap: {cache_mb:g} MiB",
        flush=True,
    )
    print(f"  Local URL:  http://{actual_host}:{actual_port}/", flush=True)
    print(
        f"  SSH tunnel: ssh -N -L {actual_port}:{tunnel_host}:{actual_port} {user}@{hostname}",
        flush=True,
    )
    print("Press Ctrl+C to stop.", flush=True)

    prev_sigterm: Any = None
    has_sigterm = hasattr(signal, "SIGTERM")

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        if has_sigterm and threading.current_thread() is threading.main_thread():
            prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down TrajView server...", flush=True)
    finally:
        if has_sigterm and prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except ValueError:
                pass
        server.server_close()
        state.close()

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

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the local HTTP server exposing TVF1/TVB1 binary streams.",
    )
    serve_parser.add_argument("file", help="Path to trajectory file (.lammpstrj, .dump, .xyz, .pdb)")
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port to bind (default: 8765; use 0 for an ephemeral port)",
    )
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Interface to bind (default: 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--cache-mb",
        type=float,
        default=32.0,
        help="Maximum LRU frame cache size in MiB (default: 32)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "inspect":
        return _cmd_inspect(args.file, args.frame)
    if args.command == "serve":
        return _cmd_serve(args.file, args.host, args.port, args.cache_mb)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
