"""Tests for TVF1/TVB1 protocol, TrajectoryState LRU cache, HTTP server, and CLI serve."""

from __future__ import annotations

import json
import shutil
import struct
import subprocess
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from trajview import Frame, __version__, open_trajectory
from trajview.cli import build_parser
from trajview.cli import main as cli_main
from trajview.server import (
    MAGIC_BATCH,
    MAGIC_FRAME,
    TrajectoryState,
    create_server,
    decode_batch,
    decode_frame,
    encode_batch,
    encode_frame,
)


def _write_lammps_trajectory(path: Path, n_frames: int = 12) -> Path:
    chunks: list[str] = []
    for t in range(n_frames):
        n_atoms = 3 if t % 2 == 0 else 4  # mixes odd/even atom counts for 4-byte alignment
        xy = 0.5 * t
        xlo_b = 0.0 + min(0.0, xy)
        xhi_b = 10.0 + max(0.0, xy)
        chunks.append(
            f"ITEM: TIMESTEP\n{t * 100}\n"
            f"ITEM: NUMBER OF ATOMS\n{n_atoms}\n"
            f"ITEM: BOX BOUNDS xy xz yz pp pp pp\n"
            f"{xlo_b} {xhi_b} {xy}\n"
            f"0.0 10.0 0.0\n"
            f"0.0 10.0 0.0\n"
            f"ITEM: ATOMS id element x y z\n"
        )
        species_cycle = ("O", "H", "C", "N")
        for i in range(n_atoms):
            chunks.append(
                f"{i + 1} {species_cycle[i]} {t + i * 0.5:.3f} {i * 1.25:.3f} {t * 0.25:.3f}\n"
            )
    path.write_text("".join(chunks), encoding="utf-8", newline="\n")
    return path


@contextmanager
def _running_server(
    traj_path: Path,
    max_cache_bytes: int = 32 * 1024 * 1024,
    max_cache_frames: int = 256,
) -> Iterator[tuple[str, TrajectoryState]]:
    reader = open_trajectory(traj_path)
    state = TrajectoryState(
        reader,
        max_cache_bytes=max_cache_bytes,
        max_cache_frames=max_cache_frames,
    )
    server = create_server(state, host="127.0.0.1", port=0, quiet=True)
    port = server.server_address[1]
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        state.close()


def _http_get(url: str) -> tuple[int, dict[str, str], bytes]:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        headers = {k.lower(): v for k, v in resp.headers.items()}
        return resp.status, headers, resp.read()


def _http_error(url: str, method: str = "GET") -> tuple[int, dict[str, str], dict[str, object]]:
    req = urllib.request.Request(url, method=method)
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(req, timeout=5.0)
    err = exc_info.value
    headers = {k.lower(): v for k, v in err.headers.items()}
    body = json.loads(err.read().decode("utf-8"))
    return err.code, headers, body


def test_tvf1_roundtrip_all_variants() -> None:
    cases = [
        # Orthogonal box, odd n_atoms, atom_ids present
        (
            0,
            Frame(
                index=0,
                timestep=10,
                positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=np.float32),
                species=["O", "H", "O"],
                atom_ids=np.array([10, 20, 30], dtype=np.int32),
                box_matrix=np.diag([10.0, 11.0, 12.0]).astype(np.float32),
                box_origin=np.array([-1.0, 0.0, 1.0], dtype=np.float32),
            ),
        ),
        # Triclinic box, even n_atoms, atom_ids present
        (
            1,
            Frame(
                index=1,
                timestep=20,
                positions=np.array([[0.25, -0.5, 2.5], [3.5, 4.5, 5.5]], dtype=np.float32),
                species=["C", "N"],
                atom_ids=np.array([1, 2], dtype=np.int32),
                box_matrix=np.array([[10.0, 0.0, 0.0], [1.5, 9.0, 0.0], [-0.5, 0.25, 8.0]], dtype=np.float32),
                box_origin=np.array([0.0, -2.0, 0.5], dtype=np.float32),
            ),
        ),
        # No box, no atom_ids, odd n_atoms
        (
            2,
            Frame(
                index=2,
                timestep=None,
                positions=np.array([[1.5, 2.5, 3.5]], dtype=np.float32),
                species=["Ar"],
                atom_ids=None,
                box_matrix=None,
                box_origin=None,
            ),
        ),
        # Empty frame (n_atoms == 0)
        (
            3,
            Frame(
                index=3,
                timestep=40,
                positions=np.empty((0, 3), dtype=np.float32),
                species=[],
                atom_ids=np.empty((0,), dtype=np.int32),
                box_matrix=np.diag([5.0, 5.0, 5.0]).astype(np.float32),
                box_origin=np.zeros(3, dtype=np.float32),
            ),
        ),
    ]

    for idx, frame in cases:
        blob = encode_frame(idx, frame)
        assert blob[:4] == MAGIC_FRAME
        assert len(blob) % 4 == 0

        header_len = struct.unpack_from("<I", blob, 4)[0]
        assert header_len % 4 == 0

        decoded = decode_frame(blob)
        assert decoded["index"] == idx
        assert decoded["timestep"] == frame.timestep
        assert decoded["n_atoms"] == frame.positions.shape[0]
        assert decoded["species"] == frame.species
        np.testing.assert_allclose(decoded["positions"], frame.positions)

        if frame.box_matrix is not None:
            assert decoded["has_box"] is True
            np.testing.assert_allclose(decoded["box_matrix"], frame.box_matrix)
            np.testing.assert_allclose(decoded["box_origin"], frame.box_origin)
        else:
            assert decoded["has_box"] is False
            assert decoded["box_matrix"] is None
            assert decoded["box_origin"] is None

        if frame.atom_ids is not None:
            assert decoded["has_atom_ids"] is True
            np.testing.assert_array_equal(decoded["atom_ids"], frame.atom_ids)
        else:
            assert decoded["has_atom_ids"] is False
            assert decoded["atom_ids"] is None


def test_tvf1_and_tvb1_errors_and_batch_alignment() -> None:
    f_odd = Frame(
        index=0,
        timestep=0,
        positions=np.array([[1.0, 2.0, 3.0]], dtype=np.float32),
        species=["H"],
        atom_ids=None,
        box_matrix=None,
        box_origin=None,
    )
    f_even = Frame(
        index=1,
        timestep=10,
        positions=np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32),
        species=["O", "C"],
        atom_ids=np.array([2, 3], dtype=np.int32),
        box_matrix=np.diag([8.0, 9.0, 10.0]).astype(np.float32),
        box_origin=np.zeros(3, dtype=np.float32),
    )

    batch = encode_batch([encode_frame(0, f_odd), f_even, (2, f_odd)])
    assert batch[:4] == MAGIC_BATCH
    assert len(batch) % 4 == 0

    # Every embedded TVF1 block must begin on a 4-byte boundary
    (count,) = struct.unpack_from("<I", batch, 4)
    assert count == 3
    offset = 8
    for _ in range(count):
        (flen,) = struct.unpack_from("<I", batch, offset)
        offset += 4
        assert offset % 4 == 0
        assert flen % 4 == 0
        offset += flen
    assert offset == len(batch)

    decoded_batch = decode_batch(batch)
    assert [d["index"] for d in decoded_batch] == [0, 1, 2]
    assert decoded_batch[0]["species"] == ["H"]
    assert decoded_batch[1]["species"] == ["O", "C"]

    empty_batch = encode_batch([])
    assert empty_batch[:4] == MAGIC_BATCH
    assert decode_batch(empty_batch) == []

    with pytest.raises(ValueError):
        decode_frame(b"BAD!1234")
    with pytest.raises(ValueError):
        decode_frame(encode_frame(0, f_odd)[:-4])
    with pytest.raises(ValueError):
        decode_batch(b"BAD!0000")


def test_http_endpoints_and_errors(tmp_path: Path) -> None:
    traj = _write_lammps_trajectory(tmp_path / "traj.lammpstrj", n_frames=12)
    before_files = set(tmp_path.iterdir())

    with _running_server(traj) as (base_url, _state):
        # Diagnostic HTML page /diagnostics
        status, headers, body = _http_get(f"{base_url}/diagnostics")
        assert status == 200
        assert "text/html" in headers["content-type"]
        assert headers["cache-control"] == "no-store"
        html = body.decode("utf-8")
        for token in ("TVF1", "TVB1", "Float32Array", "DataView", "/api/info", "/api/frame/", "/api/frames"):
            assert token in html
        node = shutil.which("node")
        if node is not None:
            script = html.split("<script>", 1)[1].split("</script>", 1)[0]
            check = subprocess.run([node, "--check"], input=script, text=True, capture_output=True)
            assert check.returncode == 0, check.stderr

        # /api/health
        status, headers, body = _http_get(f"{base_url}/api/health")
        assert status == 200
        assert headers["cache-control"] == "no-store"
        assert json.loads(body) == {"status": "ok", "version": __version__}

        # /api/info
        status, headers, body = _http_get(f"{base_url}/api/info")
        assert status == 200
        assert headers["cache-control"] == "no-store"
        info = json.loads(body)
        assert info["filename"] == "traj.lammpstrj"
        assert info["path"] == "traj.lammpstrj"
        assert str(tmp_path) not in info["path"]
        assert info["format"] == "lammpstrj"
        assert info["n_frames"] == 12
        assert info["n_atoms_first_frame"] == 3
        assert info["first_timestep"] == 0
        assert info["last_timestep"] == 1100
        assert info["first_frame_species"] == ["O", "H", "C"]
        assert info["has_box"] is True
        assert len(info["box_origin"]) == 3
        assert len(info["box_matrix"]) == 3
        assert len(info["bbox_min"]) == 3
        assert len(info["bbox_max"]) == 3

        # /api/frame/0 and /api/frame/-1
        status, headers, raw0 = _http_get(f"{base_url}/api/frame/0")
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        assert headers["cache-control"] == "no-store"
        f0 = decode_frame(raw0)
        assert f0["index"] == 0
        assert f0["timestep"] == 0
        assert f0["n_atoms"] == 3

        status, _, raw_last = _http_get(f"{base_url}/api/frame/-1")
        assert status == 200
        f_last = decode_frame(raw_last)
        assert f_last["index"] == 11
        assert f_last["timestep"] == 1100
        assert f_last["n_atoms"] == 4

        # Error codes
        code, headers, payload = _http_error(f"{base_url}/api/frame/abc")
        assert code == 400 and "error" in payload and headers["cache-control"] == "no-store"

        code, _, payload = _http_error(f"{base_url}/api/frame/999")
        assert code == 404 and "error" in payload

        code, _, payload = _http_error(f"{base_url}/api/frame/0/extra")
        assert code == 404 and "error" in payload

        code, _, payload = _http_error(f"{base_url}/api/unknown")
        assert code == 404 and "error" in payload

        code, headers, payload = _http_error(f"{base_url}/api/health", method="POST")
        assert code == 405 and "error" in payload and headers.get("allow") == "GET"

    assert set(tmp_path.iterdir()) == before_files


def test_http_frames_batch_stride_truncation_and_limits(tmp_path: Path) -> None:
    traj = _write_lammps_trajectory(tmp_path / "batch.lammpstrj", n_frames=12)

    with _running_server(traj) as (base_url, state):
        # Defaults (start=0, count=1, stride=1)
        status, headers, raw = _http_get(f"{base_url}/api/frames")
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        assert [f["index"] for f in decode_batch(raw)] == [0]

        # stride=1
        _, _, raw = _http_get(f"{base_url}/api/frames?start=2&count=4&stride=1")
        assert [f["index"] for f in decode_batch(raw)] == [2, 3, 4, 5]

        # stride=2
        _, _, raw = _http_get(f"{base_url}/api/frames?start=1&count=4&stride=2")
        assert [f["index"] for f in decode_batch(raw)] == [1, 3, 5, 7]

        # Truncation at EOF without error
        _, _, raw = _http_get(f"{base_url}/api/frames?start=8&count=10&stride=2")
        assert [f["index"] for f in decode_batch(raw)] == [8, 10]

        # start >= n_frames returns empty TVB1
        _, _, raw = _http_get(f"{base_url}/api/frames?start=50&count=5&stride=1")
        assert decode_batch(raw) == []

        # Invalid query parameters -> 400
        for bad_q in ("start=-1", "count=0", "stride=0", "start=foo", "count=bar", "stride=-2"):
            code, _, payload = _http_error(f"{base_url}/api/frames?{bad_q}")
            assert code == 400 and "error" in payload

        # Explicit max_batch_frames & max_batch_bytes caps on TrajectoryState
        capped_frames = decode_batch(state.get_batch_bytes(0, 10, stride=1, max_batch_frames=3))
        assert [f["index"] for f in capped_frames] == [0, 1, 2]

        one_frame_bytes = len(state.get_frame_bytes(0)[1])
        capped_bytes = decode_batch(
            state.get_batch_bytes(0, 10, stride=1, max_batch_bytes=one_frame_bytes + 32)
        )
        assert [f["index"] for f in capped_bytes] == [0]


def test_concurrency_and_lru_cache_bounds(tmp_path: Path) -> None:
    traj = _write_lammps_trajectory(tmp_path / "conc.lammpstrj", n_frames=16)
    max_frames = 4
    with _running_server(traj, max_cache_frames=max_frames, max_cache_bytes=1024 * 1024) as (
        base_url,
        state,
    ):
        indices = [i % 16 for i in range(24)]

        def fetch(idx: int) -> tuple[int, dict[str, object]]:
            _, _, data = _http_get(f"{base_url}/api/frame/{idx}")
            return idx, decode_frame(data)

        with ThreadPoolExecutor(max_workers=10) as pool:
            results = list(pool.map(fetch, indices))

        for requested_idx, frame in results:
            assert frame["index"] == requested_idx
            assert frame["timestep"] == requested_idx * 100

        assert state.cache_len <= max_frames
        assert state.cache_size_bytes <= 1024 * 1024

    # Byte-bounded cache check
    with open_trajectory(traj) as reader:
        with TrajectoryState(reader, max_cache_bytes=300, max_cache_frames=256) as small_state:
            one_len = len(small_state.get_frame_bytes(0)[1])
            small_state.get_frame_bytes(1)
            small_state.get_frame_bytes(2)
            assert small_state.cache_size_bytes <= 300
            if one_len <= 300:
                assert small_state.cache_len >= 1


def test_cli_serve_defaults_and_error_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(["serve", "demo.lammpstrj"])
    assert args.command == "serve"
    assert args.host == "127.0.0.1"
    assert args.port == 8765
    assert args.cache_mb == 32.0

    rc = cli_main(["serve", str(tmp_path / "does_not_exist.lammpstrj"), "--port", "0"])
    err = capsys.readouterr().err
    assert rc != 0
    assert "Error:" in err

    bad_ext = tmp_path / "bad.dcd"
    bad_ext.write_text("", encoding="utf-8")
    rc = cli_main(["serve", str(bad_ext), "--port", "0"])
    assert rc != 0
