"""Tests for the WebGL2 viewer static assets, security checks, and packaging."""

from __future__ import annotations

import http.client
import re
import shutil
import subprocess
import threading
import tomllib
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

from trajview import open_trajectory
from trajview.server import TrajectoryState, create_server

REPO_ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = REPO_ROOT / "src" / "trajview" / "web"
EXTERNAL_URL_RE = re.compile(r"https?://", re.IGNORECASE)


def _write_minimal_xyz(path: Path) -> Path:
    path.write_text("2\nframe 0\nO 0.0 0.0 0.0\nH 0.96 0.0 0.0\n", encoding="utf-8", newline="\n")
    return path


@contextmanager
def _running_server(traj_path: Path) -> Iterator[int]:
    reader = open_trajectory(traj_path)
    state = TrajectoryState(reader)
    server = create_server(state, host="127.0.0.1", port=0, quiet=True)
    port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
    )
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
        state.close()


def _raw_get(port: int, target: str) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.putrequest("GET", target, skip_accept_encoding=True)
        conn.endheaders()
        resp = conn.getresponse()
        headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, headers, resp.read()
    finally:
        conn.close()


def test_viewer_diagnostics_static_mime_and_traversal(tmp_path: Path) -> None:
    traj = _write_minimal_xyz(tmp_path / "mini.xyz")
    with _running_server(traj) as port:
        # GET / serves the WebGL2 viewer
        status, headers, body = _raw_get(port, "/")
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"
        assert headers["cache-control"] == "no-store"
        html = body.decode("utf-8")
        assert "/static/app.js" in html
        assert "/static/styles.css" in html
        assert "<canvas" in html

        # GET /diagnostics serves the legacy TVF1/TVB1 diagnostic page
        status, headers, body = _raw_get(port, "/diagnostics")
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"
        diag_html = body.decode("utf-8")
        for token in ("TVF1", "TVB1", "Float32Array", "DataView"):
            assert token in diag_html

        # GET /static/* serves assets with exact MIME types
        for rel, expected_mime in (
            ("app.js", "text/javascript; charset=utf-8"),
            ("protocol.js", "text/javascript; charset=utf-8"),
            ("styles.css", "text/css; charset=utf-8"),
            ("index.html", "text/html; charset=utf-8"),
        ):
            status, headers, asset = _raw_get(port, f"/static/{rel}")
            assert status == 200, f"Expected 200 for /static/{rel}, got {status}"
            assert headers["content-type"] == expected_mime
            assert headers["cache-control"] == "no-store"
            assert len(asset) > 0

        # Path traversal & disallowed extension attempts must be rejected
        for bad_target in (
            "/static/../cli.py",
            "/static/%2e%2e/cli.py",
            "/static/..\\cli.py",
            "/static/%2e%2e%5ccli.py",
            "/static/__init__.py",
            "/static/does_not_exist.js",
        ):
            status, _, _ = _raw_get(port, bad_target)
            assert status in (403, 404), f"Traversal target {bad_target!r} returned {status}"


def test_web_assets_have_no_external_urls() -> None:
    asset_files = [
        p for p in WEB_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".html", ".css", ".js", ".svg"}
    ]
    assert asset_files, "Expected frontend assets in src/trajview/web/"
    for path in asset_files:
        text = path.read_text(encoding="utf-8")
        assert EXTERNAL_URL_RE.search(text) is None, f"External URL found in {path.name}"


def test_web_js_modules_syntax_check() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")
    js_files = sorted(WEB_DIR.glob("*.js"))
    assert js_files, "Expected JS modules in src/trajview/web/"
    for js_file in js_files:
        code = js_file.read_text(encoding="utf-8")
        proc = subprocess.run(
            [node, "--input-type=module", "--check"],
            input=code,
            text=True,
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0, f"Syntax error in {js_file.name}: {proc.stderr}"


def test_pyproject_keeps_minimal_deps_and_web_package_data() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["project"]["dependencies"] == ["numpy"]
    pkg_data = data["tool"]["setuptools"]["package-data"]["trajview.web"]
    for pattern in ("*.html", "*.css", "*.js"):
        assert pattern in pkg_data
