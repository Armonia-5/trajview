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


def test_web_ui_fixes_markers() -> None:
    index_html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    renderer_js = (WEB_DIR / "renderer.js").read_text(encoding="utf-8")

    for label in ("Shift a", "Shift b", "Shift c", "Focus (F)", "statusBadge"):
        assert label in index_html
    assert "contextmenu" in app_js
    assert "prefetchForStride" in app_js
    assert "gl.disable(gl.BLEND)" in renderer_js
    assert "gl.depthMask(true)" in renderer_js
    assert "gl.frontFace(gl.CCW)" in renderer_js
    assert "cross(right, up)" in renderer_js


def test_web_geometry_pbc_shift_and_bonds_logic() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")

    renderer_url = (WEB_DIR / "renderer.js").resolve().as_uri()
    pbc_url = (WEB_DIR / "pbc.js").resolve().as_uri()
    bonds_url = (WEB_DIR / "bonds.js").resolve().as_uri()

    script = f"""
import assert from "node:assert/strict";
import {{ buildUvSphere, buildUnitCylinder }} from {renderer_url!r};
import {{ buildSceneAtoms }} from {pbc_url!r};
import {{ buildDynamicBonds }} from {bonds_url!r};

// 1. Outward CCW winding check for sphere triangles
const sph = buildUvSphere(16, 10);
let sphChecked = 0;
for (let i = 0; i < sph.indices.length; i += 3) {{
  const i0 = sph.indices[i] * 3;
  const i1 = sph.indices[i + 1] * 3;
  const i2 = sph.indices[i + 2] * 3;
  const p0 = [sph.positions[i0], sph.positions[i0 + 1], sph.positions[i0 + 2]];
  const p1 = [sph.positions[i1], sph.positions[i1 + 1], sph.positions[i1 + 2]];
  const p2 = [sph.positions[i2], sph.positions[i2 + 1], sph.positions[i2 + 2]];
  const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
  const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
  const nx = e1[1] * e2[2] - e1[2] * e2[1];
  const ny = e1[2] * e2[0] - e1[0] * e2[2];
  const nz = e1[0] * e2[1] - e1[1] * e2[0];
  const area = Math.hypot(nx, ny, nz);
  if (area < 1e-8) continue;
  const cx = (p0[0] + p1[0] + p2[0]) / 3;
  const cy = (p0[1] + p1[1] + p2[1]) / 3;
  const cz = (p0[2] + p1[2] + p2[2]) / 3;
  assert.ok(nx * cx + ny * cy + nz * cz > 0, `Inward sphere triangle at ${{i}}`);
  sphChecked++;
}}
assert.ok(sphChecked > 100);

// 2. Outward CCW winding check for cylinder side triangles (radial dot > 0)
const cyl = buildUnitCylinder(12);
let cylChecked = 0;
for (let i = 0; i < cyl.indices.length; i += 3) {{
  const i0 = cyl.indices[i] * 3;
  const i1 = cyl.indices[i + 1] * 3;
  const i2 = cyl.indices[i + 2] * 3;
  const p0 = [cyl.positions[i0], cyl.positions[i0 + 1], cyl.positions[i0 + 2]];
  const p1 = [cyl.positions[i1], cyl.positions[i1 + 1], cyl.positions[i1 + 2]];
  const p2 = [cyl.positions[i2], cyl.positions[i2 + 1], cyl.positions[i2 + 2]];
  const e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
  const e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
  const nx = e1[1] * e2[2] - e1[2] * e2[1];
  const ny = e1[2] * e2[0] - e1[0] * e2[2];
  const nz = e1[0] * e2[1] - e1[1] * e2[0];
  const cx = (p0[0] + p1[0] + p2[0]) / 3;
  const cz = (p0[2] + p1[2] + p2[2]) / 3;
  assert.ok(nx * cx + nz * cz > 0, `Inward cylinder triangle at ${{i}}`);
  cylChecked++;
}}
assert.equal(cylChecked, 48);

// 3. Fractional shift + wrap + atom metadata + opaque RGB dimming
const frame = {{
  nAtoms: 2,
  hasBox: true,
  hasAtomIds: true,
  atomIds: new Int32Array([101, 202]),
  boxOrigin: new Float32Array([0, 0, 0]),
  boxMatrix: new Float32Array([10, 0, 0, 0, 10, 0, 0, 0, 10]),
  speciesTable: ["O", "H"],
  speciesIndices: new Uint16Array([0, 1]),
  positions: new Float32Array([0.2, 5.0, 5.0, 9.5, 5.0, 5.0]), // frac a = 0.02 and 0.95
}};
const cfg = new Map([
  ["O", {{ visible: true, rgb: [1, 0, 0], radiusScale: 1.0 }}],
  ["H", {{ visible: true, rgb: [1, 1, 1], radiusScale: 1.0 }}],
]);
const shifted = buildSceneAtoms(frame, cfg, {{
  vdwRadius: 0.3,
  wrap: true,
  shift: [0.5, 0, 0],
  dimImages: true,
  supercell: {{ aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 }},
}});
assert.ok(Math.abs(shifted.positions[0] - 5.2) < 1e-4, `got ${{shifted.positions[0]}}`);
assert.ok(Math.abs(shifted.positions[3] - 4.5) < 1e-4, `got ${{shifted.positions[3]}}`);
assert.equal(shifted.atomId[0], 101);
assert.equal(shifted.atomId[1], 202);
assert.equal(shifted.sourceIndex[1], 1);

// 4. Spatial hash DynamicBonds across PBC wrap and consecutive calls (no stale state)
const b1 = buildDynamicBonds(shifted, 1.8);
assert.equal(b1.count, 1);

const farFrame = {{
  ...frame,
  positions: new Float32Array([0.0, 0.0, 0.0, 5.0, 5.0, 5.0]),
}};
const farAtoms = buildSceneAtoms(farFrame, cfg, {{
  vdwRadius: 0.3,
  wrap: false,
  shift: [0, 0, 0],
  dimImages: true,
  supercell: {{ aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 }},
}});
const b2 = buildDynamicBonds(farAtoms, 1.8);
assert.equal(b2.count, 0);

const repAtoms = buildSceneAtoms(frame, cfg, {{
  vdwRadius: 0.3,
  wrap: true,
  shift: [0, 0, 0],
  dimImages: true,
  supercell: {{ aMin: -1, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 }},
}});
// Image atom colors must be darkened/desaturated RGB (not identical to primary red [1,0,0])
assert.equal(repAtoms.isImage[0], 1);
assert.ok(repAtoms.colors[0] < 0.8 && repAtoms.colors[1] > 0.0);
const b3 = buildDynamicBonds(repAtoms, 1.8);
assert.equal(b3.count, 1);
"""
    proc = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"JS logic test failed:\n{proc.stdout}\n{proc.stderr}"
