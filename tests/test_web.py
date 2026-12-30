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
            ("measurements.js", "text/javascript; charset=utf-8"),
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

    for label in (
        "Shift a",
        "Shift b",
        "Shift c",
        "Focus (F)",
        "+ Bond",
        "statusBadge",
        "Near Clip",
        "Reset style",
        "Labels: On",
        "Measure (M)",
        "Monitored Bonds",
        "labelOverlay",
    ):
        assert label in index_html
    assert "contextmenu" in app_js
    assert "prefetchForStride" in app_js
    assert "uploadMeasurementLines" in renderer_js
    assert "gl.disable(gl.BLEND)" in renderer_js
    assert "gl.depthMask(true)" in renderer_js
    assert "gl.frontFace(gl.CCW)" in renderer_js
    assert "cross(right, up)" in renderer_js


def test_web_spec03b_measurements_camera_and_prefs() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")

    meas_url = (WEB_DIR / "measurements.js").resolve().as_uri()
    cam_url = (WEB_DIR / "camera.js").resolve().as_uri()
    presets_url = (WEB_DIR / "presets.js").resolve().as_uri()

    script = f"""
import assert from "node:assert/strict";
import {{ BondMonitor, evaluateMonitoredBonds }} from {meas_url!r};
import {{ OrbitCamera, pickAtomFromScene }} from {cam_url!r};
import {{
  PREFS_STORAGE_KEY,
  createDefaultPrefs,
  createSpeciesConfigMap,
  loadPrefs,
  resetPresetStyleInPrefs,
  savePrefs,
}} from {presets_url!r};

// 1. BondMonitor add / self-pair reject / A-B vs B-A dedup / single remove
const mon = new BondMonitor();
const ep1 = {{ atomId: 10, hasAtomIds: true, sourceIndex: 0, speciesLabel: "O", replicaShift: [0, 0, 0] }};
const ep2 = {{ atomId: 20, hasAtomIds: true, sourceIndex: 1, speciesLabel: "H", replicaShift: [0, 0, 0] }};
const ep2Rep = {{ atomId: 20, hasAtomIds: true, sourceIndex: 1, speciesLabel: "H", replicaShift: [1, 0, 0] }};

assert.equal(mon.addBond(ep1, ep1).added, false);
const r1 = mon.addBond(ep1, ep2);
assert.equal(r1.added, true);
assert.equal(mon.addBond(ep2, ep1).added, false); // duplicate reversed
const r2 = mon.addBond(ep1, ep2Rep);
assert.equal(r2.added, true); // different replica is distinct
assert.equal(mon.list().length, 2);

// 2. Exact triclinic distance with replica [1, 0, 0] and with Shift + Wrap
const triFrame = {{
  nAtoms: 2,
  hasBox: true,
  hasAtomIds: true,
  atomIds: new Int32Array([10, 20]),
  boxOrigin: new Float32Array([0, 0, 0]),
  // a = (10, 0, 0), b = (2, 8, 0), c = (0, 0, 9)
  boxMatrix: new Float32Array([10, 0, 0, 2, 8, 0, 0, 0, 9]),
  speciesTable: ["O", "H"],
  speciesIndices: new Uint16Array([0, 1]),
  // atom 10 at (9.5, 0, 0), atom 20 at (0.5, 0, 0) -> replica [1,0,0] puts atom 20 at (10.5, 0, 0) => dist 1.0
  positions: new Float32Array([9.5, 0.0, 0.0, 0.5, 0.0, 0.0]),
}};
const ev1 = evaluateMonitoredBonds(mon.list(), triFrame, {{ wrap: false, shift: [0, 0, 0] }});
assert.ok(Math.abs(ev1.entries[0].distance - 9.0) < 1e-4, `expected 9.0, got ${{ev1.entries[0].distance}}`);
assert.ok(Math.abs(ev1.entries[1].distance - 1.0) < 1e-4, `expected 1.0, got ${{ev1.entries[1].distance}}`);
assert.equal(ev1.lineSegments.length, 12);

// With Shift a = 0.25 + Wrap, primary distance stays 9.0 (atoms move to 2.0 and 3.0? Wait: frac 0.95+0.25=1.2->0.2 => 2.0, frac 0.05+0.25=0.3 => 3.0 -> dist 1.0!)
const evShift = evaluateMonitoredBonds([r1.bond], triFrame, {{ wrap: true, shift: [0.25, 0, 0] }});
assert.ok(Math.abs(evShift.entries[0].distance - 1.0) < 1e-4, `expected 1.0 after wrap+shift, got ${{evShift.entries[0].distance}}`);

// Remove single bond by id
assert.equal(mon.removeBond(r1.bond.id), true);
assert.equal(mon.removeBond(r1.bond.id), false);
assert.equal(mon.list().length, 1);

// Variable-N frame missing atom 20 -> valid: false, no segment, no crash
const shrunkFrame = {{
  ...triFrame,
  nAtoms: 1,
  atomIds: new Int32Array([10]),
  positions: new Float32Array([9.5, 0.0, 0.0]),
  speciesIndices: new Uint16Array([0]),
}};
const evMissing = evaluateMonitoredBonds(mon.list(), shrunkFrame, {{ wrap: false, shift: [0, 0, 0] }});
assert.equal(evMissing.entries[0].valid, false);
assert.equal(evMissing.entries[0].distance, null);
assert.equal(evMissing.lineSegments.length, 0);

// 3. OrbitCamera nearClip projection, pickAtomFromScene clipping, and projectWorldPoint
const cam = new OrbitCamera();
cam.target = [0, 0, 0];
cam.yaw = 0;
cam.pitch = 0;
cam.distance = 20;
cam.sceneRadius = 10;
cam.setNearClip(0.1);
const pNear01 = cam.getProjectionMatrix(1.0);
cam.setNearClip(12.0);
assert.equal(cam.getNearFar().near, 12.0);
const pNear12 = cam.getProjectionMatrix(1.0);
assert.notEqual(pNear01[10], pNear12[10]);

// Eye is at (0, 0, 20), looking toward (0, 0, 0):
// Atom 0 at (0, 0, 15) has viewDepth = 5 (< 12 -> clipped!)
// Atom 1 at (0, 0, 0) has viewDepth = 20 (>= 12 -> visible!)
const pickScene = {{
  count: 2,
  positions: new Float32Array([0, 0, 15, 0, 0, 0]),
  radii: new Float32Array([0.5, 0.5]),
}};
assert.equal(pickAtomFromScene(cam, pickScene, 0, 0, 1.0), 1);
assert.equal(cam.projectWorldPoint([0, 0, 15], 1.0, 800, 600).visible, false);
assert.equal(cam.projectWorldPoint([0, 0, 0], 1.0, 800, 600).visible, true);

// 4. Preferences persistence with mock storage & per-preset override isolation
const store = new Map();
const mockStorage = {{
  getItem: (k) => (store.has(k) ? store.get(k) : null),
  setItem: (k, v) => store.set(k, String(v)),
}};
const prefs = createDefaultPrefs("vmdrc");
prefs.nearClip = 4.5;
prefs.theme = "light";
prefs.speciesOverrides.vmdrc["6"] = {{ color: "#abcdef", radiusScale: 1.5, visible: true }};
assert.equal(savePrefs(prefs, mockStorage), true);
assert.ok(store.has(PREFS_STORAGE_KEY));

const reloaded = loadPrefs(mockStorage);
assert.equal(reloaded.nearClip, 4.5);
assert.equal(reloaded.theme, "light");
assert.equal(reloaded.speciesOverrides.vmdrc["6"].color, "#abcdef");
assert.equal(reloaded.speciesOverrides.cpk["6"], undefined);

const cfgVmd = createSpeciesConfigMap(["6"], "vmdrc", reloaded.speciesOverrides.vmdrc);
assert.equal(cfgVmd.get("6").color, "#abcdef");
const cfgCpk = createSpeciesConfigMap(["6"], "cpk", reloaded.speciesOverrides.cpk);
assert.notEqual(cfgCpk.get("6").color, "#abcdef");

resetPresetStyleInPrefs(reloaded, "vmdrc", mockStorage);
assert.equal(reloaded.nearClip, 0.1);
assert.deepEqual(reloaded.speciesOverrides.vmdrc, {{}});

// Broken storage must never throw
const brokenStorage = {{
  getItem: () => {{ throw new Error("blocked"); }},
  setItem: () => {{ throw new Error("blocked"); }},
}};
assert.equal(loadPrefs(brokenStorage).presetId, "vmdrc");
assert.equal(savePrefs(reloaded, brokenStorage), false);
"""
    proc = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"SPEC 03B JS test failed:\n{proc.stdout}\n{proc.stderr}"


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
