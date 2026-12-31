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
            ("export.js", "text/javascript; charset=utf-8"),
            ("mp4muxer.js", "text/javascript; charset=utf-8"),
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
        "btnQuickPng",
        "btnOpenExport",
        "exportModal",
        "Transparent background",
        "Save PNG",
        "Export Video",
        "vidFormat",
        "MP4 (H.264 &mdash; WebCodecs)",
        "WebM (MediaRecorder fallback)",
        "Auto (10&ndash;26 Mbps)",
        "High (16&ndash;40 Mbps)",
    ):
        assert label in index_html
    assert "Mp4Muxer" in app_js
    assert "VideoEncoder" in app_js
    assert "VideoFrame" in app_js
    assert "webcodecs-mp4" in app_js
    assert "contextmenu" in app_js
    assert "prefetchForStride" in app_js
    assert "uploadMeasurementLines" in renderer_js
    assert "renderForExport" in renderer_js
    assert "blendFuncSeparate" in renderer_js
    assert "document.body.appendChild(exportCanvas)" in app_js
    assert "removeChild(exportCanvas)" in app_js
    assert 'exportCanvas.getContext("2d", { alpha: false })' in app_js
    assert "nextAnimationFrameAbortable" in app_js
    assert "requestAnimationFrame" in app_js
    assert "[TrajView Export]" in app_js
    assert "AbortController" in app_js
    assert "recorder.requestData(" not in app_js
    assert "recorder.pause(" not in app_js
    assert "avc1.64002A" in (WEB_DIR / "export.js").read_text(encoding="utf-8")
    assert "gl.disable(gl.BLEND)" in renderer_js
    assert "gl.depthMask(true)" in renderer_js
    assert "gl.frontFace(gl.CCW)" in renderer_js
    assert "cross(right, up)" in renderer_js


def test_web_spec04_export_module() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")

    export_url = (WEB_DIR / "export.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{
  EXPORT_PREFETCH_BUDGET_BYTES,
  buildExportFilename,
  buildExportFrameList,
  canPreloadExportFrames,
  composeExportCanvas,
  computeVideoBitrate,
  getAvailableVideoFormats,
  pickVideoMimeType,
  pickWebCodecsH264Config,
  resolveExportDimensions,
}} from {export_url!r};

// 1. buildExportFrameList: forward, reverse, stride > 1, clamping, empty
const fwd = buildExportFrameList(0, 10, 3, 20, 30);
assert.deepEqual(fwd.frames, [0, 3, 6, 9]);
assert.equal(fwd.direction, 1);
assert.ok(Math.abs(fwd.estimatedDurationSec - 4 / 30) < 1e-6);

const rev = buildExportFrameList(10, 2, 3, 20, 10);
assert.deepEqual(rev.frames, [10, 7, 4]);
assert.equal(rev.direction, -1);
assert.ok(Math.abs(rev.estimatedDurationSec - 0.3) < 1e-6);

const clamped = buildExportFrameList(-5, 999, 0, 5, 25);
assert.deepEqual(clamped.frames, [0, 1, 2, 3, 4]);
assert.equal(clamped.start, 0);
assert.equal(clamped.end, 4);
assert.equal(clamped.stride, 1);

assert.deepEqual(buildExportFrameList(0, 10, 1, 0, 30).frames, []);

// 2. pickVideoMimeType: HD H.264 priority, WebM fallback, explicit format selection, null if unsupported
const mp4HighPick = pickVideoMimeType(
  (m) => m.includes("avc1.42E01E") || m.includes("avc1.64002A") || m.includes("vp9"),
);
assert.equal(mp4HighPick.extension, "mp4");
assert.equal(mp4HighPick.mimeType, "video/mp4;codecs=avc1.64002A");

const mp4BasePick = pickVideoMimeType((m) => m.includes("avc1.42E02A") || m.includes("vp9"));
assert.equal(mp4BasePick.mimeType, "video/mp4;codecs=avc1.42E02A");

// SD-only Level 3.0 avc1.42E01E must NOT be selected
const noSdPick = pickVideoMimeType((m) => m === "video/mp4;codecs=avc1.42E01E" || m.includes("vp9"));
assert.equal(noSdPick.extension, "webm");
assert.equal(noSdPick.mimeType, "video/webm;codecs=vp9");

const webmPick = pickVideoMimeType((m) => m.includes("vp9"));
assert.equal(webmPick.extension, "webm");
assert.equal(webmPick.mimeType, "video/webm;codecs=vp9");

// Explicit preferred format ("auto" | "mp4" | "webm")
const bothChecker = (m) => m.includes("avc1.64002A") || m.includes("vp8");
assert.equal(pickVideoMimeType(bothChecker, "auto").extension, "mp4");
assert.equal(pickVideoMimeType(bothChecker, "mp4").extension, "mp4");
assert.equal(pickVideoMimeType(bothChecker, "webm").mimeType, "video/webm;codecs=vp8");
assert.equal(pickVideoMimeType((m) => m.includes("vp9"), "mp4"), null);

const avail = getAvailableVideoFormats(bothChecker);
assert.equal(avail.mp4.mimeType, "video/mp4;codecs=avc1.64002A");
assert.equal(avail.webm.mimeType, "video/webm;codecs=vp8");
assert.equal(avail.auto.extension, "mp4");

assert.equal(pickVideoMimeType(() => false), null);

// Preload budget check (48 MiB)
assert.equal(EXPORT_PREFETCH_BUDGET_BYTES, 48 * 1024 * 1024);
assert.equal(canPreloadExportFrames(1000, 3000), true);
assert.equal(canPreloadExportFrames(20000, 4096), false);

// 3. buildExportFilename: strip extension & sanitize unsafe chars
assert.equal(
  buildExportFilename("all_0.lammpstrj", "png", {{ frame: 42, width: 3840, height: 2160 }}),
  "all_0_f42_3840x2160.png",
);
assert.equal(
  buildExportFilename("dir/my traj:test!.dump", "video", {{ start: 10, end: 100, stride: 5, fps: 30, extension: "mp4" }}),
  "my_traj_test_f10-100_s5_30fps.mp4",
);

// 4. resolveExportDimensions: even video dims, 4K PNG, GPU max clamping
const oddVid = resolveExportDimensions("viewport", "video", 1281, 721, null);
assert.equal(oddVid.width % 2, 0);
assert.equal(oddVid.height % 2, 0);
assert.equal(oddVid.width, 1280);
assert.equal(oddVid.height, 720);

const png4k = resolveExportDimensions("4k", "png", 800, 600, null);
assert.equal(png4k.width, 3840);
assert.equal(png4k.height, 2160);
assert.equal(png4k.clamped, false);

const gpuClamp = resolveExportDimensions("4k", "png", 800, 600, {{ maxWidth: 2048, maxHeight: 2048 }});
assert.equal(gpuClamp.clamped, true);
assert.ok(gpuClamp.width <= 2048 && gpuClamp.height <= 2048);

// HD/QHD bitrate tiers for crisp molecular rendering
assert.equal(computeVideoBitrate(1280, 720, "auto"), 10_000_000);
assert.equal(computeVideoBitrate(1280, 720, "high"), 16_000_000);
assert.equal(computeVideoBitrate(1920, 1080, "auto"), 18_000_000);
assert.equal(computeVideoBitrate(1920, 1080, "high"), 28_000_000);
assert.equal(computeVideoBitrate(2560, 1440, "auto"), 26_000_000);
assert.equal(computeVideoBitrate(2560, 1440, "high"), 40_000_000);

// 4b. pickWebCodecsH264Config: L4.2 for <=1080p, L5.1 for >1080p, prefer-software fallback
const seen1080 = [];
const wc1080 = await pickWebCodecsH264Config(1920, 1080, 30, 18_000_000, async (cfg) => {{
  seen1080.push(cfg);
  return {{ supported: cfg.codec === "avc1.64002A" && cfg.hardwareAcceleration === "no-preference", config: cfg }};
}});
assert.ok(wc1080);
assert.equal(wc1080.codec, "avc1.64002A");
assert.equal(wc1080.hardwareAcceleration, "no-preference");
assert.deepEqual(wc1080.config.avc, {{ format: "avc" }});
assert.equal(wc1080.config.bitrateMode, "variable");
assert.equal(wc1080.config.latencyMode, "quality");
assert.equal(seen1080.length, 1);

const wcBigSw = await pickWebCodecsH264Config(2560, 1440, 30, 26_000_000, async (cfg) => {{
  const ok = cfg.codec === "avc1.4D0033" && cfg.hardwareAcceleration === "prefer-software";
  return {{ supported: ok, config: cfg }};
}});
assert.ok(wcBigSw);
assert.equal(wcBigSw.codec, "avc1.4D0033");
assert.equal(wcBigSw.hardwareAcceleration, "prefer-software");
assert.equal(wcBigSw.config.width, 2560);
assert.equal(wcBigSw.config.height, 1440);

const wcNone = await pickWebCodecsH264Config(1920, 1080, 30, 18_000_000, async () => ({{ supported: false }}));
assert.equal(wcNone, null);

// 5. composeExportCanvas with mock 2D context
const calls = [];
const mockCtx = {{
  font: "",
  fillStyle: "",
  strokeStyle: "",
  lineWidth: 1,
  textAlign: "",
  textBaseline: "",
  clearRect: (...a) => calls.push(["clearRect", ...a]),
  drawImage: (...a) => calls.push(["drawImage", ...a]),
  save: () => calls.push(["save"]),
  restore: () => calls.push(["restore"]),
  beginPath: () => calls.push(["beginPath"]),
  moveTo: () => {{}},
  lineTo: () => {{}},
  quadraticCurveTo: () => {{}},
  closePath: () => {{}},
  fill: () => calls.push(["fill"]),
  stroke: () => calls.push(["stroke"]),
  measureText: (t) => ({{ width: t.length * 8 }}),
  fillText: (t, ...a) => calls.push(["fillText", t, ...a]),
}};
composeExportCanvas(mockCtx, {{}}, 1920, 1080, {{
  axisLabels: [{{ label: "X", x: 50, y: 50, color: "#f00" }}],
  includeLabels: true,
  labels: [{{ x: 400, y: 300, kind: "bond", text: "1.84 \\u00c5" }}],
  includeTimestamp: true,
  frameInfo: {{ index: 7, timestep: 700 }},
  isLightTheme: false,
  transparentBackground: false,
}});
assert.equal(calls[0][0], "clearRect");
assert.equal(calls[1][0], "drawImage");
const texts = calls.filter((c) => c[0] === "fillText").map((c) => c[1]);
assert.ok(texts.includes("X"));
assert.ok(texts.includes("1.84 \\u00c5"));
assert.ok(texts.some((t) => t.includes("Frame 7 | t = 700")));
"""
    proc = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"SPEC 04 export.js test failed:\n{proc.stdout}\n{proc.stderr}"


def test_web_mp4muxer_iso_bmff_structure() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not found in PATH")

    muxer_url = (WEB_DIR / "mp4muxer.js").resolve().as_uri()
    script = f"""
import assert from "node:assert/strict";
import {{ Mp4Muxer }} from {muxer_url!r};

function readType(bytes, offset) {{
  return String.fromCharCode(bytes[offset], bytes[offset + 1], bytes[offset + 2], bytes[offset + 3]);
}}

function parseBoxes(bytes, start, end) {{
  const out = [];
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let pos = start;
  while (pos < end) {{
    assert.ok(pos + 8 <= end, `Truncated box header at ${{pos}}`);
    const size = dv.getUint32(pos, false);
    const type = readType(bytes, pos + 4);
    assert.ok(size >= 8 && pos + size <= end, `Invalid box ${{type}} size ${{size}} at ${{pos}} (end=${{end}})`);
    out.push({{ type, offset: pos, size, dataStart: pos + 8, end: pos + size }});
    pos += size;
  }}
  assert.equal(pos, end, "Boxes did not exactly tile parent range");
  return out;
}}

function findBox(list, type) {{
  const found = list.find((b) => b.type === type);
  assert.ok(found, `Missing ISO BMFF box '${{type}}'`);
  return found;
}}

// Build synthetic 30-frame 30 FPS MP4 (exact duration 1000 ms)
const width = 1280;
const height = 720;
const fps = 30;
const frameCount = 30;
const fakeAvccDesc = new Uint8Array([0x01, 0x64, 0x00, 0x2a, 0xff, 0xe1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x2a, 0x01, 0x00, 0x02, 0x68, 0xee]);

const muxer = new Mp4Muxer({{ width, height, fps, description: fakeAvccDesc }});
const expectedSamples = [];
for (let i = 0; i < frameCount; i++) {{
  const len = 12 + (i % 7) * 5;
  const sample = new Uint8Array(len);
  const sdv = new DataView(sample.buffer);
  sdv.setUint32(0, len - 4, false); // AVCC length prefix
  sample[4] = i % 15 === 0 ? 0x65 : 0x41;
  for (let j = 5; j < len; j++) {{
    sample[j] = (i * 31 + j * 7) & 0xff;
  }}
  expectedSamples.push(sample);
  muxer.addSample(sample, i % 15 === 0);
}}
assert.equal(muxer.sampleCount, frameCount);

const mp4 = muxer.finalize();
const dv = new DataView(mp4.buffer, mp4.byteOffset, mp4.byteLength);

// Top-level boxes: ftyp, mdat, moov
const top = parseBoxes(mp4, 0, mp4.byteLength);
assert.deepEqual(top.map((b) => b.type), ["ftyp", "mdat", "moov"]);

const ftyp = top[0];
assert.equal(readType(mp4, ftyp.dataStart), "isom");
assert.equal(dv.getUint32(ftyp.dataStart + 4, false), 0x200);
const brands = [
  readType(mp4, ftyp.dataStart + 8),
  readType(mp4, ftyp.dataStart + 12),
  readType(mp4, ftyp.dataStart + 16),
  readType(mp4, ftyp.dataStart + 20),
];
assert.deepEqual(brands, ["isom", "iso2", "avc1", "mp41"]);

const mdat = top[1];
assert.equal(mdat.dataStart, ftyp.size + 8);

const moovChildren = parseBoxes(mp4, top[2].dataStart, top[2].end);
const mvhd = findBox(moovChildren, "mvhd");
assert.equal(mp4[mvhd.dataStart], 0); // version 0
assert.equal(dv.getUint32(mvhd.dataStart + 12, false), 1000); // timescale
assert.equal(dv.getUint32(mvhd.dataStart + 16, false), 1000); // exact 1000 ms duration
assert.equal(dv.getUint32(mvhd.dataStart + 96, false), 2); // next_track_ID

const trak = findBox(moovChildren, "trak");
const trakChildren = parseBoxes(mp4, trak.dataStart, trak.end);
const tkhd = findBox(trakChildren, "tkhd");
assert.equal(dv.getUint32(tkhd.dataStart, false), 0x00000003); // v0 + flags 3
assert.equal(dv.getUint32(tkhd.dataStart + 12, false), 1); // track_ID
assert.equal(dv.getUint32(tkhd.dataStart + 20, false), 1000); // duration
assert.equal(dv.getUint32(tkhd.dataStart + 76, false), width << 16);
assert.equal(dv.getUint32(tkhd.dataStart + 80, false), height << 16);

const mdia = findBox(trakChildren, "mdia");
const mdiaChildren = parseBoxes(mp4, mdia.dataStart, mdia.end);
const mdhd = findBox(mdiaChildren, "mdhd");
assert.equal(dv.getUint32(mdhd.dataStart + 12, false), 30000); // fps * 1000
assert.equal(dv.getUint32(mdhd.dataStart + 16, false), 30000); // sampleCount * 1000

const hdlr = findBox(mdiaChildren, "hdlr");
assert.equal(readType(mp4, hdlr.dataStart + 8), "vide");

const minf = findBox(mdiaChildren, "minf");
const minfChildren = parseBoxes(mp4, minf.dataStart, minf.end);
assert.equal(dv.getUint32(findBox(minfChildren, "vmhd").dataStart, false), 1);
const dinf = findBox(minfChildren, "dinf");
const dref = findBox(parseBoxes(mp4, dinf.dataStart, dinf.end), "dref");
const urlBox = findBox(parseBoxes(mp4, dref.dataStart + 8, dref.end), "url ");
assert.equal(dv.getUint32(urlBox.dataStart, false), 1);

const stbl = findBox(minfChildren, "stbl");
const stblChildren = parseBoxes(mp4, stbl.dataStart, stbl.end);

// stsd -> avc1 -> avcC
const stsd = findBox(stblChildren, "stsd");
assert.equal(dv.getUint32(stsd.dataStart + 4, false), 1);
const avc1 = findBox(parseBoxes(mp4, stsd.dataStart + 8, stsd.end), "avc1");
assert.equal(dv.getUint16(avc1.dataStart + 24, false), width);
assert.equal(dv.getUint16(avc1.dataStart + 26, false), height);
assert.equal(dv.getUint16(avc1.dataStart + 74, false), 24);
const avcC = findBox(parseBoxes(mp4, avc1.dataStart + 78, avc1.end), "avcC");
assert.deepEqual(mp4.subarray(avcC.dataStart, avcC.end), fakeAvccDesc);

// stts: single entry (30, 1000)
const stts = findBox(stblChildren, "stts");
assert.equal(dv.getUint32(stts.dataStart + 4, false), 1);
assert.equal(dv.getUint32(stts.dataStart + 8, false), frameCount);
assert.equal(dv.getUint32(stts.dataStart + 12, false), 1000);

// stss: 1-based keyframes [1, 16]
const stss = findBox(stblChildren, "stss");
assert.equal(dv.getUint32(stss.dataStart + 4, false), 2);
assert.equal(dv.getUint32(stss.dataStart + 8, false), 1);
assert.equal(dv.getUint32(stss.dataStart + 12, false), 16);

// stsc: (1, 1, 1)
const stsc = findBox(stblChildren, "stsc");
assert.equal(dv.getUint32(stsc.dataStart + 4, false), 1);
assert.equal(dv.getUint32(stsc.dataStart + 8, false), 1);
assert.equal(dv.getUint32(stsc.dataStart + 12, false), 1);
assert.equal(dv.getUint32(stsc.dataStart + 16, false), 1);

// stsz + stco: exact lengths and exact byte-for-byte offsets inside mdat
const stsz = findBox(stblChildren, "stsz");
assert.equal(dv.getUint32(stsz.dataStart + 4, false), 0);
assert.equal(dv.getUint32(stsz.dataStart + 8, false), frameCount);

const stco = findBox(stblChildren, "stco");
assert.equal(dv.getUint32(stco.dataStart + 4, false), frameCount);

for (let i = 0; i < frameCount; i++) {{
  const sampleSize = dv.getUint32(stsz.dataStart + 12 + i * 4, false);
  const offset = dv.getUint32(stco.dataStart + 8 + i * 4, false);
  assert.equal(sampleSize, expectedSamples[i].byteLength);
  assert.ok(offset >= mdat.dataStart && offset + sampleSize <= mdat.end);
  assert.deepEqual(mp4.subarray(offset, offset + sampleSize), expectedSamples[i]);
}}

// Validation errors
const emptyMuxer = new Mp4Muxer({{ width: 640, height: 360, fps: 30, description: fakeAvccDesc }});
assert.throws(() => emptyMuxer.finalize());
const noDescMuxer = new Mp4Muxer({{ width: 640, height: 360, fps: 30 }});
noDescMuxer.addSample(new Uint8Array([1, 2, 3, 4]), true);
assert.throws(() => noDescMuxer.finalize());
"""
    proc = subprocess.run(
        [node, "--input-type=module"],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, f"Mp4Muxer test failed:\n{proc.stdout}\n{proc.stderr}"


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
