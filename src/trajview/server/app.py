"""Zero-dependency HTTP server exposing trajectory metadata and TVF1/TVB1 streams."""

from __future__ import annotations

import json
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from trajview import __version__

from .state import (
    DEFAULT_MAX_BATCH_BYTES,
    DEFAULT_MAX_BATCH_FRAMES,
    TrajectoryState,
)

_WEB_DIR = (Path(__file__).resolve().parent.parent / "web").resolve()
_STATIC_MIME_TYPES: dict[str, str] = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".svg": "image/svg+xml",
}

DIAGNOSTIC_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TrajView Diagnostics</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 20px; background: #0f1419; color: #e6edf3; }
  h1 { font-size: 1.25rem; margin-bottom: 0.5rem; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 12px 16px; margin-bottom: 14px; }
  .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 8px; }
  input, button { font: inherit; padding: 5px 10px; border-radius: 4px; border: 1px solid #30363d; background: #0d1117; color: #e6edf3; }
  button { cursor: pointer; background: #1f6feb; border-color: #1f6feb; }
  button:hover { background: #388bfd; }
  pre { margin: 0; white-space: pre-wrap; word-break: break-word; font-size: 0.9rem; line-height: 1.4; }
  .err { color: #ff7b72; }
</style>
</head>
<body>
<h1>TrajView Server Diagnostics (TVF1 / TVB1)</h1>
<div class="card">
  <strong>Trajectory Info (/api/info)</strong>
  <pre id="info">Loading...</pre>
</div>
<div class="card">
  <div class="row">
    <label>Frame: <input id="frameIdx" type="number" value="0" style="width:90px"></label>
    <label>Stride: <input id="strideVal" type="number" value="1" min="1" style="width:70px"></label>
    <button id="btnFetch" type="button">Fetch Frame</button>
    <button id="btnBench" type="button">Benchmark 20 frames</button>
  </div>
  <pre id="output">Ready.</pre>
</div>
<script>
const decoder = new TextDecoder("utf-8");

function readMagic(view, offset) {
  return String.fromCharCode(
    view.getUint8(offset),
    view.getUint8(offset + 1),
    view.getUint8(offset + 2),
    view.getUint8(offset + 3)
  );
}

function decodeTVF1(buffer, byteOffset = 0, byteLength = buffer.byteLength - byteOffset) {
  const view = new DataView(buffer, byteOffset, byteLength);
  if (byteLength < 8 || readMagic(view, 0) !== "TVF1") {
    throw new Error("Invalid TVF1 magic or truncated buffer");
  }
  const headerLen = view.getUint32(4, true);
  let pos = 8;
  const headerBytes = new Uint8Array(buffer, byteOffset + pos, headerLen);
  const header = JSON.parse(decoder.decode(headerBytes));
  pos += headerLen;

  let boxOrigin = null;
  let boxMatrix = null;
  if (header.has_box) {
    boxOrigin = new Float32Array(buffer, byteOffset + pos, 3);
    pos += 12;
    boxMatrix = new Float32Array(buffer, byteOffset + pos, 9);
    pos += 36;
  }

  const nAtoms = header.n_atoms;
  const positions = new Float32Array(buffer, byteOffset + pos, nAtoms * 3);
  pos += nAtoms * 12;

  const speciesIndices = new Uint16Array(buffer, byteOffset + pos, nAtoms);
  pos += nAtoms * 2 + (nAtoms % 2 === 1 ? 2 : 0);

  let atomIds = null;
  if (header.has_atom_ids) {
    atomIds = new Int32Array(buffer, byteOffset + pos, nAtoms);
    pos += nAtoms * 4;
  }

  return { header, boxOrigin, boxMatrix, positions, speciesIndices, atomIds };
}

function decodeTVB1(buffer) {
  const view = new DataView(buffer);
  if (buffer.byteLength < 8 || readMagic(view, 0) !== "TVB1") {
    throw new Error("Invalid TVB1 magic or truncated buffer");
  }
  const nFrames = view.getUint32(4, true);
  const frames = [];
  let pos = 8;
  for (let i = 0; i < nFrames; i++) {
    const frameLen = view.getUint32(pos, true);
    pos += 4;
    frames.push(decodeTVF1(buffer, pos, frameLen));
    pos += frameLen;
  }
  return frames;
}

function fmtVec(arr, offset = 0) {
  return `[${arr[offset].toFixed(4)}, ${arr[offset + 1].toFixed(4)}, ${arr[offset + 2].toFixed(4)}]`;
}

function summarizeFrame(f) {
  const h = f.header;
  const lines = [
    `index=${h.index} timestep=${h.timestep ?? "N/A"} n_atoms=${h.n_atoms} species=[${h.species_table.slice(0, 8).join(", ")}]`,
  ];
  const sampleCount = Math.min(5, h.n_atoms);
  if (sampleCount > 0) {
    lines.push("first coordinates:");
    for (let i = 0; i < sampleCount; i++) {
      const sp = h.species_table[f.speciesIndices[i]] ?? "?";
      const id = f.atomIds ? ` id=${f.atomIds[i]}` : "";
      lines.push(`  [${i}] ${sp}${id} ${fmtVec(f.positions, i * 3)}`);
    }
  }
  if (f.boxOrigin && f.boxMatrix) {
    lines.push(`box_origin: ${fmtVec(f.boxOrigin, 0)}`);
    lines.push(`box_a:      ${fmtVec(f.boxMatrix, 0)}`);
    lines.push(`box_b:      ${fmtVec(f.boxMatrix, 3)}`);
    lines.push(`box_c:      ${fmtVec(f.boxMatrix, 6)}`);
  } else {
    lines.push("box: None");
  }
  return lines.join("\\n");
}

async function loadInfo() {
  const infoEl = document.getElementById("info");
  try {
    const [hRes, iRes] = await Promise.all([
      fetch("/api/health", { cache: "no-store" }),
      fetch("/api/info", { cache: "no-store" }),
    ]);
    const health = await hRes.json();
    const info = await iRes.json();
    infoEl.textContent = JSON.stringify({ health, info }, null, 2);
  } catch (err) {
    infoEl.className = "err";
    infoEl.textContent = "Failed to load info: " + err;
  }
}

document.getElementById("btnFetch").addEventListener("click", async () => {
  const out = document.getElementById("output");
  out.className = "";
  const idx = parseInt(document.getElementById("frameIdx").value || "0", 10);
  try {
    const t0 = performance.now();
    const res = await fetch(`/api/frame/${idx}`, { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    const buf = await res.arrayBuffer();
    const tNet = performance.now() - t0;
    const tDec0 = performance.now();
    const frame = decodeTVF1(buf);
    const tDec = performance.now() - tDec0;
    out.textContent = `TVF1 fetch=${tNet.toFixed(2)} ms decode=${tDec.toFixed(2)} ms bytes=${buf.byteLength}\\n` + summarizeFrame(frame);
  } catch (err) {
    out.className = "err";
    out.textContent = String(err);
  }
});

document.getElementById("btnBench").addEventListener("click", async () => {
  const out = document.getElementById("output");
  out.className = "";
  const start = Math.max(0, parseInt(document.getElementById("frameIdx").value || "0", 10));
  const stride = Math.max(1, parseInt(document.getElementById("strideVal").value || "1", 10));
  try {
    const t0 = performance.now();
    const res = await fetch(`/api/frames?start=${start}&count=20&stride=${stride}`, { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}: ${await res.text()}`);
    }
    const buf = await res.arrayBuffer();
    const tNet = performance.now() - t0;
    const tDec0 = performance.now();
    const frames = decodeTVB1(buf);
    const tDec = performance.now() - tDec0;
    const mb = (buf.byteLength / (1024 * 1024)).toFixed(3);
    const summary = frames.length > 0 ? "\\n" + summarizeFrame(frames[0]) : "";
    out.textContent = `TVB1 frames=${frames.length} fetch=${tNet.toFixed(2)} ms decode=${tDec.toFixed(2)} ms bytes=${buf.byteLength} (${mb} MiB)${summary}`;
  } catch (err) {
    out.className = "err";
    out.textContent = String(err);
  }
});

loadInfo();
</script>
</body>
</html>
"""

_DIAGNOSTIC_HTML_BYTES = DIAGNOSTIC_HTML.encode("utf-8")


class TrajViewHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying shared TrajectoryState."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        state: TrajectoryState,
        quiet: bool = False,
    ) -> None:
        self.state = state
        self.quiet = quiet
        super().__init__(server_address, TrajViewRequestHandler)


class TrajViewRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving JSON metadata, TVF1/TVB1 payloads, and diagnostics."""

    server: TrajViewHTTPServer
    protocol_version = "HTTP/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        if not self.server.quiet:
            super().log_message(format, *args)

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            if body:
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(
        self,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", body, extra_headers)

    def _send_error_json(
        self,
        status: int,
        message: str,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self._send_json(status, {"error": message}, extra_headers=extra_headers)

    def _send_method_not_allowed(self) -> None:
        self._send_error_json(
            405,
            f"Method {self.command} not allowed",
            extra_headers={"Allow": "GET"},
        )

    def _parse_int_param(
        self, params: dict[str, list[str]], name: str, default: int
    ) -> int:
        raw_values = params.get(name)
        if not raw_values:
            return default
        raw = raw_values[0].strip()
        try:
            return int(raw)
        except ValueError as exc:
            raise ValueError(f"Query parameter {name!r} must be an integer, got {raw!r}") from exc

    def _serve_static(self, raw_rel: str) -> None:
        if not raw_rel or raw_rel.startswith("/") or "\\" in raw_rel or "\x00" in raw_rel:
            self._send_error_json(403, "Forbidden")
            return
        decoded = urllib.parse.unquote(raw_rel)
        if not decoded or decoded.startswith("/") or "\\" in decoded or "\x00" in decoded:
            self._send_error_json(403, "Forbidden")
            return
        parts = decoded.split("/")
        if any(part in ("", ".", "..") or ":" in part for part in parts):
            self._send_error_json(403, "Forbidden")
            return

        candidate = (_WEB_DIR / decoded).resolve(strict=False)
        if candidate == _WEB_DIR or not candidate.is_relative_to(_WEB_DIR):
            self._send_error_json(403, "Forbidden")
            return

        mime = _STATIC_MIME_TYPES.get(candidate.suffix.lower())
        if mime is None or not candidate.is_file():
            self._send_error_json(404, f"Static file not found: {decoded}")
            return

        try:
            body = candidate.read_bytes()
        except OSError as exc:
            self._send_error_json(500, f"Failed to read static asset: {exc}")
            return
        self._send_bytes(200, mime, body)

    def do_GET(self) -> None:  # noqa: N802
        try:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path

            if path == "/":
                index_file = _WEB_DIR / "index.html"
                if not index_file.is_file():
                    self._send_error_json(404, "Viewer frontend not found")
                    return
                self._send_bytes(200, "text/html; charset=utf-8", index_file.read_bytes())
                return

            if path == "/diagnostics":
                self._send_bytes(200, "text/html; charset=utf-8", _DIAGNOSTIC_HTML_BYTES)
                return

            if path.startswith("/static/"):
                self._serve_static(path[len("/static/") :])
                return

            if path == "/api/health":
                self._send_json(200, {"status": "ok", "version": __version__})
                return

            if path == "/api/info":
                self._send_json(200, self.server.state.get_info_dict())
                return

            if path.startswith("/api/frame/"):
                raw_idx = path[len("/api/frame/") :]
                if not raw_idx or "/" in raw_idx:
                    self._send_error_json(404, f"Unknown endpoint: {path}")
                    return
                try:
                    idx = int(raw_idx)
                except ValueError:
                    self._send_error_json(
                        400, f"Invalid frame index {raw_idx!r}: expected an integer"
                    )
                    return
                try:
                    _, frame_bytes = self.server.state.get_frame_bytes(idx)
                except IndexError as exc:
                    self._send_error_json(404, str(exc))
                    return
                self._send_bytes(200, "application/octet-stream", frame_bytes)
                return

            if path == "/api/frames":
                params = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                try:
                    start = self._parse_int_param(params, "start", 0)
                    count = self._parse_int_param(params, "count", 1)
                    stride = self._parse_int_param(params, "stride", 1)
                    batch_bytes = self.server.state.get_batch_bytes(
                        start=start,
                        count=count,
                        stride=stride,
                        max_batch_frames=DEFAULT_MAX_BATCH_FRAMES,
                        max_batch_bytes=DEFAULT_MAX_BATCH_BYTES,
                    )
                except ValueError as exc:
                    self._send_error_json(400, str(exc))
                    return
                self._send_bytes(200, "application/octet-stream", batch_bytes)
                return

            self._send_error_json(404, f"Not found: {path}")
        except Exception as exc:
            self._send_error_json(500, f"Internal server error: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_PUT(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_DELETE(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_PATCH(self) -> None:  # noqa: N802
        self._send_method_not_allowed()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_method_not_allowed()


def create_server(
    state: TrajectoryState,
    host: str = "127.0.0.1",
    port: int = 8765,
    quiet: bool = False,
) -> TrajViewHTTPServer:
    """Create a configured TrajViewHTTPServer bound to host:port (default 127.0.0.1:8765)."""
    return TrajViewHTTPServer((host, port), state=state, quiet=quiet)
