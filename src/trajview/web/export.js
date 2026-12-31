// Pure client-side Screenshot (PNG) and Video (MP4/WebM) export helpers.

export const SCREENSHOT_PRESETS = {
  viewport: { id: "viewport", label: "Viewport", width: null, height: null },
  "1080p": { id: "1080p", label: "1920\u00d71080", width: 1920, height: 1080 },
  "1440p": { id: "1440p", label: "2560\u00d71440", width: 2560, height: 1440 },
  "4k": { id: "4k", label: "3840\u00d72160 (4K)", width: 3840, height: 2160 },
};

export const VIDEO_PRESETS = {
  viewport: { id: "viewport", label: "Viewport", width: null, height: null },
  "720p": { id: "720p", label: "1280\u00d7720", width: 1280, height: 720 },
  "1080p": { id: "1080p", label: "1920\u00d71080", width: 1920, height: 1080 },
};

export const EXPORT_PREFETCH_BUDGET_BYTES = 48 * 1024 * 1024;

const VIDEO_MIME_CANDIDATES = [
  { mimeType: "video/mp4;codecs=avc1.64002A", extension: "mp4", label: "MP4 (H.264 High L4.2)" },
  { mimeType: "video/mp4;codecs=avc1.42E02A", extension: "mp4", label: "MP4 (H.264 Baseline L4.2)" },
  { mimeType: "video/mp4;codecs=avc1", extension: "mp4", label: "MP4 (H.264)" },
  { mimeType: "video/mp4", extension: "mp4", label: "MP4" },
  { mimeType: "video/webm;codecs=vp9", extension: "webm", label: "WebM (VP9)" },
  { mimeType: "video/webm;codecs=vp8", extension: "webm", label: "WebM (VP8)" },
  { mimeType: "video/webm", extension: "webm", label: "WebM" },
];

/**
 * Clamp target dimensions proportionally inside GPU max dimensions and enforce even sizes for video.
 */
export function resolveExportDimensions(
  presetId,
  kind,
  viewportWidth,
  viewportHeight,
  maxDims = null,
) {
  const table = kind === "video" ? VIDEO_PRESETS : SCREENSHOT_PRESETS;
  const preset = table[presetId] || table.viewport;

  let width = preset.width !== null ? preset.width : Math.max(2, Math.round(viewportWidth || 1280));
  let height = preset.height !== null ? preset.height : Math.max(2, Math.round(viewportHeight || 720));
  let clamped = false;

  if (maxDims) {
    const maxW = Math.max(2, Math.floor(maxDims.maxWidth || width));
    const maxH = Math.max(2, Math.floor(maxDims.maxHeight || height));
    if (width > maxW || height > maxH) {
      const scale = Math.min(maxW / width, maxH / height);
      width = Math.max(2, Math.floor(width * scale));
      height = Math.max(2, Math.floor(height * scale));
      clamped = true;
    }
  }

  if (kind === "video") {
    // H.264 encoders require even width and height.
    width = Math.max(2, width & ~1);
    height = Math.max(2, height & ~1);
  } else {
    width = Math.max(1, Math.floor(width));
    height = Math.max(1, Math.floor(height));
  }

  return { width, height, clamped };
}

/**
 * Build a deterministic ordered list of frame indices (forward or reverse) for video export.
 */
export function buildExportFrameList(start, end, stride, totalFrames, fps = 30) {
  const total = Math.max(0, Math.floor(Number(totalFrames) || 0));
  const cleanStride = Math.max(1, Math.floor(Number(stride) || 1));
  const cleanFps = Math.max(1, Math.min(60, Number(fps) || 30));

  if (total === 0) {
    return {
      frames: [],
      start: 0,
      end: 0,
      stride: cleanStride,
      direction: 1,
      estimatedDurationSec: 0,
    };
  }

  const maxIdx = total - 1;
  const s = Math.max(0, Math.min(maxIdx, Math.floor(Number(start) || 0)));
  const e = Math.max(0, Math.min(maxIdx, Math.floor(Number(end) || 0)));
  const direction = s <= e ? 1 : -1;

  const frames = [];
  if (direction > 0) {
    for (let idx = s; idx <= e; idx += cleanStride) {
      frames.push(idx);
    }
  } else {
    for (let idx = s; idx >= e; idx -= cleanStride) {
      frames.push(idx);
    }
  }

  return {
    frames,
    start: s,
    end: e,
    stride: cleanStride,
    direction,
    estimatedDurationSec: frames.length / cleanFps,
  };
}

function _resolveMimeChecker(isTypeSupported) {
  if (typeof isTypeSupported === "function") {
    return isTypeSupported;
  }
  if (
    typeof globalThis !== "undefined" &&
    typeof globalThis.MediaRecorder !== "undefined" &&
    typeof globalThis.MediaRecorder.isTypeSupported === "function"
  ) {
    return (mime) => globalThis.MediaRecorder.isTypeSupported(mime);
  }
  return null;
}

/**
 * Negotiate best supported MediaRecorder MIME type (HD-capable MP4 H.264 preferred, WebM fallback).
 * Supports explicit preferredFormat: "auto" | "mp4" | "webm".
 */
export function pickVideoMimeType(isTypeSupported = null, preferredFormat = "auto") {
  let checkerArg = isTypeSupported;
  let format = preferredFormat;
  if (typeof isTypeSupported === "string") {
    format = isTypeSupported;
    checkerArg = null;
  }
  const checker = _resolveMimeChecker(checkerArg);
  if (!checker) {
    return null;
  }

  const wanted = format === "mp4" || format === "webm" ? format : "auto";
  for (const candidate of VIDEO_MIME_CANDIDATES) {
    if (wanted !== "auto" && candidate.extension !== wanted) {
      continue;
    }
    try {
      if (checker(candidate.mimeType)) {
        return { ...candidate };
      }
    } catch {
      // Ignore probe errors and try next MIME candidate.
    }
  }
  return null;
}

/**
 * Probe available video export format choices for the UI selector.
 */
export function getAvailableVideoFormats(isTypeSupported = null) {
  const checker = _resolveMimeChecker(isTypeSupported);
  if (!checker) {
    return { auto: null, mp4: null, webm: null };
  }
  return {
    auto: pickVideoMimeType(checker, "auto"),
    mp4: pickVideoMimeType(checker, "mp4"),
    webm: pickVideoMimeType(checker, "webm"),
  };
}

/**
 * Return true if preloading `frameCount` frames fits safely within `budgetBytes`.
 */
export function canPreloadExportFrames(
  frameCount,
  estimatedFrameBytes,
  budgetBytes = EXPORT_PREFETCH_BUDGET_BYTES,
) {
  const count = Math.max(0, Math.floor(Number(frameCount) || 0));
  if (count === 0) return true;
  const perFrame = Math.max(0, Number(estimatedFrameBytes) || 0);
  if (perFrame === 0) return true;
  return count * perFrame <= Math.max(0, Number(budgetBytes) || 0);
}

/**
 * Sanitize base trajectory filename and produce a readable PNG or video export filename.
 */
export function buildExportFilename(baseFilename, kind, meta = {}) {
  const rawName = String(baseFilename || "trajectory").split(/[\\/]/).pop() || "trajectory";
  const dotIdx = rawName.lastIndexOf(".");
  const stem = dotIdx > 0 ? rawName.slice(0, dotIdx) : rawName;
  const safeBase = stem.replace(/[^a-zA-Z0-9._-]/g, "_").replace(/_+/g, "_").replace(/^_|_$/g, "") || "trajectory";

  if (kind === "video") {
    const start = Math.max(0, Math.floor(Number(meta.start) || 0));
    const end = Math.max(0, Math.floor(Number(meta.end) || 0));
    const stride = Math.max(1, Math.floor(Number(meta.stride) || 1));
    const fps = Math.max(1, Math.floor(Number(meta.fps) || 30));
    const ext = String(meta.extension || "mp4").replace(/[^a-zA-Z0-9]/g, "").toLowerCase() || "mp4";
    return `${safeBase}_f${start}-${end}_s${stride}_${fps}fps.${ext}`;
  }

  const frame = Math.max(0, Math.floor(Number(meta.frame) || 0));
  const width = Math.max(1, Math.floor(Number(meta.width) || 1));
  const height = Math.max(1, Math.floor(Number(meta.height) || 1));
  return `${safeBase}_f${frame}_${width}x${height}.png`;
}

const WEBCODECS_H264_L42 = ["avc1.64002A", "avc1.4D002A", "avc1.42E02A"];
const WEBCODECS_H264_L51 = ["avc1.640033", "avc1.4D0033", "avc1.42E033"];

/**
 * Return true if the browser exposes WebCodecs VideoEncoder and VideoFrame.
 */
export function isWebCodecsSupported() {
  return (
    typeof globalThis !== "undefined" &&
    typeof globalThis.VideoEncoder === "function" &&
    typeof globalThis.VideoEncoder.isConfigSupported === "function" &&
    typeof globalThis.VideoFrame === "function"
  );
}

/**
 * Pick the best supported WebCodecs H.264 (AVCC) VideoEncoder configuration.
 * Uses Level 4.2 for <= 1920x1080 and Level 5.1 for larger frames (e.g., high-DPI viewport).
 * Tries hardwareAcceleration "no-preference" first, then "prefer-software".
 */
export async function pickWebCodecsH264Config(
  width,
  height,
  fps,
  bitrate,
  isConfigSupported = null,
) {
  const checker =
    typeof isConfigSupported === "function"
      ? isConfigSupported
      : isWebCodecsSupported()
        ? (cfg) => globalThis.VideoEncoder.isConfigSupported(cfg)
        : null;
  if (!checker) {
    return null;
  }

  const evenWidth = Math.max(2, Math.floor(Number(width) || 1280) & ~1);
  const evenHeight = Math.max(2, Math.floor(Number(height) || 720) & ~1);
  const cleanFps = Math.max(1, Math.min(60, Number(fps) || 30));
  const cleanBitrate = Math.max(500_000, Math.round(Number(bitrate) || 10_000_000));
  const codecs =
    evenWidth * evenHeight <= 1920 * 1080 ? WEBCODECS_H264_L42 : WEBCODECS_H264_L51;

  for (const hardwareAcceleration of ["no-preference", "prefer-software"]) {
    for (const codec of codecs) {
      const candidate = {
        codec,
        width: evenWidth,
        height: evenHeight,
        bitrate: cleanBitrate,
        framerate: cleanFps,
        hardwareAcceleration,
        avc: { format: "avc" },
        bitrateMode: "variable",
        latencyMode: "quality",
      };
      try {
        const res = await checker(candidate);
        if (res && res.supported) {
          const finalCfg = res.config
            ? {
                ...candidate,
                ...res.config,
                avc: res.config.avc || candidate.avc,
              }
            : candidate;
          return {
            codec,
            hardwareAcceleration,
            config: finalCfg,
          };
        }
      } catch {
        // Ignore unsupported candidate errors and try the next profile.
      }
    }
  }
  return null;
}

export function computeVideoBitrate(width, height, quality = "auto") {
  const pixels = Math.max(1, width * height);
  const isHigh = quality === "high";
  if (pixels > 1920 * 1080) {
    return isHigh ? 40_000_000 : 26_000_000;
  }
  if (pixels >= 1920 * 1080) {
    return isHigh ? 28_000_000 : 18_000_000;
  }
  return isHigh ? 16_000_000 : 10_000_000;
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  const rad = Math.min(r, w * 0.5, h * 0.5);
  ctx.beginPath();
  ctx.moveTo(x + rad, y);
  ctx.lineTo(x + w - rad, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + rad);
  ctx.lineTo(x + w, y + h - rad);
  ctx.quadraticCurveTo(x + w, y + h, x + w - rad, y + h);
  ctx.lineTo(x + rad, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - rad);
  ctx.lineTo(x, y + rad);
  ctx.quadraticCurveTo(x, y, x + rad, y);
  ctx.closePath();
}

/**
 * Composite WebGL2 frame synchronously onto a 2D canvas with scaled axis labels,
 * optional atom/bond labels, and optional frame/timestep pill overlay.
 */
export function composeExportCanvas(ctx, glCanvas, width, height, opts = {}) {
  ctx.clearRect(0, 0, width, height);
  ctx.drawImage(glCanvas, 0, 0, width, height);

  const scale = Math.max(0.75, Math.min(width, height) / 720);
  const monoFont = 'ui-monospace, SFMono-Regular, Menlo, Consolas, monospace';

  // Scaled XYZ axis triad labels
  if (opts.axisLabels && opts.axisLabels.length > 0) {
    const fontSize = Math.round(12 * scale);
    ctx.save();
    ctx.font = `700 ${fontSize}px ${monoFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const item of opts.axisLabels) {
      ctx.fillStyle = "rgba(0, 0, 0, 0.72)";
      ctx.fillText(item.label, item.x + 1, height - item.y + 1);
      ctx.fillStyle = item.color;
      ctx.fillText(item.label, item.x, height - item.y);
    }
    ctx.restore();
  }

  // Optional 2D labels (selected atom ID + monitored bond distances)
  if (opts.includeLabels && opts.labels && opts.labels.length > 0) {
    const fontSize = Math.round(13 * scale);
    const padX = Math.round(6 * scale);
    const padY = Math.round(3 * scale);
    ctx.save();
    ctx.font = `700 ${fontSize}px ${monoFont}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";

    for (const lbl of opts.labels) {
      const metrics = ctx.measureText(lbl.text);
      const boxW = metrics.width + padX * 2;
      const boxH = fontSize + padY * 2;
      const cy = lbl.kind === "bond" ? lbl.y : lbl.y - boxH * 0.9;
      const bx = lbl.x - boxW * 0.5;
      const by = cy - boxH * 0.5;

      const isBond = lbl.kind === "bond";
      const isPending = lbl.kind === "pending";
      const borderColor = isBond
        ? "rgba(56, 217, 169, 0.9)"
        : isPending
          ? "rgba(255, 146, 43, 0.95)"
          : "rgba(255, 212, 59, 0.9)";
      const textColor = isBond ? "#63e6be" : isPending ? "#ffa94d" : "#ffd43b";

      drawRoundedRect(ctx, bx, by, boxW, boxH, Math.round(4 * scale));
      ctx.fillStyle = "rgba(12, 16, 22, 0.86)";
      ctx.fill();
      ctx.lineWidth = Math.max(1, Math.round(scale));
      ctx.strokeStyle = borderColor;
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.fillText(lbl.text, lbl.x, cy);
    }
    ctx.restore();
  }

  // Optional Frame | Timestep corner pill
  if (opts.includeTimestamp && opts.frameInfo) {
    const fi = opts.frameInfo;
    const tStr = fi.timestep !== null && fi.timestep !== undefined ? String(fi.timestep) : "N/A";
    const text = `Frame ${fi.index} | t = ${tStr}`;
    const fontSize = Math.round(13 * scale);
    const padX = Math.round(10 * scale);
    const padY = Math.round(5 * scale);
    const margin = Math.round(14 * scale);

    ctx.save();
    ctx.font = `600 ${fontSize}px ${monoFont}`;
    const metrics = ctx.measureText(text);
    const boxW = metrics.width + padX * 2;
    const boxH = fontSize + padY * 2;
    const bx = width - boxW - margin;
    const by = margin;

    const isLight = Boolean(opts.isLightTheme && !opts.transparentBackground);
    drawRoundedRect(ctx, bx, by, boxW, boxH, Math.round(5 * scale));
    ctx.fillStyle = isLight ? "rgba(248, 249, 250, 0.88)" : "rgba(12, 16, 22, 0.84)";
    ctx.fill();
    ctx.lineWidth = Math.max(1, Math.round(scale));
    ctx.strokeStyle = isLight ? "rgba(33, 37, 41, 0.25)" : "rgba(116, 192, 252, 0.45)";
    ctx.stroke();

    ctx.fillStyle = isLight ? "#212529" : "#e6edf3";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText(text, bx + padX, by + boxH * 0.5);
    ctx.restore();
  }
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.style.display = "none";
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}
