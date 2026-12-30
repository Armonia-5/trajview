// Main orchestrator for the TrajView WebGL2 molecular trajectory viewer.

import { buildDynamicBonds } from "./bonds.js";
import { FrameCache } from "./cache.js";
import { OrbitCamera } from "./camera.js";
import {
  buildBoxWireframeSegments,
  buildSceneAtoms,
  computeBounds,
  countSupercellReplicas,
  isBoxValid,
} from "./pbc.js";
import {
  PRESETS,
  applyPresetToSpeciesConfig,
  createSpeciesConfigMap,
  ensureSpeciesInConfig,
  hexToRgb01,
  naturalSortSpecies,
} from "./presets.js";
import { MolecularRenderer } from "./renderer.js";

const el = (id) => document.getElementById(id);

const ui = {
  metaFile: el("metaFile"),
  metaFormat: el("metaFormat"),
  metaAtoms: el("metaAtoms"),
  statusBadge: el("statusBadge"),
  metaPerf: el("metaPerf"),
  btnDepthCue: el("btnDepthCue"),
  btnTheme: el("btnTheme"),
  btnResetCam: el("btnResetCam"),
  btnToggleSidebar: el("btnToggleSidebar"),
  sidebar: el("sidebar"),
  viewport: el("viewport"),
  canvas: el("glCanvas"),
  banner: el("banner"),
  fatalError: el("fatalError"),
  lblX: el("lblX"),
  lblY: el("lblY"),
  lblZ: el("lblZ"),

  presetSelect: el("presetSelect"),
  chkVdw: el("chkVdw"),
  vdwRadiusRange: el("vdwRadiusRange"),
  vdwRadiusNum: el("vdwRadiusNum"),
  chkBonds: el("chkBonds"),
  bondCutoffRange: el("bondCutoffRange"),
  bondCutoffNum: el("bondCutoffNum"),
  bondRadiusRange: el("bondRadiusRange"),
  bondRadiusNum: el("bondRadiusNum"),
  bondStats: el("bondStats"),
  chkBox: el("chkBox"),

  pbcNote: el("pbcNote"),
  pbcControls: el("pbcControls"),
  chkWrap: el("chkWrap"),
  chkDimImages: el("chkDimImages"),
  shiftARange: el("shiftARange"),
  shiftAVal: el("shiftAVal"),
  shiftBRange: el("shiftBRange"),
  shiftBVal: el("shiftBVal"),
  shiftCRange: el("shiftCRange"),
  shiftCVal: el("shiftCVal"),
  btnShiftReset: el("btnShiftReset"),
  scAMin: el("scAMin"),
  scAMax: el("scAMax"),
  scBMin: el("scBMin"),
  scBMax: el("scBMax"),
  scCMin: el("scCMin"),
  scCMax: el("scCMax"),
  btnScPlusMinus1: el("btnScPlusMinus1"),
  btnScReset: el("btnScReset"),
  replicaStats: el("replicaStats"),

  speciesList: el("speciesList"),

  btnFirst: el("btnFirst"),
  btnStepBack: el("btnStepBack"),
  btnPlayRev: el("btnPlayRev"),
  btnPause: el("btnPause"),
  btnPlayFwd: el("btnPlayFwd"),
  btnStepFwd: el("btnStepFwd"),
  btnLast: el("btnLast"),
  frameSlider: el("frameSlider"),
  frameInput: el("frameInput"),
  frameReadout: el("frameReadout"),
  readoutTimestep: el("readoutTimestep"),
  readoutAtoms: el("readoutAtoms"),
  selectionReadout: el("selectionReadout"),
  btnFocusAtom: el("btnFocusAtom"),
  strideInput: el("strideInput"),
  fpsInput: el("fpsInput"),
  loopMode: el("loopMode"),
  bufferReadout: el("bufferReadout"),
};

const state = {
  info: null,
  cache: null,
  camera: new OrbitCamera(),
  renderer: null,
  currentFrame: null,
  currentIdx: 0,
  nFrames: 0,

  presetId: "vmdrc",
  speciesConfig: new Map(),
  knownSpecies: new Set(),

  vdwRadius: PRESETS.vmdrc.vdwRadius,
  bondCutoff: PRESETS.vmdrc.bondCutoff,
  bondRadius: PRESETS.vmdrc.bondRadius,
  showVdw: PRESETS.vmdrc.showVdw,
  showBonds: PRESETS.vmdrc.showBonds,
  showBox: true,

  wrap: false,
  dimImages: true,
  shift: [0, 0, 0],
  supercell: { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 },
  lastSceneAtoms: null,
  selectedAtom: null,

  // Playback
  playDir: 0, // -1 rev, 0 paused, +1 fwd
  rockDir: 1,
  stride: 1,
  targetFps: 30,
  loopMode: "loop",
  lastPlayStepMs: 0,
  pendingFrame: false,
  bufferingTarget: null,

  // Render tracking
  needsRender: true,
  lastRenderMs: performance.now(),
  fpsAccumFrames: 0,
  fpsAccumTime: 0,
  effectiveFps: 0,
  bannerTimer: null,
};

function showBanner(message, durationMs = 4000) {
  ui.banner.textContent = message;
  ui.banner.classList.remove("hidden");
  if (state.bannerTimer !== null) {
    clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  if (durationMs > 0) {
    state.bannerTimer = setTimeout(() => {
      ui.banner.classList.add("hidden");
      state.bannerTimer = null;
    }, durationMs);
  }
}

function clearBanner() {
  if (state.bannerTimer !== null) {
    clearTimeout(state.bannerTimer);
    state.bannerTimer = null;
  }
  ui.banner.classList.add("hidden");
}

function showFatal(message) {
  ui.fatalError.textContent = message;
  ui.fatalError.classList.remove("hidden");
}

function updatePerfReadout() {
  const stats = state.cache ? state.cache.getStats() : { frames: 0, mib: 0, inFlight: 0 };
  const fpsStr = state.effectiveFps > 0 ? state.effectiveFps.toFixed(0) : "--";
  const fetchTag = stats.inFlight > 0 ? " *" : "";
  ui.metaPerf.textContent = `FPS: ${fpsStr} | Cache: ${stats.frames} (${stats.mib.toFixed(1)} MiB)${fetchTag}`;
  ui.bufferReadout.textContent = `Buf: ${stats.frames}${fetchTag}`;

  if (state.bufferingTarget !== null) {
    ui.statusBadge.textContent = `Buffering #${state.bufferingTarget}...`;
    ui.statusBadge.classList.remove("hidden");
    ui.statusBadge.classList.add("active");
  } else if (stats.inFlight > 0) {
    ui.statusBadge.textContent = "Prefetching...";
    ui.statusBadge.classList.remove("hidden");
    ui.statusBadge.classList.remove("active");
  } else {
    ui.statusBadge.classList.add("hidden");
    ui.statusBadge.classList.remove("active");
  }
}

function updateSelectionReadout() {
  const sel = state.selectedAtom;
  if (!sel) {
    ui.selectionReadout.textContent = "Sel: none (click atom)";
    ui.btnFocusAtom.disabled = true;
    if (state.renderer) state.renderer.uploadSelectionMarker(null, 0);
    return;
  }
  const [x, y, z] = sel.position;
  const [ia, ib, ic] = sel.replica;
  const repTag = ia !== 0 || ib !== 0 || ic !== 0 ? ` [${ia},${ib},${ic}]` : "";
  ui.selectionReadout.textContent = `Sel: id=${sel.atomId} ${sel.species}${repTag} (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)})`;
  ui.btnFocusAtom.disabled = false;
  if (state.renderer) {
    state.renderer.uploadSelectionMarker(sel.position, sel.radius);
  }
}

function syncSelectionFromScene(sceneAtoms, frame) {
  const sel = state.selectedAtom;
  if (!sel || !sceneAtoms || sceneAtoms.count === 0) {
    updateSelectionReadout();
    return;
  }
  const [ta, tb, tc] = sel.replica;
  for (let i = 0; i < sceneAtoms.count; i++) {
    if (sceneAtoms.sourceIndex[i] !== sel.sourceIndex) continue;
    const i3 = i * 3;
    if (
      sceneAtoms.replicaShift[i3] === ta &&
      sceneAtoms.replicaShift[i3 + 1] === tb &&
      sceneAtoms.replicaShift[i3 + 2] === tc
    ) {
      sel.position = [
        sceneAtoms.positions[i3],
        sceneAtoms.positions[i3 + 1],
        sceneAtoms.positions[i3 + 2],
      ];
      sel.radius = sceneAtoms.radii[i];
      sel.atomId = sceneAtoms.atomId[i];
      sel.species = frame.speciesTable[sceneAtoms.speciesIndex[i]] ?? sel.species;
      updateSelectionReadout();
      return;
    }
  }
  // Atom hidden or replica removed from supercell
  state.selectedAtom = null;
  updateSelectionReadout();
}

function focusSelectedAtom() {
  if (!state.selectedAtom) return;
  state.camera.focusOn(state.selectedAtom.position);
  state.needsRender = true;
}

function syncShiftInputs() {
  ui.shiftARange.value = String(state.shift[0]);
  ui.shiftAVal.textContent = state.shift[0].toFixed(2);
  ui.shiftBRange.value = String(state.shift[1]);
  ui.shiftBVal.textContent = state.shift[1].toFixed(2);
  ui.shiftCRange.value = String(state.shift[2]);
  ui.shiftCVal.textContent = state.shift[2].toFixed(2);
}

function pickAtomAtClientPoint(clientX, clientY) {
  const sceneAtoms = state.lastSceneAtoms;
  const frame = state.currentFrame;
  if (!sceneAtoms || !frame || sceneAtoms.count === 0) {
    state.selectedAtom = null;
    updateSelectionReadout();
    state.needsRender = true;
    return;
  }

  const rect = ui.canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return;
  const ndcX = ((clientX - rect.left) / rect.width) * 2 - 1;
  const ndcY = 1 - ((clientY - rect.top) / rect.height) * 2;
  const aspect = rect.width / rect.height;
  const { origin, dir } = state.camera.screenPointToRay(ndcX, ndcY, aspect);

  const ox = origin[0], oy = origin[1], oz = origin[2];
  const dx = dir[0], dy = dir[1], dz = dir[2];
  const pos = sceneAtoms.positions;
  const radii = sceneAtoms.radii;

  let bestIdx = -1;
  let bestT = Infinity;

  for (let i = 0; i < sceneAtoms.count; i++) {
    const i3 = i * 3;
    const ocX = pos[i3] - ox;
    const ocY = pos[i3 + 1] - oy;
    const ocZ = pos[i3 + 2] - oz;
    const proj = ocX * dx + ocY * dy + ocZ * dz;
    if (proj <= 0) continue;

    const r = Math.max(radii[i] * 1.35, 0.25);
    const distSq = ocX * ocX + ocY * ocY + ocZ * ocZ - proj * proj;
    const rSq = r * r;
    if (distSq > rSq) continue;

    const t = proj - Math.sqrt(Math.max(0, rSq - distSq));
    if (t > 0 && t < bestT) {
      bestT = t;
      bestIdx = i;
    }
  }

  if (bestIdx === -1) {
    state.selectedAtom = null;
  } else {
    const b3 = bestIdx * 3;
    state.selectedAtom = {
      sourceIndex: sceneAtoms.sourceIndex[bestIdx],
      atomId: sceneAtoms.atomId[bestIdx],
      hasAtomIds: sceneAtoms.hasAtomIds,
      species: frame.speciesTable[sceneAtoms.speciesIndex[bestIdx]] ?? "?",
      replica: [
        sceneAtoms.replicaShift[b3],
        sceneAtoms.replicaShift[b3 + 1],
        sceneAtoms.replicaShift[b3 + 2],
      ],
      position: [pos[b3], pos[b3 + 1], pos[b3 + 2]],
      radius: radii[bestIdx],
    };
  }
  updateSelectionReadout();
  state.needsRender = true;
}

function updatePlaybackButtons() {
  ui.btnPlayRev.classList.toggle("active", state.playDir < 0);
  ui.btnPause.classList.toggle("active", state.playDir === 0);
  ui.btnPlayFwd.classList.toggle("active", state.playDir > 0);
}

function updateStrideChips() {
  document.querySelectorAll(".chip[data-stride]").forEach((btn) => {
    const v = parseInt(btn.dataset.stride || "1", 10);
    btn.classList.toggle("active", v === state.stride);
  });
}

function syncSupercellInputs() {
  const sc = state.supercell;
  ui.scAMin.value = String(sc.aMin);
  ui.scAMax.value = String(sc.aMax);
  ui.scBMin.value = String(sc.bMin);
  ui.scBMax.value = String(sc.bMax);
  ui.scCMin.value = String(sc.cMin);
  ui.scCMax.value = String(sc.cMax);
  const na = sc.aMax - sc.aMin + 1;
  const nb = sc.bMax - sc.bMin + 1;
  const nc = sc.cMax - sc.cMin + 1;
  ui.replicaStats.textContent = `Replicas: ${na * nb * nc} (${na}\u00d7${nb}\u00d7${nc})`;
}

function updatePbcAvailability(frame) {
  const valid = isBoxValid(frame);
  ui.pbcControls.classList.toggle("disabled", !valid);
  if (!valid) {
    ui.pbcNote.textContent = "PBC disabled: frame has no valid invertible cell matrix.";
    ui.pbcNote.classList.remove("hidden");
  } else {
    ui.pbcNote.classList.add("hidden");
  }
}

function renderSpeciesPanel() {
  const sorted = naturalSortSpecies(state.knownSpecies);
  ui.speciesList.innerHTML = "";
  for (const label of sorted) {
    const cfg = state.speciesConfig.get(label);
    if (!cfg) continue;
    const row = document.createElement("div");
    row.className = "species-row";

    const chk = document.createElement("input");
    chk.type = "checkbox";
    chk.checked = cfg.visible;
    chk.title = `Toggle visibility for ${label}`;
    chk.addEventListener("change", () => {
      cfg.visible = chk.checked;
      rebuildGeometry();
    });

    const lbl = document.createElement("span");
    lbl.className = "species-label";
    lbl.textContent = label;
    lbl.title = label;

    const color = document.createElement("input");
    color.type = "color";
    color.value = cfg.color;
    color.title = `Color for ${label}`;
    color.addEventListener("input", () => {
      cfg.color = color.value;
      cfg.rgb = hexToRgb01(color.value);
      rebuildGeometry();
    });

    const scale = document.createElement("input");
    scale.type = "range";
    scale.min = "0.2";
    scale.max = "2.5";
    scale.step = "0.05";
    scale.value = String(cfg.radiusScale);

    const scaleVal = document.createElement("span");
    scaleVal.className = "species-scale-val";
    scaleVal.textContent = `${cfg.radiusScale.toFixed(1)}x`;

    scale.addEventListener("input", () => {
      cfg.radiusScale = parseFloat(scale.value);
      scaleVal.textContent = `${cfg.radiusScale.toFixed(1)}x`;
      rebuildGeometry();
    });

    row.append(chk, lbl, color, scale, scaleVal);
    ui.speciesList.appendChild(row);
  }
}

function rebuildGeometry() {
  const frame = state.currentFrame;
  if (!frame || !state.renderer) return;

  updatePbcAvailability(frame);

  const boxOk = isBoxValid(frame);
  const sc = boxOk ? state.supercell : { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 };

  const sceneAtoms = buildSceneAtoms(frame, state.speciesConfig, {
    vdwRadius: state.vdwRadius,
    wrap: state.wrap && boxOk,
    shift: boxOk ? state.shift : [0, 0, 0],
    dimImages: state.dimImages,
    supercell: sc,
  });
  state.lastSceneAtoms = sceneAtoms;

  state.renderer.showVdw = state.showVdw;
  state.renderer.showBonds = state.showBonds;
  state.renderer.showBox = state.showBox;
  state.renderer.bondRadius = state.bondRadius;
  state.renderer.uploadAtoms(sceneAtoms);
  syncSelectionFromScene(sceneAtoms, frame);

  if (state.showBonds) {
    const bonds = buildDynamicBonds(sceneAtoms, state.bondCutoff);
    state.renderer.uploadBonds(bonds);
    if (bonds.disabledReason) {
      ui.bondStats.textContent = bonds.disabledReason;
      ui.bondStats.classList.add("warn");
    } else {
      ui.bondStats.textContent = `Bonds: ${bonds.count.toLocaleString()}`;
      ui.bondStats.classList.remove("warn");
    }
  } else {
    state.renderer.uploadBonds({
      count: 0,
      posA: new Float32Array(0),
      posB: new Float32Array(0),
      colorA: new Float32Array(0),
      colorB: new Float32Array(0),
    });
    ui.bondStats.textContent = "Bonds: off";
    ui.bondStats.classList.remove("warn");
  }

  const wireframe = boxOk
    ? buildBoxWireframeSegments(frame.boxOrigin, frame.boxMatrix, sc)
    : { primary: new Float32Array(0), images: new Float32Array(0) };
  state.renderer.uploadBox(wireframe);

  const rep = boxOk ? countSupercellReplicas(sc) : 1;
  ui.metaAtoms.textContent =
    rep > 1
      ? `${sceneAtoms.count.toLocaleString()} atoms (${frame.nAtoms.toLocaleString()}\u00d7${rep})`
      : `${sceneAtoms.count.toLocaleString()} atoms`;
  ui.readoutAtoms.textContent = `Atoms: ${frame.nAtoms.toLocaleString()}`;

  state.needsRender = true;
}

function updateFrameReadout(frame) {
  const maxIdx = Math.max(0, state.nFrames - 1);
  ui.frameSlider.value = String(state.currentIdx);
  ui.frameInput.value = String(state.currentIdx);
  ui.frameReadout.textContent = `${state.currentIdx} / ${maxIdx}`;
  ui.readoutTimestep.textContent = `Timestep: ${frame && frame.timestep !== null ? frame.timestep : "N/A"}`;
}

function displayFrame(frame) {
  state.currentFrame = frame;
  state.currentIdx = frame.index;

  let added = false;
  for (const label of frame.speciesTable) {
    if (!state.knownSpecies.has(label)) {
      state.knownSpecies.add(label);
      added = true;
    }
  }
  const configChanged = ensureSpeciesInConfig(state.speciesConfig, frame.speciesTable, state.presetId);
  if (added || configChanged) {
    renderSpeciesPanel();
  }

  updateFrameReadout(frame);
  rebuildGeometry();
}

function fitCameraToCurrent() {
  const frame = state.currentFrame;
  const sc = frame && isBoxValid(frame) ? state.supercell : null;
  const bounds = computeBounds(frame, sc);
  state.camera.fit(bounds.center, bounds.radius);
  state.needsRender = true;
}

async function goToFrame(targetIdx, { debounceMs = 0, prefetchDir = 0 } = {}) {
  if (!state.cache || state.nFrames === 0) return;
  const idx = Math.max(0, Math.min(state.nFrames - 1, targetIdx | 0));
  state.currentIdx = idx;
  ui.frameSlider.value = String(idx);
  ui.frameInput.value = String(idx);
  ui.frameReadout.textContent = `${idx} / ${Math.max(0, state.nFrames - 1)}`;

  const cached = state.cache.getCached(idx);
  if (cached) {
    state.cache.cancelSingleFetch();
    displayFrame(cached);
    if (prefetchDir !== 0) {
      state.cache.maybePrefetch(idx, state.stride, prefetchDir);
    }
    updatePerfReadout();
    return;
  }

  try {
    state.pendingFrame = true;
    const frame = await state.cache.fetchSingle(idx, { debounceMs });
    if (state.currentIdx === idx) {
      displayFrame(frame);
    }
    if (prefetchDir !== 0) {
      state.cache.maybePrefetch(idx, state.stride, prefetchDir);
    }
  } catch (err) {
    if (err && err.name === "AbortError") {
      return;
    }
    showBanner(`Frame ${idx} fetch error: ${err.message || err}`, 5000);
  } finally {
    state.pendingFrame = false;
    updatePerfReadout();
  }
}

function setPlayDirection(dir) {
  state.playDir = dir;
  if (dir !== 0) {
    state.rockDir = dir;
    state.lastPlayStepMs = performance.now();
    if (state.cache) {
      state.cache.maybePrefetch(state.currentIdx, state.stride, dir);
    }
  }
  updatePlaybackButtons();
}

function computeNextIndex(direction) {
  const maxIdx = Math.max(0, state.nFrames - 1);
  if (maxIdx === 0) return { next: 0, stop: true };

  const step = state.stride;
  let next = state.currentIdx + direction * step;

  if (state.loopMode === "loop") {
    if (next > maxIdx) next = 0;
    else if (next < 0) next = maxIdx;
    return { next, stop: false };
  }

  if (state.loopMode === "once") {
    if (next > maxIdx) return { next: maxIdx, stop: true };
    if (next < 0) return { next: 0, stop: true };
    return { next, stop: false };
  }

  // Rock (ping-pong)
  if (next > maxIdx) {
    state.playDir = -1;
    state.rockDir = -1;
    updatePlaybackButtons();
    return { next: Math.max(0, maxIdx - step), stop: false };
  }
  if (next < 0) {
    state.playDir = 1;
    state.rockDir = 1;
    updatePlaybackButtons();
    return { next: Math.min(maxIdx, step), stop: false };
  }
  return { next, stop: false };
}

function bindCameraControls() {
  const canvas = ui.canvas;
  let mode = null; // "orbit" | "pan"
  let lastX = 0;
  let lastY = 0;
  let downX = 0;
  let downY = 0;
  let downButton = -1;
  let downAlt = false;
  let movedDist = 0;

  const preventContext = (e) => {
    e.preventDefault();
    e.stopPropagation();
  };
  // Suppress browser context menu on both canvas and viewport wrapper during right-drag pan.
  canvas.addEventListener("contextmenu", preventContext, { capture: true });
  ui.viewport.addEventListener("contextmenu", preventContext, { capture: true });
  window.addEventListener(
    "contextmenu",
    (e) => {
      if (mode === "pan" || e.target === canvas || ui.viewport.contains(e.target)) {
        e.preventDefault();
      }
    },
    { capture: true },
  );

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    lastX = e.clientX;
    lastY = e.clientY;
    downX = e.clientX;
    downY = e.clientY;
    downButton = e.button;
    downAlt = e.altKey;
    movedDist = 0;

    if (e.button === 2 || e.button === 1 || (e.button === 0 && e.shiftKey)) {
      mode = "pan";
      if (e.button === 2) e.preventDefault();
    } else if (e.button === 0) {
      mode = "orbit";
    }
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!mode) return;
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    lastX = e.clientX;
    lastY = e.clientY;
    movedDist += Math.hypot(dx, dy);
    if (mode === "orbit") {
      state.camera.orbit(dx, dy);
    } else {
      state.camera.pan(dx, dy, canvas.clientHeight);
    }
    state.needsRender = true;
  });

  const endDrag = (e) => {
    const isClickPick =
      e &&
      e.type === "pointerup" &&
      downButton === 0 &&
      (downAlt || movedDist < 5);
    mode = null;
    downButton = -1;
    if (isClickPick) {
      pickAtomAtClientPoint(downX, downY);
    }
  };
  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);

  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      state.camera.zoom(e.deltaY);
      state.needsRender = true;
    },
    { passive: false },
  );

  canvas.addEventListener("dblclick", () => fitCameraToCurrent());
}

function bindRangeNumberPair(rangeEl, numEl, onChange) {
  rangeEl.addEventListener("input", () => {
    numEl.value = rangeEl.value;
    onChange(parseFloat(rangeEl.value));
  });
  numEl.addEventListener("input", () => {
    const v = parseFloat(numEl.value);
    if (!Number.isFinite(v)) return;
    const min = parseFloat(rangeEl.min);
    const max = parseFloat(rangeEl.max);
    rangeEl.value = String(Math.max(min, Math.min(max, v)));
    onChange(v);
  });
}

function bindUiControls() {
  ui.btnToggleSidebar.addEventListener("click", () => {
    ui.sidebar.classList.toggle("collapsed");
    if (state.renderer) {
      state.renderer.resize();
      state.needsRender = true;
    }
  });

  ui.btnResetCam.addEventListener("click", () => fitCameraToCurrent());

  ui.btnDepthCue.addEventListener("click", () => {
    if (!state.renderer) return;
    state.renderer.depthCue = !state.renderer.depthCue;
    ui.btnDepthCue.textContent = `DepthCue: ${state.renderer.depthCue ? "On" : "Off"}`;
    state.needsRender = true;
  });

  ui.btnTheme.addEventListener("click", () => {
    if (!state.renderer) return;
    state.renderer.setLightTheme(!state.renderer.isLightTheme);
    ui.btnTheme.textContent = `Theme: ${state.renderer.isLightTheme ? "Light" : "Dark"}`;
    state.needsRender = true;
  });

  ui.presetSelect.addEventListener("change", () => {
    const pid = ui.presetSelect.value;
    const preset = PRESETS[pid] || PRESETS.vmdrc;
    state.presetId = preset.id;
    state.vdwRadius = preset.vdwRadius;
    state.bondCutoff = preset.bondCutoff;
    state.bondRadius = preset.bondRadius;
    state.showVdw = preset.showVdw;
    state.showBonds = preset.showBonds;

    ui.chkVdw.checked = state.showVdw;
    ui.chkBonds.checked = state.showBonds;
    ui.vdwRadiusRange.value = String(state.vdwRadius);
    ui.vdwRadiusNum.value = state.vdwRadius.toFixed(2);
    ui.bondCutoffRange.value = String(state.bondCutoff);
    ui.bondCutoffNum.value = state.bondCutoff.toFixed(2);
    ui.bondRadiusRange.value = String(state.bondRadius);
    ui.bondRadiusNum.value = state.bondRadius.toFixed(2);

    applyPresetToSpeciesConfig(state.speciesConfig, state.knownSpecies, state.presetId);
    renderSpeciesPanel();
    rebuildGeometry();
  });

  ui.chkVdw.addEventListener("change", () => {
    state.showVdw = ui.chkVdw.checked;
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.vdwRadiusRange, ui.vdwRadiusNum, (val) => {
    state.vdwRadius = Math.max(0.05, val);
    rebuildGeometry();
  });

  ui.chkBonds.addEventListener("change", () => {
    state.showBonds = ui.chkBonds.checked;
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.bondCutoffRange, ui.bondCutoffNum, (val) => {
    state.bondCutoff = Math.max(0.1, val);
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.bondRadiusRange, ui.bondRadiusNum, (val) => {
    state.bondRadius = Math.max(0.01, val);
    rebuildGeometry();
  });

  ui.chkBox.addEventListener("change", () => {
    state.showBox = ui.chkBox.checked;
    rebuildGeometry();
  });

  ui.chkWrap.addEventListener("change", () => {
    state.wrap = ui.chkWrap.checked;
    rebuildGeometry();
  });

  ui.chkDimImages.addEventListener("change", () => {
    state.dimImages = ui.chkDimImages.checked;
    rebuildGeometry();
  });

  const shiftControls = [
    [0, ui.shiftARange, ui.shiftAVal],
    [1, ui.shiftBRange, ui.shiftBVal],
    [2, ui.shiftCRange, ui.shiftCVal],
  ];
  for (const [axis, rangeEl, valEl] of shiftControls) {
    rangeEl.addEventListener("input", () => {
      const v = Math.max(0, Math.min(1, parseFloat(rangeEl.value) || 0));
      state.shift[axis] = v;
      valEl.textContent = v.toFixed(2);
      // Auto-enable wrapping when applying a fractional shift so border reactions recenter immediately.
      if (v > 0 && !state.wrap) {
        state.wrap = true;
        ui.chkWrap.checked = true;
      }
      rebuildGeometry();
    });
  }

  ui.btnShiftReset.addEventListener("click", () => {
    state.shift = [0, 0, 0];
    syncShiftInputs();
    rebuildGeometry();
  });

  ui.btnFocusAtom.addEventListener("click", () => focusSelectedAtom());

  const scFields = [
    ["aMin", ui.scAMin, "aMax"],
    ["aMax", ui.scAMax, "aMin"],
    ["bMin", ui.scBMin, "bMax"],
    ["bMax", ui.scBMax, "bMin"],
    ["cMin", ui.scCMin, "cMax"],
    ["cMax", ui.scCMax, "cMin"],
  ];
  for (const [key, input, peerKey] of scFields) {
    input.addEventListener("change", () => {
      const clamped = Math.max(-2, Math.min(2, parseInt(input.value || "0", 10)));
      state.supercell[key] = clamped;
      if (key.endsWith("Min") && state.supercell[key] > state.supercell[peerKey]) {
        state.supercell[peerKey] = clamped;
      } else if (key.endsWith("Max") && state.supercell[key] < state.supercell[peerKey]) {
        state.supercell[peerKey] = clamped;
      }
      syncSupercellInputs();
      rebuildGeometry();
    });
  }

  ui.btnScPlusMinus1.addEventListener("click", () => {
    state.supercell = { aMin: -1, aMax: 1, bMin: -1, bMax: 1, cMin: -1, cMax: 1 };
    syncSupercellInputs();
    rebuildGeometry();
    fitCameraToCurrent();
  });

  ui.btnScReset.addEventListener("click", () => {
    state.supercell = { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 };
    syncSupercellInputs();
    rebuildGeometry();
    fitCameraToCurrent();
  });

  // Playback controls
  ui.btnFirst.addEventListener("click", () => {
    setPlayDirection(0);
    goToFrame(0, { prefetchDir: 1 });
  });
  ui.btnLast.addEventListener("click", () => {
    setPlayDirection(0);
    goToFrame(state.nFrames - 1, { prefetchDir: -1 });
  });
  ui.btnStepBack.addEventListener("click", () => {
    setPlayDirection(0);
    goToFrame(state.currentIdx - state.stride, { prefetchDir: -1 });
  });
  ui.btnStepFwd.addEventListener("click", () => {
    setPlayDirection(0);
    goToFrame(state.currentIdx + state.stride, { prefetchDir: 1 });
  });
  ui.btnPlayRev.addEventListener("click", () => setPlayDirection(-1));
  ui.btnPause.addEventListener("click", () => setPlayDirection(0));
  ui.btnPlayFwd.addEventListener("click", () => setPlayDirection(1));

  ui.frameSlider.addEventListener("input", () => {
    setPlayDirection(0);
    const idx = parseInt(ui.frameSlider.value || "0", 10);
    goToFrame(idx, { debounceMs: 45 });
  });

  ui.frameInput.addEventListener("change", () => {
    setPlayDirection(0);
    const idx = parseInt(ui.frameInput.value || "0", 10);
    if (Number.isFinite(idx)) {
      goToFrame(idx);
    }
  });

  const applyStride = (val) => {
    const s = Math.max(1, parseInt(String(val), 10) || 1);
    state.stride = s;
    ui.strideInput.value = String(s);
    updateStrideChips();
    if (state.cache) {
      // Immediately prefetch a TVB1 batch aligned with the new stride even when paused.
      state.cache.prefetchForStride(state.currentIdx, state.stride, state.playDir || 1);
    }
  };
  ui.strideInput.addEventListener("change", () => applyStride(ui.strideInput.value));
  document.querySelectorAll(".chip[data-stride]").forEach((btn) => {
    btn.addEventListener("click", () => applyStride(btn.dataset.stride));
  });

  ui.fpsInput.addEventListener("change", () => {
    const fps = Math.max(1, Math.min(60, parseInt(ui.fpsInput.value || "30", 10) || 30));
    state.targetFps = fps;
    ui.fpsInput.value = String(fps);
  });

  ui.loopMode.addEventListener("change", () => {
    state.loopMode = ui.loopMode.value;
  });

  window.addEventListener("keydown", (e) => {
    const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : "";
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") {
      return;
    }

    if (e.code === "Space") {
      e.preventDefault();
      if (state.playDir !== 0) {
        setPlayDirection(0);
      } else {
        setPlayDirection(state.rockDir >= 0 ? 1 : -1);
      }
    } else if (e.code === "ArrowRight") {
      e.preventDefault();
      setPlayDirection(0);
      goToFrame(state.currentIdx + (e.shiftKey ? 1 : state.stride), { prefetchDir: 1 });
    } else if (e.code === "ArrowLeft") {
      e.preventDefault();
      setPlayDirection(0);
      goToFrame(state.currentIdx - (e.shiftKey ? 1 : state.stride), { prefetchDir: -1 });
    } else if (e.code === "Home") {
      e.preventDefault();
      setPlayDirection(0);
      goToFrame(0, { prefetchDir: 1 });
    } else if (e.code === "End") {
      e.preventDefault();
      setPlayDirection(0);
      goToFrame(state.nFrames - 1, { prefetchDir: -1 });
    } else if (e.key === "r" || e.key === "R") {
      fitCameraToCurrent();
    } else if (e.key === "f" || e.key === "F") {
      focusSelectedAtom();
    }
  });

  updateStrideChips();
  updatePlaybackButtons();
  syncSupercellInputs();
  syncShiftInputs();
  updateSelectionReadout();
}

function positionAxisLabels(labels) {
  const map = { X: ui.lblX, Y: ui.lblY, Z: ui.lblZ };
  for (const item of labels) {
    const node = map[item.label];
    if (!node) continue;
    node.style.left = `${item.x.toFixed(1)}px`;
    node.style.bottom = `${item.y.toFixed(1)}px`;
    node.style.color = item.color;
  }
}

function animationLoop(now) {
  if (state.playDir !== 0 && state.cache && state.nFrames > 1) {
    const interval = 1000 / Math.max(1, state.targetFps);
    if (now - state.lastPlayStepMs >= interval) {
      const { next, stop } = computeNextIndex(state.playDir);
      const cached = state.cache.getCached(next);
      if (cached) {
        state.lastPlayStepMs = now;
        state.bufferingTarget = null;
        displayFrame(cached);
        if (stop) {
          setPlayDirection(0);
        } else {
          state.cache.maybePrefetch(next, state.stride, state.playDir);
        }
        clearBanner();
      } else {
        // Trigger lookahead TVB1 batch and show neutral buffering badge (red banner only on real errors).
        state.cache.maybePrefetch(next, state.stride, state.playDir);
        if (state.cache.lastError) {
          state.bufferingTarget = null;
          showBanner(`Network error: ${state.cache.lastError}`, 4000);
        } else {
          state.bufferingTarget = next;
        }
      }
      updatePerfReadout();
    }
  } else if (state.bufferingTarget !== null) {
    state.bufferingTarget = null;
    updatePerfReadout();
  }

  if (state.renderer && state.needsRender) {
    state.needsRender = false;
    const axisLabels = state.renderer.render(state.camera);
    positionAxisLabels(axisLabels);

    const dt = now - state.lastRenderMs;
    state.lastRenderMs = now;
    if (dt > 0 && dt < 2000) {
      state.fpsAccumFrames++;
      state.fpsAccumTime += dt;
      if (state.fpsAccumTime >= 400) {
        state.effectiveFps = (state.fpsAccumFrames * 1000) / state.fpsAccumTime;
        state.fpsAccumFrames = 0;
        state.fpsAccumTime = 0;
        updatePerfReadout();
      }
    }
  }

  requestAnimationFrame(animationLoop);
}

async function init() {
  bindCameraControls();
  bindUiControls();

  try {
    state.renderer = new MolecularRenderer(ui.canvas);
  } catch (err) {
    showFatal(String(err.message || err));
    return;
  }

  const ro = new ResizeObserver(() => {
    if (state.renderer) {
      state.renderer.resize();
      state.needsRender = true;
    }
  });
  ro.observe(ui.canvas);

  try {
    const res = await fetch("/api/info", { cache: "no-store" });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status} loading /api/info`);
    }
    state.info = await res.json();
  } catch (err) {
    showFatal(`Failed to connect to TrajView server: ${err.message || err}`);
    return;
  }

  const info = state.info;
  state.nFrames = info.n_frames || 0;
  ui.metaFile.textContent = info.filename || "trajectory";
  ui.metaFormat.textContent = info.format || "--";
  ui.frameSlider.max = String(Math.max(0, state.nFrames - 1));
  ui.frameInput.max = String(Math.max(0, state.nFrames - 1));

  state.knownSpecies = new Set(info.first_frame_species || []);
  state.speciesConfig = createSpeciesConfigMap(state.knownSpecies, state.presetId);
  renderSpeciesPanel();

  state.cache = new FrameCache(state.nFrames, {
    onUpdate: () => updatePerfReadout(),
  });

  if (state.nFrames === 0) {
    showBanner("Trajectory contains 0 frames.", 0);
    updateFrameReadout(null);
    updatePerfReadout();
    requestAnimationFrame(animationLoop);
    return;
  }

  try {
    const first = await state.cache.fetchSingle(0);
    displayFrame(first);
    fitCameraToCurrent();
    // Kick off initial forward lookahead TVB1 prefetch
    state.cache.maybePrefetch(0, state.stride, 1);
  } catch (err) {
    showFatal(`Failed to load frame 0: ${err.message || err}`);
    return;
  }

  updatePerfReadout();
  requestAnimationFrame(animationLoop);
}

init();
