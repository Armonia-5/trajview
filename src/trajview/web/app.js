// Main orchestrator for the TrajView WebGL2 molecular trajectory viewer.

import { buildDynamicBonds } from "./bonds.js";
import { FrameCache } from "./cache.js";
import { OrbitCamera, pickAtomFromScene } from "./camera.js";
import {
  EXPORT_PREFETCH_BUDGET_BYTES,
  buildExportFilename,
  buildExportFrameList,
  canPreloadExportFrames,
  composeExportCanvas,
  computeVideoBitrate,
  getAvailableVideoFormats,
  isWebCodecsSupported,
  pickVideoMimeType,
  pickWebCodecsH264Config,
  resolveExportDimensions,
  triggerBlobDownload,
} from "./export.js";
import { Mp4Muxer } from "./mp4muxer.js";
import {
  BondMonitor,
  evaluateMonitoredBonds,
  formatAtomIdLabel,
  formatReplicaBadge,
  formatReplicaTag,
} from "./measurements.js";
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
  loadPrefs,
  naturalSortSpecies,
  resetPresetStyleInPrefs,
  savePrefs,
} from "./presets.js";
import { MolecularRenderer } from "./renderer.js";

const el = (id) => document.getElementById(id);

const ui = {
  metaFile: el("metaFile"),
  metaFormat: el("metaFormat"),
  metaAtoms: el("metaAtoms"),
  statusBadge: el("statusBadge"),
  metaPerf: el("metaPerf"),
  btnLabels: el("btnLabels"),
  btnMeasureTop: el("btnMeasureTop"),
  btnQuickPng: el("btnQuickPng"),
  btnOpenExport: el("btnOpenExport"),
  btnDepthCue: el("btnDepthCue"),
  btnTheme: el("btnTheme"),
  btnResetCam: el("btnResetCam"),
  btnToggleSidebar: el("btnToggleSidebar"),
  sidebar: el("sidebar"),
  viewport: el("viewport"),
  canvas: el("glCanvas"),
  labelOverlay: el("labelOverlay"),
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
  nearClipRange: el("nearClipRange"),
  nearClipNum: el("nearClipNum"),
  btnNearClipReset: el("btnNearClipReset"),
  btnResetStyle: el("btnResetStyle"),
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

  btnMeasure: el("btnMeasure"),
  btnClearBonds: el("btnClearBonds"),
  measureHint: el("measureHint"),
  monitoredBondsEmpty: el("monitoredBondsEmpty"),
  monitoredBondsTable: el("monitoredBondsTable"),
  monitoredBondsList: el("monitoredBondsList"),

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
  btnAddBondFromSel: el("btnAddBondFromSel"),
  strideInput: el("strideInput"),
  fpsInput: el("fpsInput"),
  loopMode: el("loopMode"),
  bufferReadout: el("bufferReadout"),

  exportModal: el("exportModal"),
  btnCloseExport: el("btnCloseExport"),
  tabExportPng: el("tabExportPng"),
  tabExportVideo: el("tabExportVideo"),
  exportPanePng: el("exportPanePng"),
  exportPaneVideo: el("exportPaneVideo"),
  pngResolution: el("pngResolution"),
  pngIncludeLabels: el("pngIncludeLabels"),
  pngIncludeTimestamp: el("pngIncludeTimestamp"),
  pngTransparent: el("pngTransparent"),
  pngStatus: el("pngStatus"),
  btnSavePng: el("btnSavePng"),

  vidFormat: el("vidFormat"),
  videoFormatInfo: el("videoFormatInfo"),
  vidStart: el("vidStart"),
  btnVidUseCurrent: el("btnVidUseCurrent"),
  btnVidFull: el("btnVidFull"),
  vidEnd: el("vidEnd"),
  vidStride: el("vidStride"),
  vidFps: el("vidFps"),
  vidResolution: el("vidResolution"),
  vidBitrate: el("vidBitrate"),
  vidIncludeLabels: el("vidIncludeLabels"),
  vidIncludeTimestamp: el("vidIncludeTimestamp"),
  vidEstimate: el("vidEstimate"),
  vidProgressWrap: el("vidProgressWrap"),
  vidProgressBar: el("vidProgressBar"),
  vidProgressText: el("vidProgressText"),
  btnCancelVideo: el("btnCancelVideo"),
  btnExportVideo: el("btnExportVideo"),
};

const state = {
  info: null,
  cache: null,
  camera: new OrbitCamera(),
  renderer: null,
  currentFrame: null,
  currentIdx: 0,
  nFrames: 0,

  prefs: loadPrefs(),
  presetId: "vmdrc",
  speciesConfig: new Map(),
  knownSpecies: new Set(),

  vdwRadius: PRESETS.vmdrc.vdwRadius,
  bondCutoff: PRESETS.vmdrc.bondCutoff,
  bondRadius: PRESETS.vmdrc.bondRadius,
  nearClip: 0.1,
  showVdw: PRESETS.vmdrc.showVdw,
  showBonds: PRESETS.vmdrc.showBonds,
  showBox: true,
  showLabels: true,
  theme: "dark",
  depthCue: false,

  wrap: false,
  dimImages: true,
  shift: [0, 0, 0],
  supercell: { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 },
  lastSceneAtoms: null,
  selectedAtom: null,

  bondMonitor: new BondMonitor(),
  lastEvalBonds: { entries: [], lineSegments: new Float32Array(0) },
  measureMode: false,
  pendingEndpointA: null,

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
  exporting: false,
  exportCancelRequested: false,
  exportAbortController: null,
  activeRecorder: null,
  activeEncoder: null,
  activeStream: null,
  exportFormats: null,
  videoMime: null,
  webCodecsConfig: null,
  formatProbeToken: 0,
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

function persistPrefs() {
  state.prefs.presetId = state.presetId;
  state.prefs.theme = state.theme;
  state.prefs.depthCue = state.depthCue;
  state.prefs.showCell = state.showBox;
  state.prefs.dimImages = state.dimImages;
  state.prefs.showLabels = state.showLabels;
  state.prefs.showVdw = state.showVdw;
  state.prefs.vdwRadius = state.vdwRadius;
  state.prefs.showBonds = state.showBonds;
  state.prefs.bondCutoff = state.bondCutoff;
  state.prefs.bondRadius = state.bondRadius;
  state.prefs.nearClip = state.nearClip;
  savePrefs(state.prefs);
}

function recordSpeciesOverride(label, cfg) {
  if (!state.prefs.speciesOverrides) {
    state.prefs.speciesOverrides = { vmdrc: {}, cpk: {} };
  }
  if (!state.prefs.speciesOverrides[state.presetId]) {
    state.prefs.speciesOverrides[state.presetId] = {};
  }
  state.prefs.speciesOverrides[state.presetId][label] = {
    color: cfg.color,
    radiusScale: cfg.radiusScale,
    visible: cfg.visible,
  };
  savePrefs(state.prefs);
}

function applyPrefsToState(prefs) {
  state.presetId = prefs.presetId;
  state.theme = prefs.theme;
  state.depthCue = prefs.depthCue;
  state.showBox = prefs.showCell;
  state.dimImages = prefs.dimImages;
  state.showLabels = prefs.showLabels;
  state.showVdw = prefs.showVdw;
  state.vdwRadius = prefs.vdwRadius;
  state.showBonds = prefs.showBonds;
  state.bondCutoff = prefs.bondCutoff;
  state.bondRadius = prefs.bondRadius;
  state.nearClip = prefs.nearClip;
  state.camera.setNearClip(state.nearClip);
  if (state.renderer) {
    state.renderer.depthCue = state.depthCue;
    state.renderer.setLightTheme(state.theme === "light");
  }
}

function syncStyleControls() {
  ui.presetSelect.value = state.presetId;
  ui.chkVdw.checked = state.showVdw;
  ui.vdwRadiusRange.value = String(state.vdwRadius);
  ui.vdwRadiusNum.value = state.vdwRadius.toFixed(2);
  ui.chkBonds.checked = state.showBonds;
  ui.bondCutoffRange.value = String(state.bondCutoff);
  ui.bondCutoffNum.value = state.bondCutoff.toFixed(2);
  ui.bondRadiusRange.value = String(state.bondRadius);
  ui.bondRadiusNum.value = state.bondRadius.toFixed(2);
  ui.nearClipRange.value = String(state.nearClip);
  ui.nearClipNum.value = state.nearClip.toFixed(2);
  ui.chkBox.checked = state.showBox;
  ui.chkDimImages.checked = state.dimImages;
  ui.btnDepthCue.textContent = `DepthCue: ${state.depthCue ? "On" : "Off"}`;
  ui.btnTheme.textContent = `Theme: ${state.theme === "light" ? "Light" : "Dark"}`;
  ui.btnLabels.textContent = `Labels: ${state.showLabels ? "On" : "Off"}`;
  ui.btnLabels.classList.toggle("active", state.showLabels);
}

function updateSelectionReadout() {
  const sel = state.selectedAtom;
  if (!sel) {
    ui.selectionReadout.textContent = "Sel: none (click atom)";
    ui.btnFocusAtom.disabled = true;
    ui.btnAddBondFromSel.disabled = true;
    if (state.renderer) state.renderer.uploadSelectionMarker(null, 0);
    return;
  }
  const [x, y, z] = sel.position;
  const idLabel = formatAtomIdLabel(sel);
  const badge = formatReplicaBadge(sel.replica);
  ui.selectionReadout.textContent = `Sel: ${idLabel} (${sel.species}) | ${badge} | (${x.toFixed(2)}, ${y.toFixed(2)}, ${z.toFixed(2)})`;
  ui.btnFocusAtom.disabled = false;
  ui.btnAddBondFromSel.disabled = false;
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
  const matchById = sel.hasAtomIds && sceneAtoms.hasAtomIds;
  for (let i = 0; i < sceneAtoms.count; i++) {
    const isMatch = matchById
      ? sceneAtoms.atomId[i] === sel.atomId
      : sceneAtoms.sourceIndex[i] === sel.sourceIndex;
    if (!isMatch) continue;
    const i3 = i * 3;
    if (
      sceneAtoms.replicaShift[i3] === ta &&
      sceneAtoms.replicaShift[i3 + 1] === tb &&
      sceneAtoms.replicaShift[i3 + 2] === tc
    ) {
      sel.sourceIndex = sceneAtoms.sourceIndex[i];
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
  // Atom hidden, absent in variable-N frame, or replica removed from supercell
  state.selectedAtom = null;
  updateSelectionReadout();
}

function setMeasureMode(enabled, initialA = null, customHint = null) {
  state.measureMode = Boolean(enabled);
  state.pendingEndpointA = state.measureMode && initialA ? { ...initialA } : null;
  ui.canvas.classList.toggle("measuring", state.measureMode);
  ui.btnMeasure.classList.toggle("active", state.measureMode);
  ui.btnMeasureTop.classList.toggle("active", state.measureMode);
  if (!state.measureMode) {
    ui.measureHint.classList.add("hidden");
    ui.measureHint.classList.remove("warn");
  } else {
    ui.measureHint.classList.remove("hidden");
    ui.measureHint.classList.remove("warn");
    if (customHint) {
      ui.measureHint.textContent = customHint;
    } else if (state.pendingEndpointA) {
      const a = state.pendingEndpointA;
      ui.measureHint.textContent = `A = ${formatAtomIdLabel(a)} (${a.species}) ${formatReplicaTag(a.replica)}. Click atom B (Esc to cancel).`;
    } else {
      ui.measureHint.textContent = "Measure mode: click atom A, then atom B (Esc/M to exit).";
    }
  }
  state.needsRender = true;
}

function setMeasureNotice(text, isWarn = false) {
  ui.measureHint.textContent = text;
  ui.measureHint.classList.remove("hidden");
  ui.measureHint.classList.toggle("warn", isWarn);
}

function renderMonitoredBondsTable(evaluated) {
  const entries = evaluated.entries;
  if (entries.length === 0) {
    ui.monitoredBondsEmpty.classList.remove("hidden");
    ui.monitoredBondsTable.classList.add("hidden");
    ui.monitoredBondsList.innerHTML = "";
    return;
  }
  ui.monitoredBondsEmpty.classList.add("hidden");
  ui.monitoredBondsTable.classList.remove("hidden");
  ui.monitoredBondsList.innerHTML = "";

  const makeEndpointSpan = (ep) => {
    const wrap = document.createElement("span");
    const cfg = state.speciesConfig.get(ep.speciesLabel);
    const dot = document.createElement("span");
    dot.className = "sp-dot";
    dot.style.backgroundColor = cfg ? cfg.color : "#adb5bd";
    const text = document.createTextNode(formatAtomIdLabel(ep));
    wrap.append(dot, text);
    const tag = formatReplicaTag(ep.replicaShift);
    if (tag) {
      const rep = document.createElement("span");
      rep.className = "rep-mini";
      rep.textContent = tag;
      wrap.append(document.createTextNode(" "), rep);
    }
    return wrap;
  };

  for (const item of entries) {
    const tr = document.createElement("tr");

    const tdPair = document.createElement("td");
    tdPair.append(
      makeEndpointSpan(item.bond.a),
      document.createTextNode(" \u2014 "),
      makeEndpointSpan(item.bond.b),
    );

    const tdDist = document.createElement("td");
    tdDist.className = "dist-col";
    tdDist.textContent = item.valid ? `${item.distance.toFixed(2)} \u00c5` : "\u2014";

    const tdAct = document.createElement("td");
    tdAct.className = "act-col";
    const rmBtn = document.createElement("button");
    rmBtn.type = "button";
    rmBtn.className = "rm-bond-btn";
    rmBtn.title = "Remove monitored bond";
    rmBtn.textContent = "\u00d7";
    rmBtn.addEventListener("click", () => {
      state.bondMonitor.removeBond(item.bond.id);
      refreshMeasurements();
      state.needsRender = true;
    });
    tdAct.appendChild(rmBtn);

    tr.append(tdPair, tdDist, tdAct);
    ui.monitoredBondsList.appendChild(tr);
  }
}

function refreshMeasurements() {
  const frame = state.currentFrame;
  const bonds = state.bondMonitor.list();
  if (!frame || bonds.length === 0) {
    state.lastEvalBonds = { entries: [], lineSegments: new Float32Array(0) };
    if (state.renderer) state.renderer.uploadMeasurementLines(state.lastEvalBonds.lineSegments);
    renderMonitoredBondsTable(state.lastEvalBonds);
    return;
  }
  const boxOk = isBoxValid(frame);
  const evaluated = evaluateMonitoredBonds(bonds, frame, {
    wrap: state.wrap && boxOk,
    shift: boxOk ? state.shift : [0, 0, 0],
  });
  state.lastEvalBonds = evaluated;
  if (state.renderer) {
    state.renderer.uploadMeasurementLines(evaluated.lineSegments);
  }
  renderMonitoredBondsTable(evaluated);
}

function updateLabelOverlay() {
  const overlay = ui.labelOverlay;
  if (!state.showLabels || !state.renderer) {
    overlay.innerHTML = "";
    return;
  }
  const rect = ui.canvas.getBoundingClientRect();
  const w = rect.width;
  const h = rect.height;
  if (w <= 0 || h <= 0) return;
  const aspect = w / h;

  const frag = document.createDocumentFragment();
  const addTag = (point, text, cls) => {
    const p = state.camera.projectWorldPoint(point, aspect, w, h);
    if (!p.visible || !p.inFrame) return;
    const tag = document.createElement("span");
    tag.className = `overlay-tag ${cls}`;
    tag.textContent = text;
    tag.style.left = `${p.x.toFixed(1)}px`;
    tag.style.top = `${p.y.toFixed(1)}px`;
    frag.appendChild(tag);
  };

  if (state.selectedAtom) {
    const sel = state.selectedAtom;
    const rep = formatReplicaTag(sel.replica);
    const label = `${formatAtomIdLabel(sel)} (${sel.species})${rep ? ` ${rep}` : ""}`;
    addTag(sel.position, label, "");
  }

  if (state.measureMode && state.pendingEndpointA) {
    const pa = state.pendingEndpointA;
    addTag(pa.position, `A: ${formatAtomIdLabel(pa)}`, "pending");
  }

  for (const item of state.lastEvalBonds.entries) {
    if (!item.valid || !item.midpoint) continue;
    addTag(item.midpoint, `${item.distance.toFixed(2)} \u00c5`, "bond");
  }

  overlay.innerHTML = "";
  overlay.appendChild(frag);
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
  const bestIdx = pickAtomFromScene(state.camera, sceneAtoms, ndcX, ndcY, aspect);

  let picked = null;
  if (bestIdx !== -1) {
    const pos = sceneAtoms.positions;
    const b3 = bestIdx * 3;
    picked = {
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
      radius: sceneAtoms.radii[bestIdx],
    };
  }

  state.selectedAtom = picked;
  updateSelectionReadout();

  if (state.measureMode && picked) {
    if (!state.pendingEndpointA) {
      state.pendingEndpointA = picked;
      setMeasureNotice(
        `A = ${formatAtomIdLabel(picked)} (${picked.species}) ${formatReplicaTag(picked.replica)}. Click atom B (Esc to cancel).`,
        false,
      );
    } else {
      const res = state.bondMonitor.addBond(state.pendingEndpointA, picked);
      if (res.added) {
        state.pendingEndpointA = null;
        refreshMeasurements();
        setMeasureNotice(
          `Added ${formatAtomIdLabel(res.bond.a)} \u2014 ${formatAtomIdLabel(res.bond.b)}. Click next atom A (Esc/M to exit).`,
          false,
        );
      } else {
        setMeasureNotice(res.reason || "Cannot add bond.", true);
      }
    }
  }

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
      recordSpeciesOverride(label, cfg);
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
      recordSpeciesOverride(label, cfg);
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
      recordSpeciesOverride(label, cfg);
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
  refreshMeasurements();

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
  const overrides = state.prefs.speciesOverrides?.[state.presetId] || null;
  const configChanged = ensureSpeciesInConfig(
    state.speciesConfig,
    frame.speciesTable,
    state.presetId,
    overrides,
  );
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

  ui.btnLabels.addEventListener("click", () => {
    state.showLabels = !state.showLabels;
    syncStyleControls();
    persistPrefs();
    updateLabelOverlay();
  });

  const toggleMeasure = () => setMeasureMode(!state.measureMode);
  ui.btnMeasure.addEventListener("click", toggleMeasure);
  ui.btnMeasureTop.addEventListener("click", toggleMeasure);

  ui.btnClearBonds.addEventListener("click", () => {
    state.bondMonitor.clear();
    refreshMeasurements();
    state.needsRender = true;
  });

  ui.btnAddBondFromSel.addEventListener("click", () => {
    if (!state.selectedAtom) return;
    setMeasureMode(true, state.selectedAtom);
  });

  ui.btnDepthCue.addEventListener("click", () => {
    if (!state.renderer) return;
    state.depthCue = !state.depthCue;
    state.renderer.depthCue = state.depthCue;
    syncStyleControls();
    persistPrefs();
    state.needsRender = true;
  });

  ui.btnTheme.addEventListener("click", () => {
    if (!state.renderer) return;
    state.theme = state.theme === "light" ? "dark" : "light";
    state.renderer.setLightTheme(state.theme === "light");
    syncStyleControls();
    persistPrefs();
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
    syncStyleControls();
    persistPrefs();

    const overrides = state.prefs.speciesOverrides?.[state.presetId] || null;
    applyPresetToSpeciesConfig(state.speciesConfig, state.knownSpecies, state.presetId, overrides);
    renderSpeciesPanel();
    rebuildGeometry();
  });

  ui.chkVdw.addEventListener("change", () => {
    state.showVdw = ui.chkVdw.checked;
    persistPrefs();
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.vdwRadiusRange, ui.vdwRadiusNum, (val) => {
    state.vdwRadius = Math.max(0.05, val);
    persistPrefs();
    rebuildGeometry();
  });

  ui.chkBonds.addEventListener("change", () => {
    state.showBonds = ui.chkBonds.checked;
    persistPrefs();
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.bondCutoffRange, ui.bondCutoffNum, (val) => {
    state.bondCutoff = Math.max(0.1, val);
    persistPrefs();
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.bondRadiusRange, ui.bondRadiusNum, (val) => {
    state.bondRadius = Math.max(0.01, val);
    persistPrefs();
    rebuildGeometry();
  });

  bindRangeNumberPair(ui.nearClipRange, ui.nearClipNum, (val) => {
    state.nearClip = state.camera.setNearClip(val);
    persistPrefs();
    state.needsRender = true;
  });

  ui.btnNearClipReset.addEventListener("click", () => {
    state.nearClip = state.camera.setNearClip(0.1);
    syncStyleControls();
    persistPrefs();
    state.needsRender = true;
  });

  ui.btnResetStyle.addEventListener("click", () => {
    resetPresetStyleInPrefs(state.prefs, state.presetId);
    applyPrefsToState(state.prefs);
    syncStyleControls();
    applyPresetToSpeciesConfig(state.speciesConfig, state.knownSpecies, state.presetId, null);
    renderSpeciesPanel();
    rebuildGeometry();
  });

  ui.chkBox.addEventListener("change", () => {
    state.showBox = ui.chkBox.checked;
    persistPrefs();
    rebuildGeometry();
  });

  ui.chkWrap.addEventListener("change", () => {
    state.wrap = ui.chkWrap.checked;
    rebuildGeometry();
  });

  ui.chkDimImages.addEventListener("change", () => {
    state.dimImages = ui.chkDimImages.checked;
    persistPrefs();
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
    if (state.exporting) {
      if (e.key === "Escape") cancelActiveVideoExport();
      return;
    }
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
    } else if (e.key === "m" || e.key === "M") {
      setMeasureMode(!state.measureMode);
    } else if (e.key === "Escape") {
      if (!ui.exportModal.classList.contains("hidden") && !state.exporting) {
        closeExportModal();
      } else if (state.measureMode) {
        setMeasureMode(false);
      }
    }
  });

  updateStrideChips();
  updatePlaybackButtons();
  syncSupercellInputs();
  syncShiftInputs();
  updateSelectionReadout();
  bindExportControls();
}

function collectProjectedLabels(width, height) {
  const aspect = width / Math.max(1, height);
  const items = [];
  if (state.selectedAtom) {
    const sel = state.selectedAtom;
    const p = state.camera.projectWorldPoint(sel.position, aspect, width, height);
    if (p.visible && p.inFrame) {
      const rep = formatReplicaTag(sel.replica);
      items.push({
        x: p.x,
        y: p.y,
        kind: "atom",
        text: `${formatAtomIdLabel(sel)} (${sel.species})${rep ? ` ${rep}` : ""}`,
      });
    }
  }
  if (state.measureMode && state.pendingEndpointA) {
    const pa = state.pendingEndpointA;
    const p = state.camera.projectWorldPoint(pa.position, aspect, width, height);
    if (p.visible && p.inFrame) {
      items.push({ x: p.x, y: p.y, kind: "pending", text: `A: ${formatAtomIdLabel(pa)}` });
    }
  }
  for (const entry of state.lastEvalBonds.entries) {
    if (!entry.valid || !entry.midpoint) continue;
    const p = state.camera.projectWorldPoint(entry.midpoint, aspect, width, height);
    if (p.visible && p.inFrame) {
      items.push({ x: p.x, y: p.y, kind: "bond", text: `${entry.distance.toFixed(2)} \u00c5` });
    }
  }
  return items;
}

function setExportTab(tab) {
  const isPng = tab === "png";
  ui.tabExportPng.classList.toggle("active", isPng);
  ui.tabExportVideo.classList.toggle("active", !isPng);
  ui.exportPanePng.classList.toggle("hidden", !isPng);
  ui.exportPaneVideo.classList.toggle("hidden", isPng);
}

function updateVideoEstimate() {
  const plan = buildExportFrameList(
    ui.vidStart.value,
    ui.vidEnd.value,
    ui.vidStride.value,
    state.nFrames,
    ui.vidFps.value,
  );
  const count = plan.frames.length;
  const dur = plan.estimatedDurationSec.toFixed(1);
  if (count > 1500) {
    ui.vidEstimate.textContent = `${count} frames (~${dur} s) — large export (> 1500 frames), may take a while`;
    ui.vidEstimate.classList.add("warn");
  } else {
    ui.vidEstimate.textContent = `${count} frames (~${dur} s)`;
    ui.vidEstimate.classList.remove("warn");
  }
}

function setExportUiLocked(locked) {
  const toggleIds = [
    ui.btnFirst,
    ui.btnStepBack,
    ui.btnPlayRev,
    ui.btnPause,
    ui.btnPlayFwd,
    ui.btnStepFwd,
    ui.btnLast,
    ui.frameSlider,
    ui.frameInput,
    ui.strideInput,
    ui.btnQuickPng,
    ui.btnOpenExport,
    ui.btnSavePng,
    ui.btnExportVideo,
    ui.btnCloseExport,
    ui.tabExportPng,
    ui.tabExportVideo,
    ui.vidStart,
    ui.vidEnd,
    ui.vidStride,
    ui.vidFps,
    ui.vidResolution,
    ui.vidBitrate,
    ui.vidFormat,
    ui.btnVidUseCurrent,
    ui.btnVidFull,
  ];
  for (const node of toggleIds) {
    if (node) node.disabled = locked;
  }
  ui.btnCancelVideo.classList.toggle("hidden", !locked);
  ui.btnCancelVideo.disabled = false;
}

function getCurrentVideoExportSettings() {
  const fps = Math.max(1, Math.min(60, parseInt(ui.vidFps.value || "30", 10) || 30));
  const bitrateMode = ui.vidBitrate.value || "auto";
  const maxDims = state.renderer ? state.renderer.getMaxExportDims() : null;
  const dims = resolveExportDimensions(
    ui.vidResolution.value || "1080p",
    "video",
    ui.canvas.width,
    ui.canvas.height,
    maxDims,
  );
  const bps = computeVideoBitrate(dims.width, dims.height, bitrateMode);
  return { fps, bitrateMode, dims, bps };
}

async function syncVideoFormatSelector() {
  const token = ++state.formatProbeToken;
  const formats = getAvailableVideoFormats();
  state.exportFormats = formats;
  const { fps, dims, bps } = getCurrentVideoExportSettings();

  let wcConfig = null;
  if (isWebCodecsSupported()) {
    wcConfig = await pickWebCodecsH264Config(dims.width, dims.height, fps, bps);
  }
  if (token !== state.formatProbeToken) {
    return;
  }
  state.webCodecsConfig = wcConfig;

  const mp4Opt = ui.vidFormat.querySelector('option[value="mp4"]');
  const webmOpt = ui.vidFormat.querySelector('option[value="webm"]');
  if (mp4Opt) mp4Opt.disabled = !wcConfig;
  if (webmOpt) webmOpt.disabled = !formats.webm;

  if (ui.vidFormat.value === "mp4" && !wcConfig) {
    ui.vidFormat.value = "auto";
  } else if (ui.vidFormat.value === "webm" && !formats.webm) {
    ui.vidFormat.value = "auto";
  }

  const chosen = ui.vidFormat.value || "auto";
  const useWebCodecs = Boolean(wcConfig && (chosen === "auto" || chosen === "mp4"));
  const bpsMbps = (bps / 1_000_000).toFixed(0);

  if (useWebCodecs) {
    state.videoMime = null;
    const hwTag =
      wcConfig.hardwareAcceleration === "prefer-software" ? "sw" : "auto-hw";
    ui.videoFormatInfo.textContent =
      `Engine: WebCodecs MP4 H.264 (${wcConfig.codec}, ${hwTag}, ${dims.width}\u00d7${dims.height} @ ${bpsMbps} Mbps)`;
    ui.videoFormatInfo.classList.remove("warn");
    ui.btnExportVideo.disabled = state.nFrames === 0;
  } else if (formats.webm && (chosen === "auto" || chosen === "webm")) {
    state.videoMime = formats.webm;
    ui.videoFormatInfo.textContent =
      `Engine: MediaRecorder fallback (${formats.webm.label}, ${formats.webm.mimeType})`;
    ui.videoFormatInfo.classList.remove("warn");
    ui.btnExportVideo.disabled = state.nFrames === 0;
  } else {
    state.videoMime = null;
    ui.videoFormatInfo.textContent =
      "Video export unavailable: neither WebCodecs H.264 nor MediaRecorder WebM is supported in this browser.";
    ui.videoFormatInfo.classList.add("warn");
    ui.btnExportVideo.disabled = true;
  }
}

function openExportModal() {
  ui.pngIncludeLabels.checked = state.showLabels;
  ui.vidIncludeLabels.checked = state.showLabels;
  const maxIdx = Math.max(0, state.nFrames - 1);
  ui.vidStart.max = String(maxIdx);
  ui.vidEnd.max = String(maxIdx);
  if (parseInt(ui.vidEnd.value || "0", 10) === 0 && maxIdx > 0) {
    ui.vidStart.value = String(state.currentIdx);
    ui.vidEnd.value = String(Math.min(maxIdx, state.currentIdx + 300 * state.stride));
  }
  ui.vidStride.value = String(state.stride);
  ui.vidFps.value = String(state.targetFps);
  updateVideoEstimate();
  syncVideoFormatSelector();
  ui.exportModal.classList.remove("hidden");
}

function closeExportModal() {
  if (state.exporting) return;
  ui.exportModal.classList.add("hidden");
}

function exportPngSnapshot() {
  if (!state.renderer || !state.currentFrame || state.exporting) return;
  const presetId = ui.pngResolution.value || "viewport";
  const includeLabels = Boolean(ui.pngIncludeLabels.checked);
  const includeTimestamp = Boolean(ui.pngIncludeTimestamp.checked);
  const transparentBackground = Boolean(ui.pngTransparent.checked);

  const dims = resolveExportDimensions(
    presetId,
    "png",
    ui.canvas.width,
    ui.canvas.height,
    state.renderer.getMaxExportDims(),
  );
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = dims.width;
  exportCanvas.height = dims.height;
  const ctx = exportCanvas.getContext("2d");
  if (!ctx) {
    showBanner("Could not create 2D canvas for PNG export.", 4000);
    return;
  }

  const labels = includeLabels ? collectProjectedLabels(dims.width, dims.height) : [];
  const frameInfo = {
    index: state.currentFrame.index,
    timestep: state.currentFrame.timestep,
  };

  let actualW = dims.width;
  let actualH = dims.height;
  let wasClamped = dims.clamped;

  // Render synchronously and copy inside the same tick to prevent blank buffers.
  state.renderer.renderForExport(
    state.camera,
    dims.width,
    dims.height,
    { transparentBackground },
    (glCanvas, meta) => {
      actualW = meta.width;
      actualH = meta.height;
      wasClamped = wasClamped || meta.clamped;
      composeExportCanvas(ctx, glCanvas, actualW, actualH, {
        axisLabels: meta.axisLabels,
        includeLabels,
        labels,
        includeTimestamp,
        frameInfo,
        isLightTheme: state.theme === "light",
        transparentBackground,
      });
    },
  );
  state.needsRender = true;

  const filename = buildExportFilename(state.info?.filename || "trajectory", "png", {
    frame: frameInfo.index,
    width: actualW,
    height: actualH,
  });

  exportCanvas.toBlob((blob) => {
    if (!blob) {
      showBanner("Failed to encode PNG image.", 4000);
      return;
    }
    triggerBlobDownload(blob, filename);
    ui.pngStatus.textContent = wasClamped
      ? `Saved ${filename} (clamped to GPU max ${actualW}\u00d7${actualH})`
      : `Saved ${filename}`;
    ui.pngStatus.classList.remove("hidden");
  }, "image/png");
}

function sleepAbortable(ms, signal) {
  if (signal && signal.aborted) {
    return Promise.resolve();
  }
  if (ms <= 0) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      if (signal) signal.removeEventListener("abort", finish);
      resolve();
    };
    const timer = setTimeout(finish, ms);
    if (signal) {
      signal.addEventListener("abort", finish, { once: true });
    }
  });
}

function nextAnimationFrameAbortable(signal) {
  if (signal && signal.aborted) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    let rafId = 0;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (rafId) cancelAnimationFrame(rafId);
      if (signal) signal.removeEventListener("abort", finish);
      resolve();
    };
    rafId = requestAnimationFrame(finish);
    if (signal) {
      signal.addEventListener("abort", finish, { once: true });
    }
  });
}

function waitWithTimeout(promise, timeoutMs) {
  return new Promise((resolve) => {
    let timer = null;
    const done = (timedOut) => {
      if (timer !== null) {
        clearTimeout(timer);
        timer = null;
      }
      resolve(timedOut);
    };
    timer = setTimeout(() => done(true), timeoutMs);
    Promise.resolve(promise).then(
      () => done(false),
      () => done(false),
    );
  });
}

function cancelActiveVideoExport() {
  if (!state.exporting) return;
  state.exportCancelRequested = true;
  ui.vidProgressText.textContent = "Export cancelled.";
  ui.vidProgressText.classList.remove("warn");

  if (state.exportAbortController) {
    try {
      state.exportAbortController.abort();
    } catch {
      // Ignore abort errors
    }
  }
  if (state.activeEncoder) {
    try {
      if (state.activeEncoder.state !== "closed") {
        state.activeEncoder.close();
      }
    } catch {
      // Ignore teardown errors
    }
    state.activeEncoder = null;
  }
  if (state.activeRecorder && state.activeRecorder.state !== "inactive") {
    try {
      state.activeRecorder.stop();
    } catch {
      // Ignore teardown errors
    }
  }
  if (state.activeStream) {
    try {
      state.activeStream.getTracks().forEach((t) => t.stop());
    } catch {
      // Ignore teardown errors
    }
  }
}

async function prefetchExportFrames(plan, preloadedFrames, signal) {
  const total = plan.frames.length;
  const estBytes = state.cache.estimatedFrameBytes || (state.currentFrame?.byteLength || 4096);
  const shouldPreload = canPreloadExportFrames(total, estBytes, EXPORT_PREFETCH_BUDGET_BYTES);
  if (!shouldPreload) {
    return false;
  }
  let fetchedCount = 0;
  const batchSize = state.cache.computeBatchSize();
  for (let i = 0; i < total; i++) {
    if (state.exportCancelRequested || signal.aborted) break;
    const idx = plan.frames[i];
    let frame = preloadedFrames.get(idx) || state.cache.getCached(idx);
    if (frame) {
      preloadedFrames.set(idx, frame);
      fetchedCount++;
      continue;
    }

    ui.vidProgressText.textContent = `Fetching frames ${fetchedCount} / ${total}...`;
    ui.vidProgressBar.style.width = `${((fetchedCount / total) * 45).toFixed(1)}%`;

    let batch = [];
    if (plan.direction > 0) {
      batch = await state.cache.fetchBatchFrames(idx, batchSize, plan.stride, { signal });
    } else {
      const stepsBack = Math.min(batchSize - 1, Math.floor(idx / plan.stride));
      const bStart = idx - stepsBack * plan.stride;
      batch = await state.cache.fetchBatchFrames(bStart, stepsBack + 1, plan.stride, {
        signal,
      });
    }
    for (const f of batch) {
      preloadedFrames.set(f.index, f);
    }
    frame = preloadedFrames.get(idx) || state.cache.getCached(idx);
    if (!frame) {
      frame = await state.cache.fetchSingle(idx, { signal });
    }
    preloadedFrames.set(idx, frame);
    fetchedCount++;
  }
  return true;
}

async function fetchSingleExportFrame(idx, plan, preloadedFrames, i, total, signal) {
  let frame = preloadedFrames.get(idx) || state.cache.getCached(idx);
  if (!frame) {
    const batchSize = state.cache.computeBatchSize();
    ui.vidProgressText.textContent = `Fetching frame ${idx} (${i + 1}/${total})...`;
    if (plan.direction > 0) {
      await state.cache.fetchBatchFrames(idx, batchSize, plan.stride, { signal });
    } else {
      const stepsBack = Math.min(batchSize - 1, Math.floor(idx / plan.stride));
      await state.cache.fetchBatchFrames(idx - stepsBack * plan.stride, stepsBack + 1, plan.stride, {
        signal,
      });
    }
    frame = state.cache.getCached(idx) || (await state.cache.fetchSingle(idx, { signal }));
  }
  return frame;
}

async function runWebCodecsVideoExport(plan, dims, fps, bps, wcConfig, includeLabels, includeTimestamp) {
  // Offscreen canvas: WebCodecs encodes directly from VideoFrame without DOM mounting.
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = dims.width;
  exportCanvas.height = dims.height;
  const ctx = exportCanvas.getContext("2d", { alpha: false });
  if (!ctx) {
    showBanner("Could not create 2D canvas for WebCodecs video export.", 5000);
    return;
  }

  setPlayDirection(0);
  state.exporting = true;
  state.exportCancelRequested = false;
  const abortController = new AbortController();
  state.exportAbortController = abortController;
  const signal = abortController.signal;

  const originalIdx = state.currentIdx;
  const total = plan.frames.length;
  const preloadedFrames = new Map();
  let encoder = null;
  let encoderError = null;
  let framesEncoded = 0;

  const muxer = new Mp4Muxer({
    width: dims.width,
    height: dims.height,
    fps,
  });

  const renderFrameToExportCanvas = (frame) => {
    displayFrame(frame);
    const labels = includeLabels ? collectProjectedLabels(dims.width, dims.height) : [];
    const frameInfo = { index: frame.index, timestep: frame.timestep };
    state.renderer.renderForExport(
      state.camera,
      dims.width,
      dims.height,
      { transparentBackground: false },
      (glCanvas, meta) => {
        composeExportCanvas(ctx, glCanvas, meta.width, meta.height, {
          axisLabels: meta.axisLabels,
          includeLabels,
          labels,
          includeTimestamp,
          frameInfo,
          isLightTheme: state.theme === "light",
          transparentBackground: false,
        });
      },
    );
  };

  setExportUiLocked(true);
  ui.vidProgressWrap.classList.remove("hidden");
  ui.vidProgressText.classList.remove("warn");
  ui.vidProgressBar.style.width = "0%";

  try {
    const shouldPreload = await prefetchExportFrames(plan, preloadedFrames, signal);
    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }

    encoder = new VideoEncoder({
      output: (chunk, metadata) => {
        if (metadata?.decoderConfig?.description && !muxer.hasDescription()) {
          muxer.setDescription(metadata.decoderConfig.description);
        }
        const sample = new Uint8Array(chunk.byteLength);
        chunk.copyTo(sample);
        muxer.addSample(sample, chunk.type === "key");
      },
      error: (err) => {
        encoderError = err?.message || String(err);
      },
    });
    state.activeEncoder = encoder;
    encoder.configure(wcConfig.config);

    const basePct = shouldPreload ? 45 : 0;
    const spanPct = 100 - basePct;
    const frameDurationUs = Math.round(1_000_000 / fps);

    for (let i = 0; i < total; i++) {
      if (state.exportCancelRequested || signal.aborted || encoderError) {
        break;
      }

      const idx = plan.frames[i];
      const frame = await fetchSingleExportFrame(idx, plan, preloadedFrames, i, total, signal);
      if (state.exportCancelRequested || signal.aborted || encoderError) {
        break;
      }

      // Apply backpressure when the encoder queue grows past 8 frames.
      while (
        encoder &&
        encoder.state === "configured" &&
        encoder.encodeQueueSize > 8 &&
        !state.exportCancelRequested &&
        !signal.aborted &&
        !encoderError
      ) {
        await sleepAbortable(10, signal);
      }
      if (state.exportCancelRequested || signal.aborted || encoderError) {
        break;
      }

      renderFrameToExportCanvas(frame);

      const timestampUs = Math.round((i * 1_000_000) / fps);
      const vf = new VideoFrame(exportCanvas, {
        timestamp: timestampUs,
        duration: frameDurationUs,
      });
      try {
        encoder.encode(vf, { keyFrame: i % fps === 0 });
      } finally {
        vf.close();
      }
      framesEncoded++;

      const pct = basePct + ((i + 1) / total) * spanPct;
      ui.vidProgressBar.style.width = `${pct.toFixed(1)}%`;
      ui.vidProgressText.textContent = `Encoding MP4 frame ${i + 1} / ${total} (#${idx})`;

      // Yield briefly to keep progress UI responsive and Cancel near-instant.
      await sleepAbortable(0, signal);
    }

    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }
    if (encoderError) {
      throw new Error(encoderError);
    }

    ui.vidProgressText.textContent = "Finalizing MP4...";
    await encoder.flush();
    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }
    if (encoderError) {
      throw new Error(encoderError);
    }
    encoder.close();
    state.activeEncoder = null;

    const mp4Bytes = muxer.finalize();
    const blob = new Blob([mp4Bytes], { type: "video/mp4" });
    const durationSec = Number((muxer.sampleCount / fps).toFixed(3));
    const bitrateMbps = Number((bps / 1_000_000).toFixed(2));
    console.info("[TrajView Export]", {
      engine: "webcodecs-mp4",
      codec: wcConfig.codec,
      resolution: `${dims.width}x${dims.height}`,
      fps,
      bitrateMbps,
      framesEncoded,
      durationSec,
      totalBytes: blob.size,
    });

    const filename = buildExportFilename(state.info?.filename || "trajectory", "video", {
      start: plan.start,
      end: plan.end,
      stride: plan.stride,
      fps,
      extension: "mp4",
    });
    triggerBlobDownload(blob, filename);
    const sizeMiB = (blob.size / (1024 * 1024)).toFixed(2);
    ui.vidProgressText.textContent = `Done: ${filename} (${sizeMiB} MiB, ${durationSec.toFixed(2)} s)`;
    ui.vidProgressText.classList.remove("warn");
  } catch (err) {
    if (state.exportCancelRequested || (err && err.name === "AbortError")) {
      ui.vidProgressText.textContent = "Export cancelled.";
      ui.vidProgressText.classList.remove("warn");
    } else {
      const msg = `WebCodecs MP4 export error: ${err?.message || err}. Try switching Format to WebM (MediaRecorder fallback).`;
      console.info("[TrajView Export]", {
        engine: "webcodecs-mp4",
        codec: wcConfig.codec,
        resolution: `${dims.width}x${dims.height}`,
        fps,
        bitrateMbps: Number((bps / 1_000_000).toFixed(2)),
        framesEncoded,
        error: err?.message || String(err),
      });
      showBanner(msg, 6000);
      ui.vidProgressText.textContent = msg;
      ui.vidProgressText.classList.add("warn");
    }
  } finally {
    if (encoder) {
      try {
        if (encoder.state !== "closed") {
          encoder.close();
        }
      } catch {
        // Ignore teardown errors
      }
    }
    preloadedFrames.clear();
    state.activeEncoder = null;
    state.exportAbortController = null;
    state.exporting = false;
    state.exportCancelRequested = false;
    setExportUiLocked(false);
    if (state.nFrames > 0) {
      const orig = state.cache.getCached(originalIdx);
      if (orig) {
        displayFrame(orig);
      } else {
        await goToFrame(originalIdx);
      }
    }
    state.needsRender = true;
  }
}

async function runMediaRecorderVideoExport(plan, dims, fps, bps, mime, includeLabels, includeTimestamp) {
  const exportCanvas = document.createElement("canvas");
  exportCanvas.width = dims.width;
  exportCanvas.height = dims.height;
  // Mount visibly to the compositor (never display:none or visibility:hidden) so Chromium/Edge
  // actually emits frames from captureStream(fps) to MediaRecorder.
  exportCanvas.style.cssText =
    "position:fixed;left:0;top:0;width:2px;height:2px;opacity:0.01;pointer-events:none;z-index:-1;";
  const ctx = exportCanvas.getContext("2d", { alpha: false });
  if (!ctx || typeof exportCanvas.captureStream !== "function") {
    showBanner("Browser does not support canvas.captureStream() for video export.", 5000);
    return;
  }

  setPlayDirection(0);
  state.exporting = true;
  state.exportCancelRequested = false;
  const abortController = new AbortController();
  state.exportAbortController = abortController;
  const signal = abortController.signal;

  const originalIdx = state.currentIdx;
  const total = plan.frames.length;
  const preloadedFrames = new Map();
  let stream = null;
  let recorder = null;
  let recorderError = null;
  let stopPromise = null;
  let framesEncoded = 0;
  let canvasConnected = false;
  let diagLogged = false;
  const chunks = [];

  const logExportDiag = (extra = {}) => {
    if (diagLogged) return;
    diagLogged = true;
    const totalBytes = chunks.reduce((acc, c) => acc + c.size, 0);
    console.info("[TrajView Export]", {
      engine: "mediarecorder-fallback",
      mimeType: mime.mimeType,
      resolution: `${dims.width}x${dims.height}`,
      framesEncoded,
      chunksCount: chunks.length,
      totalBytes,
      canvasConnected,
      ...extra,
    });
  };

  const renderFrameToExportCanvas = (frame) => {
    displayFrame(frame);
    const labels = includeLabels ? collectProjectedLabels(dims.width, dims.height) : [];
    const frameInfo = { index: frame.index, timestep: frame.timestep };
    state.renderer.renderForExport(
      state.camera,
      dims.width,
      dims.height,
      { transparentBackground: false },
      (glCanvas, meta) => {
        composeExportCanvas(ctx, glCanvas, meta.width, meta.height, {
          axisLabels: meta.axisLabels,
          includeLabels,
          labels,
          includeTimestamp,
          frameInfo,
          isLightTheme: state.theme === "light",
          transparentBackground: false,
        });
      },
    );
  };

  document.body.appendChild(exportCanvas);
  canvasConnected = Boolean(exportCanvas.isConnected);

  setExportUiLocked(true);
  ui.vidProgressWrap.classList.remove("hidden");
  ui.vidProgressText.classList.remove("warn");
  ui.vidProgressBar.style.width = "0%";

  try {
    const shouldPreload = await prefetchExportFrames(plan, preloadedFrames, signal);
    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }

    // Prime opaque background and commit frame 0 BEFORE captureStream(fps) and recorder.start().
    ctx.fillStyle = state.theme === "light" ? "#f8f9fa" : "#11161d";
    ctx.fillRect(0, 0, dims.width, dims.height);

    const firstIdx = plan.frames[0];
    let firstFrame = preloadedFrames.get(firstIdx) || state.cache.getCached(firstIdx);
    if (!firstFrame) {
      firstFrame = await state.cache.fetchSingle(firstIdx, { signal });
    }
    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }
    renderFrameToExportCanvas(firstFrame);
    await nextAnimationFrameAbortable(signal);
    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }

    // Phase 2: Capture from compositor-mounted canvas at explicit fps and encode without pausing.
    ui.vidProgressText.textContent = `Starting ${mime.label} encoder...`;
    stream = exportCanvas.captureStream(fps);
    state.activeStream = stream;
    const track = stream.getVideoTracks()[0] || null;

    try {
      recorder = new MediaRecorder(stream, {
        mimeType: mime.mimeType,
        videoBitsPerSecond: bps,
      });
    } catch {
      recorder = new MediaRecorder(stream, { mimeType: mime.mimeType });
    }
    state.activeRecorder = recorder;

    let resolveStop = () => {};
    stopPromise = new Promise((resolve) => {
      resolveStop = resolve;
    });
    recorder.ondataavailable = (ev) => {
      if (ev.data && ev.data.size > 0) {
        chunks.push(ev.data);
      }
    };
    recorder.onerror = (ev) => {
      recorderError = ev?.error?.message || String(ev?.error || "MediaRecorder encoding error");
      resolveStop();
    };
    recorder.onstop = () => resolveStop();
    recorder.start(250);

    const frameIntervalMs = 1000 / fps;
    let nextDeadline = performance.now();
    const basePct = shouldPreload ? 45 : 0;
    const spanPct = 100 - basePct;

    for (let i = 0; i < total; i++) {
      if (state.exportCancelRequested || signal.aborted || recorderError) {
        break;
      }
      const idx = plan.frames[i];
      const hadCached = Boolean(preloadedFrames.get(idx) || state.cache.getCached(idx));
      const frame = await fetchSingleExportFrame(idx, plan, preloadedFrames, i, total, signal);
      if (!hadCached) {
        nextDeadline = performance.now();
      }
      if (state.exportCancelRequested || signal.aborted || recorderError) {
        break;
      }

      if (i > 0) {
        renderFrameToExportCanvas(frame);
      }
      framesEncoded++;

      if (track && typeof track.requestFrame === "function") {
        try {
          track.requestFrame();
        } catch {
          // Ignore requestFrame errors on streams that push automatically at fps.
        }
      }

      const pct = basePct + ((i + 1) / total) * spanPct;
      ui.vidProgressBar.style.width = `${pct.toFixed(1)}%`;
      ui.vidProgressText.textContent = `Encoding frame ${i + 1} / ${total} (#${idx})`;

      // Wait at least one animation frame so the compositor commits this frame to the video track.
      await nextAnimationFrameAbortable(signal);
      if (state.exportCancelRequested || signal.aborted || recorderError) {
        break;
      }
      nextDeadline += frameIntervalMs;
      const waitMs = Math.max(0, nextDeadline - performance.now());
      await sleepAbortable(waitMs, signal);
    }

    if (state.exportCancelRequested || signal.aborted) {
      ui.vidProgressText.textContent = "Export cancelled.";
      return;
    }

    // Brief hold + rAF after the last frame so the encoder flushes trailing frames on stop().
    if (recorder && recorder.state !== "inactive" && !recorderError) {
      ui.vidProgressText.textContent = "Finalizing video...";
      const holdMs = Math.max(120, Math.round(1000 / fps));
      await sleepAbortable(holdMs, signal);
      await nextAnimationFrameAbortable(signal);
      if (state.exportCancelRequested || signal.aborted) {
        ui.vidProgressText.textContent = "Export cancelled.";
        return;
      }
    }

    // Shielded finalization: stop() directly with 3000 ms timeout against muxer stalls.
    let timedOut = false;
    if (recorder && recorder.state !== "inactive" && !recorderError) {
      try {
        recorder.stop();
      } catch (err) {
        recorderError = err?.message || String(err);
      }
      if (!recorderError) {
        timedOut = await waitWithTimeout(stopPromise, 3000);
      }
    }

    canvasConnected = Boolean(exportCanvas.isConnected);

    if (recorderError) {
      logExportDiag({ error: recorderError });
      const msg = `Video encoding error (${mime.label}): ${recorderError}.`;
      ui.vidProgressText.textContent = msg;
      ui.vidProgressText.classList.add("warn");
      showBanner(msg, 6000);
      return;
    }

    const blob = chunks.length > 0 ? new Blob(chunks, { type: mime.mimeType }) : null;
    if (!blob || blob.size === 0) {
      logExportDiag({ timedOut, empty: true });
      const diag = `[chunksCount=${chunks.length}, canvasConnected=${canvasConnected}]`;
      const reason = timedOut
        ? `Finalization timed out after 3s with empty output (${mime.label}) ${diag}.`
        : `Encoded video is empty (0 bytes) for ${mime.label} ${diag}.`;
      ui.vidProgressText.textContent = reason;
      ui.vidProgressText.classList.add("warn");
      showBanner(reason, 6000);
      return;
    }

    logExportDiag({ timedOut });
    const filename = buildExportFilename(state.info?.filename || "trajectory", "video", {
      start: plan.start,
      end: plan.end,
      stride: plan.stride,
      fps,
      extension: mime.extension,
    });
    triggerBlobDownload(blob, filename);
    const sizeMiB = (blob.size / (1024 * 1024)).toFixed(2);
    ui.vidProgressText.textContent = timedOut
      ? `Saved (finalized with timeout): ${filename} (${sizeMiB} MiB)`
      : `Done: ${filename} (${sizeMiB} MiB)`;
    ui.vidProgressText.classList.remove("warn");
  } catch (err) {
    if (state.exportCancelRequested || (err && err.name === "AbortError")) {
      ui.vidProgressText.textContent = "Export cancelled.";
      ui.vidProgressText.classList.remove("warn");
    } else {
      canvasConnected = Boolean(exportCanvas.isConnected);
      logExportDiag({ error: err?.message || String(err) });
      const msg = `Video export error: ${err.message || err}.`;
      showBanner(msg, 6000);
      ui.vidProgressText.textContent = msg;
      ui.vidProgressText.classList.add("warn");
    }
  } finally {
    if (recorder && recorder.state !== "inactive") {
      try {
        recorder.stop();
      } catch {
        // Ignore teardown errors
      }
    }
    if (stream) {
      try {
        stream.getTracks().forEach((t) => t.stop());
      } catch {
        // Ignore teardown errors
      }
    }
    if (exportCanvas.parentNode) {
      exportCanvas.parentNode.removeChild(exportCanvas);
    }
    preloadedFrames.clear();
    state.activeRecorder = null;
    state.activeStream = null;
    state.exportAbortController = null;
    state.exporting = false;
    state.exportCancelRequested = false;
    setExportUiLocked(false);
    if (state.nFrames > 0) {
      const orig = state.cache.getCached(originalIdx);
      if (orig) {
        displayFrame(orig);
      } else {
        await goToFrame(originalIdx);
      }
    }
    state.needsRender = true;
  }
}

async function runVideoExport() {
  if (!state.renderer || !state.cache || state.nFrames === 0 || state.exporting) return;

  const { fps, dims, bps } = getCurrentVideoExportSettings();
  const plan = buildExportFrameList(
    ui.vidStart.value,
    ui.vidEnd.value,
    ui.vidStride.value,
    state.nFrames,
    fps,
  );
  if (plan.frames.length === 0) {
    showBanner("No frames selected for video export.", 3000);
    return;
  }

  const includeLabels = Boolean(ui.vidIncludeLabels.checked);
  const includeTimestamp = Boolean(ui.vidIncludeTimestamp.checked);
  const chosenFormat = ui.vidFormat.value || "auto";

  // Primary engine: WebCodecs H.264 + pure ISO BMFF MP4 micro-muxer.
  if ((chosenFormat === "auto" || chosenFormat === "mp4") && isWebCodecsSupported()) {
    const wcConfig = await pickWebCodecsH264Config(dims.width, dims.height, fps, bps);
    if (wcConfig) {
      state.webCodecsConfig = wcConfig;
      await runWebCodecsVideoExport(plan, dims, fps, bps, wcConfig, includeLabels, includeTimestamp);
      return;
    }
    if (chosenFormat === "mp4") {
      showBanner("WebCodecs H.264 is not supported for this resolution in this browser.", 5000);
      return;
    }
  }

  // Fallback engine: MediaRecorder WebM.
  const mime = pickVideoMimeType(null, chosenFormat === "mp4" ? "auto" : "webm");
  state.videoMime = mime;
  if (!mime || typeof MediaRecorder === "undefined") {
    showBanner(
      "Video export is not supported in this browser (no WebCodecs H.264 or MediaRecorder WebM).",
      5000,
    );
    return;
  }
  await runMediaRecorderVideoExport(plan, dims, fps, bps, mime, includeLabels, includeTimestamp);
}

function bindExportControls() {
  ui.btnQuickPng.addEventListener("click", () => exportPngSnapshot());
  ui.btnOpenExport.addEventListener("click", () => openExportModal());
  ui.btnCloseExport.addEventListener("click", () => closeExportModal());
  ui.exportModal.addEventListener("click", (e) => {
    if (e.target === ui.exportModal && !state.exporting) {
      closeExportModal();
    }
  });

  ui.tabExportPng.addEventListener("click", () => setExportTab("png"));
  ui.tabExportVideo.addEventListener("click", () => setExportTab("video"));
  ui.btnSavePng.addEventListener("click", () => exportPngSnapshot());

  ui.btnVidUseCurrent.addEventListener("click", () => {
    ui.vidStart.value = String(state.currentIdx);
    updateVideoEstimate();
  });
  ui.btnVidFull.addEventListener("click", () => {
    ui.vidStart.value = "0";
    ui.vidEnd.value = String(Math.max(0, state.nFrames - 1));
    updateVideoEstimate();
  });

  for (const input of [ui.vidStart, ui.vidEnd, ui.vidStride, ui.vidFps]) {
    input.addEventListener("input", () => updateVideoEstimate());
    input.addEventListener("change", () => updateVideoEstimate());
  }

  ui.vidFormat.addEventListener("change", () => syncVideoFormatSelector());
  ui.vidResolution.addEventListener("change", () => syncVideoFormatSelector());
  ui.vidBitrate.addEventListener("change", () => syncVideoFormatSelector());
  ui.vidFps.addEventListener("change", () => syncVideoFormatSelector());

  ui.btnExportVideo.addEventListener("click", () => {
    runVideoExport();
  });
  ui.btnCancelVideo.addEventListener("click", () => {
    cancelActiveVideoExport();
  });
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
    updateLabelOverlay();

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

  applyPrefsToState(state.prefs);
  syncStyleControls();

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
  const overrides = state.prefs.speciesOverrides?.[state.presetId] || null;
  state.speciesConfig = createSpeciesConfigMap(state.knownSpecies, state.presetId, overrides);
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
