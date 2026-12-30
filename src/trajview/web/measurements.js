// Monitored bond/distance manager supporting primary and PBC replica atoms.

import { invertBoxMatrix3x3 } from "./pbc.js";

function normalizeReplica(rep) {
  if (!rep || rep.length < 3) return [0, 0, 0];
  return [rep[0] | 0, rep[1] | 0, rep[2] | 0];
}

export function formatReplicaTag(replicaShift) {
  const [a, b, c] = normalizeReplica(replicaShift);
  if (a === 0 && b === 0 && c === 0) return "";
  return `[${a},${b},${c}]`;
}

export function formatReplicaBadge(replicaShift) {
  const [a, b, c] = normalizeReplica(replicaShift);
  if (a === 0 && b === 0 && c === 0) return "cell [0,0,0]";
  const s = (v) => (v > 0 ? `+${v}` : String(v));
  return `PBC [${s(a)},${s(b)},${s(c)}]`;
}

export function formatAtomIdLabel(ep) {
  if (!ep) return "?";
  return ep.hasAtomIds ? `ID ${ep.atomId}` : `#${ep.atomId}`;
}

export function endpointKey(ep) {
  const [a, b, c] = normalizeReplica(ep.replicaShift);
  const idPart = ep.hasAtomIds ? `id:${ep.atomId}` : `idx:${ep.sourceIndex}`;
  return `${idPart}@${a},${b},${c}`;
}

export function pairKey(a, b) {
  const ka = endpointKey(a);
  const kb = endpointKey(b);
  return ka < kb ? `${ka}|${kb}` : `${kb}|${ka}`;
}

function buildAtomIdLookup(frame) {
  if (!frame || !frame.hasAtomIds || !frame.atomIds) return null;
  const map = new Map();
  const ids = frame.atomIds;
  for (let i = 0; i < frame.nAtoms; i++) {
    map.set(ids[i], i);
  }
  return map;
}

/**
 * Resolve the live 3D Cartesian position of a monitored endpoint on `frame`,
 * applying the active wrap + fractional shift and the endpoint's saved replica shift.
 * Returns null if the atom is absent in the current frame (e.g. variable-N trajectories).
 */
export function resolveEndpointPosition(frame, endpoint, pbcOpts = {}, idLookup = null) {
  if (!frame || !endpoint || frame.nAtoms === 0) return null;

  let idx = -1;
  if (endpoint.hasAtomIds && frame.hasAtomIds && frame.atomIds) {
    const srcIdx = endpoint.sourceIndex;
    if (srcIdx >= 0 && srcIdx < frame.nAtoms && frame.atomIds[srcIdx] === endpoint.atomId) {
      idx = srcIdx;
    } else if (idLookup) {
      const found = idLookup.get(endpoint.atomId);
      idx = found === undefined ? -1 : found;
    } else {
      const ids = frame.atomIds;
      for (let i = 0; i < frame.nAtoms; i++) {
        if (ids[i] === endpoint.atomId) {
          idx = i;
          break;
        }
      }
    }
  } else {
    const srcIdx = endpoint.sourceIndex;
    if (srcIdx >= 0 && srcIdx < frame.nAtoms) {
      idx = srcIdx;
    }
  }

  if (idx < 0 || idx >= frame.nAtoms) return null;

  const p3 = idx * 3;
  let x = frame.positions[p3];
  let y = frame.positions[p3 + 1];
  let z = frame.positions[p3 + 2];

  const invM = frame.hasBox && frame.boxMatrix ? invertBoxMatrix3x3(frame.boxMatrix) : null;
  if (invM) {
    const boxM = frame.boxMatrix;
    const ox = frame.boxOrigin ? frame.boxOrigin[0] : 0;
    const oy = frame.boxOrigin ? frame.boxOrigin[1] : 0;
    const oz = frame.boxOrigin ? frame.boxOrigin[2] : 0;
    const doWrap = Boolean(pbcOpts.wrap);
    const shift = pbcOpts.shift || [0, 0, 0];
    const sa = Number.isFinite(shift[0]) ? shift[0] : 0;
    const sb = Number.isFinite(shift[1]) ? shift[1] : 0;
    const sc = Number.isFinite(shift[2]) ? shift[2] : 0;
    const hasShift = sa !== 0 || sb !== 0 || sc !== 0;

    if (doWrap || hasShift) {
      const dx = x - ox;
      const dy = y - oy;
      const dz = z - oz;
      let fx = dx * invM[0] + dy * invM[3] + dz * invM[6] + sa;
      let fy = dx * invM[1] + dy * invM[4] + dz * invM[7] + sb;
      let fz = dx * invM[2] + dy * invM[5] + dz * invM[8] + sc;
      if (doWrap) {
        fx -= Math.floor(fx);
        fy -= Math.floor(fy);
        fz -= Math.floor(fz);
      }
      x = ox + fx * boxM[0] + fy * boxM[3] + fz * boxM[6];
      y = oy + fx * boxM[1] + fy * boxM[4] + fz * boxM[7];
      z = oz + fx * boxM[2] + fy * boxM[5] + fz * boxM[8];
    }

    const [ia, ib, ic] = normalizeReplica(endpoint.replicaShift);
    if (ia !== 0 || ib !== 0 || ic !== 0) {
      x += ia * boxM[0] + ib * boxM[3] + ic * boxM[6];
      y += ia * boxM[1] + ib * boxM[4] + ic * boxM[7];
      z += ia * boxM[2] + ib * boxM[5] + ic * boxM[8];
    }
  }

  return {
    index: idx,
    position: [x, y, z],
    speciesLabel: frame.speciesTable[frame.speciesIndices[idx]] ?? endpoint.speciesLabel ?? "?",
  };
}

/**
 * Evaluate live distances, midpoints, and flat WebGL line segments for all monitored bonds.
 */
export function evaluateMonitoredBonds(bonds, frame, pbcOpts = {}) {
  const results = [];
  const segList = [];
  const idLookup = bonds.length > 0 ? buildAtomIdLookup(frame) : null;

  for (let i = 0; i < bonds.length; i++) {
    const bond = bonds[i];
    const ra = resolveEndpointPosition(frame, bond.a, pbcOpts, idLookup);
    const rb = resolveEndpointPosition(frame, bond.b, pbcOpts, idLookup);
    if (!ra || !rb) {
      results.push({
        bond,
        valid: false,
        distance: null,
        posA: null,
        posB: null,
        midpoint: null,
      });
      continue;
    }

    const posA = ra.position;
    const posB = rb.position;
    const dx = posB[0] - posA[0];
    const dy = posB[1] - posA[1];
    const dz = posB[2] - posA[2];
    const distance = Math.hypot(dx, dy, dz);
    const midpoint = [
      0.5 * (posA[0] + posB[0]),
      0.5 * (posA[1] + posB[1]),
      0.5 * (posA[2] + posB[2]),
    ];

    segList.push(posA[0], posA[1], posA[2], posB[0], posB[1], posB[2]);
    results.push({
      bond,
      valid: true,
      distance,
      posA,
      posB,
      midpoint,
    });
  }

  return {
    entries: results,
    lineSegments: new Float32Array(segList),
  };
}

function cloneEndpoint(ep) {
  return {
    atomId: ep.atomId | 0,
    hasAtomIds: Boolean(ep.hasAtomIds),
    sourceIndex: ep.sourceIndex | 0,
    speciesLabel: String(ep.speciesLabel ?? ep.species ?? "?"),
    replicaShift: normalizeReplica(ep.replicaShift ?? ep.replica),
  };
}

export class BondMonitor {
  constructor() {
    this._nextId = 1;
    this._bonds = [];
    this._keys = new Set();
  }

  addBond(rawA, rawB) {
    const a = cloneEndpoint(rawA);
    const b = cloneEndpoint(rawB);
    if (endpointKey(a) === endpointKey(b)) {
      return { added: false, reason: "Cannot monitor an atom with itself." };
    }
    const key = pairKey(a, b);
    if (this._keys.has(key)) {
      return { added: false, reason: "Bond pair is already monitored." };
    }
    const bond = {
      id: this._nextId++,
      key,
      a,
      b,
    };
    this._bonds.push(bond);
    this._keys.add(key);
    return { added: true, bond };
  }

  removeBond(id) {
    const idx = this._bonds.findIndex((item) => item.id === id);
    if (idx === -1) return false;
    const [removed] = this._bonds.splice(idx, 1);
    this._keys.delete(removed.key);
    return true;
  }

  clear() {
    this._bonds.length = 0;
    this._keys.clear();
  }

  list() {
    return this._bonds.slice();
  }
}
