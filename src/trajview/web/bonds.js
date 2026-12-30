// O(N) zero-allocation spatial hash cell-list DynamicBonds builder.
// Uses reusable typed arrays and open-addressed integer hashing (no per-frame strings/Maps).

export const DEFAULT_MAX_BOND_ATOMS = 25000;
export const DEFAULT_MAX_BONDS = 100000;

// 13 forward half-shell neighbor offsets so every adjacent cell pair is checked exactly once.
const OFF_X = new Int8Array([1, 0, 1, -1, 0, 1, -1, 0, 1, -1, 0, 1, -1]);
const OFF_Y = new Int8Array([0, 1, 1, 1, 0, 0, 0, 1, 1, 1, -1, -1, -1]);
const OFF_Z = new Int8Array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);

// Reusable module-level workspace (grown lazily, never shrunk during steady-state playback).
let tableSize = 0;
let tableMask = 0;
let slotStamp = new Int32Array(0);
let slotX = new Int32Array(0);
let slotY = new Int32Array(0);
let slotZ = new Int32Array(0);
let slotHead = new Int32Array(0);
let nextAtom = new Int32Array(0);
let occupiedSlots = new Int32Array(0);
let currentStamp = 0;

let outCap = 0;
let outPosA = new Float32Array(0);
let outPosB = new Float32Array(0);
let outColorA = new Float32Array(0);
let outColorB = new Float32Array(0);

const EMPTY_F32 = new Float32Array(0);

function nextPow2(v) {
  let p = 1;
  while (p < v) p <<= 1;
  return p;
}

function hashCoords(ix, iy, iz) {
  return (
    (Math.imul(ix, 73856093) ^ Math.imul(iy, 19349663) ^ Math.imul(iz, 83492791)) >>> 0
  );
}

function ensureWorkspace(atomCount) {
  // Load factor <= 0.5 guarantees short linear-probe chains even when every atom is in its own cell.
  const neededTable = Math.max(1024, nextPow2(atomCount * 2 + 16));
  if (tableSize < neededTable) {
    tableSize = neededTable;
    tableMask = neededTable - 1;
    slotStamp = new Int32Array(neededTable);
    slotX = new Int32Array(neededTable);
    slotY = new Int32Array(neededTable);
    slotZ = new Int32Array(neededTable);
    slotHead = new Int32Array(neededTable);
    currentStamp = 0;
  }
  if (nextAtom.length < atomCount) {
    const cap = nextPow2(atomCount);
    nextAtom = new Int32Array(cap);
    occupiedSlots = new Int32Array(cap);
  }
}

function ensureOutputCapacity(needed, maxBonds) {
  if (outCap >= needed) return true;
  const target = Math.min(maxBonds, Math.max(1024, nextPow2(needed)));
  if (target <= outCap) return false;

  const npA = new Float32Array(target * 3);
  const npB = new Float32Array(target * 3);
  const ncA = new Float32Array(target * 3);
  const ncB = new Float32Array(target * 3);
  if (outCap > 0) {
    npA.set(outPosA);
    npB.set(outPosB);
    ncA.set(outColorA);
    ncB.set(outColorB);
  }
  outPosA = npA;
  outPosB = npB;
  outColorA = ncA;
  outColorB = ncB;
  outCap = target;
  return true;
}

function findSlot(ix, iy, iz, stamp) {
  let slot = hashCoords(ix, iy, iz) & tableMask;
  while (slotStamp[slot] === stamp) {
    if (slotX[slot] === ix && slotY[slot] === iy && slotZ[slot] === iz) {
      return slot;
    }
    slot = (slot + 1) & tableMask;
  }
  return -1;
}

/**
 * Compute DynamicBonds in O(N) time using a reusable open-addressed spatial hash grid.
 * Assumes sceneAtoms are already filtered by species visibility and wrapped/expanded.
 *
 * @param {{count: number, positions: Float32Array, colors: Float32Array}} sceneAtoms
 * @param {number} cutoff
 * @param {{maxAtoms?: number, maxBonds?: number}} [limits]
 * @returns {{
 *   count: number,
 *   posA: Float32Array,
 *   posB: Float32Array,
 *   colorA: Float32Array,
 *   colorB: Float32Array,
 *   disabledReason: string | null,
 *   truncated: boolean
 * }}
 */
export function buildDynamicBonds(sceneAtoms, cutoff, limits = {}) {
  const n = sceneAtoms.count;
  const maxAtoms = limits.maxAtoms ?? DEFAULT_MAX_BOND_ATOMS;
  const maxBonds = limits.maxBonds ?? DEFAULT_MAX_BONDS;

  if (n < 2 || !Number.isFinite(cutoff) || cutoff <= 0) {
    return {
      count: 0,
      posA: EMPTY_F32,
      posB: EMPTY_F32,
      colorA: EMPTY_F32,
      colorB: EMPTY_F32,
      disabledReason: null,
      truncated: false,
    };
  }
  if (n > maxAtoms) {
    return {
      count: 0,
      posA: EMPTY_F32,
      posB: EMPTY_F32,
      colorA: EMPTY_F32,
      colorB: EMPTY_F32,
      disabledReason: `DynamicBonds auto-disabled: ${n.toLocaleString()} atoms exceeds safety threshold (${maxAtoms.toLocaleString()}).`,
      truncated: false,
    };
  }

  ensureWorkspace(n);
  if (outCap === 0) {
    ensureOutputCapacity(Math.min(maxBonds, Math.max(1024, n * 4)), maxBonds);
  }

  // Bump generation stamp to clear the hash table in O(1) without zeroing memory each frame.
  currentStamp++;
  if (currentStamp >= 0x7fffffff) {
    slotStamp.fill(0);
    currentStamp = 1;
  }
  const stamp = currentStamp;

  const pos = sceneAtoms.positions;
  const col = sceneAtoms.colors;
  const invCell = 1.0 / cutoff;
  const cutoffSq = cutoff * cutoff;
  const minDistSq = 1e-6;

  // Insert all atoms into the open-addressed cell hash table
  let numOccupied = 0;
  for (let i = 0; i < n; i++) {
    const p3 = i * 3;
    const ix = Math.floor(pos[p3] * invCell) | 0;
    const iy = Math.floor(pos[p3 + 1] * invCell) | 0;
    const iz = Math.floor(pos[p3 + 2] * invCell) | 0;

    let slot = hashCoords(ix, iy, iz) & tableMask;
    while (slotStamp[slot] === stamp) {
      if (slotX[slot] === ix && slotY[slot] === iy && slotZ[slot] === iz) {
        break;
      }
      slot = (slot + 1) & tableMask;
    }

    if (slotStamp[slot] !== stamp) {
      slotStamp[slot] = stamp;
      slotX[slot] = ix;
      slotY[slot] = iy;
      slotZ[slot] = iz;
      slotHead[slot] = -1;
      occupiedSlots[numOccupied++] = slot;
    }

    nextAtom[i] = slotHead[slot];
    slotHead[slot] = i;
  }

  let bondCount = 0;
  let truncated = false;

  outer: for (let c = 0; c < numOccupied; c++) {
    const slotA = occupiedSlots[c];
    const headA = slotHead[slotA];
    const ix = slotX[slotA];
    const iy = slotY[slotA];
    const iz = slotZ[slotA];

    // Intra-cell pairs (j strictly after i in linked list)
    for (let i = headA; i !== -1; i = nextAtom[i]) {
      const i3 = i * 3;
      const xi = pos[i3];
      const yi = pos[i3 + 1];
      const zi = pos[i3 + 2];
      const ri = col[i3];
      const gi = col[i3 + 1];
      const bi = col[i3 + 2];

      for (let j = nextAtom[i]; j !== -1; j = nextAtom[j]) {
        const j3 = j * 3;
        const dx = pos[j3] - xi;
        const dy = pos[j3 + 1] - yi;
        const dz = pos[j3 + 2] - zi;
        const d2 = dx * dx + dy * dy + dz * dz;
        if (d2 > cutoffSq || d2 < minDistSq) continue;

        if (bondCount >= maxBonds) {
          truncated = true;
          break outer;
        }
        if (bondCount >= outCap && !ensureOutputCapacity(bondCount + 1, maxBonds)) {
          truncated = true;
          break outer;
        }
        const o3 = bondCount * 3;
        outPosA[o3] = xi;
        outPosA[o3 + 1] = yi;
        outPosA[o3 + 2] = zi;
        outPosB[o3] = pos[j3];
        outPosB[o3 + 1] = pos[j3 + 1];
        outPosB[o3 + 2] = pos[j3 + 2];
        outColorA[o3] = ri;
        outColorA[o3 + 1] = gi;
        outColorA[o3 + 2] = bi;
        outColorB[o3] = col[j3];
        outColorB[o3 + 1] = col[j3 + 1];
        outColorB[o3 + 2] = col[j3 + 2];
        bondCount++;
      }
    }

    // 13 forward neighbor cells
    for (let o = 0; o < 13; o++) {
      const slotB = findSlot(ix + OFF_X[o], iy + OFF_Y[o], iz + OFF_Z[o], stamp);
      if (slotB === -1) continue;
      const headB = slotHead[slotB];

      for (let i = headA; i !== -1; i = nextAtom[i]) {
        const i3 = i * 3;
        const xi = pos[i3];
        const yi = pos[i3 + 1];
        const zi = pos[i3 + 2];
        const ri = col[i3];
        const gi = col[i3 + 1];
        const bi = col[i3 + 2];

        for (let j = headB; j !== -1; j = nextAtom[j]) {
          const j3 = j * 3;
          const dx = pos[j3] - xi;
          const dy = pos[j3 + 1] - yi;
          const dz = pos[j3 + 2] - zi;
          const d2 = dx * dx + dy * dy + dz * dz;
          if (d2 > cutoffSq || d2 < minDistSq) continue;

          if (bondCount >= maxBonds) {
            truncated = true;
            break outer;
          }
          if (bondCount >= outCap && !ensureOutputCapacity(bondCount + 1, maxBonds)) {
            truncated = true;
            break outer;
          }
          const o3 = bondCount * 3;
          outPosA[o3] = xi;
          outPosA[o3 + 1] = yi;
          outPosA[o3 + 2] = zi;
          outPosB[o3] = pos[j3];
          outPosB[o3 + 1] = pos[j3 + 1];
          outPosB[o3 + 2] = pos[j3 + 2];
          outColorA[o3] = ri;
          outColorA[o3 + 1] = gi;
          outColorA[o3 + 2] = bi;
          outColorB[o3] = col[j3];
          outColorB[o3 + 1] = col[j3 + 1];
          outColorB[o3 + 2] = col[j3 + 2];
          bondCount++;
        }
      }
    }
  }

  return {
    count: bondCount,
    posA: outPosA.subarray(0, bondCount * 3),
    posB: outPosB.subarray(0, bondCount * 3),
    colorA: outColorA.subarray(0, bondCount * 3),
    colorB: outColorB.subarray(0, bondCount * 3),
    disabledReason: truncated
      ? `DynamicBonds capped at ${maxBonds.toLocaleString()} bonds for responsiveness.`
      : null,
    truncated,
  };
}
