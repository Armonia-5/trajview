// O(N) spatial cell-list DynamicBonds builder operating on wrapped/expanded scene atoms.

export const DEFAULT_MAX_BOND_ATOMS = 25000;
export const DEFAULT_MAX_BONDS = 100000;

// 13 forward half-shell neighbor offsets so every adjacent cell pair is checked exactly once.
const NEIGHBOR_OFFSETS = [
  [1, 0, 0],
  [0, 1, 0],
  [1, 1, 0],
  [-1, 1, 0],
  [0, 0, 1],
  [1, 0, 1],
  [-1, 0, 1],
  [0, 1, 1],
  [1, 1, 1],
  [-1, 1, 1],
  [0, -1, 1],
  [1, -1, 1],
  [-1, -1, 1],
];

// Pack signed integer cell coords (ix, iy, iz) into a collision-free string key or BigInt key.
function cellKey(ix, iy, iz) {
  return `${ix},${iy},${iz}`;
}

/**
 * Compute DynamicBonds in O(N) time using a spatial voxel grid (cell size = cutoff).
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

  const empty = (reason = null, truncated = false) => ({
    count: 0,
    posA: new Float32Array(0),
    posB: new Float32Array(0),
    colorA: new Float32Array(0),
    colorB: new Float32Array(0),
    disabledReason: reason,
    truncated,
  });

  if (n < 2 || !Number.isFinite(cutoff) || cutoff <= 0) {
    return empty(null, false);
  }
  if (n > maxAtoms) {
    return empty(
      `DynamicBonds auto-disabled: ${n.toLocaleString()} atoms exceeds safety threshold (${maxAtoms.toLocaleString()}).`,
      false,
    );
  }

  const pos = sceneAtoms.positions;
  const col = sceneAtoms.colors;
  const invCell = 1.0 / cutoff;
  const cutoffSq = cutoff * cutoff;
  const minDistSq = 1e-6;

  // Linked-list cell hash table
  const cellHeads = new Map();
  const nextAtom = new Int32Array(n);
  nextAtom.fill(-1);
  const cellCoords = new Int32Array(n * 3);

  for (let i = 0; i < n; i++) {
    const p3 = i * 3;
    const ix = Math.floor(pos[p3] * invCell);
    const iy = Math.floor(pos[p3 + 1] * invCell);
    const iz = Math.floor(pos[p3 + 2] * invCell);
    cellCoords[p3] = ix;
    cellCoords[p3 + 1] = iy;
    cellCoords[p3 + 2] = iz;
    const key = cellKey(ix, iy, iz);
    const head = cellHeads.get(key);
    nextAtom[i] = head === undefined ? -1 : head;
    cellHeads.set(key, i);
  }

  let cap = Math.min(maxBonds, Math.max(256, n * 4));
  let posA = new Float32Array(cap * 3);
  let posB = new Float32Array(cap * 3);
  let colorA = new Float32Array(cap * 3);
  let colorB = new Float32Array(cap * 3);
  let bondCount = 0;
  let truncated = false;

  const grow = () => {
    const nextCap = Math.min(maxBonds, cap * 2);
    if (nextCap <= cap) return false;
    const npA = new Float32Array(nextCap * 3);
    const npB = new Float32Array(nextCap * 3);
    const ncA = new Float32Array(nextCap * 3);
    const ncB = new Float32Array(nextCap * 3);
    npA.set(posA);
    npB.set(posB);
    ncA.set(colorA);
    ncB.set(colorB);
    posA = npA;
    posB = npB;
    colorA = ncA;
    colorB = ncB;
    cap = nextCap;
    return true;
  };

  const tryAddPair = (i, j) => {
    const i3 = i * 3;
    const j3 = j * 3;
    const dx = pos[j3] - pos[i3];
    const dy = pos[j3 + 1] - pos[i3 + 1];
    const dz = pos[j3 + 2] - pos[i3 + 2];
    const d2 = dx * dx + dy * dy + dz * dz;
    if (d2 > cutoffSq || d2 < minDistSq) return true;

    if (bondCount >= maxBonds) {
      truncated = true;
      return false;
    }
    if (bondCount >= cap && !grow()) {
      truncated = true;
      return false;
    }
    const o3 = bondCount * 3;
    posA[o3] = pos[i3];
    posA[o3 + 1] = pos[i3 + 1];
    posA[o3 + 2] = pos[i3 + 2];
    posB[o3] = pos[j3];
    posB[o3 + 1] = pos[j3 + 1];
    posB[o3 + 2] = pos[j3 + 2];
    colorA[o3] = col[i3];
    colorA[o3 + 1] = col[i3 + 1];
    colorA[o3 + 2] = col[i3 + 2];
    colorB[o3] = col[j3];
    colorB[o3 + 1] = col[j3 + 1];
    colorB[o3 + 2] = col[j3 + 2];
    bondCount++;
    return true;
  };

  outer: for (const [key, headA] of cellHeads.entries()) {
    const c3 = headA * 3;
    const ix = cellCoords[c3];
    const iy = cellCoords[c3 + 1];
    const iz = cellCoords[c3 + 2];

    // Intra-cell pairs
    for (let i = headA; i !== -1; i = nextAtom[i]) {
      for (let j = nextAtom[i]; j !== -1; j = nextAtom[j]) {
        if (!tryAddPair(i, j)) break outer;
      }
    }

    // 13 forward neighbor cells
    for (let o = 0; o < NEIGHBOR_OFFSETS.length; o++) {
      const off = NEIGHBOR_OFFSETS[o];
      const headB = cellHeads.get(cellKey(ix + off[0], iy + off[1], iz + off[2]));
      if (headB === undefined) continue;
      for (let i = headA; i !== -1; i = nextAtom[i]) {
        for (let j = headB; j !== -1; j = nextAtom[j]) {
          if (!tryAddPair(i, j)) break outer;
        }
      }
    }
  }

  return {
    count: bondCount,
    posA: posA.subarray(0, bondCount * 3),
    posB: posB.subarray(0, bondCount * 3),
    colorA: colorA.subarray(0, bondCount * 3),
    colorB: colorB.subarray(0, bondCount * 3),
    disabledReason: truncated
      ? `DynamicBonds capped at ${maxBonds.toLocaleString()} bonds for responsiveness.`
      : null,
    truncated,
  };
}
