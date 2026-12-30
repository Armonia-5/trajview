// Periodic boundary math, triclinic wrapping, supercell replication, and box wireframes.
// Row-major convention matching the Python parser: r = origin + frac @ M
// where rows of M are a = [m0, m1, m2], b = [m3, m4, m5], c = [m6, m7, m8].

const DET_EPS = 1e-8;
const IMAGE_BRIGHTNESS = 0.52;
const IMAGE_DESATURATE = 0.45;

/**
 * Invert a 3x3 row-major matrix stored in a 9-element typed array or array.
 * Returns null if missing or near-singular (|det| < 1e-8).
 */
export function invertBoxMatrix3x3(m) {
  if (!m || m.length < 9) {
    return null;
  }
  const a00 = m[0], a01 = m[1], a02 = m[2];
  const a10 = m[3], a11 = m[4], a12 = m[5];
  const a20 = m[6], a21 = m[7], a22 = m[8];

  const c00 = a11 * a22 - a12 * a21;
  const c01 = -(a10 * a22 - a12 * a20);
  const c02 = a10 * a21 - a11 * a20;

  const det = a00 * c00 + a01 * c01 + a02 * c02;
  if (!Number.isFinite(det) || Math.abs(det) < DET_EPS) {
    return null;
  }

  const invDet = 1.0 / det;
  const out = new Float64Array(9);
  // Transpose of cofactor matrix divided by det
  out[0] = c00 * invDet;
  out[1] = -(a01 * a22 - a02 * a21) * invDet;
  out[2] = (a01 * a12 - a02 * a11) * invDet;
  out[3] = c01 * invDet;
  out[4] = (a00 * a22 - a02 * a20) * invDet;
  out[5] = -(a00 * a12 - a02 * a10) * invDet;
  out[6] = c02 * invDet;
  out[7] = -(a00 * a21 - a01 * a20) * invDet;
  out[8] = (a00 * a11 - a01 * a10) * invDet;
  return out;
}

export function isBoxValid(frame) {
  return Boolean(frame && frame.hasBox && frame.boxMatrix && invertBoxMatrix3x3(frame.boxMatrix));
}

export function countSupercellReplicas(supercell) {
  const na = Math.max(1, supercell.aMax - supercell.aMin + 1);
  const nb = Math.max(1, supercell.bMax - supercell.bMin + 1);
  const nc = Math.max(1, supercell.cMax - supercell.cMin + 1);
  return na * nb * nc;
}

/**
 * Filter visible atoms, optionally wrap into the primary cell, and replicate across supercell.
 * Returns flat typed arrays ready for WebGL2 instanced rendering and DynamicBonds.
 */
export function buildSceneAtoms(frame, speciesConfig, opts) {
  const nRaw = frame.nAtoms;
  const srcPos = frame.positions;
  const srcSpec = frame.speciesIndices;
  const table = frame.speciesTable;
  const baseRadius = opts.vdwRadius;
  const dimImages = Boolean(opts.dimImages);

  const invM = frame.hasBox && frame.boxMatrix ? invertBoxMatrix3x3(frame.boxMatrix) : null;
  const boxM = invM ? frame.boxMatrix : null;
  const ox = boxM && frame.boxOrigin ? frame.boxOrigin[0] : 0;
  const oy = boxM && frame.boxOrigin ? frame.boxOrigin[1] : 0;
  const oz = boxM && frame.boxOrigin ? frame.boxOrigin[2] : 0;

  const doWrap = Boolean(opts.wrap && boxM && invM);
  const shift = opts.shift || [0, 0, 0];
  const sa = Number.isFinite(shift[0]) ? shift[0] : 0;
  const sb = Number.isFinite(shift[1]) ? shift[1] : 0;
  const scShift = Number.isFinite(shift[2]) ? shift[2] : 0;
  const hasShift = sa !== 0 || sb !== 0 || scShift !== 0;
  const sc = boxM ? opts.supercell : { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 };

  // Precompute per-species visual properties for fast inner loop
  const nSpec = table.length;
  const specVisible = new Uint8Array(nSpec);
  const specR = new Float32Array(nSpec);
  const specG = new Float32Array(nSpec);
  const specB = new Float32Array(nSpec);
  const specRad = new Float32Array(nSpec);
  for (let s = 0; s < nSpec; s++) {
    const cfg = speciesConfig.get(table[s]);
    if (!cfg || cfg.visible) {
      specVisible[s] = 1;
      const rgb = cfg ? cfg.rgb : [0.7, 0.75, 0.8];
      specR[s] = rgb[0];
      specG[s] = rgb[1];
      specB[s] = rgb[2];
      specRad[s] = baseRadius * (cfg ? cfg.radiusScale : 1.0);
    }
  }

  let visibleBase = 0;
  for (let i = 0; i < nRaw; i++) {
    if (specVisible[srcSpec[i]]) {
      visibleBase++;
    }
  }

  const replicas = countSupercellReplicas(sc);
  const totalCount = visibleBase * replicas;

  const positions = new Float32Array(totalCount * 3);
  const colors = new Float32Array(totalCount * 3);
  const radii = new Float32Array(totalCount);
  const isImage = new Uint8Array(totalCount);
  const sourceIndex = new Int32Array(totalCount);
  const speciesIndex = new Uint16Array(totalCount);
  const atomId = new Int32Array(totalCount);
  const replicaShift = new Int8Array(totalCount * 3);
  const hasAtomIds = Boolean(frame.hasAtomIds && frame.atomIds);

  if (totalCount === 0) {
    return {
      count: 0,
      visibleBase: 0,
      replicas,
      positions,
      colors,
      radii,
      isImage,
      sourceIndex,
      speciesIndex,
      atomId,
      hasAtomIds,
      replicaShift,
    };
  }

  // First compute primary (possibly shifted/wrapped) coordinates once
  const basePos = new Float32Array(visibleBase * 3);
  const baseCol = new Float32Array(visibleBase * 3);
  const baseRad = new Float32Array(visibleBase);
  const baseSrcIdx = new Int32Array(visibleBase);
  const baseSpecIdx = new Uint16Array(visibleBase);
  const baseAtomId = new Int32Array(visibleBase);
  const srcIds = hasAtomIds ? frame.atomIds : null;

  let k = 0;
  for (let i = 0; i < nRaw; i++) {
    const sp = srcSpec[i];
    if (!specVisible[sp]) continue;
    let x = srcPos[i * 3];
    let y = srcPos[i * 3 + 1];
    let z = srcPos[i * 3 + 2];

    if (boxM && invM && (doWrap || hasShift)) {
      const dx = x - ox;
      const dy = y - oy;
      const dz = z - oz;
      let fx = dx * invM[0] + dy * invM[3] + dz * invM[6] + sa;
      let fy = dx * invM[1] + dy * invM[4] + dz * invM[7] + sb;
      let fz = dx * invM[2] + dy * invM[5] + dz * invM[8] + scShift;
      if (doWrap) {
        fx -= Math.floor(fx);
        fy -= Math.floor(fy);
        fz -= Math.floor(fz);
      }
      x = ox + fx * boxM[0] + fy * boxM[3] + fz * boxM[6];
      y = oy + fx * boxM[1] + fy * boxM[4] + fz * boxM[7];
      z = oz + fx * boxM[2] + fy * boxM[5] + fz * boxM[8];
    }

    const p3 = k * 3;
    basePos[p3] = x;
    basePos[p3 + 1] = y;
    basePos[p3 + 2] = z;
    baseCol[p3] = specR[sp];
    baseCol[p3 + 1] = specG[sp];
    baseCol[p3 + 2] = specB[sp];
    baseRad[k] = specRad[sp];
    baseSrcIdx[k] = i;
    baseSpecIdx[k] = sp;
    baseAtomId[k] = srcIds ? srcIds[i] : i + 1;
    k++;
  }

  // Replicate across supercell shifts
  const ax = boxM ? boxM[0] : 0, ay = boxM ? boxM[1] : 0, az = boxM ? boxM[2] : 0;
  const bx = boxM ? boxM[3] : 0, by = boxM ? boxM[4] : 0, bz = boxM ? boxM[5] : 0;
  const cx = boxM ? boxM[6] : 0, cy = boxM ? boxM[7] : 0, cz = boxM ? boxM[8] : 0;

  let out = 0;
  for (let ia = sc.aMin; ia <= sc.aMax; ia++) {
    for (let ib = sc.bMin; ib <= sc.bMax; ib++) {
      for (let ic = sc.cMin; ic <= sc.cMax; ic++) {
        const img = ia !== 0 || ib !== 0 || ic !== 0;
        const shiftX = ia * ax + ib * bx + ic * cx;
        const shiftY = ia * ay + ib * by + ic * cy;
        const shiftZ = ia * az + ib * bz + ic * cz;
        const doDim = img && dimImages;

        for (let i = 0; i < visibleBase; i++) {
          const b3 = i * 3;
          const o3 = out * 3;
          positions[o3] = basePos[b3] + shiftX;
          positions[o3 + 1] = basePos[b3 + 1] + shiftY;
          positions[o3 + 2] = basePos[b3 + 2] + shiftZ;

          let r = baseCol[b3];
          let g = baseCol[b3 + 1];
          let b = baseCol[b3 + 2];
          if (doDim) {
            // Pure RGB desaturation + darkening while keeping geometry 100% opaque.
            const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            r = (r + (lum - r) * IMAGE_DESATURATE) * IMAGE_BRIGHTNESS;
            g = (g + (lum - g) * IMAGE_DESATURATE) * IMAGE_BRIGHTNESS;
            b = (b + (lum - b) * IMAGE_DESATURATE) * IMAGE_BRIGHTNESS;
          }
          colors[o3] = r;
          colors[o3 + 1] = g;
          colors[o3 + 2] = b;
          radii[out] = doDim ? baseRad[i] * 0.9 : baseRad[i];
          isImage[out] = img ? 1 : 0;
          sourceIndex[out] = baseSrcIdx[i];
          speciesIndex[out] = baseSpecIdx[i];
          atomId[out] = baseAtomId[i];
          replicaShift[o3] = ia;
          replicaShift[o3 + 1] = ib;
          replicaShift[o3 + 2] = ic;
          out++;
        }
      }
    }
  }

  return {
    count: totalCount,
    visibleBase,
    replicas,
    positions,
    colors,
    radii,
    isImage,
    sourceIndex,
    speciesIndex,
    atomId,
    hasAtomIds,
    replicaShift,
  };
}

const BOX_EDGES = [
  [0, 1], [1, 3], [3, 2], [2, 0], // bottom face
  [4, 5], [5, 7], [7, 6], [6, 4], // top face
  [0, 4], [1, 5], [2, 6], [3, 7], // vertical edges
];

function appendCellEdges(target, ox, oy, oz, m) {
  const ax = m[0], ay = m[1], az = m[2];
  const bx = m[3], by = m[4], bz = m[5];
  const cx = m[6], cy = m[7], cz = m[8];

  const corners = [
    [ox, oy, oz],
    [ox + ax, oy + ay, oz + az],
    [ox + bx, oy + by, oz + bz],
    [ox + ax + bx, oy + ay + by, oz + az + bz],
    [ox + cx, oy + cy, oz + cz],
    [ox + ax + cx, oy + ay + cy, oz + az + cz],
    [ox + bx + cx, oy + by + cy, oz + bz + cz],
    [ox + ax + bx + cx, oy + ay + by + cy, oz + az + bz + cz],
  ];

  for (let i = 0; i < BOX_EDGES.length; i++) {
    const [u, v] = BOX_EDGES[i];
    target.push(
      corners[u][0], corners[u][1], corners[u][2],
      corners[v][0], corners[v][1], corners[v][2],
    );
  }
}

/**
 * Build line segment arrays for the primary cell wireframe and optional supercell replicas.
 */
export function buildBoxWireframeSegments(boxOrigin, boxMatrix, supercell) {
  if (!boxMatrix || !invertBoxMatrix3x3(boxMatrix)) {
    return { primary: new Float32Array(0), images: new Float32Array(0) };
  }
  const ox = boxOrigin ? boxOrigin[0] : 0;
  const oy = boxOrigin ? boxOrigin[1] : 0;
  const oz = boxOrigin ? boxOrigin[2] : 0;

  const primaryList = [];
  appendCellEdges(primaryList, ox, oy, oz, boxMatrix);

  const imageList = [];
  if (supercell) {
    const ax = boxMatrix[0], ay = boxMatrix[1], az = boxMatrix[2];
    const bx = boxMatrix[3], by = boxMatrix[4], bz = boxMatrix[5];
    const cx = boxMatrix[6], cy = boxMatrix[7], cz = boxMatrix[8];
    for (let ia = supercell.aMin; ia <= supercell.aMax; ia++) {
      for (let ib = supercell.bMin; ib <= supercell.bMax; ib++) {
        for (let ic = supercell.cMin; ic <= supercell.cMax; ic++) {
          if (ia === 0 && ib === 0 && ic === 0) continue;
          appendCellEdges(
            imageList,
            ox + ia * ax + ib * bx + ic * cx,
            oy + ia * ay + ib * by + ic * cy,
            oz + ia * az + ib * bz + ic * cz,
            boxMatrix,
          );
        }
      }
    }
  }

  return {
    primary: new Float32Array(primaryList),
    images: new Float32Array(imageList),
  };
}

/**
 * Compute bounding center and radius from box (if valid) or atom coordinates.
 */
export function computeBounds(frame, supercell = null) {
  if (frame && frame.hasBox && frame.boxMatrix && invertBoxMatrix3x3(frame.boxMatrix)) {
    const m = frame.boxMatrix;
    const ox = frame.boxOrigin ? frame.boxOrigin[0] : 0;
    const oy = frame.boxOrigin ? frame.boxOrigin[1] : 0;
    const oz = frame.boxOrigin ? frame.boxOrigin[2] : 0;
    const sc = supercell || { aMin: 0, aMax: 0, bMin: 0, bMax: 0, cMin: 0, cMax: 0 };

    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (const fa of [sc.aMin, sc.aMax + 1]) {
      for (const fb of [sc.bMin, sc.bMax + 1]) {
        for (const fc of [sc.cMin, sc.cMax + 1]) {
          const x = ox + fa * m[0] + fb * m[3] + fc * m[6];
          const y = oy + fa * m[1] + fb * m[4] + fc * m[7];
          const z = oz + fa * m[2] + fb * m[5] + fc * m[8];
          if (x < minX) minX = x;
          if (y < minY) minY = y;
          if (z < minZ) minZ = z;
          if (x > maxX) maxX = x;
          if (y > maxY) maxY = y;
          if (z > maxZ) maxZ = z;
        }
      }
    }
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
    return { center: [cx, cy, cz], radius: Math.max(1.0, 0.5 * Math.hypot(dx, dy, dz)) };
  }

  if (frame && frame.nAtoms > 0) {
    const p = frame.positions;
    let minX = Infinity, minY = Infinity, minZ = Infinity;
    let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
    for (let i = 0; i < frame.nAtoms; i++) {
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      if (x < minX) minX = x;
      if (y < minY) minY = y;
      if (z < minZ) minZ = z;
      if (x > maxX) maxX = x;
      if (y > maxY) maxY = y;
      if (z > maxZ) maxZ = z;
    }
    const cx = 0.5 * (minX + maxX);
    const cy = 0.5 * (minY + maxY);
    const cz = 0.5 * (minZ + maxZ);
    const dx = maxX - minX, dy = maxY - minY, dz = maxZ - minZ;
    return { center: [cx, cy, cz], radius: Math.max(1.0, 0.5 * Math.hypot(dx, dy, dz)) };
  }

  return { center: [0, 0, 0], radius: 10.0 };
}
