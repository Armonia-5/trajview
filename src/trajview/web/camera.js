// Smooth orbit camera with clamped pitch (no gimbal glitch), pan, zoom, and fit/reset.

const MIN_PITCH = -Math.PI * 0.5 + 0.01;
const MAX_PITCH = Math.PI * 0.5 - 0.01;
const FOV_Y = (45 * Math.PI) / 180;

function normalize3(v) {
  const len = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / len, v[1] / len, v[2] / len];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export class OrbitCamera {
  constructor() {
    this.target = [0, 0, 0];
    this.yaw = 0.65;
    this.pitch = 0.42;
    this.distance = 25.0;
    this.minDistance = 0.5;
    this.maxDistance = 5000.0;
    this.sceneRadius = 10.0;
    this.nearClip = 0.1;
  }

  setNearClip(val) {
    const n = Number(val);
    if (!Number.isFinite(n)) return this.nearClip;
    this.nearClip = Math.max(0.05, Math.min(30.0, n));
    return this.nearClip;
  }

  fit(center, radius) {
    const r = Math.max(0.5, Number.isFinite(radius) ? radius : 10.0);
    this.target = [center[0], center[1], center[2]];
    this.sceneRadius = r;
    this.yaw = 0.65;
    this.pitch = 0.42;
    this.distance = (r / Math.sin(FOV_Y * 0.5)) * 1.15;
    this.minDistance = Math.max(0.1, r * 0.05);
    this.maxDistance = Math.max(200, r * 40);
  }

  orbit(deltaX, deltaY) {
    const sensitivity = 0.0075;
    this.yaw -= deltaX * sensitivity;
    this.pitch = Math.max(
      MIN_PITCH,
      Math.min(MAX_PITCH, this.pitch + deltaY * sensitivity),
    );
  }

  pan(deltaX, deltaY, viewportHeight) {
    const h = Math.max(1, viewportHeight);
    const scale = (2.0 * this.distance * Math.tan(FOV_Y * 0.5)) / h;
    const { right, up } = this.getBasis();
    this.target[0] += (-deltaX * right[0] + deltaY * up[0]) * scale;
    this.target[1] += (-deltaX * right[1] + deltaY * up[1]) * scale;
    this.target[2] += (-deltaX * right[2] + deltaY * up[2]) * scale;
  }

  zoom(wheelDeltaY) {
    const factor = Math.exp(wheelDeltaY * 0.0012);
    this.distance = Math.max(
      this.minDistance,
      Math.min(this.maxDistance, this.distance * factor),
    );
  }

  getEyePosition() {
    const cp = Math.cos(this.pitch);
    return [
      this.target[0] + this.distance * cp * Math.sin(this.yaw),
      this.target[1] + this.distance * Math.sin(this.pitch),
      this.target[2] + this.distance * cp * Math.cos(this.yaw),
    ];
  }

  getBasis() {
    const eye = this.getEyePosition();
    const forward = normalize3([
      this.target[0] - eye[0],
      this.target[1] - eye[1],
      this.target[2] - eye[2],
    ]);
    const worldUp = [0, 1, 0];
    const right = normalize3(cross3(forward, worldUp));
    const up = normalize3(cross3(right, forward));
    return { eye, forward, right, up };
  }

  getNearFar() {
    const rawNear = Math.max(0.05, Math.min(30.0, Number.isFinite(this.nearClip) ? this.nearClip : 0.1));
    const far = Math.max(rawNear + 200, this.distance * 10 + this.sceneRadius * 4);
    const near = Math.max(0.05, Math.min(rawNear, far - 1.0));
    return { near, far };
  }

  /**
   * Return column-major 4x4 view matrix.
   */
  getViewMatrix() {
    const { eye, forward, right, up } = this.getBasis();
    const back = [-forward[0], -forward[1], -forward[2]];
    return new Float32Array([
      right[0], up[0], back[0], 0,
      right[1], up[1], back[1], 0,
      right[2], up[2], back[2], 0,
      -dot3(right, eye), -dot3(up, eye), -dot3(back, eye), 1,
    ]);
  }

  /**
   * Return column-major 4x4 rotation-only view matrix (for lower-left XYZ triad).
   */
  getRotationMatrix() {
    const { forward, right, up } = this.getBasis();
    const back = [-forward[0], -forward[1], -forward[2]];
    return new Float32Array([
      right[0], up[0], back[0], 0,
      right[1], up[1], back[1], 0,
      right[2], up[2], back[2], 0,
      0, 0, 0, 1,
    ]);
  }

  /**
   * Center orbit target on a world-space point, preserving orientation.
   */
  focusOn(point, suggestedRadius = null) {
    this.target = [point[0], point[1], point[2]];
    if (suggestedRadius !== null && Number.isFinite(suggestedRadius) && suggestedRadius > 0) {
      const desired = (suggestedRadius / Math.sin(FOV_Y * 0.5)) * 1.15;
      this.distance = Math.max(this.minDistance, Math.min(this.distance, desired));
    }
  }

  /**
   * Cast a world-space unit picking ray from normalized device coordinates [-1, 1].
   */
  screenPointToRay(ndcX, ndcY, aspect) {
    const { eye, forward, right, up } = this.getBasis();
    const tanHalfFov = Math.tan(FOV_Y * 0.5);
    const sx = ndcX * Math.max(0.1, aspect) * tanHalfFov;
    const sy = ndcY * tanHalfFov;
    const dir = normalize3([
      forward[0] + right[0] * sx + up[0] * sy,
      forward[1] + right[1] * sx + up[1] * sy,
      forward[2] + right[2] * sx + up[2] * sy,
    ]);
    return { origin: eye, dir };
  }

  /**
   * Project a 3D world point to CSS pixel coordinates, respecting near/far clip planes.
   */
  projectWorldPoint(point, aspect, viewportWidth, viewportHeight) {
    const { eye, forward } = this.getBasis();
    const { near, far } = this.getNearFar();
    const vx = point[0] - eye[0];
    const vy = point[1] - eye[1];
    const vz = point[2] - eye[2];
    const zDepth = vx * forward[0] + vy * forward[1] + vz * forward[2];
    if (zDepth < near || zDepth > far) {
      return { visible: false, x: 0, y: 0, zDepth, inFrame: false };
    }

    const view = this.getViewMatrix();
    const proj = this.getProjectionMatrix(aspect);
    const ex = view[0] * point[0] + view[4] * point[1] + view[8] * point[2] + view[12];
    const ey = view[1] * point[0] + view[5] * point[1] + view[9] * point[2] + view[13];
    const ez = view[2] * point[0] + view[6] * point[1] + view[10] * point[2] + view[14];
    const ew = view[3] * point[0] + view[7] * point[1] + view[11] * point[2] + view[15];

    const cx = proj[0] * ex + proj[4] * ey + proj[8] * ez + proj[12] * ew;
    const cy = proj[1] * ex + proj[5] * ey + proj[9] * ez + proj[13] * ew;
    const cw = proj[3] * ex + proj[7] * ey + proj[11] * ez + proj[15] * ew;
    if (cw <= 1e-6) {
      return { visible: false, x: 0, y: 0, zDepth, inFrame: false };
    }

    const ndcX = cx / cw;
    const ndcY = cy / cw;
    const x = (ndcX * 0.5 + 0.5) * viewportWidth;
    const y = (1 - (ndcY * 0.5 + 0.5)) * viewportHeight;
    const inFrame = ndcX >= -1.05 && ndcX <= 1.05 && ndcY >= -1.05 && ndcY <= 1.05;
    return { visible: true, x, y, zDepth, inFrame };
  }

  /**
   * Return column-major 4x4 perspective projection matrix.
   */
  getProjectionMatrix(aspect) {
    const { near, far } = this.getNearFar();
    const f = 1.0 / Math.tan(FOV_Y * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / Math.max(0.1, aspect), 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }
}

/**
 * Pick the nearest visible atom along a screen ray, ignoring atoms clipped by nearClip.
 * @returns {number} index into sceneAtoms arrays, or -1 if no hit
 */
export function pickAtomFromScene(camera, sceneAtoms, ndcX, ndcY, aspect) {
  if (!sceneAtoms || sceneAtoms.count === 0) return -1;
  const { near } = camera.getNearFar();
  const { eye, forward } = camera.getBasis();
  const { origin, dir } = camera.screenPointToRay(ndcX, ndcY, aspect);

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

    // Ignore atoms behind or clipped by nearClip along the camera view direction.
    const viewDepth = ocX * forward[0] + ocY * forward[1] + ocZ * forward[2];
    if (viewDepth < near) continue;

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
  return bestIdx;
}
