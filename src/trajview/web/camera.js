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
    const near = Math.max(0.05, this.distance * 0.01);
    const far = Math.max(near + 100, this.distance + this.sceneRadius * 12);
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
