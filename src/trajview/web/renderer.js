// Pure WebGL2 instanced molecular renderer (VDW spheres, two-tone DynamicBonds,
// wireframe box/supercell, and lower-left XYZ axes triad).

const SPHERE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aVertPos;
layout(location = 1) in vec3 aVertNormal;
layout(location = 2) in vec3 aInstPos;
layout(location = 3) in vec3 aInstColor;
layout(location = 4) in float aInstRadius;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vNormalView;
out vec3 vPosView;
out vec3 vColor;

void main() {
  vec3 worldPos = aInstPos + aVertPos * aInstRadius;
  vec4 viewPos = uView * vec4(worldPos, 1.0);
  vPosView = viewPos.xyz;
  vNormalView = mat3(uView) * aVertNormal;
  vColor = aInstColor;
  gl_Position = uProj * viewPos;
}
`;

const BOND_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aVertPos;     // unit cylinder: x,z in [-1,1], y in [0,1]
layout(location = 1) in vec3 aVertNormal;  // (nx, 0, nz)
layout(location = 2) in vec3 aPosA;
layout(location = 3) in vec3 aPosB;
layout(location = 4) in vec3 aColorA;
layout(location = 5) in vec3 aColorB;

uniform mat4 uView;
uniform mat4 uProj;
uniform float uBondRadius;

out vec3 vNormalView;
out vec3 vPosView;
out vec3 vColorA;
out vec3 vColorB;
out float vT;

void main() {
  vec3 axis = aPosB - aPosA;
  float len = length(axis);
  vec3 up = len > 1e-6 ? axis / len : vec3(0.0, 1.0, 0.0);
  vec3 helper = abs(up.y) < 0.99 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
  vec3 right = normalize(cross(helper, up));
  vec3 forward = cross(right, up);

  vec3 local = right * (aVertPos.x * uBondRadius)
             + up * (aVertPos.y * len)
             + forward * (aVertPos.z * uBondRadius);
  vec3 worldPos = aPosA + local;
  vec3 worldNormal = normalize(right * aVertNormal.x + forward * aVertNormal.z);

  vec4 viewPos = uView * vec4(worldPos, 1.0);
  vPosView = viewPos.xyz;
  vNormalView = mat3(uView) * worldNormal;
  vColorA = aColorA;
  vColorB = aColorB;
  vT = aVertPos.y;
  gl_Position = uProj * viewPos;
}
`;

const LIT_FS = `#version 300 es
precision highp float;

in vec3 vNormalView;
in vec3 vPosView;
in vec3 vColor;

uniform vec3 uBgColor;
uniform int uDepthCue;
uniform float uFogNear;
uniform float uFogFar;

out vec4 fragColor;

void main() {
  vec3 N = normalize(vNormalView);
  vec3 V = normalize(-vPosView);

  // vmd.rc style: two directional lights (key + fill) + subtle ambient, opaque Blinn-Phong
  vec3 L0 = normalize(vec3(0.45, 0.65, 0.72));
  vec3 L1 = normalize(vec3(-0.65, -0.25, 0.55));

  float diff0 = max(dot(N, L0), 0.0);
  float diff1 = max(dot(N, L1), 0.0);

  vec3 H0 = normalize(L0 + V);
  float spec0 = pow(max(dot(N, H0), 0.0), 42.0) * 0.28;

  vec3 H1 = normalize(L1 + V);
  float spec1 = pow(max(dot(N, H1), 0.0), 24.0) * 0.08;

  vec3 color = vColor * (0.24 + 0.68 * diff0 + 0.28 * diff1) + vec3(spec0 + spec1);

  if (uDepthCue != 0) {
    float dist = length(vPosView);
    float fog = clamp((dist - uFogNear) / max(1e-4, uFogFar - uFogNear), 0.0, 1.0);
    color = mix(color, uBgColor, fog * 0.65);
  }

  fragColor = vec4(color, 1.0);
}
`;

const BOND_FS = `#version 300 es
precision highp float;

in vec3 vNormalView;
in vec3 vPosView;
in vec3 vColorA;
in vec3 vColorB;
in float vT;

uniform vec3 uBgColor;
uniform int uDepthCue;
uniform float uFogNear;
uniform float uFogFar;

out vec4 fragColor;

void main() {
  vec3 base = vT < 0.5 ? vColorA : vColorB;
  vec3 N = normalize(vNormalView);
  vec3 V = normalize(-vPosView);

  vec3 L0 = normalize(vec3(0.45, 0.65, 0.72));
  vec3 L1 = normalize(vec3(-0.65, -0.25, 0.55));

  float diff0 = max(dot(N, L0), 0.0);
  float diff1 = max(dot(N, L1), 0.0);
  vec3 H0 = normalize(L0 + V);
  float spec0 = pow(max(dot(N, H0), 0.0), 36.0) * 0.22;

  vec3 color = base * (0.26 + 0.66 * diff0 + 0.26 * diff1) + vec3(spec0);

  if (uDepthCue != 0) {
    float dist = length(vPosView);
    float fog = clamp((dist - uFogNear) / max(1e-4, uFogFar - uFogNear), 0.0, 1.0);
    color = mix(color, uBgColor, fog * 0.65);
  }

  fragColor = vec4(color, 1.0);
}
`;

const LINE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uView;
uniform mat4 uProj;

out vec3 vColor;

void main() {
  vColor = aColor;
  gl_Position = uProj * uView * vec4(aPos, 1.0);
}
`;

const LINE_FS = `#version 300 es
precision highp float;

in vec3 vColor;
uniform float uAlpha;
out vec4 fragColor;

void main() {
  fragColor = vec4(vColor, uAlpha);
}
`;

const UNIFORM_LINE_VS = `#version 300 es
precision highp float;

layout(location = 0) in vec3 aPos;
uniform mat4 uView;
uniform mat4 uProj;

void main() {
  gl_Position = uProj * uView * vec4(aPos, 1.0);
}
`;

const UNIFORM_LINE_FS = `#version 300 es
precision highp float;

uniform vec4 uColor;
out vec4 fragColor;

void main() {
  fragColor = uColor;
}
`;

function compileShader(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(shader);
    gl.deleteShader(shader);
    throw new Error(`Shader compile error: ${info}`);
  }
  return shader;
}

function createProgram(gl, vsSource, fsSource) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSource);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSource);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog);
    gl.deleteProgram(prog);
    throw new Error(`Program link error: ${info}`);
  }
  return prog;
}

export function buildUvSphere(slices = 20, stacks = 14) {
  const positions = [];
  const normals = [];
  const indices = [];

  for (let st = 0; st <= stacks; st++) {
    const phi = (st / stacks) * Math.PI;
    const sinP = Math.sin(phi);
    const cosP = Math.cos(phi);
    for (let sl = 0; sl <= slices; sl++) {
      const theta = (sl / slices) * Math.PI * 2;
      const x = sinP * Math.cos(theta);
      const y = cosP;
      const z = sinP * Math.sin(theta);
      positions.push(x, y, z);
      normals.push(x, y, z);
    }
  }

  const stride = slices + 1;
  for (let st = 0; st < stacks; st++) {
    for (let sl = 0; sl < slices; sl++) {
      const a = st * stride + sl;
      const b = a + stride;
      // Outward CCW winding matching gl.frontFace(gl.CCW) + gl.cullFace(gl.BACK).
      indices.push(a, a + 1, b);
      indices.push(b, a + 1, b + 1);
    }
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}

export function buildUnitCylinder(sides = 12) {
  const positions = [];
  const normals = [];
  const indices = [];

  // Duplicate midpoint ring at y = 0.5 so two-tone half-bond split is crisp
  const rings = [0.0, 0.5, 0.5, 1.0];
  for (let r = 0; r < rings.length; r++) {
    const y = rings[r];
    for (let s = 0; s <= sides; s++) {
      const ang = (s / sides) * Math.PI * 2;
      const x = Math.cos(ang);
      const z = Math.sin(ang);
      positions.push(x, y, z);
      normals.push(x, 0, z);
    }
  }

  const stride = sides + 1;
  // Bottom half: ring 0 -> ring 1 (outward CCW with right-handed BOND_VS basis)
  for (let s = 0; s < sides; s++) {
    const a = s;
    const b = a + stride;
    indices.push(a, b, a + 1);
    indices.push(b, b + 1, a + 1);
  }
  // Top half: ring 2 -> ring 3
  const base = 2 * stride;
  for (let s = 0; s < sides; s++) {
    const a = base + s;
    const b = a + stride;
    indices.push(a, b, a + 1);
    indices.push(b, b + 1, a + 1);
  }

  return {
    positions: new Float32Array(positions),
    normals: new Float32Array(normals),
    indices: new Uint16Array(indices),
  };
}

function orthoMatrix(l, r, b, t, n, f) {
  return new Float32Array([
    2 / (r - l), 0, 0, 0,
    0, 2 / (t - b), 0, 0,
    0, 0, -2 / (f - n), 0,
    -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n), 1,
  ]);
}

export class MolecularRenderer {
  constructor(canvas) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", {
      antialias: true,
      alpha: true,
      premultipliedAlpha: false,
      depth: true,
      powerPreference: "high-performance",
    });
    if (!gl) {
      throw new Error(
        "WebGL2 is not available in this browser. Enable hardware acceleration or try a modern Chromium/Firefox browser.",
      );
    }
    this.gl = gl;

    this.atomCount = 0;
    this.bondCount = 0;
    this.primaryBoxVerts = 0;
    this.imageBoxVerts = 0;
    this.selectionVerts = 0;
    this.measurementVerts = 0;
    this.bgColor = [17 / 255, 22 / 255, 29 / 255]; // #11161d
    this.isLightTheme = false;
    this.depthCue = false;
    this.showVdw = true;
    this.showBonds = true;
    this.showBox = true;
    this.bondRadius = 0.1;
    this.width = 1;
    this.height = 1;
    this.dpr = 1;

    this._initPrograms();
    this._initSphereBuffers();
    this._initBondBuffers();
    this._initLineBuffers();
    this._initAxesBuffers();

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    gl.enable(gl.CULL_FACE);
    gl.frontFace(gl.CCW);
    gl.cullFace(gl.BACK);

    this.resize();
  }

  _initPrograms() {
    const gl = this.gl;
    this.sphereProg = createProgram(gl, SPHERE_VS, LIT_FS);
    this.sphereLoc = {
      uView: gl.getUniformLocation(this.sphereProg, "uView"),
      uProj: gl.getUniformLocation(this.sphereProg, "uProj"),
      uBgColor: gl.getUniformLocation(this.sphereProg, "uBgColor"),
      uDepthCue: gl.getUniformLocation(this.sphereProg, "uDepthCue"),
      uFogNear: gl.getUniformLocation(this.sphereProg, "uFogNear"),
      uFogFar: gl.getUniformLocation(this.sphereProg, "uFogFar"),
    };

    this.bondProg = createProgram(gl, BOND_VS, BOND_FS);
    this.bondLoc = {
      uView: gl.getUniformLocation(this.bondProg, "uView"),
      uProj: gl.getUniformLocation(this.bondProg, "uProj"),
      uBondRadius: gl.getUniformLocation(this.bondProg, "uBondRadius"),
      uBgColor: gl.getUniformLocation(this.bondProg, "uBgColor"),
      uDepthCue: gl.getUniformLocation(this.bondProg, "uDepthCue"),
      uFogNear: gl.getUniformLocation(this.bondProg, "uFogNear"),
      uFogFar: gl.getUniformLocation(this.bondProg, "uFogFar"),
    };

    this.boxProg = createProgram(gl, UNIFORM_LINE_VS, UNIFORM_LINE_FS);
    this.boxLoc = {
      uView: gl.getUniformLocation(this.boxProg, "uView"),
      uProj: gl.getUniformLocation(this.boxProg, "uProj"),
      uColor: gl.getUniformLocation(this.boxProg, "uColor"),
    };

    this.axesProg = createProgram(gl, LINE_VS, LINE_FS);
    this.axesLoc = {
      uView: gl.getUniformLocation(this.axesProg, "uView"),
      uProj: gl.getUniformLocation(this.axesProg, "uProj"),
      uAlpha: gl.getUniformLocation(this.axesProg, "uAlpha"),
    };
  }

  _initSphereBuffers() {
    const gl = this.gl;
    const mesh = buildUvSphere(20, 14);
    this.sphereIndexCount = mesh.indices.length;

    this.sphereVao = gl.createVertexArray();
    gl.bindVertexArray(this.sphereVao);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

    this.atomPosBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomPosBuf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);

    this.atomColBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomColBuf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(3, 1);

    this.atomRadBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomRadBuf);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(4, 1);

    gl.bindVertexArray(null);
  }

  _initBondBuffers() {
    const gl = this.gl;
    const mesh = buildUnitCylinder(12);
    this.bondIndexCount = mesh.indices.length;

    this.bondVao = gl.createVertexArray();
    gl.bindVertexArray(this.bondVao);

    const posBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    const idxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

    this.bondPosABuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondPosABuf);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(2, 1);

    this.bondPosBBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondPosBBuf);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(3, 1);

    this.bondColABuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondColABuf);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(4, 1);

    this.bondColBBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondColBBuf);
    gl.enableVertexAttribArray(5);
    gl.vertexAttribPointer(5, 3, gl.FLOAT, false, 0, 0);
    gl.vertexAttribDivisor(5, 1);

    gl.bindVertexArray(null);
  }

  _initLineBuffers() {
    const gl = this.gl;

    this.primaryBoxVao = gl.createVertexArray();
    gl.bindVertexArray(this.primaryBoxVao);
    this.primaryBoxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.primaryBoxBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.imageBoxVao = gl.createVertexArray();
    gl.bindVertexArray(this.imageBoxVao);
    this.imageBoxBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.imageBoxBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.selectionVao = gl.createVertexArray();
    gl.bindVertexArray(this.selectionVao);
    this.selectionBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selectionBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.measurementVao = gl.createVertexArray();
    gl.bindVertexArray(this.measurementVao);
    this.measurementBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, this.measurementBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
  }

  _initAxesBuffers() {
    const gl = this.gl;
    const verts = new Float32Array([
      0, 0, 0,  1, 0, 0,
      0, 0, 0,  0, 1, 0,
      0, 0, 0,  0, 0, 1,
    ]);
    const colors = new Float32Array([
      0.94, 0.27, 0.27,  0.94, 0.27, 0.27,
      0.24, 0.78, 0.36,  0.24, 0.78, 0.36,
      0.22, 0.56, 0.96,  0.22, 0.56, 0.96,
    ]);
    this.axesVao = gl.createVertexArray();
    gl.bindVertexArray(this.axesVao);

    const vBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vBuf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

    const cBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, cBuf);
    gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);

    gl.bindVertexArray(null);
    this.axesProj = orthoMatrix(-1.45, 1.45, -1.45, 1.45, -5, 5);
  }

  setLightTheme(isLight) {
    this.isLightTheme = Boolean(isLight);
    if (this.isLightTheme) {
      this.bgColor = [248 / 255, 249 / 255, 250 / 255]; // #f8f9fa
    } else {
      this.bgColor = [17 / 255, 22 / 255, 29 / 255];    // #11161d
    }
  }

  resize() {
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(rect.width * dpr));
    const h = Math.max(1, Math.floor(rect.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
    }
    this.width = w;
    this.height = h;
    this.dpr = dpr;
  }

  uploadAtoms(sceneAtoms) {
    const gl = this.gl;
    this.atomCount = sceneAtoms.count;
    if (sceneAtoms.count === 0) return;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomPosBuf);
    gl.bufferData(gl.ARRAY_BUFFER, sceneAtoms.positions, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomColBuf);
    gl.bufferData(gl.ARRAY_BUFFER, sceneAtoms.colors, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.atomRadBuf);
    gl.bufferData(gl.ARRAY_BUFFER, sceneAtoms.radii, gl.DYNAMIC_DRAW);
  }

  uploadBonds(bonds) {
    const gl = this.gl;
    this.bondCount = bonds.count;
    if (bonds.count === 0) return;

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondPosABuf);
    gl.bufferData(gl.ARRAY_BUFFER, bonds.posA, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondPosBBuf);
    gl.bufferData(gl.ARRAY_BUFFER, bonds.posB, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondColABuf);
    gl.bufferData(gl.ARRAY_BUFFER, bonds.colorA, gl.DYNAMIC_DRAW);

    gl.bindBuffer(gl.ARRAY_BUFFER, this.bondColBBuf);
    gl.bufferData(gl.ARRAY_BUFFER, bonds.colorB, gl.DYNAMIC_DRAW);
  }

  uploadBox(wireframe) {
    const gl = this.gl;
    this.primaryBoxVerts = wireframe.primary.length / 3;
    if (this.primaryBoxVerts > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.primaryBoxBuf);
      gl.bufferData(gl.ARRAY_BUFFER, wireframe.primary, gl.DYNAMIC_DRAW);
    }

    this.imageBoxVerts = wireframe.images.length / 3;
    if (this.imageBoxVerts > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, this.imageBoxBuf);
      gl.bufferData(gl.ARRAY_BUFFER, wireframe.images, gl.DYNAMIC_DRAW);
    }
  }

  uploadSelectionMarker(pos, radius) {
    const gl = this.gl;
    if (!pos) {
      this.selectionVerts = 0;
      return;
    }
    const [x, y, z] = pos;
    const r = Math.max(0.28, radius * 1.45);
    // Wireframe octahedron around the selected atom
    const verts = new Float32Array([
      x + r, y, z,  x, y + r, z,
      x, y + r, z,  x - r, y, z,
      x - r, y, z,  x, y - r, z,
      x, y - r, z,  x + r, y, z,
      x + r, y, z,  x, y, z + r,
      x - r, y, z,  x, y, z + r,
      x, y + r, z,  x, y, z + r,
      x, y - r, z,  x, y, z + r,
      x + r, y, z,  x, y, z - r,
      x - r, y, z,  x, y, z - r,
      x, y + r, z,  x, y, z - r,
      x, y - r, z,  x, y, z - r,
    ]);
    this.selectionVerts = verts.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.selectionBuf);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
  }

  uploadMeasurementLines(segments) {
    const gl = this.gl;
    if (!segments || segments.length === 0) {
      this.measurementVerts = 0;
      return;
    }
    this.measurementVerts = segments.length / 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.measurementBuf);
    gl.bufferData(gl.ARRAY_BUFFER, segments, gl.DYNAMIC_DRAW);
  }

  getMaxExportDims() {
    const gl = this.gl;
    const vpDims = gl.getParameter(gl.MAX_VIEWPORT_DIMS);
    const rbSize = gl.getParameter(gl.MAX_RENDERBUFFER_SIZE) || 4096;
    const maxW = Math.min(vpDims ? vpDims[0] : 4096, rbSize);
    const maxH = Math.min(vpDims ? vpDims[1] : 4096, rbSize);
    return { maxWidth: Math.max(2, maxW), maxHeight: Math.max(2, maxH) };
  }

  render(camera) {
    return this._renderScene(camera, {
      transparentBackground: false,
      triadSizePx: null,
      triadPadPx: null,
    });
  }

  /**
   * Synchronously render at (targetWidth, targetHeight), invoke `onFrameReady` in the same tick
   * (safe with preserveDrawingBuffer: false), then restore the original drawing buffer.
   */
  renderForExport(camera, targetWidth, targetHeight, options = {}, onFrameReady = null) {
    const gl = this.gl;
    const maxDims = this.getMaxExportDims();
    let w = Math.max(2, Math.floor(targetWidth));
    let h = Math.max(2, Math.floor(targetHeight));
    let clamped = false;
    if (w > maxDims.maxWidth || h > maxDims.maxHeight) {
      const s = Math.min(maxDims.maxWidth / w, maxDims.maxHeight / h);
      w = Math.max(2, Math.floor(w * s));
      h = Math.max(2, Math.floor(h * s));
      clamped = true;
    }

    const origW = this.canvas.width;
    const origH = this.canvas.height;
    const origStateW = this.width;
    const origStateH = this.height;
    const origDpr = this.dpr;
    const transparent = Boolean(options.transparentBackground);
    const exportScale = Math.max(1.0, Math.min(w, h) / 720);

    try {
      this.canvas.width = w;
      this.canvas.height = h;
      this.width = w;
      this.height = h;
      const triadSizePx = Math.min(w, h, Math.round(76 * exportScale));
      const triadPadPx = Math.round(14 * exportScale);
      const axisLabels = this._renderScene(camera, {
        transparentBackground: transparent,
        triadSizePx,
        triadPadPx,
      });
      gl.flush();
      if (typeof onFrameReady === "function") {
        onFrameReady(this.canvas, {
          width: w,
          height: h,
          axisLabels,
          clamped,
        });
      }
      return { width: w, height: h, clamped };
    } finally {
      this.canvas.width = origW;
      this.canvas.height = origH;
      this.width = origStateW;
      this.height = origStateH;
      this.dpr = origDpr;
      this._renderScene(camera, {
        transparentBackground: false,
        triadSizePx: null,
        triadPadPx: null,
      });
    }
  }

  _renderScene(camera, opts = {}) {
    const gl = this.gl;
    const transparent = Boolean(opts.transparentBackground);
    gl.viewport(0, 0, this.width, this.height);
    if (transparent) {
      gl.clearColor(0.0, 0.0, 0.0, 0.0);
    } else {
      gl.clearColor(this.bgColor[0], this.bgColor[1], this.bgColor[2], 1.0);
    }
    gl.depthMask(true);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = this.width / Math.max(1, this.height);
    const view = camera.getViewMatrix();
    const proj = camera.getProjectionMatrix(aspect);
    const fogNear = Math.max(0.1, camera.distance - camera.sceneRadius * 0.6);
    const fogFar = camera.distance + camera.sceneRadius * 1.9;
    const cueFlag = this.depthCue && !transparent ? 1 : 0;

    // Strictly opaque pass for spheres and bonds: depth write ON, blending OFF, CCW back-face culling
    gl.disable(gl.BLEND);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.frontFace(gl.CCW);
    gl.cullFace(gl.BACK);

    if (this.showVdw && this.atomCount > 0) {
      gl.useProgram(this.sphereProg);
      gl.uniformMatrix4fv(this.sphereLoc.uView, false, view);
      gl.uniformMatrix4fv(this.sphereLoc.uProj, false, proj);
      gl.uniform3fv(this.sphereLoc.uBgColor, this.bgColor);
      gl.uniform1i(this.sphereLoc.uDepthCue, cueFlag);
      gl.uniform1f(this.sphereLoc.uFogNear, fogNear);
      gl.uniform1f(this.sphereLoc.uFogFar, fogFar);
      gl.bindVertexArray(this.sphereVao);
      gl.drawElementsInstanced(
        gl.TRIANGLES,
        this.sphereIndexCount,
        gl.UNSIGNED_SHORT,
        0,
        this.atomCount,
      );
    }

    if (this.showBonds && this.bondCount > 0) {
      gl.useProgram(this.bondProg);
      gl.uniformMatrix4fv(this.bondLoc.uView, false, view);
      gl.uniformMatrix4fv(this.bondLoc.uProj, false, proj);
      gl.uniform1f(this.bondLoc.uBondRadius, this.bondRadius);
      gl.uniform3fv(this.bondLoc.uBgColor, this.bgColor);
      gl.uniform1i(this.bondLoc.uDepthCue, cueFlag);
      gl.uniform1f(this.bondLoc.uFogNear, fogNear);
      gl.uniform1f(this.bondLoc.uFogFar, fogFar);
      gl.bindVertexArray(this.bondVao);
      gl.drawElementsInstanced(
        gl.TRIANGLES,
        this.bondIndexCount,
        gl.UNSIGNED_SHORT,
        0,
        this.bondCount,
      );
    }

    // Translucent line pass only for wireframe box / replica guides / selection marker / measurements
    if (
      (this.showBox && (this.imageBoxVerts > 0 || this.primaryBoxVerts > 0)) ||
      this.selectionVerts > 0 ||
      this.measurementVerts > 0
    ) {
      gl.enable(gl.BLEND);
      // Preserve destination alpha=1.0 on opaque viewport and accurate line alpha on transparent PNGs.
      gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(this.boxProg);
      gl.uniformMatrix4fv(this.boxLoc.uView, false, view);
      gl.uniformMatrix4fv(this.boxLoc.uProj, false, proj);

      if (this.showBox && this.imageBoxVerts > 0) {
        gl.uniform4f(
          this.boxLoc.uColor,
          this.isLightTheme ? 0.35 : 0.65,
          this.isLightTheme ? 0.42 : 0.72,
          this.isLightTheme ? 0.50 : 0.80,
          this.isLightTheme ? 0.30 : 0.24,
        );
        gl.bindVertexArray(this.imageBoxVao);
        gl.drawArrays(gl.LINES, 0, this.imageBoxVerts);
      }

      if (this.showBox && this.primaryBoxVerts > 0) {
        gl.uniform4f(
          this.boxLoc.uColor,
          this.isLightTheme ? 0.12 : 0.86,
          this.isLightTheme ? 0.16 : 0.90,
          this.isLightTheme ? 0.22 : 0.95,
          0.78,
        );
        gl.bindVertexArray(this.primaryBoxVao);
        gl.drawArrays(gl.LINES, 0, this.primaryBoxVerts);
      }

      if (this.selectionVerts > 0) {
        gl.uniform4f(
          this.boxLoc.uColor,
          this.isLightTheme ? 0.95 : 1.0,
          this.isLightTheme ? 0.52 : 0.84,
          0.12,
          0.95,
        );
        gl.bindVertexArray(this.selectionVao);
        gl.drawArrays(gl.LINES, 0, this.selectionVerts);
      }

      if (this.measurementVerts > 0) {
        // High-contrast cyan-yellow lines visible both outside and inside DynamicBonds cylinders.
        gl.bindVertexArray(this.measurementVao);
        gl.depthMask(false);
        gl.depthFunc(gl.GREATER);
        gl.uniform4f(
          this.boxLoc.uColor,
          this.isLightTheme ? 0.0 : 0.35,
          this.isLightTheme ? 0.58 : 0.95,
          this.isLightTheme ? 0.72 : 0.85,
          0.55,
        );
        gl.drawArrays(gl.LINES, 0, this.measurementVerts);
        gl.depthFunc(gl.LEQUAL);
        gl.uniform4f(
          this.boxLoc.uColor,
          this.isLightTheme ? 0.0 : 0.25,
          this.isLightTheme ? 0.65 : 1.0,
          this.isLightTheme ? 0.75 : 0.82,
          1.0,
        );
        gl.drawArrays(gl.LINES, 0, this.measurementVerts);
        gl.depthMask(true);
      }

      gl.disable(gl.BLEND);
      gl.depthMask(true);
    }

    // Lower-left XYZ axes triad synced with camera rotation (vmd.rc: axes location lowerleft)
    const triadSizeCss = opts.triadSizePx !== null && opts.triadSizePx !== undefined ? opts.triadSizePx : 76;
    const padCss = opts.triadPadPx !== null && opts.triadPadPx !== undefined ? opts.triadPadPx : 14;
    const triadPx =
      opts.triadSizePx !== null && opts.triadSizePx !== undefined
        ? Math.min(this.width, this.height, Math.floor(opts.triadSizePx))
        : Math.min(this.width, this.height, Math.floor(triadSizeCss * this.dpr));
    const padPx =
      opts.triadPadPx !== null && opts.triadPadPx !== undefined
        ? Math.floor(opts.triadPadPx)
        : Math.floor(padCss * this.dpr);
    const rot = camera.getRotationMatrix();
    gl.viewport(padPx, padPx, triadPx, triadPx);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.axesProg);
    gl.uniformMatrix4fv(this.axesLoc.uView, false, rot);
    gl.uniformMatrix4fv(this.axesLoc.uProj, false, this.axesProj);
    gl.uniform1f(this.axesLoc.uAlpha, 1.0);
    gl.bindVertexArray(this.axesVao);
    gl.drawArrays(gl.LINES, 0, 6);

    gl.bindVertexArray(null);
    gl.viewport(0, 0, this.width, this.height);

    return this._computeAxisLabelPositions(rot, triadSizeCss, padCss);
  }

  _computeAxisLabelPositions(rot, triadSizeCss, padCss) {
    const vectors = [
      { label: "X", v: [1.18, 0, 0], color: "#f03e3e" },
      { label: "Y", v: [0, 1.18, 0], color: "#37b24d" },
      { label: "Z", v: [0, 0, 1.18], color: "#339af0" },
    ];
    return vectors.map(({ label, v, color }) => {
      const vx = rot[0] * v[0] + rot[4] * v[1] + rot[8] * v[2];
      const vy = rot[1] * v[0] + rot[5] * v[1] + rot[9] * v[2];
      const ndcX = vx / 1.45;
      const ndcY = vy / 1.45;
      return {
        label,
        color,
        x: padCss + (ndcX * 0.5 + 0.5) * triadSizeCss,
        y: padCss + (ndcY * 0.5 + 0.5) * triadSizeCss,
      };
    });
  }
}
