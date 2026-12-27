/**
 * SkelLift WebGL2 3D HDR-Bloom Renderer (zero external dependencies, pure ESM).
 *
 * Features:
 * - Selective MRT HDR-inspired bloom using RGBA8 attachments (iOS Safari WebGL2 safe)
 * - Synthwave twilight sky with segmented glowing sun & procedural starfield
 * - Planar floor reflection + derivative anti-aliased neon cyber grid & arena rings
 * - Flanking glowing cyber monolith pillars for strong 3D parallax
 * - Lit metallic PBR-inspired armored 3D cyber-avatar driven by 2D + KineLift-3D keypoints
 * - Dual 3D plasma sabers with volumetric triangle-strip ribbon trails
 * - Spinning faceted 3D energy crystals, 3D laser walls, shockwave rings, shard particles, and light motes
 * - ACES Filmic tone mapping + vignette
 */

export const AVATAR_THEMES = Object.freeze({
  cyber: {
    name: 'Cyber Valkyrie',
    armor: [0.16, 0.24, 0.36],
    armorDark: [0.06, 0.10, 0.18],
    emissive: [0.15, 0.88, 1.0],
    emissiveAlt: [0.18, 0.92, 0.72],
    rim: [0.22, 0.82, 1.0],
    saberL: [0.12, 0.95, 1.0],
    saberR: [1.0, 0.24, 0.72],
    grid: [0.16, 0.72, 1.0],
    sunTop: [1.0, 0.78, 0.32],
    sunBot: [1.0, 0.18, 0.58],
    skyTop: [0.018, 0.025, 0.085],
    skyHor: [0.18, 0.06, 0.28],
    pillar: [0.14, 0.72, 1.0],
  },
  solar: {
    name: 'Solar Mech',
    armor: [0.34, 0.20, 0.14],
    armorDark: [0.14, 0.08, 0.06],
    emissive: [1.0, 0.55, 0.12],
    emissiveAlt: [1.0, 0.86, 0.22],
    rim: [1.0, 0.62, 0.24],
    saberL: [1.0, 0.88, 0.20],
    saberR: [1.0, 0.26, 0.16],
    grid: [1.0, 0.48, 0.14],
    sunTop: [1.0, 0.94, 0.46],
    sunBot: [1.0, 0.22, 0.12],
    skyTop: [0.045, 0.018, 0.055],
    skyHor: [0.34, 0.10, 0.08],
    pillar: [1.0, 0.54, 0.16],
  },
  astral: {
    name: 'Astral Prism',
    armor: [0.22, 0.16, 0.34],
    armorDark: [0.09, 0.06, 0.16],
    emissive: [0.76, 0.38, 1.0],
    emissiveAlt: [0.28, 0.94, 0.92],
    rim: [0.95, 0.42, 0.88],
    saberL: [0.36, 0.94, 1.0],
    saberR: [0.84, 0.32, 1.0],
    grid: [0.68, 0.34, 1.0],
    sunTop: [0.92, 0.66, 1.0],
    sunBot: [0.22, 0.72, 1.0],
    skyTop: [0.02, 0.014, 0.075],
    skyHor: [0.16, 0.08, 0.34],
    pillar: [0.78, 0.42, 1.0],
  },
});

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function v3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3Len(a) { return Math.hypot(a[0], a[1], a[2]); }
function v3Norm(a) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-6 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
}

function m4Identity() {
  const m = new Float32Array(16);
  m[0] = m[5] = m[10] = m[15] = 1;
  return m;
}

function m4Mul(a, b, out = new Float32Array(16)) {
  for (let c = 0; c < 4; c++) {
    const b0 = b[c * 4];
    const b1 = b[c * 4 + 1];
    const b2 = b[c * 4 + 2];
    const b3 = b[c * 4 + 3];
    out[c * 4 + 0] = a[0] * b0 + a[4] * b1 + a[8] * b2 + a[12] * b3;
    out[c * 4 + 1] = a[1] * b0 + a[5] * b1 + a[9] * b2 + a[13] * b3;
    out[c * 4 + 2] = a[2] * b0 + a[6] * b1 + a[10] * b2 + a[14] * b3;
    out[c * 4 + 3] = a[3] * b0 + a[7] * b1 + a[11] * b2 + a[15] * b3;
  }
  return out;
}

function m4Perspective(fovRad, aspect, near, far) {
  const f = 1 / Math.tan(fovRad * 0.5);
  const m = new Float32Array(16);
  m[0] = f / Math.max(0.01, aspect);
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

function m4LookAt(eye, target, up = [0, 1, 0]) {
  const z = v3Norm(v3Sub(eye, target));
  const x = v3Norm(v3Cross(up, z));
  const y = v3Cross(z, x);
  const m = new Float32Array(16);
  m[0] = x[0]; m[1] = y[0]; m[2] = z[0]; m[3] = 0;
  m[4] = x[1]; m[5] = y[1]; m[6] = z[1]; m[7] = 0;
  m[8] = x[2]; m[9] = y[2]; m[10] = z[2]; m[11] = 0;
  m[12] = -v3Dot(x, eye);
  m[13] = -v3Dot(y, eye);
  m[14] = -v3Dot(z, eye);
  m[15] = 1;
  return m;
}

function m4FromTRS(pos, rotMat3, scale) {
  const m = new Float32Array(16);
  const [sx, sy, sz] = scale;
  m[0] = rotMat3[0] * sx; m[1] = rotMat3[1] * sx; m[2] = rotMat3[2] * sx; m[3] = 0;
  m[4] = rotMat3[3] * sy; m[5] = rotMat3[4] * sy; m[6] = rotMat3[5] * sy; m[7] = 0;
  m[8] = rotMat3[6] * sz; m[9] = rotMat3[7] * sz; m[10] = rotMat3[8] * sz; m[11] = 0;
  m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2]; m[15] = 1;
  return m;
}

function m4Segment(a, b, rStart, rEnd = rStart) {
  const diff = v3Sub(b, a);
  const len = v3Len(diff);
  const up = len > 1e-5 ? v3Scale(diff, 1 / len) : [0, 1, 0];
  const ref = Math.abs(up[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
  const right = v3Norm(v3Cross(up, ref));
  const fwd = v3Cross(right, up);
  const mid = v3Scale(v3Add(a, b), 0.5);
  const r = 0.5 * (rStart + rEnd);
  return m4FromTRS(mid, [...right, ...up, ...fwd], [r, Math.max(0.001, len), r]);
}

function m4Sphere(pos, rx, ry = rx, rz = rx) {
  const m = m4Identity();
  m[0] = rx; m[5] = ry; m[10] = rz;
  m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2];
  return m;
}

function m4RotY(rad) {
  const c = Math.cos(rad), s = Math.sin(rad);
  return [c, 0, -s, 0, 1, 0, s, 0, c];
}

function m4RotXYZ(rx, ry, rz) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  return [
    cy * cz, cx * sz + sx * sy * cz, sx * sz - cx * sy * cz,
    -cy * sz, cx * cz - sx * sy * sz, sx * cz + cx * sy * sz,
    sy, -sx * cy, cx * cy,
  ];
}

function basisFromTorso(lSh, rSh, lHip, rHip) {
  const xAxis = v3Norm(v3Sub(rSh, lSh));
  const shMid = v3Scale(v3Add(lSh, rSh), 0.5);
  const hipMid = v3Scale(v3Add(lHip, rHip), 0.5);
  let yAxis = v3Norm(v3Sub(shMid, hipMid));
  const zAxis = v3Norm(v3Cross(xAxis, yAxis));
  yAxis = v3Norm(v3Cross(zAxis, xAxis));
  return [...xAxis, ...yAxis, ...zAxis];
}

/**
 * Converts mirrored 2D keypoints + optional KineLift-3D keypoints into 17 grounded
 * world-space 3D joints ({ x, y, z, score }) standing around y = 0..2.0, z ≈ 0.
 * Synthesizes heroic standing legs when hips/knees/ankles are missing (seated webcam mode).
 */
export function poseTo3DSkeleton(kpts2d, kpts3d, prevSkeleton = null) {
  if ((!kpts2d || kpts2d.length < 17) && (!kpts3d || kpts3d.length < 17)) {
    return prevSkeleton;
  }

  const has3d = Array.isArray(kpts3d) && kpts3d.length >= 17 &&
    kpts3d.every((p) => p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z));

  // Hip reference for centering X & Z
  let hip2x = 0.5;
  let hip2y = 0.58;
  let scale2d = 2.65;
  if (kpts2d && kpts2d.length >= 17) {
    const lSh = kpts2d[5], rSh = kpts2d[6];
    const lHip = kpts2d[11], rHip = kpts2d[12];
    const shOk = lSh?.score >= 0.2 && rSh?.score >= 0.2;
    const hipOk = lHip?.score >= 0.2 && rHip?.score >= 0.2;
    if (hipOk) {
      hip2x = 0.5 * (lHip.x + rHip.x);
      hip2y = 0.5 * (lHip.y + rHip.y);
    } else if (shOk) {
      hip2x = 0.5 * (lSh.x + rSh.x);
      hip2y = 0.5 * (lSh.y + rSh.y) + 0.23;
    }
    if (shOk && hipOk) {
      const torso2d = Math.hypot(0.5 * (lSh.x + rSh.x) - hip2x, 0.5 * (lSh.y + rSh.y) - hip2y);
      if (torso2d > 0.06 && torso2d < 0.7) {
        scale2d = clamp(0.52 / torso2d, 1.5, 4.2);
      }
    } else if (shOk) {
      const shW = Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y);
      if (shW > 0.05 && shW < 0.65) {
        scale2d = clamp(0.44 / shW, 1.5, 4.2);
      }
    }
  }

  let hip3z = 0;
  let hip3y = 0;
  let hip3x = 0;
  if (has3d) {
    hip3x = 0.5 * (kpts3d[11].x + kpts3d[12].x);
    hip3y = 0.5 * (kpts3d[11].y + kpts3d[12].y);
    hip3z = 0.5 * (kpts3d[11].z + kpts3d[12].z);
  }

  const out = new Array(17);
  for (let i = 0; i < 17; i++) {
    const p2 = kpts2d?.[i];
    const p3 = has3d ? kpts3d[i] : null;
    const score = p2 && Number.isFinite(p2.score) ? p2.score : (has3d ? 0.9 : 0);

    let x, y, z;
    if (p2 && Number.isFinite(p2.x) && Number.isFinite(p2.y)) {
      // Map screen x/y around hip center (with small horizontal freedom so dodging works!)
      x = (p2.x - 0.5) * 3.1;
      y = 0.98 + (hip2y - p2.y) * scale2d;
      if (p3) {
        // KineLift-3D outputs Y-down or Y-up meter depth; use relative hip Z mirrored naturally
        z = clamp((hip3z - p3.z) * 1.15, -0.78, 0.78);
      } else {
        z = 0;
      }
    } else if (p3) {
      x = clamp(p3.x - hip3x, -1.6, 1.6);
      y = clamp(0.98 - (p3.y - hip3y), 0.04, 2.25);
      z = clamp(hip3z - p3.z, -0.78, 0.78);
    } else {
      x = prevSkeleton?.[i]?.x ?? 0;
      y = prevSkeleton?.[i]?.y ?? 1.0;
      z = prevSkeleton?.[i]?.z ?? 0;
    }

    // Clamp extreme wild points so avatar never explodes
    x = clamp(Number.isFinite(x) ? x : 0, -2.0, 2.0);
    y = clamp(Number.isFinite(y) ? y : 1.0, 0.04, 2.35);
    z = clamp(Number.isFinite(z) ? z : 0, -0.85, 0.85);
    out[i] = { x, y, z, score };
  }

  // Synthesize crisp standing lower body when hips/knees/ankles are missing (seated webcam mode)
  const shMidX = (out[5].score >= 0.2 && out[6].score >= 0.2) ? 0.5 * (out[5].x + out[6].x) : 0;
  const shMidY = (out[5].score >= 0.2 && out[6].score >= 0.2) ? 0.5 * (out[5].y + out[6].y) : 1.48;
  const shMidZ = (out[5].score >= 0.2 && out[6].score >= 0.2) ? 0.5 * (out[5].z + out[6].z) : 0;

  if (out[11].score < 0.2 || out[12].score < 0.2) {
    out[11] = { x: shMidX - 0.12, y: shMidY - 0.52, z: shMidZ, score: 0.7 };
    out[12] = { x: shMidX + 0.12, y: shMidY - 0.52, z: shMidZ, score: 0.7 };
  }
  const hipMidX = 0.5 * (out[11].x + out[12].x);
  const hipMidY = 0.5 * (out[11].y + out[12].y);
  const hipMidZ = 0.5 * (out[11].z + out[12].z);

  if (out[13].score < 0.2) out[13] = { x: hipMidX - 0.15, y: hipMidY - 0.44, z: hipMidZ + 0.04, score: 0.65 };
  if (out[14].score < 0.2) out[14] = { x: hipMidX + 0.15, y: hipMidY - 0.44, z: hipMidZ + 0.04, score: 0.65 };
  if (out[15].score < 0.2) out[15] = { x: hipMidX - 0.17, y: 0.08, z: hipMidZ - 0.02, score: 0.65 };
  if (out[16].score < 0.2) out[16] = { x: hipMidX + 0.17, y: 0.08, z: hipMidZ - 0.02, score: 0.65 };

  // Ground lowest foot onto y = 0.06 so reflection & avatar feet kiss the floor cleanly
  const minFootY = Math.min(out[15].y, out[16].y);
  const groundOffset = 0.06 - minFootY;
  for (let i = 0; i < 17; i++) {
    out[i].y = clamp(out[i].y + groundOffset, 0.04, 2.45);
  }

  // Smooth EMA against previous frame to eliminate jitter in 3D depth
  if (prevSkeleton && prevSkeleton.length === 17) {
    const a = 0.45;
    for (let i = 0; i < 17; i++) {
      const p = prevSkeleton[i];
      if (!p) continue;
      if (out[i].score < 0.18 && p.score >= 0.2) {
        out[i] = { x: p.x, y: p.y, z: p.z, score: p.score * 0.96 };
      } else {
        out[i].x = p.x * (1 - a) + out[i].x * a;
        out[i].y = p.y * (1 - a) + out[i].y * a;
        out[i].z = p.z * (1 - a) + out[i].z * a;
      }
    }
  }

  return out;
}

// ============================================================================
// Procedural Indexed 3D Mesh Builders
// ============================================================================

function buildSphereMesh(latBands = 14, lonBands = 20) {
  const pos = [];
  const norm = [];
  const idx = [];
  for (let lat = 0; lat <= latBands; lat++) {
    const th = (lat * Math.PI) / latBands;
    const sinT = Math.sin(th);
    const cosT = Math.cos(th);
    for (let lon = 0; lon <= lonBands; lon++) {
      const ph = (lon * 2 * Math.PI) / lonBands;
      const x = Math.cos(ph) * sinT;
      const y = cosT;
      const z = Math.sin(ph) * sinT;
      pos.push(x, y, z);
      norm.push(x, y, z);
    }
  }
  const stride = lonBands + 1;
  for (let lat = 0; lat < latBands; lat++) {
    for (let lon = 0; lon < lonBands; lon++) {
      const a = lat * stride + lon;
      const b = a + stride;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), indices: new Uint16Array(idx) };
}

function buildTaperedLimbMesh(sides = 10, topScale = 1.0, botScale = 0.72) {
  const pos = [];
  const norm = [];
  const idx = [];
  const pushRing = (y, r, ny = 0) => {
    for (let i = 0; i <= sides; i++) {
      const a = (i / sides) * Math.PI * 2;
      const c = Math.cos(a), s = Math.sin(a);
      pos.push(c * r, y, s * r);
      const n = v3Norm([c, ny, s]);
      norm.push(n[0], n[1], n[2]);
    }
  };
  // Tapered armored octagonal/decagonal segment with beveled end caps
  const rings = [
    [-0.50, botScale * 0.45, -0.75],
    [-0.42, botScale * 0.96, -0.20],
    [0.0, 0.5 * (topScale + botScale) * 1.12, 0.0],
    [0.42, topScale * 0.96, 0.20],
    [0.50, topScale * 0.45, 0.75],
  ];
  for (const [y, r, ny] of rings) pushRing(y, r, ny);
  const stride = sides + 1;
  for (let r = 0; r < rings.length - 1; r++) {
    for (let i = 0; i < sides; i++) {
      const a = r * stride + i;
      const b = a + stride;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), indices: new Uint16Array(idx) };
}

function buildBoxMesh() {
  const faces = [
    // +Z
    { n: [0, 0, 1], v: [[-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]] },
    // -Z
    { n: [0, 0, -1], v: [[0.5, -0.5, -0.5], [-0.5, -0.5, -0.5], [-0.5, 0.5, -0.5], [0.5, 0.5, -0.5]] },
    // +X
    { n: [1, 0, 0], v: [[0.5, -0.5, 0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [0.5, 0.5, 0.5]] },
    // -X
    { n: [-1, 0, 0], v: [[-0.5, -0.5, -0.5], [-0.5, -0.5, 0.5], [-0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]] },
    // +Y
    { n: [0, 1, 0], v: [[-0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5]] },
    // -Y
    { n: [0, -1, 0], v: [[-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, -0.5, 0.5], [-0.5, -0.5, 0.5]] },
  ];
  const pos = [];
  const norm = [];
  const idx = [];
  faces.forEach((f, fi) => {
    f.v.forEach((p) => { pos.push(p[0], p[1], p[2]); norm.push(f.n[0], f.n[1], f.n[2]); });
    const o = fi * 4;
    idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
  });
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), indices: new Uint16Array(idx) };
}

function buildOctahedronMesh() {
  const verts = [
    [0, 1.0, 0], [0, -1.0, 0],
    [1, 0, 0], [-1, 0, 0],
    [0, 0, 1], [0, 0, -1],
  ];
  const tris = [
    [0, 4, 2], [0, 2, 5], [0, 5, 3], [0, 3, 4],
    [1, 2, 4], [1, 5, 2], [1, 3, 5], [1, 4, 3],
  ];
  const pos = [];
  const norm = [];
  const idx = [];
  tris.forEach((t, ti) => {
    const a = verts[t[0]], b = verts[t[1]], c = verts[t[2]];
    const n = v3Norm(v3Cross(v3Sub(b, a), v3Sub(c, a)));
    for (const p of [a, b, c]) { pos.push(p[0], p[1], p[2]); norm.push(n[0], n[1], n[2]); }
    const o = ti * 3;
    idx.push(o, o + 1, o + 2);
  });
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), indices: new Uint16Array(idx) };
}

function buildTorusMesh(majorR = 1.0, minorR = 0.08, majSeg = 36, minSeg = 10) {
  const pos = [];
  const norm = [];
  const idx = [];
  for (let i = 0; i <= majSeg; i++) {
    const u = (i / majSeg) * Math.PI * 2;
    const cu = Math.cos(u), su = Math.sin(u);
    for (let j = 0; j <= minSeg; j++) {
      const v = (j / minSeg) * Math.PI * 2;
      const cv = Math.cos(v), sv = Math.sin(v);
      const r = majorR + minorR * cv;
      pos.push(r * cu, minorR * sv, r * su);
      norm.push(cv * cu, sv, cv * su);
    }
  }
  const stride = minSeg + 1;
  for (let i = 0; i < majSeg; i++) {
    for (let j = 0; j < minSeg; j++) {
      const a = i * stride + j;
      const b = a + stride;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  return { positions: new Float32Array(pos), normals: new Float32Array(norm), indices: new Uint16Array(idx) };
}

function buildQuadXZMesh(halfW = 28, halfD = 42) {
  return {
    positions: new Float32Array([
      -halfW, 0, -halfD,
      halfW, 0, -halfD,
      halfW, 0, halfD,
      -halfW, 0, halfD,
    ]),
    normals: new Float32Array([
      0, 1, 0,
      0, 1, 0,
      0, 1, 0,
      0, 1, 0,
    ]),
    indices: new Uint16Array([0, 2, 1, 0, 3, 2]),
  };
}

// ============================================================================
// GLSL ES 3.00 Shaders (MRT RGBA8 — zero float texture extensions required)
// ============================================================================

const FULLSCREEN_VS = `#version 300 es
precision highp float;
const vec2 POS[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
out vec2 vUv;
void main() {
  vec2 p = POS[gl_VertexID];
  vUv = p * 0.5 + 0.5;
  gl_Position = vec4(p, 0.0, 1.0);
}`;

const SKY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform vec3 uSkyTop;
uniform vec3 uSkyHor;
uniform vec3 uSunTop;
uniform vec3 uSunBot;
uniform float uTime;
uniform float uCamYaw;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float h = smoothstep(-0.22, 0.85, p.y);
  vec3 sky = mix(uSkyHor, uSkyTop, h);

  // Subtle horizon glow band
  float horBand = exp(-abs(p.y + 0.06) * 11.0);
  sky += uSunBot * horBand * 0.34;

  // Starfield in upper sky
  vec2 starUv = vec2(p.x * 18.0 + uCamYaw * 6.0, p.y * 12.0);
  vec2 gv = floor(starUv);
  vec2 lv = fract(starUv) - 0.5;
  float n = hash21(gv);
  if (n > 0.945 && p.y > 0.02) {
    float tw = 0.65 + 0.35 * sin(uTime * 3.0 + n * 40.0);
    float d = length(lv);
    float s = smoothstep(0.14, 0.01, d) * tw * smoothstep(0.02, 0.45, p.y);
    sky += vec3(0.85, 0.92, 1.0) * s * 0.9;
  }

  // Segmented retro synthwave sun floating cleanly above the horizon behind the arena
  vec2 sunPos = vec2(p.x + uCamYaw * 0.55, p.y - 0.36);
  float dist = length(sunPos * vec2(1.0, 1.45));
  float sunMask = smoothstep(0.36, 0.345, dist);
  float stripes = 1.0;
  if (sunPos.y < 0.04) {
    float sy = fract((sunPos.y + 0.45) * 16.0);
    float cut = smoothstep(0.18, 0.25, sy + (sunPos.y + 0.14) * 0.9);
    stripes = cut;
  }
  float sunGrad = clamp((sunPos.y + 0.26) / 0.52, 0.0, 1.0);
  vec3 sunCol = mix(uSunBot, uSunTop, sunGrad);
  float sunHalo = exp(-dist * 4.2) * 0.45;
  vec3 bloom = sunCol * sunHalo;
  sky += sunCol * sunHalo * 0.65;
  if (sunMask > 0.01) {
    float sVal = sunMask * stripes;
    sky = mix(sky, sunCol * 1.15, sVal);
    bloom += sunCol * sVal * 0.85;
  }

  fragColor = vec4(sky, 1.0);
  fragBloom = vec4(clamp(bloom, 0.0, 1.0), 1.0);
}`;

const LIT_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
uniform mat4 uModel;
uniform mat4 uViewProj;
uniform float uMirror;
out vec3 vWorldPos;
out vec3 vNormal;
out float vLocalY;
void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vLocalY = wp.y;
  if (uMirror > 0.5) {
    wp.y = -wp.y;
  }
  vWorldPos = wp.xyz;
  mat3 nm = mat3(uModel);
  vec3 wn = nm * aNorm;
  if (uMirror > 0.5) wn.y = -wn.y;
  vNormal = normalize(wn);
  gl_Position = uViewProj * wp;
}`;

const LIT_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vNormal;
in float vLocalY;
uniform vec3 uEye;
uniform vec3 uBaseColor;
uniform vec3 uEmissive;
uniform vec3 uRimColor;
uniform float uEmissivePower;
uniform float uAlpha;
uniform float uMirror;
uniform float uMetallic;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;

void main() {
  if (uMirror > 0.5 && vLocalY < -0.01) discard;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(uEye - vWorldPos);
  vec3 L1 = normalize(vec3(0.45, 0.72, 0.55));
  vec3 L2 = normalize(vec3(-0.75, 0.35, -0.45));
  vec3 L3 = normalize(vec3(0.0, 0.25, -0.95));

  float diff1 = max(dot(N, L1), 0.0);
  float diff2 = max(dot(N, L2), 0.0);
  float diff3 = max(dot(N, L3), 0.0);

  vec3 H1 = normalize(L1 + V);
  vec3 H2 = normalize(L2 + V);
  float specPow = mix(24.0, 72.0, uMetallic);
  float spec1 = pow(max(dot(N, H1), 0.0), specPow);
  float spec2 = pow(max(dot(N, H2), 0.0), specPow);

  float fresnel = pow(1.0 - max(dot(N, V), 0.0), 2.8);

  vec3 ambient = uBaseColor * 0.28;
  vec3 diffuse = uBaseColor * (diff1 * vec3(0.95, 0.98, 1.0) * 0.95 + diff2 * uRimColor * 0.55 + diff3 * vec3(0.95, 0.35, 0.75) * 0.48);
  vec3 spec = (spec1 * vec3(1.0) * 0.85 + spec2 * uRimColor * 0.55) * mix(0.3, 1.0, uMetallic);
  vec3 rim = uRimColor * fresnel * 0.95;
  vec3 emis = uEmissive * uEmissivePower;

  vec3 col = ambient + diffuse + spec + rim + emis;
  if (uMirror > 0.5) {
    float fade = exp(-abs(vLocalY) * 0.65);
    col *= 0.48 * fade;
  }

  float lum = dot(col, vec3(0.2126, 0.7152, 0.0722));
  vec3 bloom = emis * 0.92 + rim * 0.35 + max(vec3(0.0), col - vec3(0.88)) * (0.45 + 0.35 * step(0.88, lum));
  if (uMirror > 0.5) bloom *= 0.35;

  fragColor = vec4(clamp(col, 0.0, 1.0), uAlpha);
  fragBloom = vec4(clamp(bloom, 0.0, 1.0), uAlpha);
}`;

const FLOOR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uViewProj;
out vec3 vWorldPos;
void main() {
  vWorldPos = aPos;
  gl_Position = uViewProj * vec4(aPos, 1.0);
}`;

const FLOOR_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
uniform vec3 uGridColor;
uniform vec3 uAltColor;
uniform vec3 uEye;
uniform float uTime;
uniform float uScrollSpeed;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;

void main() {
  vec2 p = vWorldPos.xz;
  float dist = length(p);
  float scrollZ = p.y - uTime * uScrollSpeed;

  // Derivative anti-aliased grid lines
  vec2 gCoord = vec2(p.x, scrollZ) * 0.75;
  vec2 gDeriv = max(fwidth(gCoord), vec2(0.002));
  vec2 gDist = abs(fract(gCoord - 0.5) - 0.5) / gDeriv;
  float gridLine = 1.0 - min(min(gDist.x, gDist.y), 1.0);

  // Subtle fine sub-grid
  vec2 sCoord = vec2(p.x, scrollZ) * 3.0;
  vec2 sDeriv = max(fwidth(sCoord), vec2(0.002));
  vec2 sDist = abs(fract(sCoord - 0.5) - 0.5) / sDeriv;
  float subLine = (1.0 - min(min(sDist.x, sDist.y), 1.0)) * 0.22;

  // Arena circular rings under the avatar
  float r = length(p);
  float rAA = max(fwidth(r), 0.01);
  float ring1 = smoothstep(0.06 + rAA, 0.0, abs(r - 1.55));
  float ring2 = smoothstep(0.04 + rAA, 0.0, abs(r - 2.35));
  float pulse = 0.75 + 0.25 * sin(uTime * 2.6 - r * 3.0);

  // Corridor glowing speed rails along x = +-3.6
  float railX = abs(abs(p.x) - 3.6);
  float rail = exp(-railX * 6.0);

  float fog = exp(-dist * dist * 0.0022);
  vec3 baseObsidian = vec3(0.018, 0.028, 0.065);
  vec3 glow = uGridColor * (gridLine * 0.78 + subLine + ring2 * 0.75)
            + uAltColor * (ring1 * 1.15 * pulse + rail * 0.95);

  vec3 col = baseObsidian + glow * fog;
  vec3 bloom = glow * fog * 0.9;

  // Semi-transparent so mirrored avatar reflection shows cleanly through wet obsidian floor!
  vec3 V = normalize(uEye - vWorldPos);
  float fresnel = pow(1.0 - max(V.y, 0.0), 2.5);
  float alpha = clamp(0.62 + fresnel * 0.26 + max(gridLine, max(ring1, rail)) * 0.35, 0.0, 0.96);

  fragColor = vec4(clamp(col, 0.0, 1.0), alpha);
  fragBloom = vec4(clamp(bloom, 0.0, 1.0), 1.0);
}`;

const RIBBON_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in float aAlpha;
uniform mat4 uViewProj;
uniform float uMirror;
out float vAlpha;
void main() {
  vec3 p = aPos;
  if (uMirror > 0.5) p.y = -p.y;
  vAlpha = aAlpha;
  gl_Position = uViewProj * vec4(p, 1.0);
}`;

const RIBBON_FS = `#version 300 es
precision highp float;
in float vAlpha;
uniform vec3 uColor;
uniform float uMirror;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;
void main() {
  float a = vAlpha * (uMirror > 0.5 ? 0.32 : 0.85);
  vec3 core = mix(uColor, vec3(1.0), pow(vAlpha, 2.2) * 0.7);
  fragColor = vec4(core * a, a);
  fragBloom = vec4(uColor * a * 1.2, a);
}`;

const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uTex;
uniform vec2 uDir;
out vec4 fragColor;
void main() {
  vec3 sum = texture(uTex, vUv).rgb * 0.227027;
  sum += texture(uTex, vUv + uDir * 1.384615).rgb * 0.316216;
  sum += texture(uTex, vUv - uDir * 1.384615).rgb * 0.316216;
  sum += texture(uTex, vUv + uDir * 3.230769).rgb * 0.070270;
  sum += texture(uTex, vUv - uDir * 3.230769).rgb * 0.070270;
  fragColor = vec4(sum, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomStrength;
out vec4 fragColor;

vec3 acesFilm(vec3 x) {
  const float a = 2.51;
  const float b = 0.03;
  const float c = 2.43;
  const float d = 0.59;
  const float e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
  vec3 scene = texture(uScene, vUv).rgb;
  vec3 bloom = texture(uBloom, vUv).rgb;
  vec3 col = scene + bloom * uBloomStrength;
  col = acesFilm(col * 1.18);

  // Subtle cinematic radial vignette
  vec2 d = (vUv - 0.5) * vec2(1.15, 1.05);
  float vig = 1.0 - smoothstep(0.45, 0.98, dot(d, d) * 1.15);
  col *= mix(0.76, 1.0, vig);

  fragColor = vec4(col, 1.0);
}`;

// ============================================================================
// WebGL2 Helpers
// ============================================================================

function compileShader(gl, type, src) {
  const sh = gl.createShader(type);
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
    const info = gl.getShaderInfoLog(sh) || 'unknown shader error';
    gl.deleteShader(sh);
    throw new Error(`WebGL2 shader compile error: ${info}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs);
  gl.attachShader(prog, fs);
  gl.linkProgram(prog);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(prog) || 'unknown link error';
    gl.deleteProgram(prog);
    throw new Error(`WebGL2 program link error: ${info}`);
  }
  return prog;
}

function uploadMesh(gl, mesh) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);

  const posBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
  gl.bufferData(gl.ARRAY_BUFFER, mesh.positions, gl.STATIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);

  let normBuf = null;
  if (mesh.normals) {
    normBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normBuf);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  }

  const idxBuf = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, idxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.indices, gl.STATIC_DRAW);

  gl.bindVertexArray(null);
  return { vao, count: mesh.indices.length, posBuf, normBuf, idxBuf };
}

function createColorTex(gl, w, h) {
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return tex;
}

/**
 * Create a full-featured WebGL2 3D HDR-bloom renderer bound to `canvas`.
 */
export function createWebGL3DScene(canvas) {
  const gl = canvas.getContext('webgl2', {
    antialias: true,
    alpha: false,
    depth: true,
    stencil: false,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  });
  if (!gl) {
    throw new Error('WebGL2 is not available in this browser.');
  }

  const skyProg = createProgram(gl, FULLSCREEN_VS, SKY_FS);
  const litProg = createProgram(gl, LIT_VS, LIT_FS);
  const floorProg = createProgram(gl, FLOOR_VS, FLOOR_FS);
  const ribbonProg = createProgram(gl, RIBBON_VS, RIBBON_FS);
  const blurProg = createProgram(gl, FULLSCREEN_VS, BLUR_FS);
  const compProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);

  const locs = {
    sky: {
      skyTop: gl.getUniformLocation(skyProg, 'uSkyTop'),
      skyHor: gl.getUniformLocation(skyProg, 'uSkyHor'),
      sunTop: gl.getUniformLocation(skyProg, 'uSunTop'),
      sunBot: gl.getUniformLocation(skyProg, 'uSunBot'),
      time: gl.getUniformLocation(skyProg, 'uTime'),
      camYaw: gl.getUniformLocation(skyProg, 'uCamYaw'),
    },
    lit: {
      model: gl.getUniformLocation(litProg, 'uModel'),
      viewProj: gl.getUniformLocation(litProg, 'uViewProj'),
      mirror: gl.getUniformLocation(litProg, 'uMirror'),
      eye: gl.getUniformLocation(litProg, 'uEye'),
      baseColor: gl.getUniformLocation(litProg, 'uBaseColor'),
      emissive: gl.getUniformLocation(litProg, 'uEmissive'),
      rimColor: gl.getUniformLocation(litProg, 'uRimColor'),
      emissivePower: gl.getUniformLocation(litProg, 'uEmissivePower'),
      alpha: gl.getUniformLocation(litProg, 'uAlpha'),
      metallic: gl.getUniformLocation(litProg, 'uMetallic'),
    },
    floor: {
      viewProj: gl.getUniformLocation(floorProg, 'uViewProj'),
      gridColor: gl.getUniformLocation(floorProg, 'uGridColor'),
      altColor: gl.getUniformLocation(floorProg, 'uAltColor'),
      eye: gl.getUniformLocation(floorProg, 'uEye'),
      time: gl.getUniformLocation(floorProg, 'uTime'),
      scrollSpeed: gl.getUniformLocation(floorProg, 'uScrollSpeed'),
    },
    ribbon: {
      viewProj: gl.getUniformLocation(ribbonProg, 'uViewProj'),
      mirror: gl.getUniformLocation(ribbonProg, 'uMirror'),
      color: gl.getUniformLocation(ribbonProg, 'uColor'),
    },
    blur: {
      tex: gl.getUniformLocation(blurProg, 'uTex'),
      dir: gl.getUniformLocation(blurProg, 'uDir'),
    },
    comp: {
      scene: gl.getUniformLocation(compProg, 'uScene'),
      bloom: gl.getUniformLocation(compProg, 'uBloom'),
      bloomStrength: gl.getUniformLocation(compProg, 'uBloomStrength'),
    },
  };

  const meshes = {
    sphere: uploadMesh(gl, buildSphereMesh(14, 20)),
    limb: uploadMesh(gl, buildTaperedLimbMesh(10, 1.0, 0.72)),
    box: uploadMesh(gl, buildBoxMesh()),
    octa: uploadMesh(gl, buildOctahedronMesh()),
    torus: uploadMesh(gl, buildTorusMesh(1.0, 0.085, 36, 10)),
    floor: uploadMesh(gl, buildQuadXZMesh(34, 48)),
  };

  const emptyVao = gl.createVertexArray();

  // Dynamic ribbon buffer (max 32 trail segments * 2 vertices * 4 floats [x,y,z,alpha])
  const MAX_RIBBON_VERTS = 64;
  const ribbonData = new Float32Array(MAX_RIBBON_VERTS * 4);
  const ribbonVao = gl.createVertexArray();
  const ribbonBuf = gl.createBuffer();
  gl.bindVertexArray(ribbonVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, ribbonBuf);
  gl.bufferData(gl.ARRAY_BUFFER, ribbonData.byteLength, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 16, 0);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 16, 12);
  gl.bindVertexArray(null);

  // Ambient floating 3D light motes
  const motes = Array.from({ length: 42 }, (_, i) => ({
    x: ((i * 73) % 100) / 100 * 11 - 5.5,
    y: 0.25 + ((i * 37) % 100) / 100 * 3.8,
    z: ((i * 53) % 100) / 100 * 14 - 8.5,
    sp: 0.35 + ((i * 19) % 100) / 100 * 0.65,
    ph: i * 1.31,
    alt: i % 2 === 0,
  }));

  // Offscreen MRT + Quarter-res Bloom Ping-Pong FBOs
  let width = 0;
  let height = 0;
  let bloomW = 0;
  let bloomH = 0;
  let mainFbo = null;
  let sceneTex = null;
  let bloomTex = null;
  let depthRb = null;
  let ppFbo = [null, null];
  let ppTex = [null, null];
  let useBloom = true;

  function destroyFbos() {
    if (mainFbo) gl.deleteFramebuffer(mainFbo);
    if (sceneTex) gl.deleteTexture(sceneTex);
    if (bloomTex) gl.deleteTexture(bloomTex);
    if (depthRb) gl.deleteRenderbuffer(depthRb);
    for (let i = 0; i < 2; i++) {
      if (ppFbo[i]) gl.deleteFramebuffer(ppFbo[i]);
      if (ppTex[i]) gl.deleteTexture(ppTex[i]);
    }
    mainFbo = sceneTex = bloomTex = depthRb = null;
    ppFbo = [null, null];
    ppTex = [null, null];
  }

  function resize(w, h) {
    const nw = Math.max(2, Math.floor(w));
    const nh = Math.max(2, Math.floor(h));
    if (nw === width && nh === height && (mainFbo || !useBloom)) return;
    width = nw;
    height = nh;
    canvas.width = nw;
    canvas.height = nh;
    destroyFbos();

    try {
      sceneTex = createColorTex(gl, width, height);
      bloomTex = createColorTex(gl, width, height);
      depthRb = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depthRb);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);

      mainFbo = gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER, mainFbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sceneTex, 0);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT1, gl.TEXTURE_2D, bloomTex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depthRb);
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
        throw new Error('MRT FBO incomplete');
      }

      bloomW = Math.max(2, Math.floor(width * 0.25));
      bloomH = Math.max(2, Math.floor(height * 0.25));
      for (let i = 0; i < 2; i++) {
        ppTex[i] = createColorTex(gl, bloomW, bloomH);
        ppFbo[i] = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, ppFbo[i]);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ppTex[i], 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
          throw new Error('Bloom FBO incomplete');
        }
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      useBloom = true;
    } catch {
      destroyFbos();
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      useBloom = false;
    }
  }

  let currentMirror = 0;
  let currentVp = m4Identity();
  let currentEye = [0, 1.8, 4.6];

  function drawMesh(mesh, model, baseColor, emissive, rimColor, emissivePower = 0, metallic = 0.72, alpha = 1.0) {
    gl.bindVertexArray(mesh.vao);
    gl.uniformMatrix4fv(locs.lit.model, false, model);
    gl.uniformMatrix4fv(locs.lit.viewProj, false, currentVp);
    gl.uniform1f(locs.lit.mirror, currentMirror);
    gl.uniform3fv(locs.lit.eye, currentEye);
    gl.uniform3fv(locs.lit.baseColor, baseColor);
    gl.uniform3fv(locs.lit.emissive, emissive);
    gl.uniform3fv(locs.lit.rimColor, rimColor);
    gl.uniform1f(locs.lit.emissivePower, emissivePower);
    gl.uniform1f(locs.lit.metallic, metallic);
    gl.uniform1f(locs.lit.alpha, alpha);
    gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
  }

  function drawAvatarAndFX(state, theme, tSec) {
    const sk = state.skeleton;
    const showSabers = Boolean(state.showSabers);

    // Flanking glowing cyber monolith pillars for rich 3D depth parallax
    const scrollOffset = ((tSec * (state.scrollSpeed ?? 2.4)) % 6.0);
    for (let k = -1; k < 5; k++) {
      const pz = -k * 6.0 + scrollOffset - 2.0;
      if (pz > 4.5 || pz < -28.0) continue;
      for (const sx of [-4.6, 4.6]) {
        const ph = 4.6 + Math.sin(k * 1.7 + sx) * 0.6;
        drawMesh(meshes.box, m4FromTRS([sx, ph * 0.5, pz], m4RotY(0), [0.68, ph, 0.68]), theme.armorDark, [0, 0, 0], theme.pillar, 0.0, 0.85);
        // Glowing vertical neon strip facing the arena
        const stripX = sx > 0 ? sx - 0.36 : sx + 0.36;
        drawMesh(meshes.box, m4FromTRS([stripX, ph * 0.5, pz], m4RotY(0), [0.06, ph * 0.88, 0.14]), [0, 0, 0], theme.pillar, theme.pillar, 1.05, 0.2);
        // Top cap glow band
        drawMesh(meshes.box, m4FromTRS([sx, ph - 0.12, pz], m4RotY(0), [0.76, 0.1, 0.76]), [0, 0, 0], k % 2 === 0 ? theme.saberL : theme.saberR, theme.pillar, 0.9, 0.2);
      }
    }

    // Floating 3D ambient light motes
    for (const m of motes) {
      const my = m.y + Math.sin(tSec * m.sp + m.ph) * 0.28;
      const col = m.alt ? theme.emissive : theme.emissiveAlt;
      drawMesh(meshes.octa, m4FromTRS([m.x, my, m.z], m4RotY(tSec + m.ph), [0.045, 0.065, 0.045]), [0, 0, 0], col, col, 1.2, 0.1);
    }

    // Articulated 3D Armored Cyber-Avatar
    if (sk && sk.length >= 17) {
      const pt = (i) => [sk[i].x, sk[i].y, sk[i].z];
      const nose = pt(0), lEar = pt(3), rEar = pt(4);
      const lSh = pt(5), rSh = pt(6), lEl = pt(7), rEl = pt(8);
      const lWr = pt(9), rWr = pt(10), lHip = pt(11), rHip = pt(12);
      const lKn = pt(13), rKn = pt(14), lAn = pt(15), rAn = pt(16);

      const torsoRot = basisFromTorso(lSh, rSh, lHip, rHip);
      const shMid = v3Scale(v3Add(lSh, rSh), 0.5);
      const hipMid = v3Scale(v3Add(lHip, rHip), 0.5);
      const chestPos = v3Add(v3Scale(shMid, 0.72), v3Scale(hipMid, 0.28));
      const pelvisPos = v3Add(v3Scale(shMid, 0.16), v3Scale(hipMid, 0.84));
      const torsoH = Math.max(0.32, v3Len(v3Sub(shMid, hipMid)));
      const shW = Math.max(0.28, v3Len(v3Sub(rSh, lSh)));

      // Sculpted chestplate & waist/pelvis armor
      drawMesh(meshes.box, m4FromTRS(chestPos, torsoRot, [shW * 0.92, torsoH * 0.56, 0.23]), theme.armor, theme.emissive, theme.rim, 0.06, 0.86);
      drawMesh(meshes.box, m4FromTRS(pelvisPos, torsoRot, [shW * 0.66, torsoH * 0.34, 0.19]), theme.armorDark, theme.emissiveAlt, theme.rim, 0.04, 0.82);
      // Spine/core bridge
      drawMesh(meshes.limb, m4Segment(hipMid, shMid, 0.11, 0.13), theme.armorDark, theme.emissive, theme.rim, 0.08, 0.8);

      // Pulsing glowing Arc Reactor core on front of chest
      const fwd = [torsoRot[6], torsoRot[7], torsoRot[8]];
      const corePulse = 0.88 + Math.sin(tSec * 5.2) * 0.14;
      const corePos = v3Add(chestPos, v3Scale(fwd, 0.135));
      drawMesh(meshes.sphere, m4Sphere(corePos, 0.068 * corePulse, 0.068 * corePulse, 0.025), [0, 0, 0], theme.emissiveAlt, theme.emissive, 1.35, 0.2);

      // Shoulder pauldrons with glowing trim
      for (const s of [lSh, rSh]) {
        drawMesh(meshes.sphere, m4Sphere(s, 0.105, 0.088, 0.095), theme.armor, theme.emissive, theme.rim, 0.08, 0.88);
      }

      // Tapered armored limbs
      const limbs = [
        [lSh, lEl, 0.072, 0.056],
        [lEl, lWr, 0.056, 0.044],
        [rSh, rEl, 0.072, 0.056],
        [rEl, rWr, 0.056, 0.044],
        [lHip, lKn, 0.094, 0.072],
        [lKn, lAn, 0.072, 0.054],
        [rHip, rKn, 0.094, 0.072],
        [rKn, rAn, 0.072, 0.054],
      ];
      for (const [a, b, r0, r1] of limbs) {
        drawMesh(meshes.limb, m4Segment(a, b, r0, r1), theme.armor, theme.emissive, theme.rim, 0.05, 0.82);
      }

      // Glowing cybernetic knee/elbow/hip/ankle joints
      for (const j of [lEl, rEl, lHip, rHip, lKn, rKn]) {
        drawMesh(meshes.sphere, m4Sphere(j, 0.052), [0, 0, 0], theme.emissive, theme.rim, 0.85, 0.4);
      }
      // Boots / ground anchors
      for (const ank of [lAn, rAn]) {
        drawMesh(meshes.box, m4FromTRS([ank[0], ank[1] - 0.025, ank[2] + 0.06], torsoRot, [0.10, 0.065, 0.22]), theme.armorDark, theme.emissiveAlt, theme.rim, 0.22, 0.82);
      }

      // Neck & Sleek Visor Helmet
      const earW = v3Len(v3Sub(rEar, lEar));
      const headR = clamp(earW * 0.62, 0.125, 0.165);
      const headCenter = v3Add(nose, v3Scale(fwd, -0.05));
      drawMesh(meshes.limb, m4Segment(shMid, headCenter, 0.062, 0.055), theme.armorDark, theme.emissive, theme.rim, 0.05, 0.78);
      drawMesh(meshes.sphere, m4Sphere(headCenter, headR * 0.94, headR * 1.12, headR * 1.02), theme.armor, theme.emissive, theme.rim, 0.06, 0.92);
      // Glowing curved visor optic slit
      const visorPos = v3Add(headCenter, v3Scale(fwd, headR * 0.90));
      drawMesh(meshes.box, m4FromTRS(visorPos, torsoRot, [headR * 1.32, headR * 0.34, headR * 0.42]), [0, 0, 0], theme.emissive, theme.emissiveAlt, 1.35, 0.15);

      // Glowing hand gauntlets
      drawMesh(meshes.sphere, m4Sphere(lWr, 0.062), [0, 0, 0], showSabers ? theme.saberL : theme.emissive, theme.rim, 1.15, 0.25);
      drawMesh(meshes.sphere, m4Sphere(rWr, 0.062), [0, 0, 0], showSabers ? theme.saberR : theme.emissiveAlt, theme.rim, 1.15, 0.25);

      // Dual 3D Plasma Sabers (NEON SLASH)
      if (showSabers) {
        for (const [el, wr, col] of [[lEl, lWr, theme.saberL], [rEl, rWr, theme.saberR]]) {
          const dir = v3Norm(v3Sub(wr, el));
          const tip = v3Add(wr, v3Scale(dir, 0.98));
          const hiltEnd = v3Add(wr, v3Scale(dir, 0.18));
          drawMesh(meshes.limb, m4Segment(wr, hiltEnd, 0.030, 0.034), theme.armorDark, col, col, 0.25, 0.9);
          // Outer neon plasma aura + white-hot core
          drawMesh(meshes.limb, m4Segment(hiltEnd, tip, 0.022, 0.012), [1, 1, 1], col, col, 1.45, 0.1);
        }
      }
    }

    // 3D Energy Crystals / Orbs (NEON SLASH)
    const orbs = state.orbs || [];
    for (const o of orbs) {
      const col = o.kind === 'cyan' ? theme.saberL : (o.kind === 'pink' ? theme.saberR : [1.0, 0.84, 0.18]);
      const r = o.radius ?? 0.30;
      const rot = m4RotXYZ(tSec * 2.4 + o.spin, tSec * 3.1 + o.spin, tSec * 0.9);
      drawMesh(meshes.octa, m4FromTRS([o.x, o.y, o.z], rot, [r, r * 1.18, r]), col, col, [1, 1, 1], 1.2, 0.35);
      // Orbiting halo ring for ultra-readable 3D depth
      drawMesh(meshes.torus, m4FromTRS([o.x, o.y, o.z], m4RotXYZ(Math.PI * 0.3 + tSec * 2.2, o.spin, 0), [r * 1.38, r * 1.38, r * 1.38]), [0, 0, 0], col, col, 1.1, 0.1);
      // Ground projection ring so player can read orb depth instantly!
      if (currentMirror < 0.5 && o.z > -16 && o.z < 2.2) {
        drawMesh(meshes.torus, m4FromTRS([o.x, 0.015, o.z], m4RotY(0), [r * 1.05, 0.25, r * 1.05]), [0, 0, 0], col, col, 0.65, 0.1, 0.55);
      }
    }

    // 3D Sweeping Laser Walls
    const lasers = state.lasers || [];
    if (lasers.length > 0 && currentMirror < 0.5) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      gl.depthMask(false);
      for (const lz of lasers) {
        const lx = lz.side === 'left' ? -1.45 : 1.45;
        const col = [1.0, 0.18, 0.26];
        drawMesh(meshes.box, m4FromTRS([lx, 1.35, lz.z], m4RotY(0), [2.5, 2.7, 0.12]), col, col, col, 1.2, 0.1, 0.34);
        drawMesh(meshes.box, m4FromTRS([lx, 1.35, lz.z], m4RotY(0), [2.5, 0.10, 0.16]), [1, 1, 1], col, [1, 1, 1], 1.5, 0.1, 0.9);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 3D Expanding Shockwave Rings
    const rings = state.rings || [];
    if (rings.length > 0) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.depthMask(false);
      for (const rg of rings) {
        const p = rg.age / rg.life;
        const rad = 0.22 + p * rg.maxR;
        const a = Math.max(0, 1 - p);
        drawMesh(meshes.torus, m4FromTRS([rg.x, rg.y, rg.z], m4RotXYZ(Math.PI * 0.5, 0, 0), [rad, rad * (1 - p * 0.5), rad]), [0, 0, 0], rg.color, rg.color, 1.3 * a, 0.1, a);
      }
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }

    // 3D Shattering Crystal Shard Particles
    const particles = state.particles || [];
    for (const pt of particles) {
      const a = Math.max(0, 1 - pt.age / pt.life);
      const s = pt.size * a;
      drawMesh(meshes.octa, m4FromTRS([pt.x, pt.y, pt.z], m4RotXYZ(pt.rx, pt.ry, 0), [s, s * 1.4, s]), pt.color, pt.color, [1, 1, 1], 1.3 * a, 0.2);
    }
  }

  function drawRibbon(pts, color) {
    if (!pts || pts.length < 2) return;
    let count = 0;
    const maxPts = Math.min(pts.length, Math.floor(MAX_RIBBON_VERTS / 2));
    const offset = pts.length - maxPts;
    for (let i = 0; i < maxPts; i++) {
      const p = pts[offset + i];
      const frac = i / Math.max(1, maxPts - 1);
      // Base vertex
      ribbonData[count * 4 + 0] = p.base[0];
      ribbonData[count * 4 + 1] = p.base[1];
      ribbonData[count * 4 + 2] = p.base[2];
      ribbonData[count * 4 + 3] = frac * 0.45;
      count++;
      // Tip vertex
      ribbonData[count * 4 + 0] = p.tip[0];
      ribbonData[count * 4 + 1] = p.tip[1];
      ribbonData[count * 4 + 2] = p.tip[2];
      ribbonData[count * 4 + 3] = frac * 0.98;
      count++;
    }
    gl.bindVertexArray(ribbonVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, ribbonBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, ribbonData.subarray(0, count * 4));
    gl.useProgram(ribbonProg);
    gl.uniformMatrix4fv(locs.ribbon.viewProj, false, currentVp);
    gl.uniform1f(locs.ribbon.mirror, currentMirror);
    gl.uniform3fv(locs.ribbon.color, color);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, count);
  }

  function render(state = {}) {
    const tSec = state.timeSec ?? performance.now() * 0.001;
    const theme = AVATAR_THEMES[state.theme] || AVATAR_THEMES.cyber;
    const shake = state.shake ?? 0;
    const camPreset = state.cameraPreset || 'dynamic';
    const orbitYaw = state.orbitYaw ?? 0;
    const orbitPitch = state.orbitPitch ?? 0.16;
    const orbitZoom = state.orbitZoom ?? 1.0;

    let yaw = orbitYaw;
    let pitch = orbitPitch;
    let dist = (state.cameraDist ?? 4.75) * orbitZoom;
    if (camPreset === 'dynamic') {
      yaw += Math.sin(tSec * 0.35) * 0.22;
      pitch += Math.sin(tSec * 0.5) * 0.04;
    } else if (camPreset === 'hero34') {
      yaw += 0.52;
      pitch += 0.08;
      dist *= 0.95;
    } else if (camPreset === 'orbit') {
      yaw += tSec * 0.42;
      pitch += 0.06;
    }

    const shakeX = shake > 0.01 ? (Math.random() - 0.5) * shake : 0;
    const shakeY = shake > 0.01 ? (Math.random() - 0.5) * shake : 0;
    const target = [shakeX * 0.3, 1.08 + shakeY * 0.3, state.targetZ ?? -0.15];
    const eye = [
      target[0] + Math.sin(yaw) * Math.cos(pitch) * dist + shakeX,
      Math.max(0.45, target[1] + Math.sin(pitch) * dist + 0.52 + shakeY),
      target[2] + Math.cos(yaw) * Math.cos(pitch) * dist,
    ];
    currentEye = eye;
    const proj = m4Perspective((46 * Math.PI) / 180, width / Math.max(1, height), 0.1, 80.0);
    const view = m4LookAt(eye, target);
    currentVp = m4Mul(proj, view);

    // PASS 1: Main MRT Scene Render (Lit Color + Emissive Bloom)
    gl.bindFramebuffer(gl.FRAMEBUFFER, useBloom ? mainFbo : null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1a. Sky + Synthwave Sun + Stars
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.useProgram(skyProg);
    gl.uniform3fv(locs.sky.skyTop, theme.skyTop);
    gl.uniform3fv(locs.sky.skyHor, theme.skyHor);
    gl.uniform3fv(locs.sky.sunTop, theme.sunTop);
    gl.uniform3fv(locs.sky.sunBot, theme.sunBot);
    gl.uniform1f(locs.sky.time, tSec);
    gl.uniform1f(locs.sky.camYaw, yaw);
    gl.bindVertexArray(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 1b. Planar Floor Reflection (mirrored Y, front-face CW)
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.frontFace(gl.CW);
    gl.useProgram(litProg);
    currentMirror = 1;
    drawAvatarAndFX(state, theme, tSec);
    if (state.showSabers && state.trails) {
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.depthMask(false);
      drawRibbon(state.trails.L, theme.saberL);
      drawRibbon(state.trails.R, theme.saberR);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
      gl.enable(gl.CULL_FACE);
    }

    // 1c. Translucent Glossy Cyber Grid Floor
    gl.frontFace(gl.CCW);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.useProgram(floorProg);
    gl.bindVertexArray(meshes.floor.vao);
    gl.uniformMatrix4fv(locs.floor.viewProj, false, currentVp);
    gl.uniform3fv(locs.floor.gridColor, theme.grid);
    gl.uniform3fv(locs.floor.altColor, theme.emissiveAlt);
    gl.uniform3fv(locs.floor.eye, currentEye);
    gl.uniform1f(locs.floor.time, tSec);
    gl.uniform1f(locs.floor.scrollSpeed, state.scrollSpeed ?? 2.4);
    gl.drawElements(gl.TRIANGLES, meshes.floor.count, gl.UNSIGNED_SHORT, 0);
    gl.disable(gl.BLEND);

    // 1d. Above-Floor Real 3D Scene
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.CULL_FACE);
    gl.useProgram(litProg);
    currentMirror = 0;
    drawAvatarAndFX(state, theme, tSec);

    // 1e. Volumetric 3D Plasma Saber Ribbon Trails
    if (state.showSabers && state.trails) {
      gl.disable(gl.CULL_FACE);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
      gl.depthMask(false);
      drawRibbon(state.trails.L, theme.saberL);
      drawRibbon(state.trails.R, theme.saberR);
      gl.depthMask(true);
      gl.disable(gl.BLEND);
    }
    gl.disable(gl.CULL_FACE);

    if (!useBloom) return;

    // PASS 2: Quarter-res Ping-Pong Separable Gaussian Blur (2 iterations)
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.useProgram(blurProg);
    gl.bindVertexArray(emptyVao);
    gl.viewport(0, 0, bloomW, bloomH);
    const passes = [
      { src: bloomTex, dst: ppFbo[0], dx: 1 / bloomW, dy: 0 },
      { src: ppTex[0], dst: ppFbo[1], dx: 0, dy: 1 / bloomH },
      { src: ppTex[1], dst: ppFbo[0], dx: 1.5 / bloomW, dy: 0 },
      { src: ppTex[0], dst: ppFbo[1], dx: 0, dy: 1.5 / bloomH },
    ];
    for (const p of passes) {
      gl.bindFramebuffer(gl.FRAMEBUFFER, p.dst);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, p.src);
      gl.uniform1i(locs.blur.tex, 0);
      gl.uniform2f(locs.blur.dir, p.dx, p.dy);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // PASS 3: ACES Filmic Composite + Dynamic HDR Bloom
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.useProgram(compProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.uniform1i(locs.comp.scene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, ppTex[1]);
    gl.uniform1i(locs.comp.bloom, 1);
    gl.uniform1f(locs.comp.bloomStrength, 0.92 + (state.bloomBoost ?? 0));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  function dispose() {
    destroyFbos();
    Object.values(meshes).forEach((m) => {
      gl.deleteVertexArray(m.vao);
      gl.deleteBuffer(m.posBuf);
      if (m.normBuf) gl.deleteBuffer(m.normBuf);
      gl.deleteBuffer(m.idxBuf);
    });
    gl.deleteVertexArray(emptyVao);
    gl.deleteVertexArray(ribbonVao);
    gl.deleteBuffer(ribbonBuf);
    [skyProg, litProg, floorProg, ribbonProg, blurProg, compProg].forEach((p) => gl.deleteProgram(p));
  }

  return {
    resize,
    render,
    getCanvas: () => canvas,
    hasBloom: () => useBloom,
    dispose,
  };
}
