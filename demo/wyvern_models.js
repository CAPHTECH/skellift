/**
 * Programmatic 3D Model Sculpting Library for WYVERN HUNT 3D.
 * Pure ESM, zero WebGL calls, zero external dependencies (Node unit-testable).
 *
 * Every mesh returned has:
 *   { positions: Float32Array, normals: Float32Array, indices: Uint16Array, vertexCount, triangleCount }
 */

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function v3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function v3Cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function v3Norm(a) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return l > 1e-6 ? [a[0] / l, a[1] / l, a[2] / l] : [0, 1, 0];
}

export function makeMat4TRS(pos = [0, 0, 0], rot = [0, 0, 0], scale = [1, 1, 1]) {
  const [rx, ry, rz] = rot;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const [scaleX, scaleY, scaleZ] = scale;
  const m = new Float32Array(16);
  // R = Rz * Ry * Rx (column-major)
  m[0] = (cy * cz) * scaleX;
  m[1] = (cy * sz) * scaleX;
  m[2] = (-sy) * scaleX;
  m[3] = 0;

  m[4] = (sx * sy * cz - cx * sz) * scaleY;
  m[5] = (sx * sy * sz + cx * cz) * scaleY;
  m[6] = (sx * cy) * scaleY;
  m[7] = 0;

  m[8] = (cx * sy * cz + sx * sz) * scaleZ;
  m[9] = (cx * sy * sz - sx * cz) * scaleZ;
  m[10] = (cx * cy) * scaleZ;
  m[11] = 0;

  m[12] = pos[0];
  m[13] = pos[1];
  m[14] = pos[2];
  m[15] = 1;
  return m;
}

function finalizeMesh(positions, normals, indices) {
  const p = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const n = normals instanceof Float32Array ? normals : new Float32Array(normals);
  const idx = indices instanceof Uint16Array ? indices : new Uint16Array(indices);
  return {
    positions: p,
    normals: n,
    indices: idx,
    vertexCount: p.length / 3,
    triangleCount: idx.length / 3,
  };
}

export function computeSmoothNormals(positions, indices) {
  const n = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;
    const e1x = positions[i1] - positions[i0];
    const e1y = positions[i1 + 1] - positions[i0 + 1];
    const e1z = positions[i1 + 2] - positions[i0 + 2];
    const e2x = positions[i2] - positions[i0];
    const e2y = positions[i2 + 1] - positions[i0 + 1];
    const e2z = positions[i2 + 2] - positions[i0 + 2];
    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;
    n[i0] += fx; n[i0 + 1] += fy; n[i0 + 2] += fz;
    n[i1] += fx; n[i1 + 1] += fy; n[i1 + 2] += fz;
    n[i2] += fx; n[i2 + 1] += fy; n[i2 + 2] += fz;
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]);
    if (l > 1e-7) {
      n[i] /= l; n[i + 1] /= l; n[i + 2] /= l;
    } else {
      n[i] = 0; n[i + 1] = 1; n[i + 2] = 0;
    }
  }
  return n;
}

export function computeFacetedNormals(positions, indices) {
  const outP = new Float32Array(indices.length * 3);
  const outN = new Float32Array(indices.length * 3);
  const outI = new Uint16Array(indices.length);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3;
    const i1 = indices[i + 1] * 3;
    const i2 = indices[i + 2] * 3;
    const ax = positions[i0], ay = positions[i0 + 1], az = positions[i0 + 2];
    const bx = positions[i1], by = positions[i1 + 1], bz = positions[i1 + 2];
    const cx = positions[i2], cy = positions[i2 + 1], cz = positions[i2 + 2];
    const n = v3Norm(v3Cross([bx - ax, by - ay, bz - az], [cx - ax, cy - ay, cz - az]));
    const pts = [[ax, ay, az], [bx, by, bz], [cx, cy, cz]];
    for (let k = 0; k < 3; k++) {
      const vi = (i + k) * 3;
      outP[vi] = pts[k][0]; outP[vi + 1] = pts[k][1]; outP[vi + 2] = pts[k][2];
      outN[vi] = n[0]; outN[vi + 1] = n[1]; outN[vi + 2] = n[2];
      outI[i + k] = i + k;
    }
  }
  return finalizeMesh(outP, outN, outI);
}

export function transformMesh(mesh, m) {
  const pos = new Float32Array(mesh.positions.length);
  const norm = new Float32Array(mesh.normals.length);
  for (let i = 0; i < pos.length; i += 3) {
    const x = mesh.positions[i], y = mesh.positions[i + 1], z = mesh.positions[i + 2];
    pos[i] = m[0] * x + m[4] * y + m[8] * z + m[12];
    pos[i + 1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    pos[i + 2] = m[2] * x + m[6] * y + m[10] * z + m[14];

    const nx = mesh.normals[i], ny = mesh.normals[i + 1], nz = mesh.normals[i + 2];
    const tnx = m[0] * nx + m[4] * ny + m[8] * nz;
    const tny = m[1] * nx + m[5] * ny + m[9] * nz;
    const tnz = m[2] * nx + m[6] * ny + m[10] * nz;
    const l = Math.hypot(tnx, tny, tnz) || 1;
    norm[i] = tnx / l; norm[i + 1] = tny / l; norm[i + 2] = tnz / l;
  }
  return finalizeMesh(pos, norm, new Uint16Array(mesh.indices));
}

export function mergeMeshes(meshes) {
  let vTotal = 0;
  let iTotal = 0;
  for (const m of meshes) {
    vTotal += m.positions.length / 3;
    iTotal += m.indices.length;
  }
  if (vTotal > 65535) {
    throw new Error(`mergeMeshes exceeded Uint16 vertex limit: ${vTotal}`);
  }
  const pos = new Float32Array(vTotal * 3);
  const norm = new Float32Array(vTotal * 3);
  const idx = new Uint16Array(iTotal);
  let vOff = 0;
  let iOff = 0;
  for (const m of meshes) {
    pos.set(m.positions, vOff * 3);
    norm.set(m.normals, vOff * 3);
    for (let k = 0; k < m.indices.length; k++) {
      idx[iOff + k] = m.indices[k] + vOff;
    }
    vOff += m.positions.length / 3;
    iOff += m.indices.length;
  }
  return finalizeMesh(pos, norm, idx);
}

// ============================================================================
// Core Sculpting Primitives
// ============================================================================

/**
 * Lofts an organic/sculpted closed tube along cross-section rings.
 * Each ring: { c: [x,y,z], rx, ry, ridgeAmp=0, ridgeFreq=0, flattenBottom=0, keel=0 }
 */
export function buildLoftedTube(rings, radialSegs = 14, opts = {}) {
  const closed = opts.closed !== false;
  const pos = [];
  const idx = [];
  const stride = radialSegs + 1;

  for (let ri = 0; ri < rings.length; ri++) {
    const cur = rings[ri];
    const prev = rings[Math.max(0, ri - 1)].c;
    const next = rings[Math.min(rings.length - 1, ri + 1)].c;
    const fwd = v3Norm(v3Sub(next, prev));
    const ref = Math.abs(fwd[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const right = v3Norm(v3Cross(ref, fwd));
    const up = v3Cross(fwd, right);
    const rx = cur.rx ?? 0.1;
    const ry = cur.ry ?? rx;
    const ridgeAmp = cur.ridgeAmp ?? 0;
    const ridgeFreq = cur.ridgeFreq ?? 6;
    const keel = cur.keel ?? 0;
    const flatB = cur.flattenBottom ?? 0;

    for (let s = 0; s <= radialSegs; s++) {
      const a = (s / radialSegs) * Math.PI * 2;
      const ca = Math.cos(a);
      const sa = Math.sin(a);
      const ridge = ridgeAmp ? (1 + ridgeAmp * Math.cos(a * ridgeFreq)) : 1;
      let px = ca * rx * ridge;
      let py = sa * ry * ridge;
      if (flatB > 0 && sa < 0) py *= (1 - flatB);
      if (keel !== 0 && sa < -0.5) py -= keel * Math.pow(-sa - 0.5, 1.5);
      const wp = v3Add(cur.c, v3Add(v3Scale(right, px), v3Scale(up, py)));
      pos.push(wp[0], wp[1], wp[2]);
    }
  }

  for (let ri = 0; ri < rings.length - 1; ri++) {
    for (let s = 0; s < radialSegs; s++) {
      const a = ri * stride + s;
      const b = a + stride;
      // Verified outward CCW: (a+1 - a) ~ up, (b - a) ~ fwd -> up x fwd = right (outward)
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }

  if (closed) {
    // Start cap (faces -fwd)
    const c0 = rings[0].c;
    const sCenter = pos.length / 3;
    pos.push(c0[0], c0[1], c0[2]);
    for (let s = 0; s < radialSegs; s++) idx.push(sCenter, s + 1, s);

    // End cap (faces +fwd)
    const lastBase = (rings.length - 1) * stride;
    const c1 = rings[rings.length - 1].c;
    const eCenter = pos.length / 3;
    pos.push(c1[0], c1[1], c1[2]);
    for (let s = 0; s < radialSegs; s++) idx.push(eCenter, lastBase + s, lastBase + s + 1);
  }

  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  const nArr = computeSmoothNormals(pArr, iArr);
  return finalizeMesh(pArr, nArr, iArr);
}

/**
 * Sweeps a curved, ridge-striated horn, fang, claw, or tail spike along spinePoints.
 */
export function buildSweptHorn(spinePoints, radii, radialSegs = 10, ribAmp = 0.08) {
  const rings = spinePoints.map((c, i) => {
    const r = Math.max(0.002, radii[i] ?? radii[radii.length - 1]);
    const rib = 1 + ribAmp * Math.sin(i * 2.1);
    return { c, rx: r * rib, ry: r * rib * 0.92 };
  });
  return buildLoftedTube(rings, radialSegs, { closed: true });
}

/**
 * Builds a curved beveled armor plate or dorsal spine blade.
 */
export function buildSculptedPlate(w, h, d, curveX = 0.12, curveY = 0.06, segX = 4, segY = 4) {
  const pos = [];
  const idx = [];
  const stride = segX + 1;
  // Front & back faces curved along X and Y
  const pushFace = (sideSign) => {
    const base = pos.length / 3;
    for (let j = 0; j <= segY; j++) {
      const v = j / segY - 0.5;
      for (let i = 0; i <= segX; i++) {
        const u = i / segX - 0.5;
        const bevel = (1 - Math.pow(Math.abs(u) * 1.9, 2.5) * 0.35) * (1 - Math.pow(Math.abs(v) * 1.9, 2.5) * 0.35);
        const z = sideSign * d * 0.5 * bevel - (u * u) * curveX - (v * v) * curveY;
        pos.push(u * w, v * h, z);
      }
    }
    for (let j = 0; j < segY; j++) {
      for (let i = 0; i < segX; i++) {
        const a = base + j * stride + i;
        const b = a + stride;
        if (sideSign > 0) idx.push(a, a + 1, b, a + 1, b + 1, b);
        else idx.push(a, b, a + 1, a + 1, b, b + 1);
      }
    }
    return base;
  };
  const fBase = pushFace(1);
  const bBase = pushFace(-1);
  // Stitch perimeter edges
  for (let i = 0; i < segX; i++) {
    // Bottom edge
    idx.push(fBase + i, bBase + i, fBase + i + 1, fBase + i + 1, bBase + i, bBase + i + 1);
    // Top edge
    const t0 = segY * stride + i;
    idx.push(fBase + t0, fBase + t0 + 1, bBase + t0, fBase + t0 + 1, bBase + t0 + 1, bBase + t0);
  }
  for (let j = 0; j < segY; j++) {
    // Left edge
    const l0 = j * stride;
    idx.push(fBase + l0, fBase + l0 + stride, bBase + l0, fBase + l0 + stride, bBase + l0 + stride, bBase + l0);
    // Right edge
    const r0 = j * stride + segX;
    idx.push(fBase + r0, bBase + r0, fBase + r0 + stride, fBase + r0 + stride, bBase + r0, bBase + r0 + stride);
  }
  return computeFacetedNormals(new Float32Array(pos), new Uint16Array(idx));
}

export function buildBoxMesh(w = 1, h = 1, d = 1) {
  const hw = w * 0.5, hh = h * 0.5, hd = d * 0.5;
  const faces = [
    { n: [0, 0, 1], v: [[-hw, -hh, hd], [hw, -hh, hd], [hw, hh, hd], [-hw, hh, hd]] },
    { n: [0, 0, -1], v: [[hw, -hh, -hd], [-hw, -hh, -hd], [-hw, hh, -hd], [hw, hh, -hd]] },
    { n: [1, 0, 0], v: [[hw, -hh, hd], [hw, -hh, -hd], [hw, hh, -hd], [hw, hh, hd]] },
    { n: [-1, 0, 0], v: [[-hw, -hh, -hd], [-hw, -hh, hd], [-hw, hh, hd], [-hw, hh, -hd]] },
    { n: [0, 1, 0], v: [[-hw, hh, hd], [hw, hh, hd], [hw, hh, -hd], [-hw, hh, -hd]] },
    { n: [0, -1, 0], v: [[-hw, -hh, -hd], [hw, -hh, -hd], [hw, -hh, hd], [-hw, -hh, hd]] },
  ];
  const pos = [], norm = [], idx = [];
  faces.forEach((f, fi) => {
    f.v.forEach((p) => { pos.push(p[0], p[1], p[2]); norm.push(f.n[0], f.n[1], f.n[2]); });
    const o = fi * 4;
    idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
  });
  return finalizeMesh(pos, norm, idx);
}

export function buildSphereMesh(latBands = 14, lonBands = 20) {
  const pos = [], norm = [], idx = [];
  for (let lat = 0; lat <= latBands; lat++) {
    const th = (lat * Math.PI) / latBands;
    const sinT = Math.sin(th), cosT = Math.cos(th);
    for (let lon = 0; lon <= lonBands; lon++) {
      const ph = (lon * 2 * Math.PI) / lonBands;
      const x = Math.cos(ph) * sinT, y = cosT, z = Math.sin(ph) * sinT;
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
  return finalizeMesh(pos, norm, idx);
}

export function buildFloorDiskMesh(radius = 18, segs = 48) {
  const pos = [0, 0, 0];
  const norm = [0, 1, 0];
  const idx = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    pos.push(Math.cos(a) * radius, 0, Math.sin(a) * radius);
    norm.push(0, 1, 0);
  }
  for (let i = 1; i <= segs; i++) idx.push(0, i + 1, i);
  return finalizeMesh(pos, norm, idx);
}

function buildConeBlade(height, rBase, rTip = 0.006, segs = 6) {
  const rings = [
    { c: [0, 0, 0], rx: rBase, ry: rBase * 0.45 },
    { c: [0, height * 0.55, 0], rx: rBase * 0.62, ry: rBase * 0.30 },
    { c: [0, height, -height * 0.14], rx: rTip, ry: rTip },
  ];
  return buildLoftedTube(rings, segs, { closed: true });
}

// ============================================================================
// WYVERN (IGNIS WYVERN — 業火飛竜) Programmatic Models
// ============================================================================

export function buildWyvernSkullMesh() {
  const parts = [];
  // Main armored cranium & tapered snout (+Z forward)
  parts.push(buildLoftedTube([
    { c: [0, 0.06, -0.46], rx: 0.32, ry: 0.28, ridgeAmp: 0.06, ridgeFreq: 6 },
    { c: [0, 0.11, -0.18], rx: 0.36, ry: 0.31, ridgeAmp: 0.08, ridgeFreq: 6, flattenBottom: 0.25 },
    { c: [0, 0.09, 0.12], rx: 0.28, ry: 0.25, ridgeAmp: 0.07, ridgeFreq: 6, flattenBottom: 0.38 },
    { c: [0, 0.05, 0.44], rx: 0.20, ry: 0.18, ridgeAmp: 0.05, ridgeFreq: 6, flattenBottom: 0.45 },
    { c: [0, 0.02, 0.72], rx: 0.14, ry: 0.13, ridgeAmp: 0.04, ridgeFreq: 5, flattenBottom: 0.5 },
    { c: [0, 0.01, 0.88], rx: 0.07, ry: 0.06, flattenBottom: 0.4 },
  ], 14));

  // Heavy overhanging brow ridges & flared snout nostrils
  for (const s of [-1, 1]) {
    parts.push(transformMesh(buildSculptedPlate(0.28, 0.10, 0.12, 0.04, 0.02, 3, 2),
      makeMat4TRS([s * 0.22, 0.21, 0.06], [0.22, s * -0.42, s * -0.25])));
    // Nostril flare
    parts.push(transformMesh(buildSphereMesh(6, 8),
      makeMat4TRS([s * 0.11, 0.11, 0.68], [0, 0, 0], [0.06, 0.05, 0.10])));
    // Sweeping fluted dragon main horn
    parts.push(buildSweptHorn([
      [s * 0.20, 0.24, -0.22],
      [s * 0.34, 0.42, -0.52],
      [s * 0.46, 0.58, -0.88],
      [s * 0.50, 0.68, -1.26],
      [s * 0.44, 0.82, -1.56],
    ], [0.11, 0.088, 0.068, 0.044, 0.014], 10, 0.09));
    // Secondary cheek flange horns
    parts.push(buildSweptHorn([
      [s * 0.26, 0.02, -0.22],
      [s * 0.46, 0.00, -0.46],
      [s * 0.56, 0.08, -0.72],
    ], [0.072, 0.046, 0.012], 8, 0.06));
    // Upper fangs
    for (const [fz, fr, fl] of [[0.66, 0.030, 0.12], [0.46, 0.024, 0.09], [0.26, 0.020, 0.07]]) {
      parts.push(buildSweptHorn([
        [s * (0.12 - (fz - 0.26) * 0.08), -0.02, fz],
        [s * (0.11 - (fz - 0.26) * 0.08), -0.02 - fl, fz + 0.02],
      ], [fr, 0.005], 6, 0));
    }
  }
  // Center nasal horn & cranial crest spikes
  parts.push(buildSweptHorn([
    [0, 0.14, 0.58], [0, 0.24, 0.52], [0, 0.36, 0.40],
  ], [0.048, 0.028, 0.008], 7, 0.05));
  for (let i = 0; i < 3; i++) {
    const z = -0.08 - i * 0.18;
    parts.push(transformMesh(buildConeBlade(0.24 + i * 0.06, 0.07),
      makeMat4TRS([0, 0.26 - i * 0.02, z], [-0.45 - i * 0.12, 0, 0])));
  }
  return mergeMeshes(parts);
}

export function buildWyvernJawMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, -0.06, -0.28], rx: 0.26, ry: 0.11 },
    { c: [0, -0.08, 0.02], rx: 0.22, ry: 0.10 },
    { c: [0, -0.07, 0.38], rx: 0.15, ry: 0.09 },
    { c: [0, -0.04, 0.68], rx: 0.09, ry: 0.07 },
  ], 10));
  // Chin spikes
  for (const s of [-1, 0, 1]) {
    parts.push(transformMesh(buildConeBlade(s === 0 ? 0.20 : 0.14, 0.042),
      makeMat4TRS([s * 0.09, -0.10, 0.54 - Math.abs(s) * 0.16], [2.45, 0, s * 0.2])));
  }
  // Lower fangs
  for (const s of [-1, 1]) {
    for (const [fz, fr, fl] of [[0.56, 0.024, 0.10], [0.32, 0.018, 0.07]]) {
      parts.push(buildSweptHorn([
        [s * 0.09, -0.02, fz], [s * 0.09, -0.02 + fl, fz + 0.01],
      ], [fr, 0.004], 6, 0));
    }
  }
  return mergeMeshes(parts);
}

export function buildWyvernTorsoMesh() {
  const parts = [];
  // Muscular vaulted dragon ribcage + sternum keel (+Z forward)
  parts.push(buildLoftedTube([
    { c: [0, 0.02, -1.65], rx: 0.42, ry: 0.46, ridgeAmp: 0.05, ridgeFreq: 6 },
    { c: [0, -0.08, -1.05], rx: 0.64, ry: 0.72, ridgeAmp: 0.06, ridgeFreq: 6, keel: 0.14 },
    { c: [0, -0.12, -0.35], rx: 0.88, ry: 0.94, ridgeAmp: 0.07, ridgeFreq: 6, keel: 0.22 },
    { c: [0, 0.00, 0.42], rx: 1.02, ry: 1.05, ridgeAmp: 0.07, ridgeFreq: 6, keel: 0.26 },
    { c: [0, 0.18, 1.08], rx: 0.82, ry: 0.84, ridgeAmp: 0.06, ridgeFreq: 6, keel: 0.18 },
    { c: [0, 0.28, 1.48], rx: 0.56, ry: 0.58, ridgeAmp: 0.05, ridgeFreq: 6 },
  ], 16));

  // Shoulder & hip armor muscle sockets
  for (const s of [-1, 1]) {
    parts.push(transformMesh(buildSphereMesh(10, 12),
      makeMat4TRS([s * 0.88, 0.26, 0.62], [0, 0, 0], [0.42, 0.48, 0.52])));
    parts.push(transformMesh(buildSphereMesh(10, 12),
      makeMat4TRS([s * 0.66, -0.10, -0.92], [0, 0, 0], [0.36, 0.42, 0.48])));
  }

  // 9 jagged dorsal spine blades running down the back
  for (let i = 0; i < 9; i++) {
    const t = i / 8;
    const z = 1.25 - t * 2.75;
    const y = 0.82 + Math.sin(t * Math.PI) * 0.30;
    const h = 0.34 + Math.sin(t * Math.PI) * 0.34;
    parts.push(transformMesh(buildConeBlade(h, 0.13 - t * 0.03),
      makeMat4TRS([0, y, z], [-0.42, 0, 0])));
  }
  return mergeMeshes(parts);
}

export function buildWyvernVertebraMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, 0, -0.45], rx: 0.34, ry: 0.36, ridgeAmp: 0.06, ridgeFreq: 6 },
    { c: [0, 0.02, 0.0], rx: 0.38, ry: 0.41, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0, 0.45], rx: 0.34, ry: 0.36, ridgeAmp: 0.06, ridgeFreq: 6 },
  ], 12));
  parts.push(transformMesh(buildConeBlade(0.32, 0.11),
    makeMat4TRS([0, 0.34, -0.05], [-0.45, 0, 0])));
  return mergeMeshes(parts);
}

export function buildWyvernTailMaceMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, 0, 0.42], rx: 0.22, ry: 0.22 },
    { c: [0, 0, 0.0], rx: 0.46, ry: 0.40, ridgeAmp: 0.12, ridgeFreq: 6 },
    { c: [0, 0, -0.48], rx: 0.38, ry: 0.32, ridgeAmp: 0.10, ridgeFreq: 6 },
    { c: [0, 0, -0.92], rx: 0.08, ry: 0.08 },
  ], 12));
  // 6 heavy radial spikes around the club
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    parts.push(transformMesh(buildConeBlade(0.46, 0.12),
      makeMat4TRS([Math.cos(a) * 0.34, Math.sin(a) * 0.28, -0.08], [Math.PI * 0.5, 0, a - Math.PI * 0.5])));
  }
  return mergeMeshes(parts);
}

/**
 * Wing finger bone spar frame extending from shoulder origin along +X (mirror scale for -X).
 */
export function buildWyvernWingBoneMesh() {
  const parts = [];
  // Upper arm (humerus) -> wing wrist thumb claw
  const pts = [
    [0.0, 0.0, 0.0],
    [1.35, 0.55, -0.15],
    [2.75, 1.15, 0.35],
    [4.65, 0.65, -0.25],
  ];
  parts.push(buildSweptHorn(pts, [0.22, 0.17, 0.14, 0.04], 10, 0.05));
  // Wrist thumb hook claw
  parts.push(buildSweptHorn([
    [2.72, 1.18, 0.36],
    [2.90, 1.52, 0.58],
    [2.82, 1.72, 0.80],
  ], [0.09, 0.06, 0.012], 7, 0.04));

  // 3 sweeping wing finger spars fanning backward
  const fingers = [
    [[2.75, 1.12, 0.32], [3.95, 0.35, -0.78], [4.55, -0.35, -1.55]],
    [[2.75, 1.08, 0.28], [3.25, 0.05, -1.25], [3.35, -0.72, -2.25]],
    [[2.70, 1.02, 0.22], [2.15, -0.25, -1.28], [1.75, -0.92, -2.18]],
  ];
  for (const f of fingers) {
    parts.push(buildSweptHorn(f, [0.10, 0.065, 0.018], 7, 0.04));
  }
  return mergeMeshes(parts);
}

/**
 * Scalloped translucent bat-leather membrane stretched between the wing bone spars.
 * Rendered double-sided (CULL_FACE disabled).
 */
export function buildWyvernWingMembraneMesh() {
  const pos = [];
  const idx = [];
  const strips = [
    // Between leading arm & finger 1
    { a: [[0.15, 0.0, 0.0], [1.35, 0.52, -0.15], [2.75, 1.12, 0.32]], b: [[0.2, -0.15, -1.45], [1.75, -0.90, -2.15], [1.75, -0.90, -2.15]] },
    // Fan panels
    { a: [[2.75, 1.12, 0.32], [3.95, 0.35, -0.78], [4.55, -0.35, -1.55]], b: [[2.75, 1.12, 0.32], [4.65, 0.65, -0.25], [4.65, 0.65, -0.25]] },
    { a: [[2.75, 1.08, 0.28], [3.25, 0.05, -1.25], [3.35, -0.72, -2.25]], b: [[2.75, 1.08, 0.28], [3.95, 0.35, -0.78], [4.55, -0.35, -1.55]] },
    { a: [[2.70, 1.02, 0.22], [2.15, -0.25, -1.28], [1.75, -0.92, -2.18]], b: [[2.70, 1.02, 0.22], [3.25, 0.05, -1.25], [3.35, -0.72, -2.25]] },
  ];
  const segU = 4;
  const segV = 4;
  const lerp3 = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t];
  const evalQuad = (pts, t) => {
    const t0 = 1 - t;
    return [
      t0 * t0 * pts[0][0] + 2 * t0 * t * pts[1][0] + t * t * pts[2][0],
      t0 * t0 * pts[0][1] + 2 * t0 * t * pts[1][1] + t * t * pts[2][1],
      t0 * t0 * pts[0][2] + 2 * t0 * t * pts[1][2] + t * t * pts[2][2],
    ];
  };
  for (const st of strips) {
    const base = pos.length / 3;
    for (let j = 0; j <= segV; j++) {
      const v = j / segV;
      const pA = evalQuad(st.a, v);
      const pB = evalQuad(st.b, v);
      for (let i = 0; i <= segU; i++) {
        const u = i / segU;
        const p = lerp3(pA, pB, u);
        // Subtle billowing curve & trailing-edge catenary scallop
        const billow = Math.sin(u * Math.PI) * Math.sin(v * Math.PI) * 0.14;
        const scallop = v > 0.6 ? Math.sin(u * Math.PI) * 0.22 * (v - 0.6) : 0;
        pos.push(p[0], p[1] + billow, p[2] + scallop);
      }
    }
    const stride = segU + 1;
    for (let j = 0; j < segV; j++) {
      for (let i = 0; i < segU; i++) {
        const a = base + j * stride + i;
        const b = a + stride;
        idx.push(a, a + 1, b, a + 1, b + 1, b);
      }
    }
  }
  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  return finalizeMesh(pArr, computeSmoothNormals(pArr, iArr), iArr);
}

export function buildWyvernClawMesh() {
  const parts = [];
  // Muscular ankle foot pad
  parts.push(transformMesh(buildSphereMesh(8, 10), makeMat4TRS([0, 0.08, 0.02], [0, 0, 0], [0.22, 0.12, 0.26])));
  // 3 front curved razor talons + 1 rear spur
  for (const [ang, len] of [[-0.45, 0.56], [0.0, 0.68], [0.45, 0.56]]) {
    const sx = Math.sin(ang), cz = Math.cos(ang);
    parts.push(buildSweptHorn([
      [sx * 0.14, 0.09, cz * 0.16],
      [sx * (0.14 + len * 0.52), 0.12, cz * (0.16 + len * 0.52)],
      [sx * (0.14 + len), 0.01, cz * (0.16 + len)],
    ], [0.075, 0.052, 0.012], 7, 0.04));
  }
  parts.push(buildSweptHorn([
    [0, 0.08, -0.14], [0, 0.11, -0.34], [0, 0.01, -0.50],
  ], [0.068, 0.044, 0.010], 7, 0.04));
  return mergeMeshes(parts);
}

// ============================================================================
// HUNTER (DRAGONSCALE ARMOR & GREATBLADE) Programmatic Models
// ============================================================================

export function buildHunterHelmMesh() {
  const parts = [];
  // Domed knight-dragon cranium
  parts.push(transformMesh(buildSphereMesh(12, 16),
    makeMat4TRS([0, 0.02, 0], [0, 0, 0], [0.145, 0.165, 0.160])));
  // V-angled faceplate & chin guard
  parts.push(transformMesh(buildSculptedPlate(0.18, 0.18, 0.05, -0.05, 0.02, 4, 3),
    makeMat4TRS([0, -0.04, 0.135], [-0.14, 0, 0])));
  // Swept dragon-horn crest flanking the helm
  for (const s of [-1, 1]) {
    parts.push(buildSweptHorn([
      [s * 0.09, 0.10, 0.06],
      [s * 0.18, 0.22, -0.04],
      [s * 0.23, 0.34, -0.18],
    ], [0.032, 0.020, 0.005], 7, 0.08));
    // Flared cheek guard
    parts.push(transformMesh(buildSculptedPlate(0.10, 0.16, 0.03, 0.03, 0.02, 3, 2),
      makeMat4TRS([s * 0.13, -0.05, 0.05], [0, s * 1.15, 0])));
  }
  // Dorsal fin crest
  parts.push(transformMesh(buildConeBlade(0.18, 0.04),
    makeMat4TRS([0, 0.14, -0.02], [-0.65, 0, 0])));
  return mergeMeshes(parts);
}

export function buildHunterTorsoMesh() {
  const parts = [];
  // Layered sculpted Dragonscale Cuirass
  parts.push(buildLoftedTube([
    { c: [0, -0.30, 0], rx: 0.16, ry: 0.12 },
    { c: [0, -0.14, 0], rx: 0.18, ry: 0.13, ridgeAmp: 0.04, ridgeFreq: 8 },
    { c: [0, 0.08, 0.01], rx: 0.24, ry: 0.16, ridgeAmp: 0.05, ridgeFreq: 8 },
    { c: [0, 0.24, 0], rx: 0.22, ry: 0.14 },
  ], 12));
  // Front breastplate chevrons
  parts.push(transformMesh(buildSculptedPlate(0.36, 0.24, 0.06, 0.08, 0.02, 4, 3),
    makeMat4TRS([0, 0.09, 0.145], [0.12, 0, 0])));
  // Armored waist belt
  parts.push(buildLoftedTube([
    { c: [0, -0.32, 0], rx: 0.19, ry: 0.14 },
    { c: [0, -0.22, 0], rx: 0.19, ry: 0.14 },
  ], 12));
  // 6 overlapping Monster-Hunter waist tasset skirt plates
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + Math.PI / 6;
    const x = Math.cos(a) * 0.18;
    const z = Math.sin(a) * 0.14;
    parts.push(transformMesh(buildSculptedPlate(0.15, 0.24, 0.032, 0.03, 0.02, 3, 3),
      makeMat4TRS([x, -0.39, z], [Math.sin(a) * 0.26, -a + Math.PI * 0.5, 0])));
  }
  return mergeMeshes(parts);
}

export function buildHunterPauldronMesh() {
  const parts = [];
  // Multi-tier overlapping dragon-scale shoulder armor
  parts.push(transformMesh(buildSculptedPlate(0.24, 0.18, 0.055, 0.14, 0.08, 4, 3),
    makeMat4TRS([0.04, 0.05, 0], [0, Math.PI * 0.5, -0.55])));
  parts.push(transformMesh(buildSculptedPlate(0.21, 0.14, 0.048, 0.12, 0.06, 4, 3),
    makeMat4TRS([0.07, -0.02, 0], [0, Math.PI * 0.5, -0.78])));
  parts.push(transformMesh(buildConeBlade(0.22, 0.055),
    makeMat4TRS([0.05, 0.09, -0.02], [-0.25, 0, -0.58])));
  return mergeMeshes(parts);
}

export function buildHunterLimbArmorMesh() {
  return buildLoftedTube([
    { c: [0, -0.50, 0], rx: 0.52, ry: 0.52 },
    { c: [0, -0.36, 0], rx: 0.78, ry: 0.78, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0.0, 0], rx: 0.96, ry: 0.92, ridgeAmp: 0.09, ridgeFreq: 6 },
    { c: [0, 0.36, 0], rx: 0.98, ry: 0.94, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0.50, 0], rx: 0.65, ry: 0.65 },
  ], 10);
}

/**
 * Iconic 1.75 m Monster-Hunter-style Dragon Greatblade (blade extends along +Y from grip origin).
 */
export function buildGreatbladeMesh() {
  const parts = [];
  // Pommel spike & wrapped leather grip
  parts.push(transformMesh(buildConeBlade(0.14, 0.046), makeMat4TRS([0, -0.26, 0], [Math.PI, 0, 0])));
  parts.push(buildLoftedTube([
    { c: [0, -0.22, 0], rx: 0.028, ry: 0.024 },
    { c: [0, 0.14, 0], rx: 0.032, ry: 0.026, ridgeAmp: 0.06, ridgeFreq: 8 },
  ], 8));
  // Ornate winged crossguard
  parts.push(transformMesh(buildSculptedPlate(0.46, 0.11, 0.10, 0.04, 0.02, 5, 2),
    makeMat4TRS([0, 0.17, 0], [0, 0, 0])));
  for (const s of [-1, 1]) {
    parts.push(buildSweptHorn([
      [s * 0.18, 0.17, 0], [s * 0.28, 0.25, 0], [s * 0.34, 0.36, 0],
    ], [0.045, 0.032, 0.008], 6, 0.05));
  }
  // Massive broad double-bevel forged blade (wider mid-belly tapering to lethal point)
  parts.push(buildLoftedTube([
    { c: [0, 0.20, 0], rx: 0.15, ry: 0.042 },
    { c: [0, 0.58, 0], rx: 0.19, ry: 0.046 },
    { c: [0, 1.05, 0], rx: 0.21, ry: 0.042 },
    { c: [0, 1.48, 0], rx: 0.17, ry: 0.030 },
    { c: [0, 1.84, 0], rx: 0.02, ry: 0.008 },
  ], 6));
  // 6 serrated dragon-tooth spine notches along back edge
  for (let i = 0; i < 6; i++) {
    const y = 0.34 + i * 0.20;
    parts.push(transformMesh(buildConeBlade(0.14, 0.048),
      makeMat4TRS([-0.19, y, 0], [0, 0, 1.18])));
  }
  return mergeMeshes(parts);
}

export function buildRunicShieldMesh() {
  const parts = [];
  parts.push(transformMesh(buildSculptedPlate(0.62, 0.86, 0.075, 0.12, 0.04, 5, 5),
    makeMat4TRS([0, 0, 0])));
  // Raised metallic boss center
  parts.push(transformMesh(buildSphereMesh(8, 12),
    makeMat4TRS([0, 0.05, 0.045], [0, 0, 0], [0.14, 0.18, 0.06])));
  return mergeMeshes(parts);
}

// ============================================================================
// Environment & Combat FX Models
// ============================================================================

export function buildRuinedPillarMesh() {
  const parts = [];
  // Carved stepped plinth
  parts.push(transformMesh(buildBoxMesh(1.55, 0.42, 1.55), makeMat4TRS([0, 0.21, 0])));
  parts.push(transformMesh(buildBoxMesh(1.24, 0.32, 1.24), makeMat4TRS([0, 0.56, 0])));
  // Fluted ancient stone column shaft with jagged broken top
  parts.push(buildLoftedTube([
    { c: [0, 0.72, 0], rx: 0.56, ry: 0.56, ridgeAmp: 0.08, ridgeFreq: 10 },
    { c: [0, 2.2, 0], rx: 0.52, ry: 0.52, ridgeAmp: 0.08, ridgeFreq: 10 },
    { c: [0.04, 3.8, -0.02], rx: 0.48, ry: 0.48, ridgeAmp: 0.09, ridgeFreq: 10 },
    { c: [-0.08, 4.9, 0.06], rx: 0.40, ry: 0.36, ridgeAmp: 0.14, ridgeFreq: 7 },
    { c: [0.12, 5.4, -0.10], rx: 0.16, ry: 0.14 },
  ], 16));
  return mergeMeshes(parts);
}

export function buildVolcanicSpireMesh() {
  const tube = buildLoftedTube([
    { c: [0, 0, 0], rx: 3.4, ry: 2.8, ridgeAmp: 0.24, ridgeFreq: 5 },
    { c: [0.5, 4.5, -0.3], rx: 2.4, ry: 1.9, ridgeAmp: 0.28, ridgeFreq: 5 },
    { c: [-0.4, 9.2, 0.4], rx: 1.2, ry: 1.0, ridgeAmp: 0.26, ridgeFreq: 4 },
    { c: [0.3, 13.5, -0.2], rx: 0.18, ry: 0.15 },
  ], 9);
  return computeFacetedNormals(tube.positions, tube.indices);
}

export function buildSlashArcMesh(radius = 2.0, width = 0.65, arcRad = 2.15, segs = 24) {
  const pos = [];
  const idx = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const a = -arcRad * 0.5 + t * arcRad;
    const w = width * Math.sin(t * Math.PI);
    const ca = Math.cos(a), sa = Math.sin(a);
    pos.push(ca * (radius - w), 0, sa * (radius - w));
    pos.push(ca * radius, 0.04 * Math.sin(t * Math.PI), sa * radius);
  }
  for (let i = 0; i < segs; i++) {
    const k = i * 2;
    idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
  }
  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  return finalizeMesh(pArr, computeSmoothNormals(pArr, iArr), iArr);
}
