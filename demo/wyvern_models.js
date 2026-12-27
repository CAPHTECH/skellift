/**
 * Programmatic UV-Mapped 3D Model Sculpting Library for WYVERN HUNT 3D.
 * Pure ESM, zero WebGL/Three imports (fully unit-testable in Node).
 *
 * Every mesh returned has:
 *   { positions: Float32Array, normals: Float32Array, uvs: Float32Array, indices: Uint16Array, vertexCount, triangleCount }
 */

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
  m[0] = (cy * cz) * scaleX;
  m[1] = (cy * sz) * scaleX;
  m[2] = (-sy) * scaleX;
  m[4] = (sx * sy * cz - cx * sz) * scaleY;
  m[5] = (sx * sy * sz + cx * cz) * scaleY;
  m[6] = (sx * cy) * scaleY;
  m[8] = (cx * sy * cz + sx * sz) * scaleZ;
  m[9] = (cx * sy * sz - sx * cz) * scaleZ;
  m[10] = (cx * cy) * scaleZ;
  m[12] = pos[0];
  m[13] = pos[1];
  m[14] = pos[2];
  m[15] = 1;
  return m;
}

function finalizeMesh(positions, normals, uvs, indices) {
  const p = positions instanceof Float32Array ? positions : new Float32Array(positions);
  const n = normals instanceof Float32Array ? normals : new Float32Array(normals);
  const uv = uvs instanceof Float32Array ? uvs : new Float32Array(uvs);
  const idx = indices instanceof Uint16Array ? indices : new Uint16Array(indices);
  return {
    positions: p,
    normals: n,
    uvs: uv,
    indices: idx,
    vertexCount: p.length / 3,
    triangleCount: idx.length / 3,
  };
}

export function computeSmoothNormals(positions, indices) {
  const n = new Float32Array(positions.length);
  for (let i = 0; i < indices.length; i += 3) {
    const i0 = indices[i] * 3, i1 = indices[i + 1] * 3, i2 = indices[i + 2] * 3;
    const e1x = positions[i1] - positions[i0], e1y = positions[i1 + 1] - positions[i0 + 1], e1z = positions[i1 + 2] - positions[i0 + 2];
    const e2x = positions[i2] - positions[i0], e2y = positions[i2 + 1] - positions[i0 + 1], e2z = positions[i2 + 2] - positions[i0 + 2];
    const fx = e1y * e2z - e1z * e2y;
    const fy = e1z * e2x - e1x * e2z;
    const fz = e1x * e2y - e1y * e2x;
    n[i0] += fx; n[i0 + 1] += fy; n[i0 + 2] += fz;
    n[i1] += fx; n[i1 + 1] += fy; n[i1 + 2] += fz;
    n[i2] += fx; n[i2 + 1] += fy; n[i2 + 2] += fz;
  }
  for (let i = 0; i < n.length; i += 3) {
    const l = Math.hypot(n[i], n[i + 1], n[i + 2]);
    if (l > 1e-7) { n[i] /= l; n[i + 1] /= l; n[i + 2] /= l; }
    else { n[i] = 0; n[i + 1] = 1; n[i + 2] = 0; }
  }
  return n;
}

export function computeFacetedNormals(positions, uvs, indices) {
  const outP = new Float32Array(indices.length * 3);
  const outN = new Float32Array(indices.length * 3);
  const outUv = new Float32Array(indices.length * 2);
  const outI = new Uint16Array(indices.length);
  for (let i = 0; i < indices.length; i += 3) {
    const ia = indices[i], ib = indices[i + 1], ic = indices[i + 2];
    const a = [positions[ia * 3], positions[ia * 3 + 1], positions[ia * 3 + 2]];
    const b = [positions[ib * 3], positions[ib * 3 + 1], positions[ib * 3 + 2]];
    const c = [positions[ic * 3], positions[ic * 3 + 1], positions[ic * 3 + 2]];
    const n = v3Norm(v3Cross(v3Sub(b, a), v3Sub(c, a)));
    const ids = [ia, ib, ic];
    const pts = [a, b, c];
    for (let k = 0; k < 3; k++) {
      const vi = (i + k) * 3;
      const ti = (i + k) * 2;
      outP[vi] = pts[k][0]; outP[vi + 1] = pts[k][1]; outP[vi + 2] = pts[k][2];
      outN[vi] = n[0]; outN[vi + 1] = n[1]; outN[vi + 2] = n[2];
      outUv[ti] = uvs[ids[k] * 2] ?? 0;
      outUv[ti + 1] = uvs[ids[k] * 2 + 1] ?? 0;
      outI[i + k] = i + k;
    }
  }
  return finalizeMesh(outP, outN, outUv, outI);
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
  return finalizeMesh(pos, norm, new Float32Array(mesh.uvs), new Uint16Array(mesh.indices));
}

export function mergeMeshes(meshes) {
  let vTotal = 0, iTotal = 0;
  for (const m of meshes) { vTotal += m.vertexCount; iTotal += m.indices.length; }
  if (vTotal > 65535) throw new Error(`mergeMeshes exceeded Uint16 limit: ${vTotal}`);
  const pos = new Float32Array(vTotal * 3);
  const norm = new Float32Array(vTotal * 3);
  const uvs = new Float32Array(vTotal * 2);
  const idx = new Uint16Array(iTotal);
  let vOff = 0, iOff = 0;
  for (const m of meshes) {
    pos.set(m.positions, vOff * 3);
    norm.set(m.normals, vOff * 3);
    uvs.set(m.uvs, vOff * 2);
    for (let k = 0; k < m.indices.length; k++) idx[iOff + k] = m.indices[k] + vOff;
    vOff += m.vertexCount;
    iOff += m.indices.length;
  }
  return finalizeMesh(pos, norm, uvs, idx);
}

// ============================================================================
// Core UV-Mapped Sculpting Primitives
// ============================================================================

export function buildLoftedTube(rings, radialSegs = 16, opts = {}) {
  const closed = opts.closed !== false;
  const uvScaleU = opts.uvScaleU ?? 1;
  const uvScaleV = opts.uvScaleV ?? 1;
  const pos = [];
  const uvs = [];
  const idx = [];
  const stride = radialSegs + 1;

  // Arc length along spine for distortion-free V coordinates
  const arc = [0];
  for (let i = 1; i < rings.length; i++) {
    const d = v3Sub(rings[i].c, rings[i - 1].c);
    arc.push(arc[i - 1] + Math.hypot(d[0], d[1], d[2]));
  }
  const totalLen = Math.max(1e-4, arc[arc.length - 1]);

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
    const vCoord = (arc[ri] / totalLen) * uvScaleV;

    for (let s = 0; s <= radialSegs; s++) {
      const uFrac = s / radialSegs;
      const a = uFrac * Math.PI * 2;
      const ca = Math.cos(a), sa = Math.sin(a);
      const ridge = ridgeAmp ? (1 + ridgeAmp * Math.cos(a * ridgeFreq)) : 1;
      let px = ca * rx * ridge;
      let py = sa * ry * ridge;
      if (flatB > 0 && sa < 0) py *= (1 - flatB);
      if (keel !== 0 && sa < -0.45) py -= keel * Math.pow(-sa - 0.45, 1.5);
      const wp = v3Add(cur.c, v3Add(v3Scale(right, px), v3Scale(up, py)));
      pos.push(wp[0], wp[1], wp[2]);
      uvs.push(uFrac * uvScaleU, vCoord);
    }
  }

  for (let ri = 0; ri < rings.length - 1; ri++) {
    for (let s = 0; s < radialSegs; s++) {
      const a = ri * stride + s;
      const b = a + stride;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }

  if (closed) {
    const c0 = rings[0].c;
    const sCenter = pos.length / 3;
    pos.push(c0[0], c0[1], c0[2]); uvs.push(0.5, 0);
    for (let s = 0; s < radialSegs; s++) idx.push(sCenter, s + 1, s);

    const lastBase = (rings.length - 1) * stride;
    const c1 = rings[rings.length - 1].c;
    const eCenter = pos.length / 3;
    pos.push(c1[0], c1[1], c1[2]); uvs.push(0.5, uvScaleV);
    for (let s = 0; s < radialSegs; s++) idx.push(eCenter, lastBase + s, lastBase + s + 1);
  }

  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  return finalizeMesh(pArr, computeSmoothNormals(pArr, iArr), new Float32Array(uvs), iArr);
}

export function buildSweptHorn(spinePoints, radii, radialSegs = 10, ribAmp = 0.08) {
  const rings = spinePoints.map((c, i) => {
    const r = Math.max(0.003, radii[i] ?? radii[radii.length - 1]);
    const rib = 1 + ribAmp * Math.sin(i * 2.2);
    return { c, rx: r * rib, ry: r * rib * 0.90 };
  });
  return buildLoftedTube(rings, radialSegs, { closed: true, uvScaleU: 1, uvScaleV: 2 });
}

export function buildSculptedPlate(w, h, d, curveX = 0.12, curveY = 0.06, segX = 4, segY = 4) {
  const pos = [], uvs = [], idx = [];
  const stride = segX + 1;
  const pushFace = (sideSign) => {
    const base = pos.length / 3;
    for (let j = 0; j <= segY; j++) {
      const vt = j / segY;
      const v = vt - 0.5;
      for (let i = 0; i <= segX; i++) {
        const ut = i / segX;
        const u = ut - 0.5;
        const bevel = (1 - Math.pow(Math.abs(u) * 1.9, 2.5) * 0.35) * (1 - Math.pow(Math.abs(v) * 1.9, 2.5) * 0.35);
        const z = sideSign * d * 0.5 * bevel - (u * u) * curveX - (v * v) * curveY;
        pos.push(u * w, v * h, z);
        uvs.push(ut, vt);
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
  for (let i = 0; i < segX; i++) {
    idx.push(fBase + i, bBase + i, fBase + i + 1, fBase + i + 1, bBase + i, bBase + i + 1);
    const t0 = segY * stride + i;
    idx.push(fBase + t0, fBase + t0 + 1, bBase + t0, fBase + t0 + 1, bBase + t0 + 1, bBase + t0);
  }
  for (let j = 0; j < segY; j++) {
    const l0 = j * stride;
    idx.push(fBase + l0, fBase + l0 + stride, bBase + l0, fBase + l0 + stride, bBase + l0 + stride, bBase + l0);
    const r0 = j * stride + segX;
    idx.push(fBase + r0, bBase + r0, fBase + r0 + stride, fBase + r0 + stride, bBase + r0, bBase + r0 + stride);
  }
  return computeFacetedNormals(new Float32Array(pos), new Float32Array(uvs), new Uint16Array(idx));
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
  const pos = [], norm = [], uvs = [], idx = [];
  faces.forEach((f, fi) => {
    const fuv = [[0, 0], [1, 0], [1, 1], [0, 1]];
    f.v.forEach((p, k) => { pos.push(p[0], p[1], p[2]); norm.push(f.n[0], f.n[1], f.n[2]); uvs.push(fuv[k][0], fuv[k][1]); });
    const o = fi * 4;
    idx.push(o, o + 1, o + 2, o, o + 2, o + 3);
  });
  return finalizeMesh(pos, norm, uvs, idx);
}

export function buildSphereMesh(latBands = 14, lonBands = 20) {
  const pos = [], norm = [], uvs = [], idx = [];
  for (let lat = 0; lat <= latBands; lat++) {
    const v = lat / latBands;
    const th = v * Math.PI;
    const sinT = Math.sin(th), cosT = Math.cos(th);
    for (let lon = 0; lon <= lonBands; lon++) {
      const u = lon / lonBands;
      const ph = u * 2 * Math.PI;
      const x = Math.cos(ph) * sinT, y = cosT, z = Math.sin(ph) * sinT;
      pos.push(x, y, z); norm.push(x, y, z); uvs.push(u, 1 - v);
    }
  }
  const stride = lonBands + 1;
  for (let lat = 0; lat < latBands; lat++) {
    for (let lon = 0; lon < lonBands; lon++) {
      const a = lat * stride + lon, b = a + stride;
      idx.push(a, a + 1, b, a + 1, b + 1, b);
    }
  }
  return finalizeMesh(pos, norm, uvs, idx);
}

export function buildFloorDiskMesh(radius = 12, segs = 56) {
  const pos = [0, 0, 0], norm = [0, 1, 0], uvs = [0.5, 0.5], idx = [];
  for (let i = 0; i <= segs; i++) {
    const a = (i / segs) * Math.PI * 2;
    const x = Math.cos(a) * radius, z = Math.sin(a) * radius;
    pos.push(x, 0, z); norm.push(0, 1, 0);
    uvs.push(Math.cos(a) * 0.5 + 0.5, Math.sin(a) * 0.5 + 0.5);
  }
  for (let i = 1; i <= segs; i++) idx.push(0, i + 1, i);
  return finalizeMesh(pos, norm, uvs, idx);
}

function buildConeBlade(height, rBase, rTip = 0.006, segs = 6) {
  return buildLoftedTube([
    { c: [0, 0, 0], rx: rBase, ry: rBase * 0.42 },
    { c: [0, height * 0.55, -height * 0.04], rx: rBase * 0.58, ry: rBase * 0.28 },
    { c: [0, height, -height * 0.18], rx: rTip, ry: rTip },
  ], segs, { closed: true });
}

// ============================================================================
// WYVERN (IGNIS WYVERN) — Continuous Organic Anatomy
// ============================================================================

/**
 * Single continuous 22-ring lofted organic mesh flowing seamlessly from
 * pelvis -> vaulted muscular ribcage -> broad shoulders -> sinuous S-curved neck!
 * Eliminates disconnected "tin-can" stacked neck cylinders and shoulder spheres.
 */
export function buildWyvernBodyNeckMesh() {
  const parts = [];
  const rings = [
    // Tail base -> pelvis -> belly -> deep chest -> broad shoulders -> curved dragon neck
    { c: [0, -0.18, -2.05], rx: 0.34, ry: 0.36, ridgeAmp: 0.05, ridgeFreq: 6 },
    { c: [0, -0.22, -1.62], rx: 0.52, ry: 0.56, ridgeAmp: 0.05, ridgeFreq: 6 },
    { c: [0, -0.24, -1.16], rx: 0.72, ry: 0.74, ridgeAmp: 0.06, ridgeFreq: 6, keel: 0.10 },
    { c: [0, -0.20, -0.68], rx: 0.86, ry: 0.90, ridgeAmp: 0.06, ridgeFreq: 6, keel: 0.18 },
    { c: [0, -0.06, -0.16], rx: 1.00, ry: 1.06, ridgeAmp: 0.07, ridgeFreq: 6, keel: 0.28 },
    { c: [0, 0.14, 0.36], rx: 1.08, ry: 1.12, ridgeAmp: 0.07, ridgeFreq: 6, keel: 0.30 },
    { c: [0, 0.36, 0.86], rx: 0.96, ry: 0.96, ridgeAmp: 0.06, ridgeFreq: 6, keel: 0.22 },
    { c: [0, 0.56, 1.32], rx: 0.72, ry: 0.74, ridgeAmp: 0.05, ridgeFreq: 6, keel: 0.12 },
    // S-curved dragon neck sweeping up and forward seamlessly from chest
    { c: [0, 0.86, 1.66], rx: 0.56, ry: 0.58, ridgeAmp: 0.05, ridgeFreq: 6, keel: 0.08 },
    { c: [0, 1.24, 1.88], rx: 0.46, ry: 0.49, ridgeAmp: 0.05, ridgeFreq: 6, keel: 0.06 },
    { c: [0, 1.62, 1.98], rx: 0.41, ry: 0.44, ridgeAmp: 0.05, ridgeFreq: 6, keel: 0.05 },
    { c: [0, 1.96, 2.08], rx: 0.38, ry: 0.40, ridgeAmp: 0.04, ridgeFreq: 6 },
    { c: [0, 2.18, 2.30], rx: 0.34, ry: 0.34, ridgeAmp: 0.04, ridgeFreq: 6 },
    { c: [0, 2.26, 2.52], rx: 0.30, ry: 0.30 },
  ];
  parts.push(buildLoftedTube(rings, 20, { uvScaleU: 2.2, uvScaleV: 2.8 }));

  // Embedded dorsal spine blades sweeping cleanly down the back & neck ridge
  const spines = [
    [[0, 0.60, -1.68], 0.34, -0.58],
    [[0, 0.76, -1.18], 0.44, -0.52],
    [[0, 0.96, -0.64], 0.56, -0.46],
    [[0, 1.12, -0.10], 0.66, -0.42],
    [[0, 1.26, 0.42], 0.64, -0.40],
    [[0, 1.38, 0.92], 0.54, -0.48],
    [[0, 1.50, 1.34], 0.42, -0.58],
    [[0, 1.72, 1.62], 0.34, -0.78],
    [[0, 2.04, 1.74], 0.28, -0.92],
    [[0, 2.34, 1.90], 0.24, -1.04],
  ];
  for (const [pos, h, rx] of spines) {
    parts.push(transformMesh(buildConeBlade(h, 0.13), makeMat4TRS(pos, [rx, 0, 0])));
  }
  return mergeMeshes(parts);
}

export function buildWyvernSkullMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, 0.08, -0.48], rx: 0.34, ry: 0.30, ridgeAmp: 0.06, ridgeFreq: 6 },
    { c: [0, 0.14, -0.14], rx: 0.38, ry: 0.33, ridgeAmp: 0.08, ridgeFreq: 6, flattenBottom: 0.30 },
    { c: [0, 0.11, 0.20], rx: 0.29, ry: 0.26, ridgeAmp: 0.07, ridgeFreq: 6, flattenBottom: 0.42 },
    { c: [0, 0.06, 0.56], rx: 0.21, ry: 0.18, ridgeAmp: 0.05, ridgeFreq: 6, flattenBottom: 0.52 },
    { c: [0, 0.03, 0.86], rx: 0.14, ry: 0.12, flattenBottom: 0.5 },
    { c: [0, 0.02, 1.02], rx: 0.06, ry: 0.05, flattenBottom: 0.4 },
  ], 16, { uvScaleU: 1.4, uvScaleV: 1.6 }));

  for (const s of [-1, 1]) {
    parts.push(transformMesh(buildSculptedPlate(0.30, 0.11, 0.12, 0.04, 0.02, 3, 2),
      makeMat4TRS([s * 0.22, 0.24, 0.12], [0.24, s * -0.42, s * -0.25])));
    parts.push(buildSweptHorn([
      [s * 0.20, 0.28, -0.22], [s * 0.38, 0.50, -0.58],
      [s * 0.52, 0.72, -1.04], [s * 0.54, 0.88, -1.48], [s * 0.44, 1.06, -1.82],
    ], [0.12, 0.095, 0.070, 0.045, 0.014], 10, 0.09));
    parts.push(buildSweptHorn([
      [s * 0.28, 0.04, -0.20], [s * 0.50, 0.02, -0.50], [s * 0.62, 0.10, -0.82],
    ], [0.078, 0.048, 0.012], 8, 0.06));
    for (const [fz, fr, fl] of [[0.78, 0.032, 0.14], [0.54, 0.026, 0.11], [0.32, 0.022, 0.08]]) {
      parts.push(buildSweptHorn([
        [s * (0.12 - (fz - 0.32) * 0.06), -0.02, fz],
        [s * (0.11 - (fz - 0.32) * 0.06), -0.02 - fl, fz + 0.02],
      ], [fr, 0.005], 6, 0));
    }
  }
  parts.push(buildSweptHorn([[0, 0.16, 0.72], [0, 0.30, 0.64], [0, 0.48, 0.48]], [0.056, 0.032, 0.008], 8, 0.05));
  return mergeMeshes(parts);
}

export function buildWyvernJawMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, -0.06, -0.32], rx: 0.27, ry: 0.11 },
    { c: [0, -0.08, 0.04], rx: 0.23, ry: 0.10 },
    { c: [0, -0.07, 0.44], rx: 0.16, ry: 0.09 },
    { c: [0, -0.04, 0.80], rx: 0.09, ry: 0.07 },
  ], 12));
  for (const s of [-1, 0, 1]) {
    parts.push(transformMesh(buildConeBlade(s === 0 ? 0.24 : 0.16, 0.044),
      makeMat4TRS([s * 0.09, -0.10, 0.64 - Math.abs(s) * 0.18], [2.45, 0, s * 0.2])));
  }
  for (const s of [-1, 1]) {
    for (const [fz, fr, fl] of [[0.66, 0.025, 0.11], [0.38, 0.019, 0.08]]) {
      parts.push(buildSweptHorn([
        [s * 0.09, -0.02, fz], [s * 0.09, -0.02 + fl, fz + 0.01],
      ], [fr, 0.004], 6, 0));
    }
  }
  return mergeMeshes(parts);
}

export function buildWyvernTailSegMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, 0, -0.46], rx: 0.34, ry: 0.36, ridgeAmp: 0.06, ridgeFreq: 6 },
    { c: [0, 0.02, 0.0], rx: 0.40, ry: 0.42, ridgeAmp: 0.07, ridgeFreq: 6 },
    { c: [0, 0, 0.46], rx: 0.34, ry: 0.36, ridgeAmp: 0.06, ridgeFreq: 6 },
  ], 14, { uvScaleU: 1.5, uvScaleV: 1.2 }));
  parts.push(transformMesh(buildConeBlade(0.36, 0.12), makeMat4TRS([0, 0.36, -0.06], [-0.46, 0, 0])));
  return mergeMeshes(parts);
}

export function buildWyvernTailFinMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, 0, 0.48], rx: 0.24, ry: 0.24 },
    { c: [0, 0, 0.0], rx: 0.50, ry: 0.40, ridgeAmp: 0.12, ridgeFreq: 6 },
    { c: [0, 0, -0.56], rx: 0.36, ry: 0.28, ridgeAmp: 0.10, ridgeFreq: 6 },
    { c: [0, 0, -1.08], rx: 0.06, ry: 0.06 },
  ], 14));
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2;
    parts.push(transformMesh(buildConeBlade(0.54, 0.13),
      makeMat4TRS([Math.cos(a) * 0.36, Math.sin(a) * 0.28, -0.08], [Math.PI * 0.5, 0, a - Math.PI * 0.5])));
  }
  return mergeMeshes(parts);
}

export function buildWyvernWingBoneMesh() {
  const parts = [];
  parts.push(buildSweptHorn([
    [0.0, 0.0, 0.0], [1.45, 0.62, -0.18], [2.95, 1.28, 0.36], [5.15, 0.72, -0.28],
  ], [0.25, 0.19, 0.15, 0.045], 10, 0.05));
  parts.push(buildSweptHorn([
    [2.92, 1.32, 0.38], [3.14, 1.72, 0.64], [3.04, 1.98, 0.88],
  ], [0.10, 0.068, 0.014], 8, 0.05));
  const fingers = [
    [[2.95, 1.24, 0.32], [4.35, 0.40, -0.88], [5.05, -0.42, -1.78]],
    [[2.92, 1.18, 0.28], [3.55, 0.05, -1.42], [3.68, -0.86, -2.58]],
    [[2.86, 1.12, 0.22], [2.32, -0.30, -1.46], [1.88, -1.08, -2.48]],
  ];
  for (const f of fingers) parts.push(buildSweptHorn(f, [0.11, 0.070, 0.018], 8, 0.04));
  return mergeMeshes(parts);
}

export function buildWyvernWingMembraneMesh() {
  const pos = [], uvs = [], idx = [];
  const strips = [
    { a: [[0.15, 0.0, 0.0], [1.45, 0.58, -0.18], [2.95, 1.24, 0.32]], b: [[0.18, -0.20, -1.65], [1.88, -1.06, -2.45], [1.88, -1.06, -2.45]] },
    { a: [[2.95, 1.24, 0.32], [4.35, 0.40, -0.88], [5.05, -0.42, -1.78]], b: [[2.95, 1.24, 0.32], [5.15, 0.72, -0.28], [5.15, 0.72, -0.28]] },
    { a: [[2.92, 1.18, 0.28], [3.55, 0.05, -1.42], [3.68, -0.86, -2.58]], b: [[2.92, 1.18, 0.28], [4.35, 0.40, -0.88], [5.05, -0.42, -1.78]] },
    { a: [[2.86, 1.12, 0.22], [2.32, -0.30, -1.46], [1.88, -1.08, -2.48]], b: [[2.86, 1.12, 0.22], [3.55, 0.05, -1.42], [3.68, -0.86, -2.58]] },
  ];
  const segU = 6, segV = 6;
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
        const billow = Math.sin(u * Math.PI) * Math.sin(v * Math.PI) * 0.16;
        const scallop = v > 0.62 ? Math.sin(u * Math.PI) * 0.26 * (v - 0.62) : 0;
        pos.push(p[0], p[1] + billow, p[2] + scallop);
        uvs.push(u, v);
      }
    }
    const stride = segU + 1;
    for (let j = 0; j < segV; j++) {
      for (let i = 0; i < segU; i++) {
        const a = base + j * stride + i, b = a + stride;
        idx.push(a, a + 1, b, a + 1, b + 1, b);
      }
    }
  }
  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  return finalizeMesh(pArr, computeSmoothNormals(pArr, iArr), new Float32Array(uvs), iArr);
}

export function buildWyvernLegThighMesh() {
  return buildLoftedTube([
    { c: [0, -0.5, 0], rx: 0.42, ry: 0.46, ridgeAmp: 0.06, ridgeFreq: 6 },
    { c: [0, -0.1, 0], rx: 0.62, ry: 0.68, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0.3, 0], rx: 0.72, ry: 0.78, ridgeAmp: 0.07, ridgeFreq: 6 },
    { c: [0, 0.5, 0], rx: 0.56, ry: 0.58 },
  ], 14, { uvScaleU: 1.5, uvScaleV: 1.5 });
}

export function buildWyvernLegShinMesh() {
  return buildLoftedTube([
    { c: [0, -0.5, 0], rx: 0.34, ry: 0.38 },
    { c: [0, 0.0, 0], rx: 0.42, ry: 0.46, ridgeAmp: 0.07, ridgeFreq: 6 },
    { c: [0, 0.5, 0], rx: 0.48, ry: 0.52, ridgeAmp: 0.06, ridgeFreq: 6 },
  ], 12, { uvScaleU: 1.4, uvScaleV: 1.4 });
}

export function buildWyvernClawMesh() {
  const parts = [];
  parts.push(transformMesh(buildSphereMesh(8, 12), makeMat4TRS([0, 0.10, 0.04], [0, 0, 0], [0.28, 0.14, 0.30])));
  for (const [ang, len] of [[-0.46, 0.66], [0.0, 0.80], [0.46, 0.66]]) {
    const sx = Math.sin(ang), cz = Math.cos(ang);
    parts.push(buildSweptHorn([
      [sx * 0.16, 0.11, cz * 0.18],
      [sx * (0.16 + len * 0.52), 0.14, cz * (0.18 + len * 0.52)],
      [sx * (0.16 + len), 0.01, cz * (0.18 + len)],
    ], [0.09, 0.062, 0.014], 8, 0.04));
  }
  parts.push(buildSweptHorn([[0, 0.10, -0.16], [0, 0.13, -0.38], [0, 0.01, -0.58]], [0.08, 0.052, 0.012], 8, 0.04));
  return mergeMeshes(parts);
}

// ============================================================================
// HUNTER (RATH-KNIGHT ARMOR & GREATBLADE)
// ============================================================================

export function buildHunterHelmMesh() {
  const parts = [];
  parts.push(transformMesh(buildSphereMesh(12, 16), makeMat4TRS([0, 0.02, 0], [0, 0, 0], [0.15, 0.17, 0.165])));
  parts.push(transformMesh(buildSculptedPlate(0.19, 0.19, 0.055, -0.05, 0.02, 4, 3), makeMat4TRS([0, -0.04, 0.14], [-0.14, 0, 0])));
  for (const s of [-1, 1]) {
    parts.push(buildSweptHorn([
      [s * 0.09, 0.11, 0.06], [s * 0.20, 0.25, -0.05], [s * 0.26, 0.39, -0.20],
    ], [0.036, 0.022, 0.006], 8, 0.08));
    parts.push(transformMesh(buildSculptedPlate(0.11, 0.17, 0.032, 0.03, 0.02, 3, 2),
      makeMat4TRS([s * 0.135, -0.05, 0.05], [0, s * 1.15, 0])));
  }
  parts.push(transformMesh(buildConeBlade(0.22, 0.044), makeMat4TRS([0, 0.15, -0.02], [-0.65, 0, 0])));
  return mergeMeshes(parts);
}

export function buildHunterTorsoMesh() {
  const parts = [];
  parts.push(buildLoftedTube([
    { c: [0, -0.32, 0], rx: 0.17, ry: 0.13 },
    { c: [0, -0.14, 0], rx: 0.19, ry: 0.14, ridgeAmp: 0.04, ridgeFreq: 8 },
    { c: [0, 0.08, 0.01], rx: 0.26, ry: 0.17, ridgeAmp: 0.05, ridgeFreq: 8 },
    { c: [0, 0.26, 0], rx: 0.23, ry: 0.15 },
  ], 14));
  parts.push(transformMesh(buildSculptedPlate(0.38, 0.26, 0.065, 0.08, 0.02, 4, 3), makeMat4TRS([0, 0.09, 0.15], [0.12, 0, 0])));
  for (let i = 0; i < 6; i++) {
    const a = (i / 6) * Math.PI * 2 + Math.PI / 6;
    parts.push(transformMesh(buildSculptedPlate(0.16, 0.26, 0.036, 0.03, 0.02, 3, 3),
      makeMat4TRS([Math.cos(a) * 0.19, -0.40, Math.sin(a) * 0.15], [Math.sin(a) * 0.26, -a + Math.PI * 0.5, 0])));
  }
  return mergeMeshes(parts);
}

export function buildHunterPauldronMesh() {
  const parts = [];
  parts.push(transformMesh(buildSculptedPlate(0.26, 0.20, 0.06, 0.14, 0.08, 4, 3), makeMat4TRS([0.04, 0.05, 0], [0, Math.PI * 0.5, -0.55])));
  parts.push(transformMesh(buildSculptedPlate(0.22, 0.15, 0.052, 0.12, 0.06, 4, 3), makeMat4TRS([0.075, -0.02, 0], [0, Math.PI * 0.5, -0.78])));
  parts.push(transformMesh(buildConeBlade(0.26, 0.06), makeMat4TRS([0.05, 0.10, -0.02], [-0.25, 0, -0.58])));
  return mergeMeshes(parts);
}

export function buildHunterLimbArmorMesh() {
  return buildLoftedTube([
    { c: [0, -0.50, 0], rx: 0.55, ry: 0.55 },
    { c: [0, -0.34, 0], rx: 0.80, ry: 0.80, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0.0, 0], rx: 0.98, ry: 0.94, ridgeAmp: 0.09, ridgeFreq: 6 },
    { c: [0, 0.34, 0], rx: 1.00, ry: 0.96, ridgeAmp: 0.08, ridgeFreq: 6 },
    { c: [0, 0.50, 0], rx: 0.68, ry: 0.68 },
  ], 10);
}

export function buildGreatbladeMesh() {
  const parts = [];
  parts.push(transformMesh(buildConeBlade(0.16, 0.05), makeMat4TRS([0, -0.28, 0], [Math.PI, 0, 0])));
  parts.push(buildLoftedTube([
    { c: [0, -0.22, 0], rx: 0.030, ry: 0.026 },
    { c: [0, 0.15, 0], rx: 0.035, ry: 0.028, ridgeAmp: 0.06, ridgeFreq: 8 },
  ], 8));
  parts.push(transformMesh(buildSculptedPlate(0.50, 0.12, 0.11, 0.04, 0.02, 5, 2), makeMat4TRS([0, 0.18, 0])));
  for (const s of [-1, 1]) {
    parts.push(buildSweptHorn([
      [s * 0.18, 0.18, 0], [s * 0.30, 0.28, 0], [s * 0.36, 0.40, 0],
    ], [0.05, 0.036, 0.008], 6, 0.05));
  }
  parts.push(buildLoftedTube([
    { c: [0, 0.22, 0], rx: 0.17, ry: 0.045 },
    { c: [0, 0.64, 0], rx: 0.21, ry: 0.050 },
    { c: [0, 1.15, 0], rx: 0.23, ry: 0.044 },
    { c: [0, 1.62, 0], rx: 0.19, ry: 0.032 },
    { c: [0, 2.02, 0], rx: 0.022, ry: 0.008 },
  ], 6, { uvScaleU: 1.0, uvScaleV: 2.2 }));
  for (let i = 0; i < 6; i++) {
    parts.push(transformMesh(buildConeBlade(0.16, 0.052), makeMat4TRS([-0.20, 0.38 + i * 0.22, 0], [0, 0, 1.18])));
  }
  return mergeMeshes(parts);
}

export function buildRunicShieldMesh() {
  const parts = [];
  parts.push(transformMesh(buildSculptedPlate(0.68, 0.94, 0.08, 0.12, 0.04, 5, 5), makeMat4TRS([0, 0, 0])));
  parts.push(transformMesh(buildSphereMesh(8, 12), makeMat4TRS([0, 0.05, 0.05], [0, 0, 0], [0.15, 0.19, 0.06])));
  return mergeMeshes(parts);
}

// ============================================================================
// Environment & Combat FX
// ============================================================================

export function buildRuinedPillarMesh() {
  const parts = [];
  parts.push(transformMesh(buildBoxMesh(1.65, 0.44, 1.65), makeMat4TRS([0, 0.22, 0])));
  parts.push(transformMesh(buildBoxMesh(1.30, 0.34, 1.30), makeMat4TRS([0, 0.58, 0])));
  parts.push(buildLoftedTube([
    { c: [0, 0.74, 0], rx: 0.58, ry: 0.58, ridgeAmp: 0.08, ridgeFreq: 10 },
    { c: [0, 2.3, 0], rx: 0.54, ry: 0.54, ridgeAmp: 0.08, ridgeFreq: 10 },
    { c: [0.05, 3.9, -0.02], rx: 0.50, ry: 0.50, ridgeAmp: 0.09, ridgeFreq: 10 },
    { c: [-0.08, 5.1, 0.06], rx: 0.42, ry: 0.38, ridgeAmp: 0.14, ridgeFreq: 7 },
    { c: [0.12, 5.6, -0.10], rx: 0.16, ry: 0.14 },
  ], 16, { uvScaleU: 2.0, uvScaleV: 2.5 }));
  return mergeMeshes(parts);
}

export function buildVolcanicSpireMesh() {
  const tube = buildLoftedTube([
    { c: [0, 0, 0], rx: 3.6, ry: 3.0, ridgeAmp: 0.24, ridgeFreq: 5 },
    { c: [0.6, 5.0, -0.3], rx: 2.5, ry: 2.0, ridgeAmp: 0.28, ridgeFreq: 5 },
    { c: [-0.4, 10.5, 0.4], rx: 1.3, ry: 1.0, ridgeAmp: 0.26, ridgeFreq: 4 },
    { c: [0.3, 15.0, -0.2], rx: 0.18, ry: 0.15 },
  ], 9);
  return computeFacetedNormals(tube.positions, tube.uvs, tube.indices);
}

export function buildSlashArcMesh(radius = 2.45, width = 0.76, arcRad = 2.35, segs = 28) {
  const pos = [], uvs = [], idx = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs;
    const a = -arcRad * 0.5 + t * arcRad;
    const w = width * Math.sin(t * Math.PI);
    const ca = Math.cos(a), sa = Math.sin(a);
    pos.push(ca * (radius - w), 0, sa * (radius - w)); uvs.push(t, 0);
    pos.push(ca * radius, 0.04 * Math.sin(t * Math.PI), sa * radius); uvs.push(t, 1);
  }
  for (let i = 0; i < segs; i++) {
    const k = i * 2;
    idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2);
  }
  const pArr = new Float32Array(pos);
  const iArr = new Uint16Array(idx);
  return finalizeMesh(pArr, computeSmoothNormals(pArr, iArr), new Float32Array(uvs), iArr);
}
