/**
 * Procedural 512x512 PBR Canvas Texture Suite & PMREM HDR IBL Generator for WYVERN HUNT 3D.
 * Zero external image assets; runs once at startup (~40 ms) so rendering stays locked at 60 FPS
 * alongside WebGPU pose estimation (zero per-pixel 3D noise loops).
 */

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeCanvas(size) {
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  return { canvas, ctx: canvas.getContext('2d') };
}

/**
 * Tileable 2D value noise helper using a precomputed periodic lattice.
 */
function makePeriodicNoise(period, seed) {
  const rng = mulberry32(seed);
  const grid = new Float32Array(period * period);
  for (let i = 0; i < grid.length; i++) grid[i] = rng();
  const sample = (u, v) => {
    const x = ((u % 1) + 1) % 1 * period;
    const y = ((v % 1) + 1) % 1 * period;
    const x0 = Math.floor(x) % period;
    const y0 = Math.floor(y) % period;
    const x1 = (x0 + 1) % period;
    const y1 = (y0 + 1) % period;
    const fx = x - Math.floor(x);
    const fy = y - Math.floor(y);
    const sx = fx * fx * (3 - 2 * fx);
    const sy = fy * fy * (3 - 2 * fy);
    const n00 = grid[y0 * period + x0];
    const n10 = grid[y0 * period + x1];
    const n01 = grid[y1 * period + x0];
    const n11 = grid[y1 * period + x1];
    return (n00 * (1 - sx) + n10 * sx) * (1 - sy) + (n01 * (1 - sx) + n11 * sx) * sy;
  };
  return sample;
}

/**
 * Converts a scalar height buffer (0..1, size*size) into a wrapping tangent-space
 * RGB normal map canvas using a crisp 3x3 Sobel filter.
 */
export function heightToNormalCanvas(heightBuf, size, strength = 3.2) {
  const { canvas, ctx } = makeCanvas(size);
  const img = ctx.createImageData(size, size);
  const data = img.data;
  const hAt = (x, y) => heightBuf[(((y % size) + size) % size) * size + (((x % size) + size) % size)];

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const tl = hAt(x - 1, y - 1), tc = hAt(x, y - 1), tr = hAt(x + 1, y - 1);
      const ml = hAt(x - 1, y), mr = hAt(x + 1, y);
      const bl = hAt(x - 1, y + 1), bc = hAt(x, y + 1), br = hAt(x + 1, y + 1);
      const dx = (tr + 2 * mr + br - tl - 2 * ml - bl) * strength;
      const dy = (bl + 2 * bc + br - tl - 2 * tc - tr) * strength;
      const dz = 1.0;
      const inv = 1.0 / Math.hypot(dx, dy, dz);
      const idx = (y * size + x) * 4;
      data[idx + 0] = Math.max(0, Math.min(255, Math.round((-dx * inv * 0.5 + 0.5) * 255)));
      data[idx + 1] = Math.max(0, Math.min(255, Math.round((-dy * inv * 0.5 + 0.5) * 255)));
      data[idx + 2] = Math.max(0, Math.min(255, Math.round((dz * inv * 0.5 + 0.5) * 255)));
      data[idx + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return canvas;
}

function finalizeTexture(THREE, canvas, isColor, repeatX = 1, repeatY = 1) {
  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  tex.anisotropy = 4;
  if (isColor) tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * 1. Staggered overlapping teardrop reptile/dragon scales (obsidian-crimson + glowing crevices).
 */
export function createDragonScaleTextures(THREE, size = 512, repeatX = 3, repeatY = 3) {
  const albedo = makeCanvas(size);
  const rough = makeCanvas(size);
  const emis = makeCanvas(size);
  const height = new Float32Array(size * size);
  const n1 = makePeriodicNoise(12, 101);
  const n2 = makePeriodicNoise(28, 202);

  const aImg = albedo.ctx.createImageData(size, size);
  const rImg = rough.ctx.createImageData(size, size);
  const eImg = emis.ctx.createImageData(size, size);

  const cols = 12;
  const rows = 16;

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      // Evaluate nearest overlapping staggered teardrop scale
      const rowF = v * rows;
      let bestH = 0;
      let bestEdge = 1;
      let bestKeel = 0;
      let bestSeed = 0;

      const rBase = Math.floor(rowF);
      for (let dr = -1; dr <= 1; dr++) {
        const rr = ((rBase + dr) % rows + rows) % rows;
        const shift = (rr % 2) * 0.5;
        const colF = u * cols + shift;
        const cBase = Math.floor(colF);
        for (let dc = -1; dc <= 1; dc++) {
          const cc = ((cBase + dc) % cols + cols) % cols;
          // Local coords relative to scale center
          let lx = (u * cols + shift) - (cBase + dc + 0.5);
          let ly = rowF - (rBase + dr + 0.5);
          if (lx > cols * 0.5) lx -= cols;
          if (lx < -cols * 0.5) lx += cols;
          if (ly > rows * 0.5) ly -= rows;
          if (ly < -rows * 0.5) ly += rows;

          // Teardrop taper toward +ly tip
          const taper = 1.0 - Math.max(0, ly + 0.25) * 0.58;
          const sx = lx / Math.max(0.28, taper * 0.62);
          const sy = ly / 0.72;
          const d = sx * sx + sy * sy;
          if (d < 1.0) {
            const dome = Math.sqrt(1.0 - d);
            const keel = Math.exp(-sx * sx * 12.0) * (1.0 - Math.abs(sy) * 0.6) * 0.22;
            const overlapBias = (dr + 1) * 0.16; // lower rows overlap upper rows
            const sh = dome * 0.72 + keel + overlapBias;
            if (sh > bestH) {
              bestH = sh;
              bestEdge = 1.0 - Math.sqrt(d);
              bestKeel = keel;
              bestSeed = ((rr * 37 + cc * 91) % 17) / 17;
            }
          }
        }
      }

      const micro = n1(u, v) * 0.08 + n2(u, v) * 0.05;
      const hVal = Math.max(0, Math.min(1, bestH * 0.85 + micro));
      const idx = y * size + x;
      height[idx] = hVal;

      const p = idx * 4;
      const ao = bestH <= 0.01 ? 0.22 : Math.min(1.0, 0.34 + bestEdge * 1.45);
      const sheen = bestSeed * 0.16;
      const rCol = (38 + (bestKeel * 125 + bestEdge * 58 + sheen * 60)) * ao + micro * 40;
      const gCol = (15 + (bestKeel * 36 + bestEdge * 18 + sheen * 16)) * ao + micro * 16;
      const bCol = (16 + (bestKeel * 20 + bestEdge * 12 + sheen * 14)) * ao + micro * 14;
      aImg.data[p + 0] = Math.max(0, Math.min(255, Math.round(rCol)));
      aImg.data[p + 1] = Math.max(0, Math.min(255, Math.round(gCol)));
      aImg.data[p + 2] = Math.max(0, Math.min(255, Math.round(bCol)));
      aImg.data[p + 3] = 255;

      // Rougher in crevices, shinier on raised scale keels
      const rg = bestH <= 0.01 ? 235 : Math.round(175 - bestEdge * 55 - bestKeel * 140 + micro * 40);
      const rCl = Math.max(55, Math.min(245, rg));
      rImg.data[p + 0] = rImg.data[p + 1] = rImg.data[p + 2] = rCl;
      rImg.data[p + 3] = 255;

      // Molten ember glow deep between overlapping scale crevices (animated via emissiveIntensity)
      const crevice = bestH <= 0.08 ? 1.0 : Math.max(0, 1.0 - bestEdge * 5.2);
      const veinPulse = 0.55 + 0.45 * n1(u * 2, v * 2);
      const eVal = crevice * crevice * veinPulse;
      eImg.data[p + 0] = Math.round(eVal * 255);
      eImg.data[p + 1] = Math.round(eVal * 72);
      eImg.data[p + 2] = Math.round(eVal * 12);
      eImg.data[p + 3] = 255;
    }
  }

  albedo.ctx.putImageData(aImg, 0, 0);
  rough.ctx.putImageData(rImg, 0, 0);
  emis.ctx.putImageData(eImg, 0, 0);

  return {
    map: finalizeTexture(THREE, albedo.canvas, true, repeatX, repeatY),
    normalMap: finalizeTexture(THREE, heightToNormalCanvas(height, size, 3.0), false, repeatX, repeatY),
    roughnessMap: finalizeTexture(THREE, rough.canvas, false, repeatX, repeatY),
    emissiveMap: finalizeTexture(THREE, emis.canvas, true, repeatX, repeatY),
  };
}

/**
 * 2. Forged Damascus folded steel with brushed grain, micro-scratches, and subtle rivets.
 */
export function createDamascusArmorTextures(THREE, size = 512, repeatX = 2, repeatY = 2) {
  const albedo = makeCanvas(size);
  const rough = makeCanvas(size);
  const height = new Float32Array(size * size);
  const n1 = makePeriodicNoise(8, 303);
  const n2 = makePeriodicNoise(24, 404);
  const aImg = albedo.ctx.createImageData(size, size);
  const rImg = rough.ctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const warp = n1(u, v) * 0.45 + n2(u, v) * 0.14;
      const damascus = Math.sin((u * 10 + v * 3 + warp * 5.0) * Math.PI * 2) * 0.5 + 0.5;
      const brushed = Math.sin((v * 90 + n2(u, v) * 2.0) * Math.PI * 2) * 0.5 + 0.5;
      const pit = n2(u * 2, v * 2);
      const h = damascus * 0.35 + brushed * 0.25 + pit * 0.25;
      const idx = y * size + x;
      height[idx] = h;
      const p = idx * 4;

      const base = 148 + damascus * 42 + brushed * 18 - (1 - pit) * 22;
      aImg.data[p + 0] = Math.max(0, Math.min(255, Math.round(base * 0.96)));
      aImg.data[p + 1] = Math.max(0, Math.min(255, Math.round(base * 0.98)));
      aImg.data[p + 2] = Math.max(0, Math.min(255, Math.round(base * 1.04)));
      aImg.data[p + 3] = 255;

      const rg = Math.max(38, Math.min(180, Math.round(62 + (1 - damascus) * 44 + (1 - brushed) * 24)));
      rImg.data[p + 0] = rImg.data[p + 1] = rImg.data[p + 2] = rg;
      rImg.data[p + 3] = 255;
    }
  }
  albedo.ctx.putImageData(aImg, 0, 0);
  rough.ctx.putImageData(rImg, 0, 0);

  return {
    map: finalizeTexture(THREE, albedo.canvas, true, repeatX, repeatY),
    normalMap: finalizeTexture(THREE, heightToNormalCanvas(height, size, 1.8), false, repeatX, repeatY),
    roughnessMap: finalizeTexture(THREE, rough.canvas, false, repeatX, repeatY),
  };
}

/**
 * 3. Dark crimson dragon-bat wing leather with organic branching veins & subtle ember sheen.
 */
export function createWingLeatherTextures(THREE, size = 512) {
  const albedo = makeCanvas(size);
  const rough = makeCanvas(size);
  const emis = makeCanvas(size);
  const height = new Float32Array(size * size);
  const n1 = makePeriodicNoise(10, 505);
  const n2 = makePeriodicNoise(24, 606);

  // Paint organic branching veins onto albedo + height helper canvas
  const vCan = makeCanvas(size);
  vCan.ctx.fillStyle = '#000';
  vCan.ctx.fillRect(0, 0, size, size);
  vCan.ctx.strokeStyle = '#fff';
  vCan.ctx.lineCap = 'round';
  const rng = mulberry32(777);
  for (let i = 0; i < 16; i++) {
    let x = (i / 15) * size;
    let y = 0;
    vCan.ctx.lineWidth = 3.5 + rng() * 3.0;
    vCan.ctx.beginPath();
    vCan.ctx.moveTo(x, y);
    for (let s = 0; s < 10; s++) {
      x += (rng() - 0.5) * 46;
      y += size / 9;
      vCan.ctx.lineTo(x, y);
    }
    vCan.ctx.stroke();
  }
  const vData = vCan.ctx.getImageData(0, 0, size, size).data;

  const aImg = albedo.ctx.createImageData(size, size);
  const rImg = rough.ctx.createImageData(size, size);
  const eImg = emis.ctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const vein = vData[idx * 4] / 255;
      const fold = Math.sin(u * Math.PI * 10 + n1(u, v) * 2.4) * 0.5 + 0.5;
      const tex = n2(u, v);
      height[idx] = Math.max(0, Math.min(1, 0.35 + fold * 0.25 + vein * 0.32 + tex * 0.08));

      const p = idx * 4;
      const glowCenter = Math.max(0.15, Math.sin(v * Math.PI));
      aImg.data[p + 0] = Math.max(0, Math.min(255, Math.round(92 * (1 - vein * 0.55) + fold * 28 + glowCenter * 42)));
      aImg.data[p + 1] = Math.max(0, Math.min(255, Math.round(24 * (1 - vein * 0.6) + fold * 8 + glowCenter * 12)));
      aImg.data[p + 2] = Math.max(0, Math.min(255, Math.round(18 * (1 - vein * 0.65) + fold * 5)));
      aImg.data[p + 3] = 255;

      const rg = Math.round(188 - vein * 42 + tex * 24);
      rImg.data[p + 0] = rImg.data[p + 1] = rImg.data[p + 2] = rg;
      rImg.data[p + 3] = 255;

      // Subtle warm backlit translucency glow between veins
      const em = (1 - vein * 0.85) * glowCenter * (0.45 + 0.55 * fold);
      eImg.data[p + 0] = Math.round(em * 185);
      eImg.data[p + 1] = Math.round(em * 42);
      eImg.data[p + 2] = Math.round(em * 8);
      eImg.data[p + 3] = 255;
    }
  }
  albedo.ctx.putImageData(aImg, 0, 0);
  rough.ctx.putImageData(rImg, 0, 0);
  emis.ctx.putImageData(eImg, 0, 0);

  return {
    map: finalizeTexture(THREE, albedo.canvas, true, 1, 1),
    normalMap: finalizeTexture(THREE, heightToNormalCanvas(height, size, 2.2), false, 1, 1),
    roughnessMap: finalizeTexture(THREE, rough.canvas, false, 1, 1),
    emissiveMap: finalizeTexture(THREE, emis.canvas, true, 1, 1),
  };
}

/**
 * 4. Chiseled dark basalt sanctuary flagstones with weathered volcanic ash & beveled seams.
 */
export function createVolcanicStoneTextures(THREE, size = 512, repeatX = 4, repeatY = 4) {
  const albedo = makeCanvas(size);
  const rough = makeCanvas(size);
  const height = new Float32Array(size * size);
  const n1 = makePeriodicNoise(10, 808);
  const n2 = makePeriodicNoise(26, 909);

  const gCan = makeCanvas(size);
  gCan.ctx.fillStyle = '#d8d8d8';
  gCan.ctx.fillRect(0, 0, size, size);
  gCan.ctx.strokeStyle = '#181818';
  gCan.ctx.lineWidth = 6;
  const rows = 4;
  const rh = size / rows;
  for (let r = 0; r < rows; r++) {
    const y = r * rh;
    gCan.ctx.beginPath(); gCan.ctx.moveTo(0, y); gCan.ctx.lineTo(size, y); gCan.ctx.stroke();
    const cols = 4;
    const cw = size / cols;
    const off = (r % 2) * (cw * 0.5);
    for (let c = 0; c <= cols; c++) {
      const x = (c * cw + off) % size;
      gCan.ctx.beginPath(); gCan.ctx.moveTo(x, y); gCan.ctx.lineTo(x, y + rh); gCan.ctx.stroke();
    }
  }
  const gData = gCan.ctx.getImageData(0, 0, size, size).data;

  const aImg = albedo.ctx.createImageData(size, size);
  const rImg = rough.ctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const idx = y * size + x;
      const block = gData[idx * 4] / 255;
      const roughN = n1(u, v) * 0.5 + n2(u, v) * 0.35;
      const ash = Math.max(0, n1(u * 2, v * 2) - 0.58) * 1.4;
      height[idx] = Math.max(0, Math.min(1, block * 0.65 + roughN * 0.25));

      const p = idx * 4;
      const val = (28 + block * 28 + roughN * 22 + ash * 26);
      aImg.data[p + 0] = Math.max(0, Math.min(255, Math.round(val * 1.06)));
      aImg.data[p + 1] = Math.max(0, Math.min(255, Math.round(val * 0.96)));
      aImg.data[p + 2] = Math.max(0, Math.min(255, Math.round(val * 0.92)));
      aImg.data[p + 3] = 255;

      const rg = Math.max(125, Math.min(248, Math.round(180 + (1 - block) * 55 + ash * 35)));
      rImg.data[p + 0] = rImg.data[p + 1] = rImg.data[p + 2] = rg;
      rImg.data[p + 3] = 255;
    }
  }
  albedo.ctx.putImageData(aImg, 0, 0);
  rough.ctx.putImageData(rImg, 0, 0);

  return {
    map: finalizeTexture(THREE, albedo.canvas, true, repeatX, repeatY),
    normalMap: finalizeTexture(THREE, heightToNormalCanvas(height, size, 2.8), false, repeatX, repeatY),
    roughnessMap: finalizeTexture(THREE, rough.canvas, false, repeatX, repeatY),
  };
}

/**
 * 5. Molten volcanic lava channels with cooling dark obsidian crust islands.
 */
export function createLavaTextures(THREE, size = 512) {
  const albedo = makeCanvas(size);
  const emis = makeCanvas(size);
  const n1 = makePeriodicNoise(6, 1111);
  const n2 = makePeriodicNoise(16, 2222);
  const aImg = albedo.ctx.createImageData(size, size);
  const eImg = emis.ctx.createImageData(size, size);

  for (let y = 0; y < size; y++) {
    const v = y / size;
    for (let x = 0; x < size; x++) {
      const u = x / size;
      const heat = Math.max(0, Math.min(1, n1(u, v) * 0.65 + n2(u, v) * 0.35));
      const molten = Math.max(0, Math.min(1, (heat - 0.34) * 2.2));
      const p = (y * size + x) * 4;
      aImg.data[p + 0] = Math.round(24 + molten * 231);
      aImg.data[p + 1] = Math.round(16 + Math.pow(molten, 1.5) * 140);
      aImg.data[p + 2] = Math.round(14 + Math.pow(molten, 2.6) * 45);
      aImg.data[p + 3] = 255;

      eImg.data[p + 0] = Math.round(molten * 255);
      eImg.data[p + 1] = Math.round(Math.pow(molten, 1.45) * 135);
      eImg.data[p + 2] = Math.round(Math.pow(molten, 2.5) * 28);
      eImg.data[p + 3] = 255;
    }
  }
  albedo.ctx.putImageData(aImg, 0, 0);
  emis.ctx.putImageData(eImg, 0, 0);

  return {
    map: finalizeTexture(THREE, albedo.canvas, true, 6, 6),
    emissiveMap: finalizeTexture(THREE, emis.canvas, true, 6, 6),
  };
}

/**
 * Generates a procedural HDR volcanic-twilight studio environment map via PMREMGenerator.
 * Gives Damascus steel armor, Greatblade, gold trim, and dragon scales authentic reflections
 * with zero external .hdr network downloads.
 */
export function createVolcanicEnvMap(THREE, renderer) {
  const pmrem = new THREE.PMREMGenerator(renderer);
  pmrem.compileEquirectangularShader();

  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x160c0e);

  const addPanel = (color, intensity, pos, scale, rot = [0, 0, 0]) => {
    const mat = new THREE.MeshBasicMaterial({ color: new THREE.Color(color).multiplyScalar(intensity), side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(scale[0], scale[1]), mat);
    mesh.position.set(pos[0], pos[1], pos[2]);
    mesh.rotation.set(rot[0], rot[1], rot[2]);
    envScene.add(mesh);
  };

  // Warm golden sunset key softbox
  addPanel(0xffbb66, 3.6, [8, 6, -6], [10, 6], [0.4, -0.7, 0]);
  // Cool dusk-indigo sky fill for metallic contrast
  addPanel(0x6688cc, 1.9, [-9, 7, 5], [12, 7], [0.5, 1.1, 0]);
  // Crisp white rim strip above behind the Hunter/Wyvern
  addPanel(0xffe8cc, 2.8, [0, 10, -4], [14, 3], [Math.PI * 0.5, 0, 0]);
  // Fiery molten lava bounce from below
  addPanel(0xff4411, 2.6, [0, -5, 0], [20, 20], [-Math.PI * 0.5, 0, 0]);
  // Secondary crimson horizon glow
  addPanel(0xff5522, 1.8, [-4, 1.5, -10], [16, 4], [0, 0.3, 0]);

  const rt = pmrem.fromScene(envScene, 0.04);
  envScene.traverse((obj) => {
    if (obj.geometry) obj.geometry.dispose();
    if (obj.material) obj.material.dispose();
  });
  pmrem.dispose();
  return rt;
}
