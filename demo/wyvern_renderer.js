/**
 * Three.js 0.170.0 PBR + PMREM HDR IBL + 2048x2048 PCFSoftShadowMap + UnrealBloomPass Renderer
 * for WYVERN HUNT 3D.
 *
 * Performance & stability fixes:
 * - Zero per-pixel 3D Voronoi/noise loops (uses once-at-startup baked 512x512 PBR CanvasTextures).
 * - Pixel ratio capped at <= 1.5 so WebGL2 shares GPU smoothly with WebGPU pose inference.
 * - Instanced embers & sparks (1 draw call each).
 * - Explicit webglcontextlost / webglcontextrestored handlers.
 */

import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';

import {
  buildWyvernBodyNeckMesh,
  buildWyvernSkullMesh,
  buildWyvernJawMesh,
  buildWyvernTailSegMesh,
  buildWyvernTailFinMesh,
  buildWyvernWingBoneMesh,
  buildWyvernWingMembraneMesh,
  buildWyvernLegThighMesh,
  buildWyvernLegShinMesh,
  buildWyvernClawMesh,
  buildHunterHelmMesh,
  buildHunterTorsoMesh,
  buildHunterPauldronMesh,
  buildHunterLimbArmorMesh,
  buildGreatbladeMesh,
  buildRunicShieldMesh,
  buildRuinedPillarMesh,
  buildVolcanicSpireMesh,
  buildSlashArcMesh,
  buildFloorDiskMesh,
  buildSphereMesh,
} from './wyvern_models.js';

import {
  createDragonScaleTextures,
  createDamascusArmorTextures,
  createWingLeatherTextures,
  createVolcanicStoneTextures,
  createLavaTextures,
  createVolcanicEnvMap,
} from './wyvern_textures.js';

function toBufferGeometry(mesh) {
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(mesh.positions, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(mesh.normals, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(mesh.uvs, 2));
  g.setIndex(new THREE.BufferAttribute(mesh.indices, 1));
  g.computeBoundingSphere();
  return g;
}

function orientLimbMesh(obj, a, b, radius) {
  const va = new THREE.Vector3(a[0], a[1], a[2]);
  const vb = new THREE.Vector3(b[0], b[1], b[2]);
  const diff = vb.clone().sub(va);
  const len = Math.max(0.01, diff.length());
  obj.position.copy(va).addScaledVector(diff, 0.5);
  obj.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), diff.normalize());
  obj.scale.set(radius, len, radius);
}

/**
 * Create the Three.js PBR + HDR IBL + Shadow + Bloom renderer for WYVERN HUNT 3D.
 */
export function createWyvernHuntRenderer(canvas, { onContextEvent } = {}) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.5));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.18;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;

  let contextLost = false;
  const onLost = (ev) => {
    ev.preventDefault();
    contextLost = true;
    if (typeof onContextEvent === 'function') onContextEvent('lost');
  };
  const onRestored = () => {
    contextLost = false;
    if (typeof onContextEvent === 'function') onContextEvent('restored');
  };
  canvas.addEventListener('webglcontextlost', onLost, false);
  canvas.addEventListener('webglcontextrestored', onRestored, false);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x160a0a);
  scene.fog = new THREE.FogExp2(0x1c0d0b, 0.019);

  // HDR Image-Based Lighting via PMREMGenerator (zero external .hdr files)
  const envRt = createVolcanicEnvMap(THREE, renderer);
  scene.environment = envRt.texture;
  scene.environmentIntensity = 1.15;

  const camera = new THREE.PerspectiveCamera(48, 16 / 9, 0.15, 110);

  // Post-processing pipeline (Bloom + ACES OutputPass)
  const composer = new EffectComposer(renderer);
  const renderPass = new RenderPass(scene, camera);
  composer.addPass(renderPass);
  const bloomPass = new UnrealBloomPass(new THREE.Vector2(640, 360), 0.36, 0.38, 0.86);
  composer.addPass(bloomPass);
  const outputPass = new OutputPass();
  composer.addPass(outputPass);

  // ========================================================================
  // Dramatic Volcanic Twilight Sky Dome (cheap smooth fragment shader)
  // ========================================================================
  const skyUniforms = {
    uTime: { value: 0 },
    uEnrage: { value: 0 },
  };
  const skyMat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: skyUniforms,
    vertexShader: `
      varying vec3 vDir;
      void main() {
        vDir = normalize(position);
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      varying vec3 vDir;
      uniform float uTime;
      uniform float uEnrage;
      float hash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
      float noise(vec2 p) {
        vec2 i = floor(p), f = fract(p);
        f = f * f * (3.0 - 2.0 * f);
        return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
      }
      void main() {
        vec3 d = normalize(vDir);
        float h = clamp(d.y * 0.5 + 0.5, 0.0, 1.0);
        vec3 zenith = mix(vec3(0.04, 0.04, 0.10), vec3(0.10, 0.02, 0.03), uEnrage);
        vec3 mid = mix(vec3(0.28, 0.11, 0.10), vec3(0.42, 0.08, 0.05), uEnrage);
        vec3 hor = mix(vec3(1.0, 0.45, 0.16), vec3(1.0, 0.22, 0.06), uEnrage);
        vec3 col = mix(hor, mid, smoothstep(0.44, 0.68, h));
        col = mix(col, zenith, smoothstep(0.60, 0.96, h));

        // Low blazing volcanic sun (controlled HDR so bloom feels cinematic, not blown out)
        vec3 sunDir = normalize(vec3(0.45, 0.24, -0.86));
        float sd = max(dot(d, sunDir), 0.0);
        col += vec3(1.0, 0.58, 0.22) * pow(sd, 10.0) * 0.42;
        col += vec3(1.0, 0.88, 0.62) * smoothstep(0.992, 0.997, sd) * 0.85;

        // Ash storm clouds
        vec2 cuv = d.xz / max(0.18, abs(d.y) + 0.18) * 1.6 + vec2(uTime * 0.015, 0.0);
        float c = noise(cuv) * 0.6 + noise(cuv * 2.1) * 0.4;
        float cm = smoothstep(0.44, 0.78, c) * smoothstep(0.02, 0.28, d.y);
        col = mix(col, mix(vec3(0.55, 0.22, 0.12), vec3(0.08, 0.05, 0.07), smoothstep(0.48, 0.78, c)), cm * 0.62);
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const skyDome = new THREE.Mesh(new THREE.SphereGeometry(72, 24, 16), skyMat);
  scene.add(skyDome);

  // ========================================================================
  // Lighting Rig (Key Sun + Cool Hemisphere + Molten Under-Fill + Throat Glow)
  // ========================================================================
  const sunLight = new THREE.DirectionalLight(0xffcb8c, 3.2);
  sunLight.position.set(10, 14, 9);
  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(2048, 2048);
  sunLight.shadow.camera.near = 2;
  sunLight.shadow.camera.far = 38;
  sunLight.shadow.camera.left = -12;
  sunLight.shadow.camera.right = 12;
  sunLight.shadow.camera.top = 12;
  sunLight.shadow.camera.bottom = -12;
  sunLight.shadow.bias = -0.0005;
  sunLight.shadow.normalBias = 0.03;
  scene.add(sunLight);

  const rimLight = new THREE.DirectionalLight(0xff6b35, 1.8);
  rimLight.position.set(-8, 7, -12);
  scene.add(rimLight);

  const hemiLight = new THREE.HemisphereLight(0x88a4d8, 0x552211, 0.95);
  scene.add(hemiLight);

  const lavaGlow = new THREE.PointLight(0xff4a11, 4.5, 22, 1.4);
  lavaGlow.position.set(0, 1.2, -2.2);
  scene.add(lavaGlow);

  const throatLight = new THREE.PointLight(0xff7718, 0.0, 14, 1.5);
  scene.add(throatLight);

  // ========================================================================
  // Baked 512x512 Procedural PBR Texture Sets
  // ========================================================================
  const scaleTex = createDragonScaleTextures(THREE, 512, 1.15, 1.35);
  const armorTex = createDamascusArmorTextures(THREE, 512, 2, 2);
  const wingTex = createWingLeatherTextures(THREE, 512);
  const stoneTex = createVolcanicStoneTextures(THREE, 512, 4, 4);
  const lavaTex = createLavaTextures(THREE, 512);

  const matWyvernScale = new THREE.MeshPhysicalMaterial({
    map: scaleTex.map,
    normalMap: scaleTex.normalMap,
    normalScale: new THREE.Vector2(1.05, 1.05),
    roughnessMap: scaleTex.roughnessMap,
    emissive: new THREE.Color(0xff420e),
    emissiveMap: scaleTex.emissiveMap,
    emissiveIntensity: 0.10,
    metalness: 0.22,
    roughness: 0.68,
    clearcoat: 0.16,
    clearcoatRoughness: 0.52,
    envMapIntensity: 1.05,
  });

  const matWingLeather = new THREE.MeshPhysicalMaterial({
    map: wingTex.map,
    normalMap: wingTex.normalMap,
    normalScale: new THREE.Vector2(0.95, 0.95),
    roughnessMap: wingTex.roughnessMap,
    emissive: new THREE.Color(0xff3808),
    emissiveMap: wingTex.emissiveMap,
    emissiveIntensity: 0.32,
    metalness: 0.04,
    roughness: 0.76,
    sheen: 0.45,
    sheenColor: new THREE.Color(0xff5a22),
    side: THREE.DoubleSide,
  });

  const matHorn = new THREE.MeshStandardMaterial({
    color: 0x6b5344,
    normalMap: armorTex.normalMap,
    normalScale: new THREE.Vector2(0.5, 0.5),
    roughness: 0.48,
    metalness: 0.22,
  });

  const matSteel = new THREE.MeshPhysicalMaterial({
    map: armorTex.map,
    normalMap: armorTex.normalMap,
    normalScale: new THREE.Vector2(0.95, 0.95),
    roughnessMap: armorTex.roughnessMap,
    color: 0xd0d6e2,
    metalness: 0.92,
    roughness: 0.26,
    clearcoat: 0.5,
    clearcoatRoughness: 0.25,
    envMapIntensity: 1.75,
    emissive: new THREE.Color(0xff6a18),
    emissiveIntensity: 0.0,
  });

  const matBlade = matSteel.clone();
  matBlade.color = new THREE.Color(0xe6ecf5);
  matBlade.metalness = 0.96;
  matBlade.roughness = 0.18;

  const matGold = new THREE.MeshPhysicalMaterial({
    color: 0xe6ad48,
    normalMap: armorTex.normalMap,
    normalScale: new THREE.Vector2(0.45, 0.45),
    metalness: 0.92,
    roughness: 0.28,
    clearcoat: 0.35,
    envMapIntensity: 1.6,
  });

  const matCape = new THREE.MeshPhysicalMaterial({
    color: 0x7f1d1d,
    roughness: 0.88,
    metalness: 0.02,
    sheen: 0.25,
    sheenColor: new THREE.Color(0xc2410c),
    side: THREE.DoubleSide,
  });

  const matStone = new THREE.MeshStandardMaterial({
    map: stoneTex.map,
    normalMap: stoneTex.normalMap,
    normalScale: new THREE.Vector2(1.4, 1.4),
    roughnessMap: stoneTex.roughnessMap,
    metalness: 0.08,
    roughness: 0.88,
  });

  // Dedicated dark volcanic obsidian rock material (no brick seams on natural cliffs/spires)
  const matRock = new THREE.MeshStandardMaterial({
    color: 0x241a19,
    normalMap: armorTex.normalMap,
    normalScale: new THREE.Vector2(0.85, 0.85),
    metalness: 0.05,
    roughness: 0.94,
  });

  const matLava = new THREE.MeshStandardMaterial({
    map: lavaTex.map,
    emissive: new THREE.Color(0xff5512),
    emissiveMap: lavaTex.emissiveMap,
    emissiveIntensity: 1.65,
    roughness: 0.9,
    metalness: 0.0,
  });

  const matEye = new THREE.MeshStandardMaterial({
    color: 0xffcc22,
    emissive: new THREE.Color(0xffaa10),
    emissiveIntensity: 2.6,
    roughness: 0.1,
  });

  const matShield = new THREE.MeshStandardMaterial({
    color: 0x38bdf8,
    emissive: new THREE.Color(0x22d3ee),
    emissiveIntensity: 1.8,
    transparent: true,
    opacity: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  const matSlash = new THREE.MeshBasicMaterial({
    color: 0xffcc44,
    transparent: true,
    opacity: 0.0,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
    depthWrite: false,
  });

  // ========================================================================
  // Environment (Basalt Sanctuary Disk + Molten Lava Moat + Pillars + Spires)
  // ========================================================================
  const arenaDisk = new THREE.Mesh(toBufferGeometry(buildFloorDiskMesh(11.6, 56)), matStone);
  arenaDisk.receiveShadow = true;
  scene.add(arenaDisk);

  const arenaEdge = new THREE.Mesh(new THREE.TorusGeometry(11.6, 0.36, 10, 56), matStone);
  arenaEdge.rotation.x = Math.PI * 0.5;
  arenaEdge.position.y = -0.05;
  arenaEdge.receiveShadow = true;
  scene.add(arenaEdge);

  const lavaSea = new THREE.Mesh(new THREE.PlaneGeometry(110, 110), matLava);
  lavaSea.rotation.x = -Math.PI * 0.5;
  lavaSea.position.y = -0.38;
  scene.add(lavaSea);

  const pillarGeo = toBufferGeometry(buildRuinedPillarMesh());
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + 0.32;
    const rad = 10.7 + (i % 2) * 0.5;
    const p = new THREE.Mesh(pillarGeo, matRock);
    p.position.set(Math.cos(a) * rad, 0, Math.sin(a) * rad);
    p.rotation.y = -a;
    p.scale.set(1, 0.8 + (i % 3) * 0.22, 1);
    p.castShadow = true;
    p.receiveShadow = true;
    scene.add(p);
  }

  const spireGeo = toBufferGeometry(buildVolcanicSpireMesh());
  for (let i = 0; i < 12; i++) {
    const a = (i / 12) * Math.PI * 2 + 0.14;
    const rad = 24 + (i % 3) * 6;
    const sp = new THREE.Mesh(spireGeo, matRock);
    sp.position.set(Math.cos(a) * rad, -1.2, Math.sin(a) * rad);
    sp.rotation.y = i * 1.1;
    const s = 0.85 + (i % 4) * 0.35;
    sp.scale.set(s, s, s);
    scene.add(sp);
  }

  // ========================================================================
  // Wyvern Articulated Scene Graph
  // ========================================================================
  const wyvernRoot = new THREE.Group();
  wyvernRoot.position.set(0, 2.38, -2.5);
  scene.add(wyvernRoot);

  const wyvernBody = new THREE.Mesh(toBufferGeometry(buildWyvernBodyNeckMesh()), matWyvernScale);
  wyvernBody.castShadow = true;
  wyvernBody.receiveShadow = true;
  wyvernRoot.add(wyvernBody);

  const wyvernHeadGroup = new THREE.Group();
  wyvernHeadGroup.position.set(0, 2.26, 2.52);
  wyvernRoot.add(wyvernHeadGroup);

  const wyvernSkull = new THREE.Mesh(toBufferGeometry(buildWyvernSkullMesh()), matWyvernScale);
  wyvernSkull.castShadow = true;
  wyvernSkull.receiveShadow = true;
  wyvernHeadGroup.add(wyvernSkull);

  const wyvernJawGroup = new THREE.Group();
  wyvernJawGroup.position.set(0, -0.06, 0.08);
  wyvernHeadGroup.add(wyvernJawGroup);
  const wyvernJaw = new THREE.Mesh(toBufferGeometry(buildWyvernJawMesh()), matHorn);
  wyvernJaw.castShadow = true;
  wyvernJawGroup.add(wyvernJaw);

  const eyeGeo = toBufferGeometry(buildSphereMesh(8, 10));
  for (const s of [-1, 1]) {
    const eye = new THREE.Mesh(eyeGeo, matEye);
    eye.position.set(s * 0.23, 0.14, 0.18);
    eye.scale.set(0.055, 0.042, 0.08);
    wyvernHeadGroup.add(eye);
  }
  const throatOrb = new THREE.Mesh(eyeGeo, matEye);
  throatOrb.position.set(0, -0.02, 0.56);
  throatOrb.scale.set(0.18, 0.14, 0.24);
  throatOrb.visible = false;
  wyvernHeadGroup.add(throatOrb);

  // Flapping articulated wings
  const wingBoneGeo = toBufferGeometry(buildWyvernWingBoneMesh());
  const wingMemGeo = toBufferGeometry(buildWyvernWingMembraneMesh());
  const wingGroups = [];
  for (const s of [-1, 1]) {
    const wg = new THREE.Group();
    wg.position.set(s * 0.90, 0.34, 0.52);
    wg.scale.set(s, 1, 1);
    const wb = new THREE.Mesh(wingBoneGeo, matHorn);
    wb.castShadow = true;
    const wm = new THREE.Mesh(wingMemGeo, matWingLeather);
    wm.castShadow = true;
    wm.receiveShadow = true;
    wg.add(wb, wm);
    wyvernRoot.add(wg);
    wingGroups.push({ g: wg, s });
  }

  // Whipping 6-segment tail + barbed tail mace
  const tailSegGeo = toBufferGeometry(buildWyvernTailSegMesh());
  const tailChain = [];
  let parentTail = wyvernRoot;
  for (let i = 0; i < 6; i++) {
    const tg = new THREE.Group();
    tg.position.set(0, i === 0 ? -0.18 : 0.02, i === 0 ? -2.05 : -0.78);
    const sc = 1.0 - i * 0.10;
    const tm = new THREE.Mesh(tailSegGeo, matWyvernScale);
    tm.scale.set(sc, sc, 0.92);
    tm.castShadow = true;
    tg.add(tm);
    parentTail.add(tg);
    tailChain.push(tg);
    parentTail = tg;
  }
  const tailMace = new THREE.Mesh(toBufferGeometry(buildWyvernTailFinMesh()), matHorn);
  tailMace.position.set(0, 0, -0.72);
  tailMace.castShadow = true;
  parentTail.add(tailMace);

  // Grounded muscular digitigrade legs
  const thighGeo = toBufferGeometry(buildWyvernLegThighMesh());
  const shinGeo = toBufferGeometry(buildWyvernLegShinMesh());
  const clawGeo = toBufferGeometry(buildWyvernClawMesh());
  const wyvernLegs = [];
  for (const s of [-1, 1]) {
    const thigh = new THREE.Mesh(thighGeo, matWyvernScale);
    const shin = new THREE.Mesh(shinGeo, matWyvernScale);
    const claw = new THREE.Mesh(clawGeo, matHorn);
    thigh.castShadow = shin.castShadow = claw.castShadow = true;
    thigh.receiveShadow = shin.receiveShadow = true;
    scene.add(thigh, shin, claw);
    wyvernLegs.push({ s, thigh, shin, claw });
  }

  // ========================================================================
  // Hunter Articulated Scene Graph
  // ========================================================================
  const hunterTorso = new THREE.Mesh(toBufferGeometry(buildHunterTorsoMesh()), matSteel);
  const hunterHelm = new THREE.Mesh(toBufferGeometry(buildHunterHelmMesh()), matGold);
  const hunterPauldL = new THREE.Mesh(toBufferGeometry(buildHunterPauldronMesh()), matSteel);
  const hunterPauldR = new THREE.Mesh(toBufferGeometry(buildHunterPauldronMesh()), matSteel);
  const limbGeo = toBufferGeometry(buildHunterLimbArmorMesh());
  const hunterLimbs = Array.from({ length: 8 }, () => {
    const m = new THREE.Mesh(limbGeo, matSteel);
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
    return m;
  });
  const greatblade = new THREE.Mesh(toBufferGeometry(buildGreatbladeMesh()), matBlade);
  const runicShield = new THREE.Mesh(toBufferGeometry(buildRunicShieldMesh()), matShield);
  const slashArc = new THREE.Mesh(toBufferGeometry(buildSlashArcMesh()), matSlash);
  [hunterTorso, hunterHelm, hunterPauldL, hunterPauldR, greatblade].forEach((m) => {
    m.castShadow = true;
    m.receiveShadow = true;
    scene.add(m);
  });
  runicShield.visible = false;
  slashArc.visible = false;
  scene.add(runicShield, slashArc);

  // Dynamic billowing crimson velvet Hunter cape
  const CAPE_R = 6, CAPE_C = 5;
  const capeGeo = new THREE.BufferGeometry();
  const capePos = new Float32Array(CAPE_R * CAPE_C * 3);
  const capeIdx = [];
  for (let r = 0; r < CAPE_R - 1; r++) {
    for (let c = 0; c < CAPE_C - 1; c++) {
      const a = r * CAPE_C + c, b = a + CAPE_C;
      capeIdx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  capeGeo.setAttribute('position', new THREE.BufferAttribute(capePos, 3));
  capeGeo.setIndex(capeIdx);
  const capeMesh = new THREE.Mesh(capeGeo, matCape);
  capeMesh.castShadow = true;
  scene.add(capeMesh);

  function updateCape(shL, shR, tSec, wind = 1.0) {
    const mid = [(shL[0] + shR[0]) * 0.5, (shL[1] + shR[1]) * 0.5, (shL[2] + shR[2]) * 0.5];
    const right = new THREE.Vector3(shR[0] - shL[0], shR[1] - shL[1], shR[2] - shL[2]).normalize();
    // right (+X) x up (+Y) = +Z (toward camera, billowing behind the Hunter's back away from Wyvern)
    const back = right.clone().cross(new THREE.Vector3(0, 1, 0)).normalize();
    for (let r = 0; r < CAPE_R; r++) {
      const v = r / (CAPE_R - 1);
      for (let c = 0; c < CAPE_C; c++) {
        const u = c / (CAPE_C - 1) - 0.5;
        const spread = 0.25 + v * 0.28;
        const flutter = Math.sin(tSec * 6.5 - v * 4.2 + u * 2.5) * 0.14 * v * wind;
        const backOff = 0.18 + v * 0.56 + flutter;
        const i = (r * CAPE_C + c) * 3;
        capePos[i + 0] = mid[0] + right.x * (u * 2 * spread) + back.x * backOff;
        capePos[i + 1] = mid[1] - v * 0.96;
        capePos[i + 2] = mid[2] + right.z * (u * 2 * spread) + back.z * backOff;
      }
    }
    capeGeo.attributes.position.needsUpdate = true;
    capeGeo.computeVertexNormals();
  }

  // ========================================================================
  // Instanced Embers & Sparks (2 draw calls total!)
  // ========================================================================
  const EMBER_COUNT = 160;
  const emberMat = new THREE.MeshBasicMaterial({ color: 0xffaa33 });
  const emberInst = new THREE.InstancedMesh(new THREE.OctahedronGeometry(0.055, 0), emberMat, EMBER_COUNT);
  const emberSeeds = Array.from({ length: EMBER_COUNT }, (_, i) => ({
    x: ((i * 67) % 100) / 100 * 22 - 11,
    y: ((i * 29) % 100) / 100 * 7,
    z: ((i * 43) % 100) / 100 * 22 - 11,
    sp: 0.7 + (i % 5) * 0.28,
    ph: i * 0.91,
  }));
  scene.add(emberInst);

  const MAX_PARTS = 120;
  const sparkMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const sparkInst = new THREE.InstancedMesh(new THREE.OctahedronGeometry(0.11, 0), sparkMat, MAX_PARTS);
  sparkInst.count = 0;
  scene.add(sparkInst);

  const fbPool = [];
  const fbGeo = new THREE.SphereGeometry(1, 14, 10);
  const fbMat = new THREE.MeshStandardMaterial({
    color: 0xff4408,
    emissive: new THREE.Color(0xff7a12),
    emissiveIntensity: 3.0,
    roughness: 0.2,
  });

  const dummy = new THREE.Object3D();
  const tmpColor = new THREE.Color();

  function resize(w, h) {
    const nw = Math.max(2, Math.floor(w));
    const nh = Math.max(2, Math.floor(h));
    renderer.setSize(nw, nh, false);
    camera.aspect = nw / nh;
    camera.updateProjectionMatrix();
    composer.setSize(nw, nh);
    bloomPass.resolution.set(Math.floor(nw * 0.5), Math.floor(nh * 0.5));
  }

  function render(state = {}) {
    if (contextLost) return;
    const tSec = state.timeSec ?? performance.now() * 0.001;
    const wyv = state.wyvern || { x: 0, z: -2.5, yaw: 0, state: 'prowl', enrage: 0, hitFlash: 0, chargeGlow: 0, jumpY: 0 };
    const isStagger = wyv.state === 'stagger';
    const isRoar = wyv.state === 'breath' || wyv.state === 'fireball';
    const breathe = Math.sin(tSec * (wyv.enrage ? 4.2 : 2.1)) * 0.09;

    // Sky & animated lava scroll
    skyUniforms.uTime.value = tSec;
    skyUniforms.uEnrage.value = wyv.enrage ?? 0;
    lavaTex.map.offset.set(tSec * 0.012, tSec * 0.008);
    lavaTex.emissiveMap.offset.set(tSec * 0.012, tSec * 0.008);

    // Wyvern dynamic materials (calm heavy beast, glowing fiery crevices when enraged/charging)
    matWyvernScale.emissiveIntensity = 0.08 + (wyv.enrage ?? 0) * 0.90 + (wyv.chargeGlow ?? 0) * 0.85 + (wyv.hitFlash ?? 0) * 1.2;
    matWingLeather.emissiveIntensity = 0.28 + (wyv.enrage ?? 0) * 0.45 + (wyv.chargeGlow ?? 0) * 0.4;

    // Animate Wyvern Rig
    const bodyY = (isStagger ? 1.45 : 2.38) + breathe + (wyv.jumpY ?? 0);
    wyvernRoot.position.set(wyv.x, bodyY, wyv.z);
    wyvernRoot.rotation.set(isStagger ? 0.32 : (isRoar ? -0.18 : 0.06), wyv.yaw, 0);

    const headYaw = Math.sin(tSec * 1.15) * 0.20;
    const headPitch = isStagger ? 0.45 : (isRoar ? -0.26 : 0.08 + Math.sin(tSec * 1.7) * 0.05);
    wyvernHeadGroup.rotation.set(headPitch, headYaw, 0);
    wyvernJawGroup.rotation.x = isRoar ? 0.62 : (isStagger ? 0.42 : 0.14 + Math.sin(tSec * 2.4) * 0.05);

    const showFire = isRoar || wyv.chargeGlow > 0.2;
    throatOrb.visible = showFire;
    throatLight.intensity = showFire ? 5.5 + Math.sin(tSec * 18) * 1.8 : 0.0;
    if (showFire) throatOrb.getWorldPosition(throatLight.position);

    const flapFreq = wyv.state === 'lunge' ? 5.4 : (wyv.enrage ? 3.0 : 1.85);
    const flapA = isStagger ? -0.38 : (0.34 + Math.sin(tSec * flapFreq) * 0.40);
    for (const w of wingGroups) {
      w.g.rotation.set(0.08, w.s * -0.16, w.s * flapA);
    }

    const whipSpd = wyv.enrage ? 3.4 : 1.8;
    tailChain.forEach((tg, i) => {
      tg.rotation.y = Math.sin(tSec * whipSpd - i * 0.55) * (0.20 + i * 0.04);
      tg.rotation.x = -0.05 + Math.cos(tSec * whipSpd * 0.7 - i * 0.4) * 0.05;
    });

    for (const l of wyvernLegs) {
      const hip = [wyv.x + l.s * 0.80, bodyY - 0.18, wyv.z - 0.92];
      const knee = [wyv.x + l.s * 1.15, bodyY * 0.54, wyv.z - 0.48];
      const foot = [wyv.x + l.s * 1.18, 0.02, wyv.z - 0.52];
      orientLimbMesh(l.thigh, hip, knee, 0.58);
      orientLimbMesh(l.shin, knee, [foot[0], foot[1] + 0.18, foot[2]], 0.48);
      l.claw.position.set(foot[0], foot[1], foot[2]);
      l.claw.rotation.set(0, l.s * -0.16, 0);
    }

    // Animate Hunter Rig
    const hunterOffset = state.hunterOffset || [0, 0, 3.2];
    const sk = state.hunterSkeleton;
    if (sk && sk.length >= 17) {
      const hPos = (i) => [hunterOffset[0] + sk[i].x, sk[i].y, hunterOffset[2] - sk[i].z];
      const lSh = hPos(5), rSh = hPos(6), lEl = hPos(7), rEl = hPos(8);
      const lWr = hPos(9), rWr = hPos(10), lHip = hPos(11), rHip = hPos(12);
      const lKn = hPos(13), rKn = hPos(14), lAn = hPos(15), rAn = hPos(16);
      const nose = hPos(0);
      const shMid = [(lSh[0] + rSh[0]) * 0.5, (lSh[1] + rSh[1]) * 0.5, (lSh[2] + rSh[2]) * 0.5];
      const hipMid = [(lHip[0] + rHip[0]) * 0.5, (lHip[1] + rHip[1]) * 0.5, (lHip[2] + rHip[2]) * 0.5];
      hunterTorso.position.set((shMid[0] + hipMid[0]) * 0.5, (shMid[1] + hipMid[1]) * 0.5, (shMid[2] + hipMid[2]) * 0.5);
      hunterTorso.rotation.set(0, Math.PI, 0);
      hunterHelm.position.set(nose[0], nose[1] + 0.04, nose[2]);
      hunterHelm.rotation.set(0, Math.PI, 0);
      hunterPauldL.position.set(lSh[0], lSh[1], lSh[2]);
      hunterPauldL.scale.set(-1, 1, 1);
      hunterPauldL.rotation.set(0, Math.PI, 0);
      hunterPauldR.position.set(rSh[0], rSh[1], rSh[2]);
      hunterPauldR.rotation.set(0, Math.PI, 0);

      const pairs = [
        [lSh, lEl, 0.09], [lEl, lWr, 0.075], [rSh, rEl, 0.09], [rEl, rWr, 0.075],
        [lHip, lKn, 0.115], [lKn, lAn, 0.09], [rHip, rKn, 0.115], [rKn, rAn, 0.09],
      ];
      pairs.forEach(([a, b, r], i) => orientLimbMesh(hunterLimbs[i], a, b, r));
      updateCape(lSh, rSh, tSec, 1.0 + (state.slashFlash ?? 0) * 1.3);

      const chg = Math.max(0, Math.min(1.5, state.chargeLevel ?? 0));
      matBlade.emissiveIntensity = chg * 1.8;
      matBlade.emissive.setHex(chg > 0.85 ? 0xffe44d : (chg > 0.4 ? 0xff4c12 : 0xff9a24));
      const slashAng = (state.slashAnim ?? 0) * 2.15;
      const bladeDir = new THREE.Vector3(rWr[0] - rEl[0], rWr[1] - rEl[1] + 0.38 - Math.sin(slashAng) * 0.9, rWr[2] - rEl[2] - 0.85).normalize();
      greatblade.position.set(rWr[0], rWr[1], rWr[2]);
      greatblade.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), bladeDir);

      runicShield.visible = Boolean(state.guarding);
      if (state.guarding) {
        runicShield.position.set(shMid[0], shMid[1] + 0.06, shMid[2] - 0.72);
        runicShield.rotation.set(0, Math.PI, 0);
        runicShield.scale.set(1.45, 1.35, 1.2);
      }

      const sf = state.slashFlash ?? 0;
      slashArc.visible = sf > 0.05;
      if (slashArc.visible) {
        matSlash.opacity = sf;
        matSlash.color.setHex(chg > 0.6 ? 0xfff088 : 0xff8c22);
        slashArc.position.set(hunterOffset[0], 1.65, hunterOffset[2] - 1.35);
        slashArc.rotation.set(0.22, -Math.PI * 0.5 + (1 - sf) * 0.85, 0.32);
        const s = 1.0 + (1 - sf) * 0.55;
        slashArc.scale.set(s, 1, s);
      }
    }

    // Update Instanced Embers
    for (let i = 0; i < EMBER_COUNT; i++) {
      const e = emberSeeds[i];
      const y = (e.y + tSec * e.sp) % 7.2;
      const x = e.x + Math.sin(tSec * 1.4 + e.ph) * 0.45;
      dummy.position.set(x, y, e.z);
      dummy.rotation.set(tSec + e.ph, tSec * 1.3, 0);
      const s = 0.65 + 0.35 * Math.sin(tSec * 5 + e.ph);
      dummy.scale.set(s, s, s);
      dummy.updateMatrix();
      emberInst.setMatrixAt(i, dummy.matrix);
    }
    emberInst.instanceMatrix.needsUpdate = true;

    // Update Instanced Sparks / Flame Breath
    const parts = state.particles || [];
    const cnt = Math.min(MAX_PARTS, parts.length);
    sparkInst.count = cnt;
    for (let i = 0; i < cnt; i++) {
      const pt = parts[i];
      const a = Math.max(0.08, 1 - pt.age / pt.life);
      dummy.position.set(pt.x, pt.y, pt.z);
      dummy.rotation.set(tSec * 4 + i, tSec * 3, 0);
      const sc = Math.max(0.1, pt.size * 8.5 * a);
      dummy.scale.set(sc, sc, sc);
      dummy.updateMatrix();
      sparkInst.setMatrixAt(i, dummy.matrix);
      tmpColor.setRGB(pt.color[0] * 1.8, pt.color[1] * 1.6, pt.color[2] * 1.4);
      sparkInst.setColorAt(i, tmpColor);
    }
    sparkInst.instanceMatrix.needsUpdate = true;
    if (sparkInst.instanceColor) sparkInst.instanceColor.needsUpdate = true;

    // Update pooled fireballs
    const fbs = state.fireballs || [];
    while (fbPool.length < fbs.length) {
      const m = new THREE.Mesh(fbGeo, fbMat);
      scene.add(m);
      fbPool.push(m);
    }
    for (let i = 0; i < fbPool.length; i++) {
      const m = fbPool[i];
      if (i < fbs.length) {
        m.visible = true;
        m.position.set(fbs[i].x, fbs[i].y, fbs[i].z);
        m.scale.setScalar(fbs[i].r);
      } else {
        m.visible = false;
      }
    }

    // Dynamic Cinematic Camera
    const preset = state.cameraPreset || 'hunt';
    const yaw = state.orbitYaw ?? 0;
    const pitch = state.orbitPitch ?? 0.12;
    const zoom = state.orbitZoom ?? 1.0;
    const sh = state.shake ?? 0;
    const sx = sh > 0.005 ? (Math.random() - 0.5) * sh : 0;
    const sy = sh > 0.005 ? (Math.random() - 0.5) * sh : 0;

    if (preset === 'cinematic') {
      const a = yaw + 0.92 + Math.sin(tSec * 0.22) * 0.18;
      const d = 10.6 * zoom;
      camera.position.set(Math.sin(a) * d + sx, 3.3 + pitch * 4.2 + sy, Math.cos(a) * d);
      camera.lookAt(0, 2.2, -0.2);
    } else if (preset === 'close') {
      const a = yaw + 0.36;
      const d = 6.2 * zoom;
      camera.position.set(Math.sin(a) * d + sx, 3.2 + pitch * 3.0 + sy, -1.6 + Math.cos(a) * d);
      camera.lookAt(0, 2.8, -1.6);
    } else {
      const a = yaw + 0.42;
      const d = 6.8 * zoom;
      camera.position.set(Math.sin(a) * d + sx, 3.1 + pitch * 3.2 + sy, 3.6 + Math.cos(a) * d * 0.72);
      camera.lookAt(0, 2.35, -1.4);
    }

    bloomPass.strength = 0.36 + (state.bloomBoost ?? 0) * 0.45;
    composer.render();
  }

  return {
    resize,
    render,
    getCanvas: () => canvas,
    isContextLost: () => contextLost,
    dispose() {
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
      envRt.dispose();
      composer.dispose();
      renderer.dispose();
    },
  };
}
