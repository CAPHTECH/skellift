/**
 * WebGL2 PBR + 3x3 PCF Shadow Map + MRT HDR Bloom Renderer for WYVERN HUNT 3D.
 * Zero external dependencies, pure ESM, iOS Safari WebGL2 safe (RGBA8 MRT, DEPTH_COMPONENT24 manual PCF).
 */

import {
  buildWyvernSkullMesh,
  buildWyvernJawMesh,
  buildWyvernTorsoMesh,
  buildWyvernVertebraMesh,
  buildWyvernTailMaceMesh,
  buildWyvernWingBoneMesh,
  buildWyvernWingMembraneMesh,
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
  buildSphereMesh,
  buildFloorDiskMesh,
  buildLoftedTube,
  makeMat4TRS,
} from './wyvern_models.js';

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function v3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function v3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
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
    const b0 = b[c * 4], b1 = b[c * 4 + 1], b2 = b[c * 4 + 2], b3 = b[c * 4 + 3];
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

function m4Ortho(l, r, b, t, n, f) {
  const m = new Float32Array(16);
  m[0] = 2 / (r - l);
  m[5] = 2 / (t - b);
  m[10] = -2 / (f - n);
  m[12] = -(r + l) / (r - l);
  m[13] = -(t + b) / (t - b);
  m[14] = -(f + n) / (f - n);
  m[15] = 1;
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

function m4Segment(a, b, rx, rz = rx) {
  const diff = v3Sub(b, a);
  const len = v3Len(diff);
  const up = len > 1e-5 ? v3Scale(diff, 1 / len) : [0, 1, 0];
  const ref = Math.abs(up[1]) > 0.92 ? [1, 0, 0] : [0, 1, 0];
  const right = v3Norm(v3Cross(up, ref));
  const fwd = v3Cross(right, up);
  const mid = v3Scale(v3Add(a, b), 0.5);
  const m = new Float32Array(16);
  m[0] = right[0] * rx; m[1] = right[1] * rx; m[2] = right[2] * rx;
  m[4] = up[0] * Math.max(0.01, len); m[5] = up[1] * Math.max(0.01, len); m[6] = up[2] * Math.max(0.01, len);
  m[8] = fwd[0] * rz; m[9] = fwd[1] * rz; m[10] = fwd[2] * rz;
  m[12] = mid[0]; m[13] = mid[1]; m[14] = mid[2]; m[15] = 1;
  return m;
}

function m4BasisPos(pos, xAxis, yAxis, zAxis, scale = [1, 1, 1]) {
  const m = new Float32Array(16);
  m[0] = xAxis[0] * scale[0]; m[1] = xAxis[1] * scale[0]; m[2] = xAxis[2] * scale[0];
  m[4] = yAxis[0] * scale[1]; m[5] = yAxis[1] * scale[1]; m[6] = yAxis[2] * scale[1];
  m[8] = zAxis[0] * scale[2]; m[9] = zAxis[1] * scale[2]; m[10] = zAxis[2] * scale[2];
  m[12] = pos[0]; m[13] = pos[1]; m[14] = pos[2]; m[15] = 1;
  return m;
}

// ============================================================================
// GLSL ES 3.00 Shaders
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

const CALDERA_SKY_FS = `#version 300 es
precision highp float;
in vec2 vUv;
uniform float uTime;
uniform float uCamYaw;
uniform float uEnrage;
layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;

float hash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.12);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}
float fbm(vec2 p) {
  float s = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) {
    s += a * vnoise(p);
    p *= 2.07;
    a *= 0.5;
  }
  return s;
}

void main() {
  vec2 p = vUv * 2.0 - 1.0;
  float h = clamp(p.y * 0.5 + 0.5, 0.0, 1.0);

  vec3 zenith = mix(vec3(0.04, 0.03, 0.07), vec3(0.09, 0.02, 0.03), uEnrage);
  vec3 midSky = mix(vec3(0.24, 0.10, 0.08), vec3(0.42, 0.09, 0.05), uEnrage);
  vec3 horizon = mix(vec3(0.95, 0.42, 0.14), vec3(1.0, 0.25, 0.08), uEnrage);
  vec3 sky = mix(horizon, midSky, smoothstep(0.08, 0.52, h));
  sky = mix(sky, zenith, smoothstep(0.45, 0.98, h));

  // Volcanic ash clouds backlit by setting sun
  vec2 cloudUv = vec2(p.x * 2.6 + uCamYaw * 1.4 + uTime * 0.025, p.y * 3.8 + 1.2);
  float c = fbm(cloudUv);
  float cMask = smoothstep(0.36, 0.78, c) * smoothstep(-0.08, 0.35, p.y);
  vec3 cloudDark = vec3(0.07, 0.04, 0.05);
  vec3 cloudRim = mix(vec3(1.0, 0.55, 0.22), vec3(1.0, 0.22, 0.06), uEnrage);
  vec3 cloudCol = mix(cloudRim * 0.9, cloudDark, smoothstep(0.35, 0.75, c));
  sky = mix(sky, cloudCol, cMask * 0.72);

  // Fiery low sun disk peeking through caldera haze
  vec2 sunUv = vec2(p.x + uCamYaw * 0.4 - 0.12, p.y - 0.28);
  float sd = length(sunUv * vec2(1.0, 1.55));
  float halo = exp(-sd * 3.6) * 0.55;
  float disk = smoothstep(0.18, 0.13, sd);
  vec3 sunCol = vec3(1.0, 0.72, 0.34);
  sky += sunCol * halo * (0.75 + 0.25 * uEnrage);
  sky = mix(sky, vec3(1.0, 0.92, 0.74), disk * 0.85);

  // Distant jagged caldera silhouette
  float ridge = 0.02 + fbm(vec2(p.x * 3.2 + uCamYaw * 1.8, 0.7)) * 0.24 - 0.12;
  float mMask = smoothstep(ridge + 0.015, ridge - 0.01, p.y);
  sky = mix(sky, vec3(0.05, 0.03, 0.04), mMask * 0.92);

  vec3 bloom = sunCol * (halo * 0.5 + disk * 0.7) + horizon * exp(-abs(p.y + 0.02) * 8.0) * 0.25;
  fragColor = vec4(clamp(sky, 0.0, 1.0), 1.0);
  fragBloom = vec4(clamp(bloom, 0.0, 1.0), 1.0);
}`;

const SHADOW_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
uniform mat4 uModel;
uniform mat4 uLightVP;
void main() {
  gl_Position = uLightVP * uModel * vec4(aPos, 1.0);
}`;

const SHADOW_FS = `#version 300 es
precision highp float;
void main() {}`;

const PBR_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNorm;
uniform mat4 uModel;
uniform mat4 uViewProj;
uniform mat4 uLightVP;
out vec3 vWorldPos;
out vec3 vObjPos;
out vec3 vNormal;
out vec4 vShadowCoord;
void main() {
  vObjPos = aPos;
  vec4 wp = uModel * vec4(aPos, 1.0);
  vWorldPos = wp.xyz;
  vNormal = normalize(mat3(uModel) * aNorm);
  vShadowCoord = uLightVP * wp;
  gl_Position = uViewProj * wp;
}`;

const PBR_FS = `#version 300 es
precision highp float;
in vec3 vWorldPos;
in vec3 vObjPos;
in vec3 vNormal;
in vec4 vShadowCoord;

uniform sampler2D uShadowMap;
uniform vec3 uEye;
uniform vec3 uSunDir;
uniform vec3 uBaseColor;
uniform vec3 uAccentColor;
uniform float uMatId;
uniform float uMetallic;
uniform float uRoughness;
uniform float uHeat;
uniform float uTime;
uniform float uAlpha;

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec4 fragBloom;

float hash31(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.yzx + 33.33);
  return fract((p.x + p.y) * p.z);
}

// Fast 3D Voronoi returning (F1, F2 - F1) for crisp dragon scales, stone cracks, and magma veins
vec2 voronoi3(vec3 x) {
  vec3 n = floor(x);
  vec3 f = fract(x);
  float d1 = 8.0, d2 = 8.0;
  for (int k = -1; k <= 1; k++) {
    for (int j = -1; j <= 1; j++) {
      for (int i = -1; i <= 1; i++) {
        vec3 g = vec3(float(i), float(j), float(k));
        vec3 o = vec3(hash31(n + g), hash31(n + g + 17.3), hash31(n + g + 41.7));
        vec3 r = g + o * 0.82 - f;
        float d = dot(r, r);
        if (d < d1) { d2 = d1; d1 = d; }
        else if (d < d2) { d2 = d; }
      }
    }
  }
  return vec2(sqrt(d1), sqrt(d2) - sqrt(d1));
}

float pbrShadow(vec4 sc, float ndl) {
  vec3 proj = sc.xyz / max(0.0001, sc.w);
  proj = proj * 0.5 + 0.5;
  if (proj.x < 0.0 || proj.x > 1.0 || proj.y < 0.0 || proj.y > 1.0 || proj.z > 1.0) return 0.0;
  float bias = max(0.0032 * (1.0 - ndl), 0.0012);
  vec2 texel = vec2(1.0 / 1024.0);
  float sh = 0.0;
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float depth = texture(uShadowMap, proj.xy + vec2(float(x), float(y)) * texel).r;
      sh += (proj.z - bias > depth) ? 1.0 : 0.0;
    }
  }
  return sh / 9.0;
}

vec3 perturbNormal(vec3 N, float h, float strength) {
  vec3 dPdx = dFdx(vWorldPos);
  vec3 dPdy = dFdy(vWorldPos);
  float dHdx = dFdx(h);
  float dHdy = dFdy(h);
  vec3 r1 = cross(dPdy, N);
  vec3 r2 = cross(N, dPdx);
  float det = dot(dPdx, r1);
  if (abs(det) < 1e-4) return N;
  vec3 grad = (sign(det) * (dHdx * r1 + dHdy * r2)) / max(abs(det), 0.01);
  // Clamp gradient strictly to prevent 2x2 quad blowups & white GGX sparkle noise
  float gLen = length(grad);
  if (gLen > 1.8) grad *= 1.8 / gLen;
  return normalize(N - clamp(strength, 0.0, 0.38) * grad);
}

void main() {
  vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 V = normalize(uEye - vWorldPos);
  vec3 L = normalize(uSunDir);

  vec3 albedo = uBaseColor;
  float rough = uRoughness;
  float metal = uMetallic;
  float ao = 1.0;
  vec3 emis = vec3(0.0);
  float sss = 0.0;

  if (uMatId < 0.5) {
    // 0: DRAGON SCALES (Clean sculpted overlapping dark-obsidian crimson scales + subtle molten veins)
    vec2 vor = voronoi3(vObjPos * 3.4);
    float ridge = smoothstep(0.02, 0.24, vor.y);
    float hump = (1.0 - smoothstep(0.0, 0.72, vor.x)) * ridge;
    N = perturbNormal(N, hump, 0.24);
    ao = mix(0.42, 1.0, ridge);
    vec3 crevice = uBaseColor * 0.38;
    vec3 scaleTop = mix(uBaseColor, uAccentColor, smoothstep(0.32, 0.90, 1.0 - vor.x));
    albedo = mix(crevice, scaleTop, ridge);
    rough = mix(0.76, 0.36, ridge);
    float magma = (1.0 - smoothstep(0.0, 0.075, vor.y)) * uHeat * (0.65 + 0.35 * sin(uTime * 4.5 + vObjPos.z * 3.0));
    emis = vec3(1.0, 0.30, 0.04) * magma * 1.15;
  } else if (uMatId < 1.5) {
    // 1: FORGED HUNTER STEEL (Brushed directional steel + subtle hammering + forge charge glow)
    vec2 vor = voronoi3(vObjPos * 6.5);
    float grain = sin(vObjPos.y * 42.0 + vObjPos.x * 10.0) * 0.5 + 0.5;
    N = perturbNormal(N, grain * 0.25 + vor.x * 0.15, 0.14);
    albedo = mix(uBaseColor * 0.86, uBaseColor * 1.14, smoothstep(0.0, 0.25, vor.y));
    rough = clamp(uRoughness + (grain - 0.5) * 0.10, 0.18, 0.52);
    if (uHeat > 0.02) {
      float edgeGlow = smoothstep(0.06, 0.22, abs(vObjPos.x));
      emis = uAccentColor * uHeat * (0.45 + edgeGlow * 1.15);
    }
  } else if (uMatId < 2.5) {
    // 2: HORN / BONE / GOLD TRIM (Clean striated growth rings)
    float bands = sin(vObjPos.z * 16.0 + vObjPos.y * 12.0 + sin(vObjPos.x * 6.0) * 0.8) * 0.5 + 0.5;
    N = perturbNormal(N, bands, 0.20);
    ao = mix(0.68, 1.0, bands);
    albedo = mix(uBaseColor * 0.72, uBaseColor * 1.15, bands);
    rough = mix(0.58, 0.36, bands);
  } else if (uMatId < 3.5) {
    // 3: WING LEATHER MEMBRANE (Rich dark crimson bat-leather + fiery backlit subsurface glow)
    vec2 vor = voronoi3(vObjPos * 2.2);
    float vein = 1.0 - smoothstep(0.0, 0.09, vor.y);
    N = perturbNormal(N, vein * 0.45 + vor.x * 0.15, 0.18);
    albedo = mix(uBaseColor, uBaseColor * 0.42, vein);
    sss = pow(max(dot(-V, L), 0.0), 3.0) * (1.0 - vein * 0.55) * 0.55 + 0.08 * (1.0 - vein);
    emis = vec3(0.88, 0.20, 0.04) * sss * (0.48 + uHeat * 0.45);
    rough = 0.72;
  } else if (uMatId < 4.5) {
    // 4: VOLCANIC BASALT ARENA FLOOR (Dark flagstones + glowing lava fissures mainly at outer rim)
    vec2 vor = voronoi3(vec3(vWorldPos.xz * 0.42, 0.2));
    float crack = 1.0 - smoothstep(0.0, 0.052, vor.y);
    float flatStone = smoothstep(0.0, 0.12, vor.y);
    N = perturbNormal(N, flatStone * 0.55, 0.18);
    ao = mix(0.32, 1.0, flatStone);
    float rDist = length(vWorldPos.xz);
    float rimLava = smoothstep(5.5, 13.5, rDist) * 0.85 + 0.08;
    float lavaMask = crack * rimLava * (0.76 + 0.24 * sin(uTime * 1.9 + vWorldPos.x * 0.55));
    albedo = mix(uBaseColor * 0.62, uBaseColor * 1.08, vor.x * 0.65);
    rough = mix(0.92, 0.72, flatStone);
    emis = vec3(1.0, 0.26, 0.04) * lavaMask * (1.25 + uHeat * 0.7);
  } else if (uMatId < 5.5) {
    // 5: EMISSIVE PLASMA / FIREBALL / FLAME / SLASH CRESCENT / RUNIC SHIELD
    float flicker = 0.82 + 0.18 * sin(uTime * 16.0 + vObjPos.x * 8.0 + vObjPos.y * 10.0);
    vec3 col = mix(uBaseColor, uAccentColor, 0.5 + 0.5 * sin(uTime * 8.0 + vObjPos.y * 4.0)) * flicker;
    fragColor = vec4(clamp(col * 1.35, 0.0, 1.0), uAlpha);
    fragBloom = vec4(clamp(col * 1.15, 0.0, 1.0), uAlpha);
    return;
  } else {
    // 6: ANCIENT BASALT PILLARS & VOLCANIC SPIRES (Moody shadowed stone, subtle ember rim only at base)
    vec2 vor = voronoi3(vObjPos * 0.75);
    float stone = smoothstep(0.0, 0.16, vor.y);
    N = perturbNormal(N, stone * 0.5, 0.16);
    ao = mix(0.45, 1.0, stone);
    albedo = mix(uBaseColor * 0.7, uBaseColor * 1.15, stone * 0.7);
    rough = 0.88;
    float baseGlow = exp(-max(0.0, vWorldPos.y) * 0.85) * 0.22;
    emis = vec3(0.95, 0.24, 0.04) * baseGlow;
  }

  // Cook-Torrance-inspired GGX PBR Lighting
  float ndl = max(dot(N, L), 0.0);
  float ndv = max(dot(N, V), 0.001);
  vec3 H = normalize(L + V);
  float ndh = max(dot(N, H), 0.0);
  float vdh = max(dot(V, H), 0.0);

  float a = max(0.05, rough * rough);
  float a2 = a * a;
  float denom = ndh * ndh * (a2 - 1.0) + 1.0;
  float D = a2 / (3.14159 * denom * denom + 1e-5);
  float k = (rough + 1.0);
  k = (k * k) / 8.0;
  float G = (ndv / (ndv * (1.0 - k) + k)) * (ndl / (ndl * (1.0 - k) + k));
  vec3 F0 = mix(vec3(0.04), albedo, metal);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
  vec3 spec = (D * G * F) / max(0.001, 4.0 * ndv * ndl);

  float shadow = pbrShadow(vShadowCoord, ndl);
  vec3 sunColor = vec3(1.0, 0.78, 0.56) * 2.15;
  vec3 kD = (1.0 - F) * (1.0 - metal);
  vec3 direct = (kD * albedo / 3.14159 + spec) * sunColor * ndl * (1.0 - shadow * 0.72);

  // Warm lava under-fill bounce + cool twilight sky hemisphere ambient
  float hemi = N.y * 0.5 + 0.5;
  vec3 lavaBounce = vec3(0.95, 0.28, 0.08) * (1.0 - hemi) * 0.36;
  vec3 skyFill = vec3(0.28, 0.32, 0.48) * hemi * 0.42;
  vec3 ambient = (skyFill + lavaBounce) * albedo * ao;

  // Dramatic backlit rim highlight
  float rim = pow(1.0 - ndv, 3.0);
  vec3 rimCol = mix(vec3(1.0, 0.52, 0.22), vec3(0.55, 0.72, 1.0), 0.35) * rim * (0.48 + metal * 0.35);

  vec3 col = ambient + direct + rimCol + emis;

  // Aerial caldera distance fog
  float camDist = length(uEye - vWorldPos);
  float fog = smoothstep(14.0, 46.0, camDist);
  vec3 fogCol = vec3(0.32, 0.14, 0.09);
  col = mix(col, fogCol, fog * 0.75);

  vec3 bloom = emis * 0.95 + max(vec3(0.0), col - vec3(0.92)) * 0.6;
  fragColor = vec4(clamp(col, 0.0, 1.0), uAlpha);
  fragBloom = vec4(clamp(bloom, 0.0, 1.0), uAlpha);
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
vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}
void main() {
  vec3 col = texture(uScene, vUv).rgb + texture(uBloom, vUv).rgb * uBloomStrength;
  col = aces(col * 1.15);
  vec2 d = (vUv - 0.5) * vec2(1.12, 1.06);
  col *= mix(0.72, 1.0, 1.0 - smoothstep(0.45, 0.98, dot(d, d) * 1.18));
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
    const info = gl.getShaderInfoLog(sh) || 'shader error';
    gl.deleteShader(sh);
    throw new Error(`Wyvern WebGL2 shader compile failed: ${info}`);
  }
  return sh;
}

function createProgram(gl, vsSrc, fsSrc) {
  const vs = compileShader(gl, gl.VERTEX_SHADER, vsSrc);
  const fs = compileShader(gl, gl.FRAGMENT_SHADER, fsSrc);
  const p = gl.createProgram();
  gl.attachShader(p, vs);
  gl.attachShader(p, fs);
  gl.linkProgram(p);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    const info = gl.getProgramInfoLog(p) || 'link error';
    gl.deleteProgram(p);
    throw new Error(`Wyvern WebGL2 link failed: ${info}`);
  }
  return p;
}

function uploadMesh(gl, mesh) {
  const vao = gl.createVertexArray();
  gl.bindVertexArray(vao);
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
  gl.bindVertexArray(null);
  return { vao, count: mesh.indices.length, posBuf, normBuf, idxBuf };
}

function createColorTex(gl, w, h) {
  const t = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, t);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  return t;
}

/**
 * Create the WYVERN HUNT 3D WebGL2 PBR + Shadow + Bloom renderer.
 */
export function createWyvernHuntRenderer(canvas) {
  const gl = canvas.getContext('webgl2', {
    antialias: true,
    alpha: false,
    depth: true,
    powerPreference: 'high-performance',
    preserveDrawingBuffer: false,
  });
  if (!gl) throw new Error('WebGL2 is not available in this browser.');

  const skyProg = createProgram(gl, FULLSCREEN_VS, CALDERA_SKY_FS);
  const shadowProg = createProgram(gl, SHADOW_VS, SHADOW_FS);
  const pbrProg = createProgram(gl, PBR_VS, PBR_FS);
  const blurProg = createProgram(gl, FULLSCREEN_VS, BLUR_FS);
  const compProg = createProgram(gl, FULLSCREEN_VS, COMPOSITE_FS);

  const uSky = {
    time: gl.getUniformLocation(skyProg, 'uTime'),
    camYaw: gl.getUniformLocation(skyProg, 'uCamYaw'),
    enrage: gl.getUniformLocation(skyProg, 'uEnrage'),
  };
  const uSh = {
    model: gl.getUniformLocation(shadowProg, 'uModel'),
    lightVP: gl.getUniformLocation(shadowProg, 'uLightVP'),
  };
  const uPbr = {
    model: gl.getUniformLocation(pbrProg, 'uModel'),
    viewProj: gl.getUniformLocation(pbrProg, 'uViewProj'),
    lightVP: gl.getUniformLocation(pbrProg, 'uLightVP'),
    shadowMap: gl.getUniformLocation(pbrProg, 'uShadowMap'),
    eye: gl.getUniformLocation(pbrProg, 'uEye'),
    sunDir: gl.getUniformLocation(pbrProg, 'uSunDir'),
    baseColor: gl.getUniformLocation(pbrProg, 'uBaseColor'),
    accentColor: gl.getUniformLocation(pbrProg, 'uAccentColor'),
    matId: gl.getUniformLocation(pbrProg, 'uMatId'),
    metallic: gl.getUniformLocation(pbrProg, 'uMetallic'),
    roughness: gl.getUniformLocation(pbrProg, 'uRoughness'),
    heat: gl.getUniformLocation(pbrProg, 'uHeat'),
    time: gl.getUniformLocation(pbrProg, 'uTime'),
    alpha: gl.getUniformLocation(pbrProg, 'uAlpha'),
  };
  const uBlur = {
    tex: gl.getUniformLocation(blurProg, 'uTex'),
    dir: gl.getUniformLocation(blurProg, 'uDir'),
  };
  const uComp = {
    scene: gl.getUniformLocation(compProg, 'uScene'),
    bloom: gl.getUniformLocation(compProg, 'uBloom'),
    bloomStrength: gl.getUniformLocation(compProg, 'uBloomStrength'),
  };

  // Upload all richly sculpted programmatic 3D models once
  const meshes = {
    wyvernSkull: uploadMesh(gl, buildWyvernSkullMesh()),
    wyvernJaw: uploadMesh(gl, buildWyvernJawMesh()),
    wyvernTorso: uploadMesh(gl, buildWyvernTorsoMesh()),
    wyvernVert: uploadMesh(gl, buildWyvernVertebraMesh()),
    wyvernMace: uploadMesh(gl, buildWyvernTailMaceMesh()),
    wyvernWingBone: uploadMesh(gl, buildWyvernWingBoneMesh()),
    wyvernWingMembrane: uploadMesh(gl, buildWyvernWingMembraneMesh()),
    wyvernClaw: uploadMesh(gl, buildWyvernClawMesh()),
    wyvernLeg: uploadMesh(gl, buildLoftedTube([
      { c: [0, -0.5, 0], rx: 0.22, ry: 0.24, ridgeAmp: 0.08, ridgeFreq: 6 },
      { c: [0, 0.0, 0], rx: 0.34, ry: 0.36, ridgeAmp: 0.10, ridgeFreq: 6 },
      { c: [0, 0.5, 0], rx: 0.42, ry: 0.46, ridgeAmp: 0.08, ridgeFreq: 6 },
    ], 12)),
    hunterHelm: uploadMesh(gl, buildHunterHelmMesh()),
    hunterTorso: uploadMesh(gl, buildHunterTorsoMesh()),
    hunterPauldron: uploadMesh(gl, buildHunterPauldronMesh()),
    hunterLimb: uploadMesh(gl, buildHunterLimbArmorMesh()),
    greatblade: uploadMesh(gl, buildGreatbladeMesh()),
    shield: uploadMesh(gl, buildRunicShieldMesh()),
    pillar: uploadMesh(gl, buildRuinedPillarMesh()),
    spire: uploadMesh(gl, buildVolcanicSpireMesh()),
    slashArc: uploadMesh(gl, buildSlashArcMesh(2.35, 0.72, 2.25, 24)),
    sphere: uploadMesh(gl, buildSphereMesh(10, 14)),
    floor: uploadMesh(gl, buildFloorDiskMesh(22, 56)),
  };

  // Dynamic billowing Hunter Cape mesh (6 rows x 5 cols)
  const CAPE_ROWS = 6, CAPE_COLS = 5;
  const capeVerts = new Float32Array(CAPE_ROWS * CAPE_COLS * 3);
  const capeNorms = new Float32Array(CAPE_ROWS * CAPE_COLS * 3);
  const capeIdx = [];
  for (let r = 0; r < CAPE_ROWS - 1; r++) {
    for (let c = 0; c < CAPE_COLS - 1; c++) {
      const a = r * CAPE_COLS + c;
      const b = a + CAPE_COLS;
      capeIdx.push(a, b, a + 1, a + 1, b, b + 1);
    }
  }
  const capeVao = gl.createVertexArray();
  const capePosBuf = gl.createBuffer();
  const capeNormBuf = gl.createBuffer();
  const capeIdxBuf = gl.createBuffer();
  gl.bindVertexArray(capeVao);
  gl.bindBuffer(gl.ARRAY_BUFFER, capePosBuf);
  gl.bufferData(gl.ARRAY_BUFFER, capeVerts.byteLength, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, capeNormBuf);
  gl.bufferData(gl.ARRAY_BUFFER, capeNorms.byteLength, gl.DYNAMIC_DRAW);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, capeIdxBuf);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(capeIdx), gl.STATIC_DRAW);
  gl.bindVertexArray(null);
  const capeMesh = { vao: capeVao, count: capeIdx.length };

  const emptyVao = gl.createVertexArray();

  // Environment placement
  const pillars = Array.from({ length: 8 }, (_, i) => {
    const a = (i / 8) * Math.PI * 2 + 0.35;
    const rad = 11.4 + (i % 2) * 0.8;
    return { x: Math.cos(a) * rad, z: Math.sin(a) * rad, rotY: -a, scaleY: 0.78 + (i % 3) * 0.24 };
  });
  const spires = Array.from({ length: 12 }, (_, i) => {
    const a = (i / 12) * Math.PI * 2 + 0.12;
    const rad = 24 + (i % 3) * 5;
    return { x: Math.cos(a) * rad, z: Math.sin(a) * rad, rotY: i * 1.1, scale: 0.85 + (i % 4) * 0.35 };
  });
  const embers = Array.from({ length: 48 }, (_, i) => ({
    x: ((i * 67) % 100) / 100 * 18 - 9,
    y: ((i * 29) % 100) / 100 * 6,
    z: ((i * 43) % 100) / 100 * 18 - 9,
    sp: 0.8 + (i % 5) * 0.25,
    ph: i * 0.91,
  }));

  // Shadow map (1024x1024 DEPTH_COMPONENT24)
  const SHADOW_SIZE = 1024;
  const shadowTex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, shadowTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE, 0, gl.DEPTH_COMPONENT, gl.UNSIGNED_INT, null);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const shadowFbo = gl.createFramebuffer();
  gl.bindFramebuffer(gl.FRAMEBUFFER, shadowFbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, shadowTex, 0);
  gl.drawBuffers([gl.NONE]);
  gl.readBuffer(gl.NONE);
  gl.bindFramebuffer(gl.FRAMEBUFFER, null);

  let width = 0, height = 0, bloomW = 0, bloomH = 0;
  let mainFbo = null, sceneTex = null, bloomTex = null, depthRb = null;
  let ppFbo = [null, null], ppTex = [null, null];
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
    width = nw; height = nh;
    canvas.width = nw; canvas.height = nh;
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
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error('MRT incomplete');
      bloomW = Math.max(2, Math.floor(width * 0.25));
      bloomH = Math.max(2, Math.floor(height * 0.25));
      for (let i = 0; i < 2; i++) {
        ppTex[i] = createColorTex(gl, bloomW, bloomH);
        ppFbo[i] = gl.createFramebuffer();
        gl.bindFramebuffer(gl.FRAMEBUFFER, ppFbo[i]);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, ppTex[i], 0);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      useBloom = true;
    } catch {
      destroyFbos();
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      useBloom = false;
    }
  }

  function updateCape(shL, shR, tSec, wind = 1.0) {
    const mid = v3Scale(v3Add(shL, shR), 0.5);
    const right = v3Norm(v3Sub(shR, shL));
    const back = v3Norm(v3Cross([0, 1, 0], right));
    for (let r = 0; r < CAPE_ROWS; r++) {
      const v = r / (CAPE_ROWS - 1);
      for (let c = 0; c < CAPE_COLS; c++) {
        const u = c / (CAPE_COLS - 1) - 0.5;
        const spread = 0.24 + v * 0.26;
        const flutter = Math.sin(tSec * 6.5 - v * 4.2 + u * 2.5) * 0.14 * v * wind;
        const backOff = 0.18 + v * 0.52 + flutter;
        const dropY = -v * 0.92;
        const idx = (r * CAPE_COLS + c) * 3;
        capeVerts[idx + 0] = mid[0] + right[0] * (u * 2 * spread) + back[0] * backOff;
        capeVerts[idx + 1] = mid[1] + dropY;
        capeVerts[idx + 2] = mid[2] + right[2] * (u * 2 * spread) + back[2] * backOff;
        capeNorms[idx + 0] = back[0];
        capeNorms[idx + 1] = 0.25;
        capeNorms[idx + 2] = back[2];
      }
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, capePosBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, capeVerts);
    gl.bindBuffer(gl.ARRAY_BUFFER, capeNormBuf);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, capeNorms);
  }

  function buildDrawList(state, tSec) {
    const list = [];
    const wyv = state.wyvern || { x: 0, z: -2.6, yaw: 0, state: 'prowl', enrage: 0, hitFlash: 0, chargeGlow: 0 };
    const heat = clamp((wyv.enrage ?? 0) * 0.65 + (wyv.chargeGlow ?? 0) * 0.85, 0, 1.3);
    const scaleBase = wyv.hitFlash > 0.05 ? [0.78, 0.22, 0.14] : [0.16, 0.065, 0.06];
    const scaleAccent = [0.46, 0.13, 0.07];

    // 1. WYVERN RIG (Towering ~4.5m tall, ~9.2m wingspan)
    const breathe = Math.sin(tSec * (wyv.enrage ? 4.2 : 2.1)) * 0.10;
    const isStagger = wyv.state === 'stagger';
    const isRoar = wyv.state === 'breath' || wyv.state === 'fireball';
    const bodyY = (isStagger ? 1.55 : 2.65) + breathe + (wyv.jumpY ?? 0);
    const bodyPitch = isStagger ? 0.36 : (isRoar ? -0.22 : 0.08) + Math.sin(tSec * 1.4) * 0.04;
    const rootM = makeMat4TRS([wyv.x, bodyY, wyv.z], [bodyPitch, wyv.yaw, 0]);
    list.push({ mesh: meshes.wyvernTorso, model: rootM, matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.22, rough: 0.42, heat });

    // Wing flapping (phase-lagged majestic beat)
    const flapFreq = wyv.state === 'lunge' ? 5.6 : (wyv.enrage ? 3.2 : 1.9);
    const flapA = isStagger ? -0.45 : (0.36 + Math.sin(tSec * flapFreq) * 0.46);
    for (const s of [-1, 1]) {
      const shM = m4Mul(rootM, makeMat4TRS([s * 0.90, 0.34, 0.46], [0.10, s * -0.18, s * flapA], [s, 1, 1]));
      list.push({ mesh: meshes.wyvernWingBone, model: shM, matId: 2, base: [0.34, 0.24, 0.18], accent: [0.6, 0.4, 0.2], metal: 0.1, rough: 0.55, heat: 0, doubleSided: s < 0 });
      list.push({ mesh: meshes.wyvernWingMembrane, model: shM, matId: 3, base: [0.34, 0.08, 0.06], accent: [0.76, 0.22, 0.06], metal: 0.04, rough: 0.68, heat, doubleSided: true });
    }

    // 5-segment S-curved dragon neck + horned skull + hinged roaring jaw
    let neckAnchor = [wyv.x, bodyY + 0.32, wyv.z + 1.38];
    const neckPitch = isStagger ? 0.52 : (isRoar ? -0.35 : -0.12);
    const neckYaw = Math.sin(tSec * 1.15) * 0.18;
    for (let i = 0; i < 5; i++) {
      const frac = i / 4;
      const dx = Math.sin(neckYaw + frac * 0.4) * 0.14;
      const dy = (isStagger ? -0.22 : (0.32 - frac * 0.14));
      const dz = 0.52;
      const next = v3Add(neckAnchor, [dx, dy, dz]);
      const mid = v3Scale(v3Add(neckAnchor, next), 0.5);
      const s = 1.0 - frac * 0.22;
      list.push({
        mesh: meshes.wyvernVert,
        model: makeMat4TRS(mid, [neckPitch * (1 - frac * 0.4), neckYaw, 0], [s, s, 0.72]),
        matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.2, rough: 0.42, heat,
      });
      neckAnchor = next;
    }
    const skullM = makeMat4TRS(neckAnchor, [isStagger ? 0.35 : (isRoar ? -0.25 : 0.10), neckYaw * 0.7, 0], [1.05, 1.05, 1.05]);
    list.push({ mesh: meshes.wyvernSkull, model: skullM, matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.25, rough: 0.38, heat });
    const jawOpen = isRoar ? 0.58 : (isStagger ? 0.38 : 0.12 + Math.sin(tSec * 2.5) * 0.06);
    const jawM = m4Mul(skullM, makeMat4TRS([0, -0.06, 0.08], [jawOpen, 0, 0]));
    list.push({ mesh: meshes.wyvernJaw, model: jawM, matId: 2, base: [0.30, 0.18, 0.15], accent: [0.65, 0.35, 0.2], metal: 0.18, rough: 0.48, heat });

    // Glowing amber slit eyes + molten throat glow
    for (const s of [-1, 1]) {
      list.push({
        mesh: meshes.sphere,
        model: m4Mul(skullM, makeMat4TRS([s * 0.21, 0.13, 0.14], [0, 0, 0], [0.055, 0.040, 0.075])),
        matId: 5, base: [1.0, 0.78, 0.18], accent: [1.0, 0.28, 0.06], metal: 0, rough: 0.1, heat: 1, noShadow: true,
      });
    }
    if (isRoar || wyv.chargeGlow > 0.15) {
      list.push({
        mesh: meshes.sphere,
        model: m4Mul(skullM, makeMat4TRS([0, -0.04, 0.48], [0, 0, 0], [0.16, 0.12, 0.22])),
        matId: 5, base: [1.0, 0.46, 0.08], accent: [1.0, 0.92, 0.42], metal: 0, rough: 0.1, heat: 1, noShadow: true,
      });
    }

    // 7-segment whipping spiked tail + heavy tail mace
    let tailAnchor = [wyv.x, bodyY - 0.10, wyv.z - 1.62];
    const whipSpeed = wyv.enrage ? 3.5 : 1.9;
    for (let i = 0; i < 7; i++) {
      const f = i / 6;
      const sway = Math.sin(tSec * whipSpeed - f * 3.2) * (0.35 + f * 0.48);
      const next = [tailAnchor[0] + sway * 0.55, Math.max(0.45, tailAnchor[1] - 0.16 + f * 0.12), tailAnchor[2] - 0.62];
      const mid = v3Scale(v3Add(tailAnchor, next), 0.5);
      const s = 1.0 - f * 0.42;
      list.push({
        mesh: meshes.wyvernVert,
        model: makeMat4TRS(mid, [0.06, -sway * 0.4, 0], [s, s, 0.85]),
        matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.22, rough: 0.44, heat,
      });
      tailAnchor = next;
    }
    list.push({
      mesh: meshes.wyvernMace,
      model: makeMat4TRS(tailAnchor, [0.15, Math.sin(tSec * whipSpeed - 3.2) * 0.6, 0], [0.95, 0.95, 0.95]),
      matId: 2, base: [0.28, 0.22, 0.20], accent: [0.75, 0.35, 0.15], metal: 0.35, rough: 0.46, heat,
    });

    // Digitigrade muscular legs & razor claws planted cleanly on basalt stone
    for (const s of [-1, 1]) {
      const hip = [wyv.x + s * 0.78, bodyY - 0.24, wyv.z - 0.75];
      const knee = [wyv.x + s * 1.12, bodyY * 0.52, wyv.z - 0.35];
      const foot = [wyv.x + s * 1.18, 0.04, wyv.z - 0.42];
      list.push({ mesh: meshes.wyvernLeg, model: m4Segment(hip, knee, 0.62, 0.54), matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.18, rough: 0.44, heat });
      list.push({ mesh: meshes.wyvernLeg, model: m4Segment(knee, [foot[0], foot[1] + 0.18, foot[2]], 0.42, 0.38), matId: 0, base: scaleBase, accent: scaleAccent, metal: 0.18, rough: 0.44, heat });
      list.push({ mesh: meshes.wyvernClaw, model: makeMat4TRS(foot, [0, s * -0.18, 0]), matId: 2, base: [0.36, 0.28, 0.22], accent: [0.6, 0.4, 0.2], metal: 0.12, rough: 0.52, heat: 0 });
    }

    // 2. HUNTER RIG (Standing at z = +3.3 facing the Wyvern at -Z)
    const hunterOffset = state.hunterOffset || [0, 0, 3.3];
    const sk = state.hunterSkeleton;
    if (sk && sk.length >= 17) {
      const hPos = (i) => [hunterOffset[0] + sk[i].x, sk[i].y, hunterOffset[2] - sk[i].z];
      const lSh = hPos(5), rSh = hPos(6), lEl = hPos(7), rEl = hPos(8);
      const lWr = hPos(9), rWr = hPos(10), lHip = hPos(11), rHip = hPos(12);
      const lKn = hPos(13), rKn = hPos(14), lAn = hPos(15), rAn = hPos(16);
      const nose = hPos(0);
      const shMid = v3Scale(v3Add(lSh, rSh), 0.5);
      const hipMid = v3Scale(v3Add(lHip, rHip), 0.5);
      const torsoCenter = v3Scale(v3Add(shMid, hipMid), 0.5);
      // Mirror hunter orientation so back/armor faces player camera and Greatblade faces Wyvern (-Z)
      const xAxis = v3Norm(v3Sub(rSh, lSh));
      const yAxis = v3Norm(v3Sub(shMid, hipMid));
      const zAxis = v3Norm(v3Cross(xAxis, yAxis));
      // Rotate 180 deg around Y ([-x, y, -z]) keeping det=+1 so Hunter faces the Wyvern (-Z)
      const invX = v3Scale(xAxis, -1);
      const invZ = v3Scale(zAxis, -1);
      const torsoM = m4BasisPos(torsoCenter, invX, yAxis, invZ, [1.05, 1.05, 1.05]);

      const armorBase = [0.22, 0.24, 0.28];
      const steelBright = [0.76, 0.78, 0.84];
      const goldTrim = [0.85, 0.62, 0.26];
      const chargeHeat = clamp(state.chargeLevel ?? 0, 0, 1.5);
      const bladeAccent = chargeHeat > 0.85 ? [1.0, 0.88, 0.28] : (chargeHeat > 0.4 ? [1.0, 0.34, 0.12] : [1.0, 0.62, 0.22]);

      list.push({ mesh: meshes.hunterTorso, model: torsoM, matId: 0, base: armorBase, accent: [0.52, 0.22, 0.14], metal: 0.72, rough: 0.34, heat: 0 });
      list.push({ mesh: meshes.hunterPauldron, model: makeMat4TRS(lSh, [0, Math.PI, 0], [-1, 1, 1]), matId: 1, base: [0.46, 0.42, 0.38], accent: goldTrim, metal: 0.88, rough: 0.28, heat: 0, doubleSided: true });
      list.push({ mesh: meshes.hunterPauldron, model: makeMat4TRS(rSh, [0, Math.PI, 0], [1, 1, 1]), matId: 1, base: [0.46, 0.42, 0.38], accent: goldTrim, metal: 0.88, rough: 0.28, heat: 0 });

      const limbs = [
        [lSh, lEl, 0.088], [lEl, lWr, 0.072],
        [rSh, rEl, 0.088], [rEl, rWr, 0.072],
        [lHip, lKn, 0.11], [lKn, lAn, 0.088],
        [rHip, rKn, 0.11], [rKn, rAn, 0.088],
      ];
      for (const [a, b, r] of limbs) {
        list.push({ mesh: meshes.hunterLimb, model: m4Segment(a, b, r, r), matId: 1, base: [0.34, 0.34, 0.38], accent: goldTrim, metal: 0.82, rough: 0.30, heat: 0 });
      }
      // Dragonscale Greathelm (det=+1 facing Wyvern -Z)
      list.push({ mesh: meshes.hunterHelm, model: m4BasisPos(v3Add(nose, [0, 0.04, 0]), invX, yAxis, invZ), matId: 2, base: goldTrim, accent: [0.85, 0.55, 0.22], metal: 0.78, rough: 0.32, heat: 0 });

      // Dynamic billowing crimson-ember hunter cape!
      updateCape(lSh, rSh, tSec, 1.0 + (state.slashFlash ?? 0) * 1.4);
      list.push({ mesh: capeMesh, model: m4Identity(), matId: 3, base: [0.58, 0.11, 0.10], accent: [0.85, 0.28, 0.12], metal: 0.05, rough: 0.75, heat: chargeHeat * 0.25, doubleSided: true });

      // Massive serrated GREATBLADE wielded in right hand (verify det=+1)
      const slashAng = (state.slashAnim ?? 0) * 2.15;
      const bladeDir = v3Norm(v3Add(v3Sub(rWr, rEl), [0, 0.35 - Math.sin(slashAng) * 0.9, -0.85]));
      const bladeX = v3Norm(v3Cross([0, 1, 0], bladeDir));
      const bladeZ = v3Cross(bladeX, bladeDir);
      const bladeM = m4BasisPos(rWr, bladeX, bladeDir, bladeZ, [1.05, 1.08, 1.05]);
      list.push({ mesh: meshes.greatblade, model: bladeM, matId: 1, base: steelBright, accent: bladeAccent, metal: 0.94, rough: 0.20, heat: chargeHeat });

      // Runic Aegis Guard Shield on left arm
      if (state.guarding) {
        const shieldM = makeMat4TRS(v3Add(shMid, [0, 0.08, -0.68]), [0, Math.PI, 0], [1.45, 1.35, 1.2]);
        list.push({ mesh: meshes.shield, model: shieldM, matId: 5, base: [0.22, 0.85, 1.0], accent: [0.95, 0.98, 1.0], metal: 0.2, rough: 0.1, heat: 1, alpha: 0.65, doubleSided: true, noShadow: true });
      }
      // Blazing 3D Slash Crescent Wave
      if ((state.slashFlash ?? 0) > 0.02) {
        const sf = state.slashFlash;
        const sm = makeMat4TRS([hunterOffset[0], 1.55, hunterOffset[2] - 1.35], [0.22, -Math.PI * 0.5 + (1 - sf) * 0.8, 0.35], [1.1 + (1 - sf) * 0.55, 1, 1.1 + (1 - sf) * 0.55]);
        list.push({ mesh: meshes.slashArc, model: sm, matId: 5, base: bladeAccent, accent: [1.0, 0.98, 0.85], metal: 0, rough: 0.1, heat: 1, alpha: sf, doubleSided: true, noShadow: true });
      }
    }

    // 3. ENVIRONMENT (Volcanic Basalt Arena Floor, Moody Ancient Pillars, Dark Caldera Spires)
    list.push({ mesh: meshes.floor, model: m4Identity(), matId: 4, base: [0.14, 0.12, 0.12], accent: [0.28, 0.16, 0.11], metal: 0.06, rough: 0.86, heat: wyv.enrage ?? 0, noShadow: true });
    for (const p of pillars) {
      list.push({
        mesh: meshes.pillar,
        model: makeMat4TRS([p.x, 0, p.z], [0, p.rotY, 0], [1, p.scaleY, 1]),
        matId: 6, base: [0.19, 0.16, 0.16], accent: [0.30, 0.20, 0.16], metal: 0.06, rough: 0.88, heat: 0.0,
      });
    }
    for (const sp of spires) {
      list.push({
        mesh: meshes.spire,
        model: makeMat4TRS([sp.x, -1.0, sp.z], [0, sp.rotY, 0], [sp.scale, sp.scale, sp.scale]),
        matId: 6, base: [0.10, 0.08, 0.09], accent: [0.18, 0.11, 0.09], metal: 0.04, rough: 0.94, heat: 0.0, noShadow: true,
      });
    }

    // 4. FX (Rising Embers, Fireballs, Breath Stream, Sparks)
    for (const e of embers) {
      const ey = (e.y + tSec * e.sp) % 6.2;
      const ex = e.x + Math.sin(tSec * 1.4 + e.ph) * 0.45;
      list.push({ mesh: meshes.sphere, model: makeMat4TRS([ex, ey, e.z], [0, 0, 0], [0.045, 0.045, 0.045]), matId: 5, base: [1.0, 0.56, 0.14], accent: [1.0, 0.92, 0.45], metal: 0, rough: 0.1, heat: 1, noShadow: true });
    }
    for (const fb of (state.fireballs || [])) {
      list.push({ mesh: meshes.sphere, model: makeMat4TRS([fb.x, fb.y, fb.z], [0, 0, 0], [fb.r, fb.r, fb.r]), matId: 5, base: [1.0, 0.34, 0.06], accent: [1.0, 0.95, 0.42], metal: 0, rough: 0.1, heat: 1, noShadow: true });
    }
    for (const pt of (state.particles || [])) {
      const a = Math.max(0.05, 1 - pt.age / pt.life);
      list.push({ mesh: meshes.sphere, model: makeMat4TRS([pt.x, pt.y, pt.z], [0, 0, 0], [pt.size * a, pt.size * a, pt.size * a]), matId: 5, base: pt.color, accent: [1.0, 0.96, 0.72], metal: 0, rough: 0.1, heat: 1, noShadow: true });
    }
    return list;
  }

  function render(state = {}) {
    const tSec = state.timeSec ?? performance.now() * 0.001;
    const camPreset = state.cameraPreset || 'hunt';
    const orbitYaw = state.orbitYaw ?? 0;
    const orbitPitch = state.orbitPitch ?? 0.12;
    const orbitZoom = state.orbitZoom ?? 1.0;
    const shake = state.shake ?? 0;
    const sx = shake > 0.005 ? (Math.random() - 0.5) * shake : 0;
    const sy = shake > 0.005 ? (Math.random() - 0.5) * shake : 0;

    let eye, target;
    if (camPreset === 'cinematic') {
      const a = orbitYaw + 0.95 + Math.sin(tSec * 0.22) * 0.18;
      const d = 10.6 * orbitZoom;
      target = [0, 1.9, 0.2];
      eye = [Math.sin(a) * d + sx, 3.2 + orbitPitch * 4.5 + sy, Math.cos(a) * d];
    } else if (camPreset === 'close') {
      const a = orbitYaw + 0.36;
      const d = 6.2 * orbitZoom;
      target = [0, 2.3, -1.6];
      eye = [Math.sin(a) * d + sx, 2.6 + orbitPitch * 3.0 + sy, target[2] + Math.cos(a) * d];
    } else {
      // Iconic Monster-Hunter over-the-shoulder battle view showing FULL towering Wyvern + Hunter!
      const a = orbitYaw + 0.42;
      const d = 6.2 * orbitZoom;
      target = [0.0 + sx * 0.3, 2.35 + sy * 0.3, -1.2];
      eye = [Math.sin(a) * d + sx, 2.85 + orbitPitch * 3.5 + sy, 3.6 + Math.cos(a) * d * 0.72];
    }

    const sunDir = v3Norm([0.52, 0.62, 0.42]);
    const lightVP = m4Mul(
      m4Ortho(-14, 14, -14, 14, 2, 42),
      m4LookAt(v3Scale(sunDir, 22), [0, 1.2, -0.5]),
    );
    const viewProj = m4Mul(
      m4Perspective((52 * Math.PI) / 180, width / Math.max(1, height), 0.15, 90.0),
      m4LookAt(eye, target),
    );

    const drawList = buildDrawList(state, tSec);

    // PASS 0: 1024x1024 Directional Shadow Map
    gl.bindFramebuffer(gl.FRAMEBUFFER, shadowFbo);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.8, 3.0);
    gl.useProgram(shadowProg);
    gl.uniformMatrix4fv(uSh.lightVP, false, lightVP);
    for (const item of drawList) {
      if (item.noShadow || item.doubleSided) continue;
      gl.bindVertexArray(item.mesh.vao);
      gl.uniformMatrix4fv(uSh.model, false, item.model);
      gl.drawElements(gl.TRIANGLES, item.mesh.count, gl.UNSIGNED_SHORT, 0);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // PASS 1: MRT PBR Main Scene
    gl.bindFramebuffer(gl.FRAMEBUFFER, useBloom ? mainFbo : null);
    gl.viewport(0, 0, width, height);
    gl.clearColor(0, 0, 0, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // 1a. Volcanic Caldera Sky
    gl.disable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(skyProg);
    gl.uniform1f(uSky.time, tSec);
    gl.uniform1f(uSky.camYaw, orbitYaw);
    gl.uniform1f(uSky.enrage, state.wyvern?.enrage ?? 0);
    gl.bindVertexArray(emptyVao);
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    // 1b. Opaque PBR Geometry
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.useProgram(pbrProg);
    gl.uniformMatrix4fv(uPbr.viewProj, false, viewProj);
    gl.uniformMatrix4fv(uPbr.lightVP, false, lightVP);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, shadowTex);
    gl.uniform1i(uPbr.shadowMap, 0);
    gl.uniform3fv(uPbr.eye, eye);
    gl.uniform3fv(uPbr.sunDir, sunDir);
    gl.uniform1f(uPbr.time, tSec);

    const drawItem = (item) => {
      if (item.doubleSided) gl.disable(gl.CULL_FACE);
      else gl.enable(gl.CULL_FACE);
      gl.bindVertexArray(item.mesh.vao);
      gl.uniformMatrix4fv(uPbr.model, false, item.model);
      gl.uniform3fv(uPbr.baseColor, item.base);
      gl.uniform3fv(uPbr.accentColor, item.accent);
      gl.uniform1f(uPbr.matId, item.matId);
      gl.uniform1f(uPbr.metallic, item.metal);
      gl.uniform1f(uPbr.roughness, item.rough);
      gl.uniform1f(uPbr.heat, item.heat ?? 0);
      gl.uniform1f(uPbr.alpha, item.alpha ?? 1.0);
      gl.drawElements(gl.TRIANGLES, item.mesh.count, gl.UNSIGNED_SHORT, 0);
    };

    for (const item of drawList) {
      if ((item.alpha ?? 1.0) >= 0.99) drawItem(item);
    }

    // 1c. Translucent FX (Runic Shield, Slash Crescent)
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.depthMask(false);
    for (const item of drawList) {
      if ((item.alpha ?? 1.0) < 0.99) drawItem(item);
    }
    gl.depthMask(true);
    gl.disable(gl.BLEND);
    gl.disable(gl.CULL_FACE);

    if (!useBloom) return;

    // PASS 2: Quarter-res Bloom Blur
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
      gl.uniform1i(uBlur.tex, 0);
      gl.uniform2f(uBlur.dir, p.dx, p.dy);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }

    // PASS 3: ACES Filmic Composite
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, width, height);
    gl.useProgram(compProg);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.uniform1i(uComp.scene, 0);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, ppTex[1]);
    gl.uniform1i(uComp.bloom, 1);
    gl.uniform1f(uComp.bloomStrength, 0.85 + (state.bloomBoost ?? 0));
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  return {
    resize,
    render,
    getCanvas: () => canvas,
    getMeshStats: () => Object.fromEntries(
      Object.entries(meshes).map(([k, m]) => [k, { triangles: Math.round(m.count / 3) }]),
    ),
    dispose() {
      destroyFbos();
      gl.deleteFramebuffer(shadowFbo);
      gl.deleteTexture(shadowTex);
      Object.values(meshes).forEach((m) => {
        gl.deleteVertexArray(m.vao);
        gl.deleteBuffer(m.posBuf);
        gl.deleteBuffer(m.normBuf);
        gl.deleteBuffer(m.idxBuf);
      });
      gl.deleteVertexArray(capeVao);
      gl.deleteBuffer(capePosBuf);
      gl.deleteBuffer(capeNormBuf);
      gl.deleteBuffer(capeIdxBuf);
      gl.deleteVertexArray(emptyVao);
      [skyProg, shadowProg, pbrProg, blurProg, compProg].forEach((p) => gl.deleteProgram(p));
    },
  };
}
