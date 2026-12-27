/**
 * SkelLift Showcase Common Runtime (zero external dependencies, pure ESM).
 * Shared helpers for mirror-safe 2D keypoints, joint angles, rep counting,
 * procedural Web Audio synth effects, and camera / animated-demo streaming.
 */

import { createSkelLift, COCO_SKELETON_EDGES } from '../sdk/index.js';

export { COCO_SKELETON_EDGES };

const DEFAULT_WASM_URL = '../engine/pkg/skellift_webgpu.js';

const MIRROR_PAIRS = Object.freeze([
  [1, 2],
  [3, 4],
  [5, 6],
  [7, 8],
  [9, 10],
  [11, 12],
  [13, 14],
  [15, 16],
]);

/**
 * Mirrors normalized 2D keypoints horizontally and swaps anatomical left/right pairs.
 * @param {Array<{x:number,y:number,score:number}>} kpts
 */
export function mirrorKeypoints2D(kpts) {
  const out = kpts.map((p) => ({ x: 1 - p.x, y: p.y, score: p.score }));
  for (const [a, b] of MIRROR_PAIRS) {
    const tmp = out[a];
    out[a] = out[b];
    out[b] = tmp;
  }
  return out;
}

/**
 * Returns interior angle ABC in degrees, or null when any point is missing / low-confidence.
 */
export function jointAngleDeg(a, b, c, minScore = 0.25) {
  if (!a || !b || !c) return null;
  if (a.score < minScore || b.score < minScore || c.score < minScore) return null;
  const v1x = a.x - b.x;
  const v1y = a.y - b.y;
  const v2x = c.x - b.x;
  const v2y = c.y - b.y;
  const m1 = Math.hypot(v1x, v1y);
  const m2 = Math.hypot(v2x, v2y);
  if (m1 < 1e-5 || m2 < 1e-5) return null;
  const cos = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (m1 * m2)));
  return (Math.acos(cos) * 180) / Math.PI;
}

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

/**
 * Deterministic rep-counting state machine for fitness/motion HUD demos.
 * Modes: 'arm_raise' (seated/standing upper body), 'squat', 'jumping_jack'.
 */
export function createRepCounter(initialMode = 'arm_raise') {
  let mode = initialMode;
  let count = 0;
  let phase = 'idle'; // 'idle' | 'down' | 'up'
  let progress = 0;
  let maxProgressInRep = 0;
  let minMetric = Infinity;
  let maxMetric = -Infinity;
  let repTimestamps = [];
  let repRoms = [];
  let lastMetricDeg = null;
  let inPeak = false;

  function reset(nextMode = mode) {
    mode = nextMode;
    count = 0;
    phase = 'idle';
    progress = 0;
    maxProgressInRep = 0;
    minMetric = Infinity;
    maxMetric = -Infinity;
    repTimestamps = [];
    repRoms = [];
    lastMetricDeg = null;
    inPeak = false;
  }

  function computeMetric(kpts) {
    const lSh = kpts[5], rSh = kpts[6];
    const lEl = kpts[7], rEl = kpts[8];
    const lWr = kpts[9], rWr = kpts[10];
    const lHip = kpts[11], rHip = kpts[12];
    const lKnee = kpts[13], rKnee = kpts[14];
    const lAnk = kpts[15], rAnk = kpts[16];

    if (mode === 'arm_raise') {
      // Shoulder abduction / elevation angle relative to torso (works seated without hips via vertical ref)
      const angles = [];
      const refL = lHip.score >= 0.2 ? lHip : { x: lSh.x, y: lSh.y + 0.25, score: 1 };
      const refR = rHip.score >= 0.2 ? rHip : { x: rSh.x, y: rSh.y + 0.25, score: 1 };
      const targetL = lWr.score >= 0.25 ? lWr : lEl;
      const targetR = rWr.score >= 0.25 ? rWr : rEl;
      const aL = jointAngleDeg(refL, lSh, targetL, 0.22);
      const aR = jointAngleDeg(refR, rSh, targetR, 0.22);
      if (aL != null) angles.push(aL);
      if (aR != null) angles.push(aR);
      if (!angles.length) return null;
      const deg = angles.reduce((s, v) => s + v, 0) / angles.length;
      return { deg, p: clamp01((deg - 28) / (140 - 28)), upThr: 0.72, downThr: 0.24 };
    }

    if (mode === 'squat') {
      const angles = [];
      const aL = jointAngleDeg(lHip, lKnee, lAnk, 0.25);
      const aR = jointAngleDeg(rHip, rKnee, rAnk, 0.25);
      if (aL != null) angles.push(aL);
      if (aR != null) angles.push(aR);
      if (!angles.length) return null;
      const deg = angles.reduce((s, v) => s + v, 0) / angles.length;
      // Standing ~172°, bottom of squat ~95°
      return { deg, p: clamp01((168 - deg) / (168 - 100)), upThr: 0.70, downThr: 0.22 };
    }

    // jumping_jack: combine shoulder elevation with ankle spread normalized by shoulder width
    const shW = Math.hypot(rSh.x - lSh.x, rSh.y - lSh.y);
    if (lSh.score < 0.25 || rSh.score < 0.25 || shW < 0.04) return null;
    const wrHigh = ((lSh.y - lWr.y) + (rSh.y - rWr.y)) * 0.5 / shW;
    const ankSpread = (lAnk.score >= 0.2 && rAnk.score >= 0.2)
      ? Math.hypot(rAnk.x - lAnk.x, rAnk.y - lAnk.y) / shW
      : 1.0;
    const pArm = clamp01((wrHigh + 0.6) / 1.8);
    const pLeg = clamp01((ankSpread - 0.8) / 1.1);
    const p = lAnk.score >= 0.2 && rAnk.score >= 0.2 ? 0.65 * pArm + 0.35 * pLeg : pArm;
    return { deg: p * 180, p, upThr: 0.72, downThr: 0.25 };
  }

  function update(kpts, nowMs = performance.now()) {
    const m = computeMetric(kpts);
    let repCompleted = false;
    if (m) {
      lastMetricDeg = m.deg;
      progress = progress * 0.45 + m.p * 0.55;
      minMetric = Math.min(minMetric, m.deg);
      maxMetric = Math.max(maxMetric, m.deg);
      maxProgressInRep = Math.max(maxProgressInRep, progress);

      if (progress >= m.upThr) {
        if (!inPeak) {
          inPeak = true;
          phase = 'up';
        }
      } else if (progress <= m.downThr) {
        if (inPeak) {
          count += 1;
          repCompleted = true;
          inPeak = false;
          phase = 'down';
          repTimestamps.push(nowMs);
          if (repTimestamps.length > 30) repTimestamps.shift();
          const rom = Math.max(0, maxMetric - minMetric);
          repRoms.push({ t: nowMs, rom: Number.isFinite(rom) ? rom : 0, peak: maxProgressInRep });
          if (repRoms.length > 40) repRoms.shift();
          minMetric = m.deg;
          maxMetric = m.deg;
          maxProgressInRep = 0;
        } else {
          phase = 'down';
        }
      } else {
        phase = inPeak ? 'up' : 'down';
      }
    }

    let rpm = 0;
    if (repTimestamps.length >= 2) {
      const spanMin = (repTimestamps[repTimestamps.length - 1] - repTimestamps[0]) / 60000;
      if (spanMin > 0.01) rpm = (repTimestamps.length - 1) / spanMin;
    }

    return {
      mode,
      repCompleted,
      count,
      phase,
      progress,
      metricDeg: lastMetricDeg,
      romDeg: Number.isFinite(maxMetric - minMetric) ? Math.max(0, maxMetric - minMetric) : 0,
      rpm,
      history: repRoms,
    };
  }

  return { update, reset, getMode: () => mode };
}

/**
 * Procedural Web Audio synthesizer (zero audio file assets).
 */
export function createSynthAudio() {
  let ctx = null;
  let muted = false;
  let lastAuraAt = 0;

  function ensure() {
    if (muted) return null;
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
    }
    if (ctx.state === 'suspended') {
      ctx.resume().catch(() => {});
    }
    return ctx;
  }

  function tone(freq, dur, type = 'sine', gainVal = 0.08, endFreq = null) {
    const c = ensure();
    if (!c) return;
    const now = c.currentTime;
    const osc = c.createOscillator();
    const g = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);
    if (endFreq != null) {
      osc.frequency.exponentialRampToValueAtTime(Math.max(20, endFreq), now + dur);
    }
    g.gain.setValueAtTime(0.0001, now);
    g.gain.exponentialRampToValueAtTime(gainVal, now + 0.012);
    g.gain.exponentialRampToValueAtTime(0.0001, now + dur);
    osc.connect(g).connect(c.destination);
    osc.start(now);
    osc.stop(now + dur + 0.02);
  }

  const PENTATONIC = [220, 261.63, 293.66, 329.63, 392.0, 440.0, 523.25, 587.33, 659.25, 783.99];

  return {
    unlock() { ensure(); },
    setMuted(v) { muted = Boolean(v); },
    isMuted() { return muted; },
    playSlash(combo = 1) {
      const scale = Math.min(combo, 12);
      const base = 330 + scale * 32;
      tone(base, 0.14, 'triangle', 0.11, base * 1.45);
      tone(base * 2, 0.08, 'sine', 0.05, base * 2.3);
    },
    playGold() {
      tone(587.33, 0.14, 'triangle', 0.10, 880);
      tone(880, 0.22, 'sine', 0.08, 1174.66);
    },
    playMiss() {
      tone(175, 0.24, 'sawtooth', 0.07, 72);
    },
    playRepComplete() {
      tone(523.25, 0.11, 'triangle', 0.09, 659.25);
      tone(783.99, 0.18, 'sine', 0.07, 1046.5);
    },
    playRoundEnd() {
      tone(440, 0.25, 'triangle', 0.08, 554.37);
      setTimeout(() => tone(659.25, 0.35, 'triangle', 0.08, 880), 140);
    },
    playAuraNote(normY, spread, velocity) {
      const now = performance.now();
      if (velocity < 0.012 || now - lastAuraAt < 130) return;
      lastAuraAt = now;
      const idx = Math.max(0, Math.min(PENTATONIC.length - 1, Math.floor((1 - clamp01(normY)) * PENTATONIC.length)));
      const freq = PENTATONIC[idx] * (spread > 0.45 ? 1.5 : 1.0);
      const vol = Math.min(0.065, 0.018 + velocity * 1.1);
      tone(freq, 0.45, 'sine', vol, freq * 1.005);
    },
  };
}

/**
 * Generates smooth synthetic 17-keypoint motion for camera-free preview mode.
 */
function buildSyntheticKeypoints(tSec) {
  const cx = 0.5 + Math.sin(tSec * 0.7) * 0.05;
  const sway = Math.sin(tSec * 1.1) * 0.02;
  const bounce = Math.abs(Math.sin(tSec * 1.6)) * 0.025;
  const headY = 0.21 + bounce;
  const shY = 0.34 + bounce;
  const hipY = 0.57 + bounce * 0.6;
  const kneeY = 0.75 + bounce * 0.3;
  const ankY = 0.91;

  // Dynamic sweeping arms for engaging previews across all 4 apps
  const armLA = -0.25 + Math.sin(tSec * 2.1) * 0.95;
  const armRA = Math.PI + 0.25 + Math.sin(tSec * 1.7 + 1.1) * 0.95;
  const elL = { x: cx - 0.11 + Math.cos(armLA) * 0.09, y: shY + 0.04 + Math.sin(armLA) * 0.11 };
  const elR = { x: cx + 0.11 + Math.cos(armRA) * 0.09, y: shY + 0.04 + Math.sin(armRA) * 0.11 };
  const wrL = { x: elL.x + Math.cos(armLA - 0.35) * 0.11, y: elL.y + Math.sin(armLA - 0.35) * 0.12 };
  const wrR = { x: elR.x + Math.cos(armRA + 0.35) * 0.11, y: elR.y + Math.sin(armRA + 0.35) * 0.12 };

  const legSpread = 0.08 + Math.max(0, Math.sin(tSec * 1.6)) * 0.03;

  const pts = [
    { x: cx + sway * 0.5, y: headY, score: 0.95 },             // 0 nose
    { x: cx - 0.018 + sway * 0.5, y: headY - 0.018, score: 0.92 }, // 1 l_eye
    { x: cx + 0.018 + sway * 0.5, y: headY - 0.018, score: 0.92 }, // 2 r_eye
    { x: cx - 0.036 + sway * 0.5, y: headY - 0.01, score: 0.9 },   // 3 l_ear
    { x: cx + 0.036 + sway * 0.5, y: headY - 0.01, score: 0.9 },   // 4 r_ear
    { x: cx - 0.105, y: shY, score: 0.96 },                    // 5 l_shoulder
    { x: cx + 0.105, y: shY, score: 0.96 },                    // 6 r_shoulder
    { x: elL.x, y: elL.y, score: 0.94 },                       // 7 l_elbow
    { x: elR.x, y: elR.y, score: 0.94 },                       // 8 r_elbow
    { x: wrL.x, y: wrL.y, score: 0.93 },                       // 9 l_wrist
    { x: wrR.x, y: wrR.y, score: 0.93 },                       // 10 r_wrist
    { x: cx - 0.072, y: hipY, score: 0.95 },                   // 11 l_hip
    { x: cx + 0.072, y: hipY, score: 0.95 },                   // 12 r_hip
    { x: cx - legSpread, y: kneeY, score: 0.92 },              // 13 l_knee
    { x: cx + legSpread, y: kneeY, score: 0.92 },              // 14 r_knee
    { x: cx - legSpread * 1.05, y: ankY, score: 0.90 },        // 15 l_ankle
    { x: cx + legSpread * 1.05, y: ankY, score: 0.90 },        // 16 r_ankle
  ];
  return pts;
}

async function findFirstAvailable(urls) {
  for (const url of urls) {
    try {
      const r = await fetch(url, { method: 'HEAD' });
      if (r.ok) return url;
    } catch {
      // continue
    }
  }
  return null;
}

/**
 * Unified camera + animated demo controller shared by all 4 showcase apps.
 */
export function createShowcaseController({
  videoEl,
  onFrame,
  onStatus,
  wasmModuleUrl = DEFAULT_WASM_URL,
  filter = 'snappy',
}) {
  let pipe = null;
  let stream = null;
  let running = false;
  let mode = 'idle'; // 'idle' | 'camera' | 'demo'
  let sessionGen = 0;
  let frameTimes = [];
  let loadedModelName = '-';
  let demoStartMs = 0;

  function setStatus(msg) {
    if (typeof onStatus === 'function') onStatus(msg);
  }

  async function ensurePipeline() {
    if (pipe) return pipe;
    setStatus('Loading WebGPU engine & models...');
    const poseUrl = await findFirstAvailable([
      './kineflow_v2_1_commercial.kfw',
      './kineflow_v1_static.kfw',
    ]);
    if (!poseUrl) {
      throw new Error('Public pose model (.kfw) not found. Try Demo Motion instead.');
    }
    const detUrl = await findFirstAvailable(['./kinedet_nano_v2_1.kdet', './kinedet_nano.kdet']);
    const liftUrl = await findFirstAvailable(['./kinelift_3d.k3d']);
    loadedModelName = poseUrl.replace('./', '');
    pipe = await createSkelLift({
      wasmModuleUrl,
      poseModelUrl: poseUrl,
      detectorModelUrl: detUrl || undefined,
      lifter3dModelUrl: liftUrl || undefined,
      filter,
      videoMode: 'auto',
    });
    return pipe;
  }

  function recordFps() {
    const now = performance.now();
    frameTimes.push(now);
    while (frameTimes.length && now - frameTimes[0] > 1000) frameTimes.shift();
    return frameTimes.length;
  }

  function stop() {
    running = false;
    sessionGen++;
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (videoEl) {
      videoEl.srcObject = null;
    }
    mode = 'idle';
    frameTimes = [];
  }

  async function cameraLoop(myGen) {
    if (!running || myGen !== sessionGen || !pipe) return;
    if (videoEl.readyState >= 2 && videoEl.videoWidth > 0) {
      try {
        const res = await pipe.estimate(videoEl, performance.now());
        if (!running || myGen !== sessionGen) return;
        const fps = recordFps();
        onFrame({
          keypoints: mirrorKeypoints2D(res.keypoints2d),
          rawKeypoints: res.keypoints2d,
          keypoints3d: res.keypoints3d,
          fps,
          e2eMs: res.e2eMs,
          gpuMs: res.gpuMs,
          modelName: loadedModelName,
          inputMode: res.inputMode,
          mode: 'camera',
          hasVideo: true,
        });
      } catch (err) {
        if (myGen !== sessionGen) return;
        setStatus(`Inference error: ${err?.message || err}`);
        stop();
        return;
      }
    }
    if (running && myGen === sessionGen) {
      requestAnimationFrame(() => cameraLoop(myGen));
    }
  }

  function demoLoop(myGen) {
    if (!running || myGen !== sessionGen) return;
    const tSec = (performance.now() - demoStartMs) * 0.001;
    const fps = recordFps();
    onFrame({
      keypoints: buildSyntheticKeypoints(tSec),
      rawKeypoints: null,
      keypoints3d: null,
      fps,
      e2eMs: 0,
      gpuMs: 0,
      modelName: 'demo-motion',
      inputMode: 'synthetic',
      mode: 'demo',
      hasVideo: false,
    });
    requestAnimationFrame(() => demoLoop(myGen));
  }

  async function startCamera() {
    stop();
    const myGen = sessionGen;
    try {
      await ensurePipeline();
      if (myGen !== sessionGen) return;
      pipe.reset();
      const nextStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 60 } },
        audio: false,
      });
      if (myGen !== sessionGen) {
        nextStream.getTracks().forEach((t) => t.stop());
        return;
      }
      stream = nextStream;
      videoEl.srcObject = stream;
      await videoEl.play();
      if (myGen !== sessionGen) { stop(); return; }
      mode = 'camera';
      running = true;
      setStatus(`Camera active — ${loadedModelName} (${pipe.resolvedVideoMode})`);
      requestAnimationFrame(() => cameraLoop(myGen));
    } catch (err) {
      if (myGen !== sessionGen) return;
      setStatus(`Startup error: ${err?.message || err}`);
      stop();
    }
  }

  function startDemo() {
    stop();
    const myGen = sessionGen;
    mode = 'demo';
    demoStartMs = performance.now();
    running = true;
    setStatus('Demo motion active (no camera required) — click "Start Camera" for live tracking.');
    requestAnimationFrame(() => demoLoop(myGen));
  }

  return {
    startCamera,
    startDemo,
    stop,
    getMode: () => mode,
    isRunning: () => running,
    dispose() {
      stop();
      if (pipe) {
        pipe.dispose();
        pipe = null;
      }
    },
  };
}
