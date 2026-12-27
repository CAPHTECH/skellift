/**
 * @skellift/webgpu — MIT-licensed ESM wrapper for the SkelLift WebGPU 2D+3D SDK.
 * Engine binaries (.wasm/WGSL) and model weights (.kfw/.kdet/.k3d) are licensed separately.
 */

export const COCO_KEYPOINT_NAMES = Object.freeze([
  'nose',
  'left_eye',
  'right_eye',
  'left_ear',
  'right_ear',
  'left_shoulder',
  'right_shoulder',
  'left_elbow',
  'right_elbow',
  'left_wrist',
  'right_wrist',
  'left_hip',
  'right_hip',
  'left_knee',
  'right_knee',
  'left_ankle',
  'right_ankle',
]);

export const COCO_SKELETON_EDGES = Object.freeze([
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
]);

const FILTER_PRESETS = Object.freeze({
  off: { enabled: false, minCutoff: 3.0, beta: 25.0 },
  snappy: { enabled: true, minCutoff: 3.0, beta: 25.0 },
  balanced: { enabled: true, minCutoff: 1.8, beta: 10.0 },
  smooth: { enabled: true, minCutoff: 1.0, beta: 4.0 },
});

function resolveFilter(filter) {
  if (typeof filter === 'string') {
    return FILTER_PRESETS[filter] || FILTER_PRESETS.snappy;
  }
  if (filter && typeof filter === 'object') {
    return {
      enabled: Boolean(filter.enabled),
      minCutoff: Number(filter.minCutoff ?? 3.0),
      beta: Number(filter.beta ?? 25.0),
    };
  }
  return FILTER_PRESETS.snappy;
}

function isWebKitSafari() {
  if (typeof navigator === 'undefined') return false;
  const ua = navigator.userAgent || '';
  const isIOS = /iPad|iPhone|iPod/.test(ua);
  const isSafari = /Safari\//.test(ua) && !/(Chrome|Chromium|Edg|OPR|CriOS|FxiOS)\//.test(ua);
  return isIOS || isSafari;
}

async function fetchBytes(src) {
  if (src instanceof Uint8Array) return src;
  const res = await fetch(src);
  if (!res.ok) {
    throw new Error(`SkelLift: failed to fetch asset "${src}" (HTTP ${res.status})`);
  }
  return new Uint8Array(await res.arrayBuffer());
}

function unpack2D(raw) {
  const out = new Array(17);
  for (let i = 0; i < 17; i++) {
    out[i] = { x: raw[i * 3], y: raw[i * 3 + 1], score: raw[i * 3 + 2] };
  }
  return out;
}

function unpack3D(raw) {
  const out = new Array(17);
  for (let i = 0; i < 17; i++) {
    out[i] = { x: raw[i * 3], y: raw[i * 3 + 1], z: raw[i * 3 + 2] };
  }
  return out;
}

function meanScore(keypoints2d) {
  let sum = 0;
  for (let i = 0; i < keypoints2d.length; i++) sum += keypoints2d[i].score;
  return keypoints2d.length ? sum / keypoints2d.length : 0;
}

function extractCropRgba(video, roi, dstW, dstH, scratchCanvas, scratchCtx) {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (scratchCanvas.width !== dstW || scratchCanvas.height !== dstH) {
    scratchCanvas.width = dstW;
    scratchCanvas.height = dstH;
  }
  const [rx0, ry0, rw, rh] = roi;
  scratchCtx.clearRect(0, 0, dstW, dstH);

  // Intersect normalized [x0, y0, w, h] RoI with valid [0, 1] video bounds so out-of-frame padding keeps alpha=0.
  const vx0 = Math.max(0, rx0);
  const vy0 = Math.max(0, ry0);
  const vx1 = Math.min(1, rx0 + rw);
  const vy1 = Math.min(1, ry0 + rh);
  if (vx1 > vx0 && vy1 > vy0 && rw > 1e-6 && rh > 1e-6) {
    const sx = vx0 * vw;
    const sy = vy0 * vh;
    const sw = (vx1 - vx0) * vw;
    const sh = (vy1 - vy0) * vh;
    const dx = ((vx0 - rx0) / rw) * dstW;
    const dy = ((vy0 - ry0) / rh) * dstH;
    const dw = ((vx1 - vx0) / rw) * dstW;
    const dh = ((vy1 - vy0) / rh) * dstH;
    scratchCtx.drawImage(video, sx, sy, sw, sh, dx, dy, dw, dh);
  }
  const img = scratchCtx.getImageData(0, 0, dstW, dstH).data;
  return new Uint8Array(img.buffer, img.byteOffset, img.byteLength);
}

function safeFree(engine) {
  if (engine && typeof engine.free === 'function') {
    engine.free();
  }
}

/**
 * Initialize a SkelLift WebGPU 2D (+ optional detector & 3D lifter) pipeline.
 * @param {import('./index').SkelLiftOptions} options
 * @returns {Promise<import('./index').SkelLiftPipeline>}
 */
export async function createSkelLift(options) {
  if (!options?.wasmModuleUrl) throw new Error('SkelLift: wasmModuleUrl is required');
  if (!options?.poseModelUrl) throw new Error('SkelLift: poseModelUrl is required');
  if (typeof window !== 'undefined' && typeof navigator !== 'undefined' && !('gpu' in navigator)) {
    throw new Error('SkelLift: WebGPU is not available in this browser (navigator.gpu missing)');
  }

  const mod = await import(/* @vite-ignore */ options.wasmModuleUrl);
  if (typeof mod.default === 'function') {
    await mod.default();
  }

  if (options.detectorModelUrl && typeof mod.PersonDetectorEngine?.create !== 'function') {
    throw new Error('SkelLift: detectorModelUrl was provided, but WASM module does not export PersonDetectorEngine');
  }
  if (options.lifter3dModelUrl && typeof mod.PoseLifter3dEngine?.create !== 'function') {
    throw new Error('SkelLift: lifter3dModelUrl was provided, but WASM module does not export PoseLifter3dEngine');
  }

  const [poseBytes, detBytes, liftBytes] = await Promise.all([
    fetchBytes(options.poseModelUrl),
    options.detectorModelUrl ? fetchBytes(options.detectorModelUrl) : Promise.resolve(null),
    options.lifter3dModelUrl ? fetchBytes(options.lifter3dModelUrl) : Promise.resolve(null),
  ]);

  let poseEngine = null;
  let detEngine = null;
  let lifterEngine = null;
  try {
    poseEngine = await mod.PoseGpuEngine.create(poseBytes);
    if (detBytes) {
      detEngine = await mod.PersonDetectorEngine.create(detBytes);
    }
    if (liftBytes) {
      lifterEngine = mod.PoseLifter3dEngine.create(liftBytes);
    }
  } catch (err) {
    safeFree(lifterEngine);
    safeFree(detEngine);
    safeFree(poseEngine);
    throw err;
  }

  const inferStatic = typeof options.poseModelUrl === 'string' && /_static\.kfw(\?|$)/i.test(options.poseModelUrl);
  const temporalEnabled = options.temporalEnabled !== undefined ? Boolean(options.temporalEnabled) : !inferStatic;
  poseEngine.set_temporal_enabled(temporalEnabled);
  poseEngine.set_roi_tracking(options.roiTracking !== false);

  const initialFilter = resolveFilter(options.filter ?? 'snappy');
  poseEngine.set_filter_params(initialFilter.enabled, initialFilter.minCutoff, initialFilter.beta);

  const videoMode = options.videoMode || 'auto';
  const allowRuntimeFallback = videoMode === 'auto';
  let activeVideoMode = videoMode === 'auto'
    ? (isWebKitSafari() ? 'canvas-rgba' : 'zero-copy')
    : videoMode;
  let zeroCopySucceeded = false;

  const reacquireThr = Number(options.reacquireScoreThreshold ?? 0.30);
  let needDetect = Boolean(detEngine);
  let inFlight = null;
  let disposed = false;
  let disposeRequested = false;
  let pendingFilter = null;
  let pendingReset = false;

  let poseCanvas = null;
  let poseCtx = null;
  let detCanvas = null;
  let detCtx = null;

  function ensureCanvasCtx(forDetector) {
    if (forDetector) {
      if (!detCanvas) {
        detCanvas = document.createElement('canvas');
        detCtx = detCanvas.getContext('2d', { willReadFrequently: true });
      }
      return { canvas: detCanvas, ctx: detCtx };
    }
    if (!poseCanvas) {
      poseCanvas = document.createElement('canvas');
      poseCtx = poseCanvas.getContext('2d', { willReadFrequently: true });
    }
    return { canvas: poseCanvas, ctx: poseCtx };
  }

  if (activeVideoMode === 'canvas-rgba') {
    ensureCanvasCtx(false);
    if (detEngine) ensureCanvasCtx(true);
  }

  function flushPendingControls() {
    if (pendingReset && !disposed) {
      pendingReset = false;
      poseEngine.reset_state();
      if (lifterEngine) lifterEngine.reset_state();
      needDetect = Boolean(detEngine);
    }
    if (pendingFilter !== null && !disposed) {
      const f = resolveFilter(pendingFilter);
      pendingFilter = null;
      poseEngine.set_filter_params(f.enabled, f.minCutoff, f.beta);
    }
    if (disposeRequested && !disposed) {
      disposed = true;
      safeFree(poseEngine);
      safeFree(detEngine);
      safeFree(lifterEngine);
    }
  }

  return {
    get modelVersion() { return poseEngine.model_version(); },
    get inputWidth() { return poseEngine.input_width(); },
    get inputHeight() { return poseEngine.input_height(); },
    get hasShaderF16() { return poseEngine.has_shader_f16(); },
    get hasTimestampQuery() { return poseEngine.has_timestamp_query(); },
    get hasDetector() { return Boolean(detEngine); },
    get hasLifter3D() { return Boolean(lifterEngine); },
    get resolvedVideoMode() { return activeVideoMode; },

    async estimate(video, timestampMs = performance.now()) {
      if (disposed || disposeRequested) {
        throw new Error('SkelLift: pipeline has been disposed');
      }
      if (inFlight) {
        throw new Error('SkelLift: overlapping estimate() calls are not allowed');
      }
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (!vw || !vh) {
        throw new Error('SkelLift: video element has zero dimensions');
      }

      const run = (async () => {
        const t0 = performance.now();
        if (detEngine && needDetect) {
          let boxes;
          if (activeVideoMode === 'canvas-rgba') {
            const { canvas, ctx } = ensureCanvasCtx(true);
            const detRoi = detEngine.letterbox_roi_for(vw, vh);
            const rgba = extractCropRgba(video, detRoi, 320, 256, canvas, ctx);
            boxes = await detEngine.detect_rgba(rgba, vw, vh, 0.35, 0.45, 5);
          } else {
            try {
              boxes = await detEngine.detect_video(video, 0.35, 0.45, 5);
            } catch (err) {
              if (!allowRuntimeFallback || zeroCopySucceeded) throw err;
              activeVideoMode = 'canvas-rgba';
              const { canvas, ctx } = ensureCanvasCtx(true);
              const detRoi = detEngine.letterbox_roi_for(vw, vh);
              const rgba = extractCropRgba(video, detRoi, 320, 256, canvas, ctx);
              boxes = await detEngine.detect_rgba(rgba, vw, vh, 0.35, 0.45, 5);
            }
          }
          if (boxes && boxes.length >= 5) {
            poseEngine.set_roi_from_box(boxes[0], boxes[1], boxes[2], boxes[3], vw, vh);
            needDetect = false;
          }
        }

        let raw2d;
        if (activeVideoMode === 'canvas-rgba') {
          const { canvas, ctx } = ensureCanvasCtx(false);
          const roi = poseEngine.ensure_roi_initialized(vw, vh);
          const pw = poseEngine.input_width();
          const ph = poseEngine.input_height();
          const rgba = extractCropRgba(video, roi, pw, ph, canvas, ctx);
          raw2d = await poseEngine.infer_rgba(rgba, vw, vh, timestampMs);
        } else {
          try {
            raw2d = await poseEngine.infer_video(video, timestampMs);
            zeroCopySucceeded = true;
          } catch (err) {
            if (!allowRuntimeFallback || zeroCopySucceeded) throw err;
            activeVideoMode = 'canvas-rgba';
            const { canvas, ctx } = ensureCanvasCtx(false);
            const roi = poseEngine.ensure_roi_initialized(vw, vh);
            const pw = poseEngine.input_width();
            const ph = poseEngine.input_height();
            const rgba = extractCropRgba(video, roi, pw, ph, canvas, ctx);
            raw2d = await poseEngine.infer_rgba(rgba, vw, vh, timestampMs);
          }
        }

        const keypoints2d = unpack2D(raw2d);
        if (detEngine && meanScore(keypoints2d) < reacquireThr) {
          needDetect = true;
        }

        let keypoints3d = null;
        if (lifterEngine) {
          const raw3d = lifterEngine.lift_2d(raw2d, vw, vh, timestampMs);
          keypoints3d = unpack3D(raw3d);
        }

        const roiArr = poseEngine.current_roi();
        return {
          keypoints2d,
          keypoints3d,
          roi: [roiArr[0], roiArr[1], roiArr[2], roiArr[3]],
          e2eMs: performance.now() - t0,
          gpuMs: poseEngine.last_gpu_ms(),
          inputMode: activeVideoMode,
        };
      })();

      inFlight = run;
      try {
        return await run;
      } finally {
        inFlight = null;
        flushPendingControls();
      }
    },

    setFilter(filter) {
      if (disposed || disposeRequested) return;
      if (inFlight) {
        pendingFilter = filter;
        return;
      }
      const f = resolveFilter(filter);
      poseEngine.set_filter_params(f.enabled, f.minCutoff, f.beta);
    },

    reset() {
      if (disposed || disposeRequested) return;
      if (inFlight) {
        pendingReset = true;
        return;
      }
      poseEngine.reset_state();
      if (lifterEngine) lifterEngine.reset_state();
      needDetect = Boolean(detEngine);
    },

    dispose() {
      if (disposed || disposeRequested) return;
      disposeRequested = true;
      if (!inFlight) {
        flushPendingControls();
      }
    },
  };
}
