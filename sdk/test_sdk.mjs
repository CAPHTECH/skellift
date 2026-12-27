import assert from 'node:assert/strict';
import {
  createSkelLift,
  COCO_KEYPOINT_NAMES,
  COCO_SKELETON_EDGES,
} from './index.js';

function makeMockWasmDataUrl({ throwInferVideoOnce = false, failDetectVideo = false, tag = '' } = {}) {
  const src = `
    // test instance: ${tag || Math.random()}
    export const log = {
      temporal: [],
      roiTracking: [],
      filter: [],
      detectVideo: [],
      detectRgba: [],
      setRoiFromBox: [],
      inferVideo: [],
      inferRgba: [],
      lift2d: [],
      resets: 0,
      disposes: 0,
      throwInferVideoOnce: ${JSON.stringify(throwInferVideoOnce)},
      failDetectVideo: ${JSON.stringify(failDetectVideo)},
    };
    let didThrow = false;

    function makeKpts2d(score = 0.85) {
      const a = new Float32Array(51);
      for (let i = 0; i < 17; i++) {
        a[i * 3] = 0.2 + i * 0.02;
        a[i * 3 + 1] = 0.1 + i * 0.03;
        a[i * 3 + 2] = score;
      }
      return a;
    }

    function makeKpts3d() {
      const a = new Float32Array(51);
      for (let i = 0; i < 17; i++) {
        a[i * 3] = i * 0.01;
        a[i * 3 + 1] = -i * 0.02;
        a[i * 3 + 2] = i * 0.03;
      }
      return a;
    }

    export default async function init() { return {}; }

    export class PoseGpuEngine {
      static async create() { return new PoseGpuEngine(); }
      model_version() { return 2; }
      input_width() { return 256; }
      input_height() { return 320; }
      has_shader_f16() { return true; }
      has_timestamp_query() { return true; }
      last_gpu_ms() { return 4.25; }
      set_temporal_enabled(v) { log.temporal.push(v); }
      set_roi_tracking(v) { log.roiTracking.push(v); }
      set_filter_params(enabled, minCutoff, beta) { log.filter.push({ enabled, minCutoff, beta }); }
      set_roi_from_box(...args) { log.setRoiFromBox.push(args); }
      ensure_roi_initialized() { return new Float32Array([-0.1, 0.0, 0.5, 1.0]); }
      current_roi() { return new Float32Array([0.1, 0.2, 0.4, 0.8]); }
      async infer_video(video, ts) {
        log.inferVideo.push({ vw: video.videoWidth, vh: video.videoHeight, ts });
        if (log.throwInferVideoOnce && !didThrow) {
          didThrow = true;
          throw new Error('importExternalTexture unsupported');
        }
        return makeKpts2d(0.85);
      }
      async infer_rgba(rgba, vw, vh, ts) {
        log.inferRgba.push({ type: rgba.constructor.name, len: rgba.length, vw, vh, ts });
        return makeKpts2d(0.85);
      }
      reset_state() { log.resets += 1; }
      free() { log.disposes += 1; }
    }

    export class PersonDetectorEngine {
      static async create() { return new PersonDetectorEngine(); }
      letterbox_roi_for() { return new Float32Array([0.0, -0.1, 1.0, 1.2]); }
      async detect_video(video, scoreThr, iouThr, maxDets) {
        log.detectVideo.push({ vw: video.videoWidth, vh: video.videoHeight, scoreThr, iouThr, maxDets });
        if (log.failDetectVideo) throw new Error('detect_video unsupported');
        return new Float32Array([0.1, 0.1, 0.6, 0.9, 0.92]);
      }
      async detect_rgba(rgba, vw, vh, scoreThr, iouThr, maxDets) {
        log.detectRgba.push({ type: rgba.constructor.name, len: rgba.length, vw, vh, scoreThr, iouThr, maxDets });
        return new Float32Array([0.1, 0.1, 0.6, 0.9, 0.92]);
      }
      free() { log.disposes += 1; }
    }

    export class PoseLifter3dEngine {
      static create() { return new PoseLifter3dEngine(); }
      lift_2d(raw2d, vw, vh, ts) {
        log.lift2d.push({ len: raw2d.length, vw, vh, ts });
        return makeKpts3d();
      }
      reset_state() { log.resets += 1; }
      free() { log.disposes += 1; }
    }
  `;
  return `data:text/javascript;base64,${Buffer.from(src).toString('base64')}`;
}

function installMockDom() {
  const drawCalls = [];
  const clearCalls = [];
  globalThis.document = {
    createElement(tag) {
      assert.equal(tag, 'canvas');
      const canvas = {
        width: 0,
        height: 0,
        getContext(kind) {
          assert.equal(kind, '2d');
          return {
            clearRect(x, y, w, h) {
              clearCalls.push({ x, y, w, h, cw: canvas.width, ch: canvas.height });
            },
            drawImage(_src, sx, sy, sw, sh, dx, dy, dw, dh) {
              drawCalls.push({ sx, sy, sw, sh, dx, dy, dw, dh, cw: canvas.width, ch: canvas.height });
            },
            getImageData(_x, _y, w, h) {
              return { data: new Uint8ClampedArray(w * h * 4) };
            },
          };
        },
      };
      return canvas;
    },
  };
  return { drawCalls, clearCalls };
}

function approxEqual(actual, expected, eps = 1e-3) {
  assert.ok(Math.abs(actual - expected) <= eps, `expected ${expected}, got ${actual}`);
}

const dummyBytes = new Uint8Array([1, 2, 3]);
const dummyVideo = { videoWidth: 1280, videoHeight: 720 };

async function runTests() {
  // 1. Constants
  assert.equal(COCO_KEYPOINT_NAMES.length, 17);
  assert.equal(COCO_SKELETON_EDGES.length, 16);

  // 2. *_static.kfw auto temporal off, and explicit temporalEnabled: true override
  const mockUrlA = makeMockWasmDataUrl();
  const mockModA = await import(mockUrlA);
  const origFetch = globalThis.fetch;
  globalThis.fetch = async () => ({
    ok: true,
    status: 200,
    arrayBuffer: async () => new Uint8Array([0]).buffer,
  });

  try {
    const pStatic = await createSkelLift({
      wasmModuleUrl: mockUrlA,
      poseModelUrl: './kineflow_v1_static.kfw',
      videoMode: 'zero-copy',
    });
    assert.deepEqual(mockModA.log.temporal.at(-1), false);
    pStatic.dispose();

    const pOverride = await createSkelLift({
      wasmModuleUrl: mockUrlA,
      poseModelUrl: './kineflow_v1_static.kfw',
      temporalEnabled: true,
      videoMode: 'zero-copy',
    });
    assert.deepEqual(mockModA.log.temporal.at(-1), true);
    pOverride.dispose();
  } finally {
    globalThis.fetch = origFetch;
  }

  // 3. zero-copy mode exact arguments
  const mockUrlZ = makeMockWasmDataUrl();
  const mockModZ = await import(mockUrlZ);
  const pipeZ = await createSkelLift({
    wasmModuleUrl: mockUrlZ,
    poseModelUrl: dummyBytes,
    detectorModelUrl: dummyBytes,
    lifter3dModelUrl: dummyBytes,
    videoMode: 'zero-copy',
  });
  assert.equal(pipeZ.resolvedVideoMode, 'zero-copy');
  assert.equal(pipeZ.hasDetector, true);
  assert.equal(pipeZ.hasLifter3D, true);

  const resZ = await pipeZ.estimate(dummyVideo, 123.5);
  assert.equal(mockModZ.log.detectVideo.length, 1);
  assert.deepEqual(mockModZ.log.detectVideo[0], {
    vw: 1280,
    vh: 720,
    scoreThr: 0.35,
    iouThr: 0.45,
    maxDets: 5,
  });
  assert.equal(mockModZ.log.setRoiFromBox.length, 1);
  assert.equal(mockModZ.log.inferVideo.length, 1);
  assert.deepEqual(mockModZ.log.inferVideo[0], { vw: 1280, vh: 720, ts: 123.5 });
  assert.deepEqual(mockModZ.log.lift2d[0], { len: 51, vw: 1280, vh: 720, ts: 123.5 });
  assert.equal(resZ.keypoints2d.length, 17);
  assert.equal(resZ.keypoints3d.length, 17);
  assert.equal(resZ.inputMode, 'zero-copy');
  assert.equal(resZ.gpuMs, 4.25);

  // setFilter, reset, dispose
  pipeZ.setFilter('smooth');
  assert.deepEqual(mockModZ.log.filter.at(-1), { enabled: true, minCutoff: 1.0, beta: 4.0 });
  pipeZ.setFilter({ enabled: false, minCutoff: 2.5, beta: 8.0 });
  assert.deepEqual(mockModZ.log.filter.at(-1), { enabled: false, minCutoff: 2.5, beta: 8.0 });
  pipeZ.reset();
  assert.equal(mockModZ.log.resets, 2); // pose + lifter
  pipeZ.dispose();
  assert.equal(mockModZ.log.disposes, 3); // pose + det + lifter

  // 4. canvas-rgba mode + out-of-bounds [x0, y0, w, h] drawImage math
  const dom = installMockDom();
  const mockUrlC = makeMockWasmDataUrl();
  const mockModC = await import(mockUrlC);
  const pipeC = await createSkelLift({
    wasmModuleUrl: mockUrlC,
    poseModelUrl: dummyBytes,
    detectorModelUrl: dummyBytes,
    lifter3dModelUrl: dummyBytes,
    videoMode: 'canvas-rgba',
  });
  assert.equal(pipeC.resolvedVideoMode, 'canvas-rgba');

  const resC = await pipeC.estimate(dummyVideo, 200.0);
  assert.equal(mockModC.log.detectRgba.length, 1);
  assert.equal(mockModC.log.detectRgba[0].type, 'Uint8Array');
  assert.equal(mockModC.log.detectRgba[0].len, 320 * 256 * 4);
  assert.equal(mockModC.log.detectRgba[0].maxDets, 5);
  assert.equal(mockModC.log.inferRgba.length, 1);
  assert.equal(mockModC.log.inferRgba[0].type, 'Uint8Array');
  assert.equal(mockModC.log.inferRgba[0].len, 256 * 320 * 4);
  assert.equal(resC.inputMode, 'canvas-rgba');

  // Verify pose RoI [-0.1, 0.0, 0.5, 1.0] mapped onto 1280x720 -> 256x320 canvas
  const poseDraw = dom.drawCalls.find((c) => c.cw === 256 && c.ch === 320);
  assert.ok(poseDraw, 'expected pose canvas drawImage call');
  approxEqual(poseDraw.sx, 0);
  approxEqual(poseDraw.sy, 0);
  approxEqual(poseDraw.sw, 0.4 * 1280);
  approxEqual(poseDraw.sh, 720);
  approxEqual(poseDraw.dx, (0.1 / 0.5) * 256);
  approxEqual(poseDraw.dy, 0);
  approxEqual(poseDraw.dw, (0.4 / 0.5) * 256);
  approxEqual(poseDraw.dh, 320);
  pipeC.dispose();

  // 5. auto runtime fallback when infer_video throws (non-Safari UA)
  Object.defineProperty(globalThis, 'navigator', {
    configurable: true,
    value: { userAgent: 'Mozilla/5.0 Chrome/131.0.0.0 Safari/537.36' },
  });
  const mockUrlF = makeMockWasmDataUrl({ throwInferVideoOnce: true });
  const mockModF = await import(mockUrlF);
  const pipeF = await createSkelLift({
    wasmModuleUrl: mockUrlF,
    poseModelUrl: dummyBytes,
    videoMode: 'auto',
  });
  assert.equal(pipeF.resolvedVideoMode, 'zero-copy');
  const resF = await pipeF.estimate(dummyVideo, 300.0);
  assert.equal(mockModF.log.inferVideo.length, 1);
  assert.equal(mockModF.log.inferRgba.length, 1);
  assert.equal(pipeF.resolvedVideoMode, 'canvas-rgba');
  assert.equal(resF.inputMode, 'canvas-rgba');
  pipeF.dispose();

  assert.equal(resF.inputMode, 'canvas-rgba');
  pipeF.dispose();

  // 6. Partial initialization cleanup (detector create throws -> poseEngine freed)
  const partialSrc = `
    export const log = { poseFreed: 0, detFreed: 0 };
    export default async function init() {}
    export class PoseGpuEngine {
      static async create() { return new PoseGpuEngine(); }
      set_temporal_enabled() {}
      set_roi_tracking() {}
      set_filter_params() {}
      free() { log.poseFreed += 1; }
    }
    export class PersonDetectorEngine {
      static async create() { throw new Error('det boom'); }
      free() { log.detFreed += 1; }
    }
  `;
  const partialUrl = `data:text/javascript;base64,${Buffer.from(partialSrc).toString('base64')}`;
  const partialMod = await import(partialUrl);
  await assert.rejects(
    createSkelLift({
      wasmModuleUrl: partialUrl,
      poseModelUrl: dummyBytes,
      detectorModelUrl: dummyBytes,
    }),
    /det boom/,
  );
  assert.equal(partialMod.log.poseFreed, 1);

  // 7. Missing required WASM export rejected cleanly
  const noDetSrc = `
    export default async function init() {}
    export class PoseGpuEngine { static async create() { return new PoseGpuEngine(); } }
  `;
  const noDetUrl = `data:text/javascript;base64,${Buffer.from(noDetSrc).toString('base64')}`;
  await assert.rejects(
    createSkelLift({
      wasmModuleUrl: noDetUrl,
      poseModelUrl: dummyBytes,
      detectorModelUrl: dummyBytes,
    }),
    /PersonDetectorEngine/,
  );

  // 8. Deferred dispose() during in-flight estimate() + non-fallback error after zero-copy success
  const raceSrc = `
    export const log = { freed: 0, calls: 0 };
    let resolveNext = null;
    export const release = () => { if (resolveNext) resolveNext(); };
    export default async function init() {}
    export class PoseGpuEngine {
      static async create() { return new PoseGpuEngine(); }
      model_version() { return 1; }
      input_width() { return 192; }
      input_height() { return 256; }
      has_shader_f16() { return true; }
      has_timestamp_query() { return false; }
      last_gpu_ms() { return 0; }
      set_temporal_enabled() {}
      set_roi_tracking() {}
      set_filter_params() {}
      current_roi() { return new Float32Array([0, 0, 1, 1]); }
      async infer_video() {
        log.calls += 1;
        if (log.calls === 1) return new Float32Array(51);
        if (log.calls === 2) throw new Error('device lost');
        await new Promise((r) => { resolveNext = r; });
        return new Float32Array(51);
      }
      async infer_rgba() { throw new Error('should not fallback after success'); }
      free() { log.freed += 1; }
    }
  `;
  const raceUrl = `data:text/javascript;base64,${Buffer.from(raceSrc).toString('base64')}`;
  const raceMod = await import(raceUrl);
  const pipeR = await createSkelLift({
    wasmModuleUrl: raceUrl,
    poseModelUrl: dummyBytes,
    videoMode: 'auto',
  });
  await pipeR.estimate(dummyVideo, 1.0); // call 1 succeeds -> zeroCopySucceeded = true
  await assert.rejects(pipeR.estimate(dummyVideo, 2.0), /device lost/); // call 2 must NOT fallback
  assert.equal(pipeR.resolvedVideoMode, 'zero-copy');
  const p3 = pipeR.estimate(dummyVideo, 3.0); // call 3 hangs until released
  await assert.rejects(pipeR.estimate(dummyVideo, 4.0), /overlapping/);
  pipeR.dispose();
  assert.equal(raceMod.log.freed, 0); // deferred until in-flight finishes
  raceMod.release();
  await p3;
  assert.equal(raceMod.log.freed, 1);

  console.log('PASS: all @skellift/webgpu SDK tests passed');
}

runTests().catch((err) => {
  console.error(err);
  process.exit(1);
});
