# SkelLift — Client-Side WebGPU 2D+3D Pose Estimation SDK

**[Live Demos (GitHub Pages)](https://caphtech.github.io/skellift/) | [日本語 README](README.ja.md) | [v0.1.0-preview Release](https://github.com/CAPHTECH/skellift/releases/tag/v0.1.0-preview)**

Copyright (c) 2026 **CAPH TECH Inc.**

**SkelLift** runs full-body 17-keypoint person detection (`KineDet-nano`), 2D pose estimation, and 0.25 ms 3D lifting (`KineLift-3D`) **entirely in the browser** via custom Rust/WASM + WGSL compute shaders — **zero video upload**, **iOS Safari WebGPU verified**, and **fixed annual licensing (no MAU tax)**.

- **Chrome / Edge**: Zero-copy GPU inference via `GPUDevice.importExternalTexture()`
- **iPhone Safari (WebGPU)**: Automatic `canvas-rgba` fallback avoiding WebKit external-texture bugs (built into `sdk/index.js`)

## Try Live Interactive Showcases (2D + 3D)

All demos work with **live webcam** (Chrome & iOS Safari WebGPU) or **camera-free Demo Motion** mode. Zero external CDN assets.

| Showcase | Category | Description | Live Demo |
| --- | --- | --- | --- |
| **WYVERN HUNT 3D** | Procedural PBR 3D | 100% programmatic sculpted 3D Wyvern & Dragonscale Armor (Voronoi scales, forged steel, 3×3 PCF shadows, HDR bloom) + Greatblade charge combat & X clip recording | [Hunt](https://caphtech.github.io/skellift/demo/wyvern_hunt.html) |
| **NEON SLASH** | Game • Record & Share | Play as a glowing privacy avatar in a 60s synthwave game — record clips with synth audio & post to X | [Play](https://caphtech.github.io/skellift/demo/neon_slash.html) |
| **AURA FLOW** | Art & Audio | 1,000 luminous particles + spatial pentatonic synth + clip recording & X share | [Launch](https://caphtech.github.io/skellift/demo/aura_flow.html) |
| **REP STUDIO** | Fitness B2B | Sports-tech rep counter HUD (`Arm Raise`, `Squat`, `Jumping Jack`), angle arcs, ROM sparkline & CSV export | [Launch](https://caphtech.github.io/skellift/demo/rep_studio.html) |
| **PRIVACY AVATAR** | Privacy B2B | Zero-video hologram avatar driven by **204 B/frame** keypoints + clip recording & X share | [Launch](https://caphtech.github.io/skellift/demo/privacy_avatar.html) |
| **SkelLift Studio** | Utility (2D+3D) | Live 2D+3D geometric alignment & interactive 360° 3D skeleton viewer (`KineLift-3D` enabled!) | [Open](https://caphtech.github.io/skellift/demo/studio.html) |
| **Device Bench** | Benchmark | Measure your own device + 60-second thermal soak test | [Run](https://caphtech.github.io/skellift/demo/bench.html) |

## Verified Real-Device Benchmarks (FP16 WebGPU)

| Device / Browser | Pipeline / Model | Avg Time | Avg GPU | Throughput |
| --- | --- | ---: | ---: | ---: |
| Mac Studio M4 Max (Chrome, 1280×720) | v2 arch* (256×320, FP16) + KineDet-nano | 5.55 ms (live avg) | 4.43 ms | **160.4 FPS** (window) |
| iPhone Air (Safari WebGPU) | v2 arch* (2D) + KineLift-3D** (3D) | 16.3–18.1 ms | 15.4 ms | **55.3–61.3 FPS est.** |
| iPhone Air (Safari WebGPU) | v1 public preview (192×256, FP16) | 4.33 ms | 3.13 ms | **230.8 FPS** |
| iPhone Air (Safari WebGPU) | KineDet-nano Detector (320×256, FP16) | 9.74 ms | 7.14 ms | **102.6 FPS** |
| iPhone Air (Safari WASM CPU) | KineLift-3D** (850 KB, 30 tensors) | 0.25 ms | — | **4,071.7 FPS** |
| iPhone Air (Safari, 60s Continuous Soak) | v2 arch* (256×320) + KineLift-3D** (3,383 frames, 0 crashes) | 17.72 ms (p95 23.84 ms) | 15.46 → 23.42 ms | **56.4 FPS avg** (0–30s: 61.0–61.7 / floor: **40.8 FPS**) |

> \* `v2` weights are internal benchmark-only (not distributed). Commercial `v2.1` shares the identical architecture and is currently training. \*\* `KineLift-3D` is included in the public PolyForm NC preview (commercial production use requires a Commercial EULA). Synthetic-tensor FPS is `1000 / avg inference ms`; combined values are summed estimates.
> **60s Soak Note (iPhone Air / Safari WebGPU)**: 3,383 consecutive frames completed with zero crashes or device losses. The late dip (`61.6 → 40.8 FPS`) reflects fanless thermal throttling while staying well above 30 FPS real-time.

## Repository Layout

- [`sdk/`](sdk/) — **MIT-licensed** JavaScript/TypeScript wrapper (`sdk/index.js`, `sdk/index.d.ts`, zero runtime deps)
- [`engine/`](engine/) — Rust/WASM + WGSL inference engine (`skellift-webgpu`)
- [`demo/`](demo/) — Interactive showcase gallery, Studio, and benchmark apps (weights served from GitHub Releases)

## License Split

| Component | License / Distribution |
| --- | --- |
| `sdk/` (JS/TS wrapper & types) | **MIT** ([`sdk/LICENSE`](sdk/LICENSE) — excludes engine & weights) |
| `engine/` WASM/WGSL engine + `demo/` UI + public preview weights (`KDT1`, `KFW1`, `K3D1`) | **PolyForm Noncommercial 1.0.0** ([`LICENSE-NC.md`](LICENSE-NC.md)) + 30-day internal non-production evaluation rider ([`EVALUATION-LICENSE.md`](EVALUATION-LICENSE.md)) |
| Commercial high-accuracy 2D (`v2.1 Commercial`) | **Subscriber-only Commercial EULA** (not included in this repository) |

For dataset, teacher model, pretraining lineage (including `facebookresearch/mae` CC-BY-NC 4.0), and Rust crate attributions, see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt).

## 5-Line Quickstart (Public Preview — 2D+3D)

Download `kineflow_v1_static.kfw`, `kinedet_nano.kdet`, and `kinelift_3d.k3d` from [GitHub Releases (`v0.1.0-preview`)](https://github.com/CAPHTECH/skellift/releases/tag/v0.1.0-preview) into `demo/`.

```js
import { createSkelLift } from './sdk/index.js';

const skel = await createSkelLift({
  wasmModuleUrl: '/engine/pkg/skellift_webgpu.js',
  poseModelUrl: '/demo/kineflow_v1_static.kfw',
  detectorModelUrl: '/demo/kinedet_nano.kdet',
  lifter3dModelUrl: '/demo/kinelift_3d.k3d',
  filter: 'snappy', // automatic Safari canvas-rgba fallback built in
});

const { keypoints2d, keypoints3d, gpuMs } = await skel.estimate(videoElement);
```

For subscriber-only production accuracy, swap `poseModelUrl` to your licensed `v2.1 Commercial` model.

## Build & Test Locally

```bash
cd engine && ./build.sh
RUSTFLAGS="--cfg=web_sys_unstable_apis" cargo test --locked
cd .. && node sdk/test_sdk.mjs
python3 demo/serve.py
# http://127.0.0.1:8080/demo/index.html
# http://127.0.0.1:8080/demo/neon_slash.html
# http://127.0.0.1:8080/demo/aura_flow.html
# http://127.0.0.1:8080/demo/rep_studio.html
# http://127.0.0.1:8080/demo/privacy_avatar.html
```

To test on an iPhone/iPad over your local network with self-signed HTTPS:

```bash
python3 demo/serve.py --lan --https --port 8443
```

## Commercial Licensing & Early Access

Planned fixed-annual pricing (zero MAU tax): **Startup $490/yr**, **Business $1,900/yr**, **OEM $6,000+/yr**.
For 30-day internal evaluation or commercial early access, please post in [GitHub Discussions](https://github.com/CAPHTECH/skellift/discussions).

---

> **Notice:** SkelLift is a B2B developer software component intended for business entities and adult developers (18+). It outputs geometric skeletal keypoint estimates only — **not** medical diagnosis, clinical assessment, treatment, or health advice.
