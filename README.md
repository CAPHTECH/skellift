# SkelLift — Client-Side WebGPU 2D+3D Pose Estimation SDK

Copyright (c) 2026 **CAPH TECH Inc.**

ブラウザ上でカメラ映像を外部送信せず、**Rust/WASM + WGSL Compute Shader** で **人物検出（`KineDet-nano`）→ 2D 姿勢推定 → 0.25 ms 3D リフティング（`KineLift-3D`, 契約者限定）** を実行するクライアントサイド WebGPU SDK です。

- **Chrome / Edge**: `GPUDevice.importExternalTexture()` によるゼロコピー GPU 推論
- **iPhone Safari (WebGPU)**: WebKit の外部テクスチャ不具合を回避する自動 `canvas-rgba` 経路内蔵（`sdk/index.js`）

## 実機ベンチマーク（FP16 WebGPU 実測）

| デバイス / ブラウザ | モデル / パイプライン | Avg 時間 | Avg GPU | スループット |
| --- | --- | ---: | ---: | ---: |
| Mac Studio M4 Max (Chrome, 1280×720) | v2 構成* (256×320, FP16) + KineDet-nano | 5.55 ms (live avg) | 4.43 ms | **160.4 FPS** (window) |
| iPhone Air (Safari WebGPU) | v2 構成* (2D) + KineLift-3D** (3D) | 16.3–18.1 ms | 15.4 ms | **55.3–61.3 FPS est.** |
| iPhone Air (Safari WebGPU) | v1 公開軽量版 (192×256, FP16) | 4.33 ms | 3.13 ms | **230.8 FPS** |
| iPhone Air (Safari WebGPU) | KineDet-nano (320×256, FP16) | 9.74 ms | 7.14 ms | **102.6 FPS** |
| iPhone Air (Safari WASM CPU) | KineLift-3D** (850 KB, 30t) | 0.25 ms | — | **4,071.7 FPS** |
| iPhone Air (Safari WebGPU, 60s 連続ソーク) | v2 構成* (256×320) + KineLift-3D**（3,383f / 無停止） | 17.72 ms (p95 23.84 ms) | 15.46 → 23.42 ms | **56.4 FPS 平均**（0–30s: 61.0–61.7 / 熱ダレ後 50–60s: **40.8 FPS**） |

> \* `v2` は社内ベンチ専用（非配布）。商用 `v2.1` は同一構成で学習中。 \*\* `KineLift-3D` は契約者限定（公開プレビュー非同梱）。合成テンソルベンチの FPS は平均推論時間の逆数（合算値は推定値）。
> **60 秒連続負荷テスト詳細（iPhone Air / Safari WebGPU）**: 3,383 フレーム連続完走（クラッシュ・Device Loss 0 回）。`50–60s` の低下はファンレス筐体のサーマルスロットリング由来で、下限でも 30 FPS リアルタイム基準を上回ります。

## リポジトリ構成

- [`sdk/`](sdk/) — **MIT ライセンス**の TypeScript/JS ラッパー（`sdk/index.js` / `sdk/index.d.ts`）
- [`engine/`](engine/) — Rust/WASM + WGSL 推論エンジン本体（`skellift-webgpu`）
- [`demo/`](demo/) — ブラウザ検証環境・デモ UI（モデル重み本体は Release 配布）
  - [`demo/index.html`](demo/index.html) — SDK 概要・ベンチマーク・価格表
  - [`demo/sdk_demo.html`](demo/sdk_demo.html) — SDK 最小ライブ 2D デモ
  - [`demo/studio.html`](demo/studio.html) — SkelLift Studio（姿勢アライメント可視化・公開版は 2D）
  - [`demo/bench.html`](demo/bench.html) — モバイル対応ベンチマーク＆60秒安定性ソークテスト
  - `demo/serve.py` — ローカル配信サーバ（`--lan --https` で iPhone 実機接続対応）

## ライセンス分離設計

| 対象 | ライセンス / 配布区分 |
| --- | --- |
| `sdk/`（JS/TS ラッパー・型定義） | **MIT**（[`sdk/LICENSE`](sdk/LICENSE) ※エンジン・重みには非適用） |
| `engine/` WASM/WGSL エンジン＋`demo/` UI＋公開軽量重み（`KDT1` / `KFW1`） | **PolyForm Noncommercial 1.0.0**（[`LICENSE-NC.md`](LICENSE-NC.md)）+ 30日間社内非本番評価ライダー（[`EVALUATION-LICENSE.md`](EVALUATION-LICENSE.md)） |
| 商用高精度 2D（`v2.1 Commercial`）・3D（`K3D1`） | **契約者限定・商用 EULA のみ**（リポジトリ非同梱） |

第三者データセット・蒸留教師モデル・事前学習系譜（`facebookresearch/mae` CC-BY-NC 4.0 を含む）・依存クレートの帰属表示は [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) および [`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt) をご覧ください。

## 1. クイックスタート（公開プレビュー 2D）

GitHub Releases（`v0.1.0-preview`）から公開軽量重み `kineflow_v1_static.kfw` と `kinedet_nano.kdet` を `demo/` へ配置した上で利用します。

```js
import { createSkelLift } from './sdk/index.js';

const skel = await createSkelLift({
  wasmModuleUrl: '/engine/pkg/skellift_webgpu.js',
  poseModelUrl: '/demo/kineflow_v1_static.kfw',
  detectorModelUrl: '/demo/kinedet_nano.kdet',
  filter: 'snappy', // Safari/WebKit は自動で canvas-rgba 経路へ切替
});

const { keypoints2d, gpuMs } = await skel.estimate(videoElement);
```

※契約者向け商用 2D+3D 版では、`poseModelUrl` に商用 `v2.1` モデル、`lifter3dModelUrl` に `kinelift_3d.k3d` を指定します。

## 2. ビルド & テスト

```bash
cd engine && ./build.sh
RUSTFLAGS="--cfg=web_sys_unstable_apis" cargo test --locked
cd .. && node sdk/test_sdk.mjs
python3 demo/serve.py
# http://127.0.0.1:8080/demo/index.html
# http://127.0.0.1:8080/demo/sdk_demo.html
# http://127.0.0.1:8080/demo/studio.html
# http://127.0.0.1:8080/demo/bench.html
```

iPhone 実機（Safari WebGPU）で確認する場合は LAN HTTPS モードを使用します：

```bash
python3 demo/serve.py --lan --https --port 8443
```

---

> **Notice:** 本ソフトウェアは 18 歳以上の開発者向け B2B 推論コンポーネントです。出力は骨格座標の幾何計測値のみであり、医療診断・治療・健康助言を目的とするものではありません。
