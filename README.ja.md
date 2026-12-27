# SkelLift — Client-Side WebGPU 2D+3D Pose Estimation SDK

**[English README](README.md) | [ライブデモ (日本語)](https://caphtech.github.io/skellift/demo/index.ja.html) | [Live Demo (EN)](https://caphtech.github.io/skellift/demo/index.html) | [v0.1.0-preview Release](https://github.com/CAPHTECH/skellift/releases/tag/v0.1.0-preview)**

Copyright (c) 2026 **CAPH TECH Inc.**

ブラウザ上でカメラ映像を外部送信せず、**Rust/WASM + WGSL Compute Shader** で **人物検出（`KineDet-nano`）→ 2D 姿勢推定 → 0.25 ms 3D リフティング（`KineLift-3D`）** を実行するクライアントサイド WebGPU SDK です。

- **Chrome / Edge**: `GPUDevice.importExternalTexture()` によるゼロコピー GPU 推論
- **iPhone Safari (WebGPU)**: WebKit の外部テクスチャ不具合を回避する自動 `canvas-rgba` 経路内蔵（`sdk/index.js`）

## ライブショーケース（GitHub Pages）

全デモが **実機カメラ**（Chrome / iOS Safari WebGPU）と **カメラ不要の Demo Motion モード** の両方に対応しています（外部 CDN 不使用）。

| ショーケース | カテゴリ | 内容 | デモ |
| --- | --- | --- | --- |
| **WYVERN HUNT 3D** | Procedural PBR 3D | 完全プログラム記述の 3D 飛竜＆竜鱗鎧（Voronoi 竜鱗・鍛造鋼・3×3 PCF 影・HDR ブルーム）。大剣溜め斬り・録画・X 投稿対応 | [起動](https://caphtech.github.io/skellift/demo/wyvern_hunt.html) |
| **NEON SLASH** | Game • Record & Share | 発光アバターで遊べる60秒ネオンゲーム。音付き録画＋X投稿対応（座ったまま可） | [起動](https://caphtech.github.io/skellift/demo/neon_slash.html) |
| **AURA FLOW** | Art & Audio | 体の動きで 1,000 個の光粒子とペンタトニック空間シンセ＋録画・X投稿対応 | [起動](https://caphtech.github.io/skellift/demo/aura_flow.html) |
| **REP STUDIO** | Fitness B2B | 回数カウント（Arm Raise / Squat / Jumping Jack）、角度アーク、可動レンジ、CSV 出力 | [起動](https://caphtech.github.io/skellift/demo/rep_studio.html) |
| **PRIVACY AVATAR** | Privacy B2B | カメラ映像を出さず **204 B/frame** の骨格座標だけでアバター駆動＋録画・X投稿対応 | [起動](https://caphtech.github.io/skellift/demo/privacy_avatar.html) |
| **SkelLift Studio** | Utility (2D+3D) | 2D+3D 幾何アライメント可視化・360° 回転ビュー（`KineLift-3D` 公開プレビュー対応） | [起動](https://caphtech.github.io/skellift/demo/studio.html) |
| **Device Bench** | Benchmark | 実機ベンチマーク＆60秒サーマルソークテスト | [起動](https://caphtech.github.io/skellift/demo/bench.html) |

## 実機ベンチマーク（FP16 WebGPU 実測）

| デバイス / ブラウザ | モデル / パイプライン | Avg 時間 | Avg GPU | スループット |
| --- | --- | ---: | ---: | ---: |
| Mac Studio M4 Max (Chrome, 1280×720) | v2 構成* (256×320, FP16) + KineDet-nano | 5.55 ms (live avg) | 4.43 ms | **160.4 FPS** (window) |
| iPhone Air (Safari WebGPU) | v2 構成* (2D) + KineLift-3D** (3D) | 16.3–18.1 ms | 15.4 ms | **55.3–61.3 FPS est.** |
| iPhone Air (Safari WebGPU) | v1 公開軽量版 (192×256, FP16) | 4.33 ms | 3.13 ms | **230.8 FPS** |
| iPhone Air (Safari WebGPU) | KineDet-nano (320×256, FP16) | 9.74 ms | 7.14 ms | **102.6 FPS** |
| iPhone Air (Safari WASM CPU) | KineLift-3D** (850 KB, 30t) | 0.25 ms | — | **4,071.7 FPS** |
| iPhone Air (Safari WebGPU, 60s 連続ソーク) | v2 構成* (256×320) + KineLift-3D**（3,383f / 無停止） | 17.72 ms (p95 23.84 ms) | 15.46 → 23.42 ms | **56.4 FPS 平均**（0–30s: 61.0–61.7 / 熱ダレ後 50–60s: **40.8 FPS**） |

> \* `v2` は社内ベンチ専用（非配布）。商用 `v2.1` は同一構成で学習中。 \*\* `KineLift-3D` は公開 PolyForm NC プレビュー同梱（商用本番利用には商用 EULA が必要）。

## ライセンス分離設計

| 対象 | ライセンス / 配布区分 |
| --- | --- |
| `sdk/`（JS/TS ラッパー・型定義） | **MIT**（[`sdk/LICENSE`](sdk/LICENSE) ※エンジン・重みには非適用） |
| `engine/` WASM/WGSL エンジン＋`demo/` UI＋公開プレビュー重み（`KDT1` / `KFW1` / `K3D1`） | **PolyForm Noncommercial 1.0.0**（[`LICENSE-NC.md`](LICENSE-NC.md)）+ 30日間社内非本番評価ライダー（[`EVALUATION-LICENSE.md`](EVALUATION-LICENSE.md)） |
| 商用高精度 2D（`v2.1 Commercial`） | **契約者限定・商用 EULA のみ**（リポジトリ非同梱） |

第三者データセット・教師モデル・事前学習系譜（`facebookresearch/mae` CC-BY-NC 4.0 を含む）・依存クレートの帰属表示は [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) および [`LICENSE-APACHE-2.0.txt`](LICENSE-APACHE-2.0.txt) をご覧ください。

---

> **Notice:** 本ソフトウェアは 18 歳以上の開発者向け B2B 推論コンポーネントです。出力は骨格座標の幾何計測値のみであり、医療診断・治療・健康助言を目的とするものではありません。
