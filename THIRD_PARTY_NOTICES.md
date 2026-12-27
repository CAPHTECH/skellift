# Third-Party Notices

This file documents third-party datasets, upstream teacher models, and runtime/build dependencies associated with **SkelLift** (`CAPH TECH Inc.`).

---

## 1. Datasets & Annotations

### 1.1 MS COCO 2017 Keypoints & Instances Annotations
- **Use:** Training and evaluation of `KineDet-nano` (`KDT1`, `instances_train2017.json`), public lightweight 2D model (`KFW1`, `person_keypoints_train2017.json`), and subscriber-only `v2.1 Commercial` (`person_keypoints_train2017.json`).
- **Annotation License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
  - Full license text: https://creativecommons.org/licenses/by/4.0/
  - Official COCO Terms of Use: https://cocodataset.org/#termsofuse
- **Important Notice Regarding Images:** MS COCO does **not** own the copyright to the underlying Flickr images; image usage is subject to Flickr Terms of Use.
- **Citation:**
  > Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). *Microsoft COCO: Common Objects in Context.* ECCV 2014.

---

## 2. Knowledge Distillation Teacher Models & Pretraining Lineage

### 2.1 Public Lightweight 2D Model (`KFW1` / `kineflow_v1_static.kfw`)
- **Teacher Model:** `usyd-community/vitpose-base-simple` (HuggingFace commit `a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45`), verified bit-exact (`199/199` tensors, `max_abs_diff = 0.0`) against `nielsr/vitpose-original-checkpoints/vitpose-b-simple.pth` (COCO-only 210 epoch training).
- **Teacher Repo License:** **Apache License, Version 2.0** (Copyright 2018-2020 Open-MMLab / ViTAE-Transformer Authors). Copy included in `LICENSE-APACHE-2.0.txt`. Upstream `NOTICE` file: none present (`HTTP 404` verified 2026-12-27).
- **Upstream Pretraining Lineage (Disclosure):** Per `ViTAE-Transformer/ViTPose` README, ViTPose-B weights are initialized from `facebookresearch/mae` pretrained on **ImageNet-1K**. The `facebookresearch/mae` repository license is **CC-BY-NC 4.0**. `KFW1` is a distinct, newly trained student architecture that does not redistribute MAE or ViTPose weights; `KFW1` is distributed publicly **under PolyForm Noncommercial 1.0.0 only**.

### 2.2 Subscriber-Only Commercial 2D Model (`v2.1 Commercial`)
- **Teacher Model:** `usyd-community/vitpose-base` (HuggingFace commit `95be2991424e646950d656bb7fc15ec9be119700`), verified bit-exact (`211/211` tensors, `max_abs_diff = 0.0`) against `nielsr/vitpose-original-checkpoints/vitpose-b.pth` (COCO-only classic decoder, 210 epoch training).
- **Teacher Repo License:** **Apache License, Version 2.0** (Copyright 2018-2020 Open-MMLab / ViTAE-Transformer Authors). Copy included in `LICENSE-APACHE-2.0.txt`. Upstream `NOTICE` file: none present.
- **Upstream Pretraining Lineage (Disclosure):** Same `facebookresearch/mae` (**CC-BY-NC 4.0**) / ImageNet-1K initialization lineage as above. The student model (`v2.1 Commercial`) is a distinct, newly trained architecture and does not redistribute MAE or ViTPose weights.
- **Apache-2.0 §4 Precautionary Notice:** Although whether knowledge distillation creates a Derivative Work is legally unsettled, `CAPH TECH Inc.` includes a copy of the Apache-2.0 license text (`LICENSE-APACHE-2.0.txt`), identifies student models as distinct architectures, and preserves upstream attribution.
- **Citation:**
  > Xu, Y., Zhang, J., Zhang, Q., & Tao, D. (2022). *ViTPose: Simple Vision Transformer Baselines for Human Pose Estimation.* NeurIPS 2022.

### 2.3 `KineDet-nano` (`KDT1`)
- **Training:** Trained from scratch on MS COCO 2017 `instances_train2017.json` (person bounding boxes only). No external teacher model or pretrained weights.

### 2.4 `KineLift-3D` (`K3D1` / `kinelift_3d.k3d`, Public Preview under PolyForm NC)
- **Data Provenance:** 100% original procedural forward-kinematics generator. No external motion-capture datasets (no AMASS, Human3.6M, 3DPW, MPII, or AI Challenger). Distributed publicly under PolyForm Noncommercial 1.0.0; commercial/production use requires a Commercial EULA.

---

## 3. Open-Source Rust / WASM Dependencies (from `engine/Cargo.lock`)

Direct dependencies of `skellift-webgpu`:

| Crate | Version Spec | License |
| --- | --- | --- |
| `wasm-bindgen` | `0.2` (`0.2.126` in lock) | MIT OR Apache-2.0 |
| `wasm-bindgen-futures` | `0.4` (`0.4.76` in lock) | MIT OR Apache-2.0 |
| `js-sys` | `0.3` (`0.3.103` in lock) | MIT OR Apache-2.0 |
| `web-sys` | `0.3` (`0.3.103` in lock) | MIT OR Apache-2.0 |
| `bytemuck` | `1.16` (`1.25.2` in lock) | Zlib OR Apache-2.0 OR MIT |

Transitive build/runtime dependencies (`proc-macro2`, `quote`, `syn`, `unicode-ident`, `rustversion`, `bumpalo`, `cfg-if`, `once_cell`, `pin-project-lite`, `slab`, `futures-core`, `futures-task`, `futures-util`, `wasm-bindgen-shared`, `wasm-bindgen-macro`, `wasm-bindgen-macro-support`) are licensed under MIT / Apache-2.0 (see respective crate manifests on crates.io).

The `@skellift/webgpu` JavaScript/TypeScript wrapper (`sdk/`) has zero runtime dependencies and is licensed under MIT (`sdk/LICENSE`).
