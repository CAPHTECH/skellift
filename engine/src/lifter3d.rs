//! KineLift-3D (`K3D1`): Ultra-lightweight pure-Rust/WASM 2D -> 3D skeleton lifter (~0.1 ms).

use std::f32::consts::PI;

use js_sys::Float32Array;
use wasm_bindgen::prelude::*;

use crate::weights::{fnv1a_32, parse_kfw, WeightFormat};

pub const NUM_KPTS_3D: usize = 17;
pub const IN_DIM: usize = NUM_KPTS_3D * 3; // 51
pub const HIDDEN_DIM: usize = 256;
pub const NUM_BLOCKS: usize = 3;
pub const CONF_THR: f32 = 0.25;
const LN_EPS: f32 = 1e-5;
const MIN_CONF_FILTER: f32 = 0.20;

/// IEEE-754 binary16 (half precision) -> f32 decoder (zero external deps).
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let mant = (bits & 0x03ff) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal half -> normalize
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Shared normalization contract for 2D->3D lifting (hip/shoulder-centered, aspect-corrected).
pub fn normalize_2d_for_lifter(kpts_2d: &[f32; IN_DIM], aspect: f32) -> [f32; IN_DIM] {
    let mut px = [0.0f32; NUM_KPTS_3D];
    let mut py = [0.0f32; NUM_KPTS_3D];
    let mut sc = [0.0f32; NUM_KPTS_3D];
    let mut vis = [false; NUM_KPTS_3D];

    let mut vis_cnt = 0.0f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;

    for i in 0..NUM_KPTS_3D {
        let x = kpts_2d[i * 3] * aspect;
        let y = kpts_2d[i * 3 + 1];
        let s = kpts_2d[i * 3 + 2];
        px[i] = x;
        py[i] = y;
        sc[i] = s;
        if s >= CONF_THR && x.is_finite() && y.is_finite() {
            vis[i] = true;
            vis_cnt += 1.0;
            sum_x += x;
            sum_y += y;
        }
    }

    let inv_cnt = 1.0 / vis_cnt.max(1.0);
    let mean_x = sum_x * inv_cnt;
    let mean_y = sum_y * inv_cnt;

    let (rx, ry) = if vis[5] && vis[6] {
        (0.5 * (px[5] + px[6]), 0.5 * (py[5] + py[6]))
    } else if vis[5] {
        (px[5], py[5])
    } else if vis[6] {
        (px[6], py[6])
    } else {
        (mean_x, mean_y)
    };

    let dist = |i: usize, j: usize| -> f32 { (px[i] - px[j]).hypot(py[i] - py[j]) };

    let scale = if vis[5] && vis[6] && vis[11] && vis[12] {
        let sh_mx = 0.5 * (px[5] + px[6]);
        let sh_my = 0.5 * (py[5] + py[6]);
        let hip_mx = 0.5 * (px[11] + px[12]);
        let hip_my = 0.5 * (py[11] + py[12]);
        let torso = (sh_mx - hip_mx).hypot(sh_my - hip_my);
        let sh_w = dist(5, 6);
        (torso / 0.50).max((sh_w / 0.36) * 0.7)
    } else if (vis[5] || vis[6]) && (vis[11] || vis[12]) {
        let sx = if vis[5] { px[5] } else { px[6] };
        let sy = if vis[5] { py[5] } else { py[6] };
        let hx = if vis[11] { px[11] } else { px[12] };
        let hy = if vis[11] { py[11] } else { py[12] };
        (sx - hx).hypot(sy - hy) / 0.50
    } else if vis[5] && vis[6] {
        let sh_w = dist(5, 6);
        let head_term = if vis[0] {
            let sh_mx = 0.5 * (px[5] + px[6]);
            let sh_my = 0.5 * (py[5] + py[6]);
            (px[0] - sh_mx).hypot(py[0] - sh_my) / 0.22
        } else {
            0.0
        };
        (sh_w / 0.36).max(head_term)
    } else {
        let mut sq_sum = 0.0f32;
        for i in 0..NUM_KPTS_3D {
            if vis[i] {
                let dx = px[i] - rx;
                let dy = py[i] - ry;
                sq_sum += dx * dx + dy * dy;
            }
        }
        (sq_sum * inv_cnt).sqrt() / 0.30
    }
    .max(0.05);

    let inv_s = 1.0 / scale;
    let mut feat = [0.0f32; IN_DIM];
    for i in 0..NUM_KPTS_3D {
        if vis[i] {
            feat[i * 3] = ((px[i] - rx) * inv_s).clamp(-3.5, 3.5);
            feat[i * 3 + 1] = ((py[i] - ry) * inv_s).clamp(-3.5, 3.5);
            feat[i * 3 + 2] = sc[i];
        }
    }
    feat
}

struct LinearLayer {
    in_dim: usize,
    out_dim: usize,
    w: Vec<f32>, // [out_dim, in_dim]
    b: Vec<f32>, // [out_dim]
}

impl LinearLayer {
    #[inline]
    fn forward(&self, x: &[f32], out: &mut [f32]) {
        let in_d = self.in_dim;
        for o in 0..self.out_dim {
            let row = &self.w[o * in_d..(o + 1) * in_d];
            let mut acc = self.b[o];
            // Unroll 4x for tight WASM SIMD/scalar throughput
            let chunks = in_d / 4;
            let mut i = 0;
            for _ in 0..chunks {
                acc += row[i] * x[i]
                    + row[i + 1] * x[i + 1]
                    + row[i + 2] * x[i + 2]
                    + row[i + 3] * x[i + 3];
                i += 4;
            }
            while i < in_d {
                acc += row[i] * x[i];
                i += 1;
            }
            out[o] = acc;
        }
    }
}

struct LayerNorm {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl LayerNorm {
    #[inline]
    fn forward_silu_inplace(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mut sum = 0.0f32;
        for &v in x.iter() {
            sum += v;
        }
        let mean = sum / n;
        let mut var_sum = 0.0f32;
        for &v in x.iter() {
            let d = v - mean;
            var_sum += d * d;
        }
        let inv_std = 1.0 / (var_sum / n + LN_EPS).sqrt();
        for (i, v) in x.iter_mut().enumerate() {
            let norm = (*v - mean) * inv_std * self.w[i] + self.b[i];
            *v = silu(norm);
        }
    }
}

struct ResBlock {
    fc1: LinearLayer,
    ln1: LayerNorm,
    fc2: LinearLayer,
    ln2: LayerNorm,
}

pub struct KineLift3dNet {
    in_fc: LinearLayer,
    in_ln: LayerNorm,
    blocks: Vec<ResBlock>,
    out_fc: LinearLayer,
    num_tensors: usize,
}

fn read_tensor_f32(
    map: &std::collections::HashMap<u32, crate::weights::TensorSlice>,
    blob: &[u8],
    name: &str,
    expected_elems: usize,
) -> Result<Vec<f32>, String> {
    let slice = map
        .get(&fnv1a_32(name.as_bytes()))
        .ok_or_else(|| format!("Missing K3D1 tensor: {name}"))?;
    if slice.num_elems as usize != expected_elems {
        return Err(format!(
            "K3D1 tensor {name} size mismatch: got {}, expected {expected_elems}",
            slice.num_elems
        ));
    }
    let start = (slice.u32_offset as usize) * 4;
    let mut out = Vec::with_capacity(expected_elems);
    for i in 0..expected_elems {
        let p = start + i * 2;
        let bits = u16::from_le_bytes([blob[p], blob[p + 1]]);
        out.push(f16_to_f32(bits));
    }
    Ok(out)
}

impl KineLift3dNet {
    pub fn from_k3d_bytes(bytes: &[u8]) -> Result<Self, String> {
        let (fmt, map, blob) = parse_kfw(bytes)?;
        if fmt != WeightFormat::K3d1 {
            return Err(format!("Expected K3D1 format, got {fmt:?}"));
        }

        let in_fc = LinearLayer {
            in_dim: IN_DIM,
            out_dim: HIDDEN_DIM,
            w: read_tensor_f32(&map, blob, "in.w", HIDDEN_DIM * IN_DIM)?,
            b: read_tensor_f32(&map, blob, "in.b", HIDDEN_DIM)?,
        };
        let in_ln = LayerNorm {
            w: read_tensor_f32(&map, blob, "in.ln.w", HIDDEN_DIM)?,
            b: read_tensor_f32(&map, blob, "in.ln.b", HIDDEN_DIM)?,
        };

        let mut blocks = Vec::with_capacity(NUM_BLOCKS);
        for i in 0..NUM_BLOCKS {
            let fc1 = LinearLayer {
                in_dim: HIDDEN_DIM,
                out_dim: HIDDEN_DIM,
                w: read_tensor_f32(&map, blob, &format!("b{i}.fc1.w"), HIDDEN_DIM * HIDDEN_DIM)?,
                b: read_tensor_f32(&map, blob, &format!("b{i}.fc1.b"), HIDDEN_DIM)?,
            };
            let ln1 = LayerNorm {
                w: read_tensor_f32(&map, blob, &format!("b{i}.ln1.w"), HIDDEN_DIM)?,
                b: read_tensor_f32(&map, blob, &format!("b{i}.ln1.b"), HIDDEN_DIM)?,
            };
            let fc2 = LinearLayer {
                in_dim: HIDDEN_DIM,
                out_dim: HIDDEN_DIM,
                w: read_tensor_f32(&map, blob, &format!("b{i}.fc2.w"), HIDDEN_DIM * HIDDEN_DIM)?,
                b: read_tensor_f32(&map, blob, &format!("b{i}.fc2.b"), HIDDEN_DIM)?,
            };
            let ln2 = LayerNorm {
                w: read_tensor_f32(&map, blob, &format!("b{i}.ln2.w"), HIDDEN_DIM)?,
                b: read_tensor_f32(&map, blob, &format!("b{i}.ln2.b"), HIDDEN_DIM)?,
            };
            blocks.push(ResBlock { fc1, ln1, fc2, ln2 });
        }

        let out_fc = LinearLayer {
            in_dim: HIDDEN_DIM,
            out_dim: IN_DIM,
            w: read_tensor_f32(&map, blob, "out.w", IN_DIM * HIDDEN_DIM)?,
            b: read_tensor_f32(&map, blob, "out.b", IN_DIM)?,
        };

        Ok(Self {
            in_fc,
            in_ln,
            blocks,
            out_fc,
            num_tensors: map.len(),
        })
    }

    pub fn forward_features(&self, feat: &[f32; IN_DIM]) -> [f32; IN_DIM] {
        let mut h = [0.0f32; HIDDEN_DIM];
        let mut r1 = [0.0f32; HIDDEN_DIM];
        let mut r2 = [0.0f32; HIDDEN_DIM];

        self.in_fc.forward(feat, &mut h);
        self.in_ln.forward_silu_inplace(&mut h);

        for blk in &self.blocks {
            blk.fc1.forward(&h, &mut r1);
            blk.ln1.forward_silu_inplace(&mut r1);
            blk.fc2.forward(&r1, &mut r2);
            blk.ln2.forward_silu_inplace(&mut r2);
            for i in 0..HIDDEN_DIM {
                h[i] += r2[i];
            }
        }

        let mut out = [0.0f32; IN_DIM];
        self.out_fc.forward(&h, &mut out);
        out
    }

    pub fn forward_raw(&self, kpts_2d: &[f32; IN_DIM], aspect: f32) -> [f32; IN_DIM] {
        let feat = normalize_2d_for_lifter(kpts_2d, aspect);
        self.forward_features(&feat)
    }
}

#[derive(Clone, Copy)]
struct OneEuro1D {
    min_cutoff: f32,
    beta: f32,
    d_cutoff: f32,
    x_prev: Option<f32>,
    dx_prev: f32,
    t_prev: Option<f64>,
}

impl OneEuro1D {
    const fn new(min_cutoff: f32, beta: f32, d_cutoff: f32) -> Self {
        Self {
            min_cutoff,
            beta,
            d_cutoff,
            x_prev: None,
            dx_prev: 0.0,
            t_prev: None,
        }
    }

    fn reset(&mut self) {
        self.x_prev = None;
        self.dx_prev = 0.0;
        self.t_prev = None;
    }

    #[inline]
    fn alpha(cutoff: f32, dt: f32) -> f32 {
        let tau = 1.0 / (2.0 * PI * cutoff);
        1.0 / (1.0 + tau / dt)
    }

    #[inline]
    fn filter(&mut self, x: f32, t_sec: f64, conf: f32) -> f32 {
        if !x.is_finite() {
            return self.x_prev.unwrap_or(0.0);
        }
        let (Some(x_prev), Some(t_prev)) = (self.x_prev, self.t_prev) else {
            self.x_prev = Some(x);
            self.t_prev = Some(t_sec);
            return x;
        };
        let dt = (t_sec - t_prev) as f32;
        if !dt.is_finite() || dt <= 1e-5 {
            return x_prev;
        }
        self.t_prev = Some(t_sec);

        let dx = (x - x_prev) / dt;
        let a_d = Self::alpha(self.d_cutoff, dt);
        let ed_x = a_d * dx + (1.0 - a_d) * self.dx_prev;
        self.dx_prev = ed_x;

        let scale = conf.clamp(MIN_CONF_FILTER, 1.0);
        let cutoff = self.min_cutoff + (self.beta * scale) * ed_x.abs();
        let a = Self::alpha(cutoff, dt);
        let x_hat = a * x + (1.0 - a) * x_prev;
        self.x_prev = Some(x_hat);
        x_hat
    }
}

pub struct Pose3dFilterBank {
    filters: [OneEuro1D; IN_DIM],
}

impl Pose3dFilterBank {
    pub const fn new(min_cutoff: f32, beta: f32) -> Self {
        Self {
            filters: [OneEuro1D::new(min_cutoff, beta, 2.0); IN_DIM],
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
    }

    pub fn apply(&mut self, coords_3d: &mut [f32; IN_DIM], kpts_2d: &[f32; IN_DIM], timestamp_ms: f64) {
        let t_sec = timestamp_ms * 0.001;
        for i in 0..NUM_KPTS_3D {
            let conf = kpts_2d[i * 3 + 2].clamp(0.0, 1.0);
            for axis in 0..3 {
                let idx = i * 3 + axis;
                coords_3d[idx] = self.filters[idx].filter(coords_3d[idx], t_sec, conf);
            }
        }
    }
}

#[wasm_bindgen]
pub struct PoseLifter3dEngine {
    net: KineLift3dNet,
    filter: Pose3dFilterBank,
}

#[wasm_bindgen]
impl PoseLifter3dEngine {
    pub fn create(weights_k3d: Vec<u8>) -> Result<PoseLifter3dEngine, JsValue> {
        let net = KineLift3dNet::from_k3d_bytes(&weights_k3d).map_err(|e| JsValue::from_str(&e))?;
        Ok(Self {
            net,
            filter: Pose3dFilterBank::new(2.5, 12.0),
        })
    }

    pub fn num_tensors(&self) -> usize {
        self.net.num_tensors
    }

    pub fn reset_state(&mut self) {
        self.filter.reset();
    }

    pub fn lift_2d_raw(
        &self,
        kpts_2d: &[f32],
        video_w: u32,
        video_h: u32,
    ) -> Result<Float32Array, JsValue> {
        if kpts_2d.len() < IN_DIM {
            return Err(JsValue::from_str("Expected 51 floats (17x3) for kpts_2d"));
        }
        let mut arr = [0.0f32; IN_DIM];
        arr.copy_from_slice(&kpts_2d[..IN_DIM]);
        let aspect = if video_h > 0 {
            video_w as f32 / video_h as f32
        } else {
            1.0
        };
        let out = self.net.forward_raw(&arr, aspect);
        Ok(Float32Array::from(&out[..]))
    }

    pub fn lift_2d(
        &mut self,
        kpts_2d: &[f32],
        video_w: u32,
        video_h: u32,
        timestamp_ms: f64,
    ) -> Result<Float32Array, JsValue> {
        if kpts_2d.len() < IN_DIM {
            return Err(JsValue::from_str("Expected 51 floats (17x3) for kpts_2d"));
        }
        let mut arr = [0.0f32; IN_DIM];
        arr.copy_from_slice(&kpts_2d[..IN_DIM]);
        let aspect = if video_h > 0 {
            video_w as f32 / video_h as f32
        } else {
            1.0
        };
        let mut out = self.net.forward_raw(&arr, aspect);
        self.filter.apply(&mut out, &arr, timestamp_ms);
        Ok(Float32Array::from(&out[..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decode_exact_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xbc00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x3555) - 0.33325195).abs() < 1e-4);
        assert!(f16_to_f32(0x7e00).is_nan());
        assert!(f16_to_f32(0x7c00).is_infinite());
    }

    #[test]
    fn normalize_front_and_desk_crop() {
        let mut kpts = [0.0f32; IN_DIM];
        // Front upright pose on 16:9
        kpts[0 * 3] = 0.5;
        kpts[0 * 3 + 1] = 0.2;
        kpts[0 * 3 + 2] = 0.9;
        kpts[5 * 3] = 0.58;
        kpts[5 * 3 + 1] = 0.35;
        kpts[5 * 3 + 2] = 0.95;
        kpts[6 * 3] = 0.42;
        kpts[6 * 3 + 1] = 0.35;
        kpts[6 * 3 + 2] = 0.95;
        kpts[11 * 3] = 0.55;
        kpts[11 * 3 + 1] = 0.70;
        kpts[11 * 3 + 2] = 0.9;
        kpts[12 * 3] = 0.45;
        kpts[12 * 3 + 1] = 0.70;
        kpts[12 * 3 + 2] = 0.9;

        let feat = normalize_2d_for_lifter(&kpts, 16.0 / 9.0);
        // Shoulders should be symmetric around X=0, Y=0
        assert!((feat[5 * 3] + feat[6 * 3]).abs() < 1e-5);
        assert!((feat[5 * 3 + 1]).abs() < 1e-5);
        assert!(feat[5 * 3] > 0.0 && feat[6 * 3] < 0.0);

        // Desk crop: mask hips (11,12) -> still finite & shoulder-centered
        kpts[11 * 3 + 2] = 0.0;
        kpts[12 * 3 + 2] = 0.0;
        let feat_desk = normalize_2d_for_lifter(&kpts, 16.0 / 9.0);
        assert!((feat_desk[5 * 3] + feat_desk[6 * 3]).abs() < 1e-5);
        assert_eq!(feat_desk[11 * 3], 0.0);
        assert_eq!(feat_desk[11 * 3 + 2], 0.0);
        assert!(feat_desk.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn load_and_run_k3d1_real_or_synthetic() {
        let real_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../bench/kinelift_3d.k3d");
        let bytes = if real_path.exists() {
            std::fs::read(&real_path).expect("read kinelift_3d.k3d")
        } else {
            // Minimal valid synthetic K3D1 with zeros/ones
            let mut entries: Vec<(&str, usize, u16)> = vec![
                ("in.w", HIDDEN_DIM * IN_DIM, 0),
                ("in.b", HIDDEN_DIM, 0),
                ("in.ln.w", HIDDEN_DIM, 0x3c00),
                ("in.ln.b", HIDDEN_DIM, 0),
                ("out.w", IN_DIM * HIDDEN_DIM, 0),
                ("out.b", IN_DIM, 0),
            ];
            let names: Vec<String> = (0..NUM_BLOCKS)
                .flat_map(|i| {
                    vec![
                        format!("b{i}.fc1.w"),
                        format!("b{i}.fc1.b"),
                        format!("b{i}.ln1.w"),
                        format!("b{i}.ln1.b"),
                        format!("b{i}.fc2.w"),
                        format!("b{i}.fc2.b"),
                        format!("b{i}.ln2.w"),
                        format!("b{i}.ln2.b"),
                    ]
                })
                .collect();
            let mut all: Vec<(&str, usize, u16)> = entries.drain(..).collect();
            for n in &names {
                let sz = if n.contains("ln") || n.ends_with(".b") {
                    HIDDEN_DIM
                } else {
                    HIDDEN_DIM * HIDDEN_DIM
                };
                let fill = if n.contains("ln") && n.ends_with(".w") {
                    0x3c00
                } else {
                    0
                };
                all.push((n.as_str(), sz, fill));
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"K3D1");
            out.extend_from_slice(&(all.len() as u32).to_le_bytes());
            let mut blob = Vec::new();
            for (name, sz, fill) in &all {
                let off = blob.len() as u32;
                out.extend_from_slice(&fnv1a_32(name.as_bytes()).to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
                out.extend_from_slice(&(*sz as u32).to_le_bytes());
                out.extend_from_slice(&0u32.to_le_bytes());
                for _ in 0..*sz {
                    blob.extend_from_slice(&fill.to_le_bytes());
                }
                while blob.len() % 4 != 0 {
                    blob.push(0);
                }
            }
            out.extend_from_slice(&blob);
            out
        };

        let net = KineLift3dNet::from_k3d_bytes(&bytes).expect("parse K3D1");
        assert_eq!(net.num_tensors, 30);
        let mut kpts = [0.0f32; IN_DIM];
        kpts[5 * 3] = 0.56;
        kpts[5 * 3 + 1] = 0.3;
        kpts[5 * 3 + 2] = 0.9;
        kpts[6 * 3] = 0.44;
        kpts[6 * 3 + 1] = 0.3;
        kpts[6 * 3 + 2] = 0.9;
        let out = net.forward_raw(&kpts, 16.0 / 9.0);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
