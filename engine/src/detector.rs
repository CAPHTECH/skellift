use crate::{
    build_conv2d_step_named, build_dw_step_named, build_pw_step_named, build_upsample_add_step,
    create_buf, create_uniform_buf, div_ceil, make_compute_pipeline, request_gpu_device,
    ComputeStep, Conv2dSpec, DwSpec, PreprocessParams, PwSpec, StepKind, TimestampProfiler,
    COPY_DST, COPY_SRC, MAP_READ, QUERY_RESOLVE, STORAGE,
};
use js_sys::{BigInt64Array, Float32Array};
use wasm_bindgen::prelude::*;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    GpuBindGroupDescriptor, GpuBindGroupEntry, GpuBuffer, GpuBufferBinding,
    GpuComputePassDescriptor, GpuComputePassTimestampWrites, GpuComputePipeline, GpuDevice,
    GpuExternalTextureDescriptor, GpuFilterMode, GpuQuerySetDescriptor, GpuQueryType, GpuSampler,
    GpuSamplerDescriptor, HtmlVideoElement,
};
use weights::{WeightFormat, WeightStore};

use crate::weights;

pub const DET_INPUT_W: u32 = 320;
pub const DET_INPUT_H: u32 = 256;
pub const DET_INPUT_ELEMS: usize = (3 * DET_INPUT_W * DET_INPUT_H) as usize;
pub const DET_GRID_H: u32 = 16;
pub const DET_GRID_W: u32 = 20;
pub const DET_OUT_ELEMS: usize = (5 * DET_GRID_H * DET_GRID_W) as usize;
const DET_OUT_BYTES: u32 = (DET_OUT_ELEMS * 4) as u32;
const MAX_DET_FEAT_BYTES: u32 = 24 * 128 * 160 * 4;
const DET_S3_BYTES: u32 = 128 * 16 * 20 * 4;

const DET_STAGES: &[(&str, u32, u32, u32, u32, u32)] = &[
    // (name, in_c, out_c, out_h, out_w, num_blocks)
    ("stage1", 24, 32, 64, 80, 1),
    ("stage2", 32, 64, 32, 40, 2),
    ("stage3", 64, 128, 16, 20, 3),
    ("stage4", 128, 192, 8, 10, 2),
];

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Computes normalized video-space RoI that letterboxes the entire frame into (dst_w, dst_h).
pub fn letterbox_roi(video_w: u32, video_h: u32, dst_w: u32, dst_h: u32) -> [f32; 4] {
    if video_w == 0 || video_h == 0 || dst_w == 0 || dst_h == 0 {
        return [0.0, 0.0, 1.0, 1.0];
    }
    let video_aspect = video_w as f32 / video_h as f32;
    let target_aspect = dst_w as f32 / dst_h as f32;
    if video_aspect >= target_aspect {
        let crop_h = video_aspect / target_aspect;
        [0.0, 0.5 - 0.5 * crop_h, 1.0, crop_h]
    } else {
        let crop_w = target_aspect / video_aspect;
        [0.5 - 0.5 * crop_w, 0.0, crop_w, 1.0]
    }
}

/// Maps normalized detector boxes [x0, y0, x1, y1, score] from letterbox space to video space.
pub fn unletterbox_boxes(boxes: &mut [[f32; 5]], roi: [f32; 4]) {
    let [rx, ry, rw, rh] = roi;
    for b in boxes.iter_mut() {
        b[0] = (rx + b[0] * rw).clamp(0.0, 1.0);
        b[1] = (ry + b[1] * rh).clamp(0.0, 1.0);
        b[2] = (rx + b[2] * rw).clamp(0.0, 1.0);
        b[3] = (ry + b[3] * rh).clamp(0.0, 1.0);
    }
}

/// Pure-Rust decoder matching the KDT1 grid anchor & NMS specification.
pub fn decode_kinedet_output(
    raw: &[f32],
    grid_h: usize,
    grid_w: usize,
    score_thr: f32,
    iou_thr: f32,
    max_dets: usize,
) -> Vec<[f32; 5]> {
    let plane = grid_h * grid_w;
    if raw.len() < 5 * plane {
        return Vec::new();
    }

    let mut cands: Vec<[f32; 5]> = Vec::new();
    for y in 0..grid_h {
        let cy = (y as f32 + 0.5) / grid_h as f32;
        for x in 0..grid_w {
            let idx = y * grid_w + x;
            let score = sigmoid(raw[idx]);
            if score < score_thr {
                continue;
            }
            let cx = (x as f32 + 0.5) / grid_w as f32;
            let l = sigmoid(raw[plane + idx]);
            let t = sigmoid(raw[2 * plane + idx]);
            let r = sigmoid(raw[3 * plane + idx]);
            let b = sigmoid(raw[4 * plane + idx]);
            cands.push([
                (cx - l).clamp(0.0, 1.0),
                (cy - t).clamp(0.0, 1.0),
                (cx + r).clamp(0.0, 1.0),
                (cy + b).clamp(0.0, 1.0),
                score,
            ]);
        }
    }

    cands.sort_by(|a, b| b[4].partial_cmp(&a[4]).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<[f32; 5]> = Vec::with_capacity(max_dets.min(cands.len()));
    for cand in cands {
        if keep.len() >= max_dets {
            break;
        }
        let mut suppressed = false;
        for prev in &keep {
            let xx0 = cand[0].max(prev[0]);
            let yy0 = cand[1].max(prev[1]);
            let xx1 = cand[2].min(prev[2]);
            let yy1 = cand[3].min(prev[3]);
            let iw = (xx1 - xx0).max(0.0);
            let ih = (yy1 - yy0).max(0.0);
            let inter = iw * ih;
            let area_c = (cand[2] - cand[0]).max(0.0) * (cand[3] - cand[1]).max(0.0);
            let area_p = (prev[2] - prev[0]).max(0.0) * (prev[3] - prev[1]).max(0.0);
            let iou = inter / (area_c + area_p - inter).max(1e-6);
            if iou > iou_thr {
                suppressed = true;
                break;
            }
        }
        if !suppressed {
            keep.push(cand);
        }
    }
    keep
}

#[wasm_bindgen]
pub struct PersonDetectorEngine {
    device: GpuDevice,
    sampler: GpuSampler,
    preprocess_pipeline: GpuComputePipeline,
    conv2d_pipeline: GpuComputePipeline,
    dw_pipeline: GpuComputePipeline,
    dw_tiled_pipeline: GpuComputePipeline,
    pw_pipeline: GpuComputePipeline,
    upsample_add_pipeline: GpuComputePipeline,
    input_tensor_buf: GpuBuffer,
    _feat_a: GpuBuffer,
    _feat_b: GpuBuffer,
    _feat_c: GpuBuffer,
    _feat_s3: GpuBuffer,
    output_det_buf: GpuBuffer,
    staging_buf: GpuBuffer,
    preprocess_params_buf: GpuBuffer,
    weights: WeightStore,
    steps: Vec<ComputeStep>,
    profiler: Option<TimestampProfiler>,
    has_f16: bool,
    last_gpu_ms: f32,
    raw_scratch: Vec<f32>,
}

#[wasm_bindgen]
impl PersonDetectorEngine {
    pub async fn create(weights_kdet: Vec<u8>) -> Result<PersonDetectorEngine, JsValue> {
        let (device, has_ts, has_f16) = request_gpu_device().await?;
        let profiler = if has_ts {
            let query_set = device
                .create_query_set(&GpuQuerySetDescriptor::new(2, GpuQueryType::Timestamp))?;
            let resolve_buf = create_buf(&device, 16, QUERY_RESOLVE | COPY_SRC)?;
            let staging_buf = create_buf(&device, 16, COPY_DST | MAP_READ)?;
            Some(TimestampProfiler {
                query_set,
                resolve_buf,
                staging_buf,
            })
        } else {
            None
        };

        let weights = WeightStore::from_kfw_bytes(&device, &weights_kdet)?;
        if weights.format != WeightFormat::Kdt1 {
            return Err(JsValue::from_str(&format!(
                "Expected KDT1 detector weights, got {:?}",
                weights.format
            )));
        }

        let sampler_desc = GpuSamplerDescriptor::new();
        sampler_desc.set_mag_filter(GpuFilterMode::Linear);
        sampler_desc.set_min_filter(GpuFilterMode::Linear);
        let sampler = device.create_sampler_with_descriptor(&sampler_desc);

        let preprocess_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/preprocess.wgsl"));
        let conv2d_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/conv2d_silu.wgsl"));
        let dw_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/dw_conv_silu.wgsl"));
        let dw_tiled_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/dw_conv_tiled.wgsl"));
        let pw_wgsl = if has_f16 {
            include_str!("../shaders/pw_conv_tiled_f16.wgsl")
        } else {
            include_str!("../shaders/pw_conv_tiled.wgsl")
        };
        let pw_pipeline = make_compute_pipeline(&device, pw_wgsl);
        let upsample_add_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/upsample_add.wgsl"));

        let input_tensor_buf =
            create_buf(&device, (DET_INPUT_ELEMS * 4) as u32, STORAGE | COPY_DST)?;
        let feat_a = create_buf(&device, MAX_DET_FEAT_BYTES, STORAGE | COPY_SRC)?;
        let feat_b = create_buf(&device, MAX_DET_FEAT_BYTES, STORAGE | COPY_SRC)?;
        let feat_c = create_buf(&device, MAX_DET_FEAT_BYTES, STORAGE | COPY_SRC)?;
        let feat_s3 = create_buf(&device, DET_S3_BYTES, STORAGE | COPY_SRC)?;
        let output_det_buf = create_buf(&device, DET_OUT_BYTES, STORAGE | COPY_SRC)?;
        let staging_buf = create_buf(&device, DET_OUT_BYTES, COPY_DST | MAP_READ)?;
        let preprocess_params_buf = create_uniform_buf(
            &device,
            &PreprocessParams {
                dst_w: DET_INPUT_W,
                dst_h: DET_INPUT_H,
                _pad0: 0,
                _pad1: 0,
                roi_x0: 0.0,
                roi_y0: 0.0,
                roi_w: 1.0,
                roi_h: 1.0,
            },
        )?;

        let bufs = [&feat_a, &feat_b, &feat_c];
        let mut steps: Vec<ComputeStep> = Vec::with_capacity(48);

        // Stem: [3, 256, 320] -> [24, 128, 160]
        steps.push(build_conv2d_step_named(
            &device,
            &conv2d_pipeline,
            &weights,
            &input_tensor_buf,
            bufs[0],
            Conv2dSpec {
                name: "stem",
                in_c: 3,
                out_c: 24,
                in_h: DET_INPUT_H,
                in_w: DET_INPUT_W,
                out_h: 128,
                out_w: 160,
                ksize: 3,
                stride: 2,
                pad: 1,
                use_silu: true,
            },
            "w",
            "b",
        )?);

        let mut cur = 0usize;
        let mut cur_h = 128u32;
        let mut cur_w = 160u32;
        for &(stage_name, in_c, out_c, out_h, out_w, num_blocks) in DET_STAGES {
            let t1 = (cur + 1) % 3;
            let t2 = (cur + 2) % 3;
            // Stage 3's final block writes to `feat_s3` instead of `bufs[cur]`, so Stage 4 must read `feat_s3`.
            let stage_in = if stage_name == "stage4" {
                &feat_s3
            } else {
                bufs[cur]
            };
            steps.push(build_dw_step_named(
                &device,
                &dw_pipeline,
                &weights,
                stage_in,
                bufs[t1],
                DwSpec {
                    name: &format!("{stage_name}.down.dw"),
                    c: in_c,
                    in_h: cur_h,
                    in_w: cur_w,
                    out_h,
                    out_w,
                    ksize: 5,
                    stride: 2,
                    pad: 2,
                    use_silu: true,
                    tiled: false,
                },
                "w",
                "b",
            )?);
            steps.push(build_pw_step_named(
                &device,
                &pw_pipeline,
                &weights,
                bufs[t1],
                bufs[t2],
                None,
                PwSpec {
                    name: &format!("{stage_name}.down.pw"),
                    in_c,
                    out_c,
                    h: out_h,
                    w: out_w,
                    use_silu: true,
                },
                "w",
                "b",
            )?);
            cur = t2;
            cur_h = out_h;
            cur_w = out_w;

            for b in 0..num_blocks {
                let p = format!("{stage_name}.block{b}");
                let r1 = (cur + 1) % 3;
                let r2 = (cur + 2) % 3;
                let is_s3_last = stage_name == "stage3" && b + 1 == num_blocks;
                let out_dst = if is_s3_last { &feat_s3 } else { bufs[r1] };
                steps.push(build_dw_step_named(
                    &device,
                    &dw_tiled_pipeline,
                    &weights,
                    bufs[cur],
                    bufs[r1],
                    DwSpec {
                        name: &format!("{p}.dw"),
                        c: out_c,
                        in_h: cur_h,
                        in_w: cur_w,
                        out_h: cur_h,
                        out_w: cur_w,
                        ksize: 5,
                        stride: 1,
                        pad: 2,
                        use_silu: true,
                        tiled: true,
                    },
                    "w",
                    "b",
                )?);
                steps.push(build_pw_step_named(
                    &device,
                    &pw_pipeline,
                    &weights,
                    bufs[r1],
                    bufs[r2],
                    None,
                    PwSpec {
                        name: &format!("{p}.pw1"),
                        in_c: out_c,
                        out_c: out_c * 2,
                        h: cur_h,
                        w: cur_w,
                        use_silu: true,
                    },
                    "w",
                    "b",
                )?);
                steps.push(build_pw_step_named(
                    &device,
                    &pw_pipeline,
                    &weights,
                    bufs[r2],
                    out_dst,
                    Some(bufs[cur]),
                    PwSpec {
                        name: &format!("{p}.pw2"),
                        in_c: out_c * 2,
                        out_c,
                        h: cur_h,
                        w: cur_w,
                        use_silu: false,
                    },
                    "w",
                    "b",
                )?);
                if !is_s3_last {
                    cur = r1;
                }
            }
        }

        // FPN: s4 in bufs[cur], s3 in feat_s3
        let t1 = (cur + 1) % 3;
        let t2 = (cur + 2) % 3;
        steps.push(build_pw_step_named(
            &device,
            &pw_pipeline,
            &weights,
            bufs[cur],
            bufs[t1],
            None,
            PwSpec {
                name: "fpn.lat4",
                in_c: 192,
                out_c: 96,
                h: 8,
                w: 10,
                use_silu: false,
            },
            "w",
            "b",
        )?);
        steps.push(build_pw_step_named(
            &device,
            &pw_pipeline,
            &weights,
            &feat_s3,
            bufs[t2],
            None,
            PwSpec {
                name: "fpn.lat3",
                in_c: 128,
                out_c: 96,
                h: 16,
                w: 20,
                use_silu: false,
            },
            "w",
            "b",
        )?);
        steps.push(build_upsample_add_step(
            &device,
            &upsample_add_pipeline,
            bufs[t1],
            bufs[t2],
            bufs[cur],
            96,
            16,
            20,
            8,
            10,
        )?);
        steps.push(build_dw_step_named(
            &device,
            &dw_tiled_pipeline,
            &weights,
            bufs[cur],
            bufs[t1],
            DwSpec {
                name: "fpn.fuse_dw",
                c: 96,
                in_h: 16,
                in_w: 20,
                out_h: 16,
                out_w: 20,
                ksize: 5,
                stride: 1,
                pad: 2,
                use_silu: true,
                tiled: true,
            },
            "w",
            "b",
        )?);
        steps.push(build_pw_step_named(
            &device,
            &pw_pipeline,
            &weights,
            bufs[t1],
            bufs[t2],
            None,
            PwSpec {
                name: "fpn.fuse_pw",
                in_c: 96,
                out_c: 96,
                h: 16,
                w: 20,
                use_silu: true,
            },
            "w",
            "b",
        )?);
        steps.push(build_pw_step_named(
            &device,
            &pw_pipeline,
            &weights,
            bufs[t2],
            &output_det_buf,
            None,
            PwSpec {
                name: "head.det",
                in_c: 96,
                out_c: 5,
                h: 16,
                w: 20,
                use_silu: false,
            },
            "w",
            "b",
        )?);

        Ok(Self {
            device,
            sampler,
            preprocess_pipeline,
            conv2d_pipeline,
            dw_pipeline,
            dw_tiled_pipeline,
            pw_pipeline,
            upsample_add_pipeline,
            input_tensor_buf,
            _feat_a: feat_a,
            _feat_b: feat_b,
            _feat_c: feat_c,
            _feat_s3: feat_s3,
            output_det_buf,
            staging_buf,
            preprocess_params_buf,
            weights,
            steps,
            profiler,
            has_f16,
            last_gpu_ms: 0.0,
            raw_scratch: vec![0.0; DET_OUT_ELEMS],
        })
    }

    pub fn num_tensors(&self) -> usize {
        self.weights.len()
    }

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    pub fn has_timestamp_query(&self) -> bool {
        self.profiler.is_some()
    }

    pub fn has_shader_f16(&self) -> bool {
        self.has_f16
    }

    pub fn last_gpu_ms(&self) -> f32 {
        self.last_gpu_ms
    }

    pub fn letterbox_roi_for(&self, video_w: u32, video_h: u32) -> Float32Array {
        let roi = letterbox_roi(video_w, video_h, DET_INPUT_W, DET_INPUT_H);
        Float32Array::from(&roi[..])
    }

    /// Safari/WebKit-safe person detection taking a pre-letterboxed 320x256 RGBA buffer.
    pub async fn detect_rgba(
        &mut self,
        rgba: &[u8],
        video_w: u32,
        video_h: u32,
        score_thr: f32,
        iou_thr: f32,
        max_dets: usize,
    ) -> Result<Float32Array, JsValue> {
        let expected = (DET_INPUT_W * DET_INPUT_H * 4) as usize;
        if rgba.len() < expected {
            return Err(JsValue::from_str(&format!(
                "Expected at least {expected} RGBA bytes for {}x{}, got {}",
                DET_INPUT_W,
                DET_INPUT_H,
                rgba.len()
            )));
        }
        let roi = letterbox_roi(video_w, video_h, DET_INPUT_W, DET_INPUT_H);
        let chw = crate::rgba_to_imagenet_chw(rgba, DET_INPUT_W, DET_INPUT_H);
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.input_tensor_buf,
            0,
            bytemuck::cast_slice(&chw),
        )?;
        self.run_pipeline(None).await?;

        let mut boxes = decode_kinedet_output(
            &self.raw_scratch,
            DET_GRID_H as usize,
            DET_GRID_W as usize,
            score_thr,
            iou_thr,
            max_dets,
        );
        unletterbox_boxes(&mut boxes, roi);

        let mut flat = Vec::with_capacity(boxes.len() * 5);
        for b in boxes {
            flat.extend_from_slice(&b);
        }
        Ok(Float32Array::from(&flat[..]))
    }

    pub async fn detect_tensor(&mut self, input_chw: Vec<f32>) -> Result<Float32Array, JsValue> {
        if input_chw.len() != DET_INPUT_ELEMS {
            return Err(JsValue::from_str(&format!(
                "Expected {DET_INPUT_ELEMS} floats for detect_tensor, got {}",
                input_chw.len()
            )));
        }
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.input_tensor_buf,
            0,
            bytemuck::cast_slice(&input_chw),
        )?;
        self.run_pipeline(None).await?;
        Ok(Float32Array::from(&self.raw_scratch[..]))
    }

    pub async fn detect_video(
        &mut self,
        video: &HtmlVideoElement,
        score_thr: f32,
        iou_thr: f32,
        max_dets: usize,
    ) -> Result<Float32Array, JsValue> {
        let vw = video.video_width();
        let vh = video.video_height();
        let roi = letterbox_roi(vw, vh, DET_INPUT_W, DET_INPUT_H);
        let pre = PreprocessParams {
            dst_w: DET_INPUT_W,
            dst_h: DET_INPUT_H,
            _pad0: 0,
            _pad1: 0,
            roi_x0: roi[0],
            roi_y0: roi[1],
            roi_w: roi[2],
            roi_h: roi[3],
        };
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.preprocess_params_buf,
            0,
            bytemuck::bytes_of(&pre),
        )?;
        let ext_tex = self
            .device
            .import_external_texture(&GpuExternalTextureDescriptor::new(video))?;
        let pre_entries = [
            GpuBindGroupEntry::new_with_gpu_external_texture(0, &ext_tex),
            GpuBindGroupEntry::new(1, &self.sampler),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(
                2,
                &GpuBufferBinding::new(&self.input_tensor_buf),
            ),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(
                3,
                &GpuBufferBinding::new(&self.preprocess_params_buf),
            ),
        ];
        let pre_bg = self.device.create_bind_group(&GpuBindGroupDescriptor::new(
            &pre_entries,
            &self.preprocess_pipeline.get_bind_group_layout(0),
        ));

        self.run_pipeline(Some(&pre_bg)).await?;

        let mut boxes = decode_kinedet_output(
            &self.raw_scratch,
            DET_GRID_H as usize,
            DET_GRID_W as usize,
            score_thr,
            iou_thr,
            max_dets,
        );
        unletterbox_boxes(&mut boxes, roi);

        let mut flat = Vec::with_capacity(boxes.len() * 5);
        for b in boxes {
            flat.extend_from_slice(&b);
        }
        Ok(Float32Array::from(&flat[..]))
    }
}

impl PersonDetectorEngine {
    async fn run_pipeline(
        &mut self,
        pre_bg: Option<&web_sys::GpuBindGroup>,
    ) -> Result<(), JsValue> {
        let encoder = self.device.create_command_encoder();
        {
            let pass = if let Some(ref prof) = self.profiler {
                let ts_writes = GpuComputePassTimestampWrites::new(&prof.query_set);
                ts_writes.set_beginning_of_pass_write_index(0);
                ts_writes.set_end_of_pass_write_index(1);
                let pass_desc = GpuComputePassDescriptor::new();
                pass_desc.set_timestamp_writes(&ts_writes);
                encoder.begin_compute_pass_with_descriptor(&pass_desc)
            } else {
                encoder.begin_compute_pass()
            };

            if let Some(bg) = pre_bg {
                pass.set_pipeline(&self.preprocess_pipeline);
                pass.set_bind_group(0, Some(bg));
                pass.dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z(
                    div_ceil(DET_INPUT_W, 16),
                    div_ceil(DET_INPUT_H, 16),
                    1,
                );
            }

            for step in &self.steps {
                let pipeline = match step.kind {
                    StepKind::Conv2d => &self.conv2d_pipeline,
                    StepKind::Dw => &self.dw_pipeline,
                    StepKind::DwTiled => &self.dw_tiled_pipeline,
                    StepKind::Pw => &self.pw_pipeline,
                    StepKind::UpsampleAdd => &self.upsample_add_pipeline,
                    _ => continue,
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, Some(&step.bind_group));
                pass.dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z(
                    step.wg_x, step.wg_y, step.wg_z,
                );
            }
            pass.end();
        }

        encoder.copy_buffer_to_buffer_with_u32_and_u32_and_u32(
            &self.output_det_buf,
            0,
            &self.staging_buf,
            0,
            DET_OUT_BYTES,
        )?;
        if let Some(ref prof) = self.profiler {
            encoder.resolve_query_set_with_u32(&prof.query_set, 0, 2, &prof.resolve_buf, 0);
            encoder.copy_buffer_to_buffer_with_u32_and_u32_and_u32(
                &prof.resolve_buf,
                0,
                &prof.staging_buf,
                0,
                16,
            )?;
        }

        let cmd = encoder.finish();
        self.device.queue().submit(&[cmd]);

        struct UnmapGuard<'a>(&'a GpuBuffer);
        impl Drop for UnmapGuard<'_> {
            fn drop(&mut self) {
                self.0.unmap();
            }
        }

        JsFuture::from(self.staging_buf.map_async(MAP_READ)).await?;
        {
            let _guard = UnmapGuard(&self.staging_buf);
            let mapped = self.staging_buf.get_mapped_range()?;
            let view = Float32Array::new(&mapped);
            view.copy_to(&mut self.raw_scratch);
        }

        if let Some(ref prof) = self.profiler {
            JsFuture::from(prof.staging_buf.map_async(MAP_READ)).await?;
            {
                let _guard = UnmapGuard(&prof.staging_buf);
                let mapped = prof.staging_buf.get_mapped_range()?;
                let ts = BigInt64Array::new(&mapped);
                let mut pair = [0i64; 2];
                ts.copy_to(&mut pair);
                let delta_ns = pair[1].saturating_sub(pair[0]);
                let ms = (delta_ns as f64) / 1_000_000.0;
                if (0.0..1000.0).contains(&ms) {
                    self.last_gpu_ms = ms as f32;
                }
            }
        }
        Ok(())
    }
}

impl Drop for PersonDetectorEngine {
    fn drop(&mut self) {
        self.device.destroy();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_kinedet_basic_and_nms() {
        let gh = 4usize;
        let gw = 5usize;
        let plane = gh * gw;
        let mut raw = vec![-10.0f32; 5 * plane];
        // Peak at (y=2, x=2) -> center (0.5, 0.625)
        let i0 = 2 * gw + 2;
        raw[i0] = 3.0; // sigmoid ~ 0.952
        raw[plane + i0] = -1.3863; // l ~ 0.2
        raw[2 * plane + i0] = -0.8473; // t ~ 0.3
        raw[3 * plane + i0] = -1.3863; // r ~ 0.2
        raw[4 * plane + i0] = -0.8473; // b ~ 0.3

        // Overlapping lower-score box at (y=2, x=2) is not possible; place at (y=2, x=3)
        let i1 = 2 * gw + 3;
        raw[i1] = 1.0;
        raw[plane + i1] = -0.5;
        raw[2 * plane + i1] = -0.8473;
        raw[3 * plane + i1] = -2.0;
        raw[4 * plane + i1] = -0.8473;

        let dets = decode_kinedet_output(&raw, gh, gw, 0.5, 0.4, 5);
        assert_eq!(dets.len(), 1);
        assert!(dets[0][4] > 0.9);
        assert!((dets[0][0] - 0.3).abs() < 1e-2);
        assert!((dets[0][2] - 0.7).abs() < 1e-2);
    }

    #[test]
    fn letterbox_round_trip() {
        let roi = letterbox_roi(1280, 720, 320, 256);
        assert_eq!(roi[0], 0.0);
        assert_eq!(roi[2], 1.0);
        assert!(roi[1] < 0.0 && roi[3] > 1.0);
        let mut boxes = [[0.25f32, 0.5, 0.75, 0.6, 0.9]];
        unletterbox_boxes(&mut boxes, roi);
        assert!((boxes[0][0] - 0.25).abs() < 1e-5);
        assert!((boxes[0][2] - 0.75).abs() < 1e-5);
        assert!((boxes[0][1] - 0.5).abs() < 1e-5);
    }
}
