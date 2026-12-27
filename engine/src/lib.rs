pub mod detector;
pub mod filter;
pub mod lifter3d;
pub mod roi;
pub mod weights;

pub use lifter3d::PoseLifter3dEngine;

use filter::{PoseFilterBank, NUM_KEYPOINTS};
use js_sys::{Array, BigInt64Array, Float32Array, JsString, Promise};
use roi::{Roi, RoiTracker};
use wasm_bindgen::prelude::*;
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;
use web_sys::{
    GpuAdapter, GpuAutoLayoutMode, GpuBindGroup, GpuBindGroupDescriptor, GpuBindGroupEntry,
    GpuBuffer, GpuBufferBinding, GpuBufferDescriptor, GpuComputePassDescriptor,
    GpuComputePassTimestampWrites, GpuComputePipeline, GpuComputePipelineDescriptor, GpuDevice,
    GpuDeviceDescriptor, GpuExternalTextureDescriptor, GpuFilterMode, GpuPowerPreference,
    GpuProgrammableStage, GpuQuerySet, GpuQuerySetDescriptor, GpuQueryType,
    GpuRequestAdapterOptions, GpuSampler, GpuSamplerDescriptor, GpuShaderModuleDescriptor,
    HtmlVideoElement,
};
use weights::{WeightFormat, WeightStore};

const V1_INPUT_W: u32 = 192;
const V1_INPUT_H: u32 = 256;
const V1_BINS_X: u32 = 384;
const V1_BINS_Y: u32 = 512;
const V1_MAX_FEAT_BYTES: u32 = 32 * 128 * 96 * 4;
const V1_TEMPORAL_C: u32 = 256;
const V1_TEMPORAL_H: u32 = 8;
const V1_TEMPORAL_W: u32 = 6;

const V2_INPUT_W: u32 = 256;
const V2_INPUT_H: u32 = 320;
const V2_BINS_X: u32 = 512;
const V2_BINS_Y: u32 = 640;
const V2_MAX_FEAT_BYTES: u32 = 48 * 160 * 128 * 4;
const V2_FPN_C: u32 = 256;
const V2_FPN_H: u32 = 20;
const V2_FPN_W: u32 = 16;
const V2_TOKEN_DIM: u32 = 256;
const V2_GAU_HIDDEN: u32 = 512;
const V2_GAU_QK_DIM: u32 = 128;
const V2_SOFT_RADIUS: u32 = 5;
const V2_MASS_RADIUS: u32 = 16;

const RESULT_BYTES: u32 = (NUM_KEYPOINTS * 3 * 4) as u32; // 204 bytes

pub(crate) const STORAGE: u32 = 0x0080;
pub(crate) const UNIFORM: u32 = 0x0040;
pub(crate) const COPY_SRC: u32 = 0x0004;
pub(crate) const COPY_DST: u32 = 0x0008;
pub(crate) const MAP_READ: u32 = 0x0001;
pub(crate) const QUERY_RESOLVE: u32 = 0x0200;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct PreprocessParams {
    pub dst_w: u32,
    pub dst_h: u32,
    pub _pad0: u32,
    pub _pad1: u32,
    pub roi_x0: f32,
    pub roi_y0: f32,
    pub roi_w: f32,
    pub roi_h: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Conv2dParams {
    in_c: u32,
    out_c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    ksize: u32,
    stride: u32,
    pad: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DwParams {
    c: u32,
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
    ksize: u32,
    stride: u32,
    pad: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PwParams {
    in_c: u32,
    out_c: u32,
    h: u32,
    w: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
    use_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UpsampleAddParams {
    c: u32,
    high_h: u32,
    high_w: u32,
    low_h: u32,
    low_w: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TemporalParams {
    c: u32,
    h: u32,
    w: u32,
    has_prev: u32,
    w_gate_u32_offset: u32,
    b_gate_u32_offset: u32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsNormParams {
    rows: u32,
    dim: u32,
    weight_u32_offset: u32,
    eps_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SimccHeadParams {
    num_keypoints: u32,
    in_dim: u32,
    out_bins: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
    use_residual: u32,
    _pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GauAttnParams {
    num_tokens: u32,
    hidden: u32,
    qk_dim: u32,
    inv_sqrt_qk: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecodeParams {
    num_keypoints: u32,
    bins_x: u32,
    bins_y: u32,
    radii_packed: u32,
}

#[derive(Clone, Copy)]
enum BufId {
    A,
    B,
    C,
}

pub(crate) enum StepKind {
    Conv2d,
    Dw,
    DwTiled,
    Pw,
    UpsampleAdd,
    TemporalFuse,
    RmsNorm,
    SimccHead,
    GauAttn,
}

pub(crate) struct ComputeStep {
    pub kind: StepKind,
    pub bind_group: GpuBindGroup,
    pub bind_group_alt: Option<GpuBindGroup>,
    pub _params_buf: GpuBuffer,
    pub _params_buf_alt: Option<GpuBuffer>,
    pub wg_x: u32,
    pub wg_y: u32,
    pub wg_z: u32,
}

pub(crate) struct Conv2dSpec<'a> {
    pub name: &'a str,
    pub in_c: u32,
    pub out_c: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub ksize: u32,
    pub stride: u32,
    pub pad: u32,
    pub use_silu: bool,
}

pub(crate) struct DwSpec<'a> {
    pub name: &'a str,
    pub c: u32,
    pub in_h: u32,
    pub in_w: u32,
    pub out_h: u32,
    pub out_w: u32,
    pub ksize: u32,
    pub stride: u32,
    pub pad: u32,
    pub use_silu: bool,
    pub tiled: bool,
}

pub(crate) struct PwSpec<'a> {
    pub name: &'a str,
    pub in_c: u32,
    pub out_c: u32,
    pub h: u32,
    pub w: u32,
    pub use_silu: bool,
}

struct LinearSpec<'a> {
    name: &'a str,
    rows: u32,
    in_dim: u32,
    out_dim: u32,
    w_suffix: &'a str,
    b_suffix: &'a str,
    use_silu: bool,
}

pub(crate) struct TimestampProfiler {
    pub query_set: GpuQuerySet,
    pub resolve_buf: GpuBuffer,
    pub staging_buf: GpuBuffer,
}

#[wasm_bindgen]
pub struct PoseGpuEngine {
    device: GpuDevice,
    sampler: GpuSampler,
    preprocess_pipeline: GpuComputePipeline,
    conv2d_pipeline: GpuComputePipeline,
    dw_pipeline: GpuComputePipeline,
    dw_tiled_pipeline: GpuComputePipeline,
    pw_pipeline: GpuComputePipeline,
    upsample_add_pipeline: GpuComputePipeline,
    temporal_pipeline: GpuComputePipeline,
    rmsnorm_pipeline: GpuComputePipeline,
    simcc_head_pipeline: GpuComputePipeline,
    gau_attn_pipeline: GpuComputePipeline,
    decode_pipeline: GpuComputePipeline,
    input_tensor_buf: GpuBuffer,
    feat_a: GpuBuffer,
    feat_b: GpuBuffer,
    feat_c: GpuBuffer,
    _feat_s3: Option<GpuBuffer>,
    _tok_bufs: Vec<GpuBuffer>,
    fused_buf_id: BufId,
    prev_feat_buf: GpuBuffer,
    prev_feat_bytes: u32,
    model_version: u32,
    input_w: u32,
    input_h: u32,
    has_f16: bool,
    weights: WeightStore,
    _simcc_x_buf: GpuBuffer,
    _simcc_y_buf: GpuBuffer,
    output_kpts_buf: GpuBuffer,
    staging_buf: GpuBuffer,
    preprocess_params_buf: GpuBuffer,
    steps: Vec<ComputeStep>,
    decode_bind_group: GpuBindGroup,
    profiler: Option<TimestampProfiler>,
    last_gpu_ms: f32,
    frame_counter: u32,
    filter: PoseFilterBank,
    roi_tracker: RoiTracker,
    last_inferred_roi: Roi,
    has_inferred_roi: bool,
    temporal_enabled: bool,
    has_prev: bool,
    result_scratch: [f32; NUM_KEYPOINTS * 3],
}

#[wasm_bindgen]
impl PoseGpuEngine {
    pub async fn create(weights_kfw: Vec<u8>) -> Result<PoseGpuEngine, JsValue> {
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

        let weights = WeightStore::from_kfw_bytes(&device, &weights_kfw)?;
        let is_v2 = match weights.format {
            WeightFormat::Kfw1 => false,
            WeightFormat::Kfw2 => true,
            WeightFormat::Kdt1 => {
                return Err(JsValue::from_str(
                    "KDT1 detector weights must be loaded with PersonDetectorEngine",
                ));
            }
            WeightFormat::K3d1 => {
                return Err(JsValue::from_str(
                    "K3D1 lifter weights must be loaded with PoseLifter3dEngine",
                ));
            }
        };

        let (input_w, input_h, bins_x, bins_y, max_feat_bytes, prev_feat_bytes, radii_packed) =
            if is_v2 {
                (
                    V2_INPUT_W,
                    V2_INPUT_H,
                    V2_BINS_X,
                    V2_BINS_Y,
                    V2_MAX_FEAT_BYTES,
                    V2_FPN_C * V2_FPN_H * V2_FPN_W * 4,
                    (V2_MASS_RADIUS << 16) | V2_SOFT_RADIUS,
                )
            } else {
                (
                    V1_INPUT_W,
                    V1_INPUT_H,
                    V1_BINS_X,
                    V1_BINS_Y,
                    V1_MAX_FEAT_BYTES,
                    V1_TEMPORAL_C * V1_TEMPORAL_H * V1_TEMPORAL_W * 4,
                    0u32,
                )
            };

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
        let temporal_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/temporal_fuse.wgsl"));
        let rmsnorm_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/rms_norm.wgsl"));
        let simcc_head_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/simcc_head.wgsl"));
        let gau_attn_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/gau_attn_gate.wgsl"));
        let decode_pipeline =
            make_compute_pipeline(&device, include_str!("../shaders/simcc_decode.wgsl"));

        let input_elems = (3 * input_w * input_h) as u32;
        let input_tensor_buf = create_buf(&device, input_elems * 4, STORAGE | COPY_DST)?;
        let feat_a = create_buf(&device, max_feat_bytes, STORAGE | COPY_SRC)?;
        let feat_b = create_buf(&device, max_feat_bytes, STORAGE | COPY_SRC)?;
        let feat_c = create_buf(&device, max_feat_bytes, STORAGE | COPY_SRC)?;
        let prev_feat_buf = create_buf(&device, prev_feat_bytes, STORAGE | COPY_DST)?;
        let simcc_x_buf = create_buf(&device, NUM_KEYPOINTS as u32 * bins_x * 4, STORAGE)?;
        let simcc_y_buf = create_buf(&device, NUM_KEYPOINTS as u32 * bins_y * 4, STORAGE)?;
        let output_kpts_buf = create_buf(&device, RESULT_BYTES, STORAGE | COPY_SRC)?;
        let staging_buf = create_buf(&device, RESULT_BYTES, COPY_DST | MAP_READ)?;

        let preprocess_params_buf = create_uniform_buf(
            &device,
            &PreprocessParams {
                dst_w: input_w,
                dst_h: input_h,
                _pad0: 0,
                _pad1: 0,
                roi_x0: 0.0,
                roi_y0: 0.0,
                roi_w: 1.0,
                roi_h: 1.0,
            },
        )?;

        let decode_params_buf = create_uniform_buf(
            &device,
            &DecodeParams {
                num_keypoints: NUM_KEYPOINTS as u32,
                bins_x,
                bins_y,
                radii_packed,
            },
        )?;

        let bufs = [&feat_a, &feat_b, &feat_c];
        let get_buf = |id: BufId| -> &GpuBuffer {
            match id {
                BufId::A => bufs[0],
                BufId::B => bufs[1],
                BufId::C => bufs[2],
            }
        };

        let mut steps: Vec<ComputeStep> = Vec::with_capacity(if is_v2 { 96 } else { 40 });
        let mut feat_s3: Option<GpuBuffer> = None;
        let mut tok_bufs: Vec<GpuBuffer> = Vec::new();
        let fused_id: BufId;

        if !is_v2 {
            // === KineFlow-Net v1 (KFW1, 74 tensors, fused residual PW) ===
            let mut cur = BufId::A;
            steps.push(build_conv2d_step_named(
                &device,
                &conv2d_pipeline,
                &weights,
                &input_tensor_buf,
                get_buf(cur),
                Conv2dSpec {
                    name: "stem.conv",
                    in_c: 3,
                    out_c: 32,
                    in_h: V1_INPUT_H,
                    in_w: V1_INPUT_W,
                    out_h: 128,
                    out_w: 96,
                    ksize: 3,
                    stride: 2,
                    pad: 1,
                    use_silu: true,
                },
                "weight",
                "bias",
            )?);

            let mut cur_h = 128u32;
            let mut cur_w = 96u32;
            let stages: &[(&str, u32, u32, u32)] = &[
                ("stage1", 32, 48, 1),
                ("stage2", 48, 96, 2),
                ("stage3", 96, 160, 3),
                ("stage4", 160, 256, 2),
            ];
            for &(stage_name, in_c, out_c, num_blocks) in stages {
                let out_h = div_ceil(cur_h, 2);
                let out_w = div_ceil(cur_w, 2);
                let (t1, t2) = other_two(cur);
                steps.push(build_dw_step_named(
                    &device,
                    &dw_pipeline,
                    &weights,
                    get_buf(cur),
                    get_buf(t1),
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
                    "weight",
                    "bias",
                )?);
                steps.push(build_pw_step_named(
                    &device,
                    &pw_pipeline,
                    &weights,
                    get_buf(t1),
                    get_buf(t2),
                    None,
                    PwSpec {
                        name: &format!("{stage_name}.down.pw"),
                        in_c,
                        out_c,
                        h: out_h,
                        w: out_w,
                        use_silu: true,
                    },
                    "weight",
                    "bias",
                )?);
                cur = t2;
                cur_h = out_h;
                cur_w = out_w;

                for b in 0..num_blocks {
                    let p = format!("{stage_name}.block{b}");
                    let (r1, r2) = other_two(cur);
                    steps.push(build_dw_step_named(
                        &device,
                        &dw_tiled_pipeline,
                        &weights,
                        get_buf(cur),
                        get_buf(r1),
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
                        "weight",
                        "bias",
                    )?);
                    steps.push(build_pw_step_named(
                        &device,
                        &pw_pipeline,
                        &weights,
                        get_buf(r1),
                        get_buf(r2),
                        None,
                        PwSpec {
                            name: &format!("{p}.pw1"),
                            in_c: out_c,
                            out_c: out_c * 2,
                            h: cur_h,
                            w: cur_w,
                            use_silu: true,
                        },
                        "weight",
                        "bias",
                    )?);
                    steps.push(build_pw_step_named(
                        &device,
                        &pw_pipeline,
                        &weights,
                        get_buf(r2),
                        get_buf(r1),
                        Some(get_buf(cur)),
                        PwSpec {
                            name: &format!("{p}.pw2"),
                            in_c: out_c * 2,
                            out_c,
                            h: cur_h,
                            w: cur_w,
                            use_silu: false,
                        },
                        "weight",
                        "bias",
                    )?);
                    cur = r1;
                }
            }

            let (fid, head_id) = other_two(cur);
            fused_id = fid;
            steps.push(build_temporal_step(
                &device,
                &temporal_pipeline,
                &weights,
                get_buf(cur),
                &prev_feat_buf,
                get_buf(fused_id),
                V1_TEMPORAL_C,
                V1_TEMPORAL_H,
                V1_TEMPORAL_W,
                "weight",
                "bias",
            )?);
            steps.push(build_pw_step_named(
                &device,
                &pw_pipeline,
                &weights,
                get_buf(fused_id),
                get_buf(head_id),
                None,
                PwSpec {
                    name: "head.pw",
                    in_c: V1_TEMPORAL_C,
                    out_c: NUM_KEYPOINTS as u32,
                    h: V1_TEMPORAL_H,
                    w: V1_TEMPORAL_W,
                    use_silu: false,
                },
                "weight",
                "bias",
            )?);
            let head_dim = V1_TEMPORAL_H * V1_TEMPORAL_W;
            steps.push(build_linear_step(
                &device,
                &simcc_head_pipeline,
                &weights,
                get_buf(head_id),
                &simcc_x_buf,
                None,
                LinearSpec {
                    name: "head.simcc_x",
                    rows: NUM_KEYPOINTS as u32,
                    in_dim: head_dim,
                    out_dim: V1_BINS_X,
                    w_suffix: "weight",
                    b_suffix: "bias",
                    use_silu: false,
                },
            )?);
            steps.push(build_linear_step(
                &device,
                &simcc_head_pipeline,
                &weights,
                get_buf(head_id),
                &simcc_y_buf,
                None,
                LinearSpec {
                    name: "head.simcc_y",
                    rows: NUM_KEYPOINTS as u32,
                    in_dim: head_dim,
                    out_dim: V1_BINS_Y,
                    w_suffix: "weight",
                    b_suffix: "bias",
                    use_silu: false,
                },
            )?);
        } else {
            // === KineFlow-Net v2-Apex (KFW2, 143 tensors, FPN + TokenGAU + fused residual PW) ===
            let s3_buf = create_buf(&device, V2_FPN_C * V2_FPN_H * V2_FPN_W * 4, STORAGE | COPY_SRC)?;
            let mut cur = BufId::A;
            steps.push(build_conv2d_step_named(
                &device,
                &conv2d_pipeline,
                &weights,
                &input_tensor_buf,
                get_buf(cur),
                Conv2dSpec {
                    name: "stem",
                    in_c: 3,
                    out_c: 48,
                    in_h: V2_INPUT_H,
                    in_w: V2_INPUT_W,
                    out_h: 160,
                    out_w: 128,
                    ksize: 3,
                    stride: 2,
                    pad: 1,
                    use_silu: true,
                },
                "w",
                "b",
            )?);

            let mut cur_h = 160u32;
            let mut cur_w = 128u32;
            let stages: &[(&str, u32, u32, u32)] = &[
                ("stage1", 48, 64, 2),
                ("stage2", 64, 128, 3),
                ("stage3", 128, 256, 6),
                ("stage4", 256, 384, 3),
            ];
            for &(stage_name, in_c, out_c, num_blocks) in stages {
                let out_h = div_ceil(cur_h, 2);
                let out_w = div_ceil(cur_w, 2);
                let (t1, t2) = other_two(cur);
                let down_in = if stage_name == "stage4" {
                    &s3_buf
                } else {
                    get_buf(cur)
                };
                steps.push(build_dw_step_named(
                    &device,
                    &dw_pipeline,
                    &weights,
                    down_in,
                    get_buf(t1),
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
                    get_buf(t1),
                    get_buf(t2),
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
                    let (r1, r2) = other_two(cur);
                    let is_s3_last = stage_name == "stage3" && b + 1 == num_blocks;
                    let out_dst = if is_s3_last { &s3_buf } else { get_buf(r1) };
                    steps.push(build_dw_step_named(
                        &device,
                        &dw_tiled_pipeline,
                        &weights,
                        get_buf(cur),
                        get_buf(r1),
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
                        get_buf(r1),
                        get_buf(r2),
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
                        get_buf(r2),
                        out_dst,
                        Some(get_buf(cur)),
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

            // FPN: s4 in cur, s3 in s3_buf
            let (t1, t2) = other_two(cur);
            steps.push(build_pw_step_named(
                &device,
                &pw_pipeline,
                &weights,
                get_buf(cur),
                get_buf(t1),
                None,
                PwSpec {
                    name: "fpn.lat4",
                    in_c: 384,
                    out_c: V2_FPN_C,
                    h: 10,
                    w: 8,
                    use_silu: false,
                },
                "w",
                "b",
            )?);
            steps.push(build_pw_step_named(
                &device,
                &pw_pipeline,
                &weights,
                &s3_buf,
                get_buf(t2),
                None,
                PwSpec {
                    name: "fpn.lat3",
                    in_c: V2_FPN_C,
                    out_c: V2_FPN_C,
                    h: V2_FPN_H,
                    w: V2_FPN_W,
                    use_silu: false,
                },
                "w",
                "b",
            )?);
            steps.push(build_upsample_add_step(
                &device,
                &upsample_add_pipeline,
                get_buf(t1),
                get_buf(t2),
                get_buf(cur),
                V2_FPN_C,
                V2_FPN_H,
                V2_FPN_W,
                10,
                8,
            )?);
            steps.push(build_dw_step_named(
                &device,
                &dw_tiled_pipeline,
                &weights,
                get_buf(cur),
                get_buf(t1),
                DwSpec {
                    name: "fpn.fuse_dw",
                    c: V2_FPN_C,
                    in_h: V2_FPN_H,
                    in_w: V2_FPN_W,
                    out_h: V2_FPN_H,
                    out_w: V2_FPN_W,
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
                get_buf(t1),
                get_buf(t2),
                None,
                PwSpec {
                    name: "fpn.fuse_pw",
                    in_c: V2_FPN_C,
                    out_c: V2_FPN_C,
                    h: V2_FPN_H,
                    w: V2_FPN_W,
                    use_silu: true,
                },
                "w",
                "b",
            )?);

            fused_id = t1;
            steps.push(build_temporal_step(
                &device,
                &temporal_pipeline,
                &weights,
                get_buf(t2),
                &prev_feat_buf,
                get_buf(fused_id),
                V2_FPN_C,
                V2_FPN_H,
                V2_FPN_W,
                "w",
                "b",
            )?);

            // Keypoint Tokenization + 2x TokenGAUBlock + Final RMSNorm + SimCC heads
            let kp_buf = get_buf(t2);
            steps.push(build_pw_step_named(
                &device,
                &pw_pipeline,
                &weights,
                get_buf(fused_id),
                kp_buf,
                None,
                PwSpec {
                    name: "head.kp_proj",
                    in_c: V2_FPN_C,
                    out_c: NUM_KEYPOINTS as u32,
                    h: V2_FPN_H,
                    w: V2_FPN_W,
                    use_silu: false,
                },
                "w",
                "b",
            )?);

            let k_u32 = NUM_KEYPOINTS as u32;
            let tok_a = create_buf(&device, k_u32 * V2_TOKEN_DIM * 4, STORAGE)?;
            let tok_b = create_buf(&device, k_u32 * V2_TOKEN_DIM * 4, STORAGE)?;
            let tok_norm = create_buf(&device, k_u32 * V2_TOKEN_DIM * 4, STORAGE)?;
            let gau_u = create_buf(&device, k_u32 * V2_GAU_HIDDEN * 4, STORAGE)?;
            let gau_v = create_buf(&device, k_u32 * V2_GAU_HIDDEN * 4, STORAGE)?;
            let gau_q = create_buf(&device, k_u32 * V2_GAU_QK_DIM * 4, STORAGE)?;
            let gau_k = create_buf(&device, k_u32 * V2_GAU_QK_DIM * 4, STORAGE)?;
            let gau_h = create_buf(&device, k_u32 * V2_GAU_HIDDEN * 4, STORAGE)?;

            steps.push(build_linear_step(
                &device,
                &simcc_head_pipeline,
                &weights,
                kp_buf,
                &tok_a,
                None,
                LinearSpec {
                    name: "head.token_in",
                    rows: k_u32,
                    in_dim: V2_FPN_H * V2_FPN_W,
                    out_dim: V2_TOKEN_DIM,
                    w_suffix: "w",
                    b_suffix: "b",
                    use_silu: true,
                },
            )?);

            for g in 0..2 {
                let (t_in, t_out) = if g % 2 == 0 {
                    (&tok_a, &tok_b)
                } else {
                    (&tok_b, &tok_a)
                };
                let p = format!("head.gau{g}");
                steps.push(build_rmsnorm_step(
                    &device,
                    &rmsnorm_pipeline,
                    &weights,
                    t_in,
                    &tok_norm,
                    &format!("{p}.norm.w"),
                    k_u32,
                    V2_TOKEN_DIM,
                    1e-6,
                )?);
                steps.push(build_linear_step(
                    &device,
                    &simcc_head_pipeline,
                    &weights,
                    &tok_norm,
                    &gau_u,
                    None,
                    LinearSpec {
                        name: &format!("{p}.u"),
                        rows: k_u32,
                        in_dim: V2_TOKEN_DIM,
                        out_dim: V2_GAU_HIDDEN,
                        w_suffix: "w",
                        b_suffix: "b",
                        use_silu: true,
                    },
                )?);
                steps.push(build_linear_step(
                    &device,
                    &simcc_head_pipeline,
                    &weights,
                    &tok_norm,
                    &gau_v,
                    None,
                    LinearSpec {
                        name: &format!("{p}.v"),
                        rows: k_u32,
                        in_dim: V2_TOKEN_DIM,
                        out_dim: V2_GAU_HIDDEN,
                        w_suffix: "w",
                        b_suffix: "b",
                        use_silu: true,
                    },
                )?);
                steps.push(build_linear_step(
                    &device,
                    &simcc_head_pipeline,
                    &weights,
                    &tok_norm,
                    &gau_q,
                    None,
                    LinearSpec {
                        name: &format!("{p}.q"),
                        rows: k_u32,
                        in_dim: V2_TOKEN_DIM,
                        out_dim: V2_GAU_QK_DIM,
                        w_suffix: "w",
                        b_suffix: "b",
                        use_silu: false,
                    },
                )?);
                steps.push(build_linear_step(
                    &device,
                    &simcc_head_pipeline,
                    &weights,
                    &tok_norm,
                    &gau_k,
                    None,
                    LinearSpec {
                        name: &format!("{p}.k"),
                        rows: k_u32,
                        in_dim: V2_TOKEN_DIM,
                        out_dim: V2_GAU_QK_DIM,
                        w_suffix: "w",
                        b_suffix: "b",
                        use_silu: false,
                    },
                )?);
                steps.push(build_gau_attn_step(
                    &device,
                    &gau_attn_pipeline,
                    &gau_q,
                    &gau_k,
                    &gau_u,
                    &gau_v,
                    &gau_h,
                    k_u32,
                    V2_GAU_HIDDEN,
                    V2_GAU_QK_DIM,
                )?);
                steps.push(build_linear_step(
                    &device,
                    &simcc_head_pipeline,
                    &weights,
                    &gau_h,
                    t_out,
                    Some(t_in),
                    LinearSpec {
                        name: &format!("{p}.o"),
                        rows: k_u32,
                        in_dim: V2_GAU_HIDDEN,
                        out_dim: V2_TOKEN_DIM,
                        w_suffix: "w",
                        b_suffix: "b",
                        use_silu: false,
                    },
                )?);
            }

            // After 2 blocks, final tokens are back in tok_a
            steps.push(build_rmsnorm_step(
                &device,
                &rmsnorm_pipeline,
                &weights,
                &tok_a,
                &tok_norm,
                "head.final_norm.w",
                k_u32,
                V2_TOKEN_DIM,
                1e-6,
            )?);
            steps.push(build_linear_step(
                &device,
                &simcc_head_pipeline,
                &weights,
                &tok_norm,
                &simcc_x_buf,
                None,
                LinearSpec {
                    name: "head.simcc_x",
                    rows: k_u32,
                    in_dim: V2_TOKEN_DIM,
                    out_dim: V2_BINS_X,
                    w_suffix: "w",
                    b_suffix: "b",
                    use_silu: false,
                },
            )?);
            steps.push(build_linear_step(
                &device,
                &simcc_head_pipeline,
                &weights,
                &tok_norm,
                &simcc_y_buf,
                None,
                LinearSpec {
                    name: "head.simcc_y",
                    rows: k_u32,
                    in_dim: V2_TOKEN_DIM,
                    out_dim: V2_BINS_Y,
                    w_suffix: "w",
                    b_suffix: "b",
                    use_silu: false,
                },
            )?);

            feat_s3 = Some(s3_buf);
            tok_bufs = vec![tok_a, tok_b, tok_norm, gau_u, gau_v, gau_q, gau_k, gau_h];
        }

        let dec_entries = [
            GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(&simcc_x_buf)),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&simcc_y_buf)),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(
                2,
                &GpuBufferBinding::new(&output_kpts_buf),
            ),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(
                3,
                &GpuBufferBinding::new(&decode_params_buf),
            ),
        ];
        let decode_bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
            &dec_entries,
            &decode_pipeline.get_bind_group_layout(0),
        ));

        let aspect = (input_w as f32) / (input_h as f32);
        Ok(Self {
            device,
            sampler,
            preprocess_pipeline,
            conv2d_pipeline,
            dw_pipeline,
            dw_tiled_pipeline,
            pw_pipeline,
            upsample_add_pipeline,
            temporal_pipeline,
            rmsnorm_pipeline,
            simcc_head_pipeline,
            gau_attn_pipeline,
            decode_pipeline,
            input_tensor_buf,
            feat_a,
            feat_b,
            feat_c,
            _feat_s3: feat_s3,
            _tok_bufs: tok_bufs,
            fused_buf_id: fused_id,
            prev_feat_buf,
            prev_feat_bytes,
            model_version: if is_v2 { 2 } else { 1 },
            input_w,
            input_h,
            has_f16,
            weights,
            _simcc_x_buf: simcc_x_buf,
            _simcc_y_buf: simcc_y_buf,
            output_kpts_buf,
            staging_buf,
            preprocess_params_buf,
            steps,
            decode_bind_group,
            profiler,
            last_gpu_ms: 0.0,
            frame_counter: 0,
            filter: PoseFilterBank::new(3.0, 25.0),
            roi_tracker: RoiTracker::with_aspect(aspect),
            last_inferred_roi: Roi::full_frame_aspect(1, 1, aspect),
            has_inferred_roi: false,
            temporal_enabled: true,
            has_prev: false,
            result_scratch: [0.0; NUM_KEYPOINTS * 3],
        })
    }

    pub fn model_version(&self) -> u32 {
        self.model_version
    }

    pub fn input_width(&self) -> u32 {
        self.input_w
    }

    pub fn input_height(&self) -> u32 {
        self.input_h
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

    pub fn current_roi(&self) -> Float32Array {
        let r = if self.has_inferred_roi {
            self.last_inferred_roi
        } else {
            self.roi_tracker.current
        };
        Float32Array::from(&[r.x0, r.y0, r.w, r.h][..])
    }

    pub fn set_roi_tracking(&mut self, enabled: bool) {
        self.roi_tracker.enabled = enabled;
    }

    pub fn ensure_roi_initialized(&mut self, video_w: u32, video_h: u32) -> Float32Array {
        self.roi_tracker.ensure_initialized(video_w, video_h);
        let r = self.roi_tracker.current;
        Float32Array::from(&[r.x0, r.y0, r.w, r.h][..])
    }

    pub fn set_temporal_enabled(&mut self, enabled: bool) {
        self.temporal_enabled = enabled;
        if !enabled {
            self.has_prev = false;
        }
    }

    pub fn set_filter_params(&mut self, enabled: bool, min_cutoff: f32, beta: f32) {
        self.filter.set_params(enabled, min_cutoff, beta);
    }

    pub fn set_roi_from_box(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        video_w: u32,
        video_h: u32,
    ) {
        self.roi_tracker.set_from_box(x0, y0, x1, y1, video_w, video_h);
        self.last_inferred_roi = self.roi_tracker.current;
        self.has_inferred_roi = false;
        self.filter.reset();
        self.has_prev = false;
    }

    pub fn reset_state(&mut self) {
        self.has_prev = false;
        self.has_inferred_roi = false;
        self.filter.reset();
        self.roi_tracker.reset();
    }

    pub async fn infer_video(
        &mut self,
        video: &HtmlVideoElement,
        timestamp_ms: f64,
    ) -> Result<Float32Array, JsValue> {
        let vw = video.video_width();
        let vh = video.video_height();
        self.roi_tracker.ensure_initialized(vw, vh);
        let roi = self.roi_tracker.current;

        let pre_bg = self.make_video_preprocess_bg(video, roi.x0, roi.y0, roi.w, roi.h)?;
        let use_prev = self.temporal_enabled && self.has_prev;
        self.run_pipeline(Some(&pre_bg), use_prev, self.temporal_enabled).await?;

        self.last_inferred_roi = roi;
        self.has_inferred_roi = true;
        self.roi_tracker.map_crop_to_video(&mut self.result_scratch);
        self.filter.apply(&mut self.result_scratch, timestamp_ms);
        self.roi_tracker.update(&self.result_scratch, vw, vh);
        self.has_prev = self.temporal_enabled;

        Ok(Float32Array::from(&self.result_scratch[..]))
    }

    /// Safari/WebKit-safe inference taking a pre-cropped RGBA buffer (`input_w * input_h * 4` bytes).
    /// Transparent pixels (`alpha == 0`) are mapped to exact `0.0` (matching `preprocess.wgsl`).
    pub async fn infer_rgba(
        &mut self,
        rgba: &[u8],
        video_w: u32,
        video_h: u32,
        timestamp_ms: f64,
    ) -> Result<Float32Array, JsValue> {
        let expected = (self.input_w * self.input_h * 4) as usize;
        if rgba.len() < expected {
            return Err(JsValue::from_str(&format!(
                "Expected at least {expected} RGBA bytes for {}x{}, got {}",
                self.input_w,
                self.input_h,
                rgba.len()
            )));
        }
        self.roi_tracker.ensure_initialized(video_w, video_h);
        let roi = self.roi_tracker.current;
        let chw = rgba_to_imagenet_chw(rgba, self.input_w, self.input_h);
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.input_tensor_buf,
            0,
            bytemuck::cast_slice(&chw),
        )?;

        let use_prev = self.temporal_enabled && self.has_prev;
        self.run_pipeline(None, use_prev, self.temporal_enabled).await?;

        self.last_inferred_roi = roi;
        self.has_inferred_roi = true;
        self.roi_tracker.map_crop_to_video(&mut self.result_scratch);
        self.filter.apply(&mut self.result_scratch, timestamp_ms);
        self.roi_tracker.update(&self.result_scratch, video_w, video_h);
        self.has_prev = self.temporal_enabled;

        Ok(Float32Array::from(&self.result_scratch[..]))
    }

    /// Runs inference on an explicit normalized video-space RoI (used for multi-person detection+pose).
    #[allow(clippy::too_many_arguments)]
    pub async fn infer_video_roi(
        &mut self,
        video: &HtmlVideoElement,
        timestamp_ms: f64,
        x0: f32,
        y0: f32,
        w: f32,
        h: f32,
        use_temporal: bool,
        use_filter: bool,
    ) -> Result<Float32Array, JsValue> {
        let pre_bg = self.make_video_preprocess_bg(video, x0, y0, w, h)?;
        let use_prev = use_temporal && self.has_prev;
        self.run_pipeline(Some(&pre_bg), use_prev, use_temporal).await?;

        for i in 0..NUM_KEYPOINTS {
            self.result_scratch[i * 3] = x0 + self.result_scratch[i * 3] * w;
            self.result_scratch[i * 3 + 1] = y0 + self.result_scratch[i * 3 + 1] * h;
        }
        if use_filter {
            self.filter.apply(&mut self.result_scratch, timestamp_ms);
        }
        if use_temporal {
            self.has_prev = true;
        }
        Ok(Float32Array::from(&self.result_scratch[..]))
    }

    /// Runs backbone + temporal fusion + head + decode directly on raw CHW input
    /// without RoI warping or 1€ filtering (for exact PyTorch ↔ WebGPU verification).
    pub async fn infer_tensor(
        &mut self,
        input_chw: Vec<f32>,
        reset_temporal: bool,
    ) -> Result<Float32Array, JsValue> {
        let expected = (3 * self.input_w * self.input_h) as usize;
        if input_chw.len() != expected {
            return Err(JsValue::from_str(&format!(
                "Expected {expected} floats for input_chw, got {}",
                input_chw.len()
            )));
        }
        if reset_temporal {
            self.has_prev = false;
        }
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.input_tensor_buf,
            0,
            bytemuck::cast_slice(&input_chw),
        )?;

        let use_prev = self.temporal_enabled && self.has_prev;
        self.run_pipeline(None, use_prev, self.temporal_enabled).await?;
        self.has_prev = self.temporal_enabled;

        Ok(Float32Array::from(&self.result_scratch[..]))
    }
}

impl PoseGpuEngine {
    fn make_video_preprocess_bg(
        &self,
        video: &HtmlVideoElement,
        roi_x0: f32,
        roi_y0: f32,
        roi_w: f32,
        roi_h: f32,
    ) -> Result<GpuBindGroup, JsValue> {
        let pre_params = PreprocessParams {
            dst_w: self.input_w,
            dst_h: self.input_h,
            _pad0: 0,
            _pad1: 0,
            roi_x0,
            roi_y0,
            roi_w,
            roi_h,
        };
        self.device.queue().write_buffer_with_u32_and_u8_slice(
            &self.preprocess_params_buf,
            0,
            bytemuck::bytes_of(&pre_params),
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
        Ok(self.device.create_bind_group(&GpuBindGroupDescriptor::new(
            &pre_entries,
            &self.preprocess_pipeline.get_bind_group_layout(0),
        )))
    }

    async fn run_pipeline(
        &mut self,
        pre_bg: Option<&GpuBindGroup>,
        use_prev: bool,
        save_prev: bool,
    ) -> Result<(), JsValue> {
        let do_profile = self.profiler.is_some() && (self.frame_counter & 3) == 0;
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let encoder = self.device.create_command_encoder();

        {
            let pass = if do_profile {
                let prof = self.profiler.as_ref().unwrap();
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
                    div_ceil(self.input_w, 16),
                    div_ceil(self.input_h, 16),
                    1,
                );
            }

            for step in &self.steps {
                let (pipeline, bg) = match step.kind {
                    StepKind::Conv2d => (&self.conv2d_pipeline, &step.bind_group),
                    StepKind::Dw => (&self.dw_pipeline, &step.bind_group),
                    StepKind::DwTiled => (&self.dw_tiled_pipeline, &step.bind_group),
                    StepKind::Pw => (&self.pw_pipeline, &step.bind_group),
                    StepKind::UpsampleAdd => (&self.upsample_add_pipeline, &step.bind_group),
                    StepKind::TemporalFuse => {
                        let bg = if use_prev {
                            step.bind_group_alt.as_ref().unwrap_or(&step.bind_group)
                        } else {
                            &step.bind_group
                        };
                        (&self.temporal_pipeline, bg)
                    }
                    StepKind::RmsNorm => (&self.rmsnorm_pipeline, &step.bind_group),
                    StepKind::SimccHead => (&self.simcc_head_pipeline, &step.bind_group),
                    StepKind::GauAttn => (&self.gau_attn_pipeline, &step.bind_group),
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, Some(bg));
                pass.dispatch_workgroups_with_workgroup_count_y_and_workgroup_count_z(
                    step.wg_x, step.wg_y, step.wg_z,
                );
            }

            pass.set_pipeline(&self.decode_pipeline);
            pass.set_bind_group(0, Some(&self.decode_bind_group));
            pass.dispatch_workgroups(1);

            pass.end();
        }

        if save_prev {
            let fused_buf = match self.fused_buf_id {
                BufId::A => &self.feat_a,
                BufId::B => &self.feat_b,
                BufId::C => &self.feat_c,
            };
            encoder.copy_buffer_to_buffer_with_u32_and_u32_and_u32(
                fused_buf,
                0,
                &self.prev_feat_buf,
                0,
                self.prev_feat_bytes,
            )?;
        }
        encoder.copy_buffer_to_buffer_with_u32_and_u32_and_u32(
            &self.output_kpts_buf,
            0,
            &self.staging_buf,
            0,
            RESULT_BYTES,
        )?;

        if do_profile {
            let prof = self.profiler.as_ref().unwrap();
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

        if do_profile {
            let prof = self.profiler.as_ref().unwrap();
            let p_res = self.staging_buf.map_async(MAP_READ);
            let p_ts = prof.staging_buf.map_async(MAP_READ);
            JsFuture::from(Promise::all(&Array::of2(&p_res, &p_ts))).await?;
            let _g_res = UnmapGuard(&self.staging_buf);
            let _g_ts = UnmapGuard(&prof.staging_buf);
            {
                let mapped = self.staging_buf.get_mapped_range()?;
                let view = Float32Array::new(&mapped);
                view.copy_to(&mut self.result_scratch);
            }
            {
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
        } else {
            JsFuture::from(self.staging_buf.map_async(MAP_READ)).await?;
            let _g_res = UnmapGuard(&self.staging_buf);
            let mapped = self.staging_buf.get_mapped_range()?;
            let view = Float32Array::new(&mapped);
            view.copy_to(&mut self.result_scratch);
        }
        Ok(())
    }
}

impl Drop for PoseGpuEngine {
    fn drop(&mut self) {
        self.device.destroy();
    }
}

pub(crate) fn rgba_to_imagenet_chw(rgba: &[u8], w: u32, h: u32) -> Vec<f32> {
    let hw = (w as usize) * (h as usize);
    let mut chw = vec![0.0f32; 3 * hw];
    const INV_255: f32 = 1.0 / 255.0;
    const MEAN_R: f32 = 0.485;
    const MEAN_G: f32 = 0.456;
    const MEAN_B: f32 = 0.406;
    const INV_STD_R: f32 = 1.0 / 0.229;
    const INV_STD_G: f32 = 1.0 / 0.224;
    const INV_STD_B: f32 = 1.0 / 0.225;

    for i in 0..hw {
        let p = i * 4;
        if rgba[p + 3] == 0 {
            continue; // exact zero padding matching preprocess.wgsl out-of-bounds pixels
        }
        chw[i] = (rgba[p] as f32 * INV_255 - MEAN_R) * INV_STD_R;
        chw[hw + i] = (rgba[p + 1] as f32 * INV_255 - MEAN_G) * INV_STD_G;
        chw[2 * hw + i] = (rgba[p + 2] as f32 * INV_255 - MEAN_B) * INV_STD_B;
    }
    chw
}

pub(crate) async fn request_gpu_device() -> Result<(GpuDevice, bool, bool), JsValue> {
    let window = web_sys::window().ok_or("no window")?;
    let nav = window.navigator();
    let has_gpu = js_sys::Reflect::get(&nav, &JsValue::from_str("gpu"))
        .map(|v| !v.is_undefined() && !v.is_null())
        .unwrap_or(false);
    if !has_gpu {
        return Err(JsValue::from_str(
            "WebGPU is not available in this browser (navigator.gpu missing)",
        ));
    }
    let gpu = nav.gpu();
    let opts = GpuRequestAdapterOptions::new();
    opts.set_power_preference(GpuPowerPreference::HighPerformance);
    let adapter_val = JsFuture::from(gpu.request_adapter_with_options(&opts)).await?;
    if adapter_val.is_null() || adapter_val.is_undefined() {
        return Err(JsValue::from_str("No compatible WebGPU adapter found"));
    }
    let adapter: GpuAdapter = adapter_val.dyn_into()?;
    let features = adapter.features();
    let has_ts = features.has("timestamp-query");
    let has_f16 = features.has("shader-f16");

    let mut req: Vec<JsString> = Vec::new();
    if has_ts {
        req.push(JsString::from("timestamp-query"));
    }
    if has_f16 {
        req.push(JsString::from("shader-f16"));
    }

    let device: GpuDevice = if req.is_empty() {
        JsFuture::from(adapter.request_device()).await?.dyn_into()?
    } else {
        let desc = GpuDeviceDescriptor::new();
        desc.set_required_features(&req);
        JsFuture::from(adapter.request_device_with_descriptor(&desc))
            .await?
            .dyn_into()?
    };
    Ok((device, has_ts, has_f16))
}

const fn other_two(id: BufId) -> (BufId, BufId) {
    match id {
        BufId::A => (BufId::B, BufId::C),
        BufId::B => (BufId::C, BufId::A),
        BufId::C => (BufId::A, BufId::B),
    }
}

pub(crate) fn make_compute_pipeline(device: &GpuDevice, wgsl: &str) -> GpuComputePipeline {
    let module = device.create_shader_module(&GpuShaderModuleDescriptor::new(wgsl));
    let stage = GpuProgrammableStage::new(&module);
    stage.set_entry_point("main");
    device.create_compute_pipeline(
        &GpuComputePipelineDescriptor::new_with_gpu_auto_layout_mode(
            GpuAutoLayoutMode::Auto,
            &stage,
        ),
    )
}

pub(crate) fn create_buf(device: &GpuDevice, size: u32, usage: u32) -> Result<GpuBuffer, JsValue> {
    device.create_buffer(&GpuBufferDescriptor::new(size, usage))
}

pub(crate) fn create_uniform_buf<T: bytemuck::Pod>(
    device: &GpuDevice,
    params: &T,
) -> Result<GpuBuffer, JsValue> {
    let bytes = bytemuck::bytes_of(params);
    let buf = create_buf(device, bytes.len() as u32, UNIFORM | COPY_DST)?;
    device
        .queue()
        .write_buffer_with_u32_and_u8_slice(&buf, 0, bytes)?;
    Ok(buf)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_conv2d_step_named(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    input_buf: &GpuBuffer,
    output_buf: &GpuBuffer,
    spec: Conv2dSpec<'_>,
    w_suffix: &str,
    b_suffix: &str,
) -> Result<ComputeStep, JsValue> {
    let w = weights.get_checked(
        &format!("{}.{w_suffix}", spec.name),
        spec.out_c * spec.in_c * spec.ksize * spec.ksize,
    )?;
    let b = weights.get_checked(&format!("{}.{b_suffix}", spec.name), spec.out_c)?;

    let params_buf = create_uniform_buf(
        device,
        &Conv2dParams {
            in_c: spec.in_c,
            out_c: spec.out_c,
            in_h: spec.in_h,
            in_w: spec.in_w,
            out_h: spec.out_h,
            out_w: spec.out_w,
            ksize: spec.ksize,
            stride: spec.stride,
            pad: spec.pad,
            weight_u32_offset: w.u32_offset,
            bias_u32_offset: b.u32_offset,
            use_silu: u32::from(spec.use_silu),
        },
    )?;

    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(input_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&weights.buffer)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(output_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));

    Ok(ComputeStep {
        kind: StepKind::Conv2d,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(spec.out_w, 8),
        wg_y: div_ceil(spec.out_h, 8),
        wg_z: spec.out_c,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_dw_step_named(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    input_buf: &GpuBuffer,
    output_buf: &GpuBuffer,
    spec: DwSpec<'_>,
    w_suffix: &str,
    b_suffix: &str,
) -> Result<ComputeStep, JsValue> {
    let w = weights.get_checked(
        &format!("{}.{w_suffix}", spec.name),
        spec.c * spec.ksize * spec.ksize,
    )?;
    let b = weights.get_checked(&format!("{}.{b_suffix}", spec.name), spec.c)?;

    let params_buf = create_uniform_buf(
        device,
        &DwParams {
            c: spec.c,
            in_h: spec.in_h,
            in_w: spec.in_w,
            out_h: spec.out_h,
            out_w: spec.out_w,
            ksize: spec.ksize,
            stride: spec.stride,
            pad: spec.pad,
            weight_u32_offset: w.u32_offset,
            bias_u32_offset: b.u32_offset,
            use_silu: u32::from(spec.use_silu),
            _pad0: 0,
        },
    )?;

    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(input_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&weights.buffer)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(output_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));

    Ok(ComputeStep {
        kind: if spec.tiled {
            StepKind::DwTiled
        } else {
            StepKind::Dw
        },
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(spec.out_w, 8),
        wg_y: div_ceil(spec.out_h, 8),
        wg_z: spec.c,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_pw_step_named(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    input_buf: &GpuBuffer,
    output_buf: &GpuBuffer,
    res_buf: Option<&GpuBuffer>,
    spec: PwSpec<'_>,
    w_suffix: &str,
    b_suffix: &str,
) -> Result<ComputeStep, JsValue> {
    let w = weights.get_checked(
        &format!("{}.{w_suffix}", spec.name),
        spec.out_c * spec.in_c,
    )?;
    let b = weights.get_checked(&format!("{}.{b_suffix}", spec.name), spec.out_c)?;

    let params_buf = create_uniform_buf(
        device,
        &PwParams {
            in_c: spec.in_c,
            out_c: spec.out_c,
            h: spec.h,
            w: spec.w,
            weight_u32_offset: w.u32_offset,
            bias_u32_offset: b.u32_offset,
            use_silu: u32::from(spec.use_silu),
            use_residual: u32::from(res_buf.is_some()),
        },
    )?;

    let res_binding = res_buf.unwrap_or(input_buf);
    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(input_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&weights.buffer)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(output_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(4, &GpuBufferBinding::new(res_binding)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));

    Ok(ComputeStep {
        kind: StepKind::Pw,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(spec.h * spec.w, 16),
        wg_y: div_ceil(spec.out_c, 16),
        wg_z: 1,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_upsample_add_step(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    low_buf: &GpuBuffer,
    high_buf: &GpuBuffer,
    out_buf: &GpuBuffer,
    c: u32,
    high_h: u32,
    high_w: u32,
    low_h: u32,
    low_w: u32,
) -> Result<ComputeStep, JsValue> {
    let params_buf = create_uniform_buf(
        device,
        &UpsampleAddParams {
            c,
            high_h,
            high_w,
            low_h,
            low_w,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        },
    )?;
    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(low_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(high_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(out_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));
    Ok(ComputeStep {
        kind: StepKind::UpsampleAdd,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(high_w, 16),
        wg_y: div_ceil(high_h, 16),
        wg_z: c,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_temporal_step(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    curr_buf: &GpuBuffer,
    prev_buf: &GpuBuffer,
    out_buf: &GpuBuffer,
    c: u32,
    h: u32,
    w: u32,
    w_suffix: &str,
    b_suffix: &str,
) -> Result<ComputeStep, JsValue> {
    let w_gate = weights.get_checked(&format!("temporal.gate.{w_suffix}"), c * c)?;
    let b_gate = weights.get_checked(&format!("temporal.gate.{b_suffix}"), c)?;

    let make_bg = |has_prev: u32| -> Result<(GpuBindGroup, GpuBuffer), JsValue> {
        let params_buf = create_uniform_buf(
            device,
            &TemporalParams {
                c,
                h,
                w,
                has_prev,
                w_gate_u32_offset: w_gate.u32_offset,
                b_gate_u32_offset: b_gate.u32_offset,
                _pad0: 0,
                _pad1: 0,
            },
        )?;
        let entries = [
            GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(curr_buf)),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(prev_buf)),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(
                2,
                &GpuBufferBinding::new(&weights.buffer),
            ),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(out_buf)),
            GpuBindGroupEntry::new_with_gpu_buffer_binding(4, &GpuBufferBinding::new(&params_buf)),
        ];
        let bg = device.create_bind_group(&GpuBindGroupDescriptor::new(
            &entries,
            &pipeline.get_bind_group_layout(0),
        ));
        Ok((bg, params_buf))
    };

    let (bg_init, p_init) = make_bg(0)?;
    let (bg_step, p_step) = make_bg(1)?;

    Ok(ComputeStep {
        kind: StepKind::TemporalFuse,
        bind_group: bg_init,
        bind_group_alt: Some(bg_step),
        _params_buf: p_init,
        _params_buf_alt: Some(p_step),
        wg_x: div_ceil(w, 8),
        wg_y: div_ceil(h, 8),
        wg_z: c,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_rmsnorm_step(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    input_buf: &GpuBuffer,
    output_buf: &GpuBuffer,
    weight_name: &str,
    rows: u32,
    dim: u32,
    eps: f32,
) -> Result<ComputeStep, JsValue> {
    let w = weights.get_checked(weight_name, dim)?;
    let params_buf = create_uniform_buf(
        device,
        &RmsNormParams {
            rows,
            dim,
            weight_u32_offset: w.u32_offset,
            eps_bits: eps.to_bits(),
        },
    )?;
    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(input_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&weights.buffer)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(output_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));
    Ok(ComputeStep {
        kind: StepKind::RmsNorm,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: 1,
        wg_y: rows,
        wg_z: 1,
    })
}

fn build_linear_step(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    weights: &WeightStore,
    input_buf: &GpuBuffer,
    output_buf: &GpuBuffer,
    res_buf: Option<&GpuBuffer>,
    spec: LinearSpec<'_>,
) -> Result<ComputeStep, JsValue> {
    let w = weights.get_checked(
        &format!("{}.{}", spec.name, spec.w_suffix),
        spec.out_dim * spec.in_dim,
    )?;
    let b = weights.get_checked(&format!("{}.{}", spec.name, spec.b_suffix), spec.out_dim)?;

    let params_buf = create_uniform_buf(
        device,
        &SimccHeadParams {
            num_keypoints: spec.rows,
            in_dim: spec.in_dim,
            out_bins: spec.out_dim,
            weight_u32_offset: w.u32_offset,
            bias_u32_offset: b.u32_offset,
            use_silu: u32::from(spec.use_silu),
            use_residual: u32::from(res_buf.is_some()),
            _pad2: 0,
        },
    )?;

    let res_binding = res_buf.unwrap_or(input_buf);
    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(input_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(&weights.buffer)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(output_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(&params_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(4, &GpuBufferBinding::new(res_binding)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));

    Ok(ComputeStep {
        kind: StepKind::SimccHead,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(spec.out_dim, 64),
        wg_y: spec.rows,
        wg_z: 1,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_gau_attn_step(
    device: &GpuDevice,
    pipeline: &GpuComputePipeline,
    q_buf: &GpuBuffer,
    k_buf: &GpuBuffer,
    u_buf: &GpuBuffer,
    v_buf: &GpuBuffer,
    out_buf: &GpuBuffer,
    num_tokens: u32,
    hidden: u32,
    qk_dim: u32,
) -> Result<ComputeStep, JsValue> {
    let params_buf = create_uniform_buf(
        device,
        &GauAttnParams {
            num_tokens,
            hidden,
            qk_dim,
            inv_sqrt_qk: 1.0 / (qk_dim as f32).sqrt(),
        },
    )?;
    let entries = [
        GpuBindGroupEntry::new_with_gpu_buffer_binding(0, &GpuBufferBinding::new(q_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(1, &GpuBufferBinding::new(k_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(2, &GpuBufferBinding::new(u_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(3, &GpuBufferBinding::new(v_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(4, &GpuBufferBinding::new(out_buf)),
        GpuBindGroupEntry::new_with_gpu_buffer_binding(5, &GpuBufferBinding::new(&params_buf)),
    ];
    let bind_group = device.create_bind_group(&GpuBindGroupDescriptor::new(
        &entries,
        &pipeline.get_bind_group_layout(0),
    ));
    Ok(ComputeStep {
        kind: StepKind::GauAttn,
        bind_group,
        bind_group_alt: None,
        _params_buf: params_buf,
        _params_buf_alt: None,
        wg_x: div_ceil(hidden, 64),
        wg_y: num_tokens,
        wg_z: 1,
    })
}

#[inline]
pub(crate) const fn div_ceil(n: u32, d: u32) -> u32 {
    (n + d - 1) / d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgba_to_imagenet_chw_norm_and_zero_pad() {
        // 2x1 image: pixel 0 opaque (255, 0, 128, 255), pixel 1 transparent (255, 255, 255, 0)
        let rgba = [255u8, 0, 128, 255, 255, 255, 255, 0];
        let chw = rgba_to_imagenet_chw(&rgba, 2, 1);
        assert_eq!(chw.len(), 6);
        assert!((chw[0] - (1.0 - 0.485) / 0.229).abs() < 1e-5);
        assert!((chw[2] - (0.0 - 0.456) / 0.224).abs() < 1e-5);
        assert!((chw[4] - (128.0 / 255.0 - 0.406) / 0.225).abs() < 1e-5);
        // Transparent pixel must be exact 0.0 across all 3 channels
        assert_eq!(chw[1], 0.0);
        assert_eq!(chw[3], 0.0);
        assert_eq!(chw[5], 0.0);
    }
}
