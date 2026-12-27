@group(0) @binding(0) var video_tex: texture_external;
@group(0) @binding(1) var video_sampler: sampler;
@group(0) @binding(2) var<storage, read_write> out_tensor: array<f32>;

struct Params {
    dst_w: u32,
    dst_h: u32,
    _pad0: u32,
    _pad1: u32,
    roi_x0: f32,
    roi_y0: f32,
    roi_w: f32,
    roi_h: f32,
};
@group(0) @binding(3) var<uniform> params: Params;

const MEAN = vec3<f32>(0.485, 0.456, 0.406);
const STD  = vec3<f32>(0.229, 0.224, 0.225);

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_w || gid.y >= params.dst_h) {
        return;
    }

    let u_crop = (f32(gid.x) + 0.5) / f32(params.dst_w);
    let v_crop = (f32(gid.y) + 0.5) / f32(params.dst_h);
    let uv = vec2<f32>(
        params.roi_x0 + u_crop * params.roi_w,
        params.roi_y0 + v_crop * params.roi_h
    );

    let hw = params.dst_w * params.dst_h;
    let idx = gid.y * params.dst_w + gid.x;

    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        out_tensor[idx]           = 0.0;
        out_tensor[hw + idx]      = 0.0;
        out_tensor[2u * hw + idx] = 0.0;
        return;
    }

    let rgb = textureSampleBaseClampToEdge(video_tex, video_sampler, uv).rgb;
    let norm = (rgb - MEAN) / STD;

    out_tensor[idx]           = norm.r;
    out_tensor[hw + idx]      = norm.g;
    out_tensor[2u * hw + idx] = norm.b;
}
