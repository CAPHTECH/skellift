struct TemporalParams {
    c: u32,
    h: u32,
    w: u32,
    has_prev: u32,
    w_gate_u32_offset: u32,
    b_gate_u32_offset: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> curr_buf: array<f32>;
@group(0) @binding(1) var<storage, read> prev_buf: array<f32>;
@group(0) @binding(2) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(4) var<uniform> p: TemporalParams;

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let oc = gid.z;

    if (x >= p.w || y >= p.h || oc >= p.c) {
        return;
    }

    let hw = p.h * p.w;
    let spatial = y * p.w + x;
    let out_idx = oc * hw + spatial;
    let curr_v = curr_buf[out_idx];

    if (p.has_prev == 0u) {
        out_buf[out_idx] = curr_v;
        return;
    }

    var logit = load_f16(p.b_gate_u32_offset, oc);

    if ((p.c & 1u) == 0u) {
        let half_c = p.c >> 1u;
        let w_u32_base = p.w_gate_u32_offset + oc * half_c;
        for (var ic2 = 0u; ic2 < half_c; ic2 = ic2 + 1u) {
            let w_pair = unpack2x16float(weights_f16[w_u32_base + ic2]);
            let ic = ic2 << 1u;
            let idx0 = ic * hw + spatial;
            let idx1 = (ic + 1u) * hw + spatial;
            let d0 = prev_buf[idx0] - curr_buf[idx0];
            let d1 = prev_buf[idx1] - curr_buf[idx1];
            logit += dot(vec2<f32>(d0, d1), w_pair);
        }
    } else {
        let w_base = oc * p.c;
        for (var ic = 0u; ic < p.c; ic = ic + 1u) {
            let idx = ic * hw + spatial;
            let d = prev_buf[idx] - curr_buf[idx];
            let w_val = load_f16(p.w_gate_u32_offset, w_base + ic);
            logit = fma(d, w_val, logit);
        }
    }

    let z = 1.0 / (1.0 + exp(-clamp(logit, -20.0, 20.0)));
    let prev_v = prev_buf[out_idx];
    out_buf[out_idx] = curr_v + z * (prev_v - curr_v);
}
