struct SimccHeadParams {
    num_keypoints: u32,
    in_dim: u32,
    out_bins: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
    use_residual: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: SimccHeadParams;
@group(0) @binding(4) var<storage, read> res_buf: array<f32>;

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bin = gid.x;
    let k = gid.y;

    if (bin >= p.out_bins || k >= p.num_keypoints) {
        return;
    }

    var acc = load_f16(p.bias_u32_offset, bin);
    let in_base = k * p.in_dim;

    if ((p.in_dim & 1u) == 0u) {
        let half_in = p.in_dim >> 1u;
        let w_u32_base = p.weight_u32_offset + bin * half_in;

        for (var i = 0u; i < half_in; i = i + 1u) {
            let w_pair = unpack2x16float(weights_f16[w_u32_base + i]);
            let x_idx = in_base + (i << 1u);
            let x0 = input_buf[x_idx];
            let x1 = input_buf[x_idx + 1u];
            acc += dot(vec2<f32>(x0, x1), w_pair);
        }
    } else {
        let w_base = bin * p.in_dim;
        for (var i = 0u; i < p.in_dim; i = i + 1u) {
            let x_val = input_buf[in_base + i];
            let w_val = load_f16(p.weight_u32_offset, w_base + i);
            acc = fma(x_val, w_val, acc);
        }
    }

    if (p.use_silu != 0u) {
        acc = silu(acc);
    }
    if (p.use_residual != 0u) {
        acc += res_buf[k * p.out_bins + bin];
    }
    output_buf[k * p.out_bins + bin] = acc;
}
