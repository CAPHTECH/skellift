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
};

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: Conv2dParams;

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ox = gid.x;
    let oy = gid.y;
    let oc = gid.z;

    if (ox >= p.out_w || oy >= p.out_h || oc >= p.out_c) {
        return;
    }

    var acc = load_f16(p.bias_u32_offset, oc);
    let in_hw = p.in_h * p.in_w;
    let k_area = p.ksize * p.ksize;
    let oc_w_base = oc * p.in_c * k_area;

    for (var ic = 0u; ic < p.in_c; ic = ic + 1u) {
        let in_c_base = ic * in_hw;
        let w_c_base = oc_w_base + ic * k_area;

        for (var ky = 0u; ky < p.ksize; ky = ky + 1u) {
            let iy = i32(oy * p.stride + ky) - i32(p.pad);
            if (iy < 0 || iy >= i32(p.in_h)) {
                continue;
            }
            let in_row = in_c_base + u32(iy) * p.in_w;
            let w_row = w_c_base + ky * p.ksize;

            for (var kx = 0u; kx < p.ksize; kx = kx + 1u) {
                let ix = i32(ox * p.stride + kx) - i32(p.pad);
                if (ix < 0 || ix >= i32(p.in_w)) {
                    continue;
                }
                let x_val = input_buf[in_row + u32(ix)];
                let w_val = load_f16(p.weight_u32_offset, w_row + kx);
                acc = fma(x_val, w_val, acc);
            }
        }
    }

    if (p.use_silu != 0u) {
        acc = silu(acc);
    }

    let out_idx = (oc * p.out_h + oy) * p.out_w + ox;
    output_buf[out_idx] = acc;
}
