struct RmsNormParams {
    rows: u32,
    dim: u32,
    weight_u32_offset: u32,
    eps_bits: u32,
};

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: RmsNormParams;

var<workgroup> s_sum: array<f32, 64>;

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

// Dispatch: (1, rows, 1)
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let tid = lid.x;
    let row_base = row * p.dim;

    var local_sq = 0.0;
    if (row < p.rows) {
        var d = tid;
        loop {
            if (d >= p.dim) {
                break;
            }
            let v = input_buf[row_base + d];
            local_sq = fma(v, v, local_sq);
            d = d + 64u;
        }
    }
    s_sum[tid] = local_sq;
    workgroupBarrier();

    // Uniform reduction tree across 64 threads
    var stride = 32u;
    loop {
        if (stride == 0u) {
            break;
        }
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }

    if (row >= p.rows) {
        return;
    }

    let eps = bitcast<f32>(p.eps_bits);
    let mean_sq = s_sum[0] / f32(p.dim);
    let inv_rms = inverseSqrt(mean_sq + eps);

    var d = tid;
    loop {
        if (d >= p.dim) {
            break;
        }
        let w = load_f16(p.weight_u32_offset, d);
        output_buf[row_base + d] = input_buf[row_base + d] * inv_rms * w;
        d = d + 64u;
    }
}
