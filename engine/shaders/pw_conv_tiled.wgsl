struct PwParams {
    in_c: u32,
    out_c: u32,
    h: u32,
    w: u32,
    weight_u32_offset: u32,
    bias_u32_offset: u32,
    use_silu: u32,
    use_residual: u32,
};

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: PwParams;
@group(0) @binding(4) var<storage, read> res_buf: array<f32>;

const TILE: u32 = 16u;

var<workgroup> w_tile: array<f32, 256>;
var<workgroup> x_tile: array<f32, 256>;

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

// 16x16 workgroup shared-memory tiled GEMM: Y[out_c, hw] = W[out_c, in_c] @ X[in_c, hw]
// Dispatch: (ceil(hw / 16), ceil(out_c / 16), 1)
@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let s = gid.x;
    let oc = gid.y;
    let lx = lid.x;
    let ly = lid.y;
    let hw = p.h * p.w;

    var acc = 0.0;
    let num_tiles = (p.in_c + TILE - 1u) / TILE;

    // Uniform loop across the entire workgroup — never early-return before workgroupBarrier().
    for (var t = 0u; t < num_tiles; t = t + 1u) {
        let k_base = t * TILE;

        let wk = k_base + lx;
        var w_val = 0.0;
        if (oc < p.out_c && wk < p.in_c) {
            w_val = load_f16(p.weight_u32_offset, oc * p.in_c + wk);
        }
        w_tile[ly * TILE + lx] = w_val;

        let xk = k_base + ly;
        var x_val = 0.0;
        if (xk < p.in_c && s < hw) {
            x_val = input_buf[xk * hw + s];
        }
        x_tile[ly * TILE + lx] = x_val;

        workgroupBarrier();

        let w_row = ly * TILE;
        for (var kk = 0u; kk < TILE; kk = kk + 4u) {
            acc = fma(w_tile[w_row + kk + 0u], x_tile[(kk + 0u) * TILE + lx], acc);
            acc = fma(w_tile[w_row + kk + 1u], x_tile[(kk + 1u) * TILE + lx], acc);
            acc = fma(w_tile[w_row + kk + 2u], x_tile[(kk + 2u) * TILE + lx], acc);
            acc = fma(w_tile[w_row + kk + 3u], x_tile[(kk + 3u) * TILE + lx], acc);
        }

        workgroupBarrier();
    }

    if (oc >= p.out_c || s >= hw) {
        return;
    }

    acc += load_f16(p.bias_u32_offset, oc);
    if (p.use_silu != 0u) {
        acc = silu(acc);
    }
    if (p.use_residual != 0u) {
        acc += res_buf[oc * hw + s];
    }

    output_buf[oc * hw + s] = acc;
}
