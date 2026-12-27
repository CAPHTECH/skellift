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
};

@group(0) @binding(0) var<storage, read> input_buf: array<f32>;
@group(0) @binding(1) var<storage, read> weights_f16: array<u32>;
@group(0) @binding(2) var<storage, read_write> output_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: DwParams;

// Specialized 5x5 stride-1 pad-2 depthwise conv with 8x8 output tile + 2-pixel halo (12x12).
const TILE_IN: u32 = 12u;
const TILE_IN_AREA: u32 = 144u;
const K_AREA: u32 = 25u;

var<workgroup> in_tile: array<f32, 144>;
var<workgroup> w_tile: array<f32, 25>;

fn load_f16(base_u32: u32, elem_idx: u32) -> f32 {
    let packed = weights_f16[base_u32 + (elem_idx >> 1u)];
    let pair = unpack2x16float(packed);
    return select(pair.x, pair.y, (elem_idx & 1u) != 0u);
}

fn silu(x: f32) -> f32 {
    return x / (1.0 + exp(-x));
}

@compute @workgroup_size(8, 8, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) tid: u32,
) {
    let ox = gid.x;
    let oy = gid.y;
    let oc = gid.z;

    let valid_c = oc < p.c;
    let in_c_base = oc * p.in_h * p.in_w;

    // Cooperatively load 25 FP16 weights for this channel into shared memory.
    if (tid < K_AREA) {
        var wv = 0.0;
        if (valid_c) {
            wv = load_f16(p.weight_u32_offset, oc * K_AREA + tid);
        }
        w_tile[tid] = wv;
    }

    // Cooperatively load 12x12 halo input tile into shared memory (zero-padded outside bounds).
    let tile_origin_x = i32(wid.x * 8u) - 2;
    let tile_origin_y = i32(wid.y * 8u) - 2;
    for (var idx = tid; idx < TILE_IN_AREA; idx = idx + 64u) {
        let ty = idx / TILE_IN;
        let tx = idx - ty * TILE_IN;
        let iy = tile_origin_y + i32(ty);
        let ix = tile_origin_x + i32(tx);
        var xv = 0.0;
        if (valid_c && iy >= 0 && iy < i32(p.in_h) && ix >= 0 && ix < i32(p.in_w)) {
            xv = input_buf[in_c_base + u32(iy) * p.in_w + u32(ix)];
        }
        in_tile[idx] = xv;
    }

    workgroupBarrier();

    if (ox >= p.out_w || oy >= p.out_h || !valid_c) {
        return;
    }

    var acc = load_f16(p.bias_u32_offset, oc);
    let base_y = lid.y;
    let base_x = lid.x;

    // Unrolled 5x5 convolution strictly from workgroup shared memory.
    let r0 = (base_y + 0u) * TILE_IN + base_x;
    let r1 = (base_y + 1u) * TILE_IN + base_x;
    let r2 = (base_y + 2u) * TILE_IN + base_x;
    let r3 = (base_y + 3u) * TILE_IN + base_x;
    let r4 = (base_y + 4u) * TILE_IN + base_x;

    acc = fma(in_tile[r0 + 0u], w_tile[0u], acc);
    acc = fma(in_tile[r0 + 1u], w_tile[1u], acc);
    acc = fma(in_tile[r0 + 2u], w_tile[2u], acc);
    acc = fma(in_tile[r0 + 3u], w_tile[3u], acc);
    acc = fma(in_tile[r0 + 4u], w_tile[4u], acc);

    acc = fma(in_tile[r1 + 0u], w_tile[5u], acc);
    acc = fma(in_tile[r1 + 1u], w_tile[6u], acc);
    acc = fma(in_tile[r1 + 2u], w_tile[7u], acc);
    acc = fma(in_tile[r1 + 3u], w_tile[8u], acc);
    acc = fma(in_tile[r1 + 4u], w_tile[9u], acc);

    acc = fma(in_tile[r2 + 0u], w_tile[10u], acc);
    acc = fma(in_tile[r2 + 1u], w_tile[11u], acc);
    acc = fma(in_tile[r2 + 2u], w_tile[12u], acc);
    acc = fma(in_tile[r2 + 3u], w_tile[13u], acc);
    acc = fma(in_tile[r2 + 4u], w_tile[14u], acc);

    acc = fma(in_tile[r3 + 0u], w_tile[15u], acc);
    acc = fma(in_tile[r3 + 1u], w_tile[16u], acc);
    acc = fma(in_tile[r3 + 2u], w_tile[17u], acc);
    acc = fma(in_tile[r3 + 3u], w_tile[18u], acc);
    acc = fma(in_tile[r3 + 4u], w_tile[19u], acc);

    acc = fma(in_tile[r4 + 0u], w_tile[20u], acc);
    acc = fma(in_tile[r4 + 1u], w_tile[21u], acc);
    acc = fma(in_tile[r4 + 2u], w_tile[22u], acc);
    acc = fma(in_tile[r4 + 3u], w_tile[23u], acc);
    acc = fma(in_tile[r4 + 4u], w_tile[24u], acc);

    if (p.use_silu != 0u) {
        acc = silu(acc);
    }

    let out_idx = (oc * p.out_h + oy) * p.out_w + ox;
    output_buf[out_idx] = acc;
}
