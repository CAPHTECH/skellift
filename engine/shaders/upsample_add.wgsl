struct UpsampleAddParams {
    c: u32,
    high_h: u32,
    high_w: u32,
    low_h: u32,
    low_w: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<storage, read> low_buf: array<f32>;
@group(0) @binding(1) var<storage, read> high_buf: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(3) var<uniform> p: UpsampleAddParams;

// out[ch, y, x] = low[ch, y >> 1u, x >> 1u] + high[ch, y, x]
// Dispatch: (ceil(high_w / 16), ceil(high_h / 16), c)
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let ch = gid.z;
    if (x >= p.high_w || y >= p.high_h || ch >= p.c) {
        return;
    }
    let high_idx = (ch * p.high_h + y) * p.high_w + x;
    let ly = min(y >> 1u, p.low_h - 1u);
    let lx = min(x >> 1u, p.low_w - 1u);
    let low_idx = (ch * p.low_h + ly) * p.low_w + lx;
    out_buf[high_idx] = low_buf[low_idx] + high_buf[high_idx];
}
