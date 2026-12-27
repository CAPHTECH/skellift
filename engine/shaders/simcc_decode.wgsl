struct Keypoint {
    x: f32,
    y: f32,
    score: f32,
};

struct DecodeParams {
    num_keypoints: u32,
    bins_x: u32,
    bins_y: u32,
    radii_packed: u32,
};

@group(0) @binding(0) var<storage, read> simcc_x: array<f32>;
@group(0) @binding(1) var<storage, read> simcc_y: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_kpts: array<Keypoint>;
@group(0) @binding(3) var<uniform> params: DecodeParams;

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= params.num_keypoints) {
        return;
    }

    let soft_radius = select(i32(params.radii_packed & 0xFFFFu), 4, params.radii_packed == 0u);
    let mass_radius = select(i32(params.radii_packed >> 16u), 12, params.radii_packed == 0u);

    // --- X axis ---
    let base_x = k * params.bins_x;
    var max_x_val = simcc_x[base_x];
    var max_x_idx = 0u;
    for (var i = 1u; i < params.bins_x; i = i + 1u) {
        let v = simcc_x[base_x + i];
        if (v > max_x_val) {
            max_x_val = v;
            max_x_idx = i;
        }
    }

    let x_lo_soft = max(0, i32(max_x_idx) - soft_radius);
    let x_hi_soft = min(i32(params.bins_x) - 1, i32(max_x_idx) + soft_radius);
    let x_lo_mass = max(0, i32(max_x_idx) - mass_radius);
    let x_hi_mass = min(i32(params.bins_x) - 1, i32(max_x_idx) + mass_radius);

    var sum_exp_x = 0.0;
    var win_mass_x = 0.0;
    var soft_num_x = 0.0;
    var soft_den_x = 0.0;
    for (var i = 0u; i < params.bins_x; i = i + 1u) {
        let e = exp(simcc_x[base_x + i] - max_x_val);
        sum_exp_x += e;
        let ii = i32(i);
        if (ii >= x_lo_mass && ii <= x_hi_mass) {
            win_mass_x += e;
        }
        if (ii >= x_lo_soft && ii <= x_hi_soft) {
            soft_num_x += f32(i) * e;
            soft_den_x += e;
        }
    }
    let x_sub = select(f32(max_x_idx), soft_num_x / soft_den_x, soft_den_x > 0.0);
    let score_x = select(0.0, win_mass_x / sum_exp_x, sum_exp_x > 0.0);

    // --- Y axis ---
    let base_y = k * params.bins_y;
    var max_y_val = simcc_y[base_y];
    var max_y_idx = 0u;
    for (var j = 1u; j < params.bins_y; j = j + 1u) {
        let v = simcc_y[base_y + j];
        if (v > max_y_val) {
            max_y_val = v;
            max_y_idx = j;
        }
    }

    let y_lo_soft = max(0, i32(max_y_idx) - soft_radius);
    let y_hi_soft = min(i32(params.bins_y) - 1, i32(max_y_idx) + soft_radius);
    let y_lo_mass = max(0, i32(max_y_idx) - mass_radius);
    let y_hi_mass = min(i32(params.bins_y) - 1, i32(max_y_idx) + mass_radius);

    var sum_exp_y = 0.0;
    var win_mass_y = 0.0;
    var soft_num_y = 0.0;
    var soft_den_y = 0.0;
    for (var j = 0u; j < params.bins_y; j = j + 1u) {
        let e = exp(simcc_y[base_y + j] - max_y_val);
        sum_exp_y += e;
        let jj = i32(j);
        if (jj >= y_lo_mass && jj <= y_hi_mass) {
            win_mass_y += e;
        }
        if (jj >= y_lo_soft && jj <= y_hi_soft) {
            soft_num_y += f32(j) * e;
            soft_den_y += e;
        }
    }
    let y_sub = select(f32(max_y_idx), soft_num_y / soft_den_y, soft_den_y > 0.0);
    let score_y = select(0.0, win_mass_y / sum_exp_y, sum_exp_y > 0.0);

    out_kpts[k] = Keypoint(
        (x_sub + 0.5) / f32(params.bins_x),
        (y_sub + 0.5) / f32(params.bins_y),
        min(score_x, score_y)
    );
}
