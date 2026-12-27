struct GauAttnParams {
    num_tokens: u32,
    hidden: u32,
    qk_dim: u32,
    inv_sqrt_qk: f32,
};

@group(0) @binding(0) var<storage, read> q_buf: array<f32>;
@group(0) @binding(1) var<storage, read> k_buf: array<f32>;
@group(0) @binding(2) var<storage, read> u_buf: array<f32>;
@group(0) @binding(3) var<storage, read> v_buf: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(5) var<uniform> p: GauAttnParams;

var<workgroup> s_attn: array<f32, 32>;

// Computes out[i, d] = U[i, d] * sum_j softmax_j(dot(Q[i], K[j]) * inv_sqrt_qk) * V[j, d]
// Dispatch: (ceil(hidden / 64), num_tokens, 1)
@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let d = gid.x;
    let i = gid.y;
    let tid = lid.x;

    // Step 1: threads tid < num_tokens compute attention logits for query token i
    if (i < p.num_tokens && tid < p.num_tokens) {
        let q_base = i * p.qk_dim;
        let k_base = tid * p.qk_dim;
        var dot_val = 0.0;
        for (var c = 0u; c < p.qk_dim; c = c + 1u) {
            dot_val = fma(q_buf[q_base + c], k_buf[k_base + c], dot_val);
        }
        s_attn[tid] = dot_val * p.inv_sqrt_qk;
    }
    workgroupBarrier();

    // Step 2: thread 0 performs numerically stable softmax over 0..num_tokens
    if (i < p.num_tokens && tid == 0u) {
        var max_v = s_attn[0];
        for (var j = 1u; j < p.num_tokens; j = j + 1u) {
            max_v = max(max_v, s_attn[j]);
        }
        var sum_e = 0.0;
        for (var j = 0u; j < p.num_tokens; j = j + 1u) {
            let e = exp(s_attn[j] - max_v);
            s_attn[j] = e;
            sum_e += e;
        }
        let inv_sum = select(0.0, 1.0 / sum_e, sum_e > 0.0);
        for (var j = 0u; j < p.num_tokens; j = j + 1u) {
            s_attn[j] *= inv_sum;
        }
    }
    workgroupBarrier();

    if (i >= p.num_tokens || d >= p.hidden) {
        return;
    }

    // Step 3: gated weighted sum over V
    var acc = 0.0;
    for (var j = 0u; j < p.num_tokens; j = j + 1u) {
        acc = fma(s_attn[j], v_buf[j * p.hidden + d], acc);
    }
    let idx = i * p.hidden + d;
    out_buf[idx] = u_buf[idx] * acc;
}
