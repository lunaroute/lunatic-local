// Engine-private Metal kernels for NVIDIA Dory 2.0 (`dory2_gpu.rs`).
//
// Selected at compile time via `#define OP <id>` (entry point `main0`). Every
// dimension travels in `GdpFrame`, bound as the push constants after the last
// buffer; nothing here assumes a head size. All buffers are f32, token-major.
//
// DeltaProduct layer, from the six projected vectors to the input of the
// output projection (design doc steps 2-8):
//   OP 1 conv       causal depthwise convolution + SiLU, updates the tail
//   OP 2 prep       L2-normalise key and query heads in place; exp(g), beta
//   OP 3 recur      state recurrence over the chunk's tokens, in order
//   OP 4 gate_norm  o * silu(z), RMSNorm per key-head group, times ssm_norm
//
// The rest of the forward pass (OP 5-11 take `D2Push`, not `GdpFrame`):
//   OP 5 rmsnorm     RMSNorm, optionally the layer's conditioning scale/shift
//   OP 6 scale_cols  adapter gate
//   OP 7 add         y += u (adapter output)
//   OP 8 relu2       MLP activation
//   OP 9 residual    x += mixer output, optionally times the layer gate
//   OP 10 seam_entry loop entry: x_loop, entry norm and conditioning, mixing
//   OP 11 seam_exit  state update and exit gate

#include <metal_stdlib>
using namespace metal;

struct GdpFrame {
    uint num_tokens;
    uint conv_dim;
    uint conv_kernel;
    uint householder;
    uint key_heads;
    uint key_dim;
    uint val_heads;
    uint val_dim;
    float rms_eps;
    float l2_eps;
    uint pad0;
    uint pad1;
};

inline float d2_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float d2_silu(float x) {
    return x / (1.0f + exp(-x));
}

// As ggml's CPU softplus.
inline float d2_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

#if OP == 1
// ============================================================================
// OP 1: conv. One thread per channel; the token loop runs inside.
// bufs: [0] v (n x m*val_heads*val_dim), [1] k (n x m*key_heads*key_dim),
//       [2] q (n x key_heads*key_dim), [3] conv_w ([channel][tap]),
//       [4] tail ((kernel-1) x conv_dim, oldest first; updated),
//       [5] out (n x conv_dim)
// Channels are the concatenation v | k | q. The sequence seen by channel c is
// the tail followed by this chunk's tokens; token t's window is positions
// t .. t+kernel-1 of it, the last being the token itself.
// ============================================================================
kernel void main0(
    device const float* v [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* q [[buffer(2)]],
    device const float* conv_w [[buffer(3)]],
    device float* tail [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant GdpFrame& f [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= f.conv_dim || f.num_tokens == 0) return;
    uint vd = f.householder * f.val_heads * f.val_dim;
    uint kd = f.householder * f.key_heads * f.key_dim;
    uint qd = f.key_heads * f.key_dim;
    // Source of channel c in the token-major projection buffers.
    device const float* src;
    uint stride, col;
    if (c < vd) {
        src = v; stride = vd; col = c;
    } else if (c < vd + kd) {
        src = k; stride = kd; col = c - vd;
    } else {
        src = q; stride = qd; col = c - vd - kd;
    }
    uint hist = f.conv_kernel - 1;
    uint cd = f.conv_dim;
    device const float* w = conv_w + ulong(c) * f.conv_kernel;
    // Position p of the sequence: tail row p, then token p - hist.
    #define D2_SEQ(p) (((p) < hist) ? tail[ulong(p) * cd + c] : src[ulong((p) - hist) * stride + col])
    for (uint t = 0; t < f.num_tokens; ++t) {
        float acc = w[hist] * D2_SEQ(t + hist);
        for (uint i = 0; i < hist; ++i) {
            acc += w[i] * D2_SEQ(t + i);
        }
        out[ulong(t) * cd + c] = d2_silu(acc);
    }
    // New tail: the last `hist` positions. Row j reads position n + j > j, so
    // no row is read after it has been overwritten.
    for (uint j = 0; j < hist; ++j) {
        float x = D2_SEQ(f.num_tokens + j);
        tail[ulong(j) * cd + c] = x;
    }
    #undef D2_SEQ
}

#elif OP == 2
// ============================================================================
// OP 2: prep. One thread per work item, three ranges in one flat grid:
//   [0, n*(m+1)*key_heads)        L2-normalise one key or query head in place
//   next n*val_heads              decay = exp(ssm_a * softplus(a + dt_bias))
//   next n*m*val_heads            beta = sigmoid(b)
// bufs: [0] conv (n x conv_dim; OP 1 output, key/query heads updated),
//       [1] a (n x val_heads), [2] b (n x m*val_heads), [3] ssm_a (val_heads),
//       [4] dt_bias (val_heads), [5] decay (n x val_heads),
//       [6] beta (n x m*val_heads)
// ============================================================================
kernel void main0(
    device float* conv [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device const float* ssm_a [[buffer(3)]],
    device const float* dt_bias [[buffer(4)]],
    device float* decay [[buffer(5)]],
    device float* beta [[buffer(6)]],
    constant GdpFrame& f [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    uint n = f.num_tokens, m = f.householder, hv = f.val_heads;
    uint heads_per_tok = (m + 1) * f.key_heads;
    uint n_norm = n * heads_per_tok;
    uint n_gate = n * hv;
    uint n_beta = n * m * hv;
    if (gid < n_norm) {
        uint t = gid / heads_per_tok;
        uint head = gid % heads_per_tok;
        uint base = m * hv * f.val_dim + head * f.key_dim;
        device float* x = conv + ulong(t) * f.conv_dim + base;
        float ss = 0.0f;
        for (uint i = 0; i < f.key_dim; ++i) ss += x[i] * x[i];
        float r = 1.0f / sqrt(ss + f.l2_eps);
        for (uint i = 0; i < f.key_dim; ++i) x[i] *= r;
    } else if (gid < n_norm + n_gate) {
        uint i = gid - n_norm;
        uint h = i % hv;
        decay[i] = exp(ssm_a[h] * d2_softplus(a[i] + dt_bias[h]));
    } else if (gid < n_norm + n_gate + n_beta) {
        uint i = gid - n_norm - n_gate;
        beta[i] = d2_sigmoid(b[i]);
    }
}

#elif OP == 3
// ============================================================================
// OP 3: recur. One thread per (value head h, value column c); column c of a
// head's state is updated independently of the others, so the thread owns
// state row s[h][c][0..key_dim]. Value head h reads key head
// h / (val_heads / key_heads). The token loop runs inside.
//   per token:  S *= decay
//               for j < m:  u = S^T k_j;  S += k_j (x) (beta_j * (v_j - u))
//               o = (1 / sqrt(key_dim)) * S^T q
// bufs: [0] conv (n x conv_dim; OP 2 output), [1] decay (n x val_heads),
//       [2] beta (n x m*val_heads),
//       [3] state (val_heads x val_dim x key_dim, value-major; updated),
//       [4] o (n x val_heads*val_dim)
// ============================================================================
kernel void main0(
    device const float* conv [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* o [[buffer(4)]],
    constant GdpFrame& f [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint hv = f.val_heads, dv = f.val_dim, dk = f.key_dim, m = f.householder;
    if (gid >= hv * dv) return;
    uint h = gid / dv;
    uint c = gid % dv;
    uint kh = h / (hv / f.key_heads);
    uint kd = f.key_heads * dk;
    uint vd = hv * dv;
    device float* s = state + ulong(gid) * dk;
    float scale = 1.0f / sqrt(float(dk));
    for (uint t = 0; t < f.num_tokens; ++t) {
        device const float* x = conv + ulong(t) * f.conv_dim;
        float g = decay[ulong(t) * hv + h];
        for (uint i = 0; i < dk; ++i) s[i] *= g;
        for (uint j = 0; j < m; ++j) {
            device const float* kj = x + m * vd + j * kd + kh * dk;
            float u = 0.0f;
            for (uint i = 0; i < dk; ++i) u += s[i] * kj[i];
            float vj = x[j * vd + h * dv + c];
            float delta = (vj - u) * beta[ulong(t) * m * hv + j * hv + h];
            for (uint i = 0; i < dk; ++i) s[i] += kj[i] * delta;
        }
        device const float* qh = x + m * vd + m * kd + kh * dk;
        float acc = 0.0f;
        for (uint i = 0; i < dk; ++i) acc += s[i] * qh[i];
        o[ulong(t) * vd + h * dv + c] = acc * scale;
    }
}

#elif OP == 4
// ============================================================================
// OP 4: gate_norm. One thread per (token, group); key_heads groups of
// (val_heads / key_heads) * val_dim channels each.
//   y = o * silu(z);  out = y / sqrt(mean(y^2) + rms_eps) * norm_w
// bufs: [0] o (n x vd), [1] z (n x vd), [2] norm_w (vd), [3] out (n x vd)
// ============================================================================
kernel void main0(
    device const float* o [[buffer(0)]],
    device const float* z [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdpFrame& f [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint groups = f.key_heads;
    if (gid >= f.num_tokens * groups) return;
    uint t = gid / groups;
    uint grp = gid % groups;
    uint vd = f.val_heads * f.val_dim;
    uint gsz = vd / groups;
    ulong base = ulong(t) * vd + grp * gsz;
    float ss = 0.0f;
    for (uint i = 0; i < gsz; ++i) {
        float y = o[base + i] * d2_silu(z[base + i]);
        ss += y * y;
    }
    float r = 1.0f / sqrt(ss / float(gsz) + f.rms_eps);
    for (uint i = 0; i < gsz; ++i) {
        float y = o[base + i] * d2_silu(z[base + i]);
        out[base + i] = y * r * norm_w[grp * gsz + i];
    }
}

#elif OP >= 5 && OP <= 11
// ============================================================================
// Row and elementwise ops of the forward pass (OP 5-11), all f32. Every one
// takes `D2Push` as its push constants. `n` rows of width `d`, token-major.
// `tab` is the conditioning table: every per-layer and per-loop vector for
// every loop count, addressed by the float offsets `off0..off3`.
// Flag bits: D2_COND (apply conditioning / loop k > 0), D2_MIX (loop input
// mixing), D2_CLAMP (clamp outputs to +-65504, set when the output feeds the
// shared batched multiply, whose f16 operands overflow above that).
// Row ops (OP 5, 10) run one threadgroup per row; the rest one thread per
// element.
// ============================================================================
struct D2Push {
    uint n;
    uint d;
    uint row0;
    uint flags;
    uint off0;
    uint off1;
    uint off2;
    uint off3;
    float eps;
    float prior;
    uint pad0;
    uint pad1;
};

constant uint D2_COND = 1u;
constant uint D2_MIX = 2u;
constant uint D2_CLAMP = 4u;
constant float D2_F16_MAX = 65504.0f;

inline float d2_out(float x, uint flags) {
    return (flags & D2_CLAMP) ? clamp(x, -D2_F16_MAX, D2_F16_MAX) : x;
}

// 1 / sqrt(mean(x^2) + eps) over one row, reduced across the threadgroup.
inline float d2_row_rscale(device const float* x, uint d, float eps, threadgroup float* part, uint lid, uint tpg) {
    float ss = 0.0f;
    for (uint i = lid; i < d; i += tpg) ss += x[i] * x[i];
    part[lid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg / 2; s > 0; s >>= 1) {
        if (lid < s) part[lid] += part[lid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = part[0];
    return 1.0f / sqrt(total / float(d) + eps);
}

#if OP == 5
// OP 5 rmsnorm: y[t] = rmsnorm(x[row0 + t]) * w, then if D2_COND
// y = y * (1 + tab[off0..]) + tab[off1..] (layer scale and shift).
// bufs: [0] x, [1] w (d), [2] tab, [3] y. Grid: n threadgroups.
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* tab [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant D2Push& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    threadgroup float part[1024];
    if (t >= p.n) return;
    device const float* xr = x + ulong(p.row0 + t) * p.d;
    device float* yr = y + ulong(t) * p.d;
    float r = d2_row_rscale(xr, p.d, p.eps, part, lid, tpg);
    bool cond = (p.flags & D2_COND) != 0;
    for (uint i = lid; i < p.d; i += tpg) {
        float v = xr[i] * r * w[i];
        if (cond) v = v * (1.0f + tab[p.off0 + i]) + tab[p.off1 + i];
        yr[i] = d2_out(v, p.flags);
    }
}

#elif OP == 6
// OP 6 scale_cols: a[t][i] *= tab[off0 + i] (the adapter gate).
// bufs: [0] a (n x d), [1] tab.
kernel void main0(
    device float* a [[buffer(0)]],
    device const float* tab [[buffer(1)]],
    constant D2Push& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n * p.d) return;
    a[gid] = d2_out(a[gid] * tab[p.off0 + gid % p.d], p.flags);
}

#elif OP == 7
// OP 7 add: y += u. bufs: [0] y, [1] u (both n x d).
kernel void main0(
    device float* y [[buffer(0)]],
    device const float* u [[buffer(1)]],
    constant D2Push& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n * p.d) return;
    y[gid] = d2_out(y[gid] + u[gid], p.flags);
}

#elif OP == 8
// OP 8 relu2: h = relu(h)^2. bufs: [0] h (n x d).
kernel void main0(
    device float* h [[buffer(0)]],
    constant D2Push& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n * p.d) return;
    float r = max(h[gid], 0.0f);
    h[gid] = d2_out(r * r, p.flags);
}

#elif OP == 9
// OP 9 residual: x += mo, times (1 + tab[off0..]) if D2_COND (layer output
// gate). bufs: [0] x, [1] mo (both n x d), [2] tab.
kernel void main0(
    device float* x [[buffer(0)]],
    device const float* mo [[buffer(1)]],
    device const float* tab [[buffer(2)]],
    constant D2Push& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n * p.d) return;
    float v = mo[gid];
    if (p.flags & D2_COND) v *= 1.0f + tab[p.off0 + gid % p.d];
    x[gid] += v;
}

#elif OP == 10
// OP 10 seam_entry, loop entry for one token row:
//   x_loop = s + h_in;  xl = x_loop (clamped if D2_CLAMP; feeds state_update)
//   cur = x_loop                                             loop 0
//   cur = rmsnorm(x_loop) * w * (1 + tab[off0..]) + tab[off1..]
//         (+ h_in * tab[off2..] if D2_MIX)                    loop k > 0 (D2_COND)
// bufs: [0] s, [1] h_in, [2] w (loop_entry_norm), [3] tab, [4] cur, [5] xl.
// Grid: n threadgroups.
kernel void main0(
    device const float* s [[buffer(0)]],
    device const float* h_in [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* tab [[buffer(3)]],
    device float* cur [[buffer(4)]],
    device float* xl [[buffer(5)]],
    constant D2Push& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    threadgroup float part[1024];
    if (t >= p.n) return;
    ulong base = ulong(t) * p.d;
    for (uint i = lid; i < p.d; i += tpg) {
        xl[base + i] = s[base + i] + h_in[base + i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    // Each thread reads back only the elements it wrote, before any clamp.
    if (p.flags & D2_COND) {
        float r = d2_row_rscale(xl + base, p.d, p.eps, part, lid, tpg);
        for (uint i = lid; i < p.d; i += tpg) {
            float xv = xl[base + i];
            float v = xv * r * w[i] * (1.0f + tab[p.off0 + i]) + tab[p.off1 + i];
            if (p.flags & D2_MIX) v += h_in[base + i] * tab[p.off2 + i];
            cur[base + i] = v;
        }
        threadgroup_barrier(mem_flags::mem_device);
    } else {
        for (uint i = lid; i < p.d; i += tpg) cur[base + i] = xl[base + i];
    }
    for (uint i = lid; i < p.d; i += tpg) xl[base + i] = d2_out(xl[base + i], p.flags);
}

#elif OP == 11
// OP 11 seam_exit, per element of the loop state s:
//   beta = sigmoid(su + bias) * alpha        (alpha = softplus(state_alpha))
//   s_new = s + beta * (cur - s)
//   s += (tab[off0..] + prior) * (s_new - s)  (exit gate; prior 1 at loop 0)
// bufs: [0] s, [1] cur, [2] su (state_update(x_loop) without bias),
//       [3] bias, [4] alpha, [5] tab.
kernel void main0(
    device float* s [[buffer(0)]],
    device const float* cur [[buffer(1)]],
    device const float* su [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* alpha [[buffer(4)]],
    device const float* tab [[buffer(5)]],
    constant D2Push& p [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= p.n * p.d) return;
    uint i = gid % p.d;
    float sv = s[gid];
    float beta = d2_sigmoid(su[gid] + bias[i]) * alpha[i];
    float s_new = sv + beta * (cur[gid] - sv);
    float gate = tab[p.off0 + i] + p.prior;
    s[gid] = sv + gate * (s_new - sv);
}
#endif

#else
#error "dory2.metal: unknown OP"
#endif
