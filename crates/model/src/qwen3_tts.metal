// Native Apple Silicon Metal compute shaders for Qwen3-TTS-12Hz (0.6B/1.7B Base + CustomVoice).
// Uses single `main0` entry point selected by `#define OP <id>` (compatible with `vk::Gpu::native_pipe`).
// Static dimensions live in `Params` (push constant). Dynamic per-step positions live in `FrameState`
// (resident GPU buffer) so recorded command buffers can be replayed across frames without stale positions.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint n4;
    uint n5;
    float f0;
    float f1;
};

struct FrameState {
    uint pos;       // logical position for Talker / Predictor / Vocoder RoPE
    uint seq_len;   // active query count (M)
    uint hist_len;  // valid historical KV length (Vocoder SWA)
    uint tok_id;    // optional dynamic token/step id
    uint dst_off;   // optional element offset
    uint flags;     // kernel-specific flags
    float f_scale;  // runtime scalar
    uint pad;
};

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

// Exact erf-based GELU (Abramowitz & Stegun 7.1.26, < 1.5e-7 max error vs mlx.nn.gelu).
inline float gelu_exact_f(float x) {
    float z = x * 0.7071067811865475f;
    float sgn = (z < 0.0f) ? -1.0f : 1.0f;
    float az = fabs(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-az * az);
    return 0.5f * x * (1.0f + sgn * y);
}

// =========================================================================
// OP 0: F16 linear / GEMV / small-M GEMM (FP32 accumulation, optional bias)
// tg=256 (8 simdgroups, 1 row/sg -> grid.x = ceil(out_dim/8)).
// M=1: K-tiled 8 KiB SRAM activation cache (`sh_x[2048]`).
// M>1: BT=4 consecutive m rows sharing half4 w loads.
// bufs: [x(f32), w(half), bias(f32), out(f32)], push: Params
// n0=in_dim, n1=out_dim, n2=m_rows, n3=has_bias
// grid M=1: (ceil(out_dim/8), 1, 1), tg: 256
// grid M>1: (ceil(out_dim/8), ceil(m_rows/4), 1), tg: 256
// =========================================================================
#if OP == 0
kernel void main0(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint K = P.n0;
    uint out_dim = P.n1;
    uint m_rows = P.n2;
    uint row = tgid.x * 8u + sgitg;
    bool valid_row = row < out_dim;
    device const half* wr = valid_row ? (w + row * K) : w;

    if (m_rows == 1u) {
        threadgroup float sh_x[2048];
        constexpr uint TILE_E = 2048u;
        float acc = 0.0f;
        for (uint k_tile = 0u; k_tile < K; k_tile += TILE_E) {
            uint t_len = min(TILE_E, K - k_tile);
            for (uint i = tid; i < t_len; i += 256u) {
                sh_x[i] = x[k_tile + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_row) {
                uint t4 = ((K & 3u) == 0u) ? (t_len & ~3u) : 0u;
                device const half* wt = wr + k_tile;
                for (uint k = lane * 4u; k < t4; k += 128u) {
                    float4 xv = *reinterpret_cast<threadgroup const float4*>(sh_x + k);
                    float4 wf = float4(*reinterpret_cast<device const half4*>(wt + k));
                    acc += dot(xv, wf);
                }
                for (uint k = t4 + lane; k < t_len; k += 32u) {
                    acc += sh_x[k] * float(wt[k]);
                }
            }
            if (k_tile + TILE_E < K) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (!valid_row) return;
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (P.n3 != 0u) acc += bias[row];
            out[row] = acc;
        }
        return;
    }

    uint m0 = tgid.y * 4u;
    if (!valid_row || m0 >= m_rows) return;
    uint m_cnt = min(4u, m_rows - m0);
    uint k4 = ((K & 3u) == 0u) ? K : 0u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint k = lane * 4u; k < k4; k += 128u) {
        float4 wf = float4(*reinterpret_cast<device const half4*>(wr + k));
        acc0 += dot(*reinterpret_cast<device const float4*>(x + m0 * K + k), wf);
        if (m_cnt > 1u) acc1 += dot(*reinterpret_cast<device const float4*>(x + (m0 + 1u) * K + k), wf);
        if (m_cnt > 2u) acc2 += dot(*reinterpret_cast<device const float4*>(x + (m0 + 2u) * K + k), wf);
        if (m_cnt > 3u) acc3 += dot(*reinterpret_cast<device const float4*>(x + (m0 + 3u) * K + k), wf);
    }
    for (uint k = k4 + lane; k < K; k += 32u) {
        float wf = float(wr[k]);
        acc0 += x[m0 * K + k] * wf;
        if (m_cnt > 1u) acc1 += x[(m0 + 1u) * K + k] * wf;
        if (m_cnt > 2u) acc2 += x[(m0 + 2u) * K + k] * wf;
        if (m_cnt > 3u) acc3 += x[(m0 + 3u) * K + k] * wf;
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = (P.n3 != 0u) ? bias[row] : 0.0f;
        out[m0 * out_dim + row] = acc0 + b;
        if (m_cnt > 1u) out[(m0 + 1u) * out_dim + row] = acc1 + b;
        if (m_cnt > 2u) out[(m0 + 2u) * out_dim + row] = acc2 + b;
        if (m_cnt > 3u) out[(m0 + 3u) * out_dim + row] = acc3 + b;
    }
}
#endif

// =========================================================================
// OP 1: Q8_0 linear / GEMV / small-M GEMM (FP32 accumulation, optional bias)
// Matches `cohere_asr::quantize_q8_0_rows` and `gemv_q8.metal` SRAM + int2 pattern:
// 4 lanes per 32-element block, 64-bit int2 weight loads, tg=256 (8 rows/TG).
// M=1: K-tiled 8 KiB SRAM activation cache (`sh_x[64 * 32]`).
// M>1: BT=4 consecutive m rows sharing unpacked int2 weights & half scale.
// bufs: [x(f32), codes(char), scales(half), bias(f32), out(f32)], push: Params
// n0=in_dim (mult of 32), n1=out_dim, n2=m_rows, n3=has_bias
// grid M=1: (ceil(out_dim/8), 1, 1), tg: 256
// grid M>1: (ceil(out_dim/8), ceil(m_rows/4), 1), tg: 256
// =========================================================================
#if OP == 1
kernel void main0(
    device const float* x [[buffer(0)]],
    device const char* codes [[buffer(1)]],
    device const half* scales [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Params& P [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint K = P.n0;
    uint out_dim = P.n1;
    uint m_rows = P.n2;
    uint nb = K >> 5;
    uint row = tgid.x * 8u + sgitg;
    bool valid_row = row < out_dim;
    device const int2* codes_i2 = reinterpret_cast<device const int2*>(codes);
    uint cbase = valid_row ? (row * nb * 4u) : 0u;
    device const half* sr = valid_row ? (scales + row * nb) : scales;
    uint sub = lane & 3u;
    uint blk0 = lane >> 2u;

    if (m_rows == 1u) {
        threadgroup float sh_x[64u * 32u];
        constexpr uint TILE_BLKS = 64u;
        float acc = 0.0f;
        for (uint b_tile = 0u; b_tile < nb; b_tile += TILE_BLKS) {
            uint t_len = min(TILE_BLKS, nb - b_tile);
            uint tot_e = t_len << 5;
            uint x_base = b_tile << 5;
            for (uint i = tid; i < tot_e; i += 256u) {
                sh_x[i] = x[x_base + i];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_row) {
                for (uint l_blk = blk0; l_blk < t_len; l_blk += 8u) {
                    uint blk = b_tile + l_blk;
                    int2 wv = codes_i2[cbase + blk * 4u + sub];
                    float4 wf0 = float4(as_type<char4>(wv.x));
                    float4 wf1 = float4(as_type<char4>(wv.y));
                    uint s_off = (l_blk << 5) + (sub << 3);
                    float4 x0 = *reinterpret_cast<threadgroup const float4*>(sh_x + s_off);
                    float4 x1 = *reinterpret_cast<threadgroup const float4*>(sh_x + s_off + 4u);
                    acc = fma(dot(wf0, x0) + dot(wf1, x1), float(sr[blk]), acc);
                }
            }
            if (b_tile + TILE_BLKS < nb) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (!valid_row) return;
        acc = simd_sum(acc);
        if (lane == 0u) {
            if (P.n3 != 0u) acc += bias[row];
            out[row] = acc;
        }
        return;
    }

    uint m0 = tgid.y * 4u;
    if (!valid_row || m0 >= m_rows) return;
    uint m_cnt = min(4u, m_rows - m0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint blk = blk0; blk < nb; blk += 8u) {
        int2 wv = codes_i2[cbase + blk * 4u + sub];
        float d = float(sr[blk]);
        float4 wf0 = float4(as_type<char4>(wv.x)) * d;
        float4 wf1 = float4(as_type<char4>(wv.y)) * d;
        uint e_off = (blk << 5) + (sub << 3);
        {
            device const float* xr = x + m0 * K + e_off;
            acc0 += dot(wf0, *reinterpret_cast<device const float4*>(xr))
                  + dot(wf1, *reinterpret_cast<device const float4*>(xr + 4u));
        }
        if (m_cnt > 1u) {
            device const float* xr = x + (m0 + 1u) * K + e_off;
            acc1 += dot(wf0, *reinterpret_cast<device const float4*>(xr))
                  + dot(wf1, *reinterpret_cast<device const float4*>(xr + 4u));
        }
        if (m_cnt > 2u) {
            device const float* xr = x + (m0 + 2u) * K + e_off;
            acc2 += dot(wf0, *reinterpret_cast<device const float4*>(xr))
                  + dot(wf1, *reinterpret_cast<device const float4*>(xr + 4u));
        }
        if (m_cnt > 3u) {
            device const float* xr = x + (m0 + 3u) * K + e_off;
            acc3 += dot(wf0, *reinterpret_cast<device const float4*>(xr))
                  + dot(wf1, *reinterpret_cast<device const float4*>(xr + 4u));
        }
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = (P.n3 != 0u) ? bias[row] : 0.0f;
        out[m0 * out_dim + row] = acc0 + b;
        if (m_cnt > 1u) out[(m0 + 1u) * out_dim + row] = acc1 + b;
        if (m_cnt > 2u) out[(m0 + 2u) * out_dim + row] = acc2 + b;
        if (m_cnt > 3u) out[(m0 + 3u) * out_dim + row] = acc3 + b;
    }
}
#endif

// =========================================================================
// OP 2: RMSNorm (row-wise)
// bufs: [x(f32), w(f32), out(f32)], push: Params
// n0=dim, n1=n_rows, f0=eps
// grid: (n_rows, 1, 1), tg: 128
// =========================================================================
#if OP == 2
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Params& P [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= P.n1) return;
    uint D = P.n0;
    device const float* xr = x + row * D;
    device float* orow = out + row * D;
    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = xr[i];
        sum_sq += v * v;
    }
    threadgroup float shm[4];
    float sg = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) shm[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = shm[0] + shm[1] + shm[2] + shm[3];
    float inv = rsqrt(total / float(D) + P.f0);
    for (uint i = tid; i < D; i += tg_size) {
        orow[i] = xr[i] * inv * w[i];
    }
}
#endif

// =========================================================================
// OP 3: Per-head optional QK-RMSNorm + split-half RoPE + KV cache write (packed QKV input)
// Single simdgroup (tg=32) per head.
// Reads packed `qkv[t, (n_q + 2*n_kv)*hd]`, writes rotated `q_out[t, n_q*hd]`, k_cache, v_cache.
// bufs: [qkv(f32), q_out(f32), q_norm(f32), k_norm(f32), k_cache(half), v_cache(half), state(FrameState)]
// push: Params { n0=n_q_heads, n1=n_kv_heads, n2=head_dim, n3=seq_len, n4=apply_qk_norm, n5=kv_max_pos, f0=eps, f1=rope_theta }
// grid: (n_q_heads + n_kv_heads, seq_len, 1), tg: 32
// =========================================================================
#if OP == 3
kernel void main0(
    device const float* qkv [[buffer(0)]],
    device float* q_out [[buffer(1)]],
    device const float* q_norm [[buffer(2)]],
    device const float* k_norm [[buffer(3)]],
    device half* k_cache [[buffer(4)]],
    device half* v_cache [[buffer(5)]],
    device const FrameState* S [[buffer(6)]],
    constant Params& P [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_size3 [[threads_per_threadgroup]]
) {
    uint tg_size = tg_size3.x;
    uint h_idx = tgid.x;
    uint t = tgid.y;
    uint n_q = P.n0;
    uint n_kv = P.n1;
    uint hd = P.n2;
    uint half_hd = hd >> 1;
    if (t >= P.n3 || h_idx >= n_q + n_kv) return;

    uint pos = S->pos + t;
    uint q_dim = n_q * hd;
    uint kv_dim = n_kv * hd;
    uint qkv_stride = q_dim + 2u * kv_dim;
    device const float* row_qkv = qkv + t * qkv_stride;
    bool is_q = h_idx < n_q;
    uint local_h = is_q ? h_idx : (h_idx - n_q);

    threadgroup float buf[128];
    if (is_q) {
        device const float* qin = row_qkv + local_h * hd;
        device float* qh = q_out + (t * n_q + local_h) * hd;
        for (uint i = tid; i < hd; i += tg_size) buf[i] = qin[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (P.n4 != 0u) {
            float ss = 0.0f;
            for (uint i = tid; i < hd; i += tg_size) ss += buf[i] * buf[i];
            float total = simd_sum(ss);
            float inv = rsqrt(total / float(hd) + P.f0);
            for (uint i = tid; i < hd; i += tg_size) buf[i] = buf[i] * inv * q_norm[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < half_hd; i += tg_size) {
            float freq = 1.0f / pow(P.f1, float(2u * i) / float(hd));
            float ang = float(pos) * freq;
            float c = cos(ang);
            float s = sin(ang);
            float x0 = buf[i];
            float x1 = buf[i + half_hd];
            qh[i] = x0 * c - x1 * s;
            qh[i + half_hd] = x1 * c + x0 * s;
        }
    } else {
        device const float* kh = row_qkv + q_dim + local_h * hd;
        device const float* vh = row_qkv + q_dim + kv_dim + local_h * hd;
        uint slot = S->hist_len + t;
        if (slot >= P.n5) return;
        device half* kc = k_cache + slot * kv_dim + local_h * hd;
        device half* vc = v_cache + slot * kv_dim + local_h * hd;
        for (uint i = tid; i < hd; i += tg_size) {
            buf[i] = kh[i];
            vc[i] = half(vh[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (P.n4 != 0u) {
            float ss = 0.0f;
            for (uint i = tid; i < hd; i += tg_size) ss += buf[i] * buf[i];
            float total = simd_sum(ss);
            float inv = rsqrt(total / float(hd) + P.f0);
            for (uint i = tid; i < hd; i += tg_size) buf[i] = buf[i] * inv * k_norm[i];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = tid; i < half_hd; i += tg_size) {
            float freq = 1.0f / pow(P.f1, float(2u * i) / float(hd));
            float ang = float(pos) * freq;
            float c = cos(ang);
            float s = sin(ang);
            float x0 = buf[i];
            float x1 = buf[i + half_hd];
            kc[i] = half(x0 * c - x1 * s);
            kc[i + half_hd] = half(x1 * c + x0 * s);
        }
    }
}
#endif

// =========================================================================
// OP 4: Causal / Sliding-Window GQA Attention (register-only online softmax, FP32 accum)
// Single simdgroup (tg=32) per head, zero threadgroup memory, zero barriers (hd <= 128).
// Reads `q_vi = S->hist_len + t`; attends to `ki in [max(0, q_vi + 1 - window), q_vi]`
// (if window == 0, full causal [0, q_vi]).
// bufs: [q(f32), k_cache(half), v_cache(half), out(f32), state(FrameState)]
// push: Params { n0=n_q_heads, n1=n_kv_heads, n2=head_dim, n3=seq_len, n4=window, f0=scale }
// grid: (n_q_heads, seq_len, 1), tg: 32
// =========================================================================
#if OP == 4
kernel void main0(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    device const FrameState* S [[buffer(4)]],
    constant Params& P [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint qh_idx = tgid.x;
    uint t = tgid.y;
    uint n_q = P.n0;
    uint n_kv = P.n1;
    uint hd = P.n2;
    if (qh_idx >= n_q || t >= P.n3) return;
    uint groups = n_q / n_kv;
    uint kvh = qh_idx / groups;
    uint kv_dim = n_kv * hd;
    uint q_vi = S->hist_len + t;
    uint k_end = q_vi + 1u;
    uint k_start = (P.n4 > 0u && k_end > P.n4) ? (k_end - P.n4) : 0u;

    device const float* qr = q + (t * n_q + qh_idx) * hd;
    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint j = 0u; j < 4u; ++j) {
        uint idx = lane + j * 32u;
        if (idx < hd) q_reg[j] = qr[idx];
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;
    for (uint ki = k_start; ki < k_end; ++ki) {
        device const half* kh = k_cache + ki * kv_dim + kvh * hd;
        float dot = 0.0f;
        for (uint j = 0u; j < 4u; ++j) {
            uint idx = lane + j * 32u;
            if (idx < hd) dot += q_reg[j] * float(kh[idx]);
        }
        float sc = simd_sum(dot) * P.f0;
        float m_new = max(m_run, sc);
        float alpha = exp(m_run - m_new);
        float p = exp(sc - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;
        device const half* vh = v_cache + ki * kv_dim + kvh * hd;
        for (uint j = 0u; j < 4u; ++j) {
            uint idx = lane + j * 32u;
            if (idx < hd) acc_reg[j] = acc_reg[j] * alpha + p * float(vh[idx]);
        }
    }
    float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device float* oh = out + (t * n_q + qh_idx) * hd;
    for (uint j = 0u; j < 4u; ++j) {
        uint idx = lane + j * 32u;
        if (idx < hd) oh[idx] = acc_reg[j] * inv_l;
    }
}
#endif

// =========================================================================
// OP 5: SwiGLU from packed GateUp (`out[t, d] = silu(gu[t, d]) * gu[t, inter + d]`)
// bufs: [gu(f32 [seq_len, 2*inter]), out(f32 [seq_len, inter])]
// push: Params { n0=inter, n1=seq_len }
// =========================================================================
#if OP == 5
kernel void main0(
    device const float* gu [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant Params& P [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = P.n0 * P.n1;
    if (gid >= total) return;
    uint t = gid / P.n0;
    uint d = gid - t * P.n0;
    uint base = t * (2u * P.n0) + d;
    out[gid] = silu_f(gu[base]) * gu[base + P.n0];
}
#endif

// =========================================================================
// OP 6: Residual add (`x += y`, or `x += scale[i % dim] * y` if n2 != 0)
// bufs: [x(f32), y(f32), scale(f32)], push: Params { n0=count, n1=dim, n2=has_scale }
// =========================================================================
#if OP == 6
kernel void main0(
    device float* x [[buffer(0)]],
    device const float* y [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    constant Params& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= P.n0) return;
    float add = y[gid];
    if (P.n2 != 0u) add *= scale[gid % P.n1];
    x[gid] += add;
}
#endif

// =========================================================================
// OP 7: Embed gather + add (`dst[out_off + d] += emb[(row_off + tok_buf[P.n2]) * dim + d]`, or replace if n1 != 0)
// bufs: [emb(f32), tok_buf(uint), dst(f32)], push: Params { n0=dim, n1=overwrite, n2=tok_slot, n3=row_off, n4=out_off }
// =========================================================================
#if OP == 7
kernel void main0(
    device const float* emb [[buffer(0)]],
    device const uint* tok_buf [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant Params& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= P.n0) return;
    float v = emb[(P.n3 + tok_buf[P.n2]) * P.n0 + gid];
    if (P.n1 != 0u) dst[P.n4 + gid] = v;
    else dst[P.n4 + gid] += v;
}
#endif

// =========================================================================
// OP 8: SplitRVQ codebook gather + sum (1 semantic + 15 acoustic -> [sem(256), ac(256)])
// bufs: [codes(uint [t, 16]), sem_cb(half), ac_cbs(half [15, bins, d]), out(f32 [t, 2*d])]
// push: Params { n0=t_frames, n1=rvq_dim, n2=bins, n3=n_ac }
// grid: (rvq_dim, t_frames, 1)
// =========================================================================
#if OP == 8
kernel void main0(
    device const uint* codes [[buffer(0)]],
    device const half* sem_cb [[buffer(1)]],
    device const half* ac_cbs [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint t = gid.y;
    uint D = P.n1;
    uint bins = P.n2;
    uint n_ac = P.n3;
    if (d >= D || t >= P.n0) return;
    uint n_q = 1u + n_ac;
    device const uint* c_row = codes + t * n_q;
    float sem = float(sem_cb[c_row[0] * D + d]);
    float ac = 0.0f;
    uint cb_stride = bins * D;
    for (uint q = 0u; q < n_ac; ++q) {
        ac += float(ac_cbs[q * cb_stride + c_row[q + 1u] * D + d]);
    }
    device float* o_row = out + t * (2u * D);
    o_row[d] = sem;
    o_row[D + d] = ac;
}
#endif

// =========================================================================
// OP 9: Dual RVQ output projection (`out = W_sem*sem + b_sem + W_ac*ac + b_ac`)
// bufs: [rvq_vecs(f32 [t, 2*d]), w_sem(half), b_sem(f32), w_ac(half), b_ac(f32), out(f32 [t, out_d])]
// push: Params { n0=rvq_dim, n1=out_dim, n2=t_frames }
// grid: (ceil(out_dim/4), t_frames, 1), tg: 128
// =========================================================================
#if OP == 9
kernel void main0(
    device const float* rvq_vecs [[buffer(0)]],
    device const half* w_sem [[buffer(1)]],
    device const float* b_sem [[buffer(2)]],
    device const half* w_ac [[buffer(3)]],
    device const float* b_ac [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant Params& P [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 4u + sgitg;
    uint t = tgid.y;
    if (row >= P.n1 || t >= P.n2) return;
    uint D = P.n0;
    device const float* sv = rvq_vecs + t * (2u * D);
    device const float* av = sv + D;
    device const half* ws = w_sem + row * D;
    device const half* wa = w_ac + row * D;
    uint d4 = ((D & 3u) == 0u) ? D : 0u;
    float acc = 0.0f;
    for (uint i = lane * 4u; i < d4; i += 128u) {
        float4 sv4 = *reinterpret_cast<device const float4*>(sv + i);
        float4 av4 = *reinterpret_cast<device const float4*>(av + i);
        half4 ws4 = *reinterpret_cast<device const half4*>(ws + i);
        half4 wa4 = *reinterpret_cast<device const half4*>(wa + i);
        acc += sv4.x * float(ws4.x) + sv4.y * float(ws4.y) + sv4.z * float(ws4.z) + sv4.w * float(ws4.w);
        acc += av4.x * float(wa4.x) + av4.y * float(wa4.y) + av4.z * float(wa4.z) + av4.w * float(wa4.w);
    }
    for (uint i = d4 + lane; i < D; i += 32u) {
        acc += sv[i] * float(ws[i]) + av[i] * float(wa[i]);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        out[t * P.n1 + row] = acc + b_sem[row] + b_ac[row];
    }
}
#endif

// =========================================================================
// OP 10: Race-free Causal Conv1d step (reads IMMUTABLE hist + x, writes out)
// w layout: REPACKED [out_c, k, in_c] in half for coalesced half4 reads along in_c.
// BT=4 consecutive timesteps per simdgroup reusing each loaded weight vector 4x.
// bufs: [hist(f32 [pad, in_c]), x(f32 [t, in_c]), w(half), bias(f32), out(f32 [t, out_c])]
// push: Params { n0=in_c, n1=out_c, n2=k, n3=dilation, n4=t_len, n5=pad }
// grid: (ceil(out_c/4), ceil(t_len/4), 1), tg: 128 (4 simdgroups)
// =========================================================================
#if OP == 10
kernel void main0(
    device const float* hist [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Params& P [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint o = tgid.x * 4u + sgitg;
    uint t_base = tgid.y * 4u;
    uint in_c = P.n0;
    uint out_c = P.n1;
    uint k = P.n2;
    uint dil = P.n3;
    uint t_len = P.n4;
    uint pad = P.n5;
    if (o >= out_c || t_base >= t_len) return;
    uint m_cnt = min(4u, t_len - t_base);
    uint ic4 = ((in_c & 3u) == 0u) ? in_c : 0u;

    device const half* wo = w + o * k * in_c;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ki = 0u; ki < k; ++ki) {
        device const half* wk = wo + ki * in_c;
        uint s0 = t_base + ki * dil;
        device const float* xr0 = (s0 < pad) ? (hist + s0 * in_c) : (x + (s0 - pad) * in_c);
        device const float* xr1 = xr0;
        device const float* xr2 = xr0;
        device const float* xr3 = xr0;
        if (m_cnt > 1u) { uint s1 = s0 + 1u; xr1 = (s1 < pad) ? (hist + s1 * in_c) : (x + (s1 - pad) * in_c); }
        if (m_cnt > 2u) { uint s2 = s0 + 2u; xr2 = (s2 < pad) ? (hist + s2 * in_c) : (x + (s2 - pad) * in_c); }
        if (m_cnt > 3u) { uint s3 = s0 + 3u; xr3 = (s3 < pad) ? (hist + s3 * in_c) : (x + (s3 - pad) * in_c); }
        for (uint ic = lane * 4u; ic < ic4; ic += 128u) {
            float4 wf = float4(*reinterpret_cast<device const half4*>(wk + ic));
            acc0 += dot(wf, *reinterpret_cast<device const float4*>(xr0 + ic));
            if (m_cnt > 1u) acc1 += dot(wf, *reinterpret_cast<device const float4*>(xr1 + ic));
            if (m_cnt > 2u) acc2 += dot(wf, *reinterpret_cast<device const float4*>(xr2 + ic));
            if (m_cnt > 3u) acc3 += dot(wf, *reinterpret_cast<device const float4*>(xr3 + ic));
        }
        for (uint ic = ic4 + lane; ic < in_c; ic += 32u) {
            float wf = float(wk[ic]);
            acc0 += wf * xr0[ic];
            if (m_cnt > 1u) acc1 += wf * xr1[ic];
            if (m_cnt > 2u) acc2 += wf * xr2[ic];
            if (m_cnt > 3u) acc3 += wf * xr3[ic];
        }
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = bias[o];
        out[t_base * out_c + o] = acc0 + b;
        if (m_cnt > 1u) out[(t_base + 1u) * out_c + o] = acc1 + b;
        if (m_cnt > 2u) out[(t_base + 2u) * out_c + o] = acc2 + b;
        if (m_cnt > 3u) out[(t_base + 3u) * out_c + o] = acc3 + b;
    }
}
#endif

// =========================================================================
// OP 11: Race-free history tail snapshot (writes last `pad` rows of [hist, x] into `hist_out`)
// bufs: [hist(f32 [pad, c]), x(f32 [t, c]), hist_out(f32 [pad, c])]
// push: Params { n0=c, n1=t_len, n2=pad }
// =========================================================================
#if OP == 11
kernel void main0(
    device const float* hist [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* hist_out [[buffer(2)]],
    constant Params& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = P.n0;
    uint pad = P.n2;
    uint total_elems = pad * c;
    if (gid >= total_elems) return;
    uint dst_t = gid / c;
    uint ch = gid - dst_t * c;
    uint full_t = pad + P.n1;
    uint src_t = (full_t - pad) + dst_t;
    hist_out[gid] = (src_t < pad) ? hist[src_t * c + ch] : x[(src_t - pad) * c + ch];
}
#endif

// =========================================================================
// OP 12: Race-free Causal Depthwise Conv1d step (groups=C, reads immutable hist + x)
// w layout: [C, k] in half
// bufs: [hist(f32 [pad, C]), x(f32 [t, C]), w(half), bias(f32), out(f32 [t, C])]
// push: Params { n0=C, n1=k, n2=t_len, n3=pad }
// grid: (C, t_len, 1)
// =========================================================================
#if OP == 12
kernel void main0(
    device const float* hist [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device const half* w [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Params& P [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint t = gid.y;
    uint C = P.n0;
    uint k = P.n1;
    uint pad = P.n3;
    if (c >= C || t >= P.n2) return;
    device const half* wk = w + c * k;
    float acc = bias[c];
    for (uint ki = 0u; ki < k; ++ki) {
        uint src_t = t + ki;
        float v = (src_t < pad) ? hist[src_t * C + c] : x[(src_t - pad) * C + c];
        acc += float(wk[ki]) * v;
    }
    out[t * C + c] = acc;
}
#endif

// =========================================================================
// OP 13: Channel-wise LayerNorm (eps=1e-6)
// bufs: [x(f32), w(f32), b(f32), out(f32)], push: Params { n0=dim, n1=n_rows, f0=eps }
// grid: (n_rows, 1, 1), tg: 128
// =========================================================================
#if OP == 13
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* b [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= P.n1) return;
    uint D = P.n0;
    device const float* xr = x + row * D;
    device float* orow = out + row * D;
    threadgroup float shm[4];
    float s = 0.0f;
    for (uint i = tid; i < D; i += tg_size) s += xr[i];
    float sg = simd_sum(s);
    if ((tid & 31u) == 0u) shm[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = (shm[0] + shm[1] + shm[2] + shm[3]) / float(D);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float vsum = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float sg2 = simd_sum(vsum);
    if ((tid & 31u) == 0u) shm[tid >> 5] = sg2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((shm[0] + shm[1] + shm[2] + shm[3]) / float(D) + P.f0);
    for (uint i = tid; i < D; i += tg_size) {
        orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}
#endif

// =========================================================================
// OP 14: Exact erf-based GELU (in-place)
// bufs: [x(f32)], push: Params { n0=count }
// =========================================================================
#if OP == 14
kernel void main0(
    device float* x [[buffer(0)]],
    constant Params& P [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= P.n0) return;
    x[gid] = gelu_exact_f(x[gid]);
}
#endif

// =========================================================================
// OP 15: SnakeBeta (`out[t,c] = x + inv_beta[c] * sin(x * exp_alpha[c])^2`)
// bufs: [x(f32), exp_alpha(f32), inv_beta(f32), out(f32)], push: Params { n0=C, n1=t_len }
// =========================================================================
#if OP == 15
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* exp_alpha [[buffer(1)]],
    device const float* inv_beta [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = P.n0 * P.n1;
    if (gid >= total) return;
    uint c = gid % P.n0;
    float v = x[gid];
    float s = sin(v * exp_alpha[c]);
    out[gid] = v + inv_beta[c] * s * s;
}
#endif

// =========================================================================
// OP 16: Stateless Causal Transpose Conv1d (`k == stride`, e.g. k=2, s=2)
// w layout: REPACKED [k, out_c, in_c] in half for coalesced half4 reads along in_c.
// BT=4 consecutive input timesteps `ti` per simdgroup.
// bufs: [x(f32 [t, in_c]), w(half), bias(f32), out(f32 [t*s, out_c])]
// push: Params { n0=in_c, n1=out_c, n2=stride, n3=t_len }
// grid: (ceil(out_c/4), ceil(t_len/4), stride), tg: 128
// =========================================================================
#if OP == 16
kernel void main0(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint o = tgid.x * 4u + sgitg;
    uint ti_base = tgid.y * 4u;
    uint ki = tgid.z;
    uint in_c = P.n0;
    uint out_c = P.n1;
    uint s = P.n2;
    uint t_len = P.n3;
    if (o >= out_c || ti_base >= t_len || ki >= s) return;
    uint m_cnt = min(4u, t_len - ti_base);
    uint ic4 = ((in_c & 3u) == 0u) ? in_c : 0u;
    device const half* wk = w + (ki * out_c + o) * in_c;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ic = lane * 4u; ic < ic4; ic += 128u) {
        float4 wf = float4(*reinterpret_cast<device const half4*>(wk + ic));
        acc0 += dot(wf, *reinterpret_cast<device const float4*>(x + ti_base * in_c + ic));
        if (m_cnt > 1u) acc1 += dot(wf, *reinterpret_cast<device const float4*>(x + (ti_base + 1u) * in_c + ic));
        if (m_cnt > 2u) acc2 += dot(wf, *reinterpret_cast<device const float4*>(x + (ti_base + 2u) * in_c + ic));
        if (m_cnt > 3u) acc3 += dot(wf, *reinterpret_cast<device const float4*>(x + (ti_base + 3u) * in_c + ic));
    }
    for (uint ic = ic4 + lane; ic < in_c; ic += 32u) {
        float wf = float(wk[ic]);
        acc0 += wf * x[ti_base * in_c + ic];
        if (m_cnt > 1u) acc1 += wf * x[(ti_base + 1u) * in_c + ic];
        if (m_cnt > 2u) acc2 += wf * x[(ti_base + 2u) * in_c + ic];
        if (m_cnt > 3u) acc3 += wf * x[(ti_base + 3u) * in_c + ic];
    }
    acc0 = simd_sum(acc0);
    if (m_cnt > 1u) acc1 = simd_sum(acc1);
    if (m_cnt > 2u) acc2 = simd_sum(acc2);
    if (m_cnt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = bias[o];
        out[(ti_base * s + ki) * out_c + o] = acc0 + b;
        if (m_cnt > 1u) out[((ti_base + 1u) * s + ki) * out_c + o] = acc1 + b;
        if (m_cnt > 2u) out[((ti_base + 2u) * s + ki) * out_c + o] = acc2 + b;
        if (m_cnt > 3u) out[((ti_base + 3u) * s + ki) * out_c + o] = acc3 + b;
    }
}
#endif

// =========================================================================
// OP 17: Race-free Overlap-Add Causal Transpose Conv1d (`k == 2 * stride`)
// Reads immutable `carry_in [stride, out_c]`, writes `out [t*s, out_c]` and
// bias-excluded `carry_out [stride, out_c]`. ZERO atomics, ZERO races!
// w layout: REPACKED [k, out_c, in_c] in half for coalesced half4 reads along in_c.
// BT=4 consecutive output blocks `ti = ti_base + j` (0 <= ti <= t_len) per simdgroup.
// bufs: [x(f32 [t, in_c]), w(half), bias(f32), carry_in(f32 [s, out_c]), out(f32 [t*s, out_c]), carry_out(f32 [s, out_c])]
// push: Params { n0=in_c, n1=out_c, n2=stride, n3=t_len }
// grid: (ceil(out_c/4), ceil((t_len + 1)/4), stride), tg: 128
// =========================================================================
#if OP == 17
kernel void main0(
    device const float* x [[buffer(0)]],
    device const half* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* carry_in [[buffer(3)]],
    device float* out [[buffer(4)]],
    device float* carry_out [[buffer(5)]],
    constant Params& P [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint o = tgid.x * 4u + sgitg;
    uint ti_base = tgid.y * 4u;
    uint rem = tgid.z;
    uint in_c = P.n0;
    uint out_c = P.n1;
    uint s = P.n2;
    uint t_len = P.n3;
    uint total_ti = t_len + 1u;
    if (o >= out_c || ti_base >= total_ti || rem >= s) return;
    uint ic4 = ((in_c & 3u) == 0u) ? in_c : 0u;

    device const half* w0 = w + (rem * out_c + o) * in_c;
    device const half* w1 = w + ((rem + s) * out_c + o) * in_c;

    bool v0 = ti_base < total_ti;
    bool v1 = (ti_base + 1u) < total_ti;
    bool v2 = (ti_base + 2u) < total_ti;
    bool v3 = (ti_base + 3u) < total_ti;
    bool c0 = ti_base < t_len;
    bool c1 = (ti_base + 1u) < t_len;
    bool c2 = (ti_base + 2u) < t_len;
    bool c3 = (ti_base + 3u) < t_len;
    bool p0 = (ti_base >= 1u) && ((ti_base - 1u) < t_len);
    bool p1 = c0;
    bool p2 = c1;
    bool p3 = c2;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint ic = lane * 4u; ic < ic4; ic += 128u) {
        float4 w0f = float4(*reinterpret_cast<device const half4*>(w0 + ic));
        float4 w1f = float4(*reinterpret_cast<device const half4*>(w1 + ic));
        if (p0) {
            float4 xp = *reinterpret_cast<device const float4*>(x + (ti_base - 1u) * in_c + ic);
            acc0 += dot(xp, w1f);
        }
        if (c0) {
            float4 x0 = *reinterpret_cast<device const float4*>(x + ti_base * in_c + ic);
            acc0 += dot(x0, w0f);
            if (v1) acc1 += dot(x0, w1f);
        }
        if (c1) {
            float4 x1 = *reinterpret_cast<device const float4*>(x + (ti_base + 1u) * in_c + ic);
            acc1 += dot(x1, w0f);
            if (v2) acc2 += dot(x1, w1f);
        }
        if (c2) {
            float4 x2 = *reinterpret_cast<device const float4*>(x + (ti_base + 2u) * in_c + ic);
            acc2 += dot(x2, w0f);
            if (v3) acc3 += dot(x2, w1f);
        }
        if (c3) {
            float4 x3 = *reinterpret_cast<device const float4*>(x + (ti_base + 3u) * in_c + ic);
            acc3 += dot(x3, w0f);
        }
    }
    for (uint ic = ic4 + lane; ic < in_c; ic += 32u) {
        float w0f = float(w0[ic]);
        float w1f = float(w1[ic]);
        if (p0) acc0 += x[(ti_base - 1u) * in_c + ic] * w1f;
        if (c0) {
            float x0 = x[ti_base * in_c + ic];
            acc0 += x0 * w0f;
            if (v1) acc1 += x0 * w1f;
        }
        if (c1) {
            float x1 = x[(ti_base + 1u) * in_c + ic];
            acc1 += x1 * w0f;
            if (v2) acc2 += x1 * w1f;
        }
        if (c2) {
            float x2 = x[(ti_base + 2u) * in_c + ic];
            acc2 += x2 * w0f;
            if (v3) acc3 += x2 * w1f;
        }
        if (c3) acc3 += x[(ti_base + 3u) * in_c + ic] * w0f;
    }

    acc0 = simd_sum(acc0);
    if (v1) acc1 = simd_sum(acc1);
    if (v2) acc2 = simd_sum(acc2);
    if (v3) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = bias[o];
        if (v0) {
            uint ti = ti_base;
            float cv = (ti == 0u) ? carry_in[rem * out_c + o] : 0.0f;
            if (ti < t_len) out[(ti * s + rem) * out_c + o] = acc0 + b + cv;
            else carry_out[rem * out_c + o] = acc0 + cv;
        }
        if (v1) {
            uint ti = ti_base + 1u;
            if (ti < t_len) out[(ti * s + rem) * out_c + o] = acc1 + b;
            else carry_out[rem * out_c + o] = acc1;
        }
        if (v2) {
            uint ti = ti_base + 2u;
            if (ti < t_len) out[(ti * s + rem) * out_c + o] = acc2 + b;
            else carry_out[rem * out_c + o] = acc2;
        }
        if (v3) {
            uint ti = ti_base + 3u;
            if (ti < t_len) out[(ti * s + rem) * out_c + o] = acc3 + b;
            else carry_out[rem * out_c + o] = acc3;
        }
    }
}
#endif

// =========================================================================
// OP 18: Clamp [-1.0, 1.0] (in-place)
// =========================================================================
#if OP == 18
kernel void main0(
    device float* x [[buffer(0)]],
    constant Params& P [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= P.n0) return;
    x[gid] = clamp(x[gid], -1.0f, 1.0f);
}
#endif

// =========================================================================
// OP 19: Race-free SWA KV tail snapshot into tmp buffer
// Copies last `keep = min(hist_len + seq_len, window - 1)` entries from kv[0..hist_len+seq_len]
// into dst[0..keep].
// bufs: [kv(half), dst(half), state(FrameState)]
// push: Params { n0=kv_dim, n1=window, n2=seq_len }
// =========================================================================
#if OP == 19
kernel void main0(
    device const half* kv [[buffer(0)]],
    device half* dst [[buffer(1)]],
    device const FrameState* S [[buffer(2)]],
    constant Params& P [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint kv_dim = P.n0;
    uint max_keep = P.n1 - 1u;
    uint total_k = S->hist_len + P.n2;
    uint keep = min(total_k, max_keep);
    if (gid >= keep * kv_dim) return;
    uint drop_n = total_k - keep;
    dst[gid] = kv[drop_n * kv_dim + gid];
}
#endif

// =========================================================================
// OP 20: Add row-broadcast bias (`x[t, c] += bias[c]`)
// bufs: [x(f32), bias(f32)], push: Params { n0=c, n1=t_len }
// =========================================================================
#if OP == 20
kernel void main0(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant Params& P [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = P.n0 * P.n1;
    if (gid >= total) return;
    x[gid] += bias[gid % P.n0];
}
#endif

// =========================================================================
// OP 21: Single-TG Exact Vocab Sampler (greedy or 1 <= top_k <= 64, vocab <= 2048)
// Lowest-index tie-break matching CPU `sample_logits`.
// bufs: [logits(f32), cfg(SampleCfg), rng_u(f32), codes_out(uint)]
// push: Params { n0=step_idx, n1=out_slot }
// grid: (1, 1, 1), tg: 256 (8 simdgroups)
// =========================================================================
#if OP == 21
struct SampleCfg {
    float inv_temp;
    uint top_k;
    float top_p;
    uint vocab;
    uint greedy;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void main0(
    device const float* logits [[buffer(0)]],
    device const SampleCfg* cfg [[buffer(1)]],
    device const float* rng_u [[buffer(2)]],
    device uint* codes_out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float s_val[2048];
    threadgroup float shm_v[8];
    threadgroup uint shm_i[8];
    threadgroup float c_val[64];
    threadgroup uint c_idx[64];

    uint V = min(cfg->vocab, 2048u);
    for (uint i = tid; i < V; i += 256u) {
        float v = logits[i];
        s_val[i] = isfinite(v) ? v : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint passes = (cfg->greedy != 0u) ? 1u : clamp(cfg->top_k, 1u, min(64u, V));
    for (uint p = 0u; p < passes; ++p) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint i = tid; i < V; i += 256u) {
            float v = s_val[i];
            if (v > bv || (v == bv && i < bi)) {
                bv = v;
                bi = i;
            }
        }
        float sg_max = simd_max(bv);
        uint sg_min_i = simd_min((bv == sg_max && bi != 0xFFFFFFFFu) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            shm_v[sgitg] = sg_max;
            shm_i[sgitg] = sg_min_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tv = -INFINITY;
            uint ti = 0xFFFFFFFFu;
            for (uint s = 0u; s < 8u; ++s) {
                float v = shm_v[s];
                uint ii = shm_i[s];
                if (ii != 0xFFFFFFFFu && (v > tv || (v == tv && ii < ti))) {
                    tv = v;
                    ti = ii;
                }
            }
            if (cfg->greedy != 0u) {
                codes_out[P.n1] = (ti == 0xFFFFFFFFu) ? 0u : ti;
            } else {
                c_val[p] = tv;
                c_idx[p] = ti;
                if (ti != 0xFFFFFFFFu) s_val[ti] = -INFINITY;
            }
        }
        if (p + 1u < passes) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (cfg->greedy != 0u || tid != 0u) return;

    uint valid = 0u;
    for (uint k = 0u; k < passes; ++k) {
        if (c_idx[k] == 0xFFFFFFFFu) break;
        valid = k + 1u;
    }
    if (valid == 0u) {
        codes_out[P.n1] = 0u;
        return;
    }
    float max_l = c_val[0];
    float inv_t = cfg->inv_temp;
    float w[64];
    float total = 0.0f;
    for (uint k = 0u; k < valid; ++k) {
        float wk = exp((c_val[k] - max_l) * inv_t);
        w[k] = wk;
        total += wk;
    }
    if (!(total > 0.0f && isfinite(total))) {
        codes_out[P.n1] = c_idx[0];
        return;
    }
    uint keep = valid;
    if (cfg->top_p > 0.0f && cfg->top_p < 1.0f) {
        float cum = 0.0f;
        keep = 0u;
        for (uint k = 0u; k < valid; ++k) {
            cum += w[k] / total;
            keep = k + 1u;
            if (cum >= cfg->top_p) break;
        }
        keep = max(keep, 1u);
    }
    float kept_total = 0.0f;
    for (uint k = 0u; k < keep; ++k) kept_total += w[k];
    float u = rng_u[P.n0] * kept_total;
    float acc = 0.0f;
    uint chosen = c_idx[keep - 1u];
    for (uint k = 0u; k < keep; ++k) {
        acc += w[k];
        if (u <= acc) {
            chosen = c_idx[k];
            break;
        }
    }
    codes_out[P.n1] = chosen;
}
#endif

// =========================================================================
// OP 22: Fused Residual Add + RMSNorm (`x += add; out = rmsnorm(x, w)`)
// bufs: [x(f32 in/out), add(f32), w(f32), out(f32)]
// push: Params { n0=dim, n1=seq_len, f0=eps }
// grid: (seq_len, 1, 1), tg: 128
// =========================================================================
#if OP == 22
kernel void main0(
    device float* x [[buffer(0)]],
    device const float* add [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    uint row = tgid;
    if (row >= P.n1) return;
    uint D = P.n0;
    device float* xr = x + row * D;
    device const float* ar = add + row * D;
    device float* orow = out + row * D;
    float sum_sq = 0.0f;
    for (uint i = tid; i < D; i += tg_size) {
        float v = xr[i] + ar[i];
        xr[i] = v;
        sum_sq += v * v;
    }
    threadgroup float shm[4];
    float sg = simd_sum(sum_sq);
    if ((tid & 31u) == 0u) shm[tid >> 5] = sg;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = shm[0] + shm[1] + shm[2] + shm[3];
    float inv = rsqrt(total / float(D) + P.f0);
    for (uint i = tid; i < D; i += tg_size) {
        orow[i] = xr[i] * inv * w[i];
    }
}
#endif

// =========================================================================
// OP 23: Batched FP32 GEMM + Bias + Optional SiLU (`text_fc1`/`text_fc2`)
// bufs: [x(f32 [M, in_dim]), w(f32 [out_dim, in_dim]), bias(f32 [out_dim]), out(f32 [M, out_dim])]
// push: Params { n0=in_dim, n1=out_dim, n2=m_rows, n3=apply_silu }
// grid: (ceil(out_dim/8), ceil(m_rows/4), 1), tg: 256 (8 simdgroups = 8 rows/TG, BT=4)
// =========================================================================
#if OP == 23
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant Params& P [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x * 8u + sgitg;
    uint in_dim = P.n0;
    uint out_dim = P.n1;
    uint m_rows = P.n2;
    if (row >= out_dim) return;
    uint m_base = tgid.y * 4u;
    if (m_base >= m_rows) return;
    uint bt = min(4u, m_rows - m_base);
    uint k4 = ((in_dim & 3u) == 0u) ? in_dim : 0u;

    device const float* wr = w + row * in_dim;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint k = lane * 4u; k < k4; k += 128u) {
        float4 wv = *reinterpret_cast<device const float4*>(wr + k);
        acc0 += dot(wv, *reinterpret_cast<device const float4*>(x + m_base * in_dim + k));
        if (bt > 1u) acc1 += dot(wv, *reinterpret_cast<device const float4*>(x + (m_base + 1u) * in_dim + k));
        if (bt > 2u) acc2 += dot(wv, *reinterpret_cast<device const float4*>(x + (m_base + 2u) * in_dim + k));
        if (bt > 3u) acc3 += dot(wv, *reinterpret_cast<device const float4*>(x + (m_base + 3u) * in_dim + k));
    }
    for (uint k = k4 + lane; k < in_dim; k += 32u) {
        float wv = wr[k];
        acc0 += wv * x[m_base * in_dim + k];
        if (bt > 1u) acc1 += wv * x[(m_base + 1u) * in_dim + k];
        if (bt > 2u) acc2 += wv * x[(m_base + 2u) * in_dim + k];
        if (bt > 3u) acc3 += wv * x[(m_base + 3u) * in_dim + k];
    }

    acc0 = simd_sum(acc0);
    if (bt > 1u) acc1 = simd_sum(acc1);
    if (bt > 2u) acc2 = simd_sum(acc2);
    if (bt > 3u) acc3 = simd_sum(acc3);
    if (lane == 0u) {
        float b = bias[row];
        float v0 = acc0 + b;
        if (P.n3 != 0u) v0 = silu_f(v0);
        out[m_base * out_dim + row] = v0;
        if (bt > 1u) {
            float v1 = acc1 + b;
            if (P.n3 != 0u) v1 = silu_f(v1);
            out[(m_base + 1u) * out_dim + row] = v1;
        }
        if (bt > 2u) {
            float v2 = acc2 + b;
            if (P.n3 != 0u) v2 = silu_f(v2);
            out[(m_base + 2u) * out_dim + row] = v2;
        }
        if (bt > 3u) {
            float v3 = acc3 + b;
            if (P.n3 != 0u) v3 = silu_f(v3);
            out[(m_base + 3u) * out_dim + row] = v3;
        }
    }
}
#endif

// =========================================================================
// OP 24: Fused Talker Next-Step Embedding Accumulation
// out[d] = tts_pad[d] + cp_in[c0_off + d] + sum_{i=0..n_res-1} cp_emb_packed[(i*cp_vocab + codes_out[i+1])*h + d]
// bufs: [tts_pad(f32 [h]), cp_in(f32 [2*h]), cp_emb_packed(f32), codes_out(uint), out(f32 [h])]
// push: Params { n0=h, n1=n_res, n2=cp_vocab, n3=c0_off }
// grid: (ceil(h/256), 1, 1), tg: 256
// =========================================================================
#if OP == 24
kernel void main0(
    device const float* tts_pad [[buffer(0)]],
    device const float* cp_in [[buffer(1)]],
    device const float* cp_emb_packed [[buffer(2)]],
    device const uint* codes_out [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant Params& P [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    uint h = P.n0;
    if (gid >= h) return;
    float acc = tts_pad[gid] + cp_in[P.n3 + gid];
    uint n_res = P.n1;
    uint cp_vocab = P.n2;
    for (uint i = 0u; i < n_res; ++i) {
        uint c = codes_out[i + 1u];
        acc += cp_emb_packed[(i * cp_vocab + c) * h + gid];
    }
    out[gid] = acc;
}
#endif
