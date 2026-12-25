// Engine-private Metal kernels for NVIDIA Dory 2.0 (`dory2_gpu.rs`).
//
// Selected at compile time via `#define OP <id>` (entry point `main0`).
//
// DeltaProduct layer, from the fused 6-way projection `gproj` (`v|k|q|z|a|b`)
// to the input of the output projection:
//   OP 1 conv       register-windowed causal depthwise conv1d + SiLU, updates tail
//   OP 2 prep       simdgroup-parallel L2-norm on key/query heads; exp(g), beta
//   OP 3 recur      register-resident 4-lane-per-col state recurrence over chunk
//   OP 4 gate_norm  simdgroup-parallel o * silu(z) grouped RMSNorm * ssm_norm
//
// Norms and loop seam (`D2Push`):
//   OP 5  rmsnorm     simd_sum RMSNorm + optional conditioning, writes f32 and/or half
//   OP 10 seam_entry  simd_sum loop entry norm, conditioning and input mixing
//   OP 11 seam_exit   state update and exit gate
//
// Fused BF16 matrix kernels (`MmPush`, 1..6 weight matrices + fused epilogues):
//   OP 12 gemv        M=1 K-tiled 8 KiB sh_x BF16 GEMV (portable bitwise BF16)
//   OP 13 gemm        M>1 Metal 4 MPP matmul2d (Metal 3 simdgroup_float8x8 fallback)

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_D2_MPP 1
#else
#define HAS_D2_MPP 0
#endif
using namespace metal;

constant float D2_F16_MAX = 65504.0f;

inline half d2_clamp_h(float x) {
    return half(clamp(x, -D2_F16_MAX, D2_F16_MAX));
}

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
    uint proj_stride;
    uint write_f16;
};

#if OP == 1
// ============================================================================
// OP 1: conv. One thread per channel; sliding window kept in registers for kw=4.
// bufs: [0] gproj (n x proj_stride, first conv_dim cols are v|k|q),
//       [1] conv_w ([channel][tap]), [2] tail ((kernel-1) x conv_dim),
//       [3] out (n x conv_dim)
// ============================================================================
kernel void main0(
    device const float* gproj [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* tail [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant GdpFrame& f [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint c = gid;
    if (c >= f.conv_dim || f.num_tokens == 0) return;
    uint cd = f.conv_dim;
    uint ps = f.proj_stride;
    device const float* w = conv_w + ulong(c) * f.conv_kernel;
    if (f.conv_kernel == 4u) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float h0 = tail[0ul * cd + c];
        float h1 = tail[1ul * cd + c];
        float h2 = tail[2ul * cd + c];
        for (uint t = 0; t < f.num_tokens; ++t) {
            float x = gproj[ulong(t) * ps + c];
            float acc = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out[ulong(t) * cd + c] = d2_silu(acc);
            h0 = h1; h1 = h2; h2 = x;
        }
        tail[0ul * cd + c] = h0;
        tail[1ul * cd + c] = h1;
        tail[2ul * cd + c] = h2;
    } else {
        uint hist = f.conv_kernel - 1u;
        #define D2_SEQ(p) (((p) < hist) ? tail[ulong(p) * cd + c] : gproj[ulong((p) - hist) * ps + c])
        for (uint t = 0; t < f.num_tokens; ++t) {
            float acc = w[hist] * D2_SEQ(t + hist);
            for (uint i = 0; i < hist; ++i) acc += w[i] * D2_SEQ(t + i);
            out[ulong(t) * cd + c] = d2_silu(acc);
        }
        for (uint j = 0; j < hist; ++j) {
            float x = D2_SEQ(f.num_tokens + j);
            tail[ulong(j) * cd + c] = x;
        }
        #undef D2_SEQ
    }
}

#elif OP == 2
// ============================================================================
// OP 2: prep. Grid: (ceil((m+1)*key_heads / 4) + 1, num_tokens, 1), LOCAL = 128.
//   - tgid.x < head_wgs: 4 simdgroups each L2-normalise one key/query head coalesced.
//   - tgid.x == head_wgs: 128 threads compute decay and beta for token t.
// bufs: [0] conv (n x conv_dim), [1] gproj (n x proj_stride),
//       [2] ssm_a (val_heads), [3] dt_bias (val_heads),
//       [4] decay (n x val_heads), [5] beta (n x m*val_heads)
// ============================================================================
kernel void main0(
    device float* conv [[buffer(0)]],
    device const float* gproj [[buffer(1)]],
    device const float* ssm_a [[buffer(2)]],
    device const float* dt_bias [[buffer(3)]],
    device float* decay [[buffer(4)]],
    device float* beta [[buffer(5)]],
    constant GdpFrame& f [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid.y;
    if (t >= f.num_tokens) return;
    uint m = f.householder, hv = f.val_heads;
    uint vd = hv * f.val_dim;
    uint heads_per_tok = (m + 1u) * f.key_heads;
    uint head_wgs = (heads_per_tok + 3u) >> 2u;
    if (tgid.x < head_wgs) {
        uint head = tgid.x * 4u + sg;
        if (head >= heads_per_tok) return;
        device float* x = conv + ulong(t) * f.conv_dim + ulong(m) * vd + ulong(head) * f.key_dim;
        float ss = 0.0f;
        for (uint i = lane; i < f.key_dim; i += 32u) {
            float v = x[i];
            ss += v * v;
        }
        ss = simd_sum(ss);
        float r = rsqrt(ss + f.l2_eps);
        for (uint i = lane; i < f.key_dim; i += 32u) x[i] *= r;
    } else {
        device const float* ab = gproj + ulong(t) * f.proj_stride + f.conv_dim + vd;
        device float* dec_t = decay + ulong(t) * hv;
        device float* bet_t = beta + ulong(t) * m * hv;
        for (uint h = tid; h < hv; h += 128u) {
            dec_t[h] = exp(ssm_a[h] * d2_softplus(ab[h] + dt_bias[h]));
        }
        uint nb = m * hv;
        for (uint j = tid; j < nb; j += 128u) {
            bet_t[j] = d2_sigmoid(ab[hv + j]);
        }
    }
}

#elif OP == 3
// ============================================================================
// OP 3: recur. LOCAL = 128.
// Fast path (dk == 64, m == 3, dv % 32 == 0): one 128-thread WG owns 32 value
// columns of a single value head h (4 lanes per column, 4 float4s = 16 floats
// per lane held in registers across the entire chunk, 1 KiB shared k_0..2 & q).
// Fallback: one thread per (h, c) row, holding s[0..dk] in registers when dk <= 64.
// bufs: [0] conv, [1] decay, [2] beta, [3] state, [4] o
// ============================================================================
kernel void main0(
    device const float* conv [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* o [[buffer(4)]],
    constant GdpFrame& f [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint gid [[thread_position_in_grid]]
) {
    uint hv = f.val_heads, dv = f.val_dim, dk = f.key_dim, m = f.householder;
    uint kd = f.key_heads * dk;
    uint vd = hv * dv;
    float scale = rsqrt(float(dk));

    if (dk == 64u && m == 3u && (dv & 31u) == 0u) {
        threadgroup float4 sm_kq[64];
        threadgroup float  sm_v[96];
        threadgroup float  sm_gb[4];

        uint pair = tid >> 1u;   // 0..31 (one value column per 2-lane pair)
        uint sub2 = tid & 1u;    // 0..1  (32 key dims = 8 float4s per lane)
        uint col_base = tgid * 32u;
        uint row_id = col_base + pair;
        if (col_base >= vd) return;
        uint h = row_id / dv;
        uint kh = h / (hv / f.key_heads);

        device float4* s4 = reinterpret_cast<device float4*>(state + ulong(row_id) * 64u);
        float4 s0 = s4[sub2 + 0u],  s1 = s4[sub2 + 2u],  s2 = s4[sub2 + 4u],  s3 = s4[sub2 + 6u];
        float4 s4v = s4[sub2 + 8u], s5 = s4[sub2 + 10u], s6 = s4[sub2 + 12u], s7 = s4[sub2 + 14u];

        for (uint t = 0; t < f.num_tokens; ++t) {
            device const float* x = conv + ulong(t) * f.conv_dim;
            // All 64 threads load sm_kq[0..63] coalesced, then load sm_v[0..95] + sm_gb[0..3].
            uint which = tid >> 4u;
            uint idx4  = tid & 15u;
            sm_kq[tid] = reinterpret_cast<device const float4*>(x + 3u * vd + which * kd + kh * 64u)[idx4];
            sm_v[tid]  = x[(tid >> 5u) * vd + col_base + (tid & 31u)];
            if (tid < 32u) {
                sm_v[64u + tid] = x[2u * vd + col_base + tid];
            } else if (tid == 32u) {
                sm_gb[0] = decay[ulong(t) * hv + h];
                ulong bb = ulong(t) * 3u * hv + h;
                sm_gb[1] = beta[bb];
                sm_gb[2] = beta[bb + hv];
                sm_gb[3] = beta[bb + 2u * hv];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float g = sm_gb[0];
            s0 *= g; s1 *= g; s2 *= g; s3 *= g;
            s4v *= g; s5 *= g; s6 *= g; s7 *= g;

            #pragma unroll
            for (uint j = 0; j < 3u; ++j) {
                uint jb = j * 16u + sub2;
                float4 k0 = sm_kq[jb + 0u],  k1 = sm_kq[jb + 2u],  k2 = sm_kq[jb + 4u],  k3 = sm_kq[jb + 6u];
                float4 k4 = sm_kq[jb + 8u],  k5 = sm_kq[jb + 10u], k6 = sm_kq[jb + 12u], k7 = sm_kq[jb + 14u];
                float u = (dot(s0, k0) + dot(s1, k1) + dot(s2, k2) + dot(s3, k3))
                        + (dot(s4v, k4) + dot(s5, k5) + dot(s6, k6) + dot(s7, k7));
                u += simd_shuffle_xor(u, 1u);
                float delta = (sm_v[j * 32u + pair] - u) * sm_gb[1u + j];
                s0 = fma(k0, delta, s0);   s1 = fma(k1, delta, s1);   s2 = fma(k2, delta, s2);   s3 = fma(k3, delta, s3);
                s4v = fma(k4, delta, s4v); s5 = fma(k5, delta, s5);   s6 = fma(k6, delta, s6);   s7 = fma(k7, delta, s7);
            }

            uint qb = 48u + sub2;
            float4 q0 = sm_kq[qb + 0u],  q1 = sm_kq[qb + 2u],  q2 = sm_kq[qb + 4u],  q3 = sm_kq[qb + 6u];
            float4 q4 = sm_kq[qb + 8u],  q5 = sm_kq[qb + 10u], q6 = sm_kq[qb + 12u], q7 = sm_kq[qb + 14u];
            float acc = (dot(s0, q0) + dot(s1, q1) + dot(s2, q2) + dot(s3, q3))
                      + (dot(s4v, q4) + dot(s5, q5) + dot(s6, q6) + dot(s7, q7));
            acc += simd_shuffle_xor(acc, 1u);
            if (sub2 == 0u) {
                o[ulong(t) * vd + row_id] = acc * scale;
            }
            if (t + 1u < f.num_tokens) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        s4[sub2 + 0u] = s0;  s4[sub2 + 2u] = s1;   s4[sub2 + 4u] = s2;   s4[sub2 + 6u] = s3;
        s4[sub2 + 8u] = s4v; s4[sub2 + 10u] = s5;  s4[sub2 + 12u] = s6;  s4[sub2 + 14u] = s7;
        return;
    }

    if (gid >= vd) return;
    uint h = gid / dv;
    uint c = gid % dv;
    uint kh = h / (hv / f.key_heads);
    device float* sg = state + ulong(gid) * dk;
    if (dk <= 64u) {
        float s_loc[64];
        for (uint i = 0; i < dk; ++i) s_loc[i] = sg[i];
        for (uint t = 0; t < f.num_tokens; ++t) {
            device const float* x = conv + ulong(t) * f.conv_dim;
            float g = decay[ulong(t) * hv + h];
            for (uint i = 0; i < dk; ++i) s_loc[i] *= g;
            for (uint j = 0; j < m; ++j) {
                device const float* kj = x + m * vd + j * kd + kh * dk;
                float u = 0.0f;
                for (uint i = 0; i < dk; ++i) u += s_loc[i] * kj[i];
                float vj = x[j * vd + h * dv + c];
                float delta = (vj - u) * beta[ulong(t) * m * hv + j * hv + h];
                for (uint i = 0; i < dk; ++i) s_loc[i] += kj[i] * delta;
            }
            device const float* qh = x + m * vd + m * kd + kh * dk;
            float acc = 0.0f;
            for (uint i = 0; i < dk; ++i) acc += s_loc[i] * qh[i];
            o[ulong(t) * vd + h * dv + c] = acc * scale;
        }
        for (uint i = 0; i < dk; ++i) sg[i] = s_loc[i];
    } else {
        for (uint t = 0; t < f.num_tokens; ++t) {
            device const float* x = conv + ulong(t) * f.conv_dim;
            float g = decay[ulong(t) * hv + h];
            for (uint i = 0; i < dk; ++i) sg[i] *= g;
            for (uint j = 0; j < m; ++j) {
                device const float* kj = x + m * vd + j * kd + kh * dk;
                float u = 0.0f;
                for (uint i = 0; i < dk; ++i) u += sg[i] * kj[i];
                float vj = x[j * vd + h * dv + c];
                float delta = (vj - u) * beta[ulong(t) * m * hv + j * hv + h];
                for (uint i = 0; i < dk; ++i) sg[i] += kj[i] * delta;
            }
            device const float* qh = x + m * vd + m * kd + kh * dk;
            float acc = 0.0f;
            for (uint i = 0; i < dk; ++i) acc += sg[i] * qh[i];
            o[ulong(t) * vd + h * dv + c] = acc * scale;
        }
    }
}

#elif OP == 4
// ============================================================================
// OP 4: gate_norm. Grid: (ceil(key_heads / 8), num_tokens, 1), LOCAL = 256.
// One simdgroup (32 lanes) per (token, group); single register pass for gsz <= 512.
// Writes f32 to `out` when `f.write_f16 == 0`, else clamped half to `out`.
// bufs: [0] o (n x vd), [1] gproj (n x proj_stride, z starts at conv_dim),
//       [2] norm_w (vd), [3] out (n x vd f32 or half)
// ============================================================================
kernel void main0(
    device const float* o [[buffer(0)]],
    device const float* gproj [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device void* out [[buffer(3)]],
    constant GdpFrame& f [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint t = tgid.y;
    uint grp = tgid.x * 8u + sg;
    if (t >= f.num_tokens || grp >= f.key_heads) return;
    uint vd = f.val_heads * f.val_dim;
    uint gsz = vd / f.key_heads;
    ulong g_off = ulong(grp) * gsz;
    device const float* o_row = o + ulong(t) * vd + g_off;
    device const float* z_row = gproj + ulong(t) * f.proj_stride + f.conv_dim + g_off;
    device const float* nw = norm_w + g_off;
    ulong out_base = ulong(t) * vd + g_off;

    if (gsz <= 512u) {
        float y_reg[16];
        float ss = 0.0f;
        for (uint k = 0, i = lane; i < gsz; i += 32u, ++k) {
            float y = o_row[i] * d2_silu(z_row[i]);
            y_reg[k] = y;
            ss += y * y;
        }
        float r = rsqrt(simd_sum(ss) / float(gsz) + f.rms_eps);
        if (f.write_f16 != 0u) {
            device half* oh = static_cast<device half*>(out) + out_base;
            for (uint k = 0, i = lane; i < gsz; i += 32u, ++k) {
                oh[i] = d2_clamp_h(y_reg[k] * r * nw[i]);
            }
        } else {
            device float* of = static_cast<device float*>(out) + out_base;
            for (uint k = 0, i = lane; i < gsz; i += 32u, ++k) {
                of[i] = y_reg[k] * r * nw[i];
            }
        }
    } else {
        float ss = 0.0f;
        for (uint i = lane; i < gsz; i += 32u) {
            float y = o_row[i] * d2_silu(z_row[i]);
            ss += y * y;
        }
        float r = rsqrt(simd_sum(ss) / float(gsz) + f.rms_eps);
        if (f.write_f16 != 0u) {
            device half* oh = static_cast<device half*>(out) + out_base;
            for (uint i = lane; i < gsz; i += 32u) {
                float y = o_row[i] * d2_silu(z_row[i]);
                oh[i] = d2_clamp_h(y * r * nw[i]);
            }
        } else {
            device float* of = static_cast<device float*>(out) + out_base;
            for (uint i = lane; i < gsz; i += 32u) {
                float y = o_row[i] * d2_silu(z_row[i]);
                of[i] = y * r * nw[i];
            }
        }
    }
}

#elif OP == 5 || OP == 10 || OP == 11
// ============================================================================
// Norms and loop seam (OP 5, 10, 11). LOCAL = 256 (8 simdgroups).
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

inline float d2_simd_rscale(float ss, uint d, float eps, threadgroup float* sm, uint sg, uint lane, uint nsg) {
    ss = simd_sum(ss);
    if (lane == 0u) sm[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        total = (lane < nsg) ? sm[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) sm[0] = rsqrt(total / float(d) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sm[0];
}

#if OP == 5
// OP 5 rmsnorm:
//   - Decode (!D2_CLAMP): writes f32 `y32`.
//   - Prefill (D2_CLAMP): writes clamped half `y16`, plus f32 `y32` when D2_COND
//     (so `adapter_up` can add in f32 before clamping `y16`, matching `Dory2Cpu`).
// bufs: [0] x, [1] w (d), [2] tab, [3] y32, [4] y16. Grid: n threadgroups.
kernel void main0(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* tab [[buffer(2)]],
    device float* y32 [[buffer(3)]],
    device half* y16 [[buffer(4)]],
    constant D2Push& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[32];
    if (t >= p.n) return;
    device const float* xr = x + ulong(p.row0 + t) * p.d;
    float ss = 0.0f;
    for (uint i = lid; i < p.d; i += tpg) {
        float v = xr[i];
        ss += v * v;
    }
    float r = d2_simd_rscale(ss, p.d, p.eps, sm, sg, lane, tpg >> 5u);
    bool cond = (p.flags & D2_COND) != 0u;
    bool pf   = (p.flags & D2_CLAMP) != 0u;
    ulong ob = ulong(t) * p.d;
    if (pf) {
        for (uint i = lid; i < p.d; i += tpg) {
            float v = xr[i] * r * w[i];
            if (cond) {
                v = v * (1.0f + tab[p.off0 + i]) + tab[p.off1 + i];
                y32[ob + i] = v;
            }
            y16[ob + i] = d2_clamp_h(v);
        }
    } else {
        for (uint i = lid; i < p.d; i += tpg) {
            float v = xr[i] * r * w[i];
            if (cond) v = v * (1.0f + tab[p.off0 + i]) + tab[p.off1 + i];
            y32[ob + i] = v;
        }
    }
}

#elif OP == 10
// OP 10 seam_entry:
//   x_loop = s + h_in;  writes `xl` (f32 in decode, clamped half in prefill D2_CLAMP)
//   cur = x_loop (loop 0) or rmsnorm(x_loop)*w*(1+gamma)+beta (+ h_in*mix) (loop > 0)
// bufs: [0] s, [1] h_in, [2] w, [3] tab, [4] cur (f32), [5] xl (f32 or half).
kernel void main0(
    device const float* s [[buffer(0)]],
    device const float* h_in [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* tab [[buffer(3)]],
    device float* cur [[buffer(4)]],
    device void* xl [[buffer(5)]],
    constant D2Push& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float sm[32];
    if (t >= p.n) return;
    ulong base = ulong(t) * p.d;
    bool cond = (p.flags & D2_COND) != 0u;
    bool mix  = (p.flags & D2_MIX) != 0u;
    bool pf   = (p.flags & D2_CLAMP) != 0u;
    float r = 0.0f;
    if (cond) {
        float ss = 0.0f;
        for (uint i = lid; i < p.d; i += tpg) {
            float xv = s[base + i] + h_in[base + i];
            ss += xv * xv;
        }
        r = d2_simd_rscale(ss, p.d, p.eps, sm, sg, lane, tpg >> 5u);
    }
    device float* xl32 = static_cast<device float*>(xl);
    device half*  xl16 = static_cast<device half*>(xl);
    for (uint i = lid; i < p.d; i += tpg) {
        float hi = h_in[base + i];
        float xv = s[base + i] + hi;
        if (cond) {
            float v = xv * r * w[i] * (1.0f + tab[p.off0 + i]) + tab[p.off1 + i];
            if (mix) v += hi * tab[p.off2 + i];
            cur[base + i] = v;
        } else {
            cur[base + i] = xv;
        }
        if (pf) xl16[base + i] = d2_clamp_h(xv);
        else    xl32[base + i] = xv;
    }
}

#elif OP == 11
// OP 11 seam_exit: per element of loop state s.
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

#elif OP == 12 || OP == 13
// ============================================================================
// Multi-matrix BF16 GEMV (OP 12, M=1) and Prefill GEMM (OP 13, M>1) with
// fused epilogues (eliminating separate scale, add, relu2, residual, QKV/GDP dispatches).
// ============================================================================
struct MmPush {
    uint n;
    uint k;
    uint total_rows;
    uint mode;
    uint tab_off;
    uint flags;
    uint r0;
    uint r1;
    uint r2;
    uint r3;
    uint r4;
    uint tok0;
};

constant uint MM_PLAIN_F32  = 0u;
constant uint MM_SCALE_OUT  = 2u;
constant uint MM_ADD_TO_Y   = 3u;
constant uint MM_RELU2_OUT  = 4u;
constant uint MM_RESID_ADD  = 5u;
constant uint MM_SPLIT3_F32 = 6u;

inline device const uint4* d2_pick_w_row(
    uint row,
    uint k8,
    constant MmPush& pc,
    device const uint4* w0,
    device const uint4* w1,
    device const uint4* w2,
    device const uint4* w3,
    device const uint4* w4,
    device const uint4* w5
) {
    if (row < pc.r0) return w0 + ulong(row) * k8;
    if (row < pc.r1) return w1 + ulong(row - pc.r0) * k8;
    if (row < pc.r2) return w2 + ulong(row - pc.r1) * k8;
    if (row < pc.r3) return w3 + ulong(row - pc.r2) * k8;
    if (row < pc.r4) return w4 + ulong(row - pc.r3) * k8;
    return w5 + ulong(row - pc.r4) * k8;
}

inline void d2_unpack_bf16x8_f32(uint4 u, thread float4& w0, thread float4& w1) {
    w0 = float4(
        as_type<float>((u.x & 0xFFFFu) << 16u), as_type<float>(u.x & 0xFFFF0000u),
        as_type<float>((u.y & 0xFFFFu) << 16u), as_type<float>(u.y & 0xFFFF0000u)
    );
    w1 = float4(
        as_type<float>((u.z & 0xFFFFu) << 16u), as_type<float>(u.z & 0xFFFF0000u),
        as_type<float>((u.w & 0xFFFFu) << 16u), as_type<float>(u.w & 0xFFFF0000u)
    );
}

inline void d2_epilogue(
    uint tok,
    uint row,
    float val,
    bool is_pf,
    constant MmPush& pc,
    device const float* tab,
    device void* out0,
    device void* out1,
    device void* out2
) {
    ulong idx = ulong(tok) * pc.total_rows + row;
    if (pc.mode == MM_PLAIN_F32) {
        static_cast<device float*>(out0)[idx] = val;
    } else if (pc.mode == MM_SCALE_OUT) {
        float v = val * tab[pc.tab_off + row];
        if (is_pf) static_cast<device half*>(out0)[idx] = d2_clamp_h(v);
        else       static_cast<device float*>(out0)[idx] = v;
    } else if (pc.mode == MM_ADD_TO_Y) {
        device float* y32 = static_cast<device float*>(out0);
        float sum = y32[idx] + val;
        if (is_pf) static_cast<device half*>(out1)[idx] = d2_clamp_h(sum);
        else       y32[idx] = sum;
    } else if (pc.mode == MM_RELU2_OUT) {
        float r = max(val, 0.0f);
        float v = r * r;
        if (is_pf) static_cast<device half*>(out0)[idx] = d2_clamp_h(v);
        else       static_cast<device float*>(out0)[idx] = v;
    } else if (pc.mode == MM_RESID_ADD) {
        float g = (pc.flags & 1u) ? (1.0f + tab[pc.tab_off + row]) : 1.0f;
        static_cast<device float*>(out0)[idx] += val * g;
    } else if (pc.mode == MM_SPLIT3_F32) {
        if (row < pc.r0) {
            static_cast<device float*>(out0)[ulong(tok) * pc.r0 + row] = val;
        } else if (row < pc.r1) {
            uint d1 = pc.r1 - pc.r0;
            static_cast<device float*>(out1)[ulong(tok) * d1 + (row - pc.r0)] = val;
        } else {
            uint d2 = pc.total_rows - pc.r1;
            static_cast<device float*>(out2)[ulong(tok) * d2 + (row - pc.r1)] = val;
        }
    }
}

#if OP == 12
#ifndef GEMV_NR
#define GEMV_NR 2u
#endif
kernel void main0(
    device const uint4* w0 [[buffer(0)]],
    device const uint4* w1 [[buffer(1)]],
    device const uint4* w2 [[buffer(2)]],
    device const uint4* w3 [[buffer(3)]],
    device const uint4* w4 [[buffer(4)]],
    device const uint4* w5 [[buffer(5)]],
    device const float4* x4 [[buffer(6)]],
    device const float* tab [[buffer(7)]],
    device void* out0 [[buffer(8)]],
    device void* out1 [[buffer(9)]],
    device void* out2 [[buffer(10)]],
    constant MmPush& pc [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sh_x[768]; // 12 KiB K-tile cache (3072 floats -> single pass for n_embd=3072!)
    uint nsg = tpg >> 5u;
    uint row0 = (tgid * nsg + sg) * GEMV_NR;
    uint k4 = pc.k >> 2u;
    uint k8 = pc.k >> 3u;

    device const uint4* wr[GEMV_NR];
    float acc[GEMV_NR];
    #pragma unroll
    for (uint r = 0; r < GEMV_NR; ++r) {
        acc[r] = 0.0f;
        uint row = row0 + r;
        wr[r] = (row < pc.total_rows) ? d2_pick_w_row(row, k8, pc, w0, w1, w2, w3, w4, w5) : nullptr;
    }

    for (uint k0 = 0u; k0 < k4; k0 += 768u) {
        uint tile_k4 = min(768u, k4 - k0);
        for (uint idx = tid; idx < tile_k4; idx += tpg) {
            sh_x[idx] = x4[k0 + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pairs = tile_k4 >> 1u;
        uint kb8 = k0 >> 1u;
        for (uint p = lane; p < pairs; p += 32u) {
            float4 xv0 = sh_x[p * 2u];
            float4 xv1 = sh_x[p * 2u + 1u];
            #pragma unroll
            for (uint r = 0; r < GEMV_NR; ++r) {
                if (wr[r] != nullptr) {
                    float4 wv0, wv1;
                    d2_unpack_bf16x8_f32(wr[r][kb8 + p], wv0, wv1);
                    acc[r] += dot(wv0, xv0) + dot(wv1, xv1);
                }
            }
        }
        if (k0 + 768u < k4) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint r = 0; r < GEMV_NR; ++r) {
        float s = simd_sum(acc[r]);
        uint row = row0 + r;
        if (lane == 0u && row < pc.total_rows) {
            d2_epilogue(0u, row, s, false, pc, tab, out0, out1, out2);
        }
    }
}

#elif OP == 13
#ifndef SPEC_BN
#define SPEC_BN 64u
#endif
inline void d2_unpack_bf16x8_h(uint4 u, threadgroup half* d) {
    half2 h0 = half2(float2(as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u)));
    half2 h1 = half2(float2(as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u)));
    half2 h2 = half2(float2(as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u)));
    half2 h3 = half2(float2(as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u)));
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(d);
    d4[0] = half4(h0, h1);
    d4[1] = half4(h2, h3);
}

kernel void main0(
    device const uint4* w0 [[buffer(0)]],
    device const uint4* w1 [[buffer(1)]],
    device const uint4* w2 [[buffer(2)]],
    device const uint4* w3 [[buffer(3)]],
    device const uint4* w4 [[buffer(4)]],
    device const uint4* w5 [[buffer(5)]],
    device half* x [[buffer(6)]],
    device const float* tab [[buffer(7)]],
    device void* out0 [[buffer(8)]],
    device void* out1 [[buffer(9)]],
    device void* out2 [[buffer(10)]],
    constant MmPush& pc [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = SPEC_BN, BK = 32u, STRIDE = 36u;
    // Schedule all token tiles (`tgid.x`) for a 64-row weight slice (`tgid.y`, 384 KiB) together in SLC!
    uint n_base = pc.tok0 + tgid.x * BN;
    uint r_base = tgid.y * BM;
    if (r_base >= pc.total_rows || n_base >= pc.n) return;

    uint k8 = pc.k >> 3u;
    uint r_a = tid >> 2u;        // 0..31
    uint r_b = r_a + 32u;        // 32..63
    uint c8  = tid & 3u;         // 0..3 (8 cols each -> 32 cols)
    uint rm_a = r_base + r_a;
    uint rm_b = r_base + r_b;
    device const uint4* wa_ptr = (rm_a < pc.total_rows) ? d2_pick_w_row(rm_a, k8, pc, w0, w1, w2, w3, w4, w5) : nullptr;
    device const uint4* wb_ptr = (rm_b < pc.total_rows) ? d2_pick_w_row(rm_b, k8, pc, w0, w1, w2, w3, w4, w5) : nullptr;

#if HAS_D2_MPP
    (void)sg; (void)lane;
    threadgroup half sh_w[2][BM * STRIDE];
    int valid_n = int(min(BN, pc.n - n_base));
    device half* x_ptr = x + ulong(n_base) * pc.k;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_w[0], dextents<int32_t, 2>(int(BK), int(BM)), array<int32_t, 2>{1, int(STRIDE)}
    );
    auto tB0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.k)}
    );
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    auto store_sh = [&](uint buf_idx, uint4 ua, uint4 ub, bool ok_k) {
        threadgroup half* da = sh_w[buf_idx] + r_a * STRIDE + c8 * 8u;
        threadgroup half* db = sh_w[buf_idx] + r_b * STRIDE + c8 * 8u;
        if (wa_ptr != nullptr && ok_k) d2_unpack_bf16x8_h(ua, da);
        else { for (uint z = 0; z < 8u; ++z) da[z] = 0.0h; }
        if (wb_ptr != nullptr && ok_k) d2_unpack_bf16x8_h(ub, db);
        else { for (uint z = 0; z < 8u; ++z) db[z] = 0.0h; }
    };

    bool ok0 = (c8 * 8u < pc.k);
    uint4 u0a = (wa_ptr != nullptr && ok0) ? wa_ptr[c8] : uint4(0u);
    uint4 u0b = (wb_ptr != nullptr && ok0) ? wb_ptr[c8] : uint4(0u);
    store_sh(0u, u0a, u0b, ok0);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, step = 0u; k0 < pc.k; k0 += BK, ++step) {
        uint cur = step & 1u;
        uint nxt = cur ^ 1u;
        uint k_next = k0 + BK;
        bool has_next = (k_next < pc.k);
        bool ok_nxt = (k_next + c8 * 8u < pc.k);
        uint4 pfa = uint4(0u), pfb = uint4(0u);
        if (has_next && ok_nxt) {
            uint kb8 = k_next >> 3u;
            if (wa_ptr != nullptr) pfa = wa_ptr[kb8 + c8];
            if (wb_ptr != nullptr) pfb = wb_ptr[kb8 + c8];
        }

        int valid_k = int(min(BK, pc.k - k0));
        auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_w[cur], dextents<int32_t, 2>(int(BK), int(BM)), array<int32_t, 2>{1, int(STRIDE)}
        );
        auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            x_ptr + k0, dextents<int32_t, 2>(valid_k, valid_n), array<int32_t, 2>{1, int(pc.k)}
        );
        op.run(tA, tB, cT);

        if (has_next) {
            store_sh(nxt, pfa, pfb, ok_nxt);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            uint tok = n_base + uint(coords[0]);
            uint row = r_base + uint(coords[1]);
            if (row < pc.total_rows && tok < pc.n) {
                d2_epilogue(tok, row, cT[i], true, pc, tab, out0, out1, out2);
            }
        }
    }
#else
    constexpr uint SG_M = (BN == 16u) ? 4u : 2u;
    constexpr uint SG_N = 4u / SG_M;
    constexpr uint SUB_M = BM / SG_M;
    constexpr uint SUB_N = BN / SG_N;
    constexpr uint RM8 = SUB_M >> 3u;
    constexpr uint CN8 = SUB_N >> 3u;

    threadgroup half sh_a[BM * STRIDE];
    threadgroup half sh_b[BN * STRIDE];
    uint m_off = (sg % SG_M) * SUB_M;
    uint n_off = (sg / SG_M) * SUB_N;

    simdgroup_float8x8 acc[RM8][CN8];
    #pragma unroll
    for (uint r = 0; r < RM8; ++r)
        #pragma unroll
        for (uint c = 0; c < CN8; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < pc.k; k0 += BK) {
        uint kb8 = k0 >> 3u;
        bool ok_k = (k0 + c8 * 8u < pc.k);
        threadgroup half* da = sh_a + r_a * STRIDE + c8 * 8u;
        threadgroup half* db = sh_a + r_b * STRIDE + c8 * 8u;
        if (wa_ptr != nullptr && ok_k) d2_unpack_bf16x8_h(wa_ptr[kb8 + c8], da);
        else { for (uint z = 0; z < 8u; ++z) da[z] = 0.0h; }
        if (wb_ptr != nullptr && ok_k) d2_unpack_bf16x8_h(wb_ptr[kb8 + c8], db);
        else { for (uint z = 0; z < 8u; ++z) db[z] = 0.0h; }

        for (uint idx = tid; idx < BN * 4u; idx += 128u) {
            uint tn = idx >> 2u;
            uint xc8 = idx & 3u;
            threadgroup half* dx = sh_b + tn * STRIDE + xc8 * 8u;
            uint tok = n_base + tn;
            if (tok < pc.n && (k0 + xc8 * 8u) < pc.k) {
                device const half* src = x + ulong(tok) * pc.k + k0 + xc8 * 8u;
                for (uint z = 0; z < 8u; ++z) dx[z] = (k0 + xc8 * 8u + z < pc.k) ? src[z] : 0.0h;
            } else {
                for (uint z = 0; z < 8u; ++z) dx[z] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[RM8];
            #pragma unroll
            for (uint r = 0; r < RM8; ++r)
                simdgroup_load(ma[r], sh_a + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < CN8; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_b + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < RM8; ++r)
                    simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_a) + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_r2  = (lane & 3u) * 2u;
    for (uint c = 0; c < CN8; ++c) {
        uint tok = n_base + n_off + c * 8u + sub_col;
        for (uint r = 0; r < RM8; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < pc.n) {
                uint row0 = r_base + m_off + r * 8u + sub_r2;
                if (row0 < pc.total_rows)
                    d2_epilogue(tok, row0, sg_stg[sub_col * 8u + sub_r2], true, pc, tab, out0, out1, out2);
                if (row0 + 1u < pc.total_rows)
                    d2_epilogue(tok, row0 + 1u, sg_stg[sub_col * 8u + sub_r2 + 1u], true, pc, tab, out0, out1, out2);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
#endif

#else
#error "dory2.metal: unknown OP"
#endif
