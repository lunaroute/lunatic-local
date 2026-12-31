// Engine-private Metal kernels for NVIDIA Dory 2.0 (`dory2_gpu.rs`).
//
// Selected at compile time via `#define OP <id>` (entry point `main0`).
//
// DeltaProduct layer, from the fused 6-way projection `gproj` (`v|k|q|z|a|b`)
// to the input of the output projection:
//   OP 1 conv         register-windowed causal depthwise conv1d + SiLU, updates tail
//   OP 2 prep         simdgroup-parallel L2-norm on key/query heads; exp(g), beta
//   OP 3 recur        register-resident 2-lane-per-col state recurrence over chunk
//   OP 4 gate_norm    simdgroup-parallel o * silu(z) grouped RMSNorm * ssm_norm
//
// Norms and loop seam (`D2Push`):
//   OP 5  rmsnorm     simd_sum RMSNorm + optional conditioning, writes f32 and/or half
//   OP 10 seam_entry  simd_sum loop entry norm, conditioning and input mixing
//   OP 11 seam_exit   state update and exit gate
//
// Fused multi-matrix, ReLU²-sparse & M5 NAX kernels (`MmPush`, `WFMT` 0=BF16, 1=Q8_0, 2=Q4_1):
//   OP 12 gemv        M=1 K-tiled 12 KiB sh_x GEMV with fused epilogues
//   OP 13 gemm        M>1 Metal 4 MPP matmul2d (direct zero-staging `device bfloat x device half`
//                     for BF16, double-buffered `sh_w` for Q8_0/Q4_1; Metal 3 simdgroup fallback)
//   OP 14 compact_nz  Deterministic warp-prefix compaction of non-zero ReLU² activations
//   OP 15 sparse_down Column-sparse M=1 ffn_down GEMV + gated residual over active ReLU² neurons
//   OP 16 quant_q8    Per-32-block `half -> int8_t + float scale` activation quantizer for M5 NAX W8A8
//   OP 17 gemm_w8a8   M5 NAX `int8_t x int8_t -> int32_t` block-32 W8A8 hardware prefill GEMM

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if !defined(DISABLE_D2_MPP) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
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
    uint tok_off;
    uint readonly_state;
};

#if OP == 1
kernel void main0(
    device const float* gproj [[buffer(0)]],
    device const float* conv_w [[buffer(1)]],
    device float* tail [[buffer(2)]],
    device float* out [[buffer(3)]],
#if defined(SNAP_HIST)
    device float* tail_hist [[buffer(4)]],
    constant GdpFrame& f [[buffer(5)]],
#else
    constant GdpFrame& f [[buffer(4)]],
#endif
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
            uint tt = f.tok_off + t;
            float x = gproj[ulong(tt) * ps + c];
            float acc = fma(w3, x, fma(w2, h2, fma(w1, h1, w0 * h0)));
            out[ulong(tt) * cd + c] = d2_silu(acc);
            h0 = h1; h1 = h2; h2 = x;
#if defined(SNAP_HIST)
            if (t + 1u < f.num_tokens) {
                ulong base = ulong(t) * 3ul * cd + c;
                tail_hist[base + 0ul * cd] = h0;
                tail_hist[base + 1ul * cd] = h1;
                tail_hist[base + 2ul * cd] = h2;
            }
#endif
        }
        if (f.readonly_state == 0u) {
            tail[0ul * cd + c] = h0;
            tail[1ul * cd + c] = h1;
            tail[2ul * cd + c] = h2;
        }
    } else {
        uint hist = f.conv_kernel - 1u;
        #define D2_SEQ(p) (((p) < hist) ? tail[ulong(p) * cd + c] : gproj[ulong(f.tok_off + (p) - hist) * ps + c])
        for (uint t = 0; t < f.num_tokens; ++t) {
            float acc = w[hist] * D2_SEQ(t + hist);
            for (uint i = 0; i < hist; ++i) acc += w[i] * D2_SEQ(t + i);
            out[ulong(f.tok_off + t) * cd + c] = d2_silu(acc);
#if defined(SNAP_HIST)
            if (t + 1u < f.num_tokens) {
                ulong base = ulong(t) * ulong(hist) * cd + c;
                for (uint j = 0; j < hist; ++j) {
                    tail_hist[base + ulong(j) * cd] = D2_SEQ(t + 1u + j);
                }
            }
#endif
        }
        if (f.readonly_state == 0u) {
            for (uint j = 0; j < hist; ++j) {
                float x = D2_SEQ(f.num_tokens + j);
                tail[ulong(j) * cd + c] = x;
            }
        }
        #undef D2_SEQ
    }
}

#elif OP == 2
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
kernel void main0(
    device const float* conv [[buffer(0)]],
    device const float* decay [[buffer(1)]],
    device const float* beta [[buffer(2)]],
    device float* state [[buffer(3)]],
    device float* o [[buffer(4)]],
#if defined(SNAP_HIST)
    device float* state_hist [[buffer(5)]],
    constant GdpFrame& f [[buffer(6)]],
#else
    constant GdpFrame& f [[buffer(5)]],
#endif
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

        uint pair = tid >> 1u;
        uint sub2 = tid & 1u;
        uint col_base = tgid * 32u;
        uint row_id = col_base + pair;
        if (col_base >= vd) return;
        uint h = row_id / dv;
        uint kh = h / (hv / f.key_heads);

        device float4* s4 = reinterpret_cast<device float4*>(state + ulong(row_id) * 64u);
        float4 s0 = s4[sub2 + 0u],  s1 = s4[sub2 + 2u],  s2 = s4[sub2 + 4u],  s3 = s4[sub2 + 6u];
        float4 s4v = s4[sub2 + 8u], s5 = s4[sub2 + 10u], s6 = s4[sub2 + 12u], s7 = s4[sub2 + 14u];

        for (uint t = 0; t < f.num_tokens; ++t) {
            uint tt = f.tok_off + t;
            device const float* x = conv + ulong(tt) * f.conv_dim;
            uint which = tid >> 4u;
            uint idx4  = tid & 15u;
            sm_kq[tid] = reinterpret_cast<device const float4*>(x + 3u * vd + which * kd + kh * 64u)[idx4];
            sm_v[tid]  = x[(tid >> 5u) * vd + col_base + (tid & 31u)];
            if (tid < 32u) {
                sm_v[64u + tid] = x[2u * vd + col_base + tid];
            } else if (tid == 32u) {
                sm_gb[0] = decay[ulong(tt) * hv + h];
                ulong bb = ulong(tt) * 3u * hv + h;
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
                o[ulong(tt) * vd + row_id] = acc * scale;
            }
#if defined(SNAP_HIST)
            if (t + 1u < f.num_tokens) {
                device float4* sh4 = reinterpret_cast<device float4*>(state_hist + (ulong(t) * vd + row_id) * 64u);
                sh4[sub2 + 0u] = s0;  sh4[sub2 + 2u] = s1;   sh4[sub2 + 4u] = s2;   sh4[sub2 + 6u] = s3;
                sh4[sub2 + 8u] = s4v; sh4[sub2 + 10u] = s5;  sh4[sub2 + 12u] = s6;  sh4[sub2 + 14u] = s7;
            }
#endif
            if (t + 1u < f.num_tokens) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (f.readonly_state == 0u) {
            s4[sub2 + 0u] = s0;  s4[sub2 + 2u] = s1;   s4[sub2 + 4u] = s2;   s4[sub2 + 6u] = s3;
            s4[sub2 + 8u] = s4v; s4[sub2 + 10u] = s5;  s4[sub2 + 12u] = s6;  s4[sub2 + 14u] = s7;
        }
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
            uint tt = f.tok_off + t;
            device const float* x = conv + ulong(tt) * f.conv_dim;
            float g = decay[ulong(tt) * hv + h];
            for (uint i = 0; i < dk; ++i) s_loc[i] *= g;
            for (uint j = 0; j < m; ++j) {
                device const float* kj = x + m * vd + j * kd + kh * dk;
                float u = 0.0f;
                for (uint i = 0; i < dk; ++i) u += s_loc[i] * kj[i];
                float vj = x[j * vd + h * dv + c];
                float delta = (vj - u) * beta[ulong(tt) * m * hv + j * hv + h];
                for (uint i = 0; i < dk; ++i) s_loc[i] += kj[i] * delta;
            }
            device const float* qh = x + m * vd + m * kd + kh * dk;
            float acc = 0.0f;
            for (uint i = 0; i < dk; ++i) acc += s_loc[i] * qh[i];
            o[ulong(tt) * vd + h * dv + c] = acc * scale;
#if defined(SNAP_HIST)
            if (t + 1u < f.num_tokens) {
                device float* sh = state_hist + (ulong(t) * vd + gid) * dk;
                for (uint i = 0; i < dk; ++i) sh[i] = s_loc[i];
            }
#endif
        }
        if (f.readonly_state == 0u) {
            for (uint i = 0; i < dk; ++i) sg[i] = s_loc[i];
        }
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
#if defined(SNAP_HIST)
            if (t + 1u < f.num_tokens) {
                device float* sh = state_hist + (ulong(t) * vd + gid) * dk;
                for (uint i = 0; i < dk; ++i) sh[i] = sg[i];
            }
#endif
        }
    }
}

#elif OP == 4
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

#elif OP == 14
// ============================================================================
// OP 14: compact_nz. Single 256-thread WG deterministic warp-prefix compaction.
// ============================================================================
kernel void main0(
    device const float* hbuf [[buffer(0)]],
    device uint* nz_idx [[buffer(1)]],
    device float* nz_val [[buffer(2)]],
    device uint* nz_cnt [[buffer(3)]],
    constant uint& n_ff [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup uint warp_totals[8];
    uint out_pos = 0u;
    for (uint base = 0u; base < n_ff; base += 256u) {
        uint j = base + tid;
        float v = (j < n_ff) ? hbuf[j] : 0.0f;
        uint active = (v != 0.0f) ? 1u : 0u;
        uint prefix = simd_prefix_exclusive_sum(active);
        uint wsum = simd_sum(active);
        if (lane == 0u) warp_totals[sg] = wsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint wbase = 0u;
        for (uint w = 0u; w < sg; ++w) wbase += warp_totals[w];
        uint bsum = wbase;
        for (uint w = sg; w < 8u; ++w) bsum += warp_totals[w];
        if (active != 0u) {
            uint dst = out_pos + wbase + prefix;
            nz_idx[dst] = j;
            nz_val[dst] = v;
        }
        out_pos += bsum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) nz_cnt[0] = out_pos;
}

#elif OP == 16
// ============================================================================
// OP 16: quant_q8. Per-32-block `half -> int8_t + float scale` activation
// quantizer for M5 NAX `int8_t x int8_t -> int32_t` W8A8 prefill (`OP 17`).
// LOCAL = 256 (8 simdgroups = 8 blocks of 32 elements per WG, zero barriers).
// ============================================================================
struct Q8ActPush {
    uint total_blocks;
    uint pad0;
};

kernel void main0(
    device const half* x_f16 [[buffer(0)]],
    device int8_t* x_q8 [[buffer(1)]],
    device float* x_sc [[buffer(2)]],
    constant Q8ActPush& pc [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    uint blk = tgid * 8u + sg;
    if (blk >= pc.total_blocks) return;
    ulong off = ulong(blk) * 32u + lane;
    float v = float(x_f16[off]);
    float amax = simd_max(fabs(v));
    float d = amax * (1.0f / 127.0f);
    float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = int(rint(clamp(v * inv, -127.0f, 127.0f)));
    x_q8[off] = int8_t(q);
    if (lane == 0u) x_sc[blk] = d;
}

#elif OP == 12 || OP == 13 || OP == 15 || OP == 17
#ifndef WFMT
#define WFMT 0u
#endif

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

constant uint MM_FLAG_GATED        = 1u;
constant uint MM_FLAG_W_TRANSPOSED = 2u;

inline void d2_pick_wp_row(
    uint row,
    constant MmPush& pc,
    device const uint* w0, device const uint* w1, device const uint* w2,
    device const uint* w3, device const uint* w4, device const uint* w5,
    device const ushort* p0, device const ushort* p1, device const ushort* p2,
    device const ushort* p3, device const ushort* p4, device const ushort* p5,
    thread device const uint*& w_out,
    thread device const ushort*& p_out,
    thread uint& local_row
) {
    if (row < pc.r0) { w_out = w0; p_out = p0; local_row = row; return; }
    if (row < pc.r1) { w_out = w1; p_out = p1; local_row = row - pc.r0; return; }
    if (row < pc.r2) { w_out = w2; p_out = p2; local_row = row - pc.r1; return; }
    if (row < pc.r3) { w_out = w3; p_out = p3; local_row = row - pc.r2; return; }
    if (row < pc.r4) { w_out = w4; p_out = p4; local_row = row - pc.r3; return; }
    w_out = w5; p_out = p5; local_row = row - pc.r4;
}

// True when the entire `[r_base, min(r_base + bm, total_rows))` slice belongs to one matrix `ws[m]`.
inline bool d2_single_matrix_tile(
    uint r_base,
    uint bm,
    constant MmPush& pc,
    device const uint* w0, device const uint* w1, device const uint* w2,
    device const uint* w3, device const uint* w4, device const uint* w5,
    device const ushort* p0, device const ushort* p1, device const ushort* p2,
    device const ushort* p3, device const ushort* p4, device const ushort* p5,
    thread device const uint*& w_out,
    thread device const ushort*& p_out,
    thread uint& local_r0,
    thread uint& valid_m
) {
    uint r_end = min(r_base + bm, pc.total_rows);
    uint starts[6] = {0u, pc.r0, pc.r1, pc.r2, pc.r3, pc.r4};
    uint ends[6]   = {pc.r0, pc.r1, pc.r2, pc.r3, pc.r4, pc.total_rows};
    device const uint*   ws[6] = {w0, w1, w2, w3, w4, w5};
    device const ushort* ps[6] = {p0, p1, p2, p3, p4, p5};
    for (uint i = 0u; i < 6u; ++i) {
        if (r_base >= starts[i] && r_base < ends[i]) {
            if (r_end > ends[i]) return false;
            w_out = ws[i];
            p_out = ps[i];
            local_r0 = r_base - starts[i];
            valid_m = r_end - r_base;
            return true;
        }
    }
    return false;
}

inline void d2_unpack_w8_f32(
    device const uint* codes,
    device const ushort* params,
    uint row,
    uint c8,
    uint row_len,
    thread float4& w0,
    thread float4& w1
) {
#if WFMT == 0u
    (void)params;
    uint4 u = reinterpret_cast<device const uint4*>(codes)[ulong(row) * (row_len >> 3u) + c8];
    w0 = float4(
        as_type<float>(u.x << 16u), as_type<float>(u.x & 0xFFFF0000u),
        as_type<float>(u.y << 16u), as_type<float>(u.y & 0xFFFF0000u)
    );
    w1 = float4(
        as_type<float>(u.z << 16u), as_type<float>(u.z & 0xFFFF0000u),
        as_type<float>(u.w << 16u), as_type<float>(u.w & 0xFFFF0000u)
    );
#elif WFMT == 1u
    ulong blk = ulong(row) * (row_len >> 5u) + (c8 >> 2u);
    uint sub = c8 & 3u;
    float d = float(reinterpret_cast<device const half*>(params)[blk]);
    uint2 q2 = reinterpret_cast<device const uint2*>(codes)[blk * 4u + sub];
    char4 a = as_type<char4>(q2.x);
    char4 b = as_type<char4>(q2.y);
    w0 = float4(a) * d;
    w1 = float4(b) * d;
#elif WFMT == 2u
    ulong blk = ulong(row) * (row_len >> 5u) + (c8 >> 2u);
    uint sub = c8 & 3u;
    half2 dm = reinterpret_cast<device const half2*>(params)[blk];
    float d = float(dm.x), m = float(dm.y);
    uint sh = (sub >> 1u) * 4u;
    uint2 qw = (reinterpret_cast<device const uint2*>(codes)[blk * 2u + (sub & 1u)] >> sh) & 0x0F0F0F0Fu;
    uchar4 a = as_type<uchar4>(qw.x);
    uchar4 b = as_type<uchar4>(qw.y);
    w0 = fma(float4(a), d, m);
    w1 = fma(float4(b), d, m);
#endif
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
        float g = (pc.flags & MM_FLAG_GATED) ? (1.0f + tab[pc.tab_off + row]) : 1.0f;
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
    device const uint* w0 [[buffer(0)]],
    device const uint* w1 [[buffer(1)]],
    device const uint* w2 [[buffer(2)]],
    device const uint* w3 [[buffer(3)]],
    device const uint* w4 [[buffer(4)]],
    device const uint* w5 [[buffer(5)]],
    device const ushort* p0 [[buffer(6)]],
    device const ushort* p1 [[buffer(7)]],
    device const ushort* p2 [[buffer(8)]],
    device const ushort* p3 [[buffer(9)]],
    device const ushort* p4 [[buffer(10)]],
    device const ushort* p5 [[buffer(11)]],
    device const float4* x4 [[buffer(12)]],
    device const float* tab [[buffer(13)]],
    device void* out0 [[buffer(14)]],
    device void* out1 [[buffer(15)]],
    device void* out2 [[buffer(16)]],
    constant MmPush& pc [[buffer(17)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float4 sh_x[768];
    uint nsg = tpg >> 5u;
    uint row0 = (tgid * nsg + sg) * GEMV_NR;
    uint k4 = pc.k >> 2u;

    device const uint*   wc[GEMV_NR];
    device const ushort* wp[GEMV_NR];
    uint lrow[GEMV_NR];
    float acc[GEMV_NR];
    #pragma unroll
    for (uint r = 0; r < GEMV_NR; ++r) {
        acc[r] = 0.0f;
        uint row = row0 + r;
        if (row < pc.total_rows) {
            d2_pick_wp_row(row, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, wc[r], wp[r], lrow[r]);
        } else {
            wc[r] = nullptr;
            wp[r] = nullptr;
            lrow[r] = 0u;
        }
    }

    for (uint k0 = 0u; k0 < k4; k0 += 768u) {
        uint tile_k4 = min(768u, k4 - k0);
        for (uint idx = tid; idx < tile_k4; idx += tpg) {
            sh_x[idx] = x4[k0 + idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint pairs = tile_k4 >> 1u;
        uint kb8 = k0 >> 1u;
#if WFMT == 2u
        uint n_half_blks = tile_k4 >> 2u;
        uint blk_base = k0 >> 3u;
        for (uint hb = lane; hb < n_half_blks; hb += 32u) {
            uint b_loc = hb >> 1u;
            uint sub2  = hb & 1u;
            uint x_lo  = b_loc * 8u + sub2 * 2u;
            float4 x_lo0 = sh_x[x_lo],      x_lo1 = sh_x[x_lo + 1u];
            float4 x_hi0 = sh_x[x_lo + 4u], x_hi1 = sh_x[x_lo + 5u];
            ulong blk = ulong(blk_base + b_loc);
            #pragma unroll
            for (uint r = 0; r < GEMV_NR; ++r) {
                if (wc[r] != nullptr) {
                    ulong rblk = ulong(lrow[r]) * (pc.k >> 5u) + blk;
                    half2 dm = reinterpret_cast<device const half2*>(wp[r])[rblk];
                    float d = float(dm.x), m = float(dm.y);
                    uint2 qw = reinterpret_cast<device const uint2*>(wc[r])[rblk * 2u + sub2];
                    uint2 qlo = qw & 0x0F0F0F0Fu;
                    uint2 qhi = (qw >> 4u) & 0x0F0F0F0Fu;
                    float4 w_lo0 = fma(float4(as_type<uchar4>(qlo.x)), d, m);
                    float4 w_lo1 = fma(float4(as_type<uchar4>(qlo.y)), d, m);
                    float4 w_hi0 = fma(float4(as_type<uchar4>(qhi.x)), d, m);
                    float4 w_hi1 = fma(float4(as_type<uchar4>(qhi.y)), d, m);
                    acc[r] += (dot(w_lo0, x_lo0) + dot(w_lo1, x_lo1))
                            + (dot(w_hi0, x_hi0) + dot(w_hi1, x_hi1));
                }
            }
        }
#else
        for (uint p = lane; p < pairs; p += 32u) {
            float4 xv0 = sh_x[p * 2u];
            float4 xv1 = sh_x[p * 2u + 1u];
            #pragma unroll
            for (uint r = 0; r < GEMV_NR; ++r) {
                if (wc[r] != nullptr) {
                    float4 wv0, wv1;
                    d2_unpack_w8_f32(wc[r], wp[r], lrow[r], kb8 + p, pc.k, wv0, wv1);
                    acc[r] += dot(wv0, xv0) + dot(wv1, xv1);
                }
            }
        }
#endif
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
#ifndef W_TRANS
#define W_TRANS 0u
#endif
inline void d2_store_f32x8_sh(float4 a, float4 b, threadgroup half* d) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(d);
    d4[0] = half4(a);
    d4[1] = half4(b);
}

inline void d2_store_transposed_sh(float4 a, float4 b, threadgroup half* sh_base, uint r_loc, uint kc, uint stride) {
    sh_base[(r_loc + 0u) * stride + kc] = half(a.x);
    sh_base[(r_loc + 1u) * stride + kc] = half(a.y);
    sh_base[(r_loc + 2u) * stride + kc] = half(a.z);
    sh_base[(r_loc + 3u) * stride + kc] = half(a.w);
    sh_base[(r_loc + 4u) * stride + kc] = half(b.x);
    sh_base[(r_loc + 5u) * stride + kc] = half(b.y);
    sh_base[(r_loc + 6u) * stride + kc] = half(b.z);
    sh_base[(r_loc + 7u) * stride + kc] = half(b.w);
}

kernel void main0(
    device const uint* w0 [[buffer(0)]],
    device const uint* w1 [[buffer(1)]],
    device const uint* w2 [[buffer(2)]],
    device const uint* w3 [[buffer(3)]],
    device const uint* w4 [[buffer(4)]],
    device const uint* w5 [[buffer(5)]],
    device const ushort* p0 [[buffer(6)]],
    device const ushort* p1 [[buffer(7)]],
    device const ushort* p2 [[buffer(8)]],
    device const ushort* p3 [[buffer(9)]],
    device const ushort* p4 [[buffer(10)]],
    device const ushort* p5 [[buffer(11)]],
    device half* x [[buffer(12)]],
    device const float* tab [[buffer(13)]],
    device void* out0 [[buffer(14)]],
    device void* out1 [[buffer(15)]],
    device void* out2 [[buffer(16)]],
    constant MmPush& pc [[buffer(17)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr uint BM = 64u, BN = SPEC_BN, BK = 32u, STRIDE = 36u, T_STRIDE = 68u;
    uint n_base = pc.tok0 + tgid.x * BN;
    uint r_base = tgid.y * BM;
    if (r_base >= pc.total_rows || n_base >= pc.n) return;

    constexpr bool w_trans = (W_TRANS != 0u);

#if HAS_D2_MPP && defined(__HAVE_BFLOAT__) && WFMT == 0u
    // Zero-staging M5 NAX / M4 MPP direct `device bfloat W x device half X -> float` fast path!
    // Eliminates threadgroup memory staging, BF16->F16 ALU unpacking, and all K-loop barriers
    // on 100% of transposed/single-matrix tiles and 99.8% of fused multi-matrix tiles.
    {
        int valid_n = int(min(BN, pc.n - n_base));
        // Keep BN=8 verification dispatches on the full static-width MPP path; Scratch
        // pads activation buffers to a multiple of 8, and d2_epilogue discards tok >= pc.n.
        int mpp_n = (BN == 8u) ? int(BN) : valid_n;
        device half* x_ptr = x + ulong(n_base) * pc.k;
        if (w_trans) {
            int valid_m = int(min(BM, pc.total_rows - r_base));
            device bfloat* w_bf = reinterpret_cast<device bfloat*>(const_cast<device uint*>(w0)) + r_base;
            constexpr auto desc_t = mpp::tensor_ops::matmul2d_descriptor(
                int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
                true, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
            );
            mpp::tensor_ops::matmul2d<desc_t, execution_simdgroups<4>> op_t;
            auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                w_bf, dextents<int32_t, 2>(valid_m, int(pc.k)), array<int32_t, 2>{1, int(pc.total_rows)}
            );
            auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                x_ptr, dextents<int32_t, 2>(int(pc.k), mpp_n), array<int32_t, 2>{1, int(pc.k)}
            );
            auto cT = op_t.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            op_t.run(tA, tB, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint tok = n_base + uint(coords[0]);
                    uint row = r_base + uint(coords[1]);
                    if (row < pc.total_rows && tok < pc.n)
                        d2_epilogue(tok, row, cT[i], true, pc, tab, out0, out1, out2);
                }
            }
            return;
        }
        device const uint*   w_one = nullptr;
        device const ushort* p_one = nullptr;
        uint local_r0 = 0u, valid_m = 0u;
        if (d2_single_matrix_tile(r_base, BM, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, w_one, p_one, local_r0, valid_m)) {
            device bfloat* w_bf = reinterpret_cast<device bfloat*>(const_cast<device uint*>(w_one)) + ulong(local_r0) * pc.k;
            constexpr auto desc_d = mpp::tensor_ops::matmul2d_descriptor(
                int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
                false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
            );
            mpp::tensor_ops::matmul2d<desc_d, execution_simdgroups<4>> op_d;
            auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
                w_bf, dextents<int32_t, 2>(int(pc.k), int(valid_m)), array<int32_t, 2>{1, int(pc.k)}
            );
            auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
                x_ptr, dextents<int32_t, 2>(int(pc.k), mpp_n), array<int32_t, 2>{1, int(pc.k)}
            );
            auto cT = op_d.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            op_d.run(tA, tB, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint tok = n_base + uint(coords[0]);
                    uint row = r_base + uint(coords[1]);
                    if (row < pc.total_rows && tok < pc.n)
                        d2_epilogue(tok, row, cT[i], true, pc, tab, out0, out1, out2);
                }
            }
            return;
        }
    }
#endif

    uint r_a = tid >> 2u;
    uint r_b = r_a + 32u;
    uint c8  = tid & 3u;
    device const uint*   wa_c = nullptr;
    device const ushort* wa_p = nullptr;
    uint lra = 0u;
    device const uint*   wb_c = nullptr;
    device const ushort* wb_p = nullptr;
    uint lrb = 0u;
    if (!w_trans) {
        if (r_base + r_a < pc.total_rows)
            d2_pick_wp_row(r_base + r_a, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, wa_c, wa_p, lra);
        if (r_base + r_b < pc.total_rows)
            d2_pick_wp_row(r_base + r_b, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, wb_c, wb_p, lrb);
    }

    uint kc_a = tid >> 3u;
    uint kc_b = kc_a + 16u;
    uint r8   = tid & 7u;
    uint r_loc_t = r8 * 8u;
    bool ok_rt = (r_base + r_loc_t < pc.total_rows);
    uint c8_wt = (r_base + r_loc_t) >> 3u;

    auto fetch_k_tile = [&](uint k_tile, thread float4& fa0, thread float4& fa1, thread float4& fb0, thread float4& fb1) {
        fa0 = float4(0.0f); fa1 = float4(0.0f); fb0 = float4(0.0f); fb1 = float4(0.0f);
        if (!w_trans) {
            if (k_tile + c8 * 8u < pc.k) {
                uint kb8 = (k_tile >> 3u) + c8;
                if (wa_c != nullptr) d2_unpack_w8_f32(wa_c, wa_p, lra, kb8, pc.k, fa0, fa1);
                if (wb_c != nullptr) d2_unpack_w8_f32(wb_c, wb_p, lrb, kb8, pc.k, fb0, fb1);
            }
        } else if (ok_rt) {
            if (k_tile + kc_a < pc.k) d2_unpack_w8_f32(w0, p0, k_tile + kc_a, c8_wt, pc.total_rows, fa0, fa1);
            if (k_tile + kc_b < pc.k) d2_unpack_w8_f32(w0, p0, k_tile + kc_b, c8_wt, pc.total_rows, fb0, fb1);
        }
    };

    auto commit_k_tile = [&](threadgroup half* dst, float4 fa0, float4 fa1, float4 fb0, float4 fb1) {
        if (!w_trans) {
            d2_store_f32x8_sh(fa0, fa1, dst + r_a * STRIDE + c8 * 8u);
            d2_store_f32x8_sh(fb0, fb1, dst + r_b * STRIDE + c8 * 8u);
        } else {
            d2_store_transposed_sh(fa0, fa1, dst, r_loc_t, kc_a, STRIDE);
            d2_store_transposed_sh(fb0, fb1, dst, r_loc_t, kc_b, STRIDE);
        }
    };

#if HAS_D2_MPP
    (void)sg; (void)lane;
    (void)commit_k_tile;
    auto commit_k_tile_mpp = [&](threadgroup half* dst, float4 fa0, float4 fa1, float4 fb0, float4 fb1) {
        if (!w_trans) {
            d2_store_f32x8_sh(fa0, fa1, dst + r_a * STRIDE + c8 * 8u);
            d2_store_f32x8_sh(fb0, fb1, dst + r_b * STRIDE + c8 * 8u);
        } else {
            d2_store_f32x8_sh(fa0, fa1, dst + kc_a * T_STRIDE + r_loc_t);
            d2_store_f32x8_sh(fb0, fb1, dst + kc_b * T_STRIDE + r_loc_t);
        }
    };

    threadgroup half sh_w[2][BM * STRIDE];
    int valid_n = int(min(BN, pc.n - n_base));
    int mpp_n = (BN == 8u) ? int(BN) : valid_n;
    device half* x_ptr = x + ulong(n_base) * pc.k;
    constexpr int A_EXT0 = w_trans ? int(BM) : int(BK);
    constexpr int A_EXT1 = w_trans ? int(BK) : int(BM);
    constexpr int A_STR1 = w_trans ? int(T_STRIDE) : int(STRIDE);

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), w_trans, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
        sh_w[0], dextents<int32_t, 2>(A_EXT0, A_EXT1), array<int32_t, 2>{1, A_STR1}
    );
    auto tB0 = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(int(BK), mpp_n), array<int32_t, 2>{1, int(pc.k)}
    );
    auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    {
        float4 fa0, fa1, fb0, fb1;
        fetch_k_tile(0u, fa0, fa1, fb0, fb1);
        commit_k_tile_mpp(sh_w[0], fa0, fa1, fb0, fb1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u, step = 0u; k0 < pc.k; k0 += BK, ++step) {
        uint cur = step & 1u;
        uint nxt = cur ^ 1u;
        uint k_next = k0 + BK;
        bool has_next = (k_next < pc.k);
        float4 pfa0, pfa1, pfb0, pfb1;
        if (has_next) {
            fetch_k_tile(k_next, pfa0, pfa1, pfb0, pfb1);
        }

        int valid_k = int(min(BK, pc.k - k0));
        auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(
            sh_w[cur], dextents<int32_t, 2>(A_EXT0, A_EXT1), array<int32_t, 2>{1, A_STR1}
        );
        auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            x_ptr + k0, dextents<int32_t, 2>(valid_k, mpp_n), array<int32_t, 2>{1, int(pc.k)}
        );
        op.run(tA, tB, cT);

        if (has_next) {
            commit_k_tile_mpp(sh_w[nxt], pfa0, pfa1, pfb0, pfb1);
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
    (void)T_STRIDE;
    constexpr uint SG_M = (BN <= 16u) ? 4u : 2u;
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
        float4 fa0, fa1, fb0, fb1;
        fetch_k_tile(k0, fa0, fa1, fb0, fb1);
        commit_k_tile(sh_a, fa0, fa1, fb0, fb1);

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

#elif OP == 15
kernel void main0(
    device const uint* w_t [[buffer(0)]],
    device const ushort* p_t [[buffer(1)]],
    device const uint* nz_idx [[buffer(2)]],
    device const float* nz_val [[buffer(3)]],
    device const uint* nz_cnt [[buffer(4)]],
    device const float* tab [[buffer(5)]],
    device float* x_resid [[buffer(6)]],
    constant MmPush& pc [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    uint nnz = nz_cnt[0];
    if (nnz == 0u) return;

    threadgroup float4 sm0[32][8];
    threadgroup float4 sm1[32][8];

    uint c8 = tid & 7u;
    uint worker = tid >> 3u;
    uint out_col = tgid * 64u + c8 * 8u;
    bool valid_col = (out_col < pc.total_rows);
    uint c8_wt = out_col >> 3u;

    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);
    if (valid_col) {
        for (uint idx = worker; idx < nnz; idx += 32u) {
            uint k_row = nz_idx[idx];
            float hv = nz_val[idx];
            float4 wv0, wv1;
            d2_unpack_w8_f32(w_t, p_t, k_row, c8_wt, pc.total_rows, wv0, wv1);
            acc0 = fma(wv0, hv, acc0);
            acc1 = fma(wv1, hv, acc1);
        }
    }

    sm0[worker][c8] = acc0;
    sm1[worker][c8] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 16u; s > 0u; s >>= 1u) {
        if (worker < s) {
            sm0[worker][c8] += sm0[worker + s][c8];
            sm1[worker][c8] += sm1[worker + s][c8];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (worker == 0u && valid_col) {
        float4 r0 = sm0[0][c8];
        float4 r1 = sm1[0][c8];
        bool gated = (pc.flags & MM_FLAG_GATED) != 0u;
        float vals[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        #pragma unroll
        for (uint z = 0u; z < 8u; ++z) {
            uint col = out_col + z;
            if (col < pc.total_rows) {
                float g = gated ? (1.0f + tab[pc.tab_off + col]) : 1.0f;
                x_resid[col] += vals[z] * g;
            }
        }
    }
}

#elif OP == 17
// ============================================================================
// OP 17: gemm_w8a8. M5 NAX `int8_t x int8_t -> int32_t` block-32 W8A8 prefill GEMM
// (~2x FP16 throughput on M5 Neural Accelerators; non-transposed Q8_0 matrices).
// ============================================================================
#ifndef SPEC_BN
#define SPEC_BN 64u
#endif
kernel void main0(
    device const uint* w0 [[buffer(0)]],
    device const uint* w1 [[buffer(1)]],
    device const uint* w2 [[buffer(2)]],
    device const uint* w3 [[buffer(3)]],
    device const uint* w4 [[buffer(4)]],
    device const uint* w5 [[buffer(5)]],
    device const ushort* p0 [[buffer(6)]],
    device const ushort* p1 [[buffer(7)]],
    device const ushort* p2 [[buffer(8)]],
    device const ushort* p3 [[buffer(9)]],
    device const ushort* p4 [[buffer(10)]],
    device const ushort* p5 [[buffer(11)]],
    device int8_t* x_q8 [[buffer(12)]],
    device const float* x_sc [[buffer(13)]],
    device const float* tab [[buffer(14)]],
    device void* out0 [[buffer(15)]],
    device void* out1 [[buffer(16)]],
    device void* out2 [[buffer(17)]],
    constant MmPush& pc [[buffer(18)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
#if HAS_D2_MPP
    constexpr uint BM = 64u, BN = SPEC_BN, BK = 32u, STRIDE = 36u;
    uint n_base = pc.tok0 + tgid.x * BN;
    uint r_base = tgid.y * BM;
    if (r_base >= pc.total_rows || n_base >= pc.n) return;

    int valid_n = int(min(BN, pc.n - n_base));
    uint nb32 = pc.k >> 5u;
    device int8_t* x_ptr = x_q8 + ulong(n_base) * pc.k;

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), int(BK), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    float acc_f[64];
    #pragma unroll
    for (uint i = 0u; i < 64u; ++i) acc_f[i] = 0.0f;

    device const uint*   w_one = nullptr;
    device const ushort* p_one = nullptr;
    uint local_r0 = 0u, valid_m = 0u;
    if (d2_single_matrix_tile(r_base, BM, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, w_one, p_one, local_r0, valid_m)) {
        device int8_t* w_i8 = reinterpret_cast<device int8_t*>(const_cast<device uint*>(w_one)) + ulong(local_r0) * pc.k;
        device const half* p_h = reinterpret_cast<device const half*>(p_one) + ulong(local_r0) * nb32;
        auto tA0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            w_i8, dextents<int32_t, 2>(int(BK), int(valid_m)), array<int32_t, 2>{1, int(pc.k)}
        );
        auto tB0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            x_ptr, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.k)}
        );
        auto cT = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), int32_t>();

        for (uint b = 0u; b < nb32; ++b) {
            uint k0 = b * 32u;
            auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                w_i8 + k0, dextents<int32_t, 2>(int(BK), int(valid_m)), array<int32_t, 2>{1, int(pc.k)}
            );
            auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                x_ptr + k0, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.k)}
            );
            op.run(tA, tB, cT);
            #pragma unroll
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) {
                    auto coords = cT.get_multidimensional_index(i);
                    uint tok_loc = uint(coords[0]);
                    uint row_loc = uint(coords[1]);
                    if (row_loc < valid_m && (n_base + tok_loc) < pc.n) {
                        float dw = float(p_h[ulong(row_loc) * nb32 + b]);
                        float dx = x_sc[ulong(n_base + tok_loc) * nb32 + b];
                        acc_f[i] = fma(float(cT[i]), dw * dx, acc_f[i]);
                    }
                }
            }
        }

        #pragma unroll
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                auto coords = cT.get_multidimensional_index(i);
                uint tok = n_base + uint(coords[0]);
                uint row = r_base + uint(coords[1]);
                if (row < pc.total_rows && tok < pc.n)
                    d2_epilogue(tok, row, acc_f[i], true, pc, tab, out0, out1, out2);
            }
        }
        return;
    }

    // Straddling boundary tile (e.g. ga/gb in 6-way GDP): stage 64x32 int8 weights + 64 scales in SLM.
    threadgroup int8_t sh_wi8[BM * STRIDE];
    threadgroup float  sh_dw[BM];
    uint r_a = tid >> 2u;
    uint r_b = r_a + 32u;
    uint c8  = tid & 3u;
    device const uint*   wa_c = nullptr;
    device const ushort* wa_p = nullptr;
    uint lra = 0u;
    device const uint*   wb_c = nullptr;
    device const ushort* wb_p = nullptr;
    uint lrb = 0u;
    if (r_base + r_a < pc.total_rows)
        d2_pick_wp_row(r_base + r_a, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, wa_c, wa_p, lra);
    if (r_base + r_b < pc.total_rows)
        d2_pick_wp_row(r_base + r_b, pc, w0, w1, w2, w3, w4, w5, p0, p1, p2, p3, p4, p5, wb_c, wb_p, lrb);

    auto tAs0 = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
        sh_wi8, dextents<int32_t, 2>(int(BK), int(BM)), array<int32_t, 2>{1, int(STRIDE)}
    );
    auto tBs0 = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.k)}
    );
    auto cTs = op.get_destination_cooperative_tensor<decltype(tAs0), decltype(tBs0), int32_t>();

    for (uint b = 0u; b < nb32; ++b) {
        threadgroup int8_t* da = sh_wi8 + r_a * STRIDE + c8 * 8u;
        threadgroup int8_t* db = sh_wi8 + r_b * STRIDE + c8 * 8u;
        if (wa_c != nullptr) {
            uint2 q = reinterpret_cast<device const uint2*>(wa_c)[(ulong(lra) * nb32 + b) * 4u + c8];
            *reinterpret_cast<threadgroup uint2*>(da) = q;
            if (c8 == 0u) sh_dw[r_a] = float(reinterpret_cast<device const half*>(wa_p)[ulong(lra) * nb32 + b]);
        } else {
            *reinterpret_cast<threadgroup uint2*>(da) = uint2(0u);
            if (c8 == 0u) sh_dw[r_a] = 0.0f;
        }
        if (wb_c != nullptr) {
            uint2 q = reinterpret_cast<device const uint2*>(wb_c)[(ulong(lrb) * nb32 + b) * 4u + c8];
            *reinterpret_cast<threadgroup uint2*>(db) = q;
            if (c8 == 0u) sh_dw[r_b] = float(reinterpret_cast<device const half*>(wb_p)[ulong(lrb) * nb32 + b]);
        } else {
            *reinterpret_cast<threadgroup uint2*>(db) = uint2(0u);
            if (c8 == 0u) sh_dw[r_b] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tAs = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(
            sh_wi8, dextents<int32_t, 2>(int(BK), int(BM)), array<int32_t, 2>{1, int(STRIDE)}
        );
        auto tBs = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            x_ptr + b * 32u, dextents<int32_t, 2>(int(BK), valid_n), array<int32_t, 2>{1, int(pc.k)}
        );
        op.run(tAs, tBs, cTs);
        #pragma unroll
        for (uint16_t i = 0; i < cTs.get_capacity(); ++i) {
            if (cTs.is_valid_element(i)) {
                auto coords = cTs.get_multidimensional_index(i);
                uint tok_loc = uint(coords[0]);
                uint row_loc = uint(coords[1]);
                if ((r_base + row_loc) < pc.total_rows && (n_base + tok_loc) < pc.n) {
                    float dx = x_sc[ulong(n_base + tok_loc) * nb32 + b];
                    acc_f[i] = fma(float(cTs[i]), sh_dw[row_loc] * dx, acc_f[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint16_t i = 0; i < cTs.get_capacity(); ++i) {
        if (cTs.is_valid_element(i)) {
            auto coords = cTs.get_multidimensional_index(i);
            uint tok = n_base + uint(coords[0]);
            uint row = r_base + uint(coords[1]);
            if (row < pc.total_rows && tok < pc.n)
                d2_epilogue(tok, row, acc_f[i], true, pc, tab, out0, out1, out2);
        }
    }
#else
    (void)w0; (void)w1; (void)w2; (void)w3; (void)w4; (void)w5;
    (void)p0; (void)p1; (void)p2; (void)p3; (void)p4; (void)p5;
    (void)x_q8; (void)x_sc; (void)tab; (void)out0; (void)out1; (void)out2; (void)pc; (void)tgid; (void)tid;
#endif
}
#endif

#else
#error "dory2.metal: unknown OP"
#endif
