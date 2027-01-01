// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for all 16 Qwen4 (`qwen4exp`) fused HC/PLE/GDN/MoE/BF16-GEMV/MTP ops (`qwen4_ops.metal`)
// - Hardware single-instruction `simd_sum`, `simd_max`, `simd_min` across all norms, routers, and quantizers
// - Threadgroup `float4` activation caching + `uint4` 128-bit weight loads in `Q4_OP_GEMV_BF16` (`w_router`, `w_ba`, `w_hc_down`, `w_hc_up`, `ple`)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;

constexpr constant uint Q4_OP_HC_NORM_Q          = 0u;
constexpr constant uint Q4_OP_HC_LO_SILU_Q       = 1u;
constexpr constant uint Q4_OP_HC_GATE_MIX_Q      = 2u;
constexpr constant uint Q4_OP_HC_COMBINE         = 3u;
constexpr constant uint Q4_OP_PLE_GATE_NORM      = 4u;
constexpr constant uint Q4_OP_PLE_CONV_ADD       = 5u;
constexpr constant uint Q4_OP_GDN_CONV_SILU      = 6u;
constexpr constant uint Q4_OP_GDN_QK_NORM_GB     = 7u;
constexpr constant uint Q4_OP_GDN_NORM_GATE_Q    = 8u;
constexpr constant uint Q4_OP_ROUTER_TOP8        = 9u;
constexpr constant uint Q4_OP_ROUTER_DEDUP       = 10u;
constexpr constant uint Q4_OP_SWIGLU_Q           = 11u;
constexpr constant uint Q4_OP_MOE_SHEXP_COMBINE  = 12u;
constexpr constant uint Q4_OP_GEMV_BF16          = 13u;
constexpr constant uint Q4_OP_MTP_PREP_Q         = 14u;
constexpr constant uint Q4_OP_HC_COMBINE_NORM_Q  = 15u;
constexpr constant uint Q4_OP_RMS_NORM_Q         = 16u;
constexpr constant uint Q4_OP_DF2_CONV           = 17u;
constexpr constant uint Q4_OP_DF2_KV_COMMIT      = 18u;
constexpr constant uint Q4_OP_DF2_ATTN_PREP      = 19u;
constexpr constant uint Q4_OP_DF2_ATTN_RING      = 20u;
constexpr constant uint Q4_OP_DF2_TOPK16         = 21u;
constexpr constant uint Q4_OP_PACK_TAP_F16       = 22u;
constexpr constant uint Q4_OP_DF2_SWIGLU_F16     = 23u;
constexpr constant uint Q4_OP_DF2_INIT_BLOCK     = 24u;
constexpr constant uint Q4_OP_F16_TO_Q8          = 25u;
constexpr constant uint Q4_RMODE_MULTISLOT       = 0x04000000u;
constexpr constant uint Q4_MS_SLOT_OFF           = 24u;
constexpr constant uint Q4_OP_MOE_COMBINE_NORM_Q = 26u;
constexpr constant uint Q4_OP_HC_UP_GATE_MIX_Q   = 27u;
constexpr constant uint Q4_OP_TREE_COMPACT_KV    = 28u;
constexpr constant uint Q4_OP_WHT128_Q8          = 31u;
constexpr constant uint Q4_RMODE_TREE            = 0x08000000u;

struct Pc {
    uint  op;
    uint  a0;
    uint  a1;
    uint  a2;
    uint  a3;
    uint  a4;
    float f0;
    float f1;
};

inline void warp_quant_store(
    float val,
    uint lane,
    uint q8_blk_idx,
    uint sa_idx,
    device int*   out_q8,
    device float* out_sa
) {
    float amax = simd_max( fabs(val) );
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q  = clamp(int(rint(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q)  & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        out_q8[q8_blk_idx * 8u + (lane >> 2u)] = int(packed);
    }
    if (lane == 0u) {
        out_sa[sa_idx] = d;
    }
}

inline float4 unpack_bf16_or_f16_x4(uint2 u01, bool is_f16) {
    if (is_f16) {
        half2 h0 = as_type<half2>(u01.x);
        half2 h1 = as_type<half2>(u01.y);
        return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
    } else {
        return float4(
            as_type<float>((u01.x & 0xFFFFu) << 16u),
            as_type<float>(u01.x & 0xFFFF0000u),
            as_type<float>((u01.y & 0xFFFFu) << 16u),
            as_type<float>(u01.y & 0xFFFF0000u)
        );
    }
}

// Softmax + top-`k_sel` (<= 16) over `ne <= 32 * NC` router logits, `NC` experts per lane of one simdgroup.
template <uint NC>
inline void router_top_k(
    uint tok_m, uint ne, uint k_sel, uint lane,
    device const float* logits, device const uint* resident, device uint* ids, device float* weights,
    float scale, float res_bias, uint bias_from
) {
    uint rb = tok_m * ne;
    uint ob = tok_m * k_sel;
    uint idx[NC];
    float l[NC], s_arr[NC], w_sel[16];
    float mx = -3.4e38f;
    #pragma unroll
    for (uint c = 0u; c < NC; ++c) {
        idx[c] = lane + c * 32u;
        l[c] = (idx[c] < ne) ? logits[rb + idx[c]] : -3.4e38f;
        mx = max(mx, l[c]);
    }
    mx = simd_max(mx);
    float psum = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < NC; ++c) {
        float p = (idx[c] < ne) ? exp(l[c] - mx) : 0.0f;
        s_arr[c] = p;
        psum += p;
    }
    float inv_e = 1.0f / simd_sum(psum);
    uint res_b[NC];
    #pragma unroll
    for (uint c = 0u; c < NC; ++c) {
        s_arr[c] = (idx[c] < ne) ? (s_arr[c] * inv_e) : -1.0f;
        res_b[c] = (res_bias > 0.0f && idx[c] < ne)
            ? ((resident[idx[c] >> 5u] >> (idx[c] & 31u)) & 1u)
            : 0u;
    }

    float wsum = 0.0f;
    float bias_mult = 1.0f + res_bias;
    for (uint r = 0u; r < k_sel; ++r) {
        bool use_bias = (res_bias > 0.0f) && (r >= bias_from);
        float lm = (use_bias && res_b[0] != 0u && s_arr[0] >= 0.0f) ? (s_arr[0] * bias_mult) : s_arr[0];
        uint  li = idx[0];
        #pragma unroll
        for (uint c = 1u; c < NC; ++c) {
            float sc_c = (use_bias && res_b[c] != 0u && s_arr[c] >= 0.0f) ? (s_arr[c] * bias_mult) : s_arr[c];
            if (sc_c > lm) { lm = sc_c; li = idx[c]; }
        }
        float gm = simd_max(lm);
        uint cand = simd_min((lm == gm) ? li : 0xFFFFFFFFu);
        float own_true = 0.0f;
        #pragma unroll
        for (uint c = 0u; c < NC; ++c) {
            if (idx[c] == cand) { own_true = s_arr[c]; s_arr[c] = -1.0f; }
        }
        float true_w = use_bias ? simd_max(own_true) : gm;
        if (lane == 0u) {
            ids[ob + r] = cand;
            wsum += true_w;
            w_sel[r] = true_w;
        }
    }
    if (lane == 0u) {
        float inv = scale / max(wsum, 6.103515625e-5f);
        for (uint r = 0u; r < k_sel; ++r) {
            weights[ob + r] = w_sel[r] * inv;
        }
    }
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device float* b6f [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    device float* b8f [[buffer(8)]],
    device float* b9f [[buffer(9)]],
    constant Pc&  pc  [[buffer(30)]],
    uint3         wg_id [[threadgroup_position_in_grid]],
    uint3         gid   [[thread_position_in_grid]],
    uint          t     [[thread_index_in_threadgroup]],
    uint          lane  [[thread_index_in_simdgroup]],
    uint          warp  [[simdgroup_index_in_threadgroup]]
) {
    device uint*   b0u  = reinterpret_cast<device uint*>(b0f);
    device uint2*  b0u2 = reinterpret_cast<device uint2*>(b0f);
    device uint*   b1u  = reinterpret_cast<device uint*>(b1f);
    device float4* b1v4 = reinterpret_cast<device float4*>(b1f);
    device uint*   b2u  = reinterpret_cast<device uint*>(b2f);
    device uint*   b3u  = reinterpret_cast<device uint*>(b3f);
    device int*    b3i  = reinterpret_cast<device int*>(b3f);
    device uint*   b5u  = reinterpret_cast<device uint*>(b5f);
    device int*    b5i  = reinterpret_cast<device int*>(b5f);
    device int*    b8i  = reinterpret_cast<device int*>(b8f);

    constexpr uint op_c = SPEC_OP;
    uint op = (op_c < 255u) ? op_c : pc.op;

#if SPEC_0 == 27u || SPEC_0 == 255u
    // Fused `w_hc_*_up` (`[4*n, 256]` BF16/F16) + `Q4_OP_HC_GATE_MIX_Q` (`cur = 0.25 * sum_s xn[s] * sigmoid(gate[s])` + Q8_0 quant).
    // Eliminates 81 dispatches + 81 barriers/step, cuts 88,128 -> 5,184 WGs, and saves 41.4 MB `i_hc_gate` DRAM traffic @ M=8!
    // Dispatch: (n / 32, 1, 1), WG = 256.
    // b0=w_hc_up [4*n, 256] BF16/F16, b1=lo_f32 [BATCH_M, 256], b2=cur [BATCH_M, n], b3=cur_q8, b4=cur_sa, b5=xn [BATCH_M, 4*n].
    // Push: a0=n, a1=is_f16 (0|1), f0=inv_hc (0.25f).
    if (op == Q4_OP_HC_UP_GATE_MIX_Q) {
        threadgroup float4 sh_x[512];
        threadgroup float  sh_y[BATCH_M * 32u];

        uint n = pc.a0;
        bool is_f16 = (pc.a1 != 0u);
        uint wg_c0 = wg_id.x * 32u;
        uint n_grp = n >> 5u;

        uint total_x = BATCH_M * 64u;
        for (uint idx = t; idx < total_x; idx += 256u) {
            sh_x[idx] = b1v4[idx];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const uint4* w_u4 = reinterpret_cast<device const uint4*>(b0u2);
        #pragma unroll
        for (uint iter = 0u; iter < 4u; ++iter) {
            uint c_loc = iter * 8u + warp;
            uint c = wg_c0 + c_loc;
            float mix_m[BATCH_M];
            #pragma unroll
            for (uint m = 0u; m < BATCH_M; ++m) {
                mix_m[m] = 0.0f;
            }
            #pragma unroll
            for (uint s = 0u; s < 4u; ++s) {
                uint4 u4 = w_u4[(s * n + c) * 32u + lane];
                float4 wv0 = unpack_bf16_or_f16_x4(u4.xy, is_f16);
                float4 wv1 = unpack_bf16_or_f16_x4(u4.zw, is_f16);
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    uint xb = m * 64u + lane * 2u;
                    float gm = simd_sum(dot(wv0, sh_x[xb]) + dot(wv1, sh_x[xb + 1u]));
                    if (lane == 0u) {
                        mix_m[m] += b5f[(m * 4u + s) * n + c] / (1.0f + exp(-gm));
                    }
                }
            }
            if (lane == 0u) {
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    sh_y[m * 32u + c_loc] = mix_m[m] * pc.f0;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (warp < BATCH_M) {
            uint tok_m = warp;
            float y = sh_y[tok_m * 32u + lane];
            b2f[tok_m * n + wg_c0 + lane] = y;
            uint qblk = tok_m * n_grp + wg_id.x;
            warp_quant_store(y, lane, qblk, qblk, b3i, b4f);
        }
        return;
    }
#endif

#if SPEC_0 == 13u || SPEC_0 == 255u
    // Dedicated fast-path for `Q4_OP_GEMV_BF16` with 8 KiB `threadgroup float4` activation caching
    // for multi-row mode (`rows > 264`, e.g. `w_hc_up` 8192x256 across 40 layers!) and 128-bit `uint4` loads!
    if (op == Q4_OP_GEMV_BF16) {
        threadgroup float sm[BATCH_M][8];
        threadgroup float4 sh_x[512]; // 8.0 KiB -> caches up to K = 2048 for M=1..4, or K = 256 for M=1..8!

        uint k4 = pc.a1 >> 2u;
        bool is_f16 = (pc.a3 != 0u);
        if (pc.a2 != 0u) {
            uint row = wg_id.x;
            if (row >= pc.a0) return;
            uint rbase4 = row * k4;
            float acc[BATCH_M];
            #pragma unroll
            for (uint m = 0u; m < BATCH_M; ++m) acc[m] = 0.0f;
            uint k8 = k4 >> 1u;
            device const uint4* w_u4 = reinterpret_cast<device const uint4*>(b0u2 + rbase4);
            for (uint i = t; i < k8; i += 256u) {
                uint4 u4 = w_u4[i];
                float4 wv0 = unpack_bf16_or_f16_x4(u4.xy, is_f16);
                float4 wv1 = unpack_bf16_or_f16_x4(u4.zw, is_f16);
                uint x_idx = i * 2u;
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    acc[m] += dot(wv0, b1v4[m * k4 + x_idx]) + dot(wv1, b1v4[m * k4 + x_idx + 1u]);
                }
            }
            if ((k4 & 1u) != 0u && t == 0u) {
                uint last = k4 - 1u;
                float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + last], is_f16);
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    acc[m] += dot(wv, b1v4[m * k4 + last]);
                }
            }
            #pragma unroll
            for (uint m = 0u; m < BATCH_M; ++m) {
                acc[m] = simd_sum(acc[m]);
                if (lane == 0u) sm[m][warp] = acc[m];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    b2f[m * pc.a0 + row] = (sm[m][0]+sm[m][1]) + (sm[m][2]+sm[m][3]) + (sm[m][4]+sm[m][5]) + (sm[m][6]+sm[m][7]);
                }
            }
            return;
        }

        uint row = wg_id.x * 8u + warp;
        bool valid_row = (row < pc.a0);
        uint rbase4 = valid_row ? (row * k4) : 0u;
        float acc[BATCH_M];
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) acc[m] = 0.0f;

        // K-tiled 8 KiB `threadgroup float4 sh_x[512]` cache (`TILE_K4 * BATCH_M <= 512` across ALL M=1..8 and ALL K=256..8192!)
        // + 128-bit `uint4` weight loads (`2x` memory-level parallelism on all 78 BF16 matrices in Swift-Qwen4 GSQ-RCO!).
        // Widths 5..8 share a fixed 64-column K tile so exact-width verify graphs (5..7) use the
        // same accumulation order as the padded M=8 graph; widths <=4 keep their stock tile.
        constexpr uint TILE_K4 = (BATCH_M <= 4u) ? ((512u / BATCH_M) & ~1u) : ((BATCH_M <= 8u) ? 64u : 0u);
        if (TILE_K4 >= 64u) {
            for (uint k0 = 0u; k0 < k4; k0 += TILE_K4) {
                uint tile_len = min(TILE_K4, k4 - k0);
                uint total_tile = BATCH_M * tile_len;
                for (uint idx = t; idx < total_tile; idx += 256u) {
                    uint m_idx = idx / tile_len;
                    uint c_idx = idx - m_idx * tile_len;
                    sh_x[idx] = b1v4[m_idx * k4 + k0 + c_idx];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (valid_row) {
                    uint pairs = tile_len >> 1u;
                    device const uint4* w_u4 = reinterpret_cast<device const uint4*>(b0u2 + rbase4 + k0);
                    for (uint p = lane; p < pairs; p += 32u) {
                        uint4 u4 = w_u4[p];
                        float4 wv0 = unpack_bf16_or_f16_x4(u4.xy, is_f16);
                        float4 wv1 = unpack_bf16_or_f16_x4(u4.zw, is_f16);
                        uint c0 = p * 2u;
                        #pragma unroll
                        for (uint m = 0u; m < BATCH_M; ++m) {
                            uint xb = m * tile_len + c0;
                            acc[m] += dot(wv0, sh_x[xb]) + dot(wv1, sh_x[xb + 1u]);
                        }
                    }
                    if ((tile_len & 1u) != 0u && lane == 0u) {
                        uint last = tile_len - 1u;
                        float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + k0 + last], is_f16);
                        #pragma unroll
                        for (uint m = 0u; m < BATCH_M; ++m) {
                            acc[m] += dot(wv, sh_x[m * tile_len + last]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (!valid_row) return;
        } else {
            if (!valid_row) return;
            for (uint i = lane; i < k4; i += 32u) {
                float4 wv = unpack_bf16_or_f16_x4(b0u2[rbase4 + i], is_f16);
                #pragma unroll
                for (uint m = 0u; m < BATCH_M; ++m) {
                    acc[m] += dot(wv, b1v4[m * k4 + i]);
                }
            }
        }
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            acc[m] = simd_sum(acc[m]);
            if (lane == 0u) b2f[m * pc.a0 + row] = acc[m];
        }
        return;
    }
#endif

    threadgroup float sm0[8];
    threadgroup float sm1[8];
    threadgroup float sm2[8];
    threadgroup float sm3[8];
    threadgroup int   sm_eid[256];

    if (op == Q4_OP_HC_NORM_Q) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base = (tok_m * hc + s) * n;
        uint wbase = s * n;
        uint n_grp = n >> 5u;
        uint g_base = (tok_m * hc + s) * n_grp;
        if (n == 2048u) {
            float rv[8];
            float ss = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                float v = b0f[base + (warp + k * 8u) * 32u + lane];
                rv[k] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint g = warp + k * 8u;
                uint i = g * 32u + lane;
                float y = rv[k] * sc * b1f[wbase + i];
                if (pc.a3 == 0u) b2f[base + i] = y;
                warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float sc = rsqrt(tot / float(n) + pc.f0);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b1f[wbase + i];
            if (pc.a3 == 0u) b2f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_HC_LO_SILU_Q) {
        uint tok_m = wg_id.y;
        uint lr = pc.a0, stride = pc.a1, hc = pc.a2;
        uint src_base = tok_m * stride;
        uint n_grp = lr >> 5u;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float v = b0f[src_base + i] * pc.f0;
            float y = v / (1.0f + exp(-v));
            if (pc.a3 != 0u) b2f[tok_m * lr + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        if (hc != 0u && t < hc) {
            float iv = (stride >= lr + hc) ? (b0f[src_base + lr + t] * pc.f0) : 0.0f;
            b1f[tok_m * hc + t] = 2.0f / (1.0f + exp(-iv));
        }
        return;
    }

    if (op == Q4_OP_HC_GATE_MIX_Q) {
        uint tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint n_grp = n >> 5u;
        uint g = wg_id.x * 8u + warp;
        if (g >= n_grp) return;
        uint i = g * 32u + lane;
        float acc = 0.0f;
        uint m_base = tok_m * hc * n + i;
        for (uint s = 0u; s < hc; ++s) {
            uint off = m_base + s * n;
            float gv = b1f[off];
            acc += b0f[off] / (1.0f + exp(-gv));
        }
        float y = acc * pc.f0;
        b2f[tok_m * n + i] = y;
        warp_quant_store(y, lane, tok_m * n_grp + g, tok_m * n_grp + g, b3i, b4f);
        return;
    }

    if (op == Q4_OP_HC_COMBINE) {
        uint idx = wg_id.x * 256u + t;
        uint n = pc.a0, hc = pc.a1;
        uint hc_dim = hc * n;
        if (idx >= hc_dim) return;
        uint tok_m = wg_id.y;
        uint s = idx / n;
        uint c = idx - s * n;
        b0f[tok_m * hc_dim + idx] += b1f[tok_m * n + c] * b2f[tok_m * hc + s];
        return;
    }

    if (op == Q4_OP_PLE_GATE_NORM) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint hc_dim = hc * n;
        uint base = (tok_m * hc + s) * n;
        uint wbase = s * n;

        float ssk = 0.0f, ssq = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float kv = b0f[base + i], qv = b1f[base + i];
            ssk = fma(kv, kv, ssk);
            ssq = fma(qv, qv, ssq);
        }
        ssk = simd_sum(ssk);
        ssq = simd_sum(ssq);
        if (lane == 0u) { sm0[warp] = ssk; sm1[warp] = ssq; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tk = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float tq = (sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7]);
        float sck = rsqrt(tk / float(n) + pc.f0);
        float scq = rsqrt(tq / float(n) + pc.f0);

        float dotv = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float kn = b0f[base + i] * sck * b3f[wbase + i];
            float qn = b1f[base + i] * scq * b3f[hc_dim + wbase + i];
            dotv = fma(kn, qn, dotv);
        }
        dotv = simd_sum(dotv);
        if (lane == 0u) sm2[warp] = dotv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float d = ((sm2[0]+sm2[1]) + (sm2[2]+sm2[3]) + (sm2[4]+sm2[5]) + (sm2[6]+sm2[7])) * rsqrt(float(n));
        float sgn = (d > 0.0f) ? 1.0f : ((d < 0.0f) ? -1.0f : 0.0f);
        float gate = 1.0f / (1.0f + exp(-(sgn * sqrt(max(fabs(d), 1e-6f)))));

        uint vbase = tok_m * n;
        float ssg = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float gv = b2f[vbase + i] * gate;
            b4f[base + i] = gv;
            ssg = fma(gv, gv, ssg);
        }
        ssg = simd_sum(ssg);
        if (lane == 0u) sm3[warp] = ssg;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tg = (sm3[0]+sm3[1]) + (sm3[2]+sm3[3]) + (sm3[4]+sm3[5]) + (sm3[6]+sm3[7]);
        float scg = rsqrt(tg / float(n) + pc.f0);
        for (uint i = t; i < n; i += 256u) {
            b5f[base + i] = b4f[base + i] * scg * b3f[2u * hc_dim + wbase + i];
        }
        return;
    }

    if (op == Q4_OP_PLE_CONV_ADD) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint src_slot = b5u[1];
        uint n_slots  = max(b5u[2], 1u);
        uint rmode         = b5u[6];
        bool ro_verify     = (rmode & 0x20000000u) != 0u;
        bool replay_commit = (rmode & 0x40000000u) != 0u;
        bool state_only    = (rmode & 0x10000000u) != 0u;
        bool tree_mode     = (rmode & Q4_RMODE_TREE) != 0u;
        uint m_lim         = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
        uint so  = c * 9u;
        uint sso = src_slot * pc.a1 + so;
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        if (tree_mode && ro_verify) {
            if (state_only) return;
            uint p0 = b5u[8], p1 = (BATCH_M > 8u) ? b5u[13] : 0u;
            uint d0 = b5u[9], d1 = (BATCH_M > 8u) ? b5u[14] : 0u;
            #define Q4_NIB(lo, hi, idx) ((BATCH_M <= 8u) ? (((lo) >> ((idx) * 4u)) & 7u) : (((((idx) < 8u) ? (lo) : (hi)) >> (((idx) & 7u) * 4u)) & 15u))
            for (uint m = 0u; m < BATCH_M; ++m) {
                if (m < m_lim) {
                    float x = b0f[m * ch + c];
                    uint d = Q4_NIB(d0, d1, m);
                    float t0;
                    if (d < 9u) {
                        t0 = b2f[sso + d];
                    } else {
                        uint a = m;
                        for (uint st = 0u; st < 9u; ++st) { a = Q4_NIB(p0, p1, a); }
                        t0 = b0f[a * ch + c];
                    }
                    float t1;
                    if (d < 6u) {
                        t1 = b2f[sso + d + 3u];
                    } else {
                        uint a = m;
                        for (uint st = 0u; st < 6u; ++st) { a = Q4_NIB(p0, p1, a); }
                        t1 = b0f[a * ch + c];
                    }
                    float t2;
                    if (d < 3u) {
                        t2 = b2f[sso + d + 6u];
                    } else {
                        uint a = m;
                        for (uint st = 0u; st < 3u; ++st) { a = Q4_NIB(p0, p1, a); }
                        t2 = b0f[a * ch + c];
                    }
                    float acc = t0 * w0 + t1 * w1 + t2 * w2 + x * w3;
                    float co = acc / (1.0f + exp(-acc));
                    b4f[m * ch + c] += b3f[m * ch + c] + co;
                }
            }
            #undef Q4_NIB
            return;
        }
        if ((rmode & Q4_RMODE_MULTISLOT) != 0u) {
            for (uint m = 0u; m < m_lim; ++m) {
                uint sso_m = b5u[Q4_MS_SLOT_OFF + m] * pc.a1 + so;
                float a0 = b2f[sso_m + 0u], a1 = b2f[sso_m + 1u], a2 = b2f[sso_m + 2u];
                float a3 = b2f[sso_m + 3u], a4 = b2f[sso_m + 4u], a5 = b2f[sso_m + 5u];
                float a6 = b2f[sso_m + 6u], a7 = b2f[sso_m + 7u], a8 = b2f[sso_m + 8u];
                float x = b0f[m * ch + c];
                float acc = a0 * w0 + a3 * w1 + a6 * w2 + x * w3;
                float co = acc / (1.0f + exp(-acc));
                b4f[m * ch + c] += b3f[m * ch + c] + co;
                b2f[sso_m + 0u] = a1; b2f[sso_m + 1u] = a2; b2f[sso_m + 2u] = a3;
                b2f[sso_m + 3u] = a4; b2f[sso_m + 4u] = a5; b2f[sso_m + 5u] = a6;
                b2f[sso_m + 6u] = a7; b2f[sso_m + 7u] = a8; b2f[sso_m + 8u] = x;
            }
            return;
        }
        float h0 = b2f[sso + 0u], h1 = b2f[sso + 1u], h2 = b2f[sso + 2u];
        float h3 = b2f[sso + 3u], h4 = b2f[sso + 4u], h5 = b2f[sso + 5u];
        float h6 = b2f[sso + 6u], h7 = b2f[sso + 7u], h8 = b2f[sso + 8u];
        uint path_lo = (tree_mode && replay_commit) ? b5u[12] : 0u;
        uint path_hi = (tree_mode && replay_commit && BATCH_M > 8u) ? b5u[15] : 0u;
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            if (m < m_lim) {
                uint src_m = (tree_mode && replay_commit)
                    ? ((BATCH_M <= 8u) ? ((path_lo >> (m * 4u)) & 7u) : (((m < 8u ? path_lo : path_hi) >> ((m & 7u) * 4u)) & 15u))
                    : m;
                float x = b0f[src_m * ch + c];
                if (!state_only) {
                    float acc = h0 * w0 + h3 * w1 + h6 * w2 + x * w3;
                    float co = acc / (1.0f + exp(-acc));
                    b4f[m * ch + c] += b3f[m * ch + c] + co;
                }
                h0 = h1; h1 = h2; h2 = h3; h3 = h4; h4 = h5; h5 = h6; h6 = h7; h7 = h8; h8 = x;
                if (!ro_verify && !replay_commit) {
                    uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
                    uint dso = dst_slot * pc.a1 + so;
                    b2f[dso + 0u] = h0; b2f[dso + 1u] = h1; b2f[dso + 2u] = h2;
                    b2f[dso + 3u] = h3; b2f[dso + 4u] = h4; b2f[dso + 5u] = h5;
                    b2f[dso + 6u] = h6; b2f[dso + 7u] = h7; b2f[dso + 8u] = h8;
                }
            }
        }
        if (replay_commit) {
            b2f[sso + 0u] = h0; b2f[sso + 1u] = h1; b2f[sso + 2u] = h2;
            b2f[sso + 3u] = h3; b2f[sso + 4u] = h4; b2f[sso + 5u] = h5;
            b2f[sso + 6u] = h6; b2f[sso + 7u] = h7; b2f[sso + 8u] = h8;
        }
        return;
    }

    if (op == Q4_OP_GDN_CONV_SILU) {
        uint c = gid.x;
        uint ch = pc.a0;
        if (c >= ch) return;
        uint src_slot = b5u[1];
        uint n_slots  = max(b5u[2], 1u);
        uint rmode         = b5u[6];
        bool ro_verify     = (rmode & 0x20000000u) != 0u;
        bool replay_commit = (rmode & 0x40000000u) != 0u;
        bool tree_mode     = (rmode & Q4_RMODE_TREE) != 0u;
        uint m_lim         = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
        uint so  = pc.a1 + c * 3u;
        uint sso = src_slot * pc.a3 + so;
        float h0 = b2f[sso], h1 = b2f[sso + 1u], h2 = b2f[sso + 2u];
        uint wo = c * 4u;
        float w0 = b1f[wo], w1 = b1f[wo + 1u], w2 = b1f[wo + 2u], w3 = b1f[wo + 3u];
        if (tree_mode && ro_verify) {
            uint p0 = b5u[8], p1 = (BATCH_M > 8u) ? b5u[13] : 0u;
            uint d0 = b5u[9], d1 = (BATCH_M > 8u) ? b5u[14] : 0u;
            #define Q4_NIB(lo, hi, idx) ((BATCH_M <= 8u) ? (((lo) >> ((idx) * 4u)) & 7u) : (((((idx) < 8u) ? (lo) : (hi)) >> (((idx) & 7u) * 4u)) & 15u))
            for (uint m = 0u; m < m_lim; ++m) {
                float x = b0f[m * pc.a2 + c];
                uint d = Q4_NIB(d0, d1, m);
                float p0v, p1v, p2v;
                if (d == 0u) {
                    p0v = h0; p1v = h1; p2v = h2;
                } else if (d == 1u) {
                    uint a1 = Q4_NIB(p0, p1, m);
                    p0v = h1; p1v = h2; p2v = b0f[a1 * pc.a2 + c];
                } else if (d == 2u) {
                    uint a1 = Q4_NIB(p0, p1, m);
                    uint a2 = Q4_NIB(p0, p1, a1);
                    p0v = h2; p1v = b0f[a2 * pc.a2 + c]; p2v = b0f[a1 * pc.a2 + c];
                } else {
                    uint a1 = Q4_NIB(p0, p1, m);
                    uint a2 = Q4_NIB(p0, p1, a1);
                    uint a3 = Q4_NIB(p0, p1, a2);
                    p0v = b0f[a3 * pc.a2 + c]; p1v = b0f[a2 * pc.a2 + c]; p2v = b0f[a1 * pc.a2 + c];
                }
                float y = p0v * w0 + p1v * w1 + p2v * w2 + x * w3;
                b3f[m * ch + c] = y / (1.0f + exp(-y));
            }
            #undef Q4_NIB
            return;
        }
        if ((rmode & Q4_RMODE_MULTISLOT) != 0u) {
            for (uint m = 0u; m < m_lim; ++m) {
                uint sso_m = b5u[Q4_MS_SLOT_OFF + m] * pc.a3 + so;
                float a0 = b2f[sso_m], a1 = b2f[sso_m + 1u], a2 = b2f[sso_m + 2u];
                float x = b0f[m * pc.a2 + c];
                float y = a0 * w0 + a1 * w1 + a2 * w2 + x * w3;
                b3f[m * ch + c] = y / (1.0f + exp(-y));
                b2f[sso_m] = a1; b2f[sso_m + 1u] = a2; b2f[sso_m + 2u] = x;
            }
            return;
        }
        uint path_lo = (tree_mode && replay_commit) ? b5u[12] : 0u;
        uint path_hi = (tree_mode && replay_commit && BATCH_M > 8u) ? b5u[15] : 0u;
        for (uint m = 0u; m < m_lim; ++m) {
            uint src_m = (tree_mode && replay_commit)
                ? ((BATCH_M <= 8u) ? ((path_lo >> (m * 4u)) & 7u) : (((m < 8u ? path_lo : path_hi) >> ((m & 7u) * 4u)) & 15u))
                : m;
            float x = b0f[src_m * pc.a2 + c];
            float y = h0 * w0 + h1 * w1 + h2 * w2 + x * w3;
            b3f[m * ch + c] = y / (1.0f + exp(-y));
            h0 = h1; h1 = h2; h2 = x;
            if (!ro_verify && !replay_commit) {
                uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
                uint dso = dst_slot * pc.a3 + so;
                b2f[dso] = h0; b2f[dso + 1u] = h1; b2f[dso + 2u] = h2;
            }
        }
        if (replay_commit) {
            b2f[sso] = h0; b2f[sso + 1u] = h1; b2f[sso + 2u] = h2;
        }
        return;
    }

    if (op == Q4_OP_GDN_QK_NORM_GB) {
        uint wg = wg_id.x, tok_m = wg_id.y;
        uint nk = pc.a0, hd = pc.a1, nv = pc.a2;
        uint ba_tok = tok_m;
        if (pc.a4 != 0u) {
            uint rmode = b5u[6];
            uint m_lim = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
            if (tok_m >= m_lim) return;
            if ((rmode & (0x40000000u | Q4_RMODE_TREE)) == (0x40000000u | Q4_RMODE_TREE)) {
                ba_tok = (BATCH_M <= 8u)
                    ? ((b5u[12] >> (tok_m * 4u)) & 7u)
                    : (((tok_m < 8u ? b5u[12] : b5u[15]) >> ((tok_m & 7u) * 4u)) & 15u);
            }
        }
        if (wg < 2u * nk) {
            uint off = tok_m * pc.a3 + wg * hd;
            float v = (t < hd) ? b0f[off + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]);
            if (hd > 128u) tot += (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
            float inv = rsqrt(tot + pc.f0);
            if (t < hd) b0f[off + t] = v * inv;
        } else if (t < nv) {
            uint ba_in  = ba_tok * (2u * nv);
            uint ba_out = tok_m * (2u * nv);
            float b_raw = b1f[ba_in + t];
            float a_raw = b1f[ba_in + nv + t] + b2f[t];
            float sp = (a_raw > 20.0f) ? a_raw : log(1.0f + exp(a_raw));
            b4f[ba_out + t]      = b3f[t] * sp;
            b4f[ba_out + nv + t] = 1.0f / (1.0f + exp(-b_raw));
        }
        return;
    }

    if (op == Q4_OP_GDN_NORM_GATE_Q) {
        uint h = wg_id.x, tok_m = wg_id.y;
        uint hd = pc.a0, nv = pc.a1;
        uint d_off = (tok_m * nv + h) * hd;
        float v = (t < hd) ? b0f[d_off + t] : 0.0f;
        float ss = simd_sum(v * v);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]);
        if (hd > 128u) tot += (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
        float sc = rsqrt(tot / float(hd) + pc.f0);
        float y = 0.0f;
        if (t < hd) {
            float zv = b1f[tok_m * pc.a3 + pc.a2 + h * hd + t];
            float gate_v = ((pc.a4 & 1u) != 0u) ? (zv / (1.0f + exp(-zv))) : (1.0f / (1.0f + exp(-zv)));
            y = (v * sc * b2f[t]) * gate_v;
            if ((pc.a4 & 2u) != 0u) { b5f[d_off + t] = y; }
        }
        if ((pc.a4 & 4u) != 0u) {
            threadgroup float sm_wht[256];
            float wv = y;
            #pragma unroll
            for (uint st = 1u; st < 32u; st <<= 1u) {
                float o = simd_shuffle_xor(wv, st);
                wv = ((lane & st) == 0u) ? (wv + o) : (o - wv);
            }
            sm_wht[t] = wv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < hd) {
                uint base_w = warp & ~3u;
                uint sub_w = warp & 3u;
                float a0 = sm_wht[(base_w + 0u) * 32u + lane];
                float a1 = sm_wht[(base_w + 1u) * 32u + lane];
                float a2 = sm_wht[(base_w + 2u) * 32u + lane];
                float a3 = sm_wht[(base_w + 3u) * 32u + lane];
                float out_y = (sub_w == 0u) ? ((a0 + a1) + (a2 + a3))
                            : (sub_w == 1u) ? ((a0 - a1) + (a2 - a3))
                            : (sub_w == 2u) ? ((a0 + a1) - (a2 + a3))
                                            : ((a0 - a1) - (a2 - a3));
                uint g = (tok_m * nv + h) * (hd >> 5u) + warp;
                warp_quant_store(out_y * 0.08838834764831844f, lane, g, g, b3i, b4f);
            }
            return;
        }
        if (t < hd) {
            uint g = (tok_m * nv + h) * (hd >> 5u) + warp;
            warp_quant_store(y, lane, g, g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_ROUTER_TOP8) {
        bool fuse_dedup = (pc.a2 != 0u);
        uint gx_gu = pc.a2 >> 8u;
        uint gx_dn = pc.a2 >> 20u;
        if (!fuse_dedup && warp != 0u) return;
        uint tok_m = fuse_dedup ? warp : wg_id.y;
        uint ne = pc.a0, k_sel = pc.a1;
        if (!fuse_dedup || warp < BATCH_M) {
            // 256-expert models keep 8 experts per lane; Qwen3.8-Flash-Next has 512 (and picks 10).
            if (ne <= 256u) {
                router_top_k<8u>(tok_m, ne, k_sel, lane, b0f, b1u + pc.a3, b3u, b4f, pc.f0, pc.f1, pc.a4);
            } else {
                router_top_k<16u>(tok_m, ne, k_sel, lane, b0f, b1u + pc.a3, b3u, b4f, pc.f0, pc.f1, pc.a4);
            }
        }
        if (fuse_dedup) {
            sm_eid[t] = -1; // two `short` slots per word: 512 experts
            threadgroup short* eid_slot = reinterpret_cast<threadgroup short*>(sm_eid);
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            if (t == 0u) {
                uint uniq = 0u;
                uint stride = 2u + BATCH_M;
                uint total_s = BATCH_M * k_sel;
                for (uint s = 0u; s < total_s; ++s) {
                    uint eid = b3u[s];
                    int idx = eid_slot[eid];
                    if (idx < 0) {
                        uint u = uniq++;
                        eid_slot[eid] = short(u);
                        uint ub = 1u + u * stride;
                        b5u[ub + 0u] = eid;
                        b5u[ub + 1u] = 1u;
                        b5u[ub + 2u] = s;
                    } else {
                        uint ub = 1u + uint(idx) * stride;
                        uint c  = b5u[ub + 1u];
                        b5u[ub + 2u + c] = s;
                        b5u[ub + 1u] = c + 1u;
                    }
                }
                b5u[0] = uniq;
                if (gx_gu != 0u) {
                    b2u[0] = gx_gu & 0xFFFu;
                    b2u[1] = uniq;
                    b2u[2] = 1u;
                    b2u[4] = gx_dn & 0xFFFu;
                    b2u[5] = uniq;
                    b2u[6] = 1u;
                }
            }
        }
        return;
    }

    if (op == Q4_OP_ROUTER_DEDUP) {
        sm_eid[t] = -1; // two `short` slots per word: 512 experts
        threadgroup short* eid_slot = reinterpret_cast<threadgroup short*>(sm_eid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0u) {
            uint uniq = 0u;
            uint stride = 2u + BATCH_M;
            for (uint s = 0u; s < pc.a0; ++s) {
                uint eid = b0u[s];
                int idx = eid_slot[eid];
                if (idx < 0) {
                    uint u = uniq++;
                    eid_slot[eid] = short(u);
                    uint ub = 1u + u * stride;
                    b1u[ub + 0u] = eid;
                    b1u[ub + 1u] = 1u;
                    b1u[ub + 2u] = s;
                } else {
                    uint ub = 1u + uint(idx) * stride;
                    uint c  = b1u[ub + 1u];
                    b1u[ub + 2u + c] = s;
                    b1u[ub + 1u] = c + 1u;
                }
            }
            b1u[0] = uniq;
        }
        return;
    }

    if (op == Q4_OP_SWIGLU_Q) {
        uint g = wg_id.x * 8u + warp;
        uint slot = wg_id.y;
        float y = 0.0f;
        if (g < pc.a1) {
            uint i = g * 32u + lane;
            float gv, uv;
            if (pc.a2 != 0u) {
                uint base = slot * (2u * pc.a0);
                gv = b0f[base + i];
                uv = b0f[base + pc.a0 + i];
            } else {
                uint off = slot * pc.a0 + i;
                gv = b0f[off];
                uv = b1f[off];
            }
            y = (gv / (1.0f + exp(-gv))) * uv;
            if (pc.a3 != 0u) { b2f[slot * pc.a0 + i] = y; }
        }
        if (pc.a4 != 0u) {
            threadgroup float sm_wht[256];
            float wv = y;
            #pragma unroll
            for (uint st = 1u; st < 32u; st <<= 1u) {
                float o = simd_shuffle_xor(wv, st);
                wv = ((lane & st) == 0u) ? (wv + o) : (o - wv);
            }
            sm_wht[t] = wv;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (g < pc.a1) {
                uint base_w = warp & ~3u;
                uint sub_w = warp & 3u;
                float a0 = sm_wht[(base_w + 0u) * 32u + lane];
                float a1 = sm_wht[(base_w + 1u) * 32u + lane];
                float a2 = sm_wht[(base_w + 2u) * 32u + lane];
                float a3 = sm_wht[(base_w + 3u) * 32u + lane];
                float out_y = (sub_w == 0u) ? ((a0 + a1) + (a2 + a3))
                            : (sub_w == 1u) ? ((a0 - a1) + (a2 - a3))
                            : (sub_w == 2u) ? ((a0 + a1) - (a2 + a3))
                                            : ((a0 - a1) - (a2 - a3));
                uint qblk = slot * pc.a1 + g;
                warp_quant_store(out_y * 0.08838834764831844f, lane, qblk, qblk, b3i, b4f);
            }
            return;
        }
        if (g >= pc.a1) return;
        uint qblk = slot * pc.a1 + g;
        warp_quant_store(y, lane, qblk, qblk, b3i, b4f);
        return;
    }

    if (op == Q4_OP_MOE_SHEXP_COMBINE) {
        uint tok_m = wg_id.y;
        uint n = pc.a0, k_exp = pc.a1, hc = pc.a2;
        uint cbase = tok_m * n;
        float gdot = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            gdot = fma(b2f[cbase + i], b3f[i], gdot);
        }
        gdot = simd_sum(gdot);
        if (lane == 0u) sm0[warp] = gdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = 1.0f / (1.0f + exp(-((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]))));

        float iw0 = b4f[tok_m * hc + 0u];
        float iw1 = (hc > 1u) ? b4f[tok_m * hc + 1u] : 0.0f;
        float iw2 = (hc > 2u) ? b4f[tok_m * hc + 2u] : 0.0f;
        float iw3 = (hc > 3u) ? b4f[tok_m * hc + 3u] : 0.0f;
        uint rbase = tok_m * hc * n;
        uint dbase = tok_m * k_exp * n;
        for (uint i = t; i < n; i += 256u) {
            float acc = sh_g * b1f[cbase + i];
            for (uint e = 0u; e < k_exp; ++e) {
                acc += b0f[dbase + e * n + i];
            }
            b5f[rbase + i] += acc * iw0;
            if (hc > 1u) b5f[rbase + n + i] += acc * iw1;
            if (hc > 2u) b5f[rbase + 2u * n + i] += acc * iw2;
            if (hc > 3u) b5f[rbase + 3u * n + i] += acc * iw3;
        }
        return;
    }

    if (op == Q4_OP_MTP_PREP_Q) {
        uint s = wg_id.x;
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint hc = max(pc.a1, 1u);
        uint ms = tok_m * hc + s;
        uint ebase = tok_m * n;
        uint sbase = s * n;
        uint hbase = ms * n;
        float sse = 0.0f, ssh = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float ev = b0f[ebase + i], hv = b1f[hbase + i];
            sse = fma(ev, ev, sse);
            ssh = fma(hv, hv, ssh);
        }
        sse = simd_sum(sse);
        ssh = simd_sum(ssh);
        if (lane == 0u) { sm0[warp] = sse; sm1[warp] = ssh; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sce = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        float sch = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = ms * (2u * n_grp);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float ye = b0f[ebase + i] * sce * b2f[i];
            float yh = b1f[hbase + i] * sch * b2f[n + sbase + i];
            if (pc.a2 != 0u) {
                b5f[ms * (2u * n) + i] = ye;
                b5f[ms * (2u * n) + n + i] = yh;
            }
            warp_quant_store(ye, lane, g_base + g, g_base + g, b3i, b4f);
            warp_quant_store(yh, lane, g_base + n_grp + g, g_base + n_grp + g, b3i, b4f);
        }
        return;
    }

    if (op == Q4_OP_HC_COMBINE_NORM_Q) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, hc = pc.a1;
        uint base  = (tok_m * hc + s) * n;
        uint sbase = tok_m * n;
        uint wbase = s * n;
        float iw = b2f[tok_m * hc + s];
        uint n_grp = n >> 5u;
        uint g_base = (tok_m * hc + s) * n_grp;
        if (n == 2048u) {
            float rv[8];
            float ss = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint i = (warp + k * 8u) * 32u + lane;
                float v = fma(b1f[sbase + i], iw, b0f[base + i]);
                b0f[base + i] = v;
                rv[k] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) * (1.0f / 2048.0f) + pc.f0);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint g = warp + k * 8u;
                uint i = g * 32u + lane;
                float y = rv[k] * sc * b3f[wbase + i];
                if (pc.a3 == 0u) b4f[base + i] = y;
                warp_quant_store(y, lane, g_base + g, g_base + g, b5i, b6f);
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = fma(b1f[sbase + i], iw, b0f[base + i]);
            b0f[base + i] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b3f[wbase + i];
            if (pc.a3 == 0u) b4f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b5i, b6f);
        }
        return;
    }

    if (op == Q4_OP_RMS_NORM_Q) {
        uint tok_m = wg_id.y;
        uint n = pc.a0;
        uint base = tok_m * n;
        if (pc.a2 != 0u) {
            for (uint i = t; i < n; i += 256u) {
                b0f[base + i] += b5f[base + i];
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i];
            if (pc.a1 != 0u) {
                v += b5f[base + i];
                b0f[base + i] = v;
            }
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        uint g_base = tok_m * n_grp;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[base + i] * sc * b1f[i];
            b2f[base + i] = y;
            warp_quant_store(y, lane, g_base + g, g_base + g, b3i, b4f);
        }
        return;
    }

    // 17: DFlash2 2-tap grouped dynamic causal conv (side=0: F16->F16; side=1: F32->res_add(+optional RMSNorm->F16)).
    // Dispatch: (M, 1, 1), 256 threads.
    // b0=x_in (F16 [M, H] when side==0; F32 [M, H] when side==1), b1=conv_base [2, kern, H] F32,
    // b2=dyn_k [M, 2*kern*ng] F32, b3=residual [M, H] F32, b4=norm_w [H] F32, b5=out_f16 [M, H] F16.
    // Push: a0=H, a1=kern(2), a2=group_size(16), a3=side(0|1), a4=has_norm(0|1), f0=eps.
    if (op == Q4_OP_DF2_CONV) {
        uint tok = wg_id.x;
        uint h = pc.a0, kern = pc.a1, gsz = pc.a2, side = pc.a3, has_norm = pc.a4;
        uint ng = h / gsz;
        uint dyn_stride = 2u * kern * ng;
        device const float* base_side = b1f + side * kern * h;
        device const float* dyn_t = b2f + tok * dyn_stride + side * kern * ng;
        device const half* x_h = reinterpret_cast<device const half*>(b0f);
        device half* out_h = reinterpret_cast<device half*>(b5f);

        float ss = 0.0f;
        for (uint c = t; c < h; c += 256u) {
            uint grp = c / gsz;
            float acc = 0.0f;
            for (uint tap = 0u; tap < kern; ++tap) {
                if (tok >= tap) {
                    float xv = (side == 0u) ? float(x_h[(tok - tap) * h + c]) : b0f[(tok - tap) * h + c];
                    float kv = base_side[tap * h + c] + dyn_t[tap * ng + grp];
                    acc = fma(kv, xv, acc);
                }
            }
            if (side == 1u) {
                acc += b3f[tok * h + c];
                b3f[tok * h + c] = acc;
                ss = fma(acc, acc, ss);
            } else {
                out_h[tok * h + c] = half(acc);
            }
        }
        if (side == 1u && has_norm != 0u) {
            ss = simd_sum(ss);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]);
            float rrms = rsqrt(tot / float(h) + pc.f0);
            for (uint c = t; c < h; c += 256u) {
                out_h[tok * h + c] = half(b3f[tok * h + c] * rrms * b4f[c]);
            }
        }
        return;
    }

    // 18: DFlash2 KV context commit (`k_raw [count, nkv*hd]`, `v_raw [count, nkv*hd]` -> `k_ring`/`v_ring` [win, nkv*hd] F16).
    // Dispatch: (nkv, count, 1), 256 threads.
    // b0=k_raw F32, b1=v_raw F32, b2=k_norm [hd] F32, b3=k_ring F16, b4=v_ring F16, b5=frame ([start_pos, ...]).
    // Push: a0=use_frame(0|1), a1=nkv, a2=hd(128), a3=win(2048), a4=start_pos_imm, f0=eps, f1=rope_theta.
    if (op == Q4_OP_DF2_KV_COMMIT) {
        threadgroup float s_k[256];
        uint kh = wg_id.x;
        uint row = wg_id.y;
        uint nkv = pc.a1, hd = pc.a2, win = pc.a3;
        bool dyn_pos = (pc.a0 & 1u) != 0u;
        bool normal_rope = (pc.a0 & 2u) != 0u;
        uint start_pos = dyn_pos ? b5u[0] : pc.a4;
        if (dyn_pos && start_pos == 0xFFFFFFFFu) return;
        if ((pc.a0 & 4u) != 0u && row >= b5u[1]) return;
        uint pos = start_pos + row;
        uint slot = pos % win;
        uint kv_off = (row * nkv + kh) * hd;
        float kv = (t < hd) ? b0f[kv_off + t] : 0.0f;
        float ss = simd_sum(kv * kv);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rrms = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3])) / float(hd) + pc.f0);
        if (t < hd) s_k[t] = kv * rrms * b2f[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device half* kr = reinterpret_cast<device half*>(b3f) + (slot * nkv + kh) * hd;
        device half* vr = reinterpret_cast<device half*>(b4f) + (slot * nkv + kh) * hd;
        uint hf = hd >> 1u;
        if (t < hf) {
            float ang = float(pos) * pow(pc.f1, -2.0f * float(t) / float(hd));
            float cs = cos(ang), sn = sin(ang);
            if (normal_rope) {
                kr[2u * t]      = half(fma(s_k[2u * t], cs, -s_k[2u * t + 1u] * sn));
                kr[2u * t + 1u] = half(fma(s_k[2u * t], sn,  s_k[2u * t + 1u] * cs));
            } else {
                kr[t]      = half(fma(s_k[t], cs, -s_k[t + hf] * sn));
                kr[t + hf] = half(fma(s_k[t], sn,  s_k[t + hf] * cs));
            }
        }
        if (t < hd) {
            vr[t] = half(b1f[kv_off + t]);
        }
        return;
    }

    if (op == Q4_OP_DF2_ATTN_PREP) {
        threadgroup float s_v[256];
        uint blk = wg_id.x;
        uint row = wg_id.y;
        uint nh = pc.a0, nkv = pc.a1, hd = pc.a2;
        bool normal_rope = (pc.a3 & 1u) != 0u;
        uint bs = (pc.a4 != 0u) ? pc.a4 : 8u;
        uint pos = b5u[0] + row;
        uint hf = hd >> 1u;
        if (blk < nh) {
            uint q_off = (row * nh + blk) * hd;
            float v = (t < hd) ? b0f[q_off + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rrms = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3])) / float(hd) + pc.f0);
            if (t < hd) s_v[t] = v * rrms * b3f[t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < hf) {
                float ang = float(pos) * pow(pc.f1, -2.0f * float(t) / float(hd));
                float cs = cos(ang), sn = sin(ang);
                if (normal_rope) {
                    b0f[q_off + 2u * t]      = fma(s_v[2u * t], cs, -s_v[2u * t + 1u] * sn);
                    b0f[q_off + 2u * t + 1u] = fma(s_v[2u * t], sn,  s_v[2u * t + 1u] * cs);
                } else {
                    b0f[q_off + t]      = fma(s_v[t], cs, -s_v[t + hf] * sn);
                    b0f[q_off + t + hf] = fma(s_v[t], sn,  s_v[t + hf] * cs);
                }
            }
        } else {
            uint kh = blk - nh;
            uint kv_off = (row * nkv + kh) * hd;
            float v = (t < hd) ? b1f[kv_off + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm0[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float rrms = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3])) / float(hd) + pc.f0);
            if (t < hd) s_v[t] = v * rrms * b3f[hd + t];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint noise_stride = bs * nkv * hd;
            device half* kn = reinterpret_cast<device half*>(b4f) + kv_off;
            device half* vn = reinterpret_cast<device half*>(b4f) + noise_stride + kv_off;
            if (t < hf) {
                float ang = float(pos) * pow(pc.f1, -2.0f * float(t) / float(hd));
                float cs = cos(ang), sn = sin(ang);
                if (normal_rope) {
                    kn[2u * t]      = half(fma(s_v[2u * t], cs, -s_v[2u * t + 1u] * sn));
                    kn[2u * t + 1u] = half(fma(s_v[2u * t], sn,  s_v[2u * t + 1u] * cs));
                } else {
                    kn[t]      = half(fma(s_v[t], cs, -s_v[t + hf] * sn));
                    kn[t + hf] = half(fma(s_v[t], sn,  s_v[t + hf] * cs));
                }
            }
            if (t < hd) {
                vn[t] = half(b2f[kv_off + t]);
            }
        }
        return;
    }

    // 20: DFlash2 sliding-window ring attention (`[ctx_ring | noise]` -> `attn_out_f16 [bs, nh*hd]`).
    // - `BATCH_M == 1`: `(nkv, bs, 1)`, 256 threads (GQA warps per KV head).
    // - `BATCH_M == 8` (`SPLIT_RING`): `(nh, bs, 1)`, 256 threads (8 KV-stripe warps per query head -> 8x core occupancy!).
    if (op == Q4_OP_DF2_ATTN_RING) {
        constexpr bool SPLIT_RING = (BATCH_M == 8u);
        threadgroup float4 ring_acc[SPLIT_RING ? 256u : 1u];
        uint nh = pc.a0, nkv = pc.a1, hd = pc.a2, win = pc.a3, bs = pc.a4;
        uint gqa = nh / nkv;
        if (!SPLIT_RING && warp >= gqa) return;
        uint qh = SPLIT_RING ? wg_id.x : (wg_id.x * gqa + warp);
        uint kh = SPLIT_RING ? (qh / gqa) : wg_id.x;
        uint stripe = SPLIT_RING ? warp : 0u;
        uint step_p = SPLIT_RING ? 8u : 1u;
        uint row = wg_id.y;
        uint ctx_len = b5u[0];
        uint q_pos = ctx_len + row;
        uint win_lo = (q_pos + 1u > win) ? (q_pos + 1u - win) : 0u;
        float scale = rsqrt(float(hd)) * M_LOG2E_F;

        device const float4* qp = reinterpret_cast<device const float4*>(b0f + (row * nh + qh) * hd);
        float4 qr = qp[lane] * scale; // 32 lanes * 4 = 128 dims!
        float4 acc = float4(0.0f);
        float rmax = -3.4e38f;
        float rsum = 0.0f;

        device const half4* kr_all = reinterpret_cast<device const half4*>(b1f);
        device const half4* vr_all = reinterpret_cast<device const half4*>(b2f);
        uint hd4 = hd >> 2u;
        for (uint p = win_lo + stripe; p < ctx_len; p += step_p) {
            uint sl = p % win;
            uint off4 = (sl * nkv + kh) * hd4 + lane;
            float4 kv = float4(kr_all[off4]);
            float4 vv = float4(vr_all[off4]);
            float dp = simd_sum(dot(qr, kv));
            float nm = max(rmax, dp);
            float al = (rmax > -1e30f) ? exp2(rmax - nm) : 0.0f;
            float w  = exp2(dp - nm);
            rsum = fma(rsum, al, w);
            rmax = nm;
            acc = fma(acc, al, vv * w);
        }

        uint noise_stride4 = (bs * nkv * hd) >> 2u;
        device const half4* kn_all = reinterpret_cast<device const half4*>(b3f);
        device const half4* vn_all = kn_all + noise_stride4;
        uint visible = (pc.f0 != 0.0f) ? bs : (row + 1u);
        for (uint jn = stripe; jn < visible; jn += step_p) {
            uint off4 = (jn * nkv + kh) * hd4 + lane;
            float4 kv = float4(kn_all[off4]);
            float4 vv = float4(vn_all[off4]);
            float dp = simd_sum(dot(qr, kv));
            float nm = max(rmax, dp);
            float al = (rmax > -1e30f) ? exp2(rmax - nm) : 0.0f;
            float w  = exp2(dp - nm);
            rsum = fma(rsum, al, w);
            rmax = nm;
            acc = fma(acc, al, vv * w);
        }

        if (SPLIT_RING) {
            ring_acc[t] = acc;
            if (lane == 0u) { sm0[warp] = rmax; sm1[warp] = rsum; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp != 0u) return;
            float peak = max(max(max(sm0[0], sm0[1]), max(sm0[2], sm0[3])),
                             max(max(sm0[4], sm0[5]), max(sm0[6], sm0[7])));
            float4 total = float4(0.0f);
            rsum = 0.0f;
            for (uint w = 0u; w < 8u; ++w) {
                float wt = (sm0[w] > -1e30f) ? exp2(sm0[w] - peak) : 0.0f;
                total = fma(ring_acc[w * 32u + lane], wt, total);
                rsum  = fma(sm1[w], wt, rsum);
            }
            acc = total;
        }

        float inv = (rsum > 0.0f) ? (1.0f / rsum) : 0.0f;
        device half4* out4 = reinterpret_cast<device half4*>(b4f) + (row * nh + qh) * hd4;
        out4[lane] = half4(acc * inv);
        return;
    }

    // 21: DFlash2 parallel Top-16 extraction per proposal step (`logits [steps, sl_len]` -> `top_vals [steps, 16]`, `top_ids [steps, 16]`).
    // - `pc.a4 == 0`: Legacy 1-stage `(steps, 1, 1)`.
    // - `pc.a4 > 1 && (pc.a4 & 0x80000000) == 0`: Stage 0 single-DRAM-pass register-cached partition Top-K `(steps, n_parts, 1)` -> `b4f`, `b5u`.
    // - `(pc.a4 & 0x80000000) != 0`: Stage 1 register-cached merge `(steps, 1, 1)` from `b4f`, `b5u` -> `b2f`, `b3u`.
    if (op == Q4_OP_DF2_TOPK16) {
        threadgroup float s_val[8];
        threadgroup uint  s_idx[8];
        threadgroup uint  s_picked[16];
        uint step = wg_id.x;
        uint n = pc.a0, K = pc.a1, has_sl = pc.a2, row_off = pc.a3, mode_a4 = pc.a4;

        if (mode_a4 != 0u) {
            bool is_reduce = (mode_a4 & 0x80000000u) != 0u;
            uint n_parts   = mode_a4 & 0x7FFFFFFFu;
            float rv[8];
            uint  ri[8];
            if (!is_reduce) {
                uint part = wg_id.y;
                uint p_stride = n_parts * 256u;
                device const float* row = b0f + (step + row_off) * n;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint idx = part * 256u + t + s * p_stride;
                    rv[s] = (idx < n) ? row[idx] : -3.4e38f;
                    ri[s] = idx;
                }
                uint pout_base = (step * n_parts + part) * K;
                for (uint k = 0u; k < K; ++k) {
                    float best_v = -3.4e38f;
                    uint  best_i = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (rv[s] > best_v || (rv[s] == best_v && ri[s] < best_i)) {
                            best_v = rv[s];
                            best_i = ri[s];
                        }
                    }
                    float wm = simd_max(best_v);
                    uint  wi = simd_min((best_v == wm) ? best_i : 0xFFFFFFFFu);
                    if (lane == 0u) { s_val[warp] = wm; s_idx[warp] = wi; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (t == 0u) {
                        float gv = -3.4e38f;
                        uint  gi = 0u;
                        for (uint w = 0u; w < 8u; ++w) {
                            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                                gv = s_val[w];
                                gi = s_idx[w];
                            }
                        }
                        s_picked[0] = gi;
                        b4f[pout_base + k] = gv;
                        b5u[pout_base + k] = gi;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint win_gi = s_picked[0];
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (ri[s] == win_gi) { rv[s] = -3.4e38f; }
                    }
                }
                return;
            } else {
                uint m_cand = n_parts * K;
                uint c_base = step * m_cand;
                #pragma unroll
                for (uint s = 0u; s < 8u; ++s) {
                    uint c = t + s * 256u;
                    rv[s] = (c < m_cand) ? b4f[c_base + c] : -3.4e38f;
                    ri[s] = (c < m_cand) ? b5u[c_base + c] : 0xFFFFFFFFu;
                }
                for (uint k = 0u; k < K; ++k) {
                    float best_v = -3.4e38f;
                    uint  best_i = 0xFFFFFFFFu;
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (rv[s] > best_v || (rv[s] == best_v && ri[s] < best_i)) {
                            best_v = rv[s];
                            best_i = ri[s];
                        }
                    }
                    float wm = simd_max(best_v);
                    uint  wi = simd_min((best_v == wm) ? best_i : 0xFFFFFFFFu);
                    if (lane == 0u) { s_val[warp] = wm; s_idx[warp] = wi; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (t == 0u) {
                        float gv = -3.4e38f;
                        uint  gi = 0u;
                        for (uint w = 0u; w < 8u; ++w) {
                            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                                gv = s_val[w];
                                gi = s_idx[w];
                            }
                        }
                        s_picked[0] = gi;
                        b2f[step * K + k] = gv * pc.f0;
                        b3u[step * K + k] = (has_sl != 0u && gi < n) ? b1u[gi] : gi;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint win_gi = s_picked[0];
                    #pragma unroll
                    for (uint s = 0u; s < 8u; ++s) {
                        if (ri[s] == win_gi) { rv[s] = -3.4e38f; }
                    }
                }
                return;
            }
        }

        device const float* row = b0f + (step + row_off) * n;

        for (uint k = 0u; k < K; ++k) {
            float best_v = -3.4e38f;
            uint  best_i = 0xFFFFFFFFu;
            for (uint i = t; i < n; i += 256u) {
                bool skip = false;
                for (uint p = 0u; p < k; ++p) {
                    if (i == s_picked[p]) { skip = true; break; }
                }
                if (!skip) {
                    float v = row[i];
                    if (v > best_v || (v == best_v && i < best_i)) {
                        best_v = v;
                        best_i = i;
                    }
                }
            }
            for (ushort mask = 16u; mask > 0u; mask >>= 1u) {
                float ov = simd_shuffle_xor(best_v, mask);
                uint  oi = simd_shuffle_xor(best_i, mask);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                s_val[warp] = best_v;
                s_idx[warp] = best_i;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                float gv = -3.4e38f;
                uint  gi = 0u;
                for (uint w = 0u; w < 8u; ++w) {
                    if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) {
                        gv = s_val[w];
                        gi = s_idx[w];
                    }
                }
                s_picked[k] = gi;
                b2f[step * K + k] = gv * pc.f0;
                b3u[step * K + k] = (has_sl != 0u) ? b1u[gi] : gi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // 22: Pack one trunk tap (`src [N, H]` F32 when a3==0, or F16 when a3==1) into `taps_f16 [N, total_tap_dim]` F16.
    // Dispatch: ((H / 2 + 255) / 256, N, 1), 256 threads.
    // b0=src, b1=taps_f16. Push: a0=H, a1=total_tap_dim (5*H), a2=tap_col_off (tap_idx*H), a3=src_is_f16.
    if (op == Q4_OP_PACK_TAP_F16) {
        uint p2 = gid.x;
        uint tok = wg_id.y;
        uint h2 = pc.a0 >> 1u;
        if (p2 >= h2) return;
        uint dst_u = tok * (pc.a1 >> 1u) + (pc.a2 >> 1u) + p2;
        if (pc.a3 != 0u) {
            b1u[dst_u] = b0u[tok * h2 + p2];
        } else {
            uint s = tok * pc.a0 + p2 * 2u;
            b1u[dst_u] = as_type<uint>(half2(half(b0f[s]), half(b0f[s + 1u])));
        }
        return;
    }

    // 23: DFlash2 SwiGLU (`gate_f32 [N, inter]`, `up_f32 [N, inter]` -> `mid_f16 [N, inter]`, clamped to finite FP16).
    // Dispatch: ((N * inter / 2 + 255) / 256, 1, 1), 256 threads.
    // b0=gate_f32, b1=up_f32, b2=mid_f16. Push: a0=N*inter/2.
    if (op == Q4_OP_DF2_SWIGLU_F16) {
        uint p2 = gid.x;
        if (p2 >= pc.a0) return;
        float g0 = b0f[p2 * 2u], g1 = b0f[p2 * 2u + 1u];
        float u0 = b1f[p2 * 2u], u1 = b1f[p2 * 2u + 1u];
        float v0 = clamp((g0 / (1.0f + exp(-g0))) * u0, -65504.0f, 65504.0f);
        float v1 = clamp((g1 / (1.0f + exp(-g1))) * u1, -65504.0f, 65504.0f);
        reinterpret_cast<device uint*>(b2f)[p2] = as_type<uint>(half2(half(v0), half(v1)));
        return;
    }

    // 24: DFlash2 fused block-8 init (`[anchor_embed, mask_embed x 7]` -> `block_res_f32 [8, H]` + `RMSNorm -> block_norm_f16 [8, H]`).
    // Dispatch: (8, 1, 1), 256 threads.
    // b0=anchor_embed_f32 [H] F32, b1=mask_embed_f32 [H] F32, b2=layer0_attn_norm [H] F32,
    // b3=block_res_f32 [8, H] F32, b4=block_norm_f16 [8, H] F16.
    // Push: a0=H, f0=eps.
    if (op == Q4_OP_DF2_INIT_BLOCK) {
        uint row = wg_id.x;
        uint h = pc.a0;
        device half* norm_out = reinterpret_cast<device half*>(b4f) + row * h;
        float ss = 0.0f;
        for (uint c = t; c < h; c += 256u) {
            float v = (row == 0u) ? b0f[c] : b1f[c];
            b3f[row * h + c] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm0[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float rrms = rsqrt(((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7])) / float(h) + pc.f0);
        for (uint c = t; c < h; c += 256u) {
            norm_out[c] = half(b3f[row * h + c] * rrms * b2f[c]);
        }
        return;
    }

    if (op == Q4_OP_F16_TO_Q8) {
        uint K = pc.a0;
        uint row = wg_id.y;
        uint idx = wg_id.x * 256u + t;
        uint g_off = row * K + idx;
        half2 v2 = as_type<half2>(b0u[g_off >> 1u]);
        float val = float(((idx & 1u) == 0u) ? v2.x : v2.y);
        float amax = simd_max(fabs(val));
        float d = amax / 127.0f;
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = clamp(int(rint(val * inv)), -127, 127);
        int q1 = simd_shuffle_xor(q, 1u);
        int q2 = simd_shuffle_xor(q, 2u);
        int q3 = simd_shuffle_xor(q1, 2u);
        uint nq = K >> 5u;
        uint qblk = row * nq + (wg_id.x << 3u) + warp;
        if ((lane & 3u) == 0u) {
            uint packed = (uint(q) & 0xFFu)
                        | ((uint(q1) & 0xFFu) << 8u)
                        | ((uint(q2) & 0xFFu) << 16u)
                        | ((uint(q3) & 0xFFu) << 24u);
            b1u[qblk * 8u + (lane >> 2u)] = packed;
        }
        if (pc.a1 != 0u) {
            int qsum = q;
            qsum += simd_shuffle_xor(qsum, 16u);
            qsum += simd_shuffle_xor(qsum, 8u);
            qsum += simd_shuffle_xor(qsum, 4u);
            qsum += simd_shuffle_xor(qsum, 2u);
            qsum += simd_shuffle_xor(qsum, 1u);
            if (lane == 0u) {
                b2f[qblk * 2u]      = d;
                b2f[qblk * 2u + 1u] = d * float(qsum);
            }
        } else {
            if (lane == 0u) { b2f[qblk] = d; }
        }
        return;
    }

    if (op == Q4_OP_MOE_COMBINE_NORM_Q) {
        uint s = wg_id.x, tok_m = wg_id.y;
        uint n = pc.a0, k_exp = pc.a1, hc = pc.a2;
        uint cbase = tok_m * n;
        float gdot = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            gdot = fma(b2f[cbase + i], b3f[i], gdot);
        }
        gdot = simd_sum(gdot);
        if (lane == 0u) sm0[warp] = gdot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sh_g = 1.0f / (1.0f + exp(-((sm0[0]+sm0[1]) + (sm0[2]+sm0[3]) + (sm0[4]+sm0[5]) + (sm0[6]+sm0[7]))));
        float iw = b4f[tok_m * hc + s];
        uint base = (tok_m * hc + s) * n;
        uint wbase = s * n;
        uint dbase = tok_m * k_exp * n;
        uint n_grp = n >> 5u;
        uint g_base = (tok_m * hc + s) * n_grp;
        if (n == 2048u) {
            float rv[8];
            float ss = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint i = (warp + k * 8u) * 32u + lane;
                float acc = sh_g * b1f[cbase + i];
                for (uint e = 0u; e < k_exp; ++e) {
                    acc += b0f[dbase + e * n + i];
                }
                float v = fma(acc, iw, b5f[base + i]);
                b5f[base + i] = v;
                rv[k] = v;
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0u) sm1[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) * (1.0f / 2048.0f) + pc.f0);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint g = warp + k * 8u;
                uint i = g * 32u + lane;
                float y = rv[k] * sc * b6f[wbase + i];
                if (pc.a3 == 0u) { b7f[base + i] = y; }
                warp_quant_store(y, lane, g_base + g, g_base + g, b8i, b9f);
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float acc = sh_g * b1f[cbase + i];
            for (uint e = 0u; e < k_exp; ++e) {
                acc += b0f[dbase + e * n + i];
            }
            float v = fma(acc, iw, b5f[base + i]);
            b5f[base + i] = v;
            ss = fma(v, v, ss);
        }
        ss = simd_sum(ss);
        if (lane == 0u) sm1[warp] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt(((sm1[0]+sm1[1]) + (sm1[2]+sm1[3]) + (sm1[4]+sm1[5]) + (sm1[6]+sm1[7])) / float(n) + pc.f0);
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b5f[base + i] * sc * b6f[wbase + i];
            if (pc.a3 == 0u) { b7f[base + i] = y; }
            warp_quant_store(y, lane, g_base + g, g_base + g, b8i, b9f);
        }
        return;
    }

    if (op == Q4_OP_WHT128_Q8) {
        // Normalized 128-point WHT + Q8_0 quantization (FP32 [M, K] -> Q8_0 [M, K], sa [M, K/32]).
        // 1 warp (32 lanes x 4 floats) per 128-element block; 8 warps/WG = 1024 elements/WG.
        // Zero threadgroup memory, zero barriers. b0f=x_f32, b1i=out_q8, b2f=out_sa, pc.a0=K.
        uint blk128 = wg_id.x * 8u + warp;
        uint n_blk128 = pc.a0 >> 7u;
        if (blk128 >= n_blk128) return;
        uint tok = wg_id.y;
        uint base4 = tok * (pc.a0 >> 2u) + blk128 * 32u + lane;
        float4 v = reinterpret_cast<device const float4*>(b0f)[base4];
        v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
        v = float4(v.x + v.z, v.y + v.w, v.x - v.z, v.y - v.w);
        #pragma unroll
        for (uint st = 1u; st < 32u; st <<= 1u) {
            float4 o = simd_shuffle_xor(v, st);
            v = ((lane & st) == 0u) ? (v + o) : (o - v);
        }
        v *= 0.08838834764831844f;
        float4 av = fabs(v);
        float amax = max(max(av.x, av.y), max(av.z, av.w));
        amax = max(amax, simd_shuffle_xor(amax, 1u));
        amax = max(amax, simd_shuffle_xor(amax, 2u));
        amax = max(amax, simd_shuffle_xor(amax, 4u));
        float d = amax * (1.0f / 127.0f);
        float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        char4 q4 = char4(clamp(int4(rint(v * inv)), -127, 127));
        reinterpret_cast<device char4*>(b1f)[base4] = q4;
        if ((lane & 7u) == 0u) {
            b2f[tok * (pc.a0 >> 5u) + blk128 * 4u + (lane >> 3u)] = d;
        }
        return;
    }

    if (op == Q4_OP_TREE_COMPACT_KV) {
        uint rmode = b5u[6];
        if ((rmode & (0x40000000u | Q4_RMODE_TREE)) != (0x40000000u | Q4_RMODE_TREE)) return;
        uint n_kept = rmode & 0xFFu;
        uint path_lo = b5u[12];
        uint path_hi = (BATCH_M > 8u) ? b5u[15] : 0u;
        uint wg = wg_id.x;
        if (wg < pc.a0) {
            uint pos0 = b5u[0];
            uint layer_base = wg * pc.a1 * pc.a2;
            for (uint k = 1u; k < n_kept; ++k) {
                uint src_s = (BATCH_M <= 8u)
                    ? ((path_lo >> (k * 4u)) & 7u)
                    : (((k < 8u ? path_lo : path_hi) >> ((k & 7u) * 4u)) & 15u);
                if (src_s != k) {
                    uint dst_off = layer_base + (pos0 + k) * pc.a2;
                    uint src_off = layer_base + (pos0 + src_s) * pc.a2;
                    for (uint i = t; i < pc.a2; i += 256u) {
                        b0u[dst_off + i] = b0u[src_off + i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        } else if (wg == pc.a0 && pc.a3 != 0u) {
            for (uint k = 1u; k < n_kept; ++k) {
                uint src_s = (BATCH_M <= 8u)
                    ? ((path_lo >> (k * 4u)) & 7u)
                    : (((k < 8u ? path_lo : path_hi) >> ((k & 7u) * 4u)) & 15u);
                if (src_s != k) {
                    uint dst_off = k * pc.a3;
                    uint src_off = src_s * pc.a3;
                    for (uint i = t; i < pc.a3; i += 256u) {
                        b1u[dst_off + i] = b1u[src_off + i];
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
        return;
    }
}
