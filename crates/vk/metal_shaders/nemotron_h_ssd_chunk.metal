// LMTL_SLOTS: 0,1,2,3,4,5
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Chunked SSD (State Space Duality)
// Mamba-2 Prefill kernel (`nemotron_h_ssd_chunk.metal`).
// Specialized for `ssm_head_dim (P) == 64`, `ssm_d_state (N) == 128`, chunk size `C = 32`.
// Grid: `(H, 1, n_segs_or_1)`, WG = 256 (8 simdgroups). SLM = 27.0 KiB (< 28 KiB).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Pc {
    uint op;
    uint a0; // d_inner
    uint a1; // H | (P << 16)
    uint a2; // N | (G << 16)
    uint a3; // n_tok (0 => read segs b5[wg_id.z])
    uint a4; // meta: m_idx | (src_bank << 8) | (dst_mode << 9) | (pingpong << 11) | (n_mamba << 12)
    float f0;
    float f1;
};

constexpr constant uint C = 32u;
constexpr constant uint P = 64u;
constexpr constant uint N = 128u;
constexpr constant uint SC_CN = 130u; // half stride (65 uints, gcd(65,32)==1)
constexpr constant uint SC_CP = 66u;  // half stride (33 uints, gcd(33,32)==1)
constexpr constant uint SC_M  = 34u;  // stride
constexpr constant uint SC_F  = 65u;  // float stride inside 8320B sh_C alias

inline float softplus_f(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}
inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

kernel void main0(
    device const float* b0f [[buffer(0)]], // zxBCdt [N_tok, d_in]
    device const float* b1f [[buffer(1)]], // xbc_conv [N_tok, d_xbc]
    device const float* b2f [[buffer(2)]], // ssm_params [dt_b(H) | ssm_a(H) | ssm_d(H)]
    device float*       b3f [[buffer(3)]], // ssm_state [2 * n_mamba * H * P * N]
    device float*       b4f [[buffer(4)]], // y_out [N_tok, d_inner]
    device const uint*  b5u [[buffer(5)]], // segs [n_segs, 2]
    constant Pc&        pc  [[buffer(30)]],
    uint                tid  [[thread_index_in_threadgroup]],
    uint                lane [[thread_index_in_simdgroup]],
    uint                sg   [[simdgroup_index_in_threadgroup]],
    uint3               wg_id [[threadgroup_position_in_grid]]
) {
    // Total SLM: 8320 + 8320 + 4224 + 4352 + 2176 + 128 + 128 = 27,648 B (27.0 KiB)
    threadgroup half  sh_C[C * SC_CN];
    threadgroup half  sh_B[C * SC_CN];
    threadgroup half  sh_X[C * SC_CP];
    threadgroup float sh_scratch[C * SC_M];
    threadgroup half  sh_Mh[C * SC_M];
    threadgroup float sh_dt[C];
    threadgroup float sh_L[C];

    threadgroup float* sh_C_f = reinterpret_cast<threadgroup float*>(sh_C);

    uint h = wg_id.x;
    uint d_inner = pc.a0;
    uint H = pc.a1 & 0xFFFFu;
    uint G = pc.a2 >> 16u;
    if (h >= H) { return; }

    uint d_xbc = d_inner + 2u * G * N;
    uint d_in  = d_inner + d_xbc + H;
    uint t_beg = (pc.a3 != 0u) ? 0u : b5u[wg_id.z * 2u];
    uint t_end = (pc.a3 != 0u) ? pc.a3 : b5u[wg_id.z * 2u + 1u];

    uint meta     = pc.a4;
    uint m_idx    = meta & 0xFFu;
    uint src_bank = (meta >> 8u) & 3u;
    uint dst_mode = (meta >> 10u) & 7u;
    uint n_mamba  = meta >> 15u;

    uint ssm_bank_elems = n_mamba * d_inner * N;
    uint lyr_elems = m_idx * d_inner * N;
    uint g_idx = h / (H / G);

    float dt_b   = b2f[h];
    float A      = b2f[H + h];
    float D_skip = b2f[2u * H + h];

    // Load incoming state transposed as [N=128, P=64] into `s_reg[4][4]` across 8 simdgroups (`4 sg_n × 2 sg_p`).
    uint sg_p = sg & 1u;   // 0..1 -> p0 = sg_p * 32
    uint sg_n = sg >> 1u;  // 0..3 -> n0 = sg_n * 32
    uint p0 = sg_p * 32u;
    uint n0 = sg_n * 32u;

    uint s_src_base = src_bank * ssm_bank_elems + lyr_elems + h * P * N;
    simdgroup_float8x8 s_reg[4][4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            simdgroup_load(
                s_reg[r][c],
                b3f + s_src_base + (p0 + c * 8u) * N + (n0 + r * 8u),
                N,
                ulong2(0, 0),
                true
            );
        }
    }

    for (uint c0 = t_beg; c0 < t_end; c0 += C) {
        uint clen = min(C, t_end - c0);

        // 1) Compute dt & inclusive scan of dA -> L[0..C) on simdgroup 0 (32 lanes).
        if (sg == 0u) {
            float dtv = (lane < clen)
                ? softplus_f(b0f[(c0 + lane) * d_in + d_inner + d_xbc + h] + dt_b)
                : 0.0f;
            float dA = dtv * A;
            sh_dt[lane] = dtv;
            sh_L[lane] = simd_prefix_inclusive_sum(dA);
        }

        // 2) Load C[32, 128], B[32, 128], and X[32, 64] into SLM (`half`).
        for (uint idx = tid; idx < C * N; idx += 256u) {
            uint r = idx >> 7u;
            uint n = idx & 127u;
            float bv = 0.0f, cv = 0.0f;
            if (r < clen) {
                uint xb = (c0 + r) * d_xbc + d_inner + g_idx * N + n;
                bv = b1f[xb];
                cv = b1f[xb + G * N];
            }
            sh_B[r * SC_CN + n] = half(bv);
            sh_C[r * SC_CN + n] = half(cv);
        }
        for (uint idx = tid; idx < C * P; idx += 256u) {
            uint r = idx >> 6u;
            uint p = idx & 63u;
            float xv = (r < clen) ? b1f[(c0 + r) * d_xbc + h * P + p] : 0.0f;
            sh_X[r * SC_CP + p] = half(xv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3) Intra-chunk CB[32, 32] = sh_C[32, 128] @ sh_B[32, 128]^T via 8 simdgroups (4×2 of 8×16).
        {
            uint cb_m0 = (sg & 3u) * 8u;
            uint cb_k0 = (sg >> 2u) * 16u;
            simdgroup_float8x8 cb0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 cb1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint kn = 0u; kn < 16u; ++kn) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma,  sh_C + cb_m0 * SC_CN + kn * 8u,        SC_CN, ulong2(0, 0), false);
                simdgroup_load(mb0, sh_B + (cb_k0 + 0u) * SC_CN + kn * 8u, SC_CN, ulong2(0, 0), true);
                simdgroup_load(mb1, sh_B + (cb_k0 + 8u) * SC_CN + kn * 8u, SC_CN, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(cb0, ma, mb0, cb0);
                simdgroup_multiply_accumulate(cb1, ma, mb1, cb1);
            }
            simdgroup_store(cb0, sh_scratch + cb_m0 * SC_M + cb_k0 + 0u, SC_M, ulong2(0, 0), false);
            simdgroup_store(cb1, sh_scratch + cb_m0 * SC_M + cb_k0 + 8u, SC_M, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4) Scale causal masked M[i, j] into sh_Mh, and scale sh_C[i, n] by exp(L[i]) for Y_inter!
        for (uint idx = tid; idx < C * C; idx += 256u) {
            uint i = idx >> 5u;
            uint j = idx & 31u;
            float mv = (i < clen && j <= i)
                ? (sh_scratch[i * SC_M + j] * exp(sh_L[i] - sh_L[j]) * sh_dt[j])
                : 0.0f;
            sh_Mh[i * SC_M + j] = half(mv);
        }
        for (uint idx = tid; idx < C * N; idx += 256u) {
            uint i = idx >> 7u;
            uint n = idx & 127u;
            if (i < clen) {
                sh_C[i * SC_CN + n] = half(float(sh_C[i * SC_CN + n]) * exp(sh_L[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5) Y_inter[32, 64] = C_decayed[32, 128] @ S^T[128, 64] (partials in `y_inter[4][4]`).
        simdgroup_float8x8 y_inter[4][4];
        #pragma unroll
        for (uint rc = 0u; rc < 4u; ++rc) {
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                y_inter[rc][cc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint kn = 0u; kn < 4u; ++kn) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_C + (rc * 8u) * SC_CN + (n0 + kn * 8u), SC_CN, ulong2(0, 0), false);
                #pragma unroll
                for (uint cc = 0u; cc < 4u; ++cc) {
                    simdgroup_half8x8 mb;
                    mb.thread_elements()[0] = half(s_reg[kn][cc].thread_elements()[0]);
                    mb.thread_elements()[1] = half(s_reg[kn][cc].thread_elements()[1]);
                    simdgroup_multiply_accumulate(y_inter[rc][cc], ma, mb, y_inter[rc][cc]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // `sh_C` is now dead and can be reused as `float sh_C_f[C * SC_F]`!

        // 6) Y_intra[32, 64] = sh_Mh[32, 32] @ sh_X[32, 64] (4 sg_n × 2 sg_p), written into `sh_C_f`.
        {
            uint m0 = sg_n * 8u;
            simdgroup_float8x8 yin[4];
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                yin[cc] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma unroll
            for (uint kc = 0u; kc < 4u; ++kc) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_Mh + m0 * SC_M + kc * 8u, SC_M, ulong2(0, 0), false);
                #pragma unroll
                for (uint cc = 0u; cc < 4u; ++cc) {
                    simdgroup_half8x8 mx;
                    simdgroup_load(mx, sh_X + (kc * 8u) * SC_CP + (p0 + cc * 8u), SC_CP, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(yin[cc], ma, mx, yin[cc]);
                }
            }
            #pragma unroll
            for (uint cc = 0u; cc < 4u; ++cc) {
                simdgroup_store(yin[cc], sh_C_f + m0 * SC_F + (p0 + cc * 8u), SC_F, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 7) Reduce the 4 `sg_n` slices of `y_inter` into `sh_C_f` using `sh_scratch` (4352 B >= 4096 B).
        #pragma unroll
        for (uint cc = 0u; cc < 4u; ++cc) {
            #pragma unroll
            for (uint rh = 0u; rh < 2u; ++rh) {
                uint stg_off = (sg_p * 4u + sg_n) * 128u;
                simdgroup_store(y_inter[rh * 2u + 0u][cc], sh_scratch + stg_off,       8u, ulong2(0, 0), false);
                simdgroup_store(y_inter[rh * 2u + 1u][cc], sh_scratch + stg_off + 64u, 8u, ulong2(0, 0), false);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                uint my_p = tid >> 7u;      // 0..1
                uint idx128 = tid & 127u;   // 16 rows * 8 cols
                uint r_loc = idx128 >> 3u;
                uint c_loc = idx128 & 7u;
                uint r_abs = rh * 16u + r_loc;
                float s_val = 0.0f;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    s_val += sh_scratch[(my_p * 4u + k) * 128u + idx128];
                }
                sh_C_f[r_abs * SC_F + my_p * 32u + cc * 8u + c_loc] += s_val;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        // 8) Combine with `D_skip * x` and `silu(z)` -> write `y_out`!
        for (uint idx = tid; idx < C * P; idx += 256u) {
            uint r = idx >> 6u;
            if (r >= clen) { break; }
            uint p = idx & 63u;
            float zv = b0f[(c0 + r) * d_in + h * P + p];
            float y_ssm = sh_C_f[r * SC_F + p] + D_skip * float(sh_X[r * SC_CP + p]);
            b4f[(c0 + r) * d_inner + h * P + p] = silu_f(zv) * y_ssm;
        }

        // 9) Update incoming state: S^T_next = exp(L[clen - 1]) * S^T + B_scaled^T @ X
        float l_end = sh_L[clen - 1u];
        float exp_end = exp(l_end);
        for (uint idx = tid; idx < C * N; idx += 256u) {
            uint j = idx >> 7u;
            uint n = idx & 127u;
            if (j < clen) {
                sh_B[j * SC_CN + n] = half(float(sh_B[j * SC_CN + n]) * exp(l_end - sh_L[j]) * sh_dt[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                s_reg[r][c].thread_elements()[0] *= exp_end;
                s_reg[r][c].thread_elements()[1] *= exp_end;
            }
        }
        #pragma unroll
        for (uint kc = 0u; kc < 4u; ++kc) {
            simdgroup_half8x8 mb_t[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_load(mb_t[r], sh_B + (kc * 8u) * SC_CN + (n0 + r * 8u), SC_CN, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mx;
                simdgroup_load(mx, sh_X + (kc * 8u) * SC_CP + (p0 + c * 8u), SC_CP, ulong2(0, 0), false);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    simdgroup_multiply_accumulate(s_reg[r][c], mb_t[r], mx, s_reg[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store final persistent state transposed back from [N, P] -> [P, N] when `dst_mode < 4u`.
    if (dst_mode < 4u) {
        uint s_dst_base = dst_mode * ssm_bank_elems + lyr_elems + h * P * N;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_store(
                    s_reg[r][c],
                    b3f + s_dst_base + (p0 + c * 8u) * N + (n0 + r * 8u),
                    N,
                    ulong2(0, 0),
                    true
                );
            }
        }
    }
}
