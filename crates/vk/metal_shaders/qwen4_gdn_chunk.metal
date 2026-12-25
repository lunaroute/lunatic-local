// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Chunkwise Parallel Gated DeltaNet (`qwen4_gdn_chunk.metal`).
// - `C = 32`, `C_PAD = 33` (`gcd(33, 32) == 1` bank-conflict-free `(I + A)^{-1}` solver!), aliased `sh_v` (`26.2 KiB` SLM)
// - `SPEC_0` (`QKV_F16`): `0 = float QKV`, `1 = half QKV` (`2x` less DRAM bandwidth!)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
constexpr constant uint QKV_F16 = SPEC_0;

struct Pc {
    uint block;
    uint n_v_heads;
    uint n_k_heads;
    uint conv_dim;
    uint snap_stride;
    uint n_tokens;
};

constexpr constant uint C     = 32u;
constexpr constant uint C_PAD = 33u;
constexpr constant uint D     = 128u;
constexpr constant uint V_BLK = 64u;
constexpr constant uint SDH   = 132u;
constexpr constant uint SD2   = 66u;
constexpr constant uint SVH   = 68u;
constexpr constant uint SV2   = 34u;
constexpr constant uint SCH   = 36u;

kernel void main0(
    device const void*  qkv_raw [[buffer(0)]],
    device const float* gb      [[buffer(1)]],
    device float*       st      [[buffer(2)]],
    device float*       ou      [[buffer(3)]],
    device const uint*  fr      [[buffer(4)]],
    constant Pc&        pc      [[buffer(30)]],
    uint                tid     [[thread_index_in_threadgroup]],
    uint                lane    [[thread_index_in_simdgroup]],
    uint                sg      [[simdgroup_index_in_threadgroup]],
    uint3               tgid    [[threadgroup_position_in_grid]]
) {
    threadgroup half2 sh_k[C * SD2];     // 8,448 B
    threadgroup half2 sh_q[C * SD2];     // 8,448 B
    threadgroup half  sh_m[C * SCH];     // 2,304 B
    threadgroup uchar sh_scratch[8448];  // 8,448 B
    threadgroup float sh_G[C];           //   128 B
    threadgroup float sh_beta[C];        //   128 B -> Total 27,904 B (< 32 KiB)

    threadgroup half*  sh_kh  = reinterpret_cast<threadgroup half*>(sh_k);
    threadgroup half*  sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half*  sh_mh  = sh_m;
    threadgroup float* sh_af  = reinterpret_cast<threadgroup float*>(sh_scratch);
    threadgroup half2* sh_v   = reinterpret_cast<threadgroup half2*>(sh_scratch);
    threadgroup half*  sh_vh  = reinterpret_cast<threadgroup half*>(sh_scratch);
    threadgroup half*  sh_th  = reinterpret_cast<threadgroup half*>(sh_scratch + 4352);
    threadgroup half*  sh_s32 = reinterpret_cast<threadgroup half*>(sh_scratch);

    if (tid < 64u) {
        sh_af[tid] = float(tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 idx_m;
    simdgroup_load(idx_m, sh_af, 8u, ulong2(0, 0), false);
    uint rc0 = uint(idx_m.thread_elements()[0]);
    uint rc1 = uint(idx_m.thread_elements()[1]);
    uint tr0 = rc0 >> 3u, tc0 = rc0 & 7u;
    uint tr1 = rc1 >> 3u, tc1 = rc1 & 7u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* qkvf = static_cast<device const float*>(qkv_raw);
    device const uint*  qkvu = static_cast<device const uint*>(qkv_raw);

    uint h  = tgid.x;
    uint vh = tgid.y;
    uint v0 = vh * V_BLK;
    uint kh = h % pc.n_k_heads;
    uint key_dim = pc.n_k_heads * D;
    uint val_dim = pc.n_v_heads * D;

    uint n_segs = ((fr[3] & 0x40000000u) != 0u) ? fr[5] : 0u;
    uint raw_n = (pc.n_tokens > 0u) ? pc.n_tokens : fr[3];
    bool ro_verify = (n_segs > 0u) || ((raw_n & 0x20000000u) != 0u);
    uint tok_off = 0u;
    uint N = raw_n & 0x0FFFFFFFu;
    if (n_segs > 0u) {
        uint seg_idx = tgid.z;
        if (seg_idx >= n_segs) return;
        uint stab = fr[6] + seg_idx * 4u;
        tok_off = fr[stab];
        N = fr[stab + 1u];
    }
    if (N == 0u) return;

    uint live_slot = fr[1];
    bool st_f16 = (pc.snap_stride & 0x80000000u) != 0u;
    uint snap_stride = pc.snap_stride & 0x7FFFFFFFu;
    uint st_base = live_slot * snap_stride + (pc.block * pc.n_v_heads + h) * D * D + v0 * D;
    device half* st_h = reinterpret_cast<device half*>(st);

    uint st_sg_j = sg & 1u;
    uint st_sg_i = sg >> 1u;
    uint st_j0   = st_sg_j * 32u;
    uint st_i0   = st_sg_i * 32u;

    simdgroup_float8x8 s_reg[4][4];
    if (st_f16) {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 sh_tile;
                simdgroup_load(sh_tile, st_h + st_base + (st_j0 + r * 8u) * D + st_i0 + c * 8u, D, ulong2(0, 0), false);
                s_reg[r][c].thread_elements()[0] = float(sh_tile.thread_elements()[0]);
                s_reg[r][c].thread_elements()[1] = float(sh_tile.thread_elements()[1]);
            }
        }
    } else {
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_load(s_reg[r][c], st + st_base + (st_j0 + r * 8u) * D + st_i0 + c * 8u, D, ulong2(0, 0), false);
            }
        }
    }

    float inv_sqrt_d = rsqrt(float(D));

    for (uint c0 = 0u; c0 < N; c0 += C) {
        uint clen = min(C, N - c0);

        if (tid < C) {
            uint t = tok_off + c0 + tid;
            sh_G[tid]    = (tid < clen) ? gb[t * (2u * pc.n_v_heads) + h] : 0.0f;
            sh_beta[tid] = (tid < clen) ? gb[t * (2u * pc.n_v_heads) + pc.n_v_heads + h] : 0.0f;
        }

        for (uint i = sg; i < C; i += 8u) {
            uint dst = i * SD2;
            if (i < clen) {
                uint qb = (tok_off + c0 + i) * pc.conv_dim + kh * D;
                uint kb = qb + key_dim;
                float2 q0, q1, k0, k1;
                if (QKV_F16 != 0u) {
                    q0 = float2(as_type<half2>(qkvu[(qb >> 1u) + lane]));
                    q1 = float2(as_type<half2>(qkvu[(qb >> 1u) + 32u + lane]));
                    k0 = float2(as_type<half2>(qkvu[(kb >> 1u) + lane]));
                    k1 = float2(as_type<half2>(qkvu[(kb >> 1u) + 32u + lane]));
                } else {
                    q0 = float2(qkvf[qb + lane * 2u],         qkvf[qb + lane * 2u + 1u]);
                    q1 = float2(qkvf[qb + (32u + lane) * 2u], qkvf[qb + (32u + lane) * 2u + 1u]);
                    k0 = float2(qkvf[kb + lane * 2u],         qkvf[kb + lane * 2u + 1u]);
                    k1 = float2(qkvf[kb + (32u + lane) * 2u], qkvf[kb + (32u + lane) * 2u + 1u]);
                }
                float qinv = rsqrt(simd_sum(dot(q0, q0) + dot(q1, q1)) + 1e-6f);
                float kinv = rsqrt(simd_sum(dot(k0, k0) + dot(k1, k1)) + 1e-6f);
                sh_q[dst + lane]       = half2(q0 * qinv);
                sh_q[dst + 32u + lane] = half2(q1 * qinv);
                sh_k[dst + lane]       = half2(k0 * kinv);
                sh_k[dst + 32u + lane] = half2(k1 * kinv);
            } else {
                sh_q[dst + lane]       = half2(0.0h);
                sh_q[dst + 32u + lane] = half2(0.0h);
                sh_k[dst + lane]       = half2(0.0h);
                sh_k[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float g = (lane < clen) ? sh_G[lane] : 0.0f;
            g = simd_prefix_inclusive_sum(g);
            sh_G[lane] = g;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint is_qk = sg >> 2u;
            uint r0    = (sg & 3u) * 8u;
            simdgroup_float8x8 dot_t[4];
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) dot_t[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
                simdgroup_half8x8 ma;
                if (is_qk == 0u) {
                    simdgroup_load(ma, sh_kh + r0 * SDH + ks * 8u, SDH, ulong2(0, 0), false);
                } else {
                    simdgroup_load(ma, sh_qh + r0 * SDH + ks * 8u, SDH, ulong2(0, 0), false);
                }
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_kh + (c * 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(dot_t[c], ma, mb, dot_t[c]);
                }
            }

            uint row0 = r0 + tr0, row1 = r0 + tr1;
            if (is_qk == 0u) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    uint col0 = c * 8u + tc0, col1 = c * 8u + tc1;
                    sh_af[row0 * C_PAD + col0] = (row0 > col0 && row0 < clen)
                        ? (sh_beta[row0] * exp(sh_G[row0] - sh_G[col0]) * dot_t[c].thread_elements()[0]) : 0.0f;
                    sh_af[row1 * C_PAD + col1] = (row1 > col1 && row1 < clen)
                        ? (sh_beta[row1] * exp(sh_G[row1] - sh_G[col1]) * dot_t[c].thread_elements()[1]) : 0.0f;
                }
            } else {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    uint col0 = c * 8u + tc0, col1 = c * 8u + tc1;
                    sh_mh[row0 * SCH + col0] = (row0 >= col0 && row0 < clen)
                        ? half(exp(sh_G[row0] - sh_G[col0]) * dot_t[c].thread_elements()[0]) : 0.0h;
                    sh_mh[row1 * SCH + col1] = (row1 >= col1 && row1 < clen)
                        ? half(exp(sh_G[row1] - sh_G[col1]) * dot_t[c].thread_elements()[1]) : 0.0h;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint col_j = sg * 4u + (lane >> 3u);
            uint sub8  = lane & 7u;
            if (sub8 == 0u) {
                sh_af[col_j * C_PAD + col_j] = 1.0f;
                sh_th[col_j * SCH + col_j]   = 1.0h;
                for (uint i = 0u; i < col_j; ++i) sh_th[i * SCH + col_j] = 0.0h;
            }
            for (uint step = 1u; step < clen; ++step) {
                uint i = col_j + step;
                if (i < clen) {
                    float s = 0.0f;
                    for (uint r = col_j + sub8; r < i; r += 8u) {
                        s = fma(sh_af[i * C_PAD + r], sh_af[col_j * C_PAD + r], s);
                    }
                    s += simd_shuffle_xor(s, 4u);
                    s += simd_shuffle_xor(s, 2u);
                    s += simd_shuffle_xor(s, 1u);
                    if (sub8 == 0u) {
                        float tv = -s;
                        sh_af[col_j * C_PAD + i] = tv;
                        sh_th[i * SCH + col_j]   = half(tv);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (sub8 == 0u) {
                for (uint i = max(clen, col_j + 1u); i < C; ++i) sh_th[i * SCH + col_j] = 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = sg; i < C; i += 8u) {
            float eG  = (i < clen) ? exp(sh_G[i]) : 0.0f;
            float b_i = (i < clen) ? sh_beta[i] : 0.0f;
            float beG = b_i * eG;
            uint dst_d = i * SD2;
            sh_q[dst_d + lane]       = half2(float2(sh_q[dst_d + lane]) * eG);
            sh_q[dst_d + 32u + lane] = half2(float2(sh_q[dst_d + 32u + lane]) * eG);
            sh_k[dst_d + lane]       = half2(float2(sh_k[dst_d + lane]) * beG);
            sh_k[dst_d + 32u + lane] = half2(float2(sh_k[dst_d + 32u + lane]) * beG);

            uint dst_v = i * SV2;
            if (i < clen) {
                uint vb = (tok_off + c0 + i) * pc.conv_dim + 2u * key_dim + h * D + v0;
                float2 vv = (QKV_F16 != 0u)
                    ? float2(as_type<half2>(qkvu[(vb >> 1u) + lane]))
                    : float2(qkvf[vb + lane * 2u], qkvf[vb + lane * 2u + 1u]);
                sh_v[dst_v + lane] = half2(vv * b_i);
            } else {
                sh_v[dst_v + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sm = sg & 3u;
        uint sn = sg >> 2u;
        uint r0 = sm * 8u;
        simdgroup_float8x8 w_reg[8];
        simdgroup_float8x8 u_reg[4];
        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) w_reg[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) u_reg[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, sh_th + r0 * SCH + ks * 8u, SCH, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kh + (ks * 8u) * SDH + sn * 64u + c * 8u, SDH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(w_reg[c], ma, mb, w_reg[c]);
            }
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mbv;
                simdgroup_load(mbv, sh_vh + (ks * 8u) * SVH + sn * 32u + c * 8u, SVH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(u_reg[c], ma, mbv, u_reg[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            sh_kh[(r0 + tr0) * SDH + sn * 64u + c * 8u + tc0] = half(w_reg[c].thread_elements()[0]);
            sh_kh[(r0 + tr1) * SDH + sn * 64u + c * 8u + tc1] = half(w_reg[c].thread_elements()[1]);
        }

        simdgroup_float8x8 o_mat[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint band_j = 0u; band_j < 2u; ++band_j) {
            if (st_sg_j == band_j) {
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        sh_s32[(r * 8u + tr0) * SDH + st_i0 + c * 8u + tc0] = half(s_reg[r][c].thread_elements()[0]);
                        sh_s32[(r * 8u + tr1) * SDH + st_i0 + c * 8u + tc1] = half(s_reg[r][c].thread_elements()[1]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sn == band_j) {
                simdgroup_float8x8 ws_mat[4];
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) ws_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

                #pragma unroll
                for (uint ks = 0u; ks < 16u; ++ks) {
                    simdgroup_half8x8 mw, mq;
                    simdgroup_load(mw, sh_kh + r0 * SDH + ks * 8u, SDH, ulong2(0, 0), false);
                    simdgroup_load(mq, sh_qh + r0 * SDH + ks * 8u, SDH, ulong2(0, 0), false);
                    #pragma unroll
                    for (uint c = 0u; c < 4u; ++c) {
                        simdgroup_half8x8 ms;
                        simdgroup_load(ms, sh_s32 + (c * 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(ws_mat[c], mw, ms, ws_mat[c]);
                        simdgroup_multiply_accumulate(o_mat[c],  mq, ms, o_mat[c]);
                    }
                }
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    u_reg[c].thread_elements()[0] -= ws_mat[c].thread_elements()[0];
                    u_reg[c].thread_elements()[1] -= ws_mat[c].thread_elements()[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            sh_vh[(r0 + tr0) * SVH + sn * 32u + c * 8u + tc0] = half(u_reg[c].thread_elements()[0]);
            sh_vh[(r0 + tr1) * SVH + sn * 32u + c * 8u + tc1] = half(u_reg[c].thread_elements()[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            #pragma unroll
            for (uint ks = 0u; ks < 4u; ++ks) {
                simdgroup_half8x8 ma;
                simdgroup_load(ma, sh_mh + r0 * SCH + ks * 8u, SCH, ulong2(0, 0), false);
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_half8x8 mb;
                    simdgroup_load(mb, sh_vh + (ks * 8u) * SVH + sn * 32u + c * 8u, SVH, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(o_mat[c], ma, mb, o_mat[c]);
                }
            }
            uint row0 = r0 + tr0, row1 = r0 + tr1;
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                uint col0 = v0 + sn * 32u + c * 8u + tc0;
                uint col1 = v0 + sn * 32u + c * 8u + tc1;
                if (row0 < clen) ou[(tok_off + c0 + row0) * val_dim + h * D + col0] = o_mat[c].thread_elements()[0] * inv_sqrt_d;
                if (row1 < clen) ou[(tok_off + c0 + row1) * val_dim + h * D + col1] = o_mat[c].thread_elements()[1] * inv_sqrt_d;
            }
        }

        float G_last = sh_G[clen - 1u];
        for (uint i = sg; i < C; i += 8u) {
            uint dst = i * SD2;
            if (i < clen) {
                float e_end = exp(G_last - sh_G[i]);
                uint kb = (tok_off + c0 + i) * pc.conv_dim + key_dim + kh * D;
                float2 k0, k1;
                if (QKV_F16 != 0u) {
                    k0 = float2(as_type<half2>(qkvu[(kb >> 1u) + lane]));
                    k1 = float2(as_type<half2>(qkvu[(kb >> 1u) + 32u + lane]));
                } else {
                    k0 = float2(qkvf[kb + lane * 2u],         qkvf[kb + lane * 2u + 1u]);
                    k1 = float2(qkvf[kb + (32u + lane) * 2u], qkvf[kb + (32u + lane) * 2u + 1u]);
                }
                float kscale = e_end * rsqrt(simd_sum(dot(k0, k0) + dot(k1, k1)) + 1e-6f);
                sh_k[dst + lane]       = half2(k0 * kscale);
                sh_k[dst + 32u + lane] = half2(k1 * kscale);
            } else {
                sh_k[dst + lane]       = half2(0.0h);
                sh_k[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dec = exp(G_last);
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                s_reg[r][c].thread_elements()[0] *= dec;
                s_reg[r][c].thread_elements()[1] *= dec;
            }
        }
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                simdgroup_load(ma[r], sh_vh + (ks * 8u) * SVH + st_j0 + r * 8u, SVH, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint c = 0u; c < 4u; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kh + (ks * 8u) * SDH + st_i0 + c * 8u, SDH, ulong2(0, 0), false);
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    simdgroup_multiply_accumulate(s_reg[r][c], ma[r], mb, s_reg[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!ro_verify) {
        if (st_f16) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_half8x8 sh_tile;
                    sh_tile.thread_elements()[0] = half(clamp(s_reg[r][c].thread_elements()[0], -65504.0f, 65504.0f));
                    sh_tile.thread_elements()[1] = half(clamp(s_reg[r][c].thread_elements()[1], -65504.0f, 65504.0f));
                    simdgroup_store(sh_tile, st_h + st_base + (st_j0 + r * 8u) * D + st_i0 + c * 8u, D, ulong2(0, 0), false);
                }
            }
        } else {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                #pragma unroll
                for (uint c = 0u; c < 4u; ++c) {
                    simdgroup_store(s_reg[r][c], st + st_base + (st_j0 + r * 8u) * D + st_i0 + c * 8u, D, ulong2(0, 0), false);
                }
            }
        }
    }
}
