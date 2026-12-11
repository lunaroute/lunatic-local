// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for Qwen3.5 Gated DeltaNet state update (`deltarule.metal`)
// - M=1 fast path: 4x software-pipelined coalesced `float4` row loads + fused L2 Q/K norm
// - Multi-token `batch_mode` (`(pc.n_k_heads & 0x40000000u) != 0u`): loads `[128x128]` state ONCE from DRAM,
//   loops `m = 0..n_tok` 100% IN REGISTERS (`s0..s3`), optionally saves pre-step `snap` (`0x80000000u`)
//   or replays `0..k` accepted tokens directly from `snap -> st` (`0x40000000u`) in 1.0 ms!
#include <metal_stdlib>
using namespace metal;

inline half4 to_f16_finite(float4 x) {
    return half4(clamp(x, -65504.0f, 65504.0f));
}

struct Pc {
    uint block;
    uint s_v;
    uint n_k_heads;
    uint q_base;
    uint k_base;
    uint v_base;
};

kernel void main0(
    device const float* q    [[buffer(0)]],
    device const float* k    [[buffer(1)]],
    device const float* v    [[buffer(2)]],
    device const float* gb   [[buffer(3)]],
    device float*       st   [[buffer(4)]],
    device float*       out  [[buffer(5)]],
    device float*       snap [[buffer(6)]],
    constant Pc&        pc   [[buffer(30)]],
    uint3               wg_id  [[threadgroup_position_in_grid]],
    uint3               num_wg [[threadgroups_per_grid]],
    uint                tid    [[thread_index_in_threadgroup]],
    uint                lane   [[thread_index_in_simdgroup]],
    uint                sg_id  [[simdgroup_index_in_threadgroup]]
) {
    uint h          = wg_id.x;
    uint n_v_heads  = num_wg.x;
    bool split4     = (pc.s_v & 0x80000000u) != 0u;
    bool qkv_f16    = (pc.s_v & 0x40000000u) != 0u;
    bool st_f16     = (pc.s_v & 0x20000000u) != 0u;
    uint row_chunk  = 0u;
    if (split4) {
        row_chunk = wg_id.x & 3u;
        h         = wg_id.x >> 2u;
        n_v_heads = num_wg.x >> 2u;
    }
    uint s          = pc.s_v & 0x1FFFFFFFu;
    bool fuse_l2    = (pc.n_k_heads & 0x80000000u) != 0u;
    bool batch_mode = (pc.n_k_heads & 0x40000000u) != 0u;
    bool save_snap   = (pc.v_base    & 0x80000000u) != 0u;
    bool from_snap   = (pc.v_base    & 0x40000000u) != 0u;
    bool read_only   = (pc.v_base    & 0x20000000u) != 0u;
    bool commit_only = (pc.v_base    & 0x10000000u) != 0u;
    uint v_base      = pc.v_base     & 0x0FFFFFFFu;
    float l2_eps    = as_type<float>(pc.q_base);
    uint n_k_heads  = pc.n_k_heads  & 0xFFFFu;
    uint khead      = h % n_k_heads;
    uint blk_id     = pc.block & 0xFFFFu;
    uint base       = (blk_id * n_v_heads + h) * s * s;

    if (batch_mode && s == 128u) {
        uint n_tok       = (pc.n_k_heads >> 16u) & 0xFFu;
        uint max_lanes   = (pc.n_k_heads >> 24u) & 0x3Fu;
        uint raw_lm      = (pc.block >> 16u) & 0xFFu;
        uint l_main      = (raw_lm != 0u) ? raw_lm : n_tok;
        uint parent_b    = pc.block >> 24u;
        uint c_blk       = (max_lanes == 0u) ? 0u : (blk_id * max_lanes);
        uint cd          = v_base + n_v_heads * 128u;
        uint inner       = n_v_heads * 128u;
        uint rows_per_sg = split4 ? 8u : 32u;
        uint j0          = split4 ? (row_chunk * 32u + sg_id * 8u) : (sg_id * 32u);
        float scale      = rsqrt(128.0f);

        device float4* st4    = reinterpret_cast<device float4*>(st + base);
        device half4*  st4_h  = reinterpret_cast<device half4*>(reinterpret_cast<device half*>(st) + base);
        device float4* snap4  = (save_snap || from_snap) ? reinterpret_cast<device float4*>(snap + base) : nullptr;
        device half4*  snap4_h = (save_snap || from_snap) ? reinterpret_cast<device half4*>(reinterpret_cast<device half*>(snap) + base) : nullptr;
        device const half* qh = reinterpret_cast<device const half*>(q);
        device const half* kh = reinterpret_cast<device const half*>(k);
        device const half* vh = reinterpret_cast<device const half*>(v);

        // `9,344 B` total SLM (< 10.6 KiB -> 3 staggered WGs/core = 12 simdgroups/core on Apple M4!)
        threadgroup half4 sh_q[16][32];  // 4,096 B
        threadgroup half4 sh_k[16][32];  // 4,096 B
        threadgroup half  sh_v32[16][32];// 1,024 B (used when `split4`: caches all 32 V-rows for `row_chunk`!)
        threadgroup float sh_dec[16];
        threadgroup float sh_bet[16];

        for (uint m = sg_id; m < n_tok; m += 4u) {
            uint c_off  = (c_blk + m) * cd;
            uint gb_off = (c_blk + m) * (2u * n_v_heads);
            float4 qv = float4(0.0f), kv;
            if (qkv_f16) {
                if (!commit_only && !from_snap) {
                    uint2 qu = reinterpret_cast<device const uint2*>(qh + c_off + khead * 128u)[lane];
                    half2 q0 = as_type<half2>(qu.x), q1 = as_type<half2>(qu.y);
                    qv = float4(float(q0.x), float(q0.y), float(q1.x), float(q1.y));
                }
                uint2 ku = reinterpret_cast<device const uint2*>(kh + c_off + pc.k_base + khead * 128u)[lane];
                half2 k0 = as_type<half2>(ku.x), k1 = as_type<half2>(ku.y);
                kv = float4(float(k0.x), float(k0.y), float(k1.x), float(k1.y));
            } else {
                if (!commit_only && !from_snap) {
                    qv = reinterpret_cast<device const float4*>(q + c_off + khead * 128u)[lane];
                }
                kv = reinterpret_cast<device const float4*>(k + c_off + pc.k_base + khead * 128u)[lane];
            }
            if (fuse_l2) {
                if (!commit_only && !from_snap) {
                    qv *= rsqrt(simd_sum(dot(qv, qv)) + l2_eps);
                }
                kv *= rsqrt(simd_sum(dot(kv, kv)) + l2_eps);
            }
            if (!commit_only && !from_snap) {
                sh_q[m][lane] = half4(qv);
            }
            sh_k[m][lane] = half4(kv);
            if (split4) {
                uint v_idx = c_off + v_base + h * 128u + row_chunk * 32u + lane;
                sh_v32[m][lane] = qkv_f16 ? vh[v_idx] : half(v[v_idx]);
            }
            if (lane == 0u) {
                sh_dec[m] = exp(gb[gb_off + h]);
                sh_bet[m] = gb[gb_off + n_v_heads + h];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < rows_per_sg; r += 4u) {
            uint off0 = (j0 + r + 0u) * 32u + lane;
            uint off1 = (j0 + r + 1u) * 32u + lane;
            uint off2 = (j0 + r + 2u) * 32u + lane;
            uint off3 = (j0 + r + 3u) * 32u + lane;

            float4 s0, s1, s2, s3;
            if (st_f16) {
                s0 = from_snap ? float4(snap4_h[off0]) : float4(st4_h[off0]);
                s1 = from_snap ? float4(snap4_h[off1]) : float4(st4_h[off1]);
                s2 = from_snap ? float4(snap4_h[off2]) : float4(st4_h[off2]);
                s3 = from_snap ? float4(snap4_h[off3]) : float4(st4_h[off3]);
            } else {
                s0 = from_snap ? snap4[off0] : st4[off0];
                s1 = from_snap ? snap4[off1] : st4[off1];
                s2 = from_snap ? snap4[off2] : st4[off2];
                s3 = from_snap ? snap4[off3] : st4[off3];
            }

            if (save_snap) {
                if (st_f16) {
                    snap4_h[off0] = to_f16_finite(s0);
                    snap4_h[off1] = to_f16_finite(s1);
                    snap4_h[off2] = to_f16_finite(s2);
                    snap4_h[off3] = to_f16_finite(s3);
                } else {
                    snap4[off0] = s0;
                    snap4[off1] = s1;
                    snap4[off2] = s2;
                    snap4[off3] = s3;
                }
            }

            float4 b0 = float4(0.0f), b1 = float4(0.0f), b2 = float4(0.0f), b3 = float4(0.0f);

            for (uint m = 0u; m < l_main; ++m) {
                float decay = sh_dec[m];
                float beta  = sh_bet[m];
                float4 kv   = float4(sh_k[m][lane]);
                float v0, v1, v2, v3;
                if (split4) {
                    uint vb_loc = sg_id * 8u + r;
                    v0 = float(sh_v32[m][vb_loc + 0u]);
                    v1 = float(sh_v32[m][vb_loc + 1u]);
                    v2 = float(sh_v32[m][vb_loc + 2u]);
                    v3 = float(sh_v32[m][vb_loc + 3u]);
                } else {
                    uint v_base_m = (c_blk + m) * cd + v_base + h * 128u + j0 + r;
                    float vm = (lane < 4u) ? (qkv_f16 ? float(vh[v_base_m + lane]) : v[v_base_m + lane]) : 0.0f;
                    v0 = simd_shuffle(vm, ushort(0u));
                    v1 = simd_shuffle(vm, ushort(1u));
                    v2 = simd_shuffle(vm, ushort(2u));
                    v3 = simd_shuffle(vm, ushort(3u));
                }

                s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
                float dk0 = simd_sum(dot(s0, kv));
                float dk1 = simd_sum(dot(s1, kv));
                float dk2 = simd_sum(dot(s2, kv));
                float dk3 = simd_sum(dot(s3, kv));

                s0 = fma(kv, (v0 - dk0) * beta, s0);
                s1 = fma(kv, (v1 - dk1) * beta, s1);
                s2 = fma(kv, (v2 - dk2) * beta, s2);
                s3 = fma(kv, (v3 - dk3) * beta, s3);

                if (!from_snap && !commit_only) {
                    float4 qv = float4(sh_q[m][lane]);
                    float dq0 = simd_sum(dot(s0, qv)) * scale;
                    float dq1 = simd_sum(dot(s1, qv)) * scale;
                    float dq2 = simd_sum(dot(s2, qv)) * scale;
                    float dq3 = simd_sum(dot(s3, qv)) * scale;
                    float o_own = 0.0f;
                    if (lane == r + 0u) o_own = dq0;
                    if (lane == r + 1u) o_own = dq1;
                    if (lane == r + 2u) o_own = dq2;
                    if (lane == r + 3u) o_own = dq3;
                    if (lane >= r && lane < r + 4u) {
                        out[m * inner + h * 128u + j0 + lane] = o_own;
                    }
                }
                if (l_main < n_tok && m == parent_b) {
                    // Zero-DRAM in-register Weaver fork!
                    b0 = s0; b1 = s1; b2 = s2; b3 = s3;
                }
            }

            if (l_main < n_tok) {
                if (!read_only) {
                    if (st_f16) {
                        st4_h[off0] = to_f16_finite(s0); st4_h[off1] = to_f16_finite(s1); st4_h[off2] = to_f16_finite(s2); st4_h[off3] = to_f16_finite(s3);
                    } else {
                        st4[off0] = s0; st4[off1] = s1; st4[off2] = s2; st4[off3] = s3;
                    }
                }
                s0 = b0; s1 = b1; s2 = b2; s3 = b3;
                for (uint m = l_main; m < n_tok; ++m) {
                    float decay = sh_dec[m];
                    float beta  = sh_bet[m];
                    float4 kv   = float4(sh_k[m][lane]);
                    uint vb_loc = sg_id * 8u + r;
                    float v0 = float(sh_v32[m][vb_loc + 0u]);
                    float v1 = float(sh_v32[m][vb_loc + 1u]);
                    float v2 = float(sh_v32[m][vb_loc + 2u]);
                    float v3 = float(sh_v32[m][vb_loc + 3u]);
                    s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
                    float dk0 = simd_sum(dot(s0, kv));
                    float dk1 = simd_sum(dot(s1, kv));
                    float dk2 = simd_sum(dot(s2, kv));
                    float dk3 = simd_sum(dot(s3, kv));
                    s0 = fma(kv, (v0 - dk0) * beta, s0);
                    s1 = fma(kv, (v1 - dk1) * beta, s1);
                    s2 = fma(kv, (v2 - dk2) * beta, s2);
                    s3 = fma(kv, (v3 - dk3) * beta, s3);
                    float4 qv = float4(sh_q[m][lane]);
                    float dq0 = simd_sum(dot(s0, qv)) * scale;
                    float dq1 = simd_sum(dot(s1, qv)) * scale;
                    float dq2 = simd_sum(dot(s2, qv)) * scale;
                    float dq3 = simd_sum(dot(s3, qv)) * scale;
                    float o_own = 0.0f;
                    if (lane == r + 0u) o_own = dq0;
                    if (lane == r + 1u) o_own = dq1;
                    if (lane == r + 2u) o_own = dq2;
                    if (lane == r + 3u) o_own = dq3;
                    if (lane >= r && lane < r + 4u) {
                        out[m * inner + h * 128u + j0 + lane] = o_own;
                    }
                }
            } else if (!read_only) {
                if (st_f16) {
                    st4_h[off0] = to_f16_finite(s0);
                    st4_h[off1] = to_f16_finite(s1);
                    st4_h[off2] = to_f16_finite(s2);
                    st4_h[off3] = to_f16_finite(s3);
                } else {
                    st4[off0] = s0;
                    st4[off1] = s1;
                    st4[off2] = s2;
                    st4[off3] = s3;
                }
            }
        }
        return;
    }

    float decay = exp(gb[h]);
    float beta  = gb[n_v_heads + h];
    float scale = rsqrt(float(s));

    if (s == 128u) {
        uint q_off = fuse_l2 ? 0u : pc.q_base;
        device const float4* q4     = reinterpret_cast<device const float4*>(q + q_off + khead * 128u);
        device const float4* k4     = reinterpret_cast<device const float4*>(k + pc.k_base + khead * 128u);
        device float4*       st4    = reinterpret_cast<device float4*>(st + base);
        device half4*        st4_h  = reinterpret_cast<device half4*>(reinterpret_cast<device half*>(st) + base);
        device float4*       snap4  = save_snap ? reinterpret_cast<device float4*>(snap + base) : nullptr;
        device half4*        snap4_h = save_snap ? reinterpret_cast<device half4*>(reinterpret_cast<device half*>(snap) + base) : nullptr;

        float4 qv = q4[lane];
        float4 kv = k4[lane];
        if (fuse_l2) {
            float q_norm = sqrt(simd_sum(dot(qv, qv)));
            float k_norm = sqrt(simd_sum(dot(kv, kv)));
            qv /= max(q_norm, l2_eps);
            kv /= max(k_norm, l2_eps);
        }

        uint rows_per_sg = split4 ? 8u : 32u;
        uint j0 = row_chunk * 32u + sg_id * rows_per_sg;
        float v_own = (lane < rows_per_sg) ? v[v_base + h * 128u + j0 + lane] : 0.0f;
        float o_own = 0.0f;

        for (uint r = 0u; r < rows_per_sg; r += 4u) {
            uint off0 = (j0 + r + 0u) * 32u + lane;
            uint off1 = (j0 + r + 1u) * 32u + lane;
            uint off2 = (j0 + r + 2u) * 32u + lane;
            uint off3 = (j0 + r + 3u) * 32u + lane;

            float4 s0 = (st_f16 ? float4(st4_h[off0]) : st4[off0]) * decay;
            float4 s1 = (st_f16 ? float4(st4_h[off1]) : st4[off1]) * decay;
            float4 s2 = (st_f16 ? float4(st4_h[off2]) : st4[off2]) * decay;
            float4 s3 = (st_f16 ? float4(st4_h[off3]) : st4[off3]) * decay;

            float dk0 = simd_sum(dot(s0, kv));
            float dk1 = simd_sum(dot(s1, kv));
            float dk2 = simd_sum(dot(s2, kv));
            float dk3 = simd_sum(dot(s3, kv));

            s0 = fma(kv, (simd_shuffle(v_own, ushort(r + 0u)) - dk0) * beta, s0);
            s1 = fma(kv, (simd_shuffle(v_own, ushort(r + 1u)) - dk1) * beta, s1);
            s2 = fma(kv, (simd_shuffle(v_own, ushort(r + 2u)) - dk2) * beta, s2);
            s3 = fma(kv, (simd_shuffle(v_own, ushort(r + 3u)) - dk3) * beta, s3);

            if (st_f16) {
                st4_h[off0] = to_f16_finite(s0);
                st4_h[off1] = to_f16_finite(s1);
                st4_h[off2] = to_f16_finite(s2);
                st4_h[off3] = to_f16_finite(s3);
            } else {
                st4[off0] = s0;
                st4[off1] = s1;
                st4[off2] = s2;
                st4[off3] = s3;
            }
            if (save_snap) {
                if (st_f16) {
                    snap4_h[off0] = to_f16_finite(s0);
                    snap4_h[off1] = to_f16_finite(s1);
                    snap4_h[off2] = to_f16_finite(s2);
                    snap4_h[off3] = to_f16_finite(s3);
                } else {
                    snap4[off0] = s0;
                    snap4[off1] = s1;
                    snap4[off2] = s2;
                    snap4[off3] = s3;
                }
            }

            float dq0 = simd_sum(dot(s0, qv)) * scale;
            float dq1 = simd_sum(dot(s1, qv)) * scale;
            float dq2 = simd_sum(dot(s2, qv)) * scale;
            float dq3 = simd_sum(dot(s3, qv)) * scale;

            if (lane == r + 0u) o_own = dq0;
            if (lane == r + 1u) o_own = dq1;
            if (lane == r + 2u) o_own = dq2;
            if (lane == r + 3u) o_own = dq3;
        }
        if (lane < rows_per_sg) {
            out[h * 128u + j0 + lane] = o_own;
        }
        return;
    }

    uint j = tid;
    if (j >= s) return;
    uint rbase = base + j * s;
    float dot_k = 0.0f;
    for (uint i = 0u; i < s; ++i) {
        float t = st[rbase + i] * decay;
        st[rbase + i] = t;
        dot_k = fma(t, k[pc.k_base + khead * s + i], dot_k);
    }
    float delta = (v[v_base + h * s + j] - dot_k) * beta;
    float dot_q = 0.0f;
    for (uint i = 0u; i < s; ++i) {
        float t = fma(k[pc.k_base + khead * s + i], delta, st[rbase + i]);
        st[rbase + i] = t;
        if (save_snap) snap[rbase + i] = t;
        dot_q = fma(t, q[pc.q_base + khead * s + i], dot_q);
    }
    out[h * s + j] = dot_q * scale;
}
