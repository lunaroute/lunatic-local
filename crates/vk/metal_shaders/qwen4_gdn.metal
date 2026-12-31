// LMTL_SLOTS: 0, 1, 2, 3, 4
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for Qwen4 Gated DeltaNet recurrent state update (`qwen4_gdn.metal`)
// - Hardware single-instruction `simd_sum` (replaces 10 serial shuffles/row = 320 shuffles/thread in M=4!)
// - Register-resident 128x128 state row across `m = 0..BATCH_M` with zero-copy ring snapshots
// - Coalesced 8-lane global output store (`if (lane < 8u)`) instead of 8 serial `lane == 0` scalar writes!
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 1u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif

constexpr constant uint BATCH_M    = SPEC_0;
constexpr constant bool STATE_ONLY = (SPEC_1 != 0u);

struct Pc {
    uint block;       // GDN block index 0..n_gdn
    uint n_v_heads;   // 32
    uint n_k_heads;   // 16
    uint s_v;         // 128 (32 float4s)
    uint conv_dim;    // 8192 (q=2048, k=2048, v=4096)
    uint snap_stride; // n_gdn * n_v_heads * 128 * 128 (in floats)
};

kernel void main0(
    device const float4* qkv4 [[buffer(0)]],
    device const float*  gb   [[buffer(1)]],
    device float4*       st4  [[buffer(2)]],
    device float*        outv [[buffer(3)]],
    device const uint*   fr   [[buffer(4)]],
    constant Pc&         pc   [[buffer(30)]],
    uint3                wg_id [[threadgroup_position_in_grid]],
    uint                 lane  [[thread_index_in_simdgroup]],
    uint                 sg_id [[simdgroup_index_in_threadgroup]]
) {
    device const float* qkv = reinterpret_cast<device const float*>(qkv4);
    uint h     = wg_id.x;
    uint chunk = wg_id.y; // 0..3 (32 rows per WG)
    uint s     = pc.s_v;  // 128
    uint s4    = s >> 2u; // 32
    uint khead = h % pc.n_k_heads;
    uint key_dim = pc.n_k_heads * s;
    uint val_dim = pc.n_v_heads * s;
    uint head_base4   = (pc.block * pc.n_v_heads + h) * s * s4;
    float scale = rsqrt(float(s));

    uint qb  = (khead * s) >> 2u;
    uint kb  = (key_dim + khead * s) >> 2u;
    uint cd4 = pc.conv_dim >> 2u;

    bool st_f16       = (pc.snap_stride & 0x80000000u) != 0u;
    uint snap_stride4 = (pc.snap_stride & 0x7FFFFFFFu) >> 2u;
    device half4* st_h4 = reinterpret_cast<device half4*>(st4);

    uint rmode         = fr[6];
    bool ro_verify     = (rmode & 0x20000000u) != 0u;
    bool replay_commit = (rmode & 0x40000000u) != 0u;
    bool state_only    = STATE_ONLY || ((rmode & 0x10000000u) != 0u);
    uint m_lim         = ((rmode & 0xFFu) > 0u) ? min(BATCH_M, rmode & 0xFFu) : BATCH_M;
    uint j_start       = chunk * 32u + sg_id * 8u;
    uint v_head_off    = 2u * key_dim + h * s;
    uint src_slot      = fr[1];
    uint n_slots       = max(fr[2], 1u);

#if SPEC_1 != 0
    // Lean state-only commit specialization (ReplaySSM): 0 bytes sh_st, 0 q_m/o_m registers,
    // L1-cached k/v/d/b reads -> ~20 regs/thread and full occupancy even at BATCH_M = 16!
    if (ro_verify) { return; }
    threadgroup float4 sh_k[BATCH_M][32];
    threadgroup float  sh_d[BATCH_M];
    threadgroup float  sh_b[BATCH_M];
    for (uint m = sg_id; m < m_lim; m += 4u) {
        sh_k[m][lane] = qkv4[m * cd4 + kb + lane];
        if (lane == 0u) {
            sh_d[m] = exp(gb[(2u * m) * pc.n_v_heads + h]);
            sh_b[m] = gb[(2u * m + 1u) * pc.n_v_heads + h];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        uint j = j_start + r;
        uint r_off4 = head_base4 + j * s4 + lane;
        uint src_idx = src_slot * snap_stride4 + r_off4;
        float4 st = st_f16 ? float4(st_h4[src_idx]) : st4[src_idx];
        for (uint m = 0u; m < m_lim; ++m) {
            float4 km = sh_k[m][lane];
            st *= sh_d[m];
            float dk = simd_sum(dot(st, km));
            float vm = qkv[m * pc.conv_dim + v_head_off + j];
            float dl = (vm - dk) * sh_b[m];
            st = fma(km, dl, st);
            if (!replay_commit) {
                uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
                uint dst_idx = dst_slot * snap_stride4 + r_off4;
                if (st_f16) st_h4[dst_idx] = half4(clamp(st, -65504.0f, 65504.0f));
                else        st4[dst_idx]   = st;
            }
            if (st_f16) {
                st = float4(half4(clamp(st, -65504.0f, 65504.0f)));
            }
        }
        if (replay_commit) {
            if (st_f16) st_h4[src_idx] = half4(clamp(st, -65504.0f, 65504.0f));
            else        st4[src_idx]   = st;
        }
    }
    return;
#else
    bool tree_ro       = ro_verify && ((rmode & 0x08000000u) != 0u);
    uint tree_parents0 = tree_ro ? fr[8] : 0u;
    uint tree_parents1 = (tree_ro && BATCH_M > 8u) ? fr[13] : 0u;
    uint tid           = sg_id * 32u + lane;
    threadgroup half4 sh_st[(BATCH_M > 1u) ? (BATCH_M * 128u) : 1u];

    float4 q_m[BATCH_M];
    float4 k_m[BATCH_M];
    float  d_m[BATCH_M];
    float  b_m[BATCH_M];
    float  v_m[BATCH_M];
    float  o_m[BATCH_M];

    #pragma unroll
    for (uint m = 0u; m < BATCH_M; ++m) {
        o_m[m] = 0.0f;
        if (m < m_lim) {
            q_m[m] = state_only ? float4(0.0f) : qkv4[m * cd4 + qb + lane];
            k_m[m] = qkv4[m * cd4 + kb + lane];
            d_m[m] = exp(gb[(2u * m) * pc.n_v_heads + h]);
            b_m[m] = gb[(2u * m + 1u) * pc.n_v_heads + h];
            v_m[m] = (lane < 8u) ? qkv[m * pc.conv_dim + v_head_off + j_start + lane] : 0.0f;
        } else {
            q_m[m] = float4(0.0f);
            k_m[m] = float4(0.0f);
            d_m[m] = 1.0f;
            b_m[m] = 0.0f;
            v_m[m] = 0.0f;
        }
    }

    for (uint r = 0u; r < 8u; ++r) {
        uint j = j_start + r;
        uint r_off4 = head_base4 + j * s4 + lane;
        if ((rmode & 0x04000000u) != 0u) {
            for (uint m = 0u; m < m_lim; ++m) {
                uint idx_m = fr[24u + m] * snap_stride4 + r_off4;
                float4 st_m = st_f16 ? float4(st_h4[idx_m]) : st4[idx_m];
                st_m *= d_m[m];
                float dk = simd_sum(dot(st_m, k_m[m]));
                float dl = (simd_shuffle(v_m[m], ushort(r)) - dk) * b_m[m];
                st_m = fma(k_m[m], dl, st_m);
                if (!state_only) {
                    float dq = simd_sum(dot(st_m, q_m[m])) * scale;
                    if (lane == r) o_m[m] = dq;
                }
                if (st_f16) st_h4[idx_m] = half4(clamp(st_m, -65504.0f, 65504.0f));
                else        st4[idx_m]   = st_m;
            }
            continue;
        }
        uint src_idx = src_slot * snap_stride4 + r_off4;
        float4 st = st_f16 ? float4(st_h4[src_idx]) : st4[src_idx];

        if (BATCH_M > 1u && tree_ro) {
            for (uint m = 0u; m < m_lim; ++m) {
                uint par = (BATCH_M <= 8u)
                    ? ((tree_parents0 >> (m * 4u)) & 7u)
                    : (((m < 8u ? tree_parents0 : tree_parents1) >> ((m & 7u) * 4u)) & 15u);
                float4 cur = (m == 0u)
                    ? st
                    : float4(sh_st[par * 128u + tid]);
                cur *= d_m[m];
                float dk = simd_sum(dot(cur, k_m[m]));
                float dl = (simd_shuffle(v_m[m], ushort(r)) - dk) * b_m[m];
                cur = fma(k_m[m], dl, cur);
                if (!state_only) {
                    float dq = simd_sum(dot(cur, q_m[m])) * scale;
                    if (lane == r) o_m[m] = dq;
                }
                sh_st[m * 128u + tid] = half4(clamp(cur, -65504.0f, 65504.0f));
            }
            continue;
        }

        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            if (m >= m_lim) { break; }
            st *= d_m[m];
            float dk = simd_sum(dot(st, k_m[m]));
            float dl = (simd_shuffle(v_m[m], ushort(r)) - dk) * b_m[m];
            st = fma(k_m[m], dl, st);
            if (!ro_verify && !replay_commit) {
                uint dst_slot = (BATCH_M == 1u) ? src_slot : ((src_slot + m + 1u) % n_slots);
                uint dst_idx = dst_slot * snap_stride4 + r_off4;
                if (st_f16) st_h4[dst_idx] = half4(clamp(st, -65504.0f, 65504.0f));
                else        st4[dst_idx]   = st;
            }
            if (!state_only) {
                float dq = simd_sum(dot(st, q_m[m])) * scale;
                if (lane == r) o_m[m] = dq;
            }
            if (st_f16) {
                st = float4(half4(clamp(st, -65504.0f, 65504.0f)));
            }
        }

        if (replay_commit) {
            if (st_f16) st_h4[src_idx] = half4(clamp(st, -65504.0f, 65504.0f));
            else        st4[src_idx]   = st;
        }
    }

    if (!state_only && lane < 8u) {
        uint ob = h * s + j_start + lane;
        #pragma unroll
        for (uint m = 0u; m < BATCH_M; ++m) {
            if (m >= m_lim) { break; }
            outv[m * val_dim + ob] = o_m[m];
        }
    }
#endif
}
