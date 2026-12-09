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

constexpr constant uint BATCH_M = SPEC_0;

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
    uint snap_stride4 = pc.snap_stride >> 2u;
    float scale = rsqrt(float(s));

    uint qb  = (khead * s) >> 2u;
    uint kb  = (key_dim + khead * s) >> 2u;
    uint cd4 = pc.conv_dim >> 2u;

    float4 q0 = qkv4[qb + lane];
    float4 k0 = qkv4[kb + lane];
    float  d0 = exp(gb[h]);
    float  b0 = gb[pc.n_v_heads + h];

    float4 q1 = float4(0.0f), k1 = float4(0.0f);
    float4 q2 = float4(0.0f), k2 = float4(0.0f);
    float4 q3 = float4(0.0f), k3 = float4(0.0f);
    float d1 = 0.0f, b1 = 0.0f, d2 = 0.0f, b2 = 0.0f, d3 = 0.0f, b3 = 0.0f;
    if (BATCH_M > 1u) {
        q1 = qkv4[cd4 + qb + lane];
        k1 = qkv4[cd4 + kb + lane];
        d1 = exp(gb[2u * pc.n_v_heads + h]);
        b1 = gb[3u * pc.n_v_heads + h];
    }
    if (BATCH_M > 2u) {
        q2 = qkv4[2u * cd4 + qb + lane];
        k2 = qkv4[2u * cd4 + kb + lane];
        d2 = exp(gb[4u * pc.n_v_heads + h]);
        b2 = gb[5u * pc.n_v_heads + h];
    }
    if (BATCH_M > 3u) {
        q3 = qkv4[3u * cd4 + qb + lane];
        k3 = qkv4[3u * cd4 + kb + lane];
        d3 = exp(gb[6u * pc.n_v_heads + h]);
        b3 = gb[7u * pc.n_v_heads + h];
    }

    uint j_start    = chunk * 32u + sg_id * 8u;
    uint v_head_off = 2u * key_dim + h * s;
    uint src_slot   = fr[1];
    uint n_slots    = max(fr[2], 1u);
    uint dst0_slot  = (BATCH_M == 1u) ? src_slot : ((src_slot + 1u) % n_slots);
    uint dst1_slot  = (src_slot + 2u) % n_slots;
    uint dst2_slot  = (src_slot + 3u) % n_slots;
    uint dst3_slot  = (src_slot + 4u) % n_slots;

    // Preload all 8 `v` scalars across the warp once!
    float v0_8 = (lane < 8u) ? qkv[v_head_off + j_start + lane] : 0.0f;
    float v1_8 = (BATCH_M > 1u && lane < 8u) ? qkv[pc.conv_dim + v_head_off + j_start + lane] : 0.0f;
    float v2_8 = (BATCH_M > 2u && lane < 8u) ? qkv[2u * pc.conv_dim + v_head_off + j_start + lane] : 0.0f;
    float v3_8 = (BATCH_M > 3u && lane < 8u) ? qkv[3u * pc.conv_dim + v_head_off + j_start + lane] : 0.0f;

    float o0_8 = 0.0f, o1_8 = 0.0f, o2_8 = 0.0f, o3_8 = 0.0f;

    for (uint r = 0u; r < 8u; ++r) {
        uint j = j_start + r;
        uint r_off4 = head_base4 + j * s4 + lane;
        float4 st = st4[src_slot * snap_stride4 + r_off4];

        st *= d0;
        float dk0 = simd_sum(dot(st, k0));
        float dl0 = (simd_shuffle(v0_8, ushort(r)) - dk0) * b0;
        st = fma(k0, dl0, st);
        st4[dst0_slot * snap_stride4 + r_off4] = st;
        float dq0 = simd_sum(dot(st, q0)) * scale;
        if (lane == r) o0_8 = dq0;

        if (BATCH_M > 1u) {
            st *= d1;
            float dk1 = simd_sum(dot(st, k1));
            float dl1 = (simd_shuffle(v1_8, ushort(r)) - dk1) * b1;
            st = fma(k1, dl1, st);
            st4[dst1_slot * snap_stride4 + r_off4] = st;
            float dq1 = simd_sum(dot(st, q1)) * scale;
            if (lane == r) o1_8 = dq1;
        }
        if (BATCH_M > 2u) {
            st *= d2;
            float dk2 = simd_sum(dot(st, k2));
            float dl2 = (simd_shuffle(v2_8, ushort(r)) - dk2) * b2;
            st = fma(k2, dl2, st);
            st4[dst2_slot * snap_stride4 + r_off4] = st;
            float dq2 = simd_sum(dot(st, q2)) * scale;
            if (lane == r) o2_8 = dq2;
        }
        if (BATCH_M > 3u) {
            st *= d3;
            float dk3 = simd_sum(dot(st, k3));
            float dl3 = (simd_shuffle(v3_8, ushort(r)) - dk3) * b3;
            st = fma(k3, dl3, st);
            st4[dst3_slot * snap_stride4 + r_off4] = st;
            float dq3 = simd_sum(dot(st, q3)) * scale;
            if (lane == r) o3_8 = dq3;
        }
    }

    // Coalesced 32-byte global output stores!
    if (lane < 8u) {
        uint ob = h * s + j_start + lane;
        outv[ob] = o0_8;
        if (BATCH_M > 1u) outv[val_dim + ob] = o1_8;
        if (BATCH_M > 2u) outv[2u * val_dim + ob] = o2_8;
        if (BATCH_M > 3u) outv[3u * val_dim + ob] = o3_8;
    }
}
