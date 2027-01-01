// LMTL_SLOTS: 0,1,2,3,4,5,6,7,8
// LMTL_PUSH: 30
// M5+ (Apple10, Metal 4) INT8xINT8->INT32 NAX dense prefill kernels (`qwen4_prefill_int8_nax.metal`).
// Uses `execution_simdgroups<4>` `matmul2d(64, TN, dynamic_extent | KGRP)` over direct device int8_t tensors,
// hitting ~52-58 TOPS on M5 Pro (1.8-2.0x faster than FP16 register-fed `qwen4_prefill_nax.metal` on large Q8_0
// dense projections such as `attn_qkv_gate`, `ssm_out`, `attn_output`, `attn_q`, `hc_down`, and `hc_up`).
//
// - SPEC_0 == 0: Repack `Q8_0` weights `(codes [M, K], params [M, K/32] half)` -> `(w_i8 [M, K], w_sc [M, n_grp] f32)`.
// - SPEC_0 == 1: Quantize F16 activations `x_f16 [N, K]` -> `(x_i8 [N, K], x_sc [N, n_grp] f32)` (single-pass for K=256/512/2048).
// - SPEC_0 == 2: INT8xINT8->INT32 `matmul2d(64, TN, KGRP)` + threadgroup-cached scale epilogue -> F32 (`SPEC_2==0`),
//                clamped F16 (`SPEC_2==1`), or fused `HC_LO_SILU_F16` (`SPEC_2==2`: F16 SiLU to `buf4`, F32 2*sigmoid
//                inject weights to `buf5`).
// - SPEC_0 == 3: Fused `HC_UP_MIX` (`hc` streams of `[M, K]`, `execution_simdgroup` `matmul2d(32, 32, K)` x 4 SGs,
//                zero TG barriers): accumulates `xn / (1 + exp(-g)) / hc` -> `out_f16` (`buf5`) and optionally `out_f32`
//                (`SPEC_2==0`: F32+F16 from F16 `xn`; `SPEC_2==1`: F16-only from F16 `xn`; `SPEC_2==2`: F16-only from INT8 `xn` + `xn_sc` in `buf6`).
// - SPEC_0 == 4: Companion HC inject-only `matmul2d(64, TN, KGRP)` (`TN=16`), overlapped (`bar=false`) with `M=256` `hc_down`.
// - SPEC_0 == 5: Quantize BF16 `[N, K]` -> per-row `(out_i8 [N, K], out_sc [N])` (single-pass for K=512).
// - SPEC_0 == 6: Register-fed INT8xINT8->INT32 NAX MoE Gate+Up+SwiGLU -> BF16 (`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`, `short4` dequant).
// - SPEC_0 == 7: Register-fed INT8xINT8->INT32 NAX MoE Down * rw -> F16 (`IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K`, `short4` dequant).
//   Note: SPEC_0 == 6 and 7 reuse the Splash 1.9.1 (Apache-2.0) NAX matmul lane mapping / MoE tile structure
//   and ggml (MIT) GGUF decoding conventions from `qwen4_prefill_nax.metal`; see NOTICE.
// - SPEC_1: `TN` (64 or 128); `TM` is fixed at 64.
// - SPEC_2: `OUT_MODE` (for SPEC_0==2: 0=F32, 1=F16, 2=HC_LO_SILU; for SPEC_0==3: 0=F32+F16, 1=F16 only).
// - SPEC_3: `KGRP` (0 = per-row full K, or group size e.g. 256 / 512 / 2048 dividing K).
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

constexpr constant uint KIND     = SPEC_0;
constexpr constant uint TN       = SPEC_1;
constexpr constant uint OUT_MODE = SPEC_2;
constexpr constant uint KGRP     = SPEC_3;
constexpr constant uint TM       = 64u;

struct Pc { uint M; uint N; uint K; uint pad; };

#if SPEC_0 == 0
// Vectorized Q8_0 (SPEC_2==0), Q4_0 (SPEC_2==1), or Q4_1 (SPEC_2==2) -> per-KGRP int8_t weight repack.
// Grid: [(M * n_grp).div_ceil(4), 1, 1], 128 threads (4 simdgroups, 1 simdgroup per (row, grp)).
kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const half* w_sc [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_sc [[buffer(3)]],
    device float* dummy4 [[buffer(4)]],
    device float* dummy5 [[buffer(5)]],
    device float* dummy6 [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint K = pc.K, nb32 = K / 32u;
    const uint grp_sz = (KGRP == 0u) ? K : KGRP;
    const uint n_grp = K / grp_sz;
    const uint idx = tgid.x * 4u + sg;
    const uint row = idx / n_grp;
    const uint g   = idx % n_grp;
    if (row >= pc.M) { return; }

    const uint b0 = (g * grp_sz) / 32u;
    const uint b_cnt = grp_sz / 32u;
#if SPEC_2 == 2
    // Q4_1: params are (half d, half m) per 32-element block; values are m + q * d for q in [0, 15].
    device const half2* dm_buf = reinterpret_cast<device const half2*>(w_sc);
    float amax = 0.0f;
    for (uint b = lane; b < b_cnt; b += 32u) {
        const float2 dm = float2(dm_buf[ulong(row) * nb32 + b0 + b]);
        amax = max(amax, max(fabs(dm.y), fabs(dm.y + 15.0f * dm.x)));
    }
    amax = simd_max(amax);
    const float sc_out = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) { out_sc[ulong(row) * n_grp + g] = sc_out; }

    device const uchar* src_base = codes + ulong(row) * (K >> 1u) + b0 * 16u;
    device int8_t* dst_base = out_i8 + ulong(row) * K + b0 * 32u;
    const uint n_c4 = b_cnt * 4u;
    for (uint i = lane; i < n_c4; i += 32u) {
        const uint b = i >> 2u;
        const uint j4 = (i & 3u) * 4u;
        const float2 dm = float2(dm_buf[ulong(row) * nb32 + b0 + b]);
        const float d_inv = dm.x * inv;
        const float m_inv = dm.y * inv;
        const uchar4 raw = *reinterpret_cast<device const uchar4*>(src_base + b * 16u + j4);
        const float4 vlo = fma(float4(raw & 0x0Fu), d_inv, m_inv);
        const float4 vhi = fma(float4(raw >> 4u),   d_inv, m_inv);
        *reinterpret_cast<device char4*>(dst_base + b * 32u + j4)       = char4(clamp(int4(rint(vlo)), -127, 127));
        *reinterpret_cast<device char4*>(dst_base + b * 32u + 16u + j4) = char4(clamp(int4(rint(vhi)), -127, 127));
    }
    return;
#elif SPEC_2 == 1
    float amax = 0.0f;
    for (uint b = lane; b < b_cnt; b += 32u) {
        amax = max(amax, fabs(float(w_sc[ulong(row) * nb32 + b0 + b])));
    }
    amax = simd_max(amax);
    // Q4_0 signed codes lie in [-8, 7]; expand to full [-127, 127] int8 range so out_sc = amax * 8 / 127.
    const float inv = (amax > 0.0f) ? (127.0f / (8.0f * amax)) : 0.0f;
    if (lane == 0u) { out_sc[ulong(row) * n_grp + g] = amax * (8.0f / 127.0f); }

    device const uchar* src_base = codes + ulong(row) * (K >> 1u) + b0 * 16u;
    device int8_t* dst_base = out_i8 + ulong(row) * K + b0 * 32u;
    const uint n_c4 = b_cnt * 4u; // 4 uchar4s (16 bytes) per 32-element block
    for (uint i = lane; i < n_c4; i += 32u) {
        const uint b = i >> 2u;
        const uint j4 = (i & 3u) * 4u;
        const float ratio = float(w_sc[ulong(row) * nb32 + b0 + b]) * inv;
        const uchar4 raw = *reinterpret_cast<device const uchar4*>(src_base + b * 16u + j4);
        const float4 vlo = float4(char4(raw & 0x0Fu) - char4(8)) * ratio;
        const float4 vhi = float4(char4(raw >> 4u)   - char4(8)) * ratio;
        *reinterpret_cast<device char4*>(dst_base + b * 32u + j4)       = char4(clamp(int4(rint(vlo)), -127, 127));
        *reinterpret_cast<device char4*>(dst_base + b * 32u + 16u + j4) = char4(clamp(int4(rint(vhi)), -127, 127));
    }
    return;
#else
    if (b_cnt <= 256u && (b_cnt == 8u || (b_cnt & 15u) == 0u)) {
        const uint n32 = (b_cnt + 31u) >> 5u;
        float sc_reg[8];
        float amax = 0.0f;
        for (uint c = 0u; c < n32; ++c) {
            const uint b = c * 32u + lane;
            const float s = (b < b_cnt) ? float(w_sc[ulong(row) * nb32 + b0 + b]) : 0.0f;
            sc_reg[c] = s;
            amax = max(amax, fabs(s));
        }
        amax = simd_max(amax);
        const float inv = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
        if (lane == 0u) { out_sc[ulong(row) * n_grp + g] = amax; }
        for (uint c = 0u; c < n32; ++c) { sc_reg[c] *= inv; }

        device const uchar* src_base = codes + ulong(row) * K + b0 * 32u;
        device int8_t* dst_base = out_i8 + ulong(row) * K + b0 * 32u;
        if (b_cnt == 8u) {
            const float ratio = simd_shuffle(sc_reg[0], lane >> 2u);
            const ulong off = ulong(lane) * 8u;
            const uint2 raw = *reinterpret_cast<device const uint2*>(src_base + off);
            uint2 out2;
            out2.x = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.x)) * ratio)), -127, 127)));
            out2.y = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.y)) * ratio)), -127, 127)));
            *reinterpret_cast<device uint2*>(dst_base + off) = out2;
        } else {
            const uint blk_lane = lane >> 1u;
            const uint half_off = (lane & 1u) * 16u;
            for (uint b16 = 0u; b16 < b_cnt; b16 += 16u) {
                const uint b = b16 + blk_lane;
                const float ratio = simd_shuffle(sc_reg[b >> 5u], b & 31u);
                const ulong off = ulong(b) * 32u + half_off;
                const uint4 raw = *reinterpret_cast<device const uint4*>(src_base + off);
                uint4 out4;
                out4.x = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.x)) * ratio)), -127, 127)));
                out4.y = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.y)) * ratio)), -127, 127)));
                out4.z = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.z)) * ratio)), -127, 127)));
                out4.w = as_type<uint>(char4(clamp(int4(rint(float4(as_type<char4>(raw.w)) * ratio)), -127, 127)));
                *reinterpret_cast<device uint4*>(dst_base + off) = out4;
            }
        }
        return;
    }
    float amax = 0.0f;
    for (uint b = lane; b < b_cnt; b += 32u) {
        amax = max(amax, fabs(float(w_sc[ulong(row) * nb32 + b0 + b])));
    }
    amax = simd_max(amax);
    const float inv = (amax > 0.0f) ? (1.0f / amax) : 0.0f;
    if (lane == 0u) { out_sc[ulong(row) * n_grp + g] = amax; }

    device const char4* src4 = reinterpret_cast<device const char4*>(codes + ulong(row) * K + b0 * 32u);
    device char4* dst4 = reinterpret_cast<device char4*>(out_i8 + ulong(row) * K + b0 * 32u);
    const uint n4 = grp_sz / 4u;
    for (uint i = lane; i < n4; i += 32u) {
        const uint b = i >> 3u;
        const float ratio = float(w_sc[ulong(row) * nb32 + b0 + b]) * inv;
        const float4 v = float4(src4[i]) * ratio;
        dst4[i] = char4(clamp(int4(rint(v)), -127, 127));
    }
#endif
}

#elif SPEC_0 == 1
// Quantize F16 X [N, K] -> per-KGRP int8_t [N, K] + float scales [N, n_grp].
// Grid: [(N * n_grp).div_ceil(4), 1, 1], 128 threads (4 simdgroups, 1 simdgroup per (tok, grp)).
kernel void main0(
    device const half* x_f16 [[buffer(0)]],
    device const half* dummy1 [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_sc [[buffer(3)]],
    device float* dummy4 [[buffer(4)]],
    device float* dummy5 [[buffer(5)]],
    device float* dummy6 [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint K = pc.K;
    const uint grp_sz = (KGRP == 0u) ? K : KGRP;
    const uint n_grp = K / grp_sz;
    const uint idx = tgid.x * 4u + sg;
    const uint tok = idx / n_grp;
    const uint g   = idx % n_grp;
    if (tok >= pc.N) { return; }

    const ulong base = ulong(tok) * K + g * grp_sz;
    if (grp_sz == 256u) {
        const half4 h0 = *reinterpret_cast<device const half4*>(x_f16 + base + lane * 4u);
        const half4 h1 = *reinterpret_cast<device const half4*>(x_f16 + base + 128u + lane * 4u);
        const float4 v0 = float4(h0), v1 = float4(h1);
        const float4 a0 = fabs(v0), a1 = fabs(v1);
        float amax = simd_max(max(max(max(a0.x, a0.y), max(a0.z, a0.w)), max(max(a1.x, a1.y), max(a1.z, a1.w))));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) { out_sc[ulong(tok) * n_grp + g] = sc; }
        *reinterpret_cast<device char4*>(out_i8 + base + lane * 4u) = char4(clamp(int4(rint(v0 * inv)), -127, 127));
        *reinterpret_cast<device char4*>(out_i8 + base + 128u + lane * 4u) = char4(clamp(int4(rint(v1 * inv)), -127, 127));
        return;
    }
    if (grp_sz == 512u) {
        half4 h[4];
        half amax_h = 0.0h;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            h[i] = *reinterpret_cast<device const half4*>(x_f16 + base + i * 128u + lane * 4u);
            const half4 a = fabs(h[i]);
            amax_h = max(amax_h, max(max(a.x, a.y), max(a.z, a.w)));
        }
        const float amax = simd_max(float(amax_h));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) { out_sc[ulong(tok) * n_grp + g] = sc; }
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            *reinterpret_cast<device char4*>(out_i8 + base + i * 128u + lane * 4u) = char4(clamp(int4(rint(float4(h[i]) * inv)), -127, 127));
        }
        return;
    }
    if (grp_sz == 2048u) {
        half4 h[16];
        half amax_h = 0.0h;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            h[i] = *reinterpret_cast<device const half4*>(x_f16 + base + i * 128u + lane * 4u);
            const half4 a = fabs(h[i]);
            amax_h = max(amax_h, max(max(a.x, a.y), max(a.z, a.w)));
        }
        const float amax = simd_max(float(amax_h));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) { out_sc[ulong(tok) * n_grp + g] = sc; }
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            *reinterpret_cast<device char4*>(out_i8 + base + i * 128u + lane * 4u) = char4(clamp(int4(rint(float4(h[i]) * inv)), -127, 127));
        }
        return;
    }
    float amax = 0.0f;
    for (uint k = lane * 4u; k < grp_sz; k += 128u) {
        const float4 v = fabs(float4(*reinterpret_cast<device const half4*>(x_f16 + base + k)));
        amax = max(amax, max(max(v.x, v.y), max(v.z, v.w)));
    }
    amax = simd_max(amax);
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) { out_sc[ulong(tok) * n_grp + g] = sc; }

    for (uint k = lane * 4u; k < grp_sz; k += 128u) {
        const float4 v = float4(*reinterpret_cast<device const half4*>(x_f16 + base + k)) * inv;
        *reinterpret_cast<device char4*>(out_i8 + base + k) = char4(clamp(int4(rint(v)), -127, 127));
    }
}

#elif SPEC_0 == 2
// SG4 INT8xINT8->INT32 matmul2d(64, TN, dynamic_extent | KGRP).
// Preconditions: pc.N >= 64, pc.M >= TN, pc.K % max(256, KGRP) == 0.
// Grid: [M.div_ceil(TN), N.div_ceil(64), 1], 128 threads (4 simdgroups).
kernel void main0(
    device int8_t* w_i8 [[buffer(0)]],
    device const float* w_sc [[buffer(1)]],
    device int8_t* x_i8 [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device void* out [[buffer(4)]],
    device float* out_inj [[buffer(5)]],
    device float* dummy6 [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint raw_row0 = tgid.x * TN;
    const uint raw_tok0 = tgid.y * TM;
    if (raw_row0 >= pc.M || raw_tok0 >= pc.N) { return; }
    // Clamp last tile into bounds when M % TN != 0 or N % TM != 0.
    const uint row0 = min(raw_row0, pc.M - TN);
    const uint tok0 = min(raw_tok0, pc.N - TM);
    const bool interior = (raw_row0 + TN <= pc.M) && (raw_tok0 + TM <= pc.N);

    threadgroup float s_x[TM];
    threadgroup float s_w[TN];
    const uint K = pc.K;
#if SPEC_2 == 2
    const uint lr = pc.pad & 0xFFFFu;
    const uint hc = (pc.pad >> 16u) & 0xFFu;
    const bool has_inject = ((pc.pad >> 24u) & 1u) != 0u;
    const float inv_hc = 1.0f / float(hc);
    const bool lo_interior = interior && (row0 + TN <= lr);
#endif

#if SPEC_3 == 0
    if (tid < TM) { s_x[tid] = x_sc[tok0 + tid]; }
    if (tid < TN) { s_w[tid] = w_sc[row0 + tid]; }
    constexpr auto desc = matmul2d_descriptor(int(TM), int(TN), dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ta = tensor(x_i8 + ulong(tok0) * K, extents<int, dynamic_extent, int(TM)>(int(K)), array<int, 2>{1, int(K)});
    auto tb = tensor(w_i8 + ulong(row0) * K, extents<int, dynamic_extent, int(TN)>(int(K)), array<int, 2>{1, int(K)});
    auto acc_i = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), int32_t>();
    op.run(ta, tb, acc_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

#if SPEC_2 == 2
    if (lo_interior) {
        auto acc_h = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), half>();
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (acc_i.is_valid_element(e)) {
                auto at = acc_i.get_multidimensional_index(e);
                const float v = float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]) * inv_hc;
                acc_h[e] = half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
            }
        }
        auto tc = tensor(static_cast<device half*>(out) + ulong(tok0) * lr + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(lr)});
        acc_h.store(tc);
    } else {
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (!acc_i.is_valid_element(e)) { continue; }
            auto at = acc_i.get_multidimensional_index(e);
            const uint tr = tok0 + uint(at[1]);
            const uint rr = row0 + uint(at[0]);
            if (tr >= raw_tok0 && rr >= raw_row0) {
                const float v = float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]) * inv_hc;
                if (rr < lr) {
                    static_cast<device half*>(out)[ulong(tr) * lr + rr] = half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
                } else if (has_inject && rr < lr + hc) {
                    out_inj[ulong(tr) * hc + (rr - lr)] = 2.0f / (1.0f + exp(-v));
                }
            }
        }
    }
#else
    if (interior) {
#if SPEC_2 == 0
        auto acc_f = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (acc_i.is_valid_element(e)) {
                auto at = acc_i.get_multidimensional_index(e);
                acc_f[e] = float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]);
            }
        }
        auto tc = tensor(static_cast<device float*>(out) + ulong(tok0) * pc.M + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(pc.M)});
        acc_f.store(tc);
#else
        auto acc_h = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), half>();
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (acc_i.is_valid_element(e)) {
                auto at = acc_i.get_multidimensional_index(e);
                acc_h[e] = half(clamp(float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]), -65504.0f, 65504.0f));
            }
        }
        auto tc = tensor(static_cast<device half*>(out) + ulong(tok0) * pc.M + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(pc.M)});
        acc_h.store(tc);
#endif
    } else {
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (!acc_i.is_valid_element(e)) { continue; }
            auto at = acc_i.get_multidimensional_index(e);
            const uint tr = tok0 + uint(at[1]);
            const uint rr = row0 + uint(at[0]);
            if (tr >= raw_tok0 && rr >= raw_row0) {
                const float v = float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]);
#if SPEC_2 == 0
                static_cast<device float*>(out)[ulong(tr) * pc.M + rr] = v;
#else
                static_cast<device half*>(out)[ulong(tr) * pc.M + rr] = half(clamp(v, -65504.0f, 65504.0f));
#endif
            }
        }
    }
#endif
#else
    const uint n_grp = K / KGRP;
    constexpr auto desc = matmul2d_descriptor(int(TM), int(TN), int(KGRP), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ta_all = tensor(x_i8 + ulong(tok0) * K, extents<int, dynamic_extent, int(TM)>(int(K)), array<int, 2>{1, int(K)});
    auto tb_all = tensor(w_i8 + ulong(row0) * K, extents<int, dynamic_extent, int(TN)>(int(K)), array<int, 2>{1, int(K)});
    auto part = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), int32_t>();
    auto acc  = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), float>();
    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) { acc[e] = 0.0f; }
    }
    for (uint g = 0u; g < n_grp; ++g) {
        if (tid < TM) { s_x[tid] = x_sc[ulong(tok0 + tid) * n_grp + g]; }
        if (tid < TN) { s_w[tid] = w_sc[ulong(row0 + tid) * n_grp + g]; }
        auto ta = ta_all.slice(int(g * KGRP), 0);
        auto tb = tb_all.slice(int(g * KGRP), 0);
        op.run(ta, tb, part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (part.is_valid_element(e)) {
                auto at = part.get_multidimensional_index(e);
                acc[e] = fma(float(part[e]), s_x[uint(at[1])] * s_w[uint(at[0])], acc[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

#if SPEC_2 == 2
    if (lo_interior) {
        auto acc_h = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), half>();
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                const float v = acc[e] * inv_hc;
                acc_h[e] = half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
            }
        }
        auto tc = tensor(static_cast<device half*>(out) + ulong(tok0) * lr + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(lr)});
        acc_h.store(tc);
    } else {
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) { continue; }
            auto at = acc.get_multidimensional_index(e);
            const uint tr = tok0 + uint(at[1]);
            const uint rr = row0 + uint(at[0]);
            if (tr >= raw_tok0 && rr >= raw_row0) {
                const float v = acc[e] * inv_hc;
                if (rr < lr) {
                    static_cast<device half*>(out)[ulong(tr) * lr + rr] = half(clamp(v / (1.0f + exp(-v)), -65504.0f, 65504.0f));
                } else if (has_inject && rr < lr + hc) {
                    out_inj[ulong(tr) * hc + (rr - lr)] = 2.0f / (1.0f + exp(-v));
                }
            }
        }
    }
#else
    if (interior) {
#if SPEC_2 == 0
        auto tc = tensor(static_cast<device float*>(out) + ulong(tok0) * pc.M + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(pc.M)});
        acc.store(tc);
#else
        auto acc_h = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), half>();
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) { acc_h[e] = half(clamp(acc[e], -65504.0f, 65504.0f)); }
        }
        auto tc = tensor(static_cast<device half*>(out) + ulong(tok0) * pc.M + row0, extents<int, int(TN), int(TM)>(), array<int, 2>{1, int(pc.M)});
        acc_h.store(tc);
#endif
    } else {
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (!acc.is_valid_element(e)) { continue; }
            auto at = acc.get_multidimensional_index(e);
            const uint tr = tok0 + uint(at[1]);
            const uint rr = row0 + uint(at[0]);
            if (tr >= raw_tok0 && rr >= raw_row0) {
#if SPEC_2 == 0
                static_cast<device float*>(out)[ulong(tr) * pc.M + rr] = acc[e];
#else
                static_cast<device half*>(out)[ulong(tr) * pc.M + rr] = half(clamp(acc[e], -65504.0f, 65504.0f));
#endif
            }
        }
    }
#endif
#endif
}

#elif SPEC_0 == 3
// Fused HC_UP_MIX (`hc <= 4` streams of `[M, K]`, `execution_simdgroup` `matmul2d(32, 32, K)` x 1 fragment, ZERO TG barriers!):
//   mix[tok, row] = (1 / hc) * sum_{h=0..hc-1} xn[tok, h, row] * sigmoid(dot(w_h[row], x[tok]))
// SPEC_2 == 0: F16 xn -> F32 + F16 out; SPEC_2 == 1: F16 xn -> F16 out; SPEC_2 == 2: INT8 xn (buf4) + xn_sc (buf6) -> F16 out!
// Grid: [M.div_ceil(128), N.div_ceil(32), 1], 128 threads (4 independent simdgroups, 32 rows x 32 tokens each).
kernel void main0(
    device int8_t* w_i8 [[buffer(0)]],
    device const float* w_sc [[buffer(1)]],
    device int8_t* x_i8 [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device void* xn_raw [[buffer(4)]],
    device half* out_f16 [[buffer(5)]],
    device float* out_f32 [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    constexpr uint SG_ROWS = 32u;
    constexpr uint SG_TOKS = 32u;
    const uint raw_row0 = (tgid.x * 4u + sg) * SG_ROWS;
    const uint raw_tok0 = tgid.y * SG_TOKS;
    if (raw_row0 >= pc.M || raw_tok0 >= pc.N) { return; }
    const uint row0 = min(raw_row0, pc.M - SG_ROWS);
    const uint tok0 = min(raw_tok0, pc.N - SG_TOKS);
    const bool interior = (raw_row0 + SG_ROWS <= pc.M) && (raw_tok0 + SG_TOKS <= pc.N);

    const uint K = pc.K;
    const uint hc = pc.pad;
    const float inv_hc = 1.0f / float(hc);
    threadgroup float s_x[4][SG_TOKS];
    threadgroup float s_w[4][4][SG_ROWS];
#if SPEC_2 == 2
    threadgroup float s_xn[4][SG_TOKS];
    s_xn[sg][lane] = out_f32[tok0 + lane] * inv_hc;
#endif

    s_x[sg][lane] = x_sc[tok0 + lane];
    for (uint h = 0u; h < hc; ++h) {
        s_w[sg][h][lane] = w_sc[ulong(h) * pc.M + row0 + lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

#if SPEC_3 == 0
    constexpr auto desc = matmul2d_descriptor(int(SG_TOKS), int(SG_ROWS), dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    auto ta = tensor(x_i8 + ulong(tok0) * K, extents<int, dynamic_extent, int(SG_TOKS)>(int(K)), array<int, 2>{1, int(K)});
    auto tb0 = tensor(w_i8 + ulong(row0) * K, extents<int, dynamic_extent, int(SG_ROWS)>(int(K)), array<int, 2>{1, int(K)});
#else
    constexpr auto desc = matmul2d_descriptor(int(SG_TOKS), int(SG_ROWS), int(SPEC_3), false, true, false, matmul2d_descriptor::mode::multiply);
    auto ta = tensor(x_i8 + ulong(tok0) * K, extents<int, int(SPEC_3), int(SG_TOKS)>(), array<int, 2>{1, int(K)});
    auto tb0 = tensor(w_i8 + ulong(row0) * K, extents<int, int(SPEC_3), int(SG_ROWS)>(), array<int, 2>{1, int(K)});
#endif
    matmul2d<desc, execution_simdgroup> op;
    auto acc_i = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb0), int32_t>();
    auto mix   = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb0), float>();
    auto xn_ct = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb0), half>();
    #pragma unroll
    for (ushort e = 0; e < mix.get_capacity(); ++e) {
        if (mix.is_valid_element(e)) { mix[e] = 0.0f; }
    }

    for (uint h = 0u; h < hc; ++h) {
#if SPEC_3 == 0
        auto tb = tensor(w_i8 + ulong(h * pc.M + row0) * K, extents<int, dynamic_extent, int(SG_ROWS)>(int(K)), array<int, 2>{1, int(K)});
#else
        auto tb = tensor(w_i8 + ulong(h * pc.M + row0) * K, extents<int, int(SPEC_3), int(SG_ROWS)>(), array<int, 2>{1, int(K)});
#endif
        op.run(ta, tb, acc_i);
#if SPEC_2 == 2
        device const int8_t* xn_h = static_cast<device const int8_t*>(xn_raw) + ulong(tok0 * hc + h) * pc.M + row0;
        const ulong xn_stride = ulong(hc) * pc.M;
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); e += 4) {
            if (acc_i.is_valid_element(e)) {
                auto at = acc_i.get_multidimensional_index(e);
                const uint c0 = uint(at[0]), r0 = uint(at[1]);
                const char4 xv = *reinterpret_cast<device const char4*>(xn_h + ulong(r0) * xn_stride + c0);
                const float sx = s_x[sg][r0];
                const float4 sw = *reinterpret_cast<threadgroup const float4*>(&s_w[sg][h][c0]);
                const float4 g = float4(acc_i[e], acc_i[e + 1], acc_i[e + 2], acc_i[e + 3]) * (sx * sw);
                const float4 add = float4(xv) / (1.0f + exp(-g));
                mix[e]     += add.x;
                mix[e + 1] += add.y;
                mix[e + 2] += add.z;
                mix[e + 3] += add.w;
            }
        }
#else
        auto txn = tensor(static_cast<device half*>(xn_raw) + ulong(tok0 * hc + h) * pc.M + row0, extents<int, int(SG_ROWS), int(SG_TOKS)>(), array<int, 2>{1, int(hc * pc.M)});
        xn_ct.load(txn);
        #pragma unroll
        for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
            if (acc_i.is_valid_element(e)) {
                auto at = acc_i.get_multidimensional_index(e);
                const float g = float(acc_i[e]) * (s_x[sg][uint(at[1])] * s_w[sg][h][uint(at[0])]);
                mix[e] += float(xn_ct[e]) / (1.0f + exp(-g));
            }
        }
#endif
    }

    if (interior) {
#if SPEC_2 == 0
        #pragma unroll
        for (ushort e = 0; e < mix.get_capacity(); ++e) {
            if (mix.is_valid_element(e)) { mix[e] *= inv_hc; }
        }
        auto tc_f = tensor(out_f32 + ulong(tok0) * pc.M + row0, extents<int, int(SG_ROWS), int(SG_TOKS)>(), array<int, 2>{1, int(pc.M)});
        mix.store(tc_f);
        #pragma unroll
        for (ushort e = 0; e < mix.get_capacity(); ++e) {
            if (mix.is_valid_element(e)) { xn_ct[e] = half(clamp(mix[e], -65504.0f, 65504.0f)); }
        }
        auto tc_h = tensor(out_f16 + ulong(tok0) * pc.M + row0, extents<int, int(SG_ROWS), int(SG_TOKS)>(), array<int, 2>{1, int(pc.M)});
        xn_ct.store(tc_h);
#elif SPEC_2 == 1
        #pragma unroll
        for (ushort e = 0; e < mix.get_capacity(); ++e) {
            if (mix.is_valid_element(e)) { xn_ct[e] = half(clamp(mix[e] * inv_hc, -65504.0f, 65504.0f)); }
        }
        auto tc_h = tensor(out_f16 + ulong(tok0) * pc.M + row0, extents<int, int(SG_ROWS), int(SG_TOKS)>(), array<int, 2>{1, int(pc.M)});
        xn_ct.store(tc_h);
#else
        #pragma unroll
        for (ushort e = 0; e < mix.get_capacity(); ++e) {
            if (mix.is_valid_element(e)) {
                auto at = mix.get_multidimensional_index(e);
                xn_ct[e] = half(clamp(mix[e] * s_xn[sg][uint(at[1])], -65504.0f, 65504.0f));
            }
        }
        auto tc_h = tensor(out_f16 + ulong(tok0) * pc.M + row0, extents<int, int(SG_ROWS), int(SG_TOKS)>(), array<int, 2>{1, int(pc.M)});
        xn_ct.store(tc_h);
#endif
    } else {
        #pragma unroll
        for (ushort e = 0; e < mix.get_capacity(); ++e) {
            if (!mix.is_valid_element(e)) { continue; }
            auto at = mix.get_multidimensional_index(e);
            const uint rr = row0 + uint(at[0]);
            const uint tr = tok0 + uint(at[1]);
            if (tr >= raw_tok0 && rr >= raw_row0) {
#if SPEC_2 == 2
                const float v = mix[e] * s_xn[sg][uint(at[1])];
                out_f16[ulong(tr) * pc.M + rr] = half(clamp(v, -65504.0f, 65504.0f));
#else
                const float v = mix[e] * inv_hc;
#if SPEC_2 == 0
                out_f32[ulong(tr) * pc.M + rr] = v;
#endif
                out_f16[ulong(tr) * pc.M + rr] = half(clamp(v, -65504.0f, 65504.0f));
#endif
            }
        }
    }
}

#elif SPEC_0 == 4
// Companion HC inject-only INT8 NAX kernel (`rows [lr .. lr + hc)` inside clamped `[lr + hc - TN .. lr + hc)`).
// Lets `hc_down` run exact `M = lr` (2 tiles of TN=128) in parallel with this tiny TN=32/16 tail instead of a 3rd 128-row tile!
// Grid: [1, N.div_ceil(64), 1], 128 threads (4 simdgroups).
kernel void main0(
    device int8_t* w_i8 [[buffer(0)]],
    device const float* w_sc [[buffer(1)]],
    device int8_t* x_i8 [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device float* out_inj [[buffer(4)]],
    device float* dummy5 [[buffer(5)]],
    device float* dummy6 [[buffer(6)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint raw_tok0 = tgid.y * TM;
    if (raw_tok0 >= pc.N) { return; }
    const uint lr = pc.pad & 0xFFFFu;
    const uint hc = (pc.pad >> 16u) & 0xFFu;
    const uint row0 = lr + hc - TN;
    const uint tok0 = min(raw_tok0, pc.N - TM);
    const float inv_hc = 1.0f / float(hc);
    const uint K = pc.K;

    threadgroup float s_x[TM];
    threadgroup float s_w[TN];

#if SPEC_3 == 0
    if (tid < TM) { s_x[tid] = x_sc[tok0 + tid]; }
    if (tid < TN) { s_w[tid] = w_sc[row0 + tid]; }
    constexpr auto desc = matmul2d_descriptor(int(TM), int(TN), dynamic_extent, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ta = tensor(x_i8 + ulong(tok0) * K, extents<int, dynamic_extent, int(TM)>(int(K)), array<int, 2>{1, int(K)});
    auto tb = tensor(w_i8 + ulong(row0) * K, extents<int, dynamic_extent, int(TN)>(int(K)), array<int, 2>{1, int(K)});
    auto acc_i = op.template get_destination_cooperative_tensor<decltype(ta), decltype(tb), int32_t>();
    op.run(ta, tb, acc_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (ushort e = 0; e < acc_i.get_capacity(); ++e) {
        if (!acc_i.is_valid_element(e)) { continue; }
        auto at = acc_i.get_multidimensional_index(e);
        const uint rr = row0 + uint(at[0]);
        const uint tr = tok0 + uint(at[1]);
        if (rr >= lr && rr < lr + hc && tr >= raw_tok0) {
            const float v = float(acc_i[e]) * (s_x[uint(at[1])] * s_w[uint(at[0])]) * inv_hc;
            out_inj[ulong(tr) * hc + (rr - lr)] = 2.0f / (1.0f + exp(-v));
        }
    }
#else
    const uint n_grp = K / KGRP;
    constexpr auto desc = matmul2d_descriptor(int(TM), int(TN), int(KGRP), false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto ta_all = tensor(x_i8 + ulong(tok0) * K, extents<int, dynamic_extent, int(TM)>(int(K)), array<int, 2>{1, int(K)});
    auto tb_all = tensor(w_i8 + ulong(row0) * K, extents<int, dynamic_extent, int(TN)>(int(K)), array<int, 2>{1, int(K)});
    auto part = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), int32_t>();
    auto acc  = op.template get_destination_cooperative_tensor<decltype(ta_all.slice(0, 0)), decltype(tb_all.slice(0, 0)), float>();
    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) { acc[e] = 0.0f; }
    }
    for (uint g = 0u; g < n_grp; ++g) {
        if (tid < TM) { s_x[tid] = x_sc[ulong(tok0 + tid) * n_grp + g]; }
        if (tid < TN) { s_w[tid] = w_sc[ulong(row0 + tid) * n_grp + g]; }
        auto ta = ta_all.slice(int(g * KGRP), 0);
        auto tb = tb_all.slice(int(g * KGRP), 0);
        op.run(ta, tb, part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (ushort e = 0; e < acc.get_capacity(); ++e) {
            if (part.is_valid_element(e)) {
                auto at = part.get_multidimensional_index(e);
                acc[e] = fma(float(part[e]), s_x[uint(at[1])] * s_w[uint(at[0])], acc[e]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort e = 0; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) { continue; }
        auto at = acc.get_multidimensional_index(e);
        const uint rr = row0 + uint(at[0]);
        const uint tr = tok0 + uint(at[1]);
        if (rr >= lr && rr < lr + hc && tr >= raw_tok0) {
            const float v = acc[e] * inv_hc;
            out_inj[ulong(tr) * hc + (rr - lr)] = 2.0f / (1.0f + exp(-v));
        }
    }
#endif
}

#elif SPEC_0 == 5
// Quantize BF16 `[N, K]` (e.g. MoE `i_med0` `[total_slots, 512]`) -> per-row full-K `(out_i8 [N, K], out_sc [N])`.
// Fast single-pass register path for `K == 512` (reads `x_bf16` once instead of twice -> 2x lower DRAM traffic!).
// Grid: [N.div_ceil(4), 1, 1], 128 threads (4 simdgroups, 1 SG per row).
kernel void main0(
    device const bfloat* x_bf16 [[buffer(0)]],
    device const half* dummy1 [[buffer(1)]],
    device int8_t* out_i8 [[buffer(2)]],
    device float* out_sc [[buffer(3)]],
    device float* dummy4 [[buffer(4)]],
    device float* dummy5 [[buffer(5)]],
    device float* dummy6 [[buffer(6)]],
    device float* dummy7 [[buffer(7)]],
    device float* dummy8 [[buffer(8)]],
    constant Pc& pc [[buffer(30)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.x * 4u + sg;
    if (row >= pc.N) { return; }
    const uint K = pc.K;
    const ulong base = ulong(row) * K;
    if (K == 512u) {
        float4 v0, v1, v2, v3;
        const uint4 r0 = *reinterpret_cast<device const uint4*>(x_bf16 + base + lane * 8u);
        const uint4 r1 = *reinterpret_cast<device const uint4*>(x_bf16 + base + 256u + lane * 8u);
        v0 = float4(as_type<bfloat4>(r0.xy));
        v1 = float4(as_type<bfloat4>(r0.zw));
        v2 = float4(as_type<bfloat4>(r1.xy));
        v3 = float4(as_type<bfloat4>(r1.zw));
        const float4 a = max(max(fabs(v0), fabs(v1)), max(fabs(v2), fabs(v3)));
        const float amax = simd_max(max(max(a.x, a.y), max(a.z, a.w)));
        const float sc = amax * (1.0f / 127.0f);
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (lane == 0u) { out_sc[row] = sc; }
        uint2 o0, o1;
        o0.x = as_type<uint>(char4(clamp(int4(rint(v0 * inv)), -127, 127)));
        o0.y = as_type<uint>(char4(clamp(int4(rint(v1 * inv)), -127, 127)));
        o1.x = as_type<uint>(char4(clamp(int4(rint(v2 * inv)), -127, 127)));
        o1.y = as_type<uint>(char4(clamp(int4(rint(v3 * inv)), -127, 127)));
        *reinterpret_cast<device uint2*>(out_i8 + base + lane * 8u)        = o0;
        *reinterpret_cast<device uint2*>(out_i8 + base + 256u + lane * 8u) = o1;
        return;
    }
    float amax = 0.0f;
    for (uint k = lane * 4u; k < K; k += 128u) {
        const float4 a = fabs(float4(*reinterpret_cast<device const bfloat4*>(x_bf16 + base + k)));
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }
    amax = simd_max(amax);
    const float sc = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) { out_sc[row] = sc; }
    for (uint k = lane * 4u; k < K; k += 128u) {
        const float4 v = float4(*reinterpret_cast<device const bfloat4*>(x_bf16 + base + k)) * inv;
        *reinterpret_cast<device char4*>(out_i8 + base + k) = char4(clamp(int4(rint(v)), -127, 127));
    }
}

#elif SPEC_0 == 6 || SPEC_0 == 7
// Register-fed INT8xINT8->INT32 NAX MoE (`execution_simdgroup` `matmul2d(16, 32, 32)`).
// Pure 16-bit integer `short4` fixed-point dequant (ZERO float/half/rint in inner loop!).
// - SPEC_0 == 6: MoE Gate + Up + SwiGLU -> BF16 (2 SGs = 32 cols/TG).
// - SPEC_0 == 7: MoE Down * routing_weight -> F16 (2 independent SGs = 64 cols/TG).
// - SPEC_1: FMT (0 = IQ4_XS, 1 = Q4_K, 2 = Q5_K, 4 = Q6_K).
constexpr constant uint MFMT = SPEC_1;
constexpr constant uint MCOLS = 32u;
constexpr constant uint MFRAG = 16u;
constexpr constant uint MFMAX = 2u;
constexpr constant uint MTOKS = MFMAX * MFRAG;
constexpr constant uint MR_LANE = MFRAG / 8u; // 2
constexpr constant uint MCB = (MFMT == 0u || MFMT == 1u) ? 128u : ((MFMT == 2u) ? 160u : 192u);
constexpr constant uint MPB = (MFMT == 0u) ? 8u : ((MFMT == 4u) ? 18u : 16u);
constexpr constant uint MHALVES = (MFMT == 4u) ? 2u : 1u;

#if SPEC_1 == 1 || SPEC_1 == 2
typedef short2 MCoef;
#else
typedef short MCoef;
#endif

constant short IQ4NL_S[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline uint mlane_k(uint lane) { return ((lane >> 3u) & 1u) * 8u + (lane & 1u) * 4u; }
inline uint mlane_row(uint lane) { return ((lane >> 4u) & 1u) * 4u + ((lane >> 1u) & 3u); }
inline uint2 mrun_at(uint q, uint lane) { return uint2(mlane_row(lane) + 8u * (q % 2u), mlane_k(lane) + 16u * (q / 2u)); }

// Compute row `lane`'s full-K maximum weight magnitude across all `blocks` super-blocks.
inline float row_amax_i8(device const uchar* pw, uint blocks) {
    float amax = 0.0f;
    for (uint blk = 0u; blk < blocks; ++blk) {
        device const uchar* p = pw + blk * MPB;
#if SPEC_1 == 0
        const uint2 v = *reinterpret_cast<device const uint2*>(p);
        const float d = fabs(float(as_type<half2>(v.x).x));
        int max_ls = 0;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            const uint l = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
            max_ls = max(max_ls, abs(int(l) - 32));
        }
        amax = max(amax, d * 127.0f * float(max_ls));
#elif SPEC_1 == 1 || SPEC_1 == 2
        const uint4 v = *reinterpret_cast<device const uint4*>(p);
        const float2 dm = float2(as_type<half2>(v.x));
        constexpr float QMAX = (SPEC_1 == 1) ? 15.0f : 31.0f;
        #pragma unroll
        for (uint ib = 0u; ib < 8u; ++ib) {
            uint sc_u, mn_u;
            if (ib < 4u) {
                sc_u = (v.y >> (8u * ib)) & 63u;
                mn_u = (v.z >> (8u * ib)) & 63u;
            } else {
                const uint sh = 8u * (ib - 4u);
                sc_u = ((v.w >> sh) & 0xFu) | (((v.y >> sh) >> 2u) & 0x30u);
                mn_u = ((v.w >> (sh + 4u)) & 0xFu) | (((v.z >> sh) >> 2u) & 0x30u);
            }
            const float s = dm.x * float(sc_u);
            const float m = -dm.y * float(mn_u);
            amax = max(amax, max(fabs(m), fabs(fma(QMAX, s, m))));
        }
#else
        const float d = fabs(float(*reinterpret_cast<device const half*>(p + 16u)));
        device const char* scp = reinterpret_cast<device const char*>(p);
        int max_sc = 0;
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) { max_sc = max(max_sc, abs(int(scp[i]))); }
        amax = max(amax, d * 32.0f * float(max_sc));
#endif
    }
    return amax;
}

// Unpack one 256-weight super-block header for row `lane` using precomputed `row_inv_fp = (125.0 * 128.0) / row_amax`.
inline void unpack_blk_i8(device const uchar* p, threadgroup MCoef* stage, float row_inv_fp, uint lane) {
#if SPEC_1 == 0
    const uint2 v = *reinterpret_cast<device const uint2*>(p);
    const float ds = float(as_type<half2>(v.x).x) * row_inv_fp;
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        const uint l = ((v.y >> (4u * ib)) & 0xFu) | (((v.x >> (16u + 2u * ib)) & 3u) << 4u);
        stage[ib * 32u + lane] = short(rint(ds * float(int(l) - 32)));
    }
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint4 v = *reinterpret_cast<device const uint4*>(p);
    const float2 dm = float2(as_type<half2>(v.x)) * row_inv_fp;
    #pragma unroll
    for (uint ib = 0u; ib < 8u; ++ib) {
        uint sc_u, mn_u;
        if (ib < 4u) {
            sc_u = (v.y >> (8u * ib)) & 63u;
            mn_u = (v.z >> (8u * ib)) & 63u;
        } else {
            const uint sh = 8u * (ib - 4u);
            sc_u = ((v.w >> sh) & 0xFu) | (((v.y >> sh) >> 2u) & 0x30u);
            mn_u = ((v.w >> (sh + 4u)) & 0xFu) | (((v.z >> sh) >> 2u) & 0x30u);
        }
        stage[ib * 32u + lane] = short2(short(rint(dm.x * float(sc_u))), short(rint(-dm.y * float(mn_u)) + 64.0f));
    }
#else
    const float ds = float(*reinterpret_cast<device const half*>(p + 16u)) * row_inv_fp;
    device const char* scp = reinterpret_cast<device const char*>(p);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        stage[i * 32u + lane] = short(rint(ds * float(scp[i])));
    }
#endif
}

inline void chunk_i8(
    device const uchar* codes, uint ib, uint c,
    threadgroup const short2* lut, MCoef s, MCoef s_hi,
    thread char4& lo, thread char4& hi
) {
#if SPEC_1 == 0
    const uint v = *reinterpret_cast<device const uint*>(codes + ib * 16u + c * 4u);
    uint a = v & 0x0F0F0F0Fu, b = (v >> 4u) & 0x0F0F0F0Fu;
    a |= a >> 4u;
    b |= b >> 4u;
    lo = char4((short4(lut[a & 0xFFu], lut[(a >> 16u) & 0xFFu]) * s + short4(64)) >> 7);
    hi = char4((short4(lut[b & 0xFFu], lut[(b >> 16u) & 0xFFu]) * s + short4(64)) >> 7);
#elif SPEC_1 == 1 || SPEC_1 == 2
    const uint sh = (ib & 1u) * 4u;
    #if SPEC_1 == 1
    device const uint* q = reinterpret_cast<device const uint*>(codes + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = (uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu;
    #else
    device const uint* h = reinterpret_cast<device const uint*>(codes + c * 4u);
    device const uint* q = reinterpret_cast<device const uint*>(codes + 32u + (ib >> 1u) * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> sh) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> ib) & 0x01010101u) << 4u);
    #endif
    lo = char4((short4(as_type<uchar4>(v.x)) * s.x + s.y) >> 7);
    hi = char4((short4(as_type<uchar4>(v.y)) * s.x + s.y) >> 7);
#else
    const uint r = ib & 3u, part = ib >> 2u;
    device const uint* q = reinterpret_cast<device const uint*>(codes + part * 64u + (r & 1u) * 32u + c * 4u);
    device const uint* h = reinterpret_cast<device const uint*>(codes + 128u + part * 32u + c * 4u);
    const uint2 v = ((uint2(q[0], q[4]) >> ((r >> 1u) * 4u)) & 0x0F0F0F0Fu) | (((uint2(h[0], h[4]) >> (2u * r)) & 0x03030303u) << 4u);
    lo = char4(((short4(as_type<uchar4>(v.x)) - short4(32)) * s + short4(64)) >> 7);
    hi = char4(((short4(as_type<uchar4>(v.y)) - short4(32)) * s_hi + short4(64)) >> 7);
#endif
}

struct MWeights {
    device const uchar* codes;
    device const uchar* params;
    uint blocks;
};
typedef float4 MSums[MFMAX][MR_LANE * 2u];

template <uint F>
inline void sums_of_i8(
    thread device const int8_t* (&rows)[MFMAX][MR_LANE],
    thread const float4 (&xsc_v)[MFMAX],
    MWeights w,
    float row_inv_fp,
    threadgroup const short2* lut,
    threadgroup MCoef* stage,
    threadgroup const float* w_sc,
    uint lane,
    thread MSums& out
) {
    constexpr auto desc = matmul2d_descriptor(int(MFRAG), int(MCOLS), 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroup> op;
    auto a  = op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto b  = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto p0 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
    auto p1 = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), int32_t>();
    constexpr ushort P_ELEMS = ushort(MFRAG);
    #pragma unroll
    for (ushort e = 0; e < P_ELEMS; ++e) {
        p0[e] = 0;
        if (F > 1u) { p1[e] = 0; }
    }
    const uint y = mlane_row(lane), lk = mlane_k(lane), c = lk / 4u;
    const ulong c8 = ulong(8u * w.blocks) * MCB;
    device const uchar* cw = w.codes + ulong(y * w.blocks) * MCB;
    device const uchar* pw = w.params + ulong(lane * w.blocks) * MPB;

    for (uint blk = 0u; blk < w.blocks; ++blk) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        unpack_blk_i8(pw + blk * MPB, stage, row_inv_fp, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#if SPEC_1 == 1
        // Q4_K pair-load: `ib = 2*p` (low nibble) and `ib = 2*p+1` (high nibble) share the exact same `q[0], q[4]`!
        for (uint p = 0u; p < 4u; ++p) {
            uint2 rq[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uint* qp = reinterpret_cast<device const uint*>(cw + j * c8 + blk * MCB + p * 32u + c * 4u);
                rq[j] = uint2(qp[0], qp[4]);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint ib = p * 2u + sub;
                const uint sh = sub * 4u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const MCoef s = stage[ib * 32u + y + 8u * j];
                    const uint2 v = (rq[j] >> sh) & 0x0F0F0F0Fu;
                    const char4 lo = char4((short4(as_type<uchar4>(v.x)) * s.x + s.y) >> 7);
                    const char4 hi = char4((short4(as_type<uchar4>(v.y)) * s.x + s.y) >> 7);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        b[4u * j + i] = lo[i];
                        b[16u + 4u * j + i] = hi[i];
                    }
                }
                const uint at = (blk * 8u + ib) * 32u;
                #pragma unroll
                for (uint f = 0u; f < F; ++f) {
                    #pragma unroll
                    for (uint r = 0u; r < MR_LANE; ++r) {
                        const char4 v0 = *reinterpret_cast<device const char4*>(rows[f][r] + at);
                        const char4 v1 = *reinterpret_cast<device const char4*>(rows[f][r] + at + 16u);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            a[4u * r + i] = v0[i];
                            a[8u + 4u * r + i] = v1[i];
                        }
                    }
                    if (f == 0u) { op.run(a, b, p0); } else { op.run(a, b, p1); }
                }
            }
        }
#elif SPEC_1 == 2
        // Q5_K hoist: `h[0], h[4]` is shared across ALL 8 `ib`s (8x fewer loads!), `q[0], q[4]` across pairs (2x fewer)!
        uint2 rh[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            device const uint* hp = reinterpret_cast<device const uint*>(cw + j * c8 + blk * MCB + c * 4u);
            rh[j] = uint2(hp[0], hp[4]);
        }
        for (uint p = 0u; p < 4u; ++p) {
            uint2 rq[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uint* qp = reinterpret_cast<device const uint*>(cw + j * c8 + blk * MCB + 32u + p * 32u + c * 4u);
                rq[j] = uint2(qp[0], qp[4]);
            }
            #pragma unroll
            for (uint sub = 0u; sub < 2u; ++sub) {
                const uint ib = p * 2u + sub;
                const uint sh = sub * 4u;
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    const MCoef s = stage[ib * 32u + y + 8u * j];
                    const uint2 v = ((rq[j] >> sh) & 0x0F0F0F0Fu) | (((rh[j] >> ib) & 0x01010101u) << 4u);
                    const char4 lo = char4((short4(as_type<uchar4>(v.x)) * s.x + s.y) >> 7);
                    const char4 hi = char4((short4(as_type<uchar4>(v.y)) * s.x + s.y) >> 7);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        b[4u * j + i] = lo[i];
                        b[16u + 4u * j + i] = hi[i];
                    }
                }
                const uint at = (blk * 8u + ib) * 32u;
                #pragma unroll
                for (uint f = 0u; f < F; ++f) {
                    #pragma unroll
                    for (uint r = 0u; r < MR_LANE; ++r) {
                        const char4 v0 = *reinterpret_cast<device const char4*>(rows[f][r] + at);
                        const char4 v1 = *reinterpret_cast<device const char4*>(rows[f][r] + at + 16u);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            a[4u * r + i] = v0[i];
                            a[8u + 4u * r + i] = v1[i];
                        }
                    }
                    if (f == 0u) { op.run(a, b, p0); } else { op.run(a, b, p1); }
                }
            }
        }
#elif SPEC_1 == 4
        // Q6_K hoist: `h[0], h[4]` shared across 4 `ib`s per half, `q` shared across pairs (r=0,2 and r=1,3)!
        for (uint part = 0u; part < 2u; ++part) {
            uint2 rh[4];
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                device const uint* hp = reinterpret_cast<device const uint*>(cw + j * c8 + blk * MCB + 128u + part * 32u + c * 4u);
                rh[j] = uint2(hp[0], hp[4]);
            }
            for (uint q_idx = 0u; q_idx < 2u; ++q_idx) {
                uint2 rq[4];
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    device const uint* qp = reinterpret_cast<device const uint*>(cw + j * c8 + blk * MCB + part * 64u + q_idx * 32u + c * 4u);
                    rq[j] = uint2(qp[0], qp[4]);
                }
                #pragma unroll
                for (uint hi_nib = 0u; hi_nib < 2u; ++hi_nib) {
                    const uint r_sub = hi_nib * 2u + q_idx;
                    const uint ib = part * 4u + r_sub;
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        const MCoef s = stage[ib * 64u + y + 8u * j];
                        const MCoef s_hi = stage[(ib * 2u + 1u) * 32u + y + 8u * j];
                        const uint2 v = ((rq[j] >> (hi_nib * 4u)) & 0x0F0F0F0Fu) | (((rh[j] >> (2u * r_sub)) & 0x03030303u) << 4u);
                        const char4 lo = char4(((short4(as_type<uchar4>(v.x)) - short4(32)) * s + short4(64)) >> 7);
                        const char4 hi = char4(((short4(as_type<uchar4>(v.y)) - short4(32)) * s_hi + short4(64)) >> 7);
                        #pragma unroll
                        for (uint i = 0u; i < 4u; ++i) {
                            b[4u * j + i] = lo[i];
                            b[16u + 4u * j + i] = hi[i];
                        }
                    }
                    const uint at = (blk * 8u + ib) * 32u;
                    #pragma unroll
                    for (uint f = 0u; f < F; ++f) {
                        #pragma unroll
                        for (uint r = 0u; r < MR_LANE; ++r) {
                            const char4 v0 = *reinterpret_cast<device const char4*>(rows[f][r] + at);
                            const char4 v1 = *reinterpret_cast<device const char4*>(rows[f][r] + at + 16u);
                            #pragma unroll
                            for (uint i = 0u; i < 4u; ++i) {
                                a[4u * r + i] = v0[i];
                                a[8u + 4u * r + i] = v1[i];
                            }
                        }
                        if (f == 0u) { op.run(a, b, p0); } else { op.run(a, b, p1); }
                    }
                }
            }
        }
#else
        for (uint ib = 0u; ib < 8u; ++ib) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                const MCoef s = stage[ib * MHALVES * 32u + y + 8u * j];
                const MCoef s_hi = (MHALVES > 1u) ? stage[(ib * MHALVES + 1u) * 32u + y + 8u * j] : s;
                char4 lo, hi;
                chunk_i8(cw + j * c8 + blk * MCB, ib, c, lut, s, s_hi, lo, hi);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) {
                    b[4u * j + i] = lo[i];
                    b[16u + 4u * j + i] = hi[i];
                }
            }
            const uint at = (blk * 8u + ib) * 32u;
            #pragma unroll
            for (uint f = 0u; f < F; ++f) {
                #pragma unroll
                for (uint r = 0u; r < MR_LANE; ++r) {
                    const char4 v0 = *reinterpret_cast<device const char4*>(rows[f][r] + at);
                    const char4 v1 = *reinterpret_cast<device const char4*>(rows[f][r] + at + 16u);
                    #pragma unroll
                    for (uint i = 0u; i < 4u; ++i) {
                        a[4u * r + i] = v0[i];
                        a[8u + 4u * r + i] = v1[i];
                    }
                }
                if (f == 0u) { op.run(a, b, p0); } else { op.run(a, b, p1); }
            }
        }
#endif
    }
    const float4 ws_lo = *reinterpret_cast<threadgroup const float4*>(&w_sc[lk]);
    const float4 ws_hi = *reinterpret_cast<threadgroup const float4*>(&w_sc[lk + 16u]);
    #pragma unroll
    for (uint r = 0u; r < MR_LANE; ++r) {
        const uint e0 = 4u * r;
        const uint e1 = 8u + 4u * r;
        out[0][2u * r]      = float4(p0[e0], p0[e0 + 1u], p0[e0 + 2u], p0[e0 + 3u]) * (ws_lo * xsc_v[0][r]);
        out[0][2u * r + 1u] = float4(p0[e1], p0[e1 + 1u], p0[e1 + 2u], p0[e1 + 3u]) * (ws_hi * xsc_v[0][r]);
        if (F > 1u) {
            out[1][2u * r]      = float4(p1[e0], p1[e0 + 1u], p1[e0 + 2u], p1[e0 + 3u]) * (ws_lo * xsc_v[1][r]);
            out[1][2u * r + 1u] = float4(p1[e1], p1[e1 + 1u], p1[e1 + 2u], p1[e1 + 3u]) * (ws_hi * xsc_v[1][r]);
        }
    }
}

struct MoePc { uint M; uint K; uint k_exp; };

kernel void main0(
    device const uchar* codes [[buffer(0)]],
    device const uchar* params [[buffer(1)]],
    device const int8_t* x_i8 [[buffer(2)]],
    device const float* x_sc [[buffer(3)]],
    device const uint* sslots [[buffer(4)]],
    device const uint* ttab [[buffer(5)]],
    device const uchar* aux [[buffer(6)]],      // SPEC_0==6: up_codes; SPEC_0==7: routing weights (float*)
    device const uchar* up_params [[buffer(7)]], // SPEC_0==6: up_params
    device void* out [[buffer(8)]],             // SPEC_0==6: BF16; SPEC_0==7: F16
    constant MoePc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    if (tgid.y >= ttab[0]) { return; }
    const uint eid = ttab[1u + tgid.y * 3u], start = ttab[2u + tgid.y * 3u], cnt = ttab[3u + tgid.y * 3u];
    if (cnt == 0u) { return; }

    threadgroup short2 lut[MFMT == 0u ? 256u : 1u];
    alignas(16) threadgroup MCoef stage[2][8u * MHALVES * 32u];
    alignas(16) threadgroup float w_sc[2][32];
    if (MFMT == 0u) {
        for (uint i = tid; i < 256u; i += 64u) { lut[i] = short2(IQ4NL_S[i & 15u], IQ4NL_S[i >> 4u]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint K = pc.K, blocks = K / 256u;
#if SPEC_0 == 6
    alignas(16) threadgroup float gate[MTOKS][MCOLS];
    const uint row0 = tgid.x * MCOLS;
    device const uchar* cp = (sg == 0u ? codes : aux) + ulong((eid * pc.M + row0) * blocks) * MCB;
    device const uchar* pp = (sg == 0u ? params : up_params) + ulong((eid * pc.M + row0) * blocks) * MPB;
#else
    const uint row0 = (tgid.x * 2u + sg) * MCOLS;
    device const uchar* cp = codes + ulong((eid * pc.M + row0) * blocks) * MCB;
    device const uchar* pp = params + ulong((eid * pc.M + row0) * blocks) * MPB;
#endif
    const float amax = row_amax_i8(pp + ulong(lane * blocks) * MPB, blocks);
    w_sc[sg][lane] = amax * (1.0f / 125.0f);
    const float row_inv_fp = (amax > 0.0f) ? ((125.0f * 128.0f) / amax) : 0.0f;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const MWeights w = {cp, pp, blocks};
    const uint y = mlane_row(lane), lk = mlane_k(lane);

    for (uint at0 = start; at0 < start + cnt; at0 += MTOKS) {
        const uint live = min(start + cnt - at0, MTOKS);
        device const int8_t* rows[MFMAX][MR_LANE];
        float4 xsc_v[MFMAX];
        #pragma unroll
        for (uint f = 0u; f < MFMAX; ++f) {
            xsc_v[f] = float4(0.0f);
            #pragma unroll
            for (uint r = 0u; r < MR_LANE; ++r) {
                const uint t = min(f * MFRAG + y + 8u * r, live - 1u);
#if SPEC_0 == 6
                const uint idx = (pc.k_exp == 8u) ? (sslots[at0 + t] >> 3u) : (sslots[at0 + t] / pc.k_exp);
#else
                const uint idx = at0 + t;
#endif
                rows[f][r] = x_i8 + ulong(idx) * K + lk;
                xsc_v[f][r] = x_sc[idx];
            }
        }
        MSums s;
        if (live <= MFRAG) {
            sums_of_i8<1>(rows, xsc_v, w, row_inv_fp, lut, stage[sg], w_sc[sg], lane, s);
        } else {
            sums_of_i8<MFMAX>(rows, xsc_v, w, row_inv_fp, lut, stage[sg], w_sc[sg], lane, s);
        }
#if SPEC_0 == 6
        if (at0 > start) { threadgroup_barrier(mem_flags::mem_threadgroup); }
        if (sg == 0u) {
            #pragma unroll
            for (uint f = 0u; f < MFMAX; ++f) {
                #pragma unroll
                for (uint r = 0u; r < MR_LANE; ++r) {
                    const uint t = f * MFRAG + y + 8u * r;
                    *reinterpret_cast<threadgroup float4*>(&gate[t][lk])       = s[f][2u * r];
                    *reinterpret_cast<threadgroup float4*>(&gate[t][lk + 16u]) = s[f][2u * r + 1u];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) { continue; }
#endif
        #pragma unroll
        for (uint f = 0u; f < MFMAX; ++f) {
            #pragma unroll
            for (uint r = 0u; r < MR_LANE; ++r) {
                const uint t = f * MFRAG + y + 8u * r;
                if (t >= live) { continue; }
                const ulong o0 = ulong(at0 + t) * pc.M + row0 + lk;
                const ulong o1 = o0 + 16u;
#if SPEC_0 == 6
                const float4 g0 = *reinterpret_cast<threadgroup const float4*>(&gate[t][lk]);
                const float4 g1 = *reinterpret_cast<threadgroup const float4*>(&gate[t][lk + 16u]);
                *reinterpret_cast<device bfloat4*>(static_cast<device bfloat*>(out) + o0) = bfloat4(g0 / (1.0f + exp(-g0)) * s[f][2u * r]);
                *reinterpret_cast<device bfloat4*>(static_cast<device bfloat*>(out) + o1) = bfloat4(g1 / (1.0f + exp(-g1)) * s[f][2u * r + 1u]);
#else
                const float rw = reinterpret_cast<device const float*>(aux)[sslots[at0 + t]];
                *reinterpret_cast<device half4*>(static_cast<device half*>(out) + o0) = half4(clamp(s[f][2u * r] * rw, -65504.0f, 65504.0f));
                *reinterpret_cast<device half4*>(static_cast<device half*>(out) + o1) = half4(clamp(s[f][2u * r + 1u] * rw, -65504.0f, 65504.0f));
#endif
            }
        }
    }
}
#endif
