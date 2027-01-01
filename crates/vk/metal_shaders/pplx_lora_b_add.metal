// LMTL_SLOTS: 0,1,2
// LMTL_PUSH: 30
// Fused LoRA B projection + residual accumulate:
//   y[tok, y_col_off + row] += dot(x[tok, x_col_off .. x_col_off + K], w[row, 0 .. K])
// where `w` is pre-multiplied by `alpha / rank` in F16 (`[M, K]`), `x` is packed F16 (`[N, x_stride]`),
// and `y` is F32 (`SPEC_0 == 0`) or F16 (`SPEC_0 == 1`) with stride `y_stride`.
// - Metal 4 (M4 Apple9 & M5+ Apple10+ NAX): zero-SLM `mpp::tensor_ops::matmul2d` over arbitrary `K`
//   (direct `multiply_accumulate` into `device half/float` without F16 saturation clamping; GDN pre-conv activations stay well below 65504)
// - Metal 3 (M1–M3): `simdgroup_float8x8` tiled `BK = 32` fallback
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_MPP_MATMUL 1
#else
#define HAS_MPP_MATMUL 0
#endif
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 64u
#endif
#ifndef SPEC_2
#define SPEC_2 64u
#endif

constexpr constant uint OUT_F16 = SPEC_0;
constexpr constant uint BM      = SPEC_1; // 32 or 64
constexpr constant uint BN      = SPEC_2; // 32 or 64
constexpr constant uint N_SG    = 4u;
constexpr constant uint WG_SIZE = N_SG * 32u;

struct Pc {
    uint M;
    uint N;
    uint K;
    uint x_stride;
    uint x_col_off;
    uint y_stride;
    uint y_col_off;
    uint pad;
};

kernel void main0(
    device const half* w_h [[buffer(0)]],
    device const half* x_h [[buffer(1)]],
    device void*       y_raw [[buffer(2)]],
    constant Pc&       pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint r_base = tgid.x * BM;
    uint n_base = tgid.y * BN;
    if (r_base >= pc.M || n_base >= pc.N) { return; }

#if HAS_MPP_MATMUL
    int valid_m = int(min(uint(BM), pc.M - r_base));
    int valid_n = int(min(uint(BN), pc.N - n_base));
    int k_len   = int(pc.K);
    device half* w_ptr = const_cast<device half*>(w_h) + ulong(r_base) * ulong(pc.K);
    device half* x_ptr = const_cast<device half*>(x_h) + ulong(n_base) * ulong(pc.x_stride) + ulong(pc.x_col_off);

    // Compute Y[tok, row] += X[tok, :] @ W[row, :]^T so destination tC has contiguous unit stride in `row`!
    auto tX = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(k_len, valid_n), array<int32_t, 2>{1, int(pc.x_stride)}
    );
    auto tW = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        w_ptr, dextents<int32_t, 2>(k_len, valid_m), array<int32_t, 2>{1, int(pc.K)}
    );
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BN), int(BM), static_cast<int>(metal::dynamic_extent),
        false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<N_SG>> op;
    if (OUT_F16 == 1u) {
        device half* y_ptr = static_cast<device half*>(y_raw) + ulong(n_base) * ulong(pc.y_stride) + ulong(pc.y_col_off + r_base);
        auto tC = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
            y_ptr, dextents<int32_t, 2>(valid_m, valid_n), array<int32_t, 2>{1, int(pc.y_stride)}
        );
        op.run(tX, tW, tC);
    } else {
        device float* y_ptr = static_cast<device float*>(y_raw) + ulong(n_base) * ulong(pc.y_stride) + ulong(pc.y_col_off + r_base);
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
            y_ptr, dextents<int32_t, 2>(valid_m, valid_n), array<int32_t, 2>{1, int(pc.y_stride)}
        );
        op.run(tX, tW, tC);
    }
#else
    // Metal 3 fallback (Apple7/8 M1–M3): 2x2 simdgroup grid over BM x BN with BK = 32 SLM tiles.
    constexpr uint BK = 32u;
    constexpr uint STRIDE = BK + 4u;
    constexpr uint SG_M = BM / 2u;
    constexpr uint SG_N = BN / 2u;
    constexpr uint RM8 = SG_M / 8u;
    constexpr uint CN8 = SG_N / 8u;
    threadgroup half sh_w[BM * STRIDE];
    threadgroup half sh_x[BN * STRIDE];
    threadgroup float sh_out[N_SG * 64u];

    simdgroup_float8x8 acc[RM8][CN8];
    #pragma unroll
    for (uint r = 0u; r < RM8; ++r) {
        #pragma unroll
        for (uint c = 0u; c < CN8; ++c) {
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint m_off = (sg & 1u) * SG_M;
    uint n_off = (sg >> 1u) * SG_N;

    for (uint k0 = 0u; k0 < pc.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += WG_SIZE) {
            uint lr = idx / BK;
            uint lk = idx % BK;
            uint gr = r_base + lr;
            sh_w[lr * STRIDE + lk] = (gr < pc.M && k0 + lk < pc.K) ? w_h[ulong(gr) * ulong(pc.K) + k0 + lk] : 0.0h;
        }
        for (uint idx = tid; idx < BN * BK; idx += WG_SIZE) {
            uint ln = idx / BK;
            uint lk = idx % BK;
            uint gn = n_base + ln;
            sh_x[ln * STRIDE + lk] = (gn < pc.N && k0 + lk < pc.K)
                ? x_h[ulong(gn) * ulong(pc.x_stride) + ulong(pc.x_col_off) + k0 + lk]
                : 0.0h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < BK / 8u; ++ks) {
            simdgroup_half8x8 ma[RM8];
            #pragma unroll
            for (uint r = 0u; r < RM8; ++r) {
                simdgroup_load(ma[r], sh_w + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            }
            #pragma unroll
            for (uint c = 0u; c < CN8; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_x + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0u; r < RM8; ++r) {
                    simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* yf = static_cast<device float*>(y_raw);
    device half*  yh = static_cast<device half*>(y_raw);
    threadgroup float* sg_stg = sh_out + sg * 64u;
    uint sub_col = lane >> 2u;
    uint sub_p2  = lane & 3u;
    #pragma unroll
    for (uint c = 0u; c < CN8; ++c) {
        uint tok = n_base + n_off + c * 8u + sub_col;
        #pragma unroll
        for (uint r = 0u; r < RM8; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < pc.N) {
                uint row0 = r_base + m_off + r * 8u + sub_p2 * 2u;
                float v0 = sg_stg[sub_col * 8u + sub_p2 * 2u + 0u];
                float v1 = sg_stg[sub_col * 8u + sub_p2 * 2u + 1u];
                if (row0 < pc.M) {
                    ulong idx0 = ulong(tok) * ulong(pc.y_stride) + ulong(pc.y_col_off + row0);
                    if (OUT_F16 == 1u) {
                        yh[idx0] = half(clamp(float(yh[idx0]) + v0, -65504.0f, 65504.0f));
                    } else {
                        yf[idx0] += v0;
                    }
                }
                if (row0 + 1u < pc.M) {
                    ulong idx1 = ulong(tok) * ulong(pc.y_stride) + ulong(pc.y_col_off + row0 + 1u);
                    if (OUT_F16 == 1u) {
                        yh[idx1] = half(clamp(float(yh[idx1]) + v1, -65504.0f, 65504.0f));
                    } else {
                        yf[idx1] += v1;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
