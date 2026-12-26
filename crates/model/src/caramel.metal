// Native Apple Silicon Metal compute shaders for Caramel-2 (see the design spec).
// Single `main0` entry point selected by `#define OP <id>` (compatible with `vk::Gpu::native_pipe`).
// Weights are BF16 `[N][K]` row-major, read zero-copy from the safetensors mmap and widened to
// FP32 by a bit shift; activations live in one FP32 "arena" buffer addressed by push-constant
// offsets, integer data (ids, slots) in a second buffer. Every op is compiled once per weight
// tensor (or once for weightless ops).

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if !defined(DISABLE_CARAMEL_MPP) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__) && defined(__HAVE_BFLOAT__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define HAS_CARAMEL_MPP 1
#else
#define HAS_CARAMEL_MPP 0
#endif
using namespace metal;

struct Params {
    uint n0;  // K / hidden / rows / elements
    uint n1;  // N / cols
    uint n2;  // M
    uint n3;  // flags (bit0: has bias)
    uint n4;  // x row stride
    uint n5;  // out row stride
    uint o0;  // arena offsets (floats) / aux offsets (u32)
    uint o1;
    uint o2;
    uint o3;
    uint o4;
    float f0; // eps / guidance weight / fsq scale
    float f1; // dt
};

constant constexpr uint NT = 64;   // output rows per threadgroup (legacy)
constant constexpr uint KCH = 32;  // K chunk (linear simdgroup_matrix fallback)
constant constexpr uint MT = 88;   // max M per linear dispatch (4 takes x 22 rows)
constant constexpr uint HD = 128;

inline float bf(uint v) { return as_type<float>(v << 16); }

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// =========================================================================
// OP 0: out = x . W^T (+ bias) with x at A[o0] (rows M, stride n4), out at A[o1] (stride n5),
// bias at A[o2]. n3 bit 0: has bias; bit 1: accumulate into out (x += ...);
// bit 2: x is packed half (2 bytes/elem, offset o0 in floats) instead of float.
// Optional compile-time specialization defines (avoid multi-template register bloat):
//   LINEAR_F16_ONLY: only compile the M>1 half-input MPP/MMA path (for flow/enc layers).
//   LINEAR_BM:       32 or 64 (default 64).
// bufs: [A(f32 arena), W(bf16), A again as the bias binding],
// push: n0=K n1=N n2=M n3=flags n4=x_stride n5=out_stride o0=x o1=out o2=bias
// tg=128 (4 simdgroups); grid = (ceil(N/8), 1) when M == 1, else (ceil(N/BM), ceil(M/32))
// =========================================================================
#if OP == 0
#ifndef LINEAR_BM
#define LINEAR_BM 64u
#endif
#if HAS_CARAMEL_MPP
/// Metal 4 MPP / M5 NAX zero-staging `device bfloat W x device {half|float} X -> float` GEMM.
template <uint BM, uint BN, typename XType>
inline void caramel_linear_mpp(device float *A, device const uchar *w, device const float *bias, constant Params &p,
                               uint r_base, uint n_base) {
    const uint M = p.n2, N = p.n1, K = p.n0;
    if (r_base >= N || n_base >= M) return;
    const int valid_m = int(min(BM, N - r_base));
    const int valid_n = int(min(BN, M - n_base));
    device float *out = A + p.o1;
    device bfloat *w_bf = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(w)) + (size_t)r_base * K;
    device XType *x_ptr = reinterpret_cast<device XType *>(A + p.o0) + (size_t)n_base * p.n4;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        w_bf, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(K)}
    );
    auto tB = tensor<device XType, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(p.n4)}
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            const uint tok = n_base + uint(coords[0]);
            const uint row = r_base + uint(coords[1]);
            if (row < N && tok < M) {
                const float v = cT[i] + ((p.n3 & 1u) ? bias[p.o2 + row] : 0.0f);
                device float *o = out + (size_t)tok * p.n5 + row;
                if (p.n3 & 2u) *o += v; else *o = v;
            }
        }
    }
}
#else
/// Metal 3 / fallback MMA GEMM: 4 simdgroups (128 threads), BM output rows x BN activation rows.
template <uint BM, uint BN>
inline void caramel_linear_mma(device float *A, device const uchar *w, device const float *bias, constant Params &p,
                               uint t, uint r_base, uint n_base, uint sg, uint lane,
                               threadgroup half *sh_a, threadgroup half *sh_b) {
    const uint M = p.n2, N = p.n1, K = p.n0;
    if (r_base >= N || n_base >= M) return;
    device const float *x_f = A + p.o0;
    device const half *x_h = reinterpret_cast<device const half *>(A + p.o0);
    const bool x_is_h = (p.n3 & 4u) != 0u;
    device float *out = A + p.o1;
    constexpr uint STRIDE = KCH + 4;
    constexpr uint RM = BM / 16u;
    constexpr uint CN = BN / 16u;
    const uint m_off = (sg & 1u) * (BM / 2u);
    const uint n_off = (sg >> 1u) * (BN / 2u);
    simdgroup_float8x8 acc[RM][CN];
    #pragma unroll
    for (uint r = 0; r < RM; ++r)
        #pragma unroll
        for (uint c = 0; c < CN; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < K; k0 += KCH) {
        for (uint idx = t; idx < BM * (KCH / 4); idx += 128) {
            const uint wn = idx >> 3, wk4 = (idx & 7) * 4;
            if (r_base + wn < N && k0 + wk4 + 3 < K) {
                ushort4 wv = *reinterpret_cast<device const ushort4 *>(w + (((size_t)(r_base + wn)) * K + k0 + wk4) * 2);
                *reinterpret_cast<threadgroup half4 *>(sh_a + wn * STRIDE + wk4) = half4(bf(wv[0]), bf(wv[1]), bf(wv[2]), bf(wv[3]));
            } else {
                for (uint z = 0; z < 4; ++z)
                    sh_a[wn * STRIDE + wk4 + z] = (r_base + wn < N && k0 + wk4 + z < K)
                        ? half(bf(*reinterpret_cast<device const ushort *>(w + (((size_t)(r_base + wn)) * K + k0 + wk4 + z) * 2))) : 0.0h;
            }
        }
        for (uint idx = t; idx < BN * (KCH / 4); idx += 128) {
            const uint xm = idx >> 3, xk4 = (idx & 7) * 4;
            if (n_base + xm < M && k0 + xk4 + 3 < K) {
                if (x_is_h) {
                    *reinterpret_cast<threadgroup half4 *>(sh_b + xm * STRIDE + xk4) =
                        *reinterpret_cast<device const half4 *>(x_h + (size_t)(n_base + xm) * p.n4 + k0 + xk4);
                } else {
                    float4 xv = *reinterpret_cast<device const float4 *>(x_f + (size_t)(n_base + xm) * p.n4 + k0 + xk4);
                    *reinterpret_cast<threadgroup half4 *>(sh_b + xm * STRIDE + xk4) = half4(xv);
                }
            } else {
                for (uint z = 0; z < 4; ++z)
                    sh_b[xm * STRIDE + xk4 + z] = (n_base + xm < M && k0 + xk4 + z < K)
                        ? (x_is_h ? x_h[(size_t)(n_base + xm) * p.n4 + k0 + xk4 + z]
                                  : half(x_f[(size_t)(n_base + xm) * p.n4 + k0 + xk4 + z])) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < KCH / 8; ++ks) {
            simdgroup_half8x8 ma[RM];
            #pragma unroll
            for (uint r = 0; r < RM; ++r)
                simdgroup_load(ma[r], sh_a + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < CN; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_b + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < RM; ++r)
                    simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sg_stg = reinterpret_cast<threadgroup float *>(sh_a) + sg * 64u;
    const uint sub_col = lane >> 2u;
    const uint sub_r2 = (lane & 3u) * 2u;
    for (uint c = 0; c < CN; ++c) {
        const uint tok = n_base + n_off + c * 8u + sub_col;
        for (uint r = 0; r < RM; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < M) {
                const uint row0 = r_base + m_off + r * 8u + sub_r2;
                if (row0 < N) {
                    const float v = sg_stg[sub_col * 8u + sub_r2] + ((p.n3 & 1u) ? bias[p.o2 + row0] : 0.0f);
                    device float *o = out + (size_t)tok * p.n5 + row0;
                    if (p.n3 & 2u) *o += v; else *o = v;
                }
                if (row0 + 1u < N) {
                    const float v = sg_stg[sub_col * 8u + sub_r2 + 1u] + ((p.n3 & 1u) ? bias[p.o2 + row0 + 1u] : 0.0f);
                    device float *o = out + (size_t)tok * p.n5 + row0 + 1u;
                    if (p.n3 & 2u) *o += v; else *o = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#endif

kernel void main0(device float *A [[buffer(0)]], device const uchar *w [[buffer(1)]],
                  device const float *bias [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = p.n0, N = p.n1, M = p.n2;
#ifndef LINEAR_F16_ONLY
    if (M == 1) {
        // 2-row-per-simdgroup vectorized M=1 GEMV (8 output rows/tg at tg=128).
        const uint r0 = tg.x * 8u + (t >> 5) * 2u, lane = t & 31u;
        if (r0 >= N) return;
        const bool has_r1 = (r0 + 1u) < N;
        device const uchar *wrow0 = w + ((size_t)r0 * K) * 2;
        device const uchar *wrow1 = has_r1 ? (wrow0 + (size_t)K * 2) : wrow0;
        float acc0 = 0.0f, acc1 = 0.0f;
        const uint k4 = K & ~3u;
        if (p.n3 & 4u) {
            device const half *xh = reinterpret_cast<device const half *>(A + p.o0);
            for (uint c = lane * 4u; c < k4; c += 128u) {
                float4 xf = float4(*reinterpret_cast<device const half4 *>(xh + c));
                ushort4 w0 = *reinterpret_cast<device const ushort4 *>(wrow0 + (size_t)c * 2);
                acc0 += bf(w0[0]) * xf[0] + bf(w0[1]) * xf[1] + bf(w0[2]) * xf[2] + bf(w0[3]) * xf[3];
                if (has_r1) {
                    ushort4 w1 = *reinterpret_cast<device const ushort4 *>(wrow1 + (size_t)c * 2);
                    acc1 += bf(w1[0]) * xf[0] + bf(w1[1]) * xf[1] + bf(w1[2]) * xf[2] + bf(w1[3]) * xf[3];
                }
            }
            for (uint c = k4 + lane; c < K; c += 32u) {
                float xf = float(xh[c]);
                acc0 += bf(*reinterpret_cast<device const ushort *>(wrow0 + (size_t)c * 2)) * xf;
                if (has_r1) acc1 += bf(*reinterpret_cast<device const ushort *>(wrow1 + (size_t)c * 2)) * xf;
            }
        } else {
            device const float *x = A + p.o0;
            for (uint c = lane * 4u; c < k4; c += 128u) {
                float4 xf = *reinterpret_cast<device const float4 *>(x + c);
                ushort4 w0 = *reinterpret_cast<device const ushort4 *>(wrow0 + (size_t)c * 2);
                acc0 += bf(w0[0]) * xf[0] + bf(w0[1]) * xf[1] + bf(w0[2]) * xf[2] + bf(w0[3]) * xf[3];
                if (has_r1) {
                    ushort4 w1 = *reinterpret_cast<device const ushort4 *>(wrow1 + (size_t)c * 2);
                    acc1 += bf(w1[0]) * xf[0] + bf(w1[1]) * xf[1] + bf(w1[2]) * xf[2] + bf(w1[3]) * xf[3];
                }
            }
            for (uint c = k4 + lane; c < K; c += 32u) {
                float xf = x[c];
                acc0 += bf(*reinterpret_cast<device const ushort *>(wrow0 + (size_t)c * 2)) * xf;
                if (has_r1) acc1 += bf(*reinterpret_cast<device const ushort *>(wrow1 + (size_t)c * 2)) * xf;
            }
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        if (lane == 0) {
            device float *out = A + p.o1;
            const float v0 = acc0 + ((p.n3 & 1u) ? bias[p.o2 + r0] : 0.0f);
            out[r0] = (p.n3 & 2u) ? out[r0] + v0 : v0;
            if (has_r1) {
                const float v1 = acc1 + ((p.n3 & 1u) ? bias[p.o2 + r0 + 1u] : 0.0f);
                out[r0 + 1u] = (p.n3 & 2u) ? out[r0 + 1u] + v1 : v1;
            }
        }
        return;
    }
#endif
    const uint r_base = tg.x * LINEAR_BM;
    const uint n_base = tg.y * 32u;
#if HAS_CARAMEL_MPP
#ifdef LINEAR_F16_ONLY
    caramel_linear_mpp<LINEAR_BM, 32u, half>(A, w, bias, p, r_base, n_base);
#else
    if (p.n3 & 4u) caramel_linear_mpp<LINEAR_BM, 32u, half>(A, w, bias, p, r_base, n_base);
    else caramel_linear_mpp<LINEAR_BM, 32u, float>(A, w, bias, p, r_base, n_base);
#endif
#else
    const uint sg = t >> 5, lane = t & 31;
    threadgroup half sh_a[LINEAR_BM * (KCH + 4)];
    threadgroup half sh_b[32 * (KCH + 4)];
    caramel_linear_mma<LINEAR_BM, 32u>(A, w, bias, p, t, r_base, n_base, sg, lane, sh_a, sh_b);
#endif
}

// =========================================================================
// OP 1: RMSNorm M rows from A[o0] -> A[o1 if (n3&1) else o0] (stride n0):
//       y = x * rsqrt(mean(x^2)+eps) * weight(bf16). If (n3&2), writes packed bfloat.
// bufs: [A, weight], push: n0=H n2=M n3=flags f0=eps    grid = M, tg = 256
// =========================================================================
#elif OP == 1
kernel void main0(device float *A [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n0;
    device const float *row = A + p.o0 + (size_t)g * H;
    float ss = 0.0f;
    for (uint i = t; i < H; i += 256) ss += row[i] * row[i];
    ss = simd_sum(ss);
    threadgroup float part[8];
    if ((t & 31) == 0) part[t >> 5] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        ss = simd_sum((t < 8) ? part[t] : 0.0f);
        if (t == 0) part[0] = rsqrt(ss / float(H) + p.f0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    const uint dst_off = (p.n3 & 1u) ? p.o1 : p.o0;
    if (p.n3 & 2u) {
        device half *dst = reinterpret_cast<device half *>(A + dst_off) + (size_t)g * H;
        for (uint i = t; i < H; i += 256)
            dst[i] = half(row[i] * inv * bf(*reinterpret_cast<device const ushort *>(weight + (size_t)i * 2)));
    } else {
        device float *dst = A + dst_off + (size_t)g * H;
        for (uint i = t; i < H; i += 256)
            dst[i] = row[i] * inv * bf(*reinterpret_cast<device const ushort *>(weight + (size_t)i * 2));
    }
}

// =========================================================================
// OP 2: GPT-NeoX rotate-half RoPE on q[M][2048] at A[o0] and k[M][256] at A[o1], positions
// U[o2 + m]. bufs: [A, cos, sin, U(u32)], push: n0=M   grid = M * 18, tg = 128
// =========================================================================
#elif OP == 2
kernel void main0(device float *A [[buffer(0)]], device const float *c [[buffer(1)]],
                  device const float *s [[buffer(2)]], device const uint *U [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 18, h = g % 18;
    if (t >= HD / 2) return;
    const uint row = U[p.o2 + m];
    device float *v = (h < 16) ? A + p.o0 + (size_t)m * 2048 + h * HD : A + p.o1 + (size_t)m * 256 + (h - 16) * HD;
    const uint i = t;
    const float a = v[i], b = v[i + HD / 2];
    const float cs = c[(size_t)row * HD + i], sn = s[(size_t)row * HD + i];
    v[i] = a * cs - b * sn;
    v[i + HD / 2] = b * cs + a * sn;
}

// =========================================================================
// OP 3: write k,v rows [M][256] (arena A0 at o0 / o1) into caches: k -> B1[o2 + slot*256],
//       v -> B2[o3 + slot*256], slot = U[o4 + m]; rows g share cache blocks of n2 rows at stride n1
//       (n1 = 0 for a single shared block). bufs: [A0, B1, B2, U]. grid = M, tg = 256
// =========================================================================
#elif OP == 3
kernel void main0(device const float *A0 [[buffer(0)]], device float *B1 [[buffer(1)]], device float *B2 [[buffer(2)]],
                  device const uint *U [[buffer(3)]], constant Params &p [[buffer(4)]],
                  uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    // n2 = rows per cache block (1 for the per-take LM step), n1 = bytes... per-row cache stride.
    const size_t blk = (size_t)(g / max(p.n2, 1u)) * p.n1;
    B1[p.o2 + blk + (size_t)U[p.o4 + g] * 256 + t] = A0[p.o0 + (size_t)g * 256 + t];
    B2[p.o3 + blk + (size_t)U[p.o4 + g] * 256 + t] = A0[p.o1 + (size_t)g * 256 + t];
}

// =========================================================================
// OP 4: causal attention over a cache. q[M][2048] at A0[o0]; row i attends keys j <= U[o4 + i]
//       in kc = B1[o1 + (i/n2)*n1 + j*256], vc = B2[o3 + (i/n2)*n1 + j*256]; out[M][2048] at A0[o2].
//       bufs: [A0, B1, B2, U], push: n0=M n1=per-sequence cache stride n2=rows per sequence (0/1 = one each)
//       o1=k cache offset o3=v cache offset o4=aux slots index
// grid = M * 16 (one simdgroup per head), tg = 32
// =========================================================================
#elif OP == 4
kernel void main0(device float *A0 [[buffer(0)]], device const float *B1 [[buffer(1)]],
                  device const float *B2 [[buffer(2)]], device const uint *U [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint lane [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 16, h = g % 16, kh = h / 8;
    device const float4 *qr4 = reinterpret_cast<device const float4 *>(A0 + p.o0 + (size_t)m * 2048 + h * HD);
    // Rows sharing one sequence (tokens of the same take/branch) share one cache block.
    device const float *kc = B1 + p.o1 + (size_t)(m / max(p.n2, 1u)) * p.n1, *vc = B2 + p.o3 + (size_t)(m / max(p.n2, 1u)) * p.n1;
    const uint n = U[p.o4 + m] + 1;
    const float scale = 1.0f / sqrt(128.0f);
    float best = -INFINITY;
    for (uint j = lane; j < n; j += 32) {
        device const float4 *kr4 = reinterpret_cast<device const float4 *>(kc + (size_t)j * 256 + kh * HD);
        float4 d4 = float4(0.0f);
        #pragma unroll
        for (uint i = 0; i < HD / 4; i++) d4 += qr4[i] * kr4[i];
        float d = (d4.x + d4.y + d4.z + d4.w) * scale;
        if (d > best) best = d;
    }
    float mx = simd_max(best);
    float total = 0.0f;
    float4 acc[HD / 4];
    #pragma unroll
    for (uint i = 0; i < HD / 4; i++) acc[i] = float4(0.0f);
    for (uint j = lane; j < n; j += 32) {
        device const float4 *kr4 = reinterpret_cast<device const float4 *>(kc + (size_t)j * 256 + kh * HD);
        float4 d4 = float4(0.0f);
        #pragma unroll
        for (uint i = 0; i < HD / 4; i++) d4 += qr4[i] * kr4[i];
        const float e = exp((d4.x + d4.y + d4.z + d4.w) * scale - mx);
        total += e;
        device const float4 *vr4 = reinterpret_cast<device const float4 *>(vc + (size_t)j * 256 + kh * HD);
        #pragma unroll
        for (uint i = 0; i < HD / 4; i++) acc[i] += e * vr4[i];
    }
    const float inv = 1.0f / simd_sum(total);
    if (p.n3 & 1u) {
        device half *oh = reinterpret_cast<device half *>(A0 + p.o2) + (size_t)m * 2048 + h * HD;
        for (uint i = 0; i < HD / 4; i++) {
            float v0 = simd_sum(acc[i].x) * inv;
            float v1 = simd_sum(acc[i].y) * inv;
            float v2 = simd_sum(acc[i].z) * inv;
            float v3 = simd_sum(acc[i].w) * inv;
            if (lane == 0) {
                oh[i * 4] = half(v0); oh[i * 4 + 1] = half(v1); oh[i * 4 + 2] = half(v2); oh[i * 4 + 3] = half(v3);
            }
        }
    } else {
        device float *o = A0 + p.o2 + (size_t)m * 2048 + h * HD;
        for (uint i = 0; i < HD / 4; i++) {
            float v0 = simd_sum(acc[i].x) * inv;
            float v1 = simd_sum(acc[i].y) * inv;
            float v2 = simd_sum(acc[i].z) * inv;
            float v3 = simd_sum(acc[i].w) * inv;
            if (lane == 0) {
                o[i * 4] = v0; o[i * 4 + 1] = v1; o[i * 4 + 2] = v2; o[i * 4 + 3] = v3;
            }
        }
    }
}

// =========================================================================
// OP 5: SwiGLU: A[o2] = silu(A[o0]) * A[o1] over n0*n1 elements. If (n3 & 1), writes packed bfloat.
//       grid = ceil(n0*n1/256)
// =========================================================================
#elif OP == 5
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) {
        const float v = silu(A[p.o0 + c.x]) * A[p.o1 + c.x];
        if (p.n3 & 1u) reinterpret_cast<device half *>(A + p.o2)[c.x] = half(v);
        else A[p.o2 + c.x] = v;
    }
}

// =========================================================================
// OP 6: A[o0] += A[o1] over n0*n1 elements
// =========================================================================
#elif OP == 6
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) A[p.o0 + c.x] += A[p.o1 + c.x];
}

// =========================================================================
// OP 7: SiLU in place over n0 elements at A[o0]
// =========================================================================
#elif OP == 7
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0) A[p.o0 + c.x] = silu(A[p.o0 + c.x]);
}

// =========================================================================
// OP 8: FSQ codes in place over n0 elements at A[o0]: bf16(round(tanh(x)*f0)/f0)
// =========================================================================
#elif OP == 8
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0) {
        const float s = p.f0;
        float v = clamp(round(tanh(A[p.o0 + c.x]) * s) / s, -1.0f, 1.0f);
        const uint u = as_type<uint>(v); // round to BF16, ties to even
        A[p.o0 + c.x] = as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
    }
}

// =========================================================================
// OP 9: flow update per take b < n0: x[b][256] at A[o0] -= dt * (neg*st + w * (pos - neg*st)),
//       st = sum(pos*neg)/(sum(neg*neg)+1e-8) per take. pos = A[o1 + b*stride + base + i] (positive
//       branch row), neg = A[o1 + (n0+b)*stride + base + i]; w, dt = A[n4 + 2*j], A[n4 + 2*j + 1]
//       with j = U[n3] (flow step index); stride = n1, base = n5. grid = n0
// =========================================================================
#elif OP == 9
kernel void main0(device float *A [[buffer(0)]], device const uint *U [[buffer(1)]], constant Params &p [[buffer(2)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    threadgroup float red[512];
    device float *xr = A + p.o0 + (size_t)g * 256;
    device const float *pr = A + p.o1 + (size_t)g * p.n1 + p.n5;
    device const float *nr = A + p.o1 + (size_t)(p.n0 + g) * p.n1 + p.n5;
    float pn = 0.0f, nn = 0.0f;
    for (uint i = t; i < 256; i += 256) { pn += pr[i] * nr[i]; nn += nr[i] * nr[i]; }
    red[t] = pn; red[t + 256] = nn;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0) {
        float a = 0.0f, b = 0.0f;
        for (uint i = 0; i < 256; i++) { a += red[i]; b += red[i + 256]; }
        red[0] = a / (b + 1e-8f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = (p.n3 >= 0x80000000u) ? (p.n3 - 0x80000000u) : U[p.n3];
    const float st = red[0], w = A[p.n4 + 2 * j], dt = A[p.n4 + 2 * j + 1];
    for (uint i = t; i < 256; i += 256) {
        const float base = nr[i] * st;
        xr[i] -= dt * (base + w * (pr[i] - base));
    }
}

// =========================================================================
// OP 10: build flow input rows dst[R][11][H] at A[o0], R = 2B: [mu(2) | t(1) | cond(4) | xp(4)];
//       mu[B][2][H] at A[o1] (zeros for the negative rows), t_emb[H] at A[o2],
//       cond[B][4][H] at A[o3], xp[B][4][H] at A[o4]; the t_emb row is U[n3]. push: n0=B n1=H n3=aux idx. grid = R*11
// =========================================================================
#elif OP == 10
kernel void main0(device float *A [[buffer(0)]], device const uint *U [[buffer(1)]], constant Params &p [[buffer(2)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n1, r = g / 11, tok = g % 11, b = (r < p.n0) ? r : r - p.n0;
    device float *d = A + p.o0 + (size_t)g * H;
    for (uint i = t; i < H; i += 256) {
        float v = 0.0f;
        if (tok < 2) { if (r < p.n0) v = A[p.o1 + ((size_t)b * 2 + tok) * H + i]; }
        else if (tok == 2) {
            const uint j = (p.n3 >= 0x80000000u) ? (p.n3 - 0x80000000u) : U[p.n3];
            v = A[p.o2 + (size_t)j * H + i];
        }
        else if (tok < 7) v = A[p.o3 + ((size_t)b * 4 + tok - 3) * H + i];
        else v = A[p.o4 + ((size_t)b * 4 + tok - 7) * H + i];
        d[i] = v;
    }
}

// =========================================================================
// OP 11: dst = [a (n0 rows) | b (n1 rows)] of H = n2 floats; a at A[o0], b at A[o1], dst at A[o2]
// grid = n0+n1
// =========================================================================
#elif OP == 11
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    device const float *src = A + ((g < p.n0) ? p.o0 + (size_t)g * p.n2 : p.o1 + (size_t)(g - p.n0) * p.n2);
    device float *d = A + p.o2 + (size_t)g * p.n2;
    for (uint i = t; i < p.n2; i += 256) d[i] = src[i];
}

// =========================================================================
// OP 13: per-take row build: dst[B][n1][H] at A[o0]; rows t < n0 come from the shared
// table at A[o2 + t*H], rows t >= n0 from the per-take block at A[o3 + b*(n1-n0) + (t-n0)]*H.
// push: n0=n_shared n1=rows_per_take n2=B n3=H    grid = B * n1
// =========================================================================
#elif OP == 13
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint b = g / p.n1, tok = g % p.n1, H = p.n3;
    device const float *src = (tok < p.n0) ? A + p.o2 + (size_t)tok * H : A + p.o3 + ((size_t)b * (p.n1 - p.n0) + (tok - p.n0)) * H;
    device float *d = A + p.o0 + (size_t)g * H;
    for (uint i = t; i < H; i += 256) d[i] = src[i];
}

// =========================================================================
// OP 14: per-row concat: dst[B][2H] at A[o2] = [a[b*H] | c[b*H]] with a at A[o0], c at A[o1].
// push: n0=B n1=H    grid = B * 2 (one threadgroup per 1024 floats, tg = 256: n2 = tg-per-row)
// =========================================================================
#elif OP == 14
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    // grid = B * 2 * ceil(H/256): flatten: idx = c.x; row = idx / (2*ceil(H/256)) ...
    const uint per_row = (p.n1 + 255) / 256;
    const uint row = c.x / (2 * per_row), part = (c.x / per_row) % 2, k = (c.x % per_row) * 256 + 0;
    if (row < p.n0) {
        device const float *src = A + ((part == 0) ? p.o0 + (size_t)row * p.n1 : p.o1 + (size_t)row * p.n1);
        device float *d = A + p.o2 + (size_t)row * p.n1 * 2 + (size_t)part * p.n1;
        for (uint i = k; i < min(k + 256, p.n1); i++) d[i] = src[i];
    }
}

// =========================================================================
// OP 15: per-take strided copy: dst[A[o0] + b*o2*n1] = src[A[o1] + (b*o3 + sel)*n1], length n1,
//       b < n0; sel = U[n3] when n3 != 0xffffffff (selects e.g. the patch of a noise table).
// grid = ceil(n0*n1/256)
// =========================================================================
#elif OP == 15
kernel void main0(device float *A [[buffer(0)]], device const uint *U [[buffer(1)]], constant Params &p [[buffer(2)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) {
        const uint b = c.x / p.n1, i = c.x % p.n1;
        // n3 == 0xffffffff: plain strided copy; n3 < 0x80000000: U[n3] indexes the SOURCE row
        // (noise[patch]); otherwise U[n3 - 0x80000000] indexes the DESTINATION row (patches[patch]).
        uint sel_src = 0u, sel_dst = 0u;
        if (p.n3 < 0x80000000u) sel_src = U[p.n3];
        else if (p.n3 < 0xffffffffu) sel_dst = U[p.n3 - 0x80000000u];
        A[p.o0 + ((size_t)b * p.o2 + sel_dst) * p.n1 + i] = A[p.o1 + ((size_t)b * p.o3 + sel_src) * p.n1 + i];
    }
}

// =========================================================================
// OP 12: embedding gather: A[o0][m][H] = embed[U[o1 + m]] (bf16 table), M = n2. grid = M
// =========================================================================
#elif OP == 12
kernel void main0(device float *A [[buffer(0)]], device const uchar *embed [[buffer(1)]],
                  device const uint *U [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    device const uchar *row = embed + (size_t)U[p.o1 + g] * p.n0 * 2;
    device float *o = A + p.o0 + (size_t)g * p.n0;
    for (uint i = t; i < p.n0; i += 256) o[i] = bf(*reinterpret_cast<device const ushort *>(row + (size_t)i * 2));
}

// =========================================================================
// OP 16: Vocoder Snake activation (optional sr_scale/sr_bias when n3 & 1).
// bufs: [V(f32 arena), W(f32 weights)], push: n0=L*C n1=C n3=flags o0=x o1=out o2=a o3=scale o4=bias
// grid = ceil(L*C / 256), tg = 256
// =========================================================================
#elif OP == 16
kernel void main0(device float *V [[buffer(0)]], device const float *W [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint3 idx [[thread_position_in_grid]]) {
    const uint i = idx.x;
    if (i >= p.n0) return;
    const uint c = i % p.n1;
    float v = V[p.o0 + i];
    if (p.n3 & 1u) v = v * W[p.o3 + c] + W[p.o4 + c];
    const float a = W[p.o2 + c];
    const float s = sin(a * v);
    V[p.o1 + i] = v + (s * s) / (a + 1e-9f);
}

// =========================================================================
// OP 17: Vocoder causal depthwise conv k=7 with dilation `n2` and left context `hist[pad, C]`.
// bufs: [V, W], push: n0=L n1=C n2=dil n3=pad(6*dil) o0=x o1=out o2=hist o3=w[C,7] o4=bias[C]
// grid = ceil(L*C / 256), tg = 256
// =========================================================================
#elif OP == 17
kernel void main0(device float *V [[buffer(0)]], device const float *W [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint3 idx [[thread_position_in_grid]]) {
    const uint i = idx.x, L = p.n0, C = p.n1;
    if (i >= L * C) return;
    const uint t = i / C, c = i % C, dil = p.n2, pad = p.n3;
    device const float *wc = W + p.o3 + (size_t)c * 7;
    float acc = W[p.o4 + c];
    for (uint j = 0; j < 7; ++j) {
        const uint back = (6u - j) * dil;
        const float xv = (t >= back) ? V[p.o0 + (size_t)(t - back) * C + c]
                                     : V[p.o2 + (size_t)(pad + t - back) * C + c];
        acc += wc[j] * xv;
    }
    V[p.o1 + i] = acc;
}

// =========================================================================
// OP 18: Vocoder pointwise 1x1 conv: out[L, C_out] = x[L, C_in] . W[C_out, C_in]^T + bias
//        (bit 1 of n3: accumulate into out). bufs: [V, W]
// push: n0=C_in n1=C_out n2=L n3=flags o0=x o1=out o2=w o3=bias
// 2D grid: (ceil(C_out / 32), ceil(L / 64)), tg = 256
// =========================================================================
#elif OP == 18
kernel void main0(device float *V [[buffer(0)]], device const float *W [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                  uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = p.n0, N = p.n1, M = p.n2;
    const uint r_base = tg.x * 32u, n_base = tg.y * 64u;
    if (r_base >= N || n_base >= M) return;
    device float *out = V + p.o1;
#if HAS_CARAMEL_MPP
    const int valid_m = int(min(32u, N - r_base));
    const int valid_n = int(min(64u, M - n_base));
    device float *w_ptr = const_cast<device float *>(W + p.o2) + (size_t)r_base * K;
    device float *x_ptr = V + p.o0 + (size_t)n_base * K;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<8>> op;
    auto tA = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        w_ptr, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(K)}
    );
    auto tB = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        x_ptr, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(K)}
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            const uint tok = n_base + uint(coords[0]);
            const uint row = r_base + uint(coords[1]);
            if (row < N && tok < M) {
                const float v = cT[i] + ((p.n3 & 1u) ? W[p.o3 + row] : 0.0f);
                device float *o = out + (size_t)tok * N + row;
                if (p.n3 & 2u) *o += v; else *o = v;
            }
        }
    }
#else
    // Fallback: each thread computes 8 output elements (1 row x 8 tokens) with float4 dot products.
    const uint r = r_base + (t & 31u);
    const uint m_grp = t >> 5u; // 0..7 -> 8 tokens each
    if (r >= N) return;
    device const float4 *wr4 = reinterpret_cast<device const float4 *>(W + p.o2 + (size_t)r * K);
    const float b = (p.n3 & 1u) ? W[p.o3 + r] : 0.0f;
    for (uint dm = 0; dm < 8u; ++dm) {
        const uint tok = n_base + m_grp * 8u + dm;
        if (tok >= M) break;
        device const float4 *xr4 = reinterpret_cast<device const float4 *>(V + p.o0 + (size_t)tok * K);
        float4 acc4 = float4(0.0f);
        for (uint k = 0; k < K / 4; ++k) acc4 += wr4[k] * xr4[k];
        const float v = acc4.x + acc4.y + acc4.z + acc4.w + b;
        device float *o = out + (size_t)tok * N + r;
        if (p.n3 & 2u) *o += v; else *o = v;
    }
#endif
}

// =========================================================================
// OP 19: Vocoder transposed 1D conv (K = 2 * stride) for phase `p.n4` in 0..stride-1.
//        Reads x_pad[L+1, C_in] at V[o0] (frame 0 = prev_x, frames 1..L+1 = x),
//        writes out[(l*stride + phase), o] at V[o1] with bias W[o3 + o].
// bufs: [V, W], push: n0=C_in n1=C_out n2=L n3=stride n4=phase o0=x_pad o1=out o2=up_w o3=up_b
// 2D grid: (ceil(C_out / 32), ceil(L / 64)), tg = 256
// =========================================================================
#elif OP == 19
kernel void main0(device float *V [[buffer(0)]], device const float *W [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                  uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = p.n0, N = p.n1, M = p.n2, stride = p.n3, phase = p.n4;
    const uint r_base = tg.x * 32u, n_base = tg.y * 64u;
    if (r_base >= N || n_base >= M) return;
    const size_t w_row_stride = (size_t)(2u * stride) * K;
    device float *out = V + p.o1;
#if HAS_CARAMEL_MPP
    const int valid_m = int(min(32u, N - r_base));
    const int valid_n = int(min(64u, M - n_base));
    device float *w_cur = const_cast<device float *>(W + p.o2) + (size_t)r_base * w_row_stride + (size_t)phase * K;
    device float *w_prv = w_cur + (size_t)stride * K;
    device float *x_prv = V + p.o0 + (size_t)n_base * K;
    device float *x_cur = x_prv + K;
    constexpr auto desc_mul = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    constexpr auto desc_acc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate
    );
    mpp::tensor_ops::matmul2d<desc_mul, execution_simdgroups<8>> op_mul;
    mpp::tensor_ops::matmul2d<desc_acc, execution_simdgroups<8>> op_acc;
    auto tAc = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        w_cur, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(w_row_stride)}
    );
    auto tBc = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        x_cur, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(K)}
    );
    auto tAp = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        w_prv, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(w_row_stride)}
    );
    auto tBp = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        x_prv, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(K)}
    );
    auto cT = op_mul.template get_destination_cooperative_tensor<decltype(tAc), decltype(tBc), float>();
    op_mul.run(tAc, tBc, cT);
    op_acc.run(tAp, tBp, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            const uint l = n_base + uint(coords[0]);
            const uint row = r_base + uint(coords[1]);
            if (row < N && l < M) {
                out[((size_t)l * stride + phase) * N + row] = cT[i] + W[p.o3 + row];
            }
        }
    }
#else
    const uint r = r_base + (t & 31u);
    const uint m_grp = t >> 5u;
    if (r >= N) return;
    device const float4 *wc4 = reinterpret_cast<device const float4 *>(W + p.o2 + (size_t)r * w_row_stride + (size_t)phase * K);
    device const float4 *wp4 = reinterpret_cast<device const float4 *>(W + p.o2 + (size_t)r * w_row_stride + (size_t)(phase + stride) * K);
    const float b = W[p.o3 + r];
    for (uint dm = 0; dm < 8u; ++dm) {
        const uint l = n_base + m_grp * 8u + dm;
        if (l >= M) break;
        device const float4 *xp4 = reinterpret_cast<device const float4 *>(V + p.o0 + (size_t)l * K);
        device const float4 *xc4 = reinterpret_cast<device const float4 *>(V + p.o0 + (size_t)(l + 1u) * K);
        float4 acc4 = float4(0.0f);
        for (uint k = 0; k < K / 4; ++k) acc4 += wc4[k] * xc4[k] + wp4[k] * xp4[k];
        out[((size_t)l * stride + phase) * N + r] = acc4.x + acc4.y + acc4.z + acc4.w + b;
    }
#endif
}

// =========================================================================
// OP 20: Vocoder final conv (out.w [1, 7, 32] + out.b [1]) + tanh -> mono 48 kHz samples.
// bufs: [V, W], push: n0=L n1=32 o0=x o1=out o2=hist[6,32] o3=w[7,32] o4=b[1]
// grid = ceil(L / 256), tg = 256
// =========================================================================
#elif OP == 20
kernel void main0(device float *V [[buffer(0)]], device const float *W [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint3 idx [[thread_position_in_grid]]) {
    const uint t = idx.x, L = p.n0;
    if (t >= L) return;
    float4 acc4 = float4(0.0f);
    for (uint j = 0; j < 7u; ++j) {
        const uint back = 6u - j;
        device const float4 *xr4 = reinterpret_cast<device const float4 *>(
            (t >= back) ? (V + p.o0 + (size_t)(t - back) * 32u)
                        : (V + p.o2 + (size_t)(6u + t - back) * 32u)
        );
        device const float4 *wr4 = reinterpret_cast<device const float4 *>(W + p.o3 + (size_t)j * 32u);
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) acc4 += wr4[k] * xr4[k];
    }
    V[p.o1 + t] = tanh(acc4.x + acc4.y + acc4.z + acc4.w + W[p.o4]);
}

// =========================================================================
// OP 21: Fused Gate + Up + SwiGLU for M > 4 with packed half input & output!
//   Computes out_h[tok][row] = half(silu((x . W_gate^T)[tok][row]) * (x . W_up^T)[tok][row])
//   in registers without writing or reading intermediate float gate/up buffers (saves 1.44 MB/layer
//   + 180 SwiGLU dispatches/barriers per patch).
// bufs: [A(f32 arena), W_gate(bf16), W_up(bf16)],
// push: n0=K n1=inter n2=M o0=x_half o1=out_half   tg=128, grid=(ceil(inter/64), ceil(M/32))
// =========================================================================
#elif OP == 21
kernel void main0(device float *A [[buffer(0)]], device const uchar *wg [[buffer(1)]],
                  device const uchar *wu [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = p.n0, N = p.n1, M = p.n2;
    constexpr uint BM = 32u, BN = 32u;
    const uint r_base = tg.x * BM, n_base = tg.y * BN;
    if (r_base >= N || n_base >= M) return;
    device half *x_h = reinterpret_cast<device half *>(A + p.o0) + (size_t)n_base * K;
    device half *out_h = reinterpret_cast<device half *>(A + p.o1);
#if HAS_CARAMEL_MPP
    const int valid_m = int(min(BM, N - r_base));
    const int valid_n = int(min(BN, M - n_base));
    device bfloat *wg_bf = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(wg)) + (size_t)r_base * K;
    device bfloat *wu_bf = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(wu)) + (size_t)r_base * K;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_h, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(K)}
    );
    auto tAg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        wg_bf, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(K)}
    );
    auto tAu = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        wu_bf, dextents<int32_t, 2>(int(K), valid_m), array<int32_t, 2>{1, int(K)}
    );
    auto cG = op.template get_destination_cooperative_tensor<decltype(tAg), decltype(tB), float>();
    auto cU = op.template get_destination_cooperative_tensor<decltype(tAu), decltype(tB), float>();
    op.run(tAg, tB, cG);
    op.run(tAu, tB, cU);
    #pragma unroll
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto coords = cG.get_multidimensional_index(i);
            const uint tok = n_base + uint(coords[0]);
            const uint row = r_base + uint(coords[1]);
            if (row < N && tok < M) {
                out_h[(size_t)tok * N + row] = half(silu(cG[i]) * cU[i]);
            }
        }
    }
#else
    const uint sg = t >> 5u, lane = t & 31u;
    constexpr uint STRIDE = KCH + 4u;
    threadgroup half sh_a[BM * STRIDE];
    threadgroup half sh_b[BN * STRIDE];
    const uint m_off = (sg & 1u) * 16u, n_off = (sg >> 1u) * 16u;
    simdgroup_float8x8 accG[2][2], accU[2][2];
    #pragma unroll
    for (uint r = 0; r < 2; ++r)
        #pragma unroll
        for (uint c = 0; c < 2; ++c) {
            accG[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            accU[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint k0 = 0; k0 < K; k0 += KCH) {
        for (uint idx = t; idx < BN * (KCH / 4); idx += 128) {
            const uint xm = idx >> 3, xk4 = (idx & 7) * 4;
            if (n_base + xm < M && k0 + xk4 + 3 < K) {
                *reinterpret_cast<threadgroup half4 *>(sh_b + xm * STRIDE + xk4) =
                    *reinterpret_cast<device const half4 *>(x_h + (size_t)xm * K + k0 + xk4);
            } else {
                for (uint z = 0; z < 4; ++z)
                    sh_b[xm * STRIDE + xk4 + z] = (n_base + xm < M && k0 + xk4 + z < K) ? x_h[(size_t)xm * K + k0 + xk4 + z] : 0.0h;
            }
        }
        // Pass 1: gate
        for (uint idx = t; idx < BM * (KCH / 4); idx += 128) {
            const uint wn = idx >> 3, wk4 = (idx & 7) * 4;
            if (r_base + wn < N && k0 + wk4 + 3 < K) {
                ushort4 wv = *reinterpret_cast<device const ushort4 *>(wg + (((size_t)(r_base + wn)) * K + k0 + wk4) * 2);
                *reinterpret_cast<threadgroup half4 *>(sh_a + wn * STRIDE + wk4) = half4(bf(wv[0]), bf(wv[1]), bf(wv[2]), bf(wv[3]));
            } else {
                for (uint z = 0; z < 4; ++z)
                    sh_a[wn * STRIDE + wk4 + z] = (r_base + wn < N && k0 + wk4 + z < K)
                        ? half(bf(*reinterpret_cast<device const ushort *>(wg + (((size_t)(r_base + wn)) * K + k0 + wk4 + z) * 2))) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < KCH / 8; ++ks) {
            simdgroup_half8x8 ma[2];
            #pragma unroll
            for (uint r = 0; r < 2; ++r)
                simdgroup_load(ma[r], sh_a + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_b + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 2; ++r)
                    simdgroup_multiply_accumulate(accG[r][c], ma[r], mb, accG[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Pass 2: up (reusing sh_b already in threadgroup memory!)
        for (uint idx = t; idx < BM * (KCH / 4); idx += 128) {
            const uint wn = idx >> 3, wk4 = (idx & 7) * 4;
            if (r_base + wn < N && k0 + wk4 + 3 < K) {
                ushort4 wv = *reinterpret_cast<device const ushort4 *>(wu + (((size_t)(r_base + wn)) * K + k0 + wk4) * 2);
                *reinterpret_cast<threadgroup half4 *>(sh_a + wn * STRIDE + wk4) = half4(bf(wv[0]), bf(wv[1]), bf(wv[2]), bf(wv[3]));
            } else {
                for (uint z = 0; z < 4; ++z)
                    sh_a[wn * STRIDE + wk4 + z] = (r_base + wn < N && k0 + wk4 + z < K)
                        ? half(bf(*reinterpret_cast<device const ushort *>(wu + (((size_t)(r_base + wn)) * K + k0 + wk4 + z) * 2))) : 0.0h;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < KCH / 8; ++ks) {
            simdgroup_half8x8 ma[2];
            #pragma unroll
            for (uint r = 0; r < 2; ++r)
                simdgroup_load(ma[r], sh_a + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_b + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 2; ++r)
                    simdgroup_multiply_accumulate(accU[r][c], ma[r], mb, accU[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sg_g = reinterpret_cast<threadgroup float *>(sh_a) + sg * 64u;
    threadgroup float *sg_u = reinterpret_cast<threadgroup float *>(sh_b) + sg * 64u;
    const uint sub_col = lane >> 2u, sub_r2 = (lane & 3u) * 2u;
    for (uint c = 0; c < 2; ++c) {
        const uint tok = n_base + n_off + c * 8u + sub_col;
        for (uint r = 0; r < 2; ++r) {
            simdgroup_store(accG[r][c], sg_g, 8u, ulong2(0, 0), true);
            simdgroup_store(accU[r][c], sg_u, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < M) {
                const uint row0 = r_base + m_off + r * 8u + sub_r2;
                if (row0 < N) out_h[(size_t)tok * N + row0] = half(silu(sg_g[sub_col * 8u + sub_r2]) * sg_u[sub_col * 8u + sub_r2]);
                if (row0 + 1u < N) out_h[(size_t)tok * N + row0 + 1u] = half(silu(sg_g[sub_col * 8u + sub_r2 + 1u]) * sg_u[sub_col * 8u + sub_r2 + 1u]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}

// =========================================================================
// OP 22: Fused Q + K + V projection for M > 4 with packed half input!
//   Single dispatch covering Q (2048 rows, tg.x 0..31), K (256 rows, tg.x 32..35), V (256 rows, tg.x 36..39).
// bufs: [A(f32 arena), W_q(bf16), W_k(bf16), W_v(bf16)],
// push: n0=K n2=M o0=x_half o1=q_off o2=k_off o3=v_off   tg=128, grid=(40, ceil(M/32))
// =========================================================================
#elif OP == 22
kernel void main0(device float *A [[buffer(0)]], device const uchar *wq [[buffer(1)]],
                  device const uchar *wk [[buffer(2)]], device const uchar *wv [[buffer(3)]],
                  constant Params &p [[buffer(4)]],
                  uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    const uint K = p.n0, M = p.n2;
    constexpr uint BM = 64u, BN = 32u;
    const uint n_base = tg.y * BN;
    if (n_base >= M) return;
    device const uchar *w_ptr;
    device float *out;
    uint r_base, N_proj;
    if (tg.x < 32u) {
        w_ptr = wq; out = A + p.o1; r_base = tg.x * 64u; N_proj = 2048u;
    } else if (tg.x < 36u) {
        w_ptr = wk; out = A + p.o2; r_base = (tg.x - 32u) * 64u; N_proj = 256u;
    } else {
        w_ptr = wv; out = A + p.o3; r_base = (tg.x - 36u) * 64u; N_proj = 256u;
    }
    device half *x_h = reinterpret_cast<device half *>(A + p.o0) + (size_t)n_base * K;
#if HAS_CARAMEL_MPP
    const int valid_n = int(min(BN, M - n_base));
    device bfloat *w_bf = reinterpret_cast<device bfloat *>(const_cast<device uchar *>(w_ptr)) + (size_t)r_base * K;
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        int(BM), int(BN), static_cast<int>(metal::dynamic_extent),
        false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply
    );
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        w_bf, dextents<int32_t, 2>(int(K), int(BM)), array<int32_t, 2>{1, int(K)}
    );
    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(
        x_h, dextents<int32_t, 2>(int(K), valid_n), array<int32_t, 2>{1, int(K)}
    );
    auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    op.run(tA, tB, cT);
    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto coords = cT.get_multidimensional_index(i);
            const uint tok = n_base + uint(coords[0]);
            const uint row = r_base + uint(coords[1]);
            if (tok < M) out[(size_t)tok * N_proj + row] = cT[i];
        }
    }
#else
    const uint sg = t >> 5u, lane = t & 31u;
    constexpr uint STRIDE = KCH + 4u;
    threadgroup half sh_a[BM * STRIDE];
    threadgroup half sh_b[BN * STRIDE];
    const uint m_off = (sg & 1u) * 32u, n_off = (sg >> 1u) * 16u;
    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint r = 0; r < 4; ++r)
        #pragma unroll
        for (uint c = 0; c < 2; ++c)
            acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k0 = 0; k0 < K; k0 += KCH) {
        for (uint idx = t; idx < BM * (KCH / 4); idx += 128) {
            const uint wn = idx >> 3, wk4 = (idx & 7) * 4;
            ushort4 wv4 = *reinterpret_cast<device const ushort4 *>(w_ptr + (((size_t)(r_base + wn)) * K + k0 + wk4) * 2);
            *reinterpret_cast<threadgroup half4 *>(sh_a + wn * STRIDE + wk4) = half4(bf(wv4[0]), bf(wv4[1]), bf(wv4[2]), bf(wv4[3]));
        }
        for (uint idx = t; idx < BN * (KCH / 4); idx += 128) {
            const uint xm = idx >> 3, xk4 = (idx & 7) * 4;
            if (n_base + xm < M) {
                *reinterpret_cast<threadgroup half4 *>(sh_b + xm * STRIDE + xk4) =
                    *reinterpret_cast<device const half4 *>(x_h + (size_t)xm * K + k0 + xk4);
            } else {
                *reinterpret_cast<threadgroup half4 *>(sh_b + xm * STRIDE + xk4) = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint ks = 0; ks < KCH / 8; ++ks) {
            simdgroup_half8x8 ma[4];
            #pragma unroll
            for (uint r = 0; r < 4; ++r)
                simdgroup_load(ma[r], sh_a + (m_off + r * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < 2; ++c) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_b + (n_off + c * 8u) * STRIDE + ks * 8u, STRIDE, ulong2(0, 0), true);
                #pragma unroll
                for (uint r = 0; r < 4; ++r)
                    simdgroup_multiply_accumulate(acc[r][c], ma[r], mb, acc[r][c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float *sg_stg = reinterpret_cast<threadgroup float *>(sh_a) + sg * 64u;
    const uint sub_col = lane >> 2u, sub_r2 = (lane & 3u) * 2u;
    for (uint c = 0; c < 2; ++c) {
        const uint tok = n_base + n_off + c * 8u + sub_col;
        for (uint r = 0; r < 4; ++r) {
            simdgroup_store(acc[r][c], sg_stg, 8u, ulong2(0, 0), true);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (tok < M) {
                const uint row0 = r_base + m_off + r * 8u + sub_r2;
                out[(size_t)tok * N_proj + row0] = sg_stg[sub_col * 8u + sub_r2];
                out[(size_t)tok * N_proj + row0 + 1u] = sg_stg[sub_col * 8u + sub_r2 + 1u];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif
}
#endif
