// Native Apple Silicon Metal compute shaders for Caramel-2 (see the design spec).
// Single `main0` entry point selected by `#define OP <id>` (compatible with `vk::Gpu::native_pipe`).
// Weights are BF16 `[N][K]` row-major, read zero-copy from the safetensors mmap and widened to
// FP32 by a bit shift; activations live in one FP32 "arena" buffer addressed by push-constant
// offsets, integer data (ids, slots) in a second buffer. Every op is compiled once per weight
// tensor (or once for weightless ops).

#if defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX && __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#define CARAMEL_USE_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_stdlib>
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

constant constexpr uint NT = 64;   // output rows per threadgroup (linear, M > 1)
constant constexpr uint KCH = 64;  // K chunk (linear)
constant constexpr uint MT = 88;   // max M per linear dispatch (4 takes x 22 rows)
constant constexpr uint HD = 128;

inline float bf(uint v) { return as_type<float>(v << 16); }

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// =========================================================================
// OP 0: out = x . W^T (+ bias) with x at A[o0] (rows M, stride n4), out at A[o1] (stride n5),
// bias at A[o2]. n3 bit 0: has bias; bit 1: accumulate into out (x += ...).
// bufs: [A(f32 arena), W(bf16), A again as the bias binding],
// push: n0=K n1=N n2=M n3=flags n4=x_stride n5=out_stride o0=x o1=out o2=bias
// tg=256; grid = ceil(N/8) when M == 1, else ceil(N/64)
// =========================================================================
#if OP == 0
kernel void main0(device float *A [[buffer(0)]], device const uchar *w [[buffer(1)]],
                  device const float *bias [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    // Activations tile [m][k] (rows of KCH halves); weights tile [k][n] so the MMA loads B directly.
    // M == 1 path tiles (one activation row, 8 output rows per simdgroup).
    threadgroup half xrow[KCH];
    threadgroup half wrow[8][KCH];
#if !defined(CARAMEL_USE_MPP)
    threadgroup half xs[MT][KCH];
    threadgroup half ws[KCH][NT];
#endif
    device const float *x = A + p.o0;
    device float *out = A + p.o1;
    const uint K = p.n0, N = p.n1, M = p.n2, nl = t / 4, sub = t % 4;
    if (M == 1) {
        // One simdgroup per output row: lane sums K elements l, l+32, ... then simd_sum.
        const uint r = tg.x * 8 + (t >> 5), lane = t & 31, r0 = tg.x * 8;
        float acc = 0.0f;
        for (uint c = 0; c < K; c += KCH) {
            const uint kc = min(KCH, K - c);
            for (uint i = t; i < 8 * KCH; i += 256) wrow[i / KCH][i % KCH] = half(bf(*reinterpret_cast<device const ushort *>(w + (((size_t)(r0 + i / KCH)) * K + c + i % KCH) * 2)));
            for (uint i = t; i < KCH; i += 256) xrow[i] = half(x[c + i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint rn = t >> 5;
            for (uint k = lane; k < kc; k += 32) acc += float(wrow[rn][k]) * float(xrow[k]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc = simd_sum(acc);
        if (lane == 0 && r < N) {
            const float v = acc + ((p.n3 & 1u) ? bias[p.o2 + r] : 0.0f);
            out[r] = (p.n3 & 2u) ? out[r] + v : v; // bit 1: accumulate into out
        }
        return;
    }
    // MMA path (dory2.metal OP 13 idiom): A = weight rows [RW][k], B = activations [BN][k]
    // (loaded transposed), acc[rw][tok]. One threadgroup = 8 simdgroups covering 32 weight
    // rows x 64 token rows; token blocks of 64 are looped inside the kernel.
    constexpr uint RW = 32;  // weight rows per threadgroup
    constexpr uint BN = 64;  // activation rows per pass
    constexpr uint SG_M = 2, SG_N = 4; // simdgroup grid over (weight rows, tokens)
    constexpr uint SUB_M = RW / SG_M, SUB_N = BN / SG_N;
    constexpr uint RM8 = SUB_M / 8, CN8 = SUB_N / 8;
    constexpr uint STRIDE = KCH;
    threadgroup half sh_b[BN * STRIDE];
#if !defined(CARAMEL_USE_MPP)
    threadgroup half sh_a[RW * STRIDE];
#else
    // Per-simdgroup column-major weight tiles (16 rows x 32 k), double buffered for the MPP op.
    threadgroup half wcol[8][2][16 * 32];
#endif
    const uint sg = t >> 5, lane = t & 31;
    const uint r_base = tg.x * RW;
    for (uint n_base = 0; n_base < M; n_base += BN) {
        const uint m_off = (sg % SG_M) * SUB_M;   // weight-row offset of this simdgroup
        const uint n_off = (sg / SG_M) * SUB_N;   // token offset of this simdgroup
#if defined(CARAMEL_USE_MPP)
        constexpr uint TROWS = SUB_N, COLS = SUB_M, DEPTH = 32;
        constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(int(TROWS), int(COLS), int(DEPTH), false, true, false,
                                                                   mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
        mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
        // Activation rows of this simdgroup: [k][row] view with row stride STRIDE, sliced per depth step.
        auto a_view = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(sh_b + n_off * STRIDE, dextents<int32_t, 2>{int(K), int(TROWS)}, array<int32_t, 2>{1, int(STRIDE)});
        auto acc = op.template get_destination_cooperative_tensor<
            decltype(a_view.template slice<DEPTH, int(TROWS)>(0, 0)),
            decltype(tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(wcol[0][0], dextents<int32_t, 2>{int(DEPTH), int(COLS)}, array<int32_t, 2>{1, int(DEPTH)})), float>();
        for (uint16_t j = 0; j < acc.get_capacity(); ++j)
            if (acc.is_valid_element(j))
                acc[j] = 0.0f;
        for (uint k0 = 0; k0 < K; k0 += KCH) {
            const uint kc = min(KCH, K - k0);
            for (uint i = t; i < BN * KCH; i += 256) {
                const uint m = i / KCH, k = i % KCH;
                sh_b[m * STRIDE + k] = (n_base + m < M && k < kc) ? half(x[(size_t)(n_base + m) * p.n4 + k0 + k]) : 0.0h;
            }
            // Column-major weight tiles: wcol[simdgroup][tile][k + col * DEPTH].
            for (uint i = lane; i < COLS * KCH; i += 32) {
                const uint col = i / KCH, k = i % KCH, tile = k / DEPTH, kk = k % DEPTH;
                wcol[sg][tile][kk + col * DEPTH] = (r_base + m_off + col < N && k < kc)
                    ? half(bf(*reinterpret_cast<device const ushort *>(w + (((size_t)(r_base + m_off + col)) * K + k0 + k) * 2)))
                    : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint ks = 0; ks < KCH / DEPTH; ++ks) {
                auto aslice = a_view.template slice<DEPTH, int(TROWS)>(int(k0 + ks * DEPTH), 0);
                auto bview = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(wcol[sg][ks], dextents<int32_t, 2>{int(DEPTH), int(COLS)}, array<int32_t, 2>{1, int(DEPTH)});
                auto bslice = bview.template slice<DEPTH, int(COLS)>(0, 0);
                op.run(aslice, bslice, acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Write the 16 x 16 block: coords[0] = activation row, coords[1] = weight row.
        for (uint16_t j = 0; j < acc.get_capacity(); ++j) {
            if (!acc.is_valid_element(j))
                continue;
            auto coords = acc.get_multidimensional_index(j);
            const uint tok = n_base + n_off + uint(coords[0]);
            const uint row = r_base + m_off + uint(coords[1]);
            if (tok < M && row < N) {
                float v = acc[j] + ((p.n3 & 1u) ? bias[p.o2 + row] : 0.0f);
                device float *o = out + (size_t)tok * p.n5 + row;
                if (p.n3 & 2u) *o += v; else *o = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        continue;
#else
        simdgroup_float8x8 acc[RM8][CN8];
        #pragma unroll
        for (uint r = 0; r < RM8; ++r)
            #pragma unroll
            for (uint c = 0; c < CN8; ++c)
                acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint k0 = 0; k0 < K; k0 += KCH) {
            const uint kc = min(KCH, K - k0);
            // Weights: 32 rows (n) x KCH, bf16 -> half.
            for (uint i = t; i < RW * KCH; i += 256) {
                const uint n = i / KCH, k = i % KCH;
                sh_a[n * STRIDE + k] = (r_base + n < N && k < kc) ? half(bf(*reinterpret_cast<device const ushort *>(w + (((size_t)(r_base + n)) * K + k0 + k) * 2))) : 0.0h;
            }
            // Activations: BN rows (m) x KCH.
            for (uint i = t; i < BN * KCH; i += 256) {
                const uint m = i / KCH, k = i % KCH;
                sh_b[m * STRIDE + k] = (n_base + m < M && k < kc) ? half(x[(size_t)(n_base + m) * p.n4 + k0 + k]) : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint ks = 0; ks < KCH / 8; ++ks) {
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
        (void)acc;
    threadgroup float *sg_stg = reinterpret_cast<threadgroup float *>(sh_a) + sg * 64u;
        const uint sub_col = lane >> 2u;
        const uint sub_r2 = (lane & 3u) * 2u;
        for (uint c = 0; c < CN8; ++c) {
            const uint tok = n_base + n_off + c * 8u + sub_col;
            for (uint r = 0; r < RM8; ++r) {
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
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
}

// =========================================================================
// OP 1: RMSNorm M rows in place at A[o0] (stride n0): x <- x * rsqrt(mean(x^2)+eps) * weight(bf16)
// bufs: [A, weight], push: n0=H n2=M f0=eps    grid = M, tg = 256
// =========================================================================
#elif OP == 1
kernel void main0(device float *A [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n0;
    device float *row = A + p.o0 + (size_t)g * H;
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
    for (uint i = t; i < H; i += 256) row[i] = row[i] * inv * bf(*reinterpret_cast<device const ushort *>(weight + (size_t)i * 2));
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
//       v -> B2[o3 + slot*256], slot = U[o4 + m]. bufs: [A0, B1, B2, U]. grid = M, tg = 256
// =========================================================================
#elif OP == 3
kernel void main0(device const float *A0 [[buffer(0)]], device float *B1 [[buffer(1)]], device float *B2 [[buffer(2)]],
                  device const uint *U [[buffer(3)]], constant Params &p [[buffer(4)]],
                  uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const size_t dst = p.o2 + (size_t)U[p.o4 + g] * 256;
    B1[dst + t] = A0[p.o0 + (size_t)g * 256 + t];
    B2[p.o3 + (size_t)U[p.o4 + g] * 256 + t] = A0[p.o1 + (size_t)g * 256 + t];
}

// =========================================================================
// OP 4: causal attention over a cache. q[M][2048] at A0[o0]; row i attends keys j <= U[o4 + i]
//       in kc = B1[o1 + (i/n2)*n1 + j*256], vc = B2[o3 + (i/n2)*n1 + j*256]; out[M][2048] at A0[o2].
//       bufs: [A0, B1, B2, U], push: n0=M n1=per-sequence cache stride n2=rows per sequence (0/1 = one each)
//       o1=k cache offset o3=v cache offset o4=aux slots index
// grid = M * 16 (one simdgroup per head), tg = 32
// =========================================================================
#elif OP == 4
kernel void main0(device const float *A0 [[buffer(0)]], device const float *B1 [[buffer(1)]],
                  device const float *B2 [[buffer(2)]], device const uint *U [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint lane [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 16, h = g % 16, kh = h / 8;
    device const float *qr = A0 + p.o0 + (size_t)m * 2048 + h * HD;
    // Rows sharing one sequence (tokens of the same take/branch) share one cache block.
    device const float *kc = B1 + p.o1 + (size_t)(m / max(p.n2, 1u)) * p.n1, *vc = B2 + p.o3 + (size_t)(m / max(p.n2, 1u)) * p.n1;
    const uint n = U[p.o4 + m] + 1;
    const float scale = 1.0f / sqrt(128.0f);
    float best = -INFINITY;
    for (uint j = lane; j < n; j += 32) {
        device const float *kr = kc + (size_t)j * 256 + kh * HD;
        float d = 0.0f;
        for (uint i = 0; i < HD; i++) d += qr[i] * kr[i];
        d *= scale;
        if (d > best) best = d;
    }
    float mx = simd_max(best);
    float total = 0.0f;
    float acc[HD];
    for (uint i = 0; i < HD; i++) acc[i] = 0.0f;
    for (uint j = lane; j < n; j += 32) {
        device const float *kr = kc + (size_t)j * 256 + kh * HD;
        float d = 0.0f;
        for (uint i = 0; i < HD; i++) d += qr[i] * kr[i];
        const float e = exp(d * scale - mx);
        total += e;
        device const float *vr = vc + (size_t)j * 256 + kh * HD;
        for (uint i = 0; i < HD; i++) acc[i] += e * vr[i];
    }
    const float inv = 1.0f / simd_sum(total);
    device float *o = const_cast<device float *>(A0) + p.o2 + (size_t)m * 2048 + h * HD;
    for (uint i = 0; i < HD; i++) o[i] = simd_sum(acc[i]) * inv;
}

// =========================================================================
// OP 5: SwiGLU: A[o2] = silu(A[o0]) * A[o1] over n0*n1 elements    grid = ceil(n0*n1/256)
// =========================================================================
#elif OP == 5
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) A[p.o2 + c.x] = silu(A[p.o0 + c.x]) * A[p.o1 + c.x];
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
    const uint j = U[p.n3];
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
        else if (tok == 2) v = A[p.o2 + (size_t)U[p.n3] * H + i];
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
#endif
