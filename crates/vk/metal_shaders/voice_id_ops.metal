// LMTL_PUSH: 30
// Native Apple Silicon port of `crates/vk/shaders/voice_id_ops.comp`: the SpeechBrain ECAPA-TDNN
// Voice ID network ops (0..=7; the fbank frontend ops 8, 9 live in `voice_id_fbank.comp`). Same
// arena layout, `PcVi` push-constant ABI and op numbering as the Vulkan shader; `SPEC_0` = OP,
// `SPEC_1` = GEMM tile rows `BN` (64 on Metal), `SPEC_2` = workgroup size (128 for the GEMM, 256
// for the elementwise / reduction ops), `SPEC_3` = GEMM tile frames `BT` (64).
//
// Why a native port: an Apple GPU gives each thread ~64 FP32 registers before the compiler
// spills, so the Vulkan GEMM tile (16 rows x 4 frames = 64 accumulators per thread) ran at
// 0.23 TFLOPS on an M4, while the same algorithm with 8 x 4 = 32 accumulators runs at
// 1.7 TFLOPS (4.6x, 57% of the 2.96 TFLOPS raw FP32 FMA ceiling). `simdgroup_float8x8` FP32
// was slower (0.73 TFLOPS). No subgroup intrinsics. Math ops use `precise::`: Metal's fast-math
// `tanh(x)` returns 0 for x >= 44 and NaN above ~44.4 (it evaluates exp(2x)), which produced
// NaN on real-shape activations.
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 64u
#endif
#ifndef SPEC_2
#define SPEC_2 256u
#endif
#ifndef SPEC_3
#define SPEC_3 64u
#endif

#define OP SPEC_0
#define BN SPEC_1
#define BT SPEC_3
#define WG SPEC_2
#define BK 16u
#define WSTRIDE (BK + 1u)

struct Pc {
    uint a[8];
    uint o[8];
    float f0;
    float f1;
};

constant float NEG_INF = -3.4028235e38f;

static inline float wg_sum(threadgroup float* sh_r, uint tid, float v) {
    sh_r[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sh_r[tid] += sh_r[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = sh_r[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

static inline float wg_max(threadgroup float* sh_r, uint tid, float v) {
    sh_r[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1u) {
        if (tid < s) sh_r[tid] = max(sh_r[tid], sh_r[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = sh_r[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// OP 0 activation gather (`a5` modes): 0 plain rows of `x [K, N]`, 1 Res2Net pass-through,
// 2 Res2Net chaining add, 3 ASP global context, 4/5 reflect-padded im2col of a frame-major /
// channel-major input with kernel width `a4` and dilation | pad << 8 in `f1`'s bits.
static inline float vi_x(device float* A, constant Pc& pc, uint k, uint t) {
    if (pc.a[5] >= 4u) {
        uint bits = as_type<uint>(pc.f1);
        uint d = bits & 255u, pad = (bits >> 8u) & 255u;
        int src = int(t) + int(k % pc.a[4]) * int(d) - int(pad);
        int hi = int(pc.a[1]) - 1;
        while (src < 0 || src > hi) src = (src < 0) ? -src : 2 * hi - src;
        uint ci = k / pc.a[4];
        if (pc.a[5] == 4u) return A[pc.o[1] + uint(src) * pc.a[7] + ci];
        float a = A[pc.o[1] + ci * pc.a[1] + uint(src)];
        return pc.a[5] == 5u ? a : a + A[pc.o[6] + ci * pc.a[1] + uint(src)];
    }
    uint mode = pc.a[5];
    uint base = pc.o[1] + k * pc.a[1] + t;
    if (mode == 0u) return A[base];
    if (mode == 1u) return A[(k < pc.a[4] ? pc.o[6] : pc.o[1]) + k * pc.a[1] + t];
    if (mode == 2u) return A[base] + A[pc.o[6] + k * pc.a[1] + t];
    return k < pc.a[4] ? A[base] : A[pc.o[6] + (k - pc.a[4])];
}

static inline float4 vi_x4(device float* A, constant Pc& pc, uint k, uint gn) {
    uint mode = pc.a[5], N = pc.a[1], a = pc.o[1] + k * N + gn;
    if (mode == 0u) return float4(A[a], A[a + 1u], A[a + 2u], A[a + 3u]);
    if (mode == 1u) {
        a = (k < pc.a[4] ? pc.o[6] : pc.o[1]) + k * N + gn;
        return float4(A[a], A[a + 1u], A[a + 2u], A[a + 3u]);
    }
    if (mode == 2u) {
        uint b = pc.o[6] + k * N + gn;
        return float4(A[a], A[a + 1u], A[a + 2u], A[a + 3u])
             + float4(A[b], A[b + 1u], A[b + 2u], A[b + 3u]);
    }
    return float4(vi_x(A, pc, k, gn), vi_x(A, pc, k, gn + 1u), vi_x(A, pc, k, gn + 2u), vi_x(A, pc, k, gn + 3u));
}

// OP 0: `C[M, N] = A[M, K] * B[K, N]` with the fused epilogue (+ bias, ReLU, folded BN, tanh).
// Weights `[M, K]` are k-block repacked (`[k / 16][row][k % 16]`), `x` is `[K, N]`, `out` is
// `[M, N]`. Grid `(ceil(N / BT) * S, ceil(M / BN), 1)`; `a6 = S > 1` writes raw partials for
// `VI_OP_GEMM_REDUCE`.
static inline void op_gemm(device float* A, constant Pc& pc, uint tid, uint3 gid,
                           threadgroup float* sh_w, threadgroup float* sh_x) {
    uint M = pc.a[0], N = pc.a[1], K = pc.a[2], flags = pc.a[3];
    uint W0 = pc.o[0], C0 = pc.o[2], BIAS = pc.o[3], SCALE = pc.o[4], SHIFT = pc.o[5], PART = pc.o[7];
    uint S = pc.a[6], sl = gid.x % S;
    uint slice_len = ((K / S + BK) & ~(BK - 1u));
    uint KA = min(sl * slice_len, K), KE = min(KA + slice_len, K);
    const uint TY = WG / 16u, NR = BN / TY, NT = BT / 16u;
    uint tx = tid & 15u, ty = tid >> 4u;
    uint r0 = gid.y * BN;
    uint n0 = (gid.x / S) * BT;
    float acc[NR * NT];
    #pragma unroll
    for (uint i = 0u; i < NR * NT; ++i) acc[i] = 0.0f;
    const uint NW = BN * BK / WG / 4u, NX = BT * BK / WG / 4u;
    for (uint k0 = KA; k0 < KE; k0 += BK) {
        #pragma unroll
        for (uint i = 0u; i < NW; ++i) {
            uint idx = tid + i * WG;
            uint r = idx / (BK / 4u), q = idx % (BK / 4u);
            uint gk = k0 + 4u * q;
            uint wb = W0 + (gk / 16u * M + r0 + r) * 16u + gk % 16u;
            float4 w = (r0 + r < M) ? *((device const float4*)(A + wb)) : float4(0.0f);
            sh_w[r * WSTRIDE + q * 4u + 0u] = w.x;
            sh_w[r * WSTRIDE + q * 4u + 1u] = w.y;
            sh_w[r * WSTRIDE + q * 4u + 2u] = w.z;
            sh_w[r * WSTRIDE + q * 4u + 3u] = w.w;
        }
        #pragma unroll
        for (uint i = 0u; i < NX; ++i) {
            uint idx = tid + i * WG;
            uint k = idx / (BT / 4u), gn = (idx % (BT / 4u)) * 4u;
            float4 x;
            if (n0 + gn + 3u < N && k0 + k < KE) x = vi_x4(A, pc, k0 + k, n0 + gn);
            else if (n0 + gn < N && k0 + k < KE) x = float4(vi_x(A, pc, k0 + k, n0 + gn), 0.0f, 0.0f, 0.0f);
            else x = float4(0.0f);
            sh_x[(gn + 0u) * WSTRIDE + k] = x.x;
            sh_x[(gn + 1u) * WSTRIDE + k] = x.y;
            sh_x[(gn + 2u) * WSTRIDE + k] = x.z;
            sh_x[(gn + 3u) * WSTRIDE + k] = x.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0u; kk < BK; ++kk) {
            float wv[NR];
            float xv[NT];
            #pragma unroll
            for (uint r = 0u; r < NR; ++r) wv[r] = sh_w[(ty * NR + r) * WSTRIDE + kk];
            #pragma unroll
            for (uint m = 0u; m < NT; ++m) xv[m] = sh_x[(tx * NT + m) * WSTRIDE + kk];
            #pragma unroll
            for (uint r = 0u; r < NR; ++r)
                #pragma unroll
                for (uint m = 0u; m < NT; ++m) acc[r * NT + m] = fma(wv[r], xv[m], acc[r * NT + m]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool relu = (flags & 1u) != 0u, tanh_f = (flags & 2u) != 0u, bn = (flags & 4u) != 0u;
    if (S > 1u) {
        #pragma unroll
        for (uint r = 0u; r < NR; ++r) {
            uint g = r0 + ty * NR + r;
            if (g >= M) continue;
            #pragma unroll
            for (uint m = 0u; m < NT; ++m) {
                uint gn = n0 + tx * NT + m;
                if (gn < N) A[PART + (sl * M + g) * N + gn] = acc[r * NT + m];
            }
        }
        return;
    }
    #pragma unroll
    for (uint r = 0u; r < NR; ++r) {
        uint g = r0 + ty * NR + r;
        if (g >= M) continue;
        float v0 = A[BIAS + g];
        float sc = bn ? A[SCALE + g] : 1.0f;
        float sh = bn ? A[SHIFT + g] : 0.0f;
        #pragma unroll
        for (uint m = 0u; m < NT; ++m) {
            uint gn = n0 + tx * NT + m;
            if (gn >= N) continue;
            float v = acc[r * NT + m] + v0;
            if (relu) v = max(v, 0.0f);
            if (bn) v = fma(v, sc, sh);
            if (tanh_f) v = precise::tanh(v);
            A[C0 + g * N + gn] = v;
        }
    }
}

// OP 1: split-K reduction `out[i] = act(sum_s part[s * M * N + i] + bias[i / N])`. Grid
// `(ceil(M * N / WG), 1, 1)`.
static inline void op_gemm_reduce(device float* A, constant Pc& pc, uint tid, uint3 gid) {
    uint M = pc.a[0], N = pc.a[1], S = pc.a[2], flags = pc.a[3];
    uint i = gid.x * WG + tid;
    if (i >= M * N) return;
    float v = A[pc.o[2] + i / N];
    for (uint s = 0u; s < S; ++s) v += A[pc.o[0] + s * M * N + i];
    if ((flags & 1u) != 0u) v = max(v, 0.0f);
    if ((flags & 4u) != 0u) v = fma(v, A[pc.o[3] + i / N], A[pc.o[4] + i / N]);
    if ((flags & 2u) != 0u) v = precise::tanh(v);
    A[pc.o[1] + i] = v;
}

// OP 2: in place on `[C, T]`: optional ReLU, BN (`x * scale[c] + shift[c]`), tanh.
static inline void op_post(device float* A, constant Pc& pc, uint tid, uint3 gid) {
    uint i = gid.x * WG + tid;
    if (i >= pc.a[0] * pc.a[1]) return;
    uint c = i / pc.a[1];
    uint flags = pc.a[2];
    float v = A[pc.o[0] + i];
    if ((flags & 1u) != 0u) v = max(v, 0.0f);
    if ((flags & 4u) != 0u) v = fma(v, A[pc.o[1] + c], A[pc.o[2] + c]);
    if ((flags & 2u) != 0u) v = precise::tanh(v);
    A[pc.o[0] + i] = v;
}

// OP 3: channel mean over time `[C, T] -> mean[C]`. Grid `(C, 1, 1)`.
static inline void op_time_mean(device float* A, constant Pc& pc, uint tid, uint3 gid, threadgroup float* sh_r) {
    uint c = gid.x, T = pc.a[1];
    float acc = 0.0f;
    for (uint t = tid; t < T; t += WG) acc += A[pc.o[0] + c * T + t];
    acc = wg_sum(sh_r, tid, acc);
    if (tid == 0u) A[pc.o[1] + c] = acc / float(T);
}

// OP 4: `out[c, t] = h2[c, t] * sigmoid(se[c]) + x[c, t]`.
static inline void op_se_scale(device float* A, constant Pc& pc, uint tid, uint3 gid) {
    uint i = gid.x * WG + tid;
    if (i >= pc.a[0] * pc.a[1]) return;
    uint c = i / pc.a[1];
    float g = 1.0f / (1.0f + precise::exp(-A[pc.o[1] + c]));
    A[pc.o[3] + i] = fma(A[pc.o[0] + i], g, A[pc.o[2] + i]);
}

// OP 5: per-channel (weighted) mean and `sqrt(max(var, 1e-12))` std over time. Grid `(C, 1, 1)`.
static inline void op_stats(device float* A, constant Pc& pc, uint tid, uint3 gid,
                            threadgroup float* sh_r, threadgroup float* sh_c) {
    uint c = gid.x, T = pc.a[1];
    bool has_w = pc.a[2] != 0u;
    float inv_t = 1.0f / float(T);
    float m = 0.0f;
    for (uint t = tid; t < T; t += WG) {
        uint i = c * T + t;
        float w = has_w ? A[pc.o[1] + i] : inv_t;
        m += w * A[pc.o[0] + i];
    }
    m = wg_sum(sh_r, tid, m);
    if (tid == 0u) {
        A[pc.o[2] + c] = m;
        sh_c[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh_c[0];
    float var = 0.0f;
    for (uint t = tid; t < T; t += WG) {
        uint i = c * T + t;
        float w = has_w ? A[pc.o[1] + i] : inv_t;
        float d = A[pc.o[0] + i] - mean;
        var = fma(w * d, d, var);
    }
    var = wg_sum(sh_r, tid, var);
    if (tid == 0u) A[pc.o[3] + c] = precise::sqrt(max(var, 1e-12f));
}

// OP 6: in-place per-channel softmax over time on `scores [C, T]`. Grid `(C, 1, 1)`.
static inline void op_softmax_time(device float* A, constant Pc& pc, uint tid, uint3 gid, threadgroup float* sh_r) {
    uint T = pc.a[1];
    uint row = pc.o[0] + gid.x * T;
    float mx = NEG_INF;
    for (uint t = tid; t < T; t += WG) mx = max(mx, A[row + t]);
    mx = wg_max(sh_r, tid, mx);
    float sum = 0.0f;
    for (uint t = tid; t < T; t += WG) {
        float e = precise::exp(A[row + t] - mx);
        A[row + t] = e;
        sum += e;
    }
    sum = wg_sum(sh_r, tid, sum);
    float inv = (sum > 0.0f) ? 1.0f / sum : 0.0f;
    for (uint t = tid; t < T; t += WG) A[row + t] *= inv;
}

// OP 7: `v = (raw - glob_mean) [/ glob_std[d]]`, L2-normalized.
static inline void op_finalize(device float* A, constant Pc& pc, uint tid, threadgroup float* sh_r) {
    uint D = pc.a[0];
    bool std_norm = pc.a[1] != 0u;
    bool per_d = pc.a[2] != 0u;
    float ss = 0.0f;
    for (uint d = tid; d < D; d += WG) {
        float x = A[pc.o[0] + d] - A[pc.o[1] + d];
        if (std_norm) x /= A[pc.o[2] + (per_d ? d : 0u)];
        ss = fma(x, x, ss);
    }
    ss = wg_sum(sh_r, tid, ss);
    float inv = (ss > 0.0f) ? precise::rsqrt(ss) : 0.0f;
    for (uint d = tid; d < D; d += WG) {
        float x = A[pc.o[0] + d] - A[pc.o[1] + d];
        if (std_norm) x /= A[pc.o[2] + (per_d ? d : 0u)];
        A[pc.o[3] + d] = x * inv;
    }
}

kernel void main0(device float* A [[buffer(0)]],
                  constant Pc& pc [[buffer(30)]],
                  uint tid [[thread_index_in_threadgroup]],
                  uint3 gid [[threadgroup_position_in_grid]]) {
#if OP == 0u
    threadgroup float sh_w[BN * WSTRIDE];
    threadgroup float sh_x[BT * WSTRIDE];
    op_gemm(A, pc, tid, gid, sh_w, sh_x);
#elif OP == 1u
    op_gemm_reduce(A, pc, tid, gid);
#elif OP == 2u
    op_post(A, pc, tid, gid);
#elif OP == 3u
    threadgroup float sh_r[256];
    op_time_mean(A, pc, tid, gid, sh_r);
#elif OP == 4u
    op_se_scale(A, pc, tid, gid);
#elif OP == 5u
    threadgroup float sh_r[256];
    threadgroup float sh_c[2];
    op_stats(A, pc, tid, gid, sh_r, sh_c);
#elif OP == 6u
    threadgroup float sh_r[256];
    op_softmax_time(A, pc, tid, gid, sh_r);
#elif OP == 7u
    threadgroup float sh_r[256];
    op_finalize(A, pc, tid, sh_r);
#endif
}
