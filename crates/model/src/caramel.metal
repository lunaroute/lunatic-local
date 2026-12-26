// Native Apple Silicon Metal compute shaders for Caramel-2 (see the design spec).
// Single `main0` entry point selected by `#define OP <id>` (compatible with `vk::Gpu::native_pipe`).
// Weights are BF16 `[N][K]` row-major, read zero-copy from the safetensors mmap and widened to
// FP32 by a bit shift; activations live in one FP32 "arena" buffer addressed by push-constant
// offsets, integer data (ids, slots) in a second buffer. Every op is compiled once per weight
// tensor (or once for weightless ops).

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
// bias at A[o2]. bufs: [A(f32 arena), W(bf16), A again as the bias binding],
// push: n0=K n1=N n2=M n3=has_bias n4=x_stride n5=out_stride o0=x o1=out o2=bias
// tg=256; grid = ceil(N/8) when M == 1, else ceil(N/64)
// =========================================================================
#if OP == 0
kernel void main0(device float *A [[buffer(0)]], device const uchar *w [[buffer(1)]],
                  device const float *bias [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half xs[MT][KCH];
    threadgroup ushort ws[NT][KCH];
    device const float *x = A + p.o0;
    device float *out = A + p.o1;
    const uint K = p.n0, N = p.n1, M = p.n2, nl = t / 4, sub = t % 4;
    if (M == 1) {
        // One simdgroup per output row: lane sums K elements l, l+32, ..., then simd_sum.
        const uint r = tg.x * 8 + (t >> 5), lane = t & 31, r0 = tg.x * 8;
        float acc = 0.0f;
        for (uint c = 0; c < K; c += KCH) {
            const uint kc = min(KCH, K - c);
            for (uint i = t; i < 8 * KCH; i += 256) ws[i / KCH][i % KCH] = *reinterpret_cast<device const ushort *>(w + (((size_t)(r0 + i / KCH)) * K + c + i % KCH) * 2);
            for (uint i = t; i < KCH; i += 256) xs[0][i] = half(x[c + i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const ushort *wr = ws[t >> 5];
            for (uint k = lane; k < kc; k += 32) acc += bf(wr[k]) * float(xs[0][k]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc = simd_sum(acc);
        if (lane == 0 && r < N) out[r] = acc + ((p.n3 & 1u) ? bias[p.o2 + r] : 0.0f);
        return;
    }
    const uint n0 = tg.x * NT;
    float acc[(MT + 3) / 4];
    for (uint m = sub; m < M; m += 4) acc[(m - sub) / 4] = ((p.n3 & 1u) && n0 + nl < N) ? bias[p.o2 + n0 + nl] : 0.0f;
    for (uint c = 0; c < K; c += KCH) {
        const uint kc = min(KCH, K - c);
        for (uint i = t; i < NT * KCH; i += 256) ws[i / KCH][i % KCH] = *reinterpret_cast<device const ushort *>(w + (((size_t)(n0 + i / KCH)) * K + c + i % KCH) * 2);
        for (uint i = t; i < M * KCH; i += 256) xs[i / KCH][i % KCH] = (i % KCH < kc) ? half(x[(size_t)(i / KCH) * p.n4 + c + i % KCH]) : 0.0h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = sub; m < M; m += 4) {
            float a = 0.0f;
            threadgroup const half *xr = xs[m];
            threadgroup const ushort *wr = ws[nl];
            for (uint k = 0; k < kc; k++) a += bf(wr[k]) * float(xr[k]);
            acc[(m - sub) / 4] += a;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (n0 + nl < N) {
        for (uint m = sub; m < M; m += 4) out[(size_t)m * p.n5 + n0 + nl] = acc[(m - sub) / 4];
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
// OP 3: write k,v rows [M][256] at A[o0], A[o1] into caches at A[o2], A[o3] at slots U[o4 + m]
// grid = M, tg = 256
// =========================================================================
#elif OP == 3
kernel void main0(device float *A [[buffer(0)]], device const uint *U [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint g [[threadgroup_position_in_grid]],
                  uint t [[thread_index_in_threadgroup]]) {
    const size_t dst = (size_t)U[p.o4 + g] * 256;
    A[p.o2 + dst + t] = A[p.o0 + (size_t)g * 256 + t];
    A[p.o3 + dst + t] = A[p.o1 + (size_t)g * 256 + t];
}

// =========================================================================
// OP 4: causal attention over a cache. q[M][2048] at A[o0]; row i attends keys j <= U[o4 + i]
// in kc at A[o1] / vc at A[o2] ([slots][256]); out[M][2048] at A[o3]. push: n0=M
// grid = M * 16 (one simdgroup per head), tg = 32
// =========================================================================
#elif OP == 4
kernel void main0(device float *A [[buffer(0)]], device const uint *U [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint lane [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 16, h = g % 16, kh = h / 8;
    device const float *qr = A + p.o0 + (size_t)m * 2048 + h * HD;
    device const float *kc = A + p.o1, *vc = A + p.o2;
    const uint n = U[p.o4 + m] + 1;
    const float scale = 1.0f / sqrt(128.0f);
    // Lanes split the keys; each lane computes the full 128-dim dot for its keys.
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
    // Each lane holds the value sum over its keys; reduce across the 32 lanes.
    const float inv = 1.0f / simd_sum(total);
    device float *o = A + p.o3 + (size_t)m * 2048 + h * HD;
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
// OP 9: flow update per take: x[B][256] at A[o0] -= f1 * (neg*st + f0 * (pos - neg*st)),
//       pos at A[o1], neg at A[o2], st = sum(pos*neg)/(sum(neg*neg)+1e-8) per take. grid = B
// =========================================================================
#elif OP == 9
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    threadgroup float red[512];
    device float *xr = A + p.o0 + (size_t)g * 256;
    device const float *pr = A + p.o1 + (size_t)g * 256, *nr = A + p.o2 + (size_t)g * 256;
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
    const float st = red[0], w = p.f0, dt = p.f1;
    for (uint i = t; i < 256; i += 256) {
        const float base = nr[i] * st;
        xr[i] -= dt * (base + w * (pr[i] - base));
    }
}

// =========================================================================
// OP 10: build flow input rows dst[R][11][H] at A[o0], R = 2B: [mu(2) | t(1) | cond(4) | xp(4)];
//       mu[B][2][H] at A[o1] (zeros for the negative rows), t_emb[H] at A[o2],
//       cond[B][4][H] at A[o3], xp[B][4][H] at A[o4]. push: n0=B n1=H. grid = R*11
// =========================================================================
#elif OP == 10
kernel void main0(device float *A [[buffer(0)]], constant Params &p [[buffer(1)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n1, r = g / 11, tok = g % 11, b = (r < p.n0) ? r : r - p.n0;
    device float *d = A + p.o0 + (size_t)g * H;
    for (uint i = t; i < H; i += 256) {
        float v = 0.0f;
        if (tok < 2) { if (r < p.n0) v = A[p.o1 + ((size_t)b * 2 + tok) * H + i]; }
        else if (tok == 2) v = A[p.o2 + i];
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
