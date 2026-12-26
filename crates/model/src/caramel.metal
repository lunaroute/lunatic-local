// Native Apple Silicon Metal compute shaders for Caramel-2 (see the design spec).
// Single `main0` entry point selected by `#define OP <id>` (compatible with `vk::Gpu::native_pipe`).
// Weights are BF16 `[N][K]` row-major, read zero-copy from the safetensors mmap and widened to
// FP32 by a bit shift; activations and outputs are FP32.

#include <metal_stdlib>
using namespace metal;

struct Params {
    uint n0;  // K / hidden / rows
    uint n1;  // N / cols
    uint n2;  // M (rows of x)
    uint n3;  // flags (bit0: has bias)
    uint n4;  // x row stride
    uint n5;  // out row stride
    float f0; // eps / guidance weight / scale
    float f1; // dt
};

constant constexpr uint NT = 64;   // output rows per threadgroup (linear)
constant constexpr uint KCH = 64;  // K chunk (linear)
constant constexpr uint MT = 88;   // max M per linear dispatch (4 takes x 22 rows)
constant constexpr uint HD = 128;

inline float bf(uint v) { return as_type<float>(v << 16); }

inline float silu(float x) { return x / (1.0f + exp(-x)); }

// =========================================================================
// OP 0: out[M][N] = x[M][K] . W[N][K]^T (+ bias[N])   tg=256, grid.x = ceil(N/64)
// bufs: [x(f32), w(bf16 bytes), bias(f32), out(f32)], push: n0=K n1=N n2=M n3=has_bias n4=x_stride
// M <= 4: four threads per output row split K; otherwise four threads per row split M.
// =========================================================================
#if OP == 0
kernel void main0(device const float *x [[buffer(0)]], device const uchar *w [[buffer(1)]],
                  device const float *bias [[buffer(2)]], device float *out [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
                  uint3 tg [[threadgroup_position_in_grid]]) {
    threadgroup half xs[MT][KCH];
    threadgroup ushort ws[NT][KCH];
    const uint K = p.n0, N = p.n1, M = p.n2, nl = t / 4, sub = t % 4, n0 = tg.x * NT;
    if (M == 1) {
        // One simdgroup per output row: lane `l` sums K elements l, l+32, ... then simd_sum.
        const uint r = tg.x * 8 + (t >> 5), lane = t & 31, r0 = tg.x * 8;
        float acc = 0.0f;
        for (uint c = 0; c < K; c += KCH) {
            const uint kc = min(KCH, K - c);
            for (uint i = t; i < 8 * KCH; i += 256) ws[i / KCH][i % KCH] = *reinterpret_cast<device const ushort *>(w + (((size_t)(r0 + i / KCH)) * K + c + i % KCH) * 2);
            for (uint i = t; i < KCH; i += 256) xs[0][i] = half(x[c + i]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const threadgroup const ushort *wr = ws[t >> 5];
            for (uint k = lane; k < kc; k += 32) acc += bf(wr[k]) * float(xs[0][k]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        acc = simd_sum(acc);
        if (lane == 0 && r < N) out[r] = acc + ((p.n3 & 1u) ? bias[r] : 0.0f);
        return;
    }
    float acc[(MT + 3) / 4];
    for (uint m = sub; m < M; m += 4) acc[(m - sub) / 4] = ((p.n3 & 1u) && n0 + nl < N) ? bias[n0 + nl] : 0.0f;
    for (uint c = 0; c < K; c += KCH) {
        const uint kc = min(KCH, K - c);
        for (uint i = t; i < NT * KCH; i += 256) ws[i / KCH][i % KCH] = *reinterpret_cast<device const ushort *>(w + (((size_t)(n0 + i / KCH)) * K + c + i % KCH) * 2);
        for (uint i = t; i < M * KCH; i += 256) xs[i / KCH][i % KCH] = (i % KCH < kc) ? half(x[(size_t)(i / KCH) * p.n4 + c + i % KCH]) : 0.0h;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint m = sub; m < M; m += 4) {
            float a = 0.0f;
            const threadgroup const half *xr = xs[m];
            const threadgroup const ushort *wr = ws[nl];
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
// OP 1: RMSNorm rows in place: x[M][H] <- x * rsqrt(mean(x^2)+eps) * weight[H](bf16)
// grid = M, tg = 256 (8 simdgroups over H)
// =========================================================================
#elif OP == 1
kernel void main0(device float *x [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint t [[thread_index_in_threadgroup]],
                  uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n0;
    device float *row = x + (size_t)g * H;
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
// OP 2: GPT-NeoX rotate-half RoPE on q[M][2048] and k[M][256] in place.
// bufs: [q, k, cos(f32 [cache][128]), sin, positions(u32 [M])], push: n0=M
// grid = M * 18 (16 q heads, 2 k heads; 128 threads each handle one of the 64 pairs)
// =========================================================================
#elif OP == 2
kernel void main0(device float *q [[buffer(0)]], device float *k [[buffer(1)]],
                  device const float *c [[buffer(2)]], device const float *s [[buffer(3)]],
                  device const uint *pos [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 18, h = g % 18;
    if (t >= HD / 2) return;
    const uint row = pos[m];
    device float *v = (h < 16) ? q + (size_t)m * 2048 + h * HD : k + (size_t)m * 256 + (h - 16) * HD;
    const uint i = t;
    const float a = v[i], b = v[i + HD / 2];
    const float cs = c[(size_t)row * HD + i], sn = s[(size_t)row * HD + i];
    v[i] = a * cs - b * sn;
    v[i + HD / 2] = b * cs + a * sn;
}

// =========================================================================
// OP 3: write k,v rows [M][256] into caches at slots[M]  (grid = M, tg = 256)
// =========================================================================
#elif OP == 3
kernel void main0(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                  device float *kc [[buffer(2)]], device float *vc [[buffer(3)]],
                  device const uint *slots [[buffer(4)]], uint g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    const size_t dst = (size_t)slots[g] * 256;
    kc[dst + t] = k[(size_t)g * 256 + t];
    vc[dst + t] = v[(size_t)g * 256 + t];
}

// =========================================================================
// OP 4: causal attention over a cache. q[M][2048] (16 heads x 128); row i writes nothing and
// attends keys j <= slots[i]. bufs: [q, kc, vc, slots, out[M][2048]], push: n0=M
// grid = M * 16 (one simdgroup per head), tg = 32
// =========================================================================
#elif OP == 4
kernel void main0(device const float *q [[buffer(0)]], device const float *kc [[buffer(1)]],
                  device const float *vc [[buffer(2)]], device const uint *slots [[buffer(3)]],
                  device float *out [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint lane [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint m = g / 16, h = g % 16, kh = h / 8;
    device const float *qr = q + (size_t)m * 2048 + h * HD;
    const uint n = slots[m] + 1;
    const float scale = 1.0f / sqrt(128.0f);
    // Lanes split the keys; each lane computes the full 128-dim dot product for its keys.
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
        const float e = exp((d - 0.0f) * scale - mx);
        total += e;
        device const float *vr = vc + (size_t)j * 256 + kh * HD;
        for (uint i = 0; i < HD; i++) acc[i] += e * vr[i];
    }
    // Each lane holds the value sum over its keys; reduce across the 32 lanes.
    float inv = 1.0f / simd_sum(total);
    device float *o = out + (size_t)m * 2048 + h * HD;
    for (uint i = 0; i < HD; i++) o[i] = simd_sum(acc[i]) * inv;
}

// =========================================================================
// OP 5: SwiGLU out[M][I] = silu(gate) * up      (grid = ceil(M*I/256), tg = 256)
// =========================================================================
#elif OP == 5
kernel void main0(device const float *g [[buffer(0)]], device const float *u [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) out[c.x] = silu(g[c.x]) * u[c.x];
}

// =========================================================================
// OP 6: x[M][H] += y     (grid = ceil(M*H/256), tg = 256)
// =========================================================================
#elif OP == 6
kernel void main0(device float *x [[buffer(0)]], device const float *y [[buffer(1)]],
                  constant Params &p [[buffer(2)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0 * p.n1) x[c.x] += y[c.x];
}

// =========================================================================
// OP 7: SiLU in place over n0 elements  (grid = ceil(n0/256), tg = 256)
// =========================================================================
#elif OP == 7
kernel void main0(device float *x [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0) x[c.x] = silu(x[c.x]);
}

// =========================================================================
// OP 8: FSQ codes in place over n0 elements: bf16(round(tanh(x)*9)/9)
// =========================================================================
#elif OP == 8
kernel void main0(device float *x [[buffer(0)]], constant Params &p [[buffer(1)]], uint3 c [[thread_position_in_grid]]) {
    if (c.x < p.n0) {
        const float s = p.f0;
        float v = clamp(round(tanh(x[c.x]) * s) / s, -1.0f, 1.0f);
        const uint u = as_type<uint>(v); // round to BF16, ties to even
        x[c.x] = as_type<float>((u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u);
    }
}

// =========================================================================
// OP 9: flow update per take: x[B][256] -= dt * (neg*st + w * (pos - neg*st)),
//       st = sum(pos*neg) / (sum(neg*neg) + 1e-8)     grid = B, tg = 256
// bufs: [x, pos, neg], push: f0 = w, f1 = dt
// =========================================================================
#elif OP == 9
kernel void main0(device float *x [[buffer(0)]], device const float *pos [[buffer(1)]],
                  device const float *neg [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    device float *xr = x + (size_t)g * 256;
    device const float *pr = pos + (size_t)g * 256;
    device const float *nr = neg + (size_t)g * 256;
    float pn = 0.0f, nn = 0.0f;
    for (uint i = t; i < 256; i += 256) { pn += pr[i] * nr[i]; nn += nr[i] * nr[i]; }
    threadgroup float red[512];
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
// OP 10: build the flow estimator input rows dst[R][11][H], R = 2B (positive, negative).
// row r: [mu(2) | t(1) | cond(4) | xp(4)]: mu from mu[B][2][H] (zeros for r >= B),
// t from t_emb[H], cond/xp from cond[B][4][H], xp[B][4][H]. grid = R*11, tg = 256
// bufs: [dst, mu, t_emb, cond, xp], push: n0 = B, n1 = H
// =========================================================================
#elif OP == 10
kernel void main0(device float *dst [[buffer(0)]], device const float *mu [[buffer(1)]],
                  device const float *t_emb [[buffer(2)]], device const float *cond [[buffer(3)]],
                  device const float *xp [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    const uint H = p.n1, r = g / 11, tok = g % 11, b = (r < p.n0) ? r : r - p.n0; // negative branch rows follow
    device float *d = dst + (size_t)g * H;
    for (uint i = t; i < H; i += 256) {
        float v = 0.0f;
        if (tok < 2) v = (r < p.n0) ? mu[((size_t)b * 2 + tok) * H + i] : 0.0f;
        else if (tok == 2) v = t_emb[i];
        else if (tok < 7) v = cond[((size_t)b * 4 + tok - 3) * H + i];
        else v = xp[((size_t)b * 4 + tok - 7) * H + i];
        d[i] = v;
    }
}

// =========================================================================
// OP 11: dst = [a (n0 rows) | b (n1 rows)] of H = n2 floats   grid = n0+n1, tg = 256
// =========================================================================
#elif OP == 11
kernel void main0(device const float *a [[buffer(0)]], device const float *b [[buffer(1)]],
                  device float *dst [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    device const float *src = (g < p.n0) ? a + (size_t)g * p.n2 : b + (size_t)(g - p.n0) * p.n2;
    device float *d = dst + (size_t)g * p.n2;
    for (uint i = t; i < p.n2; i += 256) d[i] = src[i];
}

// =========================================================================
// OP 12: embedding gather: out[M][H] = embed[ids[m]] (bf16)   grid = M, tg = 256
// =========================================================================
#elif OP == 12
kernel void main0(device const uchar *embed [[buffer(0)]], device const uint *ids [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {
    device const uchar *row = embed + (size_t)ids[g] * p.n0 * 2;
    device float *o = out + (size_t)g * p.n0;
    for (uint i = t; i < p.n0; i += 256) o[i] = bf(*reinterpret_cast<device const ushort *>(row + (size_t)i * 2));
}
#endif
