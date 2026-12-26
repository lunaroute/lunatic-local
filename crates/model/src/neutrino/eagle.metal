#include <metal_stdlib>
using namespace metal;
#define IN(T, N, I) device const T *N [[buffer(I)]]
#define OUT(T, N, I) device T *N [[buffer(I)]]
#define GRID uint t [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]]
#define PC(I) constant uint4 &p [[buffer(I)]]
#define i (group.x * 256 + t)
#define row group.y
constant uint D = 2304;
constant uint stride = 9216;
inline float inv_rms(device const float *x, uint t, threadgroup float *buf) {
    float ss = 0;
    for (uint j = t; j < D; j += 256)
        ss += x[j] * x[j];
    ss = simd_sum(ss);
    if (t % 32 == 0)
        buf[t / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float v = rsqrt(simd_sum(t % 32 < 8 ? buf[t % 32] : 0.f) / D + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return v;
}

#if defined(OP_Tap)
kernel void main0(IN(float, x, 0), OUT(float, taps, 1), PC(2), GRID) {
    taps[row * stride + p.x * D + i] = x[row * stride + i];
}
#elif defined(OP_Fuse)
kernel void main0(IN(float, taps, 0), IN(float, weights, 1), IN(float, mix, 2), OUT(float, y, 3), PC(4),
                  GRID) {
    threadgroup float scratch[8];
    float sum[9] = {};
    for (uint k = 0; k < 4; k++) {
        device const float *x = taps + row * stride + k * D;
        float scale = inv_rms(x, t, scratch);
        for (uint a = 0; a < 9; a++) {
            uint j = t + 256 * a;
            sum[a] += x[j] * scale * weights[k * D + j] * mix[group.x * stride + k * D + j];
        }
    }
    for (uint a = 0; a < 9; a++)
        y[row * stride + group.x * D + t + 256 * a] = sum[a];
}
#elif defined(OP_DraftNorm)
kernel void main0(IN(float, x, 0), IN(float, w, 1), OUT(half, y, 2), OUT(float, base, 3), IN(uint, pos, 4),
                  PC(5), GRID) {
    x += row * stride + p.x * D;
    threadgroup float scratch[8];
    float scale = inv_rms(x, t, scratch);
    for (uint j = t; j < D; j += 256) {
        float v = x[j] * scale * w[j];
        if (p.x == 3)
            base[((*pos + row) % (1024 + PROMPT_BATCH)) * D + j] = v;
        else
            y[row * stride + j] = half(v);
    }
}
#elif defined(OP_DraftInput)
kernel void main0(IN(float, emb, 0), IN(float, base, 1), IN(float, bias, 2), IN(float, gt, 3),
                  IN(float, gr, 4), IN(float, rn, 5), OUT(float, h, 6), IN(uint, step, 7), PC(8), GRID) {
    threadgroup float scratch[8];
    float scale = step[1] ? inv_rms(h, t, scratch) : 0;
    for (uint j = t; j < D; j += 256) {
        float v = step[1] ? gr[j] * h[j] * scale * rn[j]
                          : gt[j] * base[((step[0] - 1) % (1024 + PROMPT_BATCH)) * D + j];
        h[j] = emb[j] + bias[j] + v;
    }
}
#elif defined(OP_DraftKv)
// Context and speculative keys are kept apart. The query also sees the
// current proposal and earlier proposals in this chain.
kernel void main0(IN(float, k, 0), IN(float, v, 1), IN(float, nw, 2), OUT(half, kv, 3), IN(uint, step, 4),
                  IN(float, q, 5), IN(float, qw, 6), OUT(float, query, 7), PC(8), GRID) {
    uint head = group.x;
    bool is_q = head >= 8;
    uint j = (head % 8) * 128 + t;
    uint pos = step[0] + (p.y ? step[1] : row);
    device const float *src = is_q ? q + (head - 8) * 128 : k + row * stride + head * 128;
    threadgroup float shared[128];
    float a = src[t], ss = simd_sum(a * a);
    if (t % 32 == 0)
        shared[t / 32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(simd_sum(t % 32 < 4 ? shared[t % 32] : 0.f) / 128 + 1e-6f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float x = a * scale * (is_q ? qw[t] : nw[t]);
    shared[t] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float angle = float(pos) * pow(1000000.f, -float(t % 64) / 64.f);
    float z = x * cos(angle) + (t < 64 ? -1.f : 1.f) * shared[t ^ 64] * sin(angle);
    if (is_q)
        query[(head - 8) * 128 + t] = z;
    else {
        uint offset = (p.y ? step[1] : pos % p.x) * 2048;
        kv[offset + j] = half(z);
        kv[offset + j + 1024] = half(v[row * stride + j]);
    }
}
#elif defined(OP_DraftAttention)
kernel void main0(IN(float4, q, 0), IN(half4, ctx, 1), IN(half4, chain, 2), IN(uint, step, 3),
                  OUT(half4, y, 4), PC(5), GRID) {
    uint lane = t % 32, h = group.x, part = t / 32;
    uint past = min(step[0], p.x);
    float4 vec = q[h * 32 + lane] * rsqrt(128.f);
    float mx = -1e30f, sum = 0;
    float4 acc = 0;
    for (uint k = part; k <= past + step[1]; k += 4) {
        device const half4 *kv =
            k < past ? ctx + ((step[0] - past + k) % (p.x + PROMPT_BATCH)) * 512 : chain + (k - past) * 512;
        kv += h / 3 * 32 + lane;
        float score = simd_sum(dot(vec, float4(kv[0])));
        float m = max(mx, score);
        float a = exp(mx - m), b = exp(score - m);
        sum = sum * a + b;
        acc = acc * a + b * float4(kv[256]);
        mx = m;
    }
    threadgroup float4 partial[128];
    threadgroup float2 stats[4];
    partial[t] = acc;
    if (!lane)
        stats[part] = float2(sum, mx);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!part) {
        mx = max(max(stats[0].y, stats[1].y), max(stats[2].y, stats[3].y));
        sum = 0;
        acc = 0;
        for (uint k = 0; k < 4; k++) {
            float a = exp(stats[k].y - mx);
            sum += stats[k].x * a;
            acc += partial[k * 32 + lane] * a;
        }
        y[h * 32 + lane] = half4(acc / sum);
    }
}
#elif defined(OP_DraftAdd)
kernel void main0(IN(float, v, 0), OUT(float, h, 1), PC(2), GRID) { h[i] += v[i]; }
#elif defined(OP_DraftSilu)
kernel void main0(IN(float, x, 0), IN(float, u, 1), OUT(half, y, 2), PC(3), GRID) {
    y[i] = half(x[i] * u[i] / (1 + exp(-x[i])));
}
#elif defined(OP_DraftPick)
kernel void main0(IN(float, x, 0), IN(uint, ids, 1), OUT(uint2, y, 2), PC(3), GRID) {
    float score = i < 32826 ? x[i] : -INFINITY;
    float best = simd_max(score);
    uint tok = simd_min(i < 32826 && score == best ? ids[i] : 0xffffffffu);
    if (t % 32 == 0)
        y[i / 32] = uint2(as_type<uint>(best), tok);
}
#elif defined(OP_Restore)
kernel void main0(OUT(float4, h, 0), IN(uint, step, 1), PC(2), GRID) {
    h[i] = h[i + step[0] * (48 * 6656 * 3 / 4)];
}
#endif
