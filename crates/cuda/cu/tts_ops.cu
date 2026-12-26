// Native zero-cuBLAS CUDA kernels for Qwen3-TTS-12Hz (`0.6B`/`1.7B`, Base + CustomVoice) speech
// engines on `sm_86` Ampere + `sm_120a`/`sm_121a` Blackwell.
//
// Precision mirrors the Apple Silicon Metal engine (`qwen3_tts.metal`): FP16 matrix weights
// (F16 or Q8_0 quantized), FP32 activations/residual stream, FP32 RMSNorm/LayerNorm, FP32 KV
// accumulation with FP16 KV caches, exact erf GELU, SnakeBeta, causal conv1d + overlap-add
// transpose conv1d streaming vocoder.
//
// All kernels take a single generic `TtsOpArgs` struct (8 pointers, 8 u32, 4 f32) so the host
// can reuse one argument struct for every launch.

#include "common.cuh"

struct TtsOpArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6, b7;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    float f0, f1, f2, f3;
};
static_assert(sizeof(TtsOpArgs) == 112, "TtsOpArgs layout");

LF_DEV float tts_silu(float x) { return x / (1.0f + expf(-x)); }

// Exact erf-based GELU (Abramowitz & Stegun 7.1.26, < 1.5e-7 max error vs mlx.nn.gelu).
LF_DEV float tts_gelu_exact(float x) {
    float z = x * 0.7071067811865475f;
    float sgn = (z < 0.0f) ? -1.0f : 1.0f;
    float az = fabsf(z);
    float t = 1.0f / (1.0f + 0.3275911f * az);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * expf(-az * az);
    return 0.5f * x * (1.0f + sgn * y);
}

LF_DEV float tts_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Block-wide sum reduction broadcast to every thread; `sh` must hold at least 9 floats
// (slots 0..8 partials, slot 8 the final total; blockDim.x <= 256).
LF_DEV float tts_block_sum(float v, float* sh) {
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    v = tts_warp_sum(v);
    if (lane == 0) sh[wid] = v;
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float t = (tid < nw) ? sh[tid] : 0.0f;
        t = tts_warp_sum(t);
        if (lane == 0) sh[8] = t;
    }
    __syncthreads();
    return sh[8];
}

// =========================================================================
// tts_gemv_f16: y[row] = sum_k x[k] * W(row, k) + bias[row]
// b0=x(f32 [K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [out_dim])
// a0=K, a1=out_dim; grid=[out_dim], block=256
// =========================================================================
LF_KERNEL(tts_gemv_f16, TtsOpArgs) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int K = (int)a.a0;
    const float* x = (const float*)a.b0;
    const __half* w = (const __half*)a.b1;
    const float* bias = (const float*)a.b2;
    float* out = (float*)a.b3;
    __shared__ float sh[9];
    const __half* wr = w + (size_t)row * K;
    float acc = 0.0f;
    int K8 = ((K & 7) == 0) ? K : 0;
    for (int k = tid * 8; k < K8; k += (int)blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(wr + k);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h[j]);
            acc += wf.x * x[k + 2 * j] + wf.y * x[k + 2 * j + 1];
        }
    }
    for (int k = K8 + tid; k < K; k += (int)blockDim.x) acc += __half2float(wr[k]) * x[k];
    float total = tts_block_sum(acc, sh);
    if (tid == 0) out[row] = total + (bias ? bias[row] : 0.0f);
}

// =========================================================================
// tts_gemm_f16: Y[t,row] = sum_k X[t,k] * W(row,k) + bias[row]
// b0=x(f32 [m, K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [m, out_dim])
// a0=K, a1=out_dim, a2=m_rows; grid=[out_dim, m], block=256
// =========================================================================
LF_KERNEL(tts_gemm_f16, TtsOpArgs) {
    int row = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int K = (int)a.a0;
    const float* x = (const float*)a.b0 + (size_t)t * K;
    const __half* w = (const __half*)a.b1;
    const float* bias = (const float*)a.b2;
    float* out = (float*)a.b3;
    __shared__ float sh[9];
    const __half* wr = w + (size_t)row * K;
    float acc = 0.0f;
    int K8 = ((K & 7) == 0) ? K : 0;
    for (int k = tid * 8; k < K8; k += (int)blockDim.x * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(wr + k);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h[j]);
            acc += wf.x * x[k + 2 * j] + wf.y * x[k + 2 * j + 1];
        }
    }
    for (int k = K8 + tid; k < K; k += (int)blockDim.x) acc += __half2float(wr[k]) * x[k];
    float total = tts_block_sum(acc, sh);
    if (tid == 0) out[(size_t)t * (int)a.a1 + row] = total + (bias ? bias[row] : 0.0f);
}

// =========================================================================
// tts_gemv_q8_0: y[row] = sum_k x[k] * W_q8(row, k) + bias[row]
// codes int8 [out_dim, K (mult of 32)], scales f16 [out_dim, K/32]
// b0=x(f32), b1=codes(i8), b2=scales(f16), b3=bias(f32 or 0), b4=out(f32)
// a0=K, a1=out_dim; grid=[out_dim], block=256
// =========================================================================
LF_KERNEL(tts_gemv_q8_0, TtsOpArgs) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int K = (int)a.a0;
    int nb = K >> 5;
    const float* x = (const float*)a.b0;
    const int8_t* codes = (const int8_t*)a.b1;
    const __half* scales = (const __half*)a.b2;
    const float* bias = (const float*)a.b3;
    float* out = (float*)a.b4;
    __shared__ float sh[9];
    const int8_t* cr = codes + (size_t)row * K;
    const __half* sr = scales + (size_t)row * nb;
    int sub = tid & 7;
    int blk0 = tid >> 3;
    int nblk = (int)blockDim.x >> 3;
    float acc = 0.0f;
    for (int b = blk0; b < nb; b += nblk) {
        int base = b * 32 + sub * 4;
        float d = (float)cr[base + 0] * x[base + 0] + (float)cr[base + 1] * x[base + 1]
                + (float)cr[base + 2] * x[base + 2] + (float)cr[base + 3] * x[base + 3];
        acc += d * __half2float(sr[b]);
    }
    float total = tts_block_sum(acc, sh);
    if (tid == 0) out[row] = total + (bias ? bias[row] : 0.0f);
}

// =========================================================================
// tts_gemm_q8_0: Y[t,row] = sum_k X[t,k] * W_q8(row,k) + bias[row]
// b0=x(f32 [m, K]), b1=codes(i8), b2=scales(f16), b3=bias(f32 or 0), b4=out(f32)
// a0=K, a1=out_dim, a2=m_rows; grid=[out_dim, m], block=256
// =========================================================================
LF_KERNEL(tts_gemm_q8_0, TtsOpArgs) {
    int row = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int K = (int)a.a0;
    int nb = K >> 5;
    const float* x = (const float*)a.b0 + (size_t)t * K;
    const int8_t* codes = (const int8_t*)a.b1;
    const __half* scales = (const __half*)a.b2;
    const float* bias = (const float*)a.b3;
    float* out = (float*)a.b4;
    __shared__ float sh[9];
    const int8_t* cr = codes + (size_t)row * K;
    const __half* sr = scales + (size_t)row * nb;
    int sub = tid & 7;
    int blk0 = tid >> 3;
    int nblk = (int)blockDim.x >> 3;
    float acc = 0.0f;
    for (int b = blk0; b < nb; b += nblk) {
        int base = b * 32 + sub * 4;
        float d = (float)cr[base + 0] * x[base + 0] + (float)cr[base + 1] * x[base + 1]
                + (float)cr[base + 2] * x[base + 2] + (float)cr[base + 3] * x[base + 3];
        acc += d * __half2float(sr[b]);
    }
    float total = tts_block_sum(acc, sh);
    if (tid == 0) out[(size_t)t * (int)a.a1 + row] = total + (bias ? bias[row] : 0.0f);
}

// =========================================================================
// tts_rmsnorm: out[row] = rmsnorm(x[row], w, eps)
// b0=x(f32), b1=w(f32), b2=out(f32); a0=dim, a1=rows; f0=eps
// grid=[rows], block=128
// =========================================================================
LF_KERNEL(tts_rmsnorm, TtsOpArgs) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nb = (int)blockDim.x;
    int D = (int)a.a0;
    const float* xr = (const float*)a.b0 + (size_t)row * D;
    const float* w = (const float*)a.b1;
    float* orow = (float*)a.b2 + (size_t)row * D;
    __shared__ float sh[9];
    float ss = 0.0f;
    if ((D & 3) == 0 && ((size_t)row * D & 3) == 0) {
        int D4 = D >> 2;
        for (int i = tid; i < D4; i += nb) {
            float4 v = *reinterpret_cast<const float4*>(xr + 4 * i);
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float total = tts_block_sum(ss, sh);
        float inv = rsqrtf(total / (float)D + a.f0);
        for (int i = tid; i < D4; i += nb) {
            int k = 4 * i;
            float4 v = *reinterpret_cast<const float4*>(xr + k);
            float4 wv = *reinterpret_cast<const float4*>(w + k);
            float4 o;
            o.x = v.x * inv * wv.x;
            o.y = v.y * inv * wv.y;
            o.z = v.z * inv * wv.z;
            o.w = v.w * inv * wv.w;
            *reinterpret_cast<float4*>(orow + k) = o;
        }
        return;
    }
    for (int i = tid; i < D; i += nb) {
        float v = xr[i];
        ss += v * v;
    }
    float total = tts_block_sum(ss, sh);
    float inv = rsqrtf(total / (float)D + a.f0);
    for (int i = tid; i < D; i += nb) orow[i] = xr[i] * inv * w[i];
}

// =========================================================================
// tts_add_rmsnorm: x += add; out = rmsnorm(x, w)
// b0=x(f32 in/out), b1=add(f32), b2=w(f32), b3=out(f32); a0=dim, a1=rows; f0=eps
// grid=[rows], block=128
// =========================================================================
LF_KERNEL(tts_add_rmsnorm, TtsOpArgs) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int nb = (int)blockDim.x;
    int D = (int)a.a0;
    float* xr = (float*)a.b0 + (size_t)row * D;
    const float* ar = (const float*)a.b1 + (size_t)row * D;
    const float* w = (const float*)a.b2;
    float* orow = (float*)a.b3 + (size_t)row * D;
    __shared__ float sh[9];
    float ss = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        for (int i = tid; i < D4; i += nb) {
            int k = 4 * i;
            float4 xv = *reinterpret_cast<const float4*>(xr + k);
            float4 av = *reinterpret_cast<const float4*>(ar + k);
            float4 v;
            v.x = xv.x + av.x;
            v.y = xv.y + av.y;
            v.z = xv.z + av.z;
            v.w = xv.w + av.w;
            *reinterpret_cast<float4*>(xr + k) = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float total = tts_block_sum(ss, sh);
        float inv = rsqrtf(total / (float)D + a.f0);
        for (int i = tid; i < D4; i += nb) {
            int k = 4 * i;
            float4 v = *reinterpret_cast<const float4*>(xr + k);
            float4 wv = *reinterpret_cast<const float4*>(w + k);
            float4 o;
            o.x = v.x * inv * wv.x;
            o.y = v.y * inv * wv.y;
            o.z = v.z * inv * wv.z;
            o.w = v.w * inv * wv.w;
            *reinterpret_cast<float4*>(orow + k) = o;
        }
        return;
    }
    for (int i = tid; i < D; i += nb) {
        float v = xr[i] + ar[i];
        xr[i] = v;
        ss += v * v;
    }
    float total = tts_block_sum(ss, sh);
    float inv = rsqrtf(total / (float)D + a.f0);
    for (int i = tid; i < D; i += nb) orow[i] = xr[i] * inv * w[i];
}

// Two-value block sum reduction broadcast to every thread (sh2[0], sh2[1] hold 9 floats each).
LF_DEV void tts_block_sum2(float va, float vb, float* sha, float* shb, float& oa, float& ob) {
    int tid = threadIdx.x;
    int lane = tid & 31, wid = tid >> 5;
    va = tts_warp_sum(va);
    vb = tts_warp_sum(vb);
    if (lane == 0) {
        sha[wid] = va;
        shb[wid] = vb;
    }
    __syncthreads();
    int nw = (blockDim.x + 31) >> 5;
    if (wid == 0) {
        float ta = (tid < nw) ? sha[tid] : 0.0f;
        float tb = (tid < nw) ? shb[tid] : 0.0f;
        ta = tts_warp_sum(ta);
        tb = tts_warp_sum(tb);
        if (lane == 0) {
            sha[8] = ta;
            shb[8] = tb;
        }
    }
    __syncthreads();
    oa = sha[8];
    ob = shb[8];
}

// =========================================================================
// tts_qkv_rope: per-head QK-RMSNorm (optional) + split-half RoPE + KV cache write
// b0=qkv(f32 [seq, q_dim + 2*kv_dim]), b1=q_out(f32 [seq, n_q*hd]),
// b2=q_norm(f32 [hd] or 0), b3=k_norm(f32 [hd] or 0),
// b4=k_cache(f16 [max_pos, kv_dim]), b5=v_cache(f16 [max_pos, kv_dim])
// a0=n_q, a1=n_kv, a2=hd, a3=seq_len, a4=apply_qk_norm, a5=max_pos,
// a6=pos_base, a7=slot_base; f0=eps, f1=rope_theta
// grid=[n_q + n_kv, seq_len], block=32 (one warp per head)
// =========================================================================
LF_KERNEL(tts_qkv_rope, TtsOpArgs) {
    int t = blockIdx.x;
    int h_idx = blockIdx.y;
    int tid = threadIdx.x;
    int n_q = (int)a.a0, n_kv = (int)a.a1, hd = (int)a.a2;
    int half = hd >> 1;
    int q_dim = n_q * hd;
    int kv_dim = n_kv * hd;
    int qkv_stride = q_dim + 2 * kv_dim;
    const float* row = (const float*)a.b0 + (size_t)t * qkv_stride;
    uint32_t pos_base = a.a6, slot_base = a.a7;
    if (a.b6) {
        uint32_t dyn = *(const uint32_t*)a.b6;
        pos_base = dyn;
        slot_base = dyn;
    }
    float pos = (float)(pos_base + (uint32_t)t);
    float theta = a.f1;
    float eps = a.f0;
    __shared__ float buf[128];
    bool apply_norm = a.a4 != 0;

    if (h_idx < n_q) {
        const float* qin = row + h_idx * hd;
        float* qh = (float*)a.b1 + ((size_t)t * n_q + h_idx) * hd;
        for (int i = tid; i < hd; i += 32) buf[i] = qin[i];
        __syncwarp();
        if (apply_norm) {
            const float* qn = (const float*)a.b2;
            float ss = 0.0f;
            for (int i = tid; i < hd; i += 32) ss += buf[i] * buf[i];
            ss = tts_warp_sum(ss);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = rsqrtf(ss / (float)hd + eps);
            for (int i = tid; i < hd; i += 32) buf[i] = buf[i] * inv * qn[i];
            __syncwarp();
        }
        for (int i = tid; i < half; i += 32) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
            float ang = pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = buf[i], x1 = buf[i + half];
            qh[i] = x0 * c - x1 * s;
            qh[i + half] = x1 * c + x0 * s;
        }
    } else {
        int local_h = h_idx - n_q;
        const float* kh = row + q_dim + local_h * hd;
        const float* vh = row + q_dim + kv_dim + local_h * hd;
        int slot = (int)(slot_base + (uint32_t)t);
        if (slot >= (int)a.a5) return;
        __half* kc = (__half*)a.b4 + (size_t)slot * kv_dim + local_h * hd;
        __half* vc = (__half*)a.b5 + (size_t)slot * kv_dim + local_h * hd;
        for (int i = tid; i < hd; i += 32) {
            buf[i] = kh[i];
            vc[i] = __float2half_rn(vh[i]);
        }
        __syncwarp();
        if (apply_norm) {
            const float* kn = (const float*)a.b3;
            float ss = 0.0f;
            for (int i = tid; i < hd; i += 32) ss += buf[i] * buf[i];
            ss = tts_warp_sum(ss);
            ss = __shfl_sync(0xffffffffu, ss, 0);
            float inv = rsqrtf(ss / (float)hd + eps);
            for (int i = tid; i < hd; i += 32) buf[i] = buf[i] * inv * kn[i];
            __syncwarp();
        }
        for (int i = tid; i < half; i += 32) {
            float freq = 1.0f / powf(theta, (float)(2 * i) / (float)hd);
            float ang = pos * freq;
            float c = cosf(ang), s = sinf(ang);
            float x0 = buf[i], x1 = buf[i + half];
            kc[i] = __float2half_rn(x0 * c - x1 * s);
            kc[i + half] = __float2half_rn(x1 * c + x0 * s);
        }
    }
}

// =========================================================================
// tts_attn: causal / sliding-window GQA attention for M=1 decode (online softmax, FP32 accum)
// b0=q(f32 [seq, n_q*hd]), b1=k_cache(f16 [max_pos, kv_dim]),
// b2=v_cache(f16 [max_pos, kv_dim]), b3=out(f32 [seq, n_q*hd])
// a0=n_q, a1=n_kv, a2=hd, a3=seq_len, a4=window (0 = full causal), a5=hist_base; f0=scale
// grid=[seq_len, n_q, 1], block=256 (8 warps; each warp covers a 4-key tile per iteration).
// Lane l owns dims [4l, 4l+4) when 4l < hd: 4 halfs (uint2) per K/V row, 4 dots reduced together.
// =========================================================================
LF_KERNEL(tts_attn, TtsOpArgs) {
    int t = blockIdx.x;
    int qh = blockIdx.y;
    int n_q = (int)a.a0, n_kv = (int)a.a1, hd = (int)a.a2;
    int groups = n_q / n_kv;
    int kvh = qh / groups;
    int kv_dim = n_kv * hd;
    int hist_base = (int)a.a5;
    if (a.b4) hist_base = (int)(*(const uint32_t*)a.b4);
    int q_vi = hist_base + t;
    int k_end = q_vi + 1;
    uint32_t window = a.a4;
    int k_start = (window > 0 && k_end > (int)window) ? (k_end - (int)window) : 0;
    const float* qr = (const float*)a.b0 + ((size_t)t * n_q + qh) * hd;
    const __half* kc = (const __half*)a.b1;
    const __half* vc = (const __half*)a.b2;
    float* oh = (float*)a.b3 + ((size_t)t * n_q + qh) * hd;

    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    const int nw = (int)blockDim.x >> 5;

    int d0 = lane * 4;
    bool active = d0 < hd;
    float q4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const float4 qv = *reinterpret_cast<const float4*>(qr + d0);
        float sc = a.f0;
        q4[0] = qv.x * sc;
        q4[1] = qv.y * sc;
        q4[2] = qv.z * sc;
        q4[3] = qv.w * sc;
    }
    const __half* kbase = kc + kvh * hd;
    const __half* vbase = vc + kvh * hd;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    auto dot4 = [&](int ki) -> float {
        if (!active) return 0.0f;
        const uint2 kv = *reinterpret_cast<const uint2*>(kbase + (size_t)ki * kv_dim + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&kv);
        float2 a0 = __half22float2(hh[0]);
        float2 a1 = __half22float2(hh[1]);
        return q4[0] * a0.x + q4[1] * a0.y + q4[2] * a1.x + q4[3] * a1.y;
    };
    auto vadd = [&](int ki, float p) {
        if (!active) return;
        const uint2 vv = *reinterpret_cast<const uint2*>(vbase + (size_t)ki * kv_dim + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&vv);
        float2 a0 = __half22float2(hh[0]);
        float2 a1 = __half22float2(hh[1]);
        acc[0] += p * a0.x;
        acc[1] += p * a0.y;
        acc[2] += p * a1.x;
        acc[3] += p * a1.y;
    };

    int ki = k_start + wid * 4;
    const int step = nw * 4;
    for (; ki + 3 < k_end; ki += step) {
        float s0 = dot4(ki + 0);
        float s1 = dot4(ki + 1);
        float s2 = dot4(ki + 2);
        float s3 = dot4(ki + 3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            s3 += __shfl_xor_sync(0xffffffffu, s3, o);
        }
        float tm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        float nm = fmaxf(m, tm);
        float alpha = __expf(m - nm);
        l *= alpha;
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        float p0 = __expf(s0 - nm);
        float p1 = __expf(s1 - nm);
        float p2 = __expf(s2 - nm);
        float p3 = __expf(s3 - nm);
        l += (p0 + p1) + (p2 + p3);
        vadd(ki + 0, p0);
        vadd(ki + 1, p1);
        vadd(ki + 2, p2);
        vadd(ki + 3, p3);
        m = nm;
    }
    for (int kk = ki; kk < k_end && kk < ki + 4; ++kk) {
        float s = dot4(kk);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        float nm = fmaxf(m, s);
        float alpha = __expf(m - nm);
        l = l * alpha + __expf(s - nm);
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        vadd(kk, __expf(s - nm));
        m = nm;
    }

    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float sw[8];
    __shared__ float s_invL;
    __shared__ __align__(16) float sacc[8][128];
    if (lane == 0) {
        sm[wid] = m;
        sl[wid] = l;
    }
    if (active) {
        *reinterpret_cast<float4*>(&sacc[wid][d0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();
    if (threadIdx.x < nw) {
        float M = -INFINITY;
        for (int w = 0; w < nw; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f;
        for (int w = 0; w < nw; ++w) {
            float wt = (sl[w] > 0.0f) ? __expf(sm[w] - M) : 0.0f;
            sw[w] = wt;
            L += sl[w] * wt;
        }
        if (threadIdx.x == 0) s_invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
    }
    __syncthreads();
    if (threadIdx.x < hd) {
        int d = threadIdx.x;
        float s = 0.0f;
        for (int w = 0; w < nw; ++w) s += sacc[w][d] * sw[w];
        oh[d] = s * s_invL;
    }
}

// =========================================================================
// tts_rope_attn: fused per-head QK-RMSNorm + split-half RoPE + KV cache write + GQA attention
// b0=qkv(f32 [seq, q_dim+2*kv_dim]), b1=q_norm(f32[hd] or 0), b2=k_norm(f32[hd] or 0),
// b3=k_cache(f16 [max_pos, kv_dim]), b4=v_cache(f16 [max_pos, kv_dim]),
// b5=out(f32 [seq, q_dim]), b6=pos_dev (optional u32 -> pos_base=slot_base=*b6),
// b7=hist_dev (optional u32 -> hist_base=*b7)
// a0=n_q, a1=n_kv, a2=hd, a3=seq_len, a4=window, a5=max_pos, a6=pos_base, a7=slot_base
// f0=eps, f1=rope_theta, f2=scale
// grid=[seq_len, n_q, 1], block=256 (8 warps; 4-key tiles per warp iteration)
// =========================================================================
LF_KERNEL(tts_rope_attn, TtsOpArgs) {
    int t = blockIdx.x;
    int qh = blockIdx.y;
    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_q = (int)a.a0, n_kv = (int)a.a1, hd = (int)a.a2;
    int groups = n_q / n_kv;
    int kvh = qh / groups;
    int q_dim = n_q * hd, kv_dim = n_kv * hd, qkv_stride = q_dim + 2 * kv_dim;
    uint32_t pos_base = a.a6, slot_base = a.a7;
    if (a.b6) {
        uint32_t dyn = *(const uint32_t*)a.b6;
        pos_base = dyn;
        slot_base = dyn;
    }
    int hist_base = (int)slot_base;
    int slot = (int)(slot_base + (uint32_t)t);
    int q_vi = hist_base + t;
    int k_end = q_vi + 1;
    uint32_t window = a.a4;
    int k_start = (window > 0 && k_end > (int)window) ? (k_end - (int)window) : 0;
    const float* row = (const float*)a.b0 + (size_t)t * qkv_stride;
    const float* qn = (const float*)a.b1;
    const float* kn = (const float*)a.b2;
    const __half* kc = (const __half*)a.b3;
    const __half* vc = (const __half*)a.b4;
    float* oh = (float*)a.b5 + ((size_t)t * n_q + qh) * hd;
    bool kv_owner = (qh % groups) == 0;
    bool slot_ok = slot < (int)a.a5;
    const int nw = (int)blockDim.x >> 5;
    const int half = hd >> 1;
    int posi = (int)(pos_base + (uint32_t)t);
    const float2* tab = (const float2*)a.b7;

    __shared__ __align__(16) float s_q[128];
    __shared__ __align__(16) float s_k[128];
    __shared__ __align__(16) float s_v[128];
    __shared__ float sh2[2][9];
    __shared__ float sm[8];
    __shared__ float sl[8];
    __shared__ float sw[8];
    __shared__ float s_invL;
    __shared__ __align__(16) float sacc[8][128];

    // Prologue (warp-per-vector, no block barriers): warp 0 norms+ropes Q, warp 1 norms+ropes+stores K,
    // warp 2 stores V. Norm sums use warp shuffles; the shared write/rope exchange stays warp-local.
    if (wid < 3) {
        float vals[4] = {0.f, 0.f, 0.f, 0.f};
        bool ok[4];
        const float* src = (wid == 0) ? (row + qh * hd)
                          : (wid == 1) ? (row + q_dim + kvh * hd)
                                       : (row + q_dim + kv_dim + kvh * hd);
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = lane + 32 * j;
            ok[j] = d < hd;
            if (ok[j]) {
                float v = src[d];
                vals[j] = v;
                ss += v * v;
            }
        }
        if (wid < 2) {
            const float* nw_ = (wid == 0) ? qn : kn;
            if (nw_) {
                ss = tts_warp_sum(ss);
                ss = __shfl_sync(0xffffffffu, ss, 0);
                float inv = rsqrtf(ss / (float)hd + a.f0);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int d = lane + 32 * j;
                    if (ok[j]) vals[j] = vals[j] * inv * nw_[d];
                }
            }
        }
        if (wid == 2) {
            __half* vdst = (__half*)a.b4 + (size_t)slot * kv_dim + kvh * hd;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = lane + 32 * j;
                if (ok[j]) {
                    __half h = __float2half_rn(vals[j]);
                    s_v[d] = __half2float(h);
                    if (kv_owner && slot_ok) vdst[d] = h;
                }
            }
        } else {
            float* dst = (wid == 0) ? s_q : s_k;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d = lane + 32 * j;
                if (ok[j]) dst[d] = vals[j];
            }
            __syncwarp();
            __half* kdst = (__half*)a.b3 + (size_t)slot * kv_dim + kvh * hd;
            for (int i = lane; i < half; i += 32) {
                float c, sn;
                if (tab && posi < (int)a.a5) {
                    float2 cs = tab[(size_t)posi * (size_t)half + i];
                    c = cs.x;
                    sn = cs.y;
                } else {
                    float freq = 1.0f / powf(a.f1, (float)(2 * i) / (float)hd);
                    float ang = (float)posi * freq;
                    c = cosf(ang);
                    sn = sinf(ang);
                }
                float x0 = dst[i], x1 = dst[i + half];
                float r0 = x0 * c - x1 * sn;
                float r1 = x1 * c + x0 * sn;
                if (wid == 1) {
                    __half h0 = __float2half_rn(r0);
                    __half h1 = __float2half_rn(r1);
                    dst[i] = __half2float(h0);
                    dst[i + half] = __half2float(h1);
                    if (kv_owner && slot_ok) {
                        kdst[i] = h0;
                        kdst[i + half] = h1;
                    }
                } else {
                    dst[i] = r0;
                    dst[i + half] = r1;
                }
            }
        }
    }
    __syncthreads();

    int d0 = lane * 4;
    bool active = d0 < hd;
    float q4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        float sc = a.f2;
        q4[0] = s_q[d0] * sc;
        q4[1] = s_q[d0 + 1] * sc;
        q4[2] = s_q[d0 + 2] * sc;
        q4[3] = s_q[d0 + 3] * sc;
    }
    const __half* kbase = kc + kvh * hd;
    const __half* vbase = vc + kvh * hd;

    float m = -INFINITY;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    auto dot4 = [&](int ki) -> float {
        if (!active) return 0.0f;
        const uint2 kv = *reinterpret_cast<const uint2*>(kbase + (size_t)ki * kv_dim + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&kv);
        float2 a0 = __half22float2(hh[0]);
        float2 a1 = __half22float2(hh[1]);
        return q4[0] * a0.x + q4[1] * a0.y + q4[2] * a1.x + q4[3] * a1.y;
    };
    auto vadd = [&](int ki, float p) {
        if (!active) return;
        const uint2 vv = *reinterpret_cast<const uint2*>(vbase + (size_t)ki * kv_dim + d0);
        const __half2* hh = reinterpret_cast<const __half2*>(&vv);
        float2 a0 = __half22float2(hh[0]);
        float2 a1 = __half22float2(hh[1]);
        acc[0] += p * a0.x;
        acc[1] += p * a0.y;
        acc[2] += p * a1.x;
        acc[3] += p * a1.y;
    };

    int k_cache_end = q_vi;
    int ki = k_start + wid * 4;
    const int step = nw * 4;
    for (; ki + 3 < k_cache_end; ki += step) {
        float s0 = dot4(ki + 0);
        float s1 = dot4(ki + 1);
        float s2 = dot4(ki + 2);
        float s3 = dot4(ki + 3);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
            s2 += __shfl_xor_sync(0xffffffffu, s2, o);
            s3 += __shfl_xor_sync(0xffffffffu, s3, o);
        }
        float tm = fmaxf(fmaxf(s0, s1), fmaxf(s2, s3));
        float nm = fmaxf(m, tm);
        float alpha = __expf(m - nm);
        l *= alpha;
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        float p0 = __expf(s0 - nm);
        float p1 = __expf(s1 - nm);
        float p2 = __expf(s2 - nm);
        float p3 = __expf(s3 - nm);
        l += (p0 + p1) + (p2 + p3);
        vadd(ki + 0, p0);
        vadd(ki + 1, p1);
        vadd(ki + 2, p2);
        vadd(ki + 3, p3);
        m = nm;
    }
    for (int kk = ki; kk < k_cache_end && kk < ki + 4; ++kk) {
        float s = dot4(kk);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        float nm = fmaxf(m, s);
        float alpha = __expf(m - nm);
        float pf = __expf(s - nm);
        l = l * alpha + pf;
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        vadd(kk, pf);
        m = nm;
    }
    if (wid == 0) {
        float s = 0.0f;
        if (active) {
            s = q4[0] * s_k[d0] + q4[1] * s_k[d0 + 1] + q4[2] * s_k[d0 + 2] + q4[3] * s_k[d0 + 3];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        float nm = fmaxf(m, s);
        float alpha = __expf(m - nm);
        float pf = __expf(s - nm);
        l = l * alpha + pf;
        acc[0] *= alpha;
        acc[1] *= alpha;
        acc[2] *= alpha;
        acc[3] *= alpha;
        if (active) {
            acc[0] += pf * s_v[d0];
            acc[1] += pf * s_v[d0 + 1];
            acc[2] += pf * s_v[d0 + 2];
            acc[3] += pf * s_v[d0 + 3];
        }
        m = nm;
    }

    if (lane == 0) {
        sm[wid] = m;
        sl[wid] = l;
    }
    if (active) {
        *reinterpret_cast<float4*>(&sacc[wid][d0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    }
    __syncthreads();
    if (tid < hd) {
        float M = sm[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) M = fmaxf(M, sm[w]);
        float L = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sl[w] > 0.0f) L += sl[w] * __expf(sm[w] - M);
        }
        float invL = (L > 0.0f) ? (1.0f / L) : 0.0f;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float wt = (sl[w] > 0.0f) ? __expf(sm[w] - M) : 0.0f;
            s += sacc[w][tid] * wt;
        }
        oh[tid] = s * invL;
    }
}

// =========================================================================
// tts_gemv_f16_warp: warp-per-row F16 GEMV (8 rows per 256-thread block, no block sync)
// b0=x(f32 [K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [out_dim])
// a0=K, a1=out_dim; grid=[ceil(out_dim/8)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_f16_warp, TtsOpArgs) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 8 + wid;
    int K = (int)a.a0, out_dim = (int)a.a1;
    if (row >= out_dim) return;
    const float* x = (const float*)a.b0;
    const __half* w = (const __half*)a.b1 + (size_t)row * K;
    const float* bias = (const float*)a.b2;
    float acc = 0.0f;
    int K8 = ((K & 7) == 0) ? K : 0;
    for (int k = lane * 8; k < K8; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h[j]);
            acc += wf.x * x[k + 2 * j] + wf.y * x[k + 2 * j + 1];
        }
    }
    for (int k = K8 + lane; k < K; k += 32) acc += __half2float(w[k]) * x[k];
    acc = tts_warp_sum(acc);
    if (lane == 0) {
        float v = acc;
        if (bias) v += bias[row];
        ((float*)a.b3)[row] = v;
    }
}

// =========================================================================
// tts_gemv_f16_warp_sk: split-K=2 F16 GEMV (2 warps per row, 4 rows per 256-thread block).
// Halves the work per warp and doubles blocks on wide GPUs (128 SMs: 2 blocks/SM for
// out_dim=1024 instead of 1); same sum with a shared-memory combine.
// b0=x(f32 [K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [out_dim])
// a0=K, a1=out_dim; grid=[ceil(out_dim/4)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_f16_warp_sk, TtsOpArgs) {
    __shared__ float s_acc[8];
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int sub = wid & 1;
    int row = (int)blockIdx.x * 4 + (wid >> 1);
    int K = (int)a.a0, out_dim = (int)a.a1;
    bool valid = row < out_dim;
    float acc = 0.0f;
    if (valid) {
        const float* x = (const float*)a.b0;
        const __half* w = (const __half*)a.b1 + (size_t)row * K;
        int K8 = ((K & 7) == 0) ? K : 0;
        for (int k = sub * 256 + lane * 8; k < K8; k += 512) {
            const uint4 v = *reinterpret_cast<const uint4*>(w + k);
            const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 wf = __half22float2(h[j]);
                acc += wf.x * x[k + 2 * j] + wf.y * x[k + 2 * j + 1];
            }
        }
        for (int k = K8 + sub * 32 + lane; k < K; k += 64) acc += __half2float(w[k]) * x[k];
    }
    acc = tts_warp_sum(acc);
    if (lane == 0) s_acc[wid] = acc;
    __syncthreads();
    if (valid && lane == 0 && sub == 0) {
        float v = s_acc[wid] + s_acc[wid + 1];
        if (a.b2 != 0ull) v += ((const float*)a.b2)[row];
        ((float*)a.b3)[row] = v;
    }
}

// =========================================================================
// tts_gemv_q8_0_warp2: 2-token Q8_0 GEMV (warp-per-row, weights read once)
// b0=x(f32 [2, K]), b1=codes(i8 [out_dim, K]), b2=scales(f16 [out_dim, K/32]),
// b3=bias(f32 or 0), b4=out(f32 [2, out_dim]); a0=K, a1=out_dim
// grid=[ceil(out_dim/8)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_q8_0_warp2, TtsOpArgs) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + wid;
    int K = (int)a.a0, out_dim = (int)a.a1;
    if (row >= out_dim) return;
    int nb = K >> 5;
    const float* x = (const float*)a.b0;
    const int8_t* codes = (const int8_t*)a.b1 + (size_t)row * K;
    const __half* scales = (const __half*)a.b2 + (size_t)row * nb;
    const float* bias = (const float*)a.b3;
    float acc0 = 0.0f, acc1 = 0.0f;
    int K4 = K & ~3;
    for (int idx = lane * 4; idx < K4; idx += 128) {
        int blk = idx >> 5;
        uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + idx);
        float4 xa = *reinterpret_cast<const float4*>(x + idx);
        float4 xb = *reinterpret_cast<const float4*>(x + K + idx);
        float c0 = (float)(int8_t)(cw & 0xffu);
        float c1 = (float)(int8_t)((cw >> 8) & 0xffu);
        float c2 = (float)(int8_t)((cw >> 16) & 0xffu);
        float c3 = (float)(int8_t)((cw >> 24) & 0xffu);
        float sc = __half2float(scales[blk]);
        acc0 += (c0 * xa.x + c1 * xa.y + c2 * xa.z + c3 * xa.w) * sc;
        acc1 += (c0 * xb.x + c1 * xb.y + c2 * xb.z + c3 * xb.w) * sc;
    }
    for (int i = K4 + lane; i < K; i += 32) {
        float cw = (float)codes[i] * __half2float(scales[i >> 5]);
        acc0 += cw * x[i];
        acc1 += cw * x[K + i];
    }
    acc0 = tts_warp_sum(acc0);
    acc1 = tts_warp_sum(acc1);
    if (lane == 0) {
        float b = bias ? bias[row] : 0.0f;
        ((float*)a.b4)[row] = acc0 + b;
        ((float*)a.b4)[out_dim + row] = acc1 + b;
    }
}

// =========================================================================
// tts_gemv_f16_warp2: 2-token F16 GEMV (warp-per-row, weights read once)
// b0=x(f32 [2, K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [2, out_dim])
// a0=K, a1=out_dim; grid=[ceil(out_dim/8)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_f16_warp2, TtsOpArgs) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + wid;
    int K = (int)a.a0, out_dim = (int)a.a1;
    if (row >= out_dim) return;
    const float* x = (const float*)a.b0;
    const __half* w = (const __half*)a.b1 + (size_t)row * K;
    const float* bias = (const float*)a.b2;
    float acc0 = 0.0f, acc1 = 0.0f;
    int K8 = ((K & 7) == 0) ? K : 0;
    for (int k = lane * 8; k < K8; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
        float4 xa0 = *reinterpret_cast<const float4*>(x + k);
        float4 xa1 = *reinterpret_cast<const float4*>(x + k + 4);
        float4 xb0 = *reinterpret_cast<const float4*>(x + K + k);
        float4 xb1 = *reinterpret_cast<const float4*>(x + K + k + 4);
        float2 f;
        float wv[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            f = __half22float2(h[j]);
            wv[2 * j] = f.x;
            wv[2 * j + 1] = f.y;
        }
        acc0 += wv[0] * xa0.x + wv[1] * xa0.y + wv[2] * xa0.z + wv[3] * xa0.w
              + wv[4] * xa1.x + wv[5] * xa1.y + wv[6] * xa1.z + wv[7] * xa1.w;
        acc1 += wv[0] * xb0.x + wv[1] * xb0.y + wv[2] * xb0.z + wv[3] * xb0.w
              + wv[4] * xb1.x + wv[5] * xb1.y + wv[6] * xb1.z + wv[7] * xb1.w;
    }
    for (int k = K8 + lane; k < K; k += 32) {
        float wf = __half2float(w[k]);
        acc0 += wf * x[k];
        acc1 += wf * x[K + k];
    }
    acc0 = tts_warp_sum(acc0);
    acc1 = tts_warp_sum(acc1);
    if (lane == 0) {
        float b = bias ? bias[row] : 0.0f;
        ((float*)a.b3)[row] = acc0 + b;
        ((float*)a.b3)[out_dim + row] = acc1 + b;
    }
}

// =========================================================================
// tts_gemv_down_gu_f16_warp: fused SwiGLU + F16 down_proj GEMV (M=1)
// b0=gu(f32 [2*K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [out_dim])
// a0=K(inter), a1=out_dim; grid=[ceil(out_dim/8)], block=256; K <= 6144
// =========================================================================
LF_KERNEL(tts_gemv_down_gu_f16_warp, TtsOpArgs) {
    __shared__ float s_swi[6144];
    int tid = (int)threadIdx.x;
    int K = (int)a.a0, out_dim = (int)a.a1;
    const float* gu = (const float*)a.b0;
    for (int i = tid; i < K; i += 256) {
        float g = gu[i];
        s_swi[i] = tts_silu(g) * gu[K + i];
    }
    __syncthreads();
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + wid;
    if (row >= out_dim) return;
    const __half* w = (const __half*)a.b1 + (size_t)row * K;
    const float* bias = (const float*)a.b2;
    float acc = 0.0f;
    int K8 = ((K & 7) == 0) ? K : 0;
    for (int k = lane * 8; k < K8; k += 256) {
        const uint4 v = *reinterpret_cast<const uint4*>(w + k);
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __half22float2(h[j]);
            acc += wf.x * s_swi[k + 2 * j] + wf.y * s_swi[k + 2 * j + 1];
        }
    }
    for (int k = K8 + lane; k < K; k += 32) acc += __half2float(w[k]) * s_swi[k];
    acc = tts_warp_sum(acc);
    if (lane == 0) {
        float v = acc;
        if (bias) v += bias[row];
        ((float*)a.b3)[row] = v;
    }
}

// =========================================================================
// tts_gemv_q8_0_warp: warp-per-row Q8_0 GEMV (8 rows per 256-thread block, no block sync)
// b0=x(f32 [K]), b1=codes(i8 [out_dim, K]), b2=scales(f16 [out_dim, K/32]),
// b3=bias(f32 or 0), b4=out(f32 [out_dim]); a0=K, a1=out_dim
// grid=[ceil(out_dim/8)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_q8_0_warp, TtsOpArgs) {
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + wid;
    int K = (int)a.a0, out_dim = (int)a.a1;
    if (row >= out_dim) return;
    int nb = K >> 5;
    const float* x = (const float*)a.b0;
    const int8_t* codes = (const int8_t*)a.b1 + (size_t)row * K;
    const __half* scales = (const __half*)a.b2 + (size_t)row * nb;
    const float* bias = (const float*)a.b3;
    float acc = 0.0f;
    // Coalesced: lane `l` handles 4 contiguous elements at `base + 4*l` (32 lanes = 128 contiguous
    // elements per iteration: one 4-byte code load and one 16-byte float4 x load per lane).
    int K4 = K & ~3;
    for (int idx = lane * 4; idx < K4; idx += 128) {
        int blk = idx >> 5;
        uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + idx);
        float4 xv = *reinterpret_cast<const float4*>(x + idx);
        float d = (float)(int8_t)(cw & 0xffu) * xv.x
                + (float)(int8_t)((cw >> 8) & 0xffu) * xv.y
                + (float)(int8_t)((cw >> 16) & 0xffu) * xv.z
                + (float)(int8_t)((cw >> 24) & 0xffu) * xv.w;
        acc += d * __half2float(scales[blk]);
    }
    for (int i = K4 + lane; i < K; i += 32) {
        acc += (float)codes[i] * x[i] * __half2float(scales[i >> 5]);
    }
    acc = tts_warp_sum(acc);
    if (lane == 0) {
        float v = acc;
        if (bias) v += bias[row];
        ((float*)a.b4)[row] = v;
    }
}

// =========================================================================
// tts_gemv_q8_0_warp_sk: split-K=2 Q8_0 GEMV (2 warps per row, 4 rows per 256-thread block)
// b0=x(f32 [K]), b1=codes(i8 [out_dim, K]), b2=scales(f16 [out_dim, K/32]),
// b3=bias(f32 or 0), b4=out(f32 [out_dim]); a0=K, a1=out_dim
// grid=[ceil(out_dim/4)], block=256
// =========================================================================
LF_KERNEL(tts_gemv_q8_0_warp_sk, TtsOpArgs) {
    __shared__ float s_acc[8];
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int sub = wid & 1;
    int row = (int)blockIdx.x * 4 + (wid >> 1);
    int K = (int)a.a0, out_dim = (int)a.a1;
    bool valid = row < out_dim;
    float acc = 0.0f;
    if (valid) {
        int nb = K >> 5;
        const float* x = (const float*)a.b0;
        const int8_t* codes = (const int8_t*)a.b1 + (size_t)row * K;
        const __half* scales = (const __half*)a.b2 + (size_t)row * nb;
        int K4 = K & ~3;
        for (int idx = sub * 128 + lane * 4; idx < K4; idx += 256) {
            int blk = idx >> 5;
            uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + idx);
            float4 xv = *reinterpret_cast<const float4*>(x + idx);
            float d = (float)(int8_t)(cw & 0xffu) * xv.x
                    + (float)(int8_t)((cw >> 8) & 0xffu) * xv.y
                    + (float)(int8_t)((cw >> 16) & 0xffu) * xv.z
                    + (float)(int8_t)((cw >> 24) & 0xffu) * xv.w;
            acc += d * __half2float(scales[blk]);
        }
        for (int i = K4 + sub * 32 + lane; i < K; i += 64) {
            acc += (float)codes[i] * x[i] * __half2float(scales[i >> 5]);
        }
    }
    acc = tts_warp_sum(acc);
    if (lane == 0) s_acc[wid] = acc;
    __syncthreads();
    if (valid && lane == 0 && sub == 0) {
        float v = s_acc[wid] + s_acc[wid + 1];
        if (a.b3 != 0ull) v += ((const float*)a.b3)[row];
        ((float*)a.b4)[row] = v;
    }
}

// =========================================================================
// tts_gemv_down_gu_q8_0_warp: fused SwiGLU + Q8_0 down_proj GEMV (M=1)
// b0=gu(f32 [2*K]), b1=codes(i8 [out_dim, K]), b2=scales(f16 [out_dim, K/32]),
// b3=bias(f32 or 0), b4=out(f32 [out_dim]); a0=K(inter), a1=out_dim
// grid=[ceil(out_dim/8)], block=256; K <= 6144
// =========================================================================
LF_KERNEL(tts_gemv_down_gu_q8_0_warp, TtsOpArgs) {
    __shared__ float s_swi[6144];
    int tid = (int)threadIdx.x;
    int K = (int)a.a0, out_dim = (int)a.a1;
    const float* gu = (const float*)a.b0;
    for (int i = tid; i < K; i += 256) {
        float g = gu[i];
        s_swi[i] = tts_silu(g) * gu[K + i];
    }
    __syncthreads();
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 8 + wid;
    if (row >= out_dim) return;
    int nb = K >> 5;
    const int8_t* codes = (const int8_t*)a.b1 + (size_t)row * K;
    const __half* scales = (const __half*)a.b2 + (size_t)row * nb;
    const float* bias = (const float*)a.b3;
    float acc = 0.0f;
    int K4 = K & ~3;
    for (int idx = lane * 4; idx < K4; idx += 128) {
        int blk = idx >> 5;
        uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + idx);
        float4 xv = *reinterpret_cast<const float4*>(s_swi + idx);
        float d = (float)(int8_t)(cw & 0xffu) * xv.x
                + (float)(int8_t)((cw >> 8) & 0xffu) * xv.y
                + (float)(int8_t)((cw >> 16) & 0xffu) * xv.z
                + (float)(int8_t)((cw >> 24) & 0xffu) * xv.w;
        acc += d * __half2float(scales[blk]);
    }
    for (int i = K4 + lane; i < K; i += 32) {
        acc += (float)codes[i] * s_swi[i] * __half2float(scales[i >> 5]);
    }
    acc = tts_warp_sum(acc);
    if (lane == 0) {
        float v = acc;
        if (bias) v += bias[row];
        ((float*)a.b4)[row] = v;
    }
}

// =========================================================================
// Tensor-Core (HMMA.16816.F32.F16) vocoder GEMM / causal conv.
// Activations are f32 in global memory, converted to f16 while staging in shared memory;
// weights are f16; accumulation is FP32; outputs are written as f32 (+ optional bias).
// =========================================================================
LF_DEV void tts_ldsm4_a(const uint16_t* base, int stride, int row_base, int col_base, uint32_t (&r)[4]) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void tts_ldsm4_b(const uint16_t* base, int stride, int row_base, int col_base, uint32_t (&r)[4]) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0; (void)base; (void)stride; (void)row_base; (void)col_base;
#endif
}

LF_DEV void tts_mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Stage 8 f32 values as 8 f16 (uint4) into shared; zero-fill outside [n, K) bounds.
LF_DEV void tts_stage_f32_as_f16(uint16_t* dst, const float* src, bool ok) {
    if (ok) {
        float4 a = *reinterpret_cast<const float4*>(src);
        float4 b = *reinterpret_cast<const float4*>(src + 4);
        __half2 h0 = __floats2half2_rn(a.x, a.y);
        __half2 h1 = __floats2half2_rn(a.z, a.w);
        __half2 h2 = __floats2half2_rn(b.x, b.y);
        __half2 h3 = __floats2half2_rn(b.z, b.w);
        *reinterpret_cast<uint4*>(dst) = make_uint4(
            *(const uint32_t*)&h0, *(const uint32_t*)&h1,
            *(const uint32_t*)&h2, *(const uint32_t*)&h3);
    } else {
        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}

// =========================================================================
// tts_gemm_hmma_f16: out[n, m] = bias[m] + sum_k X_f32[n, k] * W_f16[m, k]
// BM=64 (out rows) x BN=32 (tokens) x BK=64, 128 threads (4 warps), FP32 accumulate.
// b0=x(f32 [m, K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [m, out_dim])
// a0=K, a1=out_dim, a2=m_rows; grid=[ceil(out_dim/64), ceil(m/32)]
// =========================================================================
LF_KERNEL(tts_gemm_hmma_f16, TtsOpArgs) {
#if LF_ARCH >= 800
    constexpr int BM = 64, BN = 32, BK = 64, STR = 72;
    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * BN;
    int K = (int)a.a0, out_dim = (int)a.a1, n_rows = (int)a.a2;
    if (m_cta >= out_dim || n_cta >= n_rows || K <= 0) return;
    __shared__ __align__(128) uint16_t s_x[2][BN][STR];
    __shared__ __align__(128) uint16_t s_w[2][BM][STR];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid >> 1; // 0..1 -> 16 tokens each
    int wm = wid & 1;  // 0..1 -> 32 weight rows each
    int xr0 = tid >> 3;
    int xc8 = (tid & 7) << 3;
    const float* x = (const float*)a.b0;
    const uint16_t* w = (const uint16_t*)a.b1;
    const float* bias = (const float*)a.b2;

    auto stage_tile = [&](int buf, int k0) {
        // W: 4 steps x 16 rows of 8 halfs (cp.async 16B)
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int wr = s * 16 + xr0;
            int m_r = m_cta + wr;
            uint16_t* dst = &s_w[buf][wr][xc8];
            if (m_r < out_dim && (k0 + xc8) < K) {
                lf_cp_async16(dst, w + (int64_t)m_r * K + k0 + xc8);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
        // X: 2 steps x 16 rows, f32 -> f16 conversion into shared
#pragma unroll
        for (int s = 0; s < (BN / 16); ++s) {
            int xr = s * 16 + xr0;
            int n_r = n_cta + xr;
            uint16_t* dst = &s_x[buf][xr][xc8];
            bool ok = (n_r < n_rows) && ((k0 + xc8) < K);
            tts_stage_f32_as_f16(dst, ok ? (x + (int64_t)n_r * K + k0 + xc8) : x, ok);
        }
    };

    float acc[4][4] = {{0.f}};
    int n_tiles = (K + BK - 1) / BK;
    stage_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        int cur = kt & 1;
        if (kt + 1 < n_tiles) {
            stage_tile(cur ^ 1, (kt + 1) * BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[4];
            tts_ldsm4_a(&s_x[cur][0][0], STR, wn * 16, ks * 16, af);
            uint32_t bf0[4], bf1[4];
            tts_ldsm4_b(&s_w[cur][0][0], STR, wm * 32 + 0, ks * 16, bf0);
            tts_ldsm4_b(&s_w[cur][0][0], STR, wm * 32 + 16, ks * 16, bf1);
            tts_mma_f16(acc[0], af, bf0[0], bf0[1]);
            tts_mma_f16(acc[1], af, bf0[2], bf0[3]);
            tts_mma_f16(acc[2], af, bf1[0], bf1[1]);
            tts_mma_f16(acc[3], af, bf1[2], bf1[3]);
        }
        __syncthreads();
    }

    float* out = (float*)a.b3;
    int r0 = n_cta + wn * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
        float b0 = (bias && c0 < out_dim) ? bias[c0] : 0.f;
        float b1 = (bias && c0 + 1 < out_dim) ? bias[c0 + 1] : 0.f;
        if (r0 < n_rows) {
            if (c0 < out_dim) out[(size_t)r0 * out_dim + c0] = acc[mi][0] + b0;
            if (c0 + 1 < out_dim) out[(size_t)r0 * out_dim + c0 + 1] = acc[mi][1] + b1;
        }
        if (r1 < n_rows) {
            if (c0 < out_dim) out[(size_t)r1 * out_dim + c0] = acc[mi][2] + b0;
            if (c0 + 1 < out_dim) out[(size_t)r1 * out_dim + c0 + 1] = acc[mi][3] + b1;
        }
    }
#else
    (void)a;
#endif
}

// =========================================================================
// tts_conv_hmma_f16: causal conv1d via HMMA (fold ki into the K reduction)
// out[t, o] = bias[o] + sum_{ki, ic} full[t + ki*dil, ic] * w[o, ki, ic]
// b0=hist(f32 [pad, in_c]), b1=x(f32 [t_len, in_c]), b2=w(f16 [out_c, k, in_c]),
// b3=bias(f32 [out_c]), b4=out(f32 [t_len, out_c])
// a0=in_c, a1=out_c, a2=k, a3=dilation, a4=t_len, a5=pad
// grid=[ceil(out_c/64), ceil(t_len/32)], block=128
// =========================================================================
// tts_conv_t_oa_hmma_f16: Tensor-Core overlap-add causal transpose conv1d (k == 2*stride).
// out[ti*s + rem, og] = bias[og] + (ti==0 ? carry_in[rem, og] : 0)
//      + sum_k X[ti, k] * W[rem, og, k] + (ti>0 ? sum_k X[ti-1, k] * W[rem+s, og, k] : 0)
// carry_out[rem, og] = sum_k X[t_len-1, k] * W[rem+s, og, k]   (row ti == t_len)
// b0=x(f32 [t_len, in_c]), b1=w(f16 [2*stride, out_c, in_c]), b2=bias(f32 [out_c]),
// b3=carry_in(f32 [stride, out_c]), b4=out(f32 [t_len*stride, out_c]),
// b5=carry_out(f32 [stride, out_c]); a0=in_c, a1=out_c, a2=stride, a3=t_len
// grid=[ceil(out_c/64), ceil((t_len+1)/32), stride], block=128; requires in_c % 8 == 0.
// =========================================================================
LF_KERNEL(tts_conv_t_oa_hmma_f16, TtsOpArgs) {
#if LF_ARCH >= 800
    constexpr int BM = 64, BN = 32, BK = 64, STR = 72;
    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * BN;
    int rem = (int)blockIdx.z;
    int in_c = (int)a.a0, out_c = (int)a.a1, s_str = (int)a.a2, t_len = (int)a.a3;
    int total_ti = t_len + 1;
    if (m_cta >= out_c || n_cta >= total_ti || in_c <= 0) return;
    __shared__ __align__(128) uint16_t s_x[2][BN + 1][STR];
    __shared__ __align__(128) uint16_t s_w0[2][BM][STR];
    __shared__ __align__(128) uint16_t s_w1[2][BM][STR];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid >> 1;
    int wm = wid & 1;
    int xr0 = tid >> 3;
    int xc8 = (tid & 7) << 3;
    const float* x = (const float*)a.b0;
    const uint16_t* w = (const uint16_t*)a.b1;
    const float* bias = (const float*)a.b2;
    const float* carry_in = (const float*)a.b3;
    float* out = (float*)a.b4;
    float* carry_out = (float*)a.b5;

    auto stage_tile = [&](int buf, int k0) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            int wr = st * 16 + xr0;
            int m_r = m_cta + wr;
            uint16_t* d0 = &s_w0[buf][wr][xc8];
            uint16_t* d1 = &s_w1[buf][wr][xc8];
            if (m_r < out_c && (k0 + xc8) < in_c) {
                lf_cp_async16(d0, w + ((int64_t)rem * out_c + m_r) * in_c + k0 + xc8);
                lf_cp_async16(d1, w + ((int64_t)(rem + s_str) * out_c + m_r) * in_c + k0 + xc8);
            } else {
                *(uint4*)d0 = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)d1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
        // X rows r = 0..BN correspond to output time ti = n_cta + r - 1 (shifted by one).
#pragma unroll
        for (int st = 0; st < 3; ++st) {
            int xr = st * 16 + xr0;
            if (xr <= BN) {
                int ti = n_cta + xr - 1;
                uint16_t* dst = &s_x[buf][xr][xc8];
                bool ok = (ti >= 0) && (ti < t_len) && ((k0 + xc8) < in_c);
                tts_stage_f32_as_f16(dst, ok ? (x + (int64_t)ti * in_c + k0 + xc8) : x, ok);
            }
        }
    };

    float acc[4][4] = {{0.f}};
    int n_tiles = (in_c + BK - 1) / BK;
    stage_tile(0, 0);
    for (int kt = 0; kt < n_tiles; ++kt) {
        int cur = kt & 1;
        if (kt + 1 < n_tiles) {
            stage_tile(cur ^ 1, (kt + 1) * BK);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af0[4], af1[4], bf0[4], bf1[4], bg0[4], bg1[4];
            tts_ldsm4_a(&s_x[cur][0][0], STR, 1 + wn * 16, ks * 16, af0);
            tts_ldsm4_a(&s_x[cur][0][0], STR, wn * 16, ks * 16, af1);
            tts_ldsm4_b(&s_w0[cur][0][0], STR, wm * 32 + 0, ks * 16, bf0);
            tts_ldsm4_b(&s_w0[cur][0][0], STR, wm * 32 + 16, ks * 16, bf1);
            tts_ldsm4_b(&s_w1[cur][0][0], STR, wm * 32 + 0, ks * 16, bg0);
            tts_ldsm4_b(&s_w1[cur][0][0], STR, wm * 32 + 16, ks * 16, bg1);
            tts_mma_f16(acc[0], af0, bf0[0], bf0[1]);
            tts_mma_f16(acc[1], af0, bf0[2], bf0[3]);
            tts_mma_f16(acc[2], af0, bf1[0], bf1[1]);
            tts_mma_f16(acc[3], af0, bf1[2], bf1[3]);
            tts_mma_f16(acc[0], af1, bg0[0], bg0[1]);
            tts_mma_f16(acc[1], af1, bg0[2], bg0[3]);
            tts_mma_f16(acc[2], af1, bg1[0], bg1[1]);
            tts_mma_f16(acc[3], af1, bg1[2], bg1[3]);
        }
        __syncthreads();
    }

    auto store = [&](int ti, int og, float v, float bv) {
        if (ti >= total_ti || og >= out_c) return;
        if (ti < t_len) {
            float r = v + bv;
            if (ti == 0) r += carry_in[(size_t)rem * out_c + og];
            out[(size_t)(ti * s_str + rem) * out_c + og] = r;
        } else {
            carry_out[(size_t)rem * out_c + og] = v;
        }
    };
    int r0 = n_cta + wn * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
        float b0 = (c0 < out_c) ? bias[c0] : 0.f;
        float b1 = (c0 + 1 < out_c) ? bias[c0 + 1] : 0.f;
        store(r0, c0, acc[mi][0], b0);
        store(r0, c0 + 1, acc[mi][1], b1);
        store(r1, c0, acc[mi][2], b0);
        store(r1, c0 + 1, acc[mi][3], b1);
    }
#else
    (void)a;
#endif
}

// =========================================================================
LF_KERNEL(tts_conv_hmma_f16, TtsOpArgs) {
#if LF_ARCH >= 800
    constexpr int BM = 64, BN = 32, BK = 64, STR = 72;
    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * BN;
    int in_c = (int)a.a0, out_c = (int)a.a1, k = (int)a.a2, dil = (int)a.a3;
    int t_len = (int)a.a4, pad = (int)a.a5;
    if (m_cta >= out_c || n_cta >= t_len || in_c <= 0) return;
    __shared__ __align__(128) uint16_t s_x[2][BN][STR];
    __shared__ __align__(128) uint16_t s_w[2][BM][STR];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid >> 1;
    int wm = wid & 1;
    int xr0 = tid >> 3;
    int xc8 = (tid & 7) << 3;
    const float* hist = (const float*)a.b0;
    const float* x = (const float*)a.b1;
    const uint16_t* w = (const uint16_t*)a.b2;
    const float* bias = (const float*)a.b3;

    int c_tiles = (in_c + BK - 1) / BK;
    int total_tiles = k * c_tiles;

    auto stage_tile = [&](int buf, int tile_idx) {
        int ki = tile_idx / c_tiles;
        int c0 = (tile_idx % c_tiles) * BK;
        // W: [out_c, k, in_c] with ki fixed -> rows stride k*in_c
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int wr = s * 16 + xr0;
            int m_r = m_cta + wr;
            uint16_t* dst = &s_w[buf][wr][xc8];
            if (m_r < out_c && (c0 + xc8) < in_c) {
                lf_cp_async16(dst, w + ((int64_t)m_r * k + ki) * in_c + c0 + xc8);
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
        // X: rows (n_cta + xr) shifted by ki*dil, selecting hist vs x with pad
#pragma unroll
        for (int s = 0; s < (BN / 16); ++s) {
            int xr = s * 16 + xr0;
            int n_r = n_cta + xr;
            uint16_t* dst = &s_x[buf][xr][xc8];
            bool ok = (n_r < t_len) && ((c0 + xc8) < in_c);
            const float* src = x;
            if (ok) {
                int sk = n_r + ki * dil;
                src = (sk < pad) ? (hist + (size_t)sk * in_c + c0 + xc8)
                                 : (x + (size_t)(sk - pad) * in_c + c0 + xc8);
            }
            tts_stage_f32_as_f16(dst, src, ok);
        }
    };

    float acc[4][4] = {{0.f}};
    stage_tile(0, 0);
    for (int t = 0; t < total_tiles; ++t) {
        int cur = t & 1;
        if (t + 1 < total_tiles) {
            stage_tile(cur ^ 1, t + 1);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t af[4];
            tts_ldsm4_a(&s_x[cur][0][0], STR, wn * 16, ks * 16, af);
            uint32_t bf0[4], bf1[4];
            tts_ldsm4_b(&s_w[cur][0][0], STR, wm * 32 + 0, ks * 16, bf0);
            tts_ldsm4_b(&s_w[cur][0][0], STR, wm * 32 + 16, ks * 16, bf1);
            tts_mma_f16(acc[0], af, bf0[0], bf0[1]);
            tts_mma_f16(acc[1], af, bf0[2], bf0[3]);
            tts_mma_f16(acc[2], af, bf1[0], bf1[1]);
            tts_mma_f16(acc[3], af, bf1[2], bf1[3]);
        }
        __syncthreads();
    }

    float* out = (float*)a.b4;
    int r0 = n_cta + wn * 16 + g;
    int r1 = r0 + 8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int c0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
        float b0 = (c0 < out_c) ? bias[c0] : 0.f;
        float b1 = (c0 + 1 < out_c) ? bias[c0 + 1] : 0.f;
        if (r0 < t_len) {
            if (c0 < out_c) out[(size_t)r0 * out_c + c0] = acc[mi][0] + b0;
            if (c0 + 1 < out_c) out[(size_t)r0 * out_c + c0 + 1] = acc[mi][1] + b1;
        }
        if (r1 < t_len) {
            if (c0 < out_c) out[(size_t)r1 * out_c + c0] = acc[mi][2] + b0;
            if (c0 + 1 < out_c) out[(size_t)r1 * out_c + c0 + 1] = acc[mi][3] + b1;
        }
    }
#else
    (void)a;
#endif
}

// =========================================================================
// tts_swiglu: out[t, d] = silu(gu[t, d]) * gu[t, inter + d]
// b0=gu(f32 [seq, 2*inter]), b1=out(f32 [seq, inter]); a0=inter, a1=seq
// =========================================================================
LF_KERNEL(tts_swiglu, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    int inter = (int)a.a0, seq = (int)a.a1;
    if (gid >= (uint32_t)(inter * seq)) return;
    int t = (int)gid / inter;
    int d = (int)gid - t * inter;
    const float* gu = (const float*)a.b0;
    float* out = (float*)a.b1;
    out[gid] = tts_silu(gu[t * (2 * inter) + d]) * gu[t * (2 * inter) + inter + d];
}

// =========================================================================
// tts_res_add: x += y (optionally scaled per-channel: x += scale[i % dim] * y)
// b0=x(f32 in/out), b1=y(f32), b2=scale(f32 [dim] or 0); a0=count, a1=dim
// =========================================================================
LF_KERNEL(tts_res_add, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.a0) return;
    float* x = (float*)a.b0;
    const float* y = (const float*)a.b1;
    const float* scale = (const float*)a.b2;
    float add = y[gid];
    if (scale) add *= scale[gid % a.a1];
    x[gid] += add;
}

// =========================================================================
// tts_splitrvq_gather: sum codebooks -> [sem(D), ac(D)] per frame
// b0=codes(u32 [t, 1+n_ac]), b1=sem_cb(f16 [bins, D]), b2=ac_cbs(f16 [n_ac, bins, D]),
// b3=out(f32 [t, 2*D]); a0=t, a1=D, a2=bins, a3=n_ac
// grid=[ceil(D/256), t], block=256
// =========================================================================
LF_KERNEL(tts_splitrvq_gather, TtsOpArgs) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int D = (int)a.a1, bins = (int)a.a2, n_ac = (int)a.a3;
    if (d >= D || t >= (int)a.a0) return;
    const uint32_t* crow = (const uint32_t*)a.b0 + (size_t)t * (1 + n_ac);
    const __half* sem_cb = (const __half*)a.b1;
    const __half* ac_cbs = (const __half*)a.b2;
    float* out = (float*)a.b3;
    float sem = __half2float(sem_cb[(size_t)crow[0] * D + d]);
    float ac = 0.0f;
    size_t cb_stride = (size_t)bins * D;
    for (int q = 0; q < n_ac; ++q) {
        ac += __half2float(ac_cbs[(size_t)q * cb_stride + (size_t)crow[q + 1] * D + d]);
    }
    out[(size_t)t * (2 * D) + d] = sem;
    out[(size_t)t * (2 * D) + D + d] = ac;
}

// =========================================================================
// tts_dual_rvq_proj: out[t, row] = W_sem(row)·sem + b_sem[row] + W_ac(row)·ac + b_ac[row]
// b0=rvq_vecs(f32 [t, 2*D]), b1=w_sem(f16 [od, D]), b2=b_sem(f32), b3=w_ac(f16), b4=b_ac(f32),
// b5=out(f32 [t, od]); a0=D, a1=od, a2=t
// grid=[od, t], block=128
// =========================================================================
LF_KERNEL(tts_dual_rvq_proj, TtsOpArgs) {
    int t = blockIdx.x;
    int row = blockIdx.y;
    int tid = threadIdx.x;
    int D = (int)a.a0, od = (int)a.a1;
    const float* sv = (const float*)a.b0 + (size_t)t * (2 * D);
    const float* av = sv + D;
    const __half* ws = (const __half*)a.b1 + (size_t)row * D;
    const __half* wa = (const __half*)a.b3 + (size_t)row * D;
    __shared__ float sh[9];
    float acc = 0.0f;
    for (int i = tid; i < D; i += (int)blockDim.x) {
        acc += sv[i] * __half2float(ws[i]) + av[i] * __half2float(wa[i]);
    }
    float total = tts_block_sum(acc, sh);
    if (tid == 0) {
        ((float*)a.b5)[(size_t)t * od + row] = total + ((const float*)a.b2)[row] + ((const float*)a.b4)[row];
    }
}

// =========================================================================
// tts_causal_conv: out[t, o] = bias[o] + sum_{ki,ic} w[o,ki,ic] * full[t + ki*dil, ic]
// b0=hist(f32 [pad, in_c]), b1=x(f32 [t_len, in_c]), b2=w(f16 [out_c, k, in_c]),
// b3=bias(f32 [out_c]), b4=out(f32 [t_len, out_c])
// a0=in_c, a1=out_c, a2=k, a3=dilation, a4=t_len, a5=pad
// grid=[out_c, t_len], block=128
// =========================================================================
LF_KERNEL(tts_causal_conv, TtsOpArgs) {
    int t = blockIdx.x;
    int o = blockIdx.y;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, k = (int)a.a2, dil = (int)a.a3;
    int t_len = (int)a.a4, pad = (int)a.a5;
    const float* hist = (const float*)a.b0;
    const float* x = (const float*)a.b1;
    const __half* w = (const __half*)a.b2 + (size_t)o * k * in_c;
    const float* bias = (const float*)a.b3;
    float* out = (float*)a.b4;
    __shared__ float sh[9];
    float acc = 0.0f;
    for (int ki = 0; ki < k; ++ki) {
        int s = t + ki * dil;
        const float* xr = (s < pad) ? (hist + (size_t)s * in_c) : (x + (size_t)(s - pad) * in_c);
        const __half* wk = w + (size_t)ki * in_c;
        for (int ic = tid; ic < in_c; ic += (int)blockDim.x) acc += __half2float(wk[ic]) * xr[ic];
    }
    float total = tts_block_sum(acc, sh);
    if (tid == 0) out[(size_t)t * (int)a.a1 + o] = total + bias[o];
}

// =========================================================================
// tts_causal_conv4: causal conv1d with BT=4 timesteps sharing each weight load
// b0=hist(f32 [pad, in_c]), b1=x(f32 [t_len, in_c]), b2=w(f16 [out_c, k, in_c]),
// b3=bias(f32 [out_c]), b4=out(f32 [t_len, out_c])
// a0=in_c, a1=out_c, a2=k, a3=dilation, a4=t_len, a5=pad
// grid=[ceil(t_len/4), out_c], block=128
// =========================================================================
LF_KERNEL(tts_causal_conv4, TtsOpArgs) {
    int t_base = blockIdx.x * 4;
    int o = blockIdx.y;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, k = (int)a.a2, dil = (int)a.a3;
    int t_len = (int)a.a4, pad = (int)a.a5;
    if (t_base >= t_len) return;
    int m_cnt = min(4, t_len - t_base);
    const float* hist = (const float*)a.b0;
    const float* x = (const float*)a.b1;
    const __half* w = (const __half*)a.b2 + (size_t)o * k * in_c;
    __shared__ float sh[9];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ki = 0; ki < k; ++ki) {
        const __half* wk = w + (size_t)ki * in_c;
        int s = t_base + ki * dil;
        const float* r0 = (s < pad) ? (hist + (size_t)s * in_c) : (x + (size_t)(s - pad) * in_c);
        const float* r1 = r0;
        const float* r2 = r0;
        const float* r3 = r0;
        if (m_cnt > 1) { int s1 = s + 1; r1 = (s1 < pad) ? (hist + (size_t)s1 * in_c) : (x + (size_t)(s1 - pad) * in_c); }
        if (m_cnt > 2) { int s2 = s + 2; r2 = (s2 < pad) ? (hist + (size_t)s2 * in_c) : (x + (size_t)(s2 - pad) * in_c); }
        if (m_cnt > 3) { int s3 = s + 3; r3 = (s3 < pad) ? (hist + (size_t)s3 * in_c) : (x + (size_t)(s3 - pad) * in_c); }
        for (int ic = tid; ic < in_c; ic += (int)blockDim.x) {
            float wf = __half2float(wk[ic]);
            acc0 += wf * r0[ic];
            if (m_cnt > 1) acc1 += wf * r1[ic];
            if (m_cnt > 2) acc2 += wf * r2[ic];
            if (m_cnt > 3) acc3 += wf * r3[ic];
        }
    }
    float s0 = tts_block_sum(acc0, sh);
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if (m_cnt > 1) s1 = tts_block_sum(acc1, sh);
    if (m_cnt > 2) s2 = tts_block_sum(acc2, sh);
    if (m_cnt > 3) s3 = tts_block_sum(acc3, sh);
    if (tid == 0) {
        float b = ((const float*)a.b3)[o];
        float* out = (float*)a.b4;
        int out_c = (int)a.a1;
        out[(size_t)t_base * out_c + o] = s0 + b;
        if (m_cnt > 1) out[(size_t)(t_base + 1) * out_c + o] = s1 + b;
        if (m_cnt > 2) out[(size_t)(t_base + 2) * out_c + o] = s2 + b;
        if (m_cnt > 3) out[(size_t)(t_base + 3) * out_c + o] = s3 + b;
    }
}

// =========================================================================
// tts_gemm_f16_tile32: tiled F16-weight linear (`m > 1`): 32x32 output tile per CTA
// b0=x(f32 [m, K]), b1=w(f16 [out_dim, K]), b2=bias(f32 or 0), b3=out(f32 [m, out_dim])
// a0=K, a1=out_dim, a2=m_rows; grid=[ceil(out_dim/32), ceil(m/32)], block=128
// =========================================================================
template <int QN>
LF_DEV void tts_gemm_f16_tile_impl(const TtsOpArgs& a) {
    constexpr int OT = 32, KT = 128, SK = KT + 4; // 16B-aligned padded stride
    int ob = blockIdx.x * OT;
    int tb = blockIdx.y * (QN * 8);
    int tid = threadIdx.x;
    int K = (int)a.a0, out_dim = (int)a.a1, m = (int)a.a2;
    const float* x = (const float*)a.b0;
    const __half* w = (const __half*)a.b1;
    const float* bias = (const float*)a.b2;
    float* out = (float*)a.b3;
    __shared__ __align__(16) float sh_w[OT][SK];
    __shared__ __align__(16) float sh_x[QN * 8][SK];
    int tl = tid & 7;
    int ol = tid >> 3;
    float acc[QN][2];
#pragma unroll
    for (int q = 0; q < QN; ++q) { acc[q][0] = 0.f; acc[q][1] = 0.f; }
    const int u_oi = tid >> 5;
    const int u_kk4 = tid & 31;
    for (int k0 = 0; k0 < K; k0 += KT) {
        if (k0 + KT <= K && ((size_t)ob * K & 3) == 0 && (K & 3) == 0) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                int oi = u_oi + u * 4;
                int og = ob + oi;
                int kk = u_kk4 * 4;
                float4 w4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (og < out_dim) {
                    uint2 h4 = *reinterpret_cast<const uint2*>(w + (size_t)og * K + k0 + kk);
                    const __half2* hh = reinterpret_cast<const __half2*>(&h4);
                    float2 a0 = __half22float2(hh[0]);
                    float2 a1 = __half22float2(hh[1]);
                    w4.x = a0.x;
                    w4.y = a0.y;
                    w4.z = a1.x;
                    w4.w = a1.y;
                }
                *reinterpret_cast<float4*>(&sh_w[oi][kk]) = w4;
            }
#pragma unroll
            for (int u = 0; u < QN * 2; ++u) {
                int ti = u_oi + u * 4;
                int tg = tb + ti;
                int kk = u_kk4 * 4;
                float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tg < m) xv = *reinterpret_cast<const float4*>(x + (size_t)tg * K + k0 + kk);
                *reinterpret_cast<float4*>(&sh_x[ti][kk]) = xv;
            }
        } else {
            for (int idx = tid; idx < OT * KT; idx += 128) {
                int oi = idx >> 7, kk = idx & 127;
                int og = ob + oi;
                float v = 0.f;
                if (og < out_dim && k0 + kk < K) v = __half2float(w[(size_t)og * K + k0 + kk]);
                sh_w[oi][kk] = v;
            }
            for (int idx = tid; idx < QN * 8 * KT; idx += 128) {
                int ti = idx >> 7, kk = idx & 127;
                int tg = tb + ti;
                float v = 0.f;
                if (tg < m && k0 + kk < K) v = x[(size_t)tg * K + k0 + kk];
                sh_x[ti][kk] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kkq = 0; kkq < KT; kkq += 4) {
            float4 w0 = *reinterpret_cast<const float4*>(&sh_w[ol][kkq]);
            float4 w1 = *reinterpret_cast<const float4*>(&sh_w[ol + 16][kkq]);
            float4 xv[QN];
#pragma unroll
            for (int q = 0; q < QN; ++q) xv[q] = *reinterpret_cast<const float4*>(&sh_x[tl + 8 * q][kkq]);
#pragma unroll
            for (int q = 0; q < QN; ++q) {
                float a0 = acc[q][0], a1 = acc[q][1];
                a0 = fmaf(xv[q].x, w0.x, a0);
                a0 = fmaf(xv[q].y, w0.y, a0);
                a0 = fmaf(xv[q].z, w0.z, a0);
                a0 = fmaf(xv[q].w, w0.w, a0);
                a1 = fmaf(xv[q].x, w1.x, a1);
                a1 = fmaf(xv[q].y, w1.y, a1);
                a1 = fmaf(xv[q].z, w1.z, a1);
                a1 = fmaf(xv[q].w, w1.w, a1);
                acc[q][0] = a0;
                acc[q][1] = a1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        int tg = tb + tl + 8 * q;
        if (tg >= m) continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int og = ob + ol + 16 * r;
            if (og >= out_dim) continue;
            float v = acc[q][r];
            if (bias) v += bias[og];
            out[(size_t)tg * out_dim + og] = v;
        }
    }
}

LF_KERNEL(tts_gemm_f16_tile32_q1, TtsOpArgs) { tts_gemm_f16_tile_impl<1>(a); }
LF_KERNEL(tts_gemm_f16_tile32_q2, TtsOpArgs) { tts_gemm_f16_tile_impl<2>(a); }
LF_KERNEL(tts_gemm_f16_tile32_q3, TtsOpArgs) { tts_gemm_f16_tile_impl<3>(a); }
LF_KERNEL(tts_gemm_f16_tile32_q4, TtsOpArgs) { tts_gemm_f16_tile_impl<4>(a); }
LF_KERNEL(tts_gemm_f16_tile32, TtsOpArgs) { tts_gemm_f16_tile_impl<4>(a); }

// =========================================================================
// tts_gemm_q8_0_tile32: tiled Q8_0-weight linear (`m > 1`): 32x32 output tile per CTA
// b0=x(f32 [m, K]), b1=codes(i8 [out_dim, K]), b2=scales(f16 [out_dim, K/32]),
// b3=bias(f32 or 0), b4=out(f32 [m, out_dim]); a0=K, a1=out_dim, a2=m_rows
// grid=[ceil(out_dim/32), ceil(m/32)], block=128
// =========================================================================
template <int QN>
LF_DEV void tts_gemm_q8_0_tile_impl(const TtsOpArgs& a) {
    constexpr int OT = 32, KT = 128, SK = KT + 4; // 16B-aligned padded stride
    int ob = blockIdx.x * OT;
    int tb = blockIdx.y * (QN * 8);
    int tid = threadIdx.x;
    int K = (int)a.a0, out_dim = (int)a.a1, m = (int)a.a2;
    int nb = K >> 5;
    const float* x = (const float*)a.b0;
    const int8_t* codes = (const int8_t*)a.b1;
    const __half* scales = (const __half*)a.b2;
    const float* bias = (const float*)a.b3;
    float* out = (float*)a.b4;
    __shared__ __align__(16) float sh_w[OT][SK];
    __shared__ __align__(16) float sh_x[QN * 8][SK];
    int tl = tid & 7;
    int ol = tid >> 3;
    float acc[QN][2];
#pragma unroll
    for (int q = 0; q < QN; ++q) { acc[q][0] = 0.f; acc[q][1] = 0.f; }
    const int u_oi = tid >> 5;
    const int u_kk4 = tid & 31;
    for (int k0 = 0; k0 < K; k0 += KT) {
        if (k0 + KT <= K && ((size_t)ob * K & 3) == 0 && (K & 3) == 0) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                int oi = u_oi + u * 4;
                int og = ob + oi;
                int kk = u_kk4 * 4;
                float4 w4 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (og < out_dim) {
                    float sc = __half2float(scales[(size_t)og * nb + ((k0 + kk) >> 5)]);
                    uint32_t cw = *reinterpret_cast<const uint32_t*>(codes + (size_t)og * K + k0 + kk);
                    w4.x = (float)(int8_t)(cw & 0xffu) * sc;
                    w4.y = (float)(int8_t)((cw >> 8) & 0xffu) * sc;
                    w4.z = (float)(int8_t)((cw >> 16) & 0xffu) * sc;
                    w4.w = (float)(int8_t)((cw >> 24) & 0xffu) * sc;
                }
                *reinterpret_cast<float4*>(&sh_w[oi][kk]) = w4;
            }
#pragma unroll
            for (int u = 0; u < QN * 2; ++u) {
                int ti = u_oi + u * 4;
                int tg = tb + ti;
                int kk = u_kk4 * 4;
                float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tg < m) xv = *reinterpret_cast<const float4*>(x + (size_t)tg * K + k0 + kk);
                *reinterpret_cast<float4*>(&sh_x[ti][kk]) = xv;
            }
        } else {
            for (int idx = tid; idx < OT * KT; idx += 128) {
                int oi = idx >> 7, kk = idx & 127;
                int og = ob + oi;
                float v = 0.f;
                if (og < out_dim && k0 + kk < K) {
                    float sc = __half2float(scales[(size_t)og * nb + ((k0 + kk) >> 5)]);
                    v = (float)codes[(size_t)og * K + k0 + kk] * sc;
                }
                sh_w[oi][kk] = v;
            }
            for (int idx = tid; idx < QN * 8 * KT; idx += 128) {
                int ti = idx >> 7, kk = idx & 127;
                int tg = tb + ti;
                float v = 0.f;
                if (tg < m && k0 + kk < K) v = x[(size_t)tg * K + k0 + kk];
                sh_x[ti][kk] = v;
            }
        }
        __syncthreads();
#pragma unroll
        for (int kkq = 0; kkq < KT; kkq += 4) {
            float4 w0 = *reinterpret_cast<const float4*>(&sh_w[ol][kkq]);
            float4 w1 = *reinterpret_cast<const float4*>(&sh_w[ol + 16][kkq]);
            float4 xv[QN];
#pragma unroll
            for (int q = 0; q < QN; ++q) xv[q] = *reinterpret_cast<const float4*>(&sh_x[tl + 8 * q][kkq]);
#pragma unroll
            for (int q = 0; q < QN; ++q) {
                float a0 = acc[q][0], a1 = acc[q][1];
                a0 = fmaf(xv[q].x, w0.x, a0);
                a0 = fmaf(xv[q].y, w0.y, a0);
                a0 = fmaf(xv[q].z, w0.z, a0);
                a0 = fmaf(xv[q].w, w0.w, a0);
                a1 = fmaf(xv[q].x, w1.x, a1);
                a1 = fmaf(xv[q].y, w1.y, a1);
                a1 = fmaf(xv[q].z, w1.z, a1);
                a1 = fmaf(xv[q].w, w1.w, a1);
                acc[q][0] = a0;
                acc[q][1] = a1;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < QN; ++q) {
        int tg = tb + tl + 8 * q;
        if (tg >= m) continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int og = ob + ol + 16 * r;
            if (og >= out_dim) continue;
            float v = acc[q][r];
            if (bias) v += bias[og];
            out[(size_t)tg * out_dim + og] = v;
        }
    }
}

LF_KERNEL(tts_gemm_q8_0_tile32_q1, TtsOpArgs) { tts_gemm_q8_0_tile_impl<1>(a); }
LF_KERNEL(tts_gemm_q8_0_tile32_q2, TtsOpArgs) { tts_gemm_q8_0_tile_impl<2>(a); }
LF_KERNEL(tts_gemm_q8_0_tile32_q3, TtsOpArgs) { tts_gemm_q8_0_tile_impl<3>(a); }
LF_KERNEL(tts_gemm_q8_0_tile32_q4, TtsOpArgs) { tts_gemm_q8_0_tile_impl<4>(a); }
LF_KERNEL(tts_gemm_q8_0_tile32, TtsOpArgs) { tts_gemm_q8_0_tile_impl<4>(a); }

// =========================================================================
// tts_causal_conv_tile32: tiled causal conv1d (k > 1): 32 timesteps x 32 out channels per CTA
// b0=hist(f32 [pad, in_c]), b1=x(f32 [t_len, in_c]), b2=w(f16 [out_c, k, in_c]),
// b3=bias(f32 [out_c]), b4=out(f32 [t_len, out_c])
// a0=in_c, a1=out_c, a2=k, a3=dilation, a4=t_len, a5=pad
// grid=[ceil(t_len/32), ceil(out_c/32)], block=128
// =========================================================================
LF_KERNEL(tts_causal_conv_tile32, TtsOpArgs) {
    constexpr int OT = 32, TT = 32, KT = 32;
    int tb = blockIdx.x * TT;
    int ob = blockIdx.y * OT;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, out_c = (int)a.a1, k = (int)a.a2, dil = (int)a.a3;
    int t_len = (int)a.a4, pad = (int)a.a5;
    const float* hist = (const float*)a.b0;
    const float* x = (const float*)a.b1;
    const __half* w = (const __half*)a.b2;
    const float* bias = (const float*)a.b3;
    float* out = (float*)a.b4;
    __shared__ float sh_w[OT][KT + 1];
    __shared__ float sh_x[TT][KT + 1];
    int tl = tid & 7;
    int ol = tid >> 3;
    float acc[4][2];
#pragma unroll
    for (int q = 0; q < 4; ++q) { acc[q][0] = 0.f; acc[q][1] = 0.f; }
    for (int ki = 0; ki < k; ++ki) {
        for (int c0 = 0; c0 < in_c; c0 += KT) {
            for (int idx = tid; idx < OT * KT; idx += 128) {
                int oi = idx >> 5, kk = idx & 31;
                int og = ob + oi;
                float v = 0.f;
                if (og < out_c && c0 + kk < in_c) {
                    v = __half2float(w[((size_t)og * k + ki) * in_c + c0 + kk]);
                }
                sh_w[oi][kk] = v;
            }
            for (int idx = tid; idx < TT * KT; idx += 128) {
                int ti = idx >> 5, kk = idx & 31;
                int tg = tb + ti;
                float v = 0.f;
                if (tg < t_len && c0 + kk < in_c) {
                    int s = tg + ki * dil;
                    v = (s < pad) ? hist[(size_t)s * in_c + c0 + kk]
                                  : x[(size_t)(s - pad) * in_c + c0 + kk];
                }
                sh_x[ti][kk] = v;
            }
            __syncthreads();
#pragma unroll
            for (int kk = 0; kk < KT; ++kk) {
                float w0 = sh_w[ol][kk];
                float w1 = sh_w[ol + 16][kk];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    float xv = sh_x[tl + 8 * q][kk];
                    acc[q][0] += xv * w0;
                    acc[q][1] += xv * w1;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        int tg = tb + tl + 8 * q;
        if (tg >= t_len) continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int og = ob + ol + 16 * r;
            if (og >= out_c) continue;
            out[(size_t)tg * out_c + og] = acc[q][r] + bias[og];
        }
    }
}

// =========================================================================
// tts_causal_conv_dw: depthwise causal conv1d (groups = C)
// b0=hist(f32 [pad, C]), b1=x(f32 [t_len, C]), b2=w(f16 [C, k]), b3=bias(f32 [C]),
// b4=out(f32 [t_len, C]); a0=C, a1=k, a2=t_len, a3=pad
// =========================================================================
LF_KERNEL(tts_causal_conv_dw, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    int C = (int)a.a0, k = (int)a.a1, t_len = (int)a.a2, pad = (int)a.a3;
    if (gid >= (uint32_t)(t_len * C)) return;
    int t = (int)gid / C;
    int c = (int)gid - t * C;
    const float* hist = (const float*)a.b0;
    const float* x = (const float*)a.b1;
    const __half* wk = (const __half*)a.b2 + (size_t)c * k;
    float acc = ((const float*)a.b3)[c];
    for (int ki = 0; ki < k; ++ki) {
        int s = t + ki;
        float v = (s < pad) ? hist[(size_t)s * C + c] : x[(size_t)(s - pad) * C + c];
        acc += __half2float(wk[ki]) * v;
    }
    ((float*)a.b4)[gid] = acc;
}

// =========================================================================
// tts_conv_history: copy last `pad` rows of [hist (pad), x (t_len)] into hist_out
// b0=hist(f32 [pad, C]), b1=x(f32 [t_len, C]), b2=hist_out(f32 [pad, C]);
// a0=C, a1=t_len, a2=pad
// =========================================================================
LF_KERNEL(tts_conv_history, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    int C = (int)a.a0, t_len = (int)a.a1, pad = (int)a.a2;
    if (gid >= (uint32_t)(pad * C)) return;
    int dst_t = (int)gid / C;
    int ch = (int)gid - dst_t * C;
    int src_t = t_len + dst_t;
    ((float*)a.b2)[gid] = (src_t < pad) ? ((const float*)a.b0)[(size_t)src_t * C + ch]
                                        : ((const float*)a.b1)[(size_t)(src_t - pad) * C + ch];
}

// =========================================================================
// tts_layernorm: channel-wise LayerNorm (two-pass, FP32 accum)
// b0=x(f32), b1=w(f32), b2=b(f32), b3=out(f32); a0=dim, a1=rows; f0=eps
// grid=[rows], block=128
// =========================================================================
LF_KERNEL(tts_layernorm, TtsOpArgs) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int D = (int)a.a0;
    const float* xr = (const float*)a.b0 + (size_t)row * D;
    const float* w = (const float*)a.b1;
    const float* b = (const float*)a.b2;
    float* orow = (float*)a.b3 + (size_t)row * D;
    __shared__ float sh[9];
    float s = 0.0f;
    for (int i = tid; i < D; i += (int)blockDim.x) s += xr[i];
    float mean = tts_block_sum(s, sh) / (float)D;
    __syncthreads();
    float vsum = 0.0f;
    for (int i = tid; i < D; i += (int)blockDim.x) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    float var = tts_block_sum(vsum, sh) / (float)D;
    float inv = rsqrtf(var + a.f0);
    for (int i = tid; i < D; i += (int)blockDim.x) orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
}

// =========================================================================
// tts_gelu: exact erf GELU in place; b0=x(f32); a0=count
// =========================================================================
LF_KERNEL(tts_gelu, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.a0) return;
    float* x = (float*)a.b0;
    x[gid] = tts_gelu_exact(x[gid]);
}

// =========================================================================
// tts_snake: out[t,c] = x + inv_beta[c] * sin(x * exp_alpha[c])^2
// b0=x(f32), b1=exp_alpha(f32), b2=inv_beta(f32), b3=out(f32); a0=C, a1=t_len
// =========================================================================
LF_KERNEL(tts_snake, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    int C = (int)a.a0, t_len = (int)a.a1;
    if (gid >= (uint32_t)(C * t_len)) return;
    int c = (int)gid % C;
    float v = ((const float*)a.b0)[gid];
    float s = sinf(v * ((const float*)a.b1)[c]);
    ((float*)a.b3)[gid] = v + ((const float*)a.b2)[c] * s * s;
}

// =========================================================================
// tts_clamp: clamp [-1, 1] in place; b0=x(f32); a0=count
// =========================================================================
LF_KERNEL(tts_clamp, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= a.a0) return;
    float* x = (float*)a.b0;
    float v = x[gid];
    x[gid] = fminf(fmaxf(v, -1.0f), 1.0f);
}

// =========================================================================
// tts_conv_t_stateless: causal transpose conv1d with k == stride
// out[(ti*s + ki), o] = bias[o] + sum_ic w[ki, o, ic] * x[ti, ic]
// b0=x(f32 [t_len, in_c]), b1=w(f16 [k, out_c, in_c]), b2=bias(f32 [out_c]),
// b3=out(f32 [t_len*s, out_c]); a0=in_c, a1=out_c, a2=stride, a3=t_len
// grid=[out_c, t_len*s], block=128
// =========================================================================
LF_KERNEL(tts_conv_t_stateless, TtsOpArgs) {
    int ot = blockIdx.x;
    int o = blockIdx.y;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, out_c = (int)a.a1, s = (int)a.a2;
    int ki = ot % s;
    int ti = ot / s;
    const __half* wk = (const __half*)a.b1 + ((size_t)ki * out_c + o) * in_c;
    const float* xr = (const float*)a.b0 + (size_t)ti * in_c;
    __shared__ float sh[9];
    float acc = 0.0f;
    for (int ic = tid; ic < in_c; ic += (int)blockDim.x) acc += __half2float(wk[ic]) * xr[ic];
    float total = tts_block_sum(acc, sh);
    if (tid == 0) ((float*)a.b3)[(size_t)ot * out_c + o] = total + ((const float*)a.b2)[o];
}

// =========================================================================
// tts_conv_t_oa: overlap-add causal transpose conv1d with k == 2 * stride
// b0=x(f32 [t_len, in_c]), b1=w(f16 [k, out_c, in_c]), b2=bias(f32 [out_c]),
// b3=carry_in(f32 [s, out_c]), b4=out(f32 [t_len*s, out_c]), b5=carry_out(f32 [s, out_c])
// a0=in_c, a1=out_c, a2=stride, a3=t_len
// grid=[out_c, t_len + 1, stride], block=128
// =========================================================================
LF_KERNEL(tts_conv_t_oa, TtsOpArgs) {
    int ti = blockIdx.x;
    int o = blockIdx.y;
    int rem = blockIdx.z;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, out_c = (int)a.a1, s = (int)a.a2, t_len = (int)a.a3;
    const __half* w = (const __half*)a.b1;
    const __half* w0 = w + ((size_t)rem * out_c + o) * in_c;
    const __half* w1 = w + ((size_t)(rem + s) * out_c + o) * in_c;
    const float* x = (const float*)a.b0;
    __shared__ float sh[9];
    float acc = 0.0f;
    for (int ic = tid; ic < in_c; ic += (int)blockDim.x) {
        if (ti >= 1 && ti - 1 < t_len) acc += __half2float(w1[ic]) * x[(size_t)(ti - 1) * in_c + ic];
        if (ti < t_len) acc += __half2float(w0[ic]) * x[(size_t)ti * in_c + ic];
    }
    float total = tts_block_sum(acc, sh);
    if (tid == 0) {
        if (ti < t_len) {
            float cv = (ti == 0) ? ((const float*)a.b3)[(size_t)rem * out_c + o] : 0.0f;
            ((float*)a.b4)[(size_t)(ti * s + rem) * out_c + o] = total + ((const float*)a.b2)[o] + cv;
        } else {
            ((float*)a.b5)[(size_t)rem * out_c + o] = total;
        }
    }
}

// =========================================================================
// tts_conv_t_oa4: overlap-add causal transpose conv1d (k == 2*stride), BT=4 output blocks
// b0=x(f32 [t_len, in_c]), b1=w(f16 [k, out_c, in_c]), b2=bias(f32 [out_c]),
// b3=carry_in(f32 [s, out_c]), b4=out(f32 [t_len*s, out_c]), b5=carry_out(f32 [s, out_c])
// a0=in_c, a1=out_c, a2=stride, a3=t_len
// grid=[ceil((t_len + 1)/4), out_c, stride], block=128
// =========================================================================
LF_KERNEL(tts_conv_t_oa4, TtsOpArgs) {
    int ti_base = blockIdx.x * 4;
    int o = blockIdx.y;
    int rem = blockIdx.z;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, out_c = (int)a.a1, s = (int)a.a2, t_len = (int)a.a3;
    int total_ti = t_len + 1;
    if (ti_base >= total_ti) return;
    int m_cnt = min(4, total_ti - ti_base);
    const __half* w = (const __half*)a.b1;
    const __half* w0 = w + ((size_t)rem * out_c + o) * in_c;
    const __half* w1 = w + ((size_t)(rem + s) * out_c + o) * in_c;
    const float* x = (const float*)a.b0;
    __shared__ float sh[9];
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (int ic = tid; ic < in_c; ic += (int)blockDim.x) {
        float v0 = __half2float(w0[ic]);
        float v1 = __half2float(w1[ic]);
        {
            int ti = ti_base;
            if (ti >= 1 && ti - 1 < t_len) acc0 += v1 * x[(size_t)(ti - 1) * in_c + ic];
            if (ti < t_len) acc0 += v0 * x[(size_t)ti * in_c + ic];
        }
        if (m_cnt > 1) {
            int ti = ti_base + 1;
            if (ti >= 1 && ti - 1 < t_len) acc1 += v1 * x[(size_t)(ti - 1) * in_c + ic];
            if (ti < t_len) acc1 += v0 * x[(size_t)ti * in_c + ic];
        }
        if (m_cnt > 2) {
            int ti = ti_base + 2;
            if (ti >= 1 && ti - 1 < t_len) acc2 += v1 * x[(size_t)(ti - 1) * in_c + ic];
            if (ti < t_len) acc2 += v0 * x[(size_t)ti * in_c + ic];
        }
        if (m_cnt > 3) {
            int ti = ti_base + 3;
            if (ti >= 1 && ti - 1 < t_len) acc3 += v1 * x[(size_t)(ti - 1) * in_c + ic];
            if (ti < t_len) acc3 += v0 * x[(size_t)ti * in_c + ic];
        }
    }
    float r0 = tts_block_sum(acc0, sh);
    float r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    if (m_cnt > 1) r1 = tts_block_sum(acc1, sh);
    if (m_cnt > 2) r2 = tts_block_sum(acc2, sh);
    if (m_cnt > 3) r3 = tts_block_sum(acc3, sh);
    if (tid == 0) {
        float b = ((const float*)a.b2)[o];
        float* out = (float*)a.b4;
        float* carry_out = (float*)a.b5;
        const float* carry_in = (const float*)a.b3;
        float vals[4] = {r0, r1, r2, r3};
        for (int j = 0; j < m_cnt; ++j) {
            int ti = ti_base + j;
            if (ti < t_len) {
                float cv = (ti == 0) ? carry_in[(size_t)rem * out_c + o] : 0.0f;
                out[(size_t)(ti * s + rem) * out_c + o] = vals[j] + b + cv;
            } else {
                carry_out[(size_t)rem * out_c + o] = vals[j];
            }
        }
    }
}

// =========================================================================
// tts_conv_t_oa_tile32: tiled overlap-add transpose conv1d (k == 2*stride)
// 32 output blocks x 32 out channels per CTA (fixed `rem`). Staged weights: w0 = w[rem],
// w1 = w[rem + stride]; staged x rows cover [ti_base-1 .. ti_base+31].
// b0=x(f32 [t_len, in_c]), b1=w(f16 [k, out_c, in_c]), b2=bias(f32 [out_c]),
// b3=carry_in(f32 [s, out_c]), b4=out(f32 [t_len*s, out_c]), b5=carry_out(f32 [s, out_c])
// a0=in_c, a1=out_c, a2=stride, a3=t_len
// grid=[ceil((t_len + 1)/32), ceil(out_c/32), stride], block=128
// =========================================================================
LF_KERNEL(tts_conv_t_oa_tile32, TtsOpArgs) {
    constexpr int OT = 32, TT = 32, KT = 32;
    int ti_base = blockIdx.x * TT;
    int ob = blockIdx.y * OT;
    int rem = blockIdx.z;
    int tid = threadIdx.x;
    int in_c = (int)a.a0, out_c = (int)a.a1, s = (int)a.a2, t_len = (int)a.a3;
    int total_ti = t_len + 1;
    if (ti_base >= total_ti) return;
    const float* x = (const float*)a.b0;
    const __half* w = (const __half*)a.b1;
    __shared__ float sh_w0[OT][KT + 1];
    __shared__ float sh_w1[OT][KT + 1];
    __shared__ float sh_x[TT + 1][KT + 1]; // rows ti_base-1 .. ti_base+31
    int tl = tid & 7;
    int ol = tid >> 3;
    float acc[4][2];
#pragma unroll
    for (int q = 0; q < 4; ++q) { acc[q][0] = 0.f; acc[q][1] = 0.f; }
    for (int c0 = 0; c0 < in_c; c0 += KT) {
        for (int idx = tid; idx < OT * KT; idx += 128) {
            int oi = idx >> 5, kk = idx & 31;
            int og = ob + oi;
            float v0 = 0.f, v1 = 0.f;
            if (og < out_c && c0 + kk < in_c) {
                v0 = __half2float(w[((size_t)rem * out_c + (size_t)og) * in_c + c0 + kk]);
                v1 = __half2float(w[((size_t)(rem + s) * out_c + (size_t)og) * in_c + c0 + kk]);
            }
            sh_w0[oi][kk] = v0;
            sh_w1[oi][kk] = v1;
        }
        for (int idx = tid; idx < (TT + 1) * KT; idx += 128) {
            int xi = idx >> 5, kk = idx & 31;
            int ti = ti_base - 1 + xi;
            float v = 0.f;
            if (ti >= 0 && ti < t_len && c0 + kk < in_c) {
                v = x[(size_t)ti * in_c + c0 + kk];
            }
            sh_x[xi][kk] = v;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < KT; ++kk) {
            float w00 = sh_w0[ol][kk], w01 = sh_w0[ol + 16][kk];
            float w10 = sh_w1[ol][kk], w11 = sh_w1[ol + 16][kk];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int xi = tl + 8 * q + 1; // row for `ti`
                float x_cur = sh_x[xi][kk];
                float x_prev = sh_x[xi - 1][kk];
                acc[q][0] += x_cur * w00 + x_prev * w10;
                acc[q][1] += x_cur * w01 + x_prev * w11;
            }
        }
        __syncthreads();
    }
    if (tid == 0 || true) {
        // write (guarded per output)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            int ti = ti_base + tl + 8 * q;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int og = ob + ol + 16 * r;
                if (og >= out_c) continue;
                if (ti < t_len) {
                    if (ti < total_ti) {
                        float b = ((const float*)a.b2)[og];
                        float cv = (ti == 0) ? ((const float*)a.b3)[(size_t)rem * out_c + og] : 0.f;
                        ((float*)a.b4)[(size_t)(ti * s + rem) * out_c + og] = acc[q][r] + b + cv;
                    }
                } else if (ti == t_len) {
                    ((float*)a.b5)[(size_t)rem * out_c + og] = acc[q][r];
                }
            }
        }
    }
}

// =========================================================================
// tts_kv_shift: copy tail of SWA KV history into dst
// b0=kv(f16 [rows, kv_dim]), b1=dst(f16), a0=kv_dim, a1=window, a2=total_k
// =========================================================================
LF_KERNEL(tts_kv_shift, TtsOpArgs) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    int kv_dim = (int)a.a0;
    int total_k = (int)a.a2;
    int max_keep = (int)a.a1 - 1;
    int keep = total_k < max_keep ? total_k : max_keep;
    if (gid >= (uint32_t)(keep * kv_dim)) return;
    int drop_n = total_k - keep;
    ((__half*)a.b1)[gid] = ((const __half*)a.b0)[(size_t)drop_n * kv_dim + gid];
}

// =========================================================================
// tts_gemm_f32: Y[t,row] = sum_k X[t,k] * W(row,k) + bias[row] (optional SiLU)
// b0=x(f32 [m, K]), b1=w(f32 [out_dim, K]), b2=bias(f32 [out_dim]), b3=out(f32 [m, out_dim])
// a0=K, a1=out_dim, a2=m_rows, a3=apply_silu; grid=[out_dim, m], block=256
// =========================================================================
LF_KERNEL(tts_gemm_f32, TtsOpArgs) {
    int row = blockIdx.x;
    int t = blockIdx.y;
    int tid = threadIdx.x;
    int K = (int)a.a0;
    const float* x = (const float*)a.b0 + (size_t)t * K;
    const float* w = (const float*)a.b1;
    const float* bias = (const float*)a.b2;
    float* out = (float*)a.b3;
    __shared__ float sh[9];
    const float* wr = w + (size_t)row * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += (int)blockDim.x) acc += wr[k] * x[k];
    float total = tts_block_sum(acc, sh);
    if (tid == 0) {
        float v = total + bias[row];
        if (a.a3 != 0) v = tts_silu(v);
        out[(size_t)t * (int)a.a1 + row] = v;
    }
}


// =========================================================================
// tts_sample: single-block exact sampler (greedy or 1 <= top_k <= 64, vocab <= 2048)
// Matches `model::qwen3_tts::sampling::sample_logits` ordering (descending logit, lower-id
// tie-break, top-k -> softmax over kept -> top-p -> draw).
// b0=logits(f32 [vocab]), b1=codes_out(u32), b2=rng_u(f32), b3=cfg(u32[8]: [0]=inv_temp f32 bits,
// [1]=top_k, [2]=top_p f32 bits, [3]=vocab, [4]=greedy)
// a0=rng_slot, a1=out_slot; grid=[1], block=256
// =========================================================================
LF_DEV float tts_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

LF_DEV uint32_t tts_warp_min_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        uint32_t t = __shfl_xor_sync(0xffffffffu, v, o);
        v = (t < v) ? t : v;
    }
    return v;
}

LF_KERNEL(tts_sample, TtsOpArgs) {
    constexpr int MAXV = 2048;
    constexpr int MAXK = 64;
    __shared__ float s_val[MAXV];
    __shared__ float shm_v[8];
    __shared__ uint32_t shm_i[8];
    __shared__ float c_val[MAXK];
    __shared__ uint32_t c_idx[MAXK];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* logits = (const float*)a.b0;
    const float* cfgu = (const float*)a.b3;
    const uint32_t* cfgb = (const uint32_t*)a.b3;
    int vocab = (int)cfgb[3];
    int V = min(vocab, MAXV);
    int greedy = (int)cfgb[4];
    uint32_t* codes_out = (uint32_t*)a.b1;

    for (int i = tid; i < V; i += 256) {
        float v = logits[i];
        s_val[i] = isfinite(v) ? v : -INFINITY;
    }
    __syncthreads();

    int topk = (int)cfgb[1];
    int passes = greedy ? 1 : max(1, min(topk, min(MAXK, V)));
    for (int p = 0; p < passes; ++p) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (int i = tid; i < V; i += 256) {
            float v = s_val[i];
            if (v > bv || (v == bv && (uint32_t)i < bi)) {
                bv = v;
                bi = (uint32_t)i;
            }
        }
        float sg_max = tts_warp_max(bv);
        uint32_t cand = (bv == sg_max) ? bi : 0xFFFFFFFFu;
        uint32_t sg_min = tts_warp_min_u32(cand);
        if (lane == 0) {
            shm_v[wid] = sg_max;
            shm_i[wid] = sg_min;
        }
        __syncthreads();
        if (tid == 0) {
            float tv = -INFINITY;
            uint32_t ti = 0xFFFFFFFFu;
            for (int w = 0; w < 8; ++w) {
                float v = shm_v[w];
                uint32_t ii = shm_i[w];
                if (ii != 0xFFFFFFFFu && (v > tv || (v == tv && ii < ti))) {
                    tv = v;
                    ti = ii;
                }
            }
            if (greedy) {
                codes_out[a.a1] = (ti == 0xFFFFFFFFu) ? 0u : ti;
            } else {
                c_val[p] = tv;
                c_idx[p] = ti;
                if (ti != 0xFFFFFFFFu) s_val[ti] = -INFINITY;
            }
        }
        if (p + 1 < passes) __syncthreads();
    }

    if (greedy || tid != 0) return;

    uint32_t valid = 0u;
    for (int k = 0; k < passes; ++k) {
        if (c_idx[k] == 0xFFFFFFFFu) break;
        valid = (uint32_t)(k + 1);
    }
    if (valid == 0u) {
        codes_out[a.a1] = 0u;
        return;
    }
    float max_l = c_val[0];
    float inv_t = cfgu[0];
    float w[MAXK];
    float total = 0.0f;
    for (uint32_t k = 0; k < valid; ++k) {
        float wk = expf((c_val[k] - max_l) * inv_t);
        w[k] = wk;
        total += wk;
    }
    if (!(total > 0.0f && isfinite(total))) {
        codes_out[a.a1] = c_idx[0];
        return;
    }
    uint32_t keep = valid;
    float top_p = cfgu[2];
    if (top_p > 0.0f && top_p < 1.0f) {
        float cum = 0.0f;
        keep = 0u;
        for (uint32_t k = 0; k < valid; ++k) {
            cum += w[k] / total;
            keep = k + 1u;
            if (cum >= top_p) break;
        }
        if (keep < 1u) keep = 1u;
    }
    float kept_total = 0.0f;
    for (uint32_t k = 0; k < keep; ++k) kept_total += w[k];
    float u = ((const float*)a.b2)[a.a0] * kept_total;
    float acc = 0.0f;
    uint32_t chosen = c_idx[keep - 1u];
    for (uint32_t k = 0; k < keep; ++k) {
        acc += w[k];
        if (u <= acc) {
            chosen = c_idx[k];
            break;
        }
    }
    codes_out[a.a1] = chosen;
}

// =========================================================================
// tts_cp_gather_embed: copy the Code Predictor embedding row for `codes[code_slot]` (table `table_idx`)
// into dst; b0=cp_emb_packed(f32), b1=codes(u32), b2=dst(f32); a0=th, a1=table_idx, a2=cp_vocab, a3=code_slot
// grid=[ceil(th/256)], block=256
// =========================================================================
LF_KERNEL(tts_cp_gather_embed, TtsOpArgs) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int th = (int)a.a0;
    if (d >= th) return;
    uint32_t code = ((const uint32_t*)a.b1)[a.a3];
    size_t off = ((size_t)a.a1 * (size_t)a.a2 + code) * (size_t)th;
    ((float*)a.b2)[d] = ((const float*)a.b0)[off + (size_t)d];
}

// =========================================================================
// tts_next_embed: next Talker input = tts_pad + codec_embed(codes[0]) + sum_i cp_emb[i](codes[i+1])
// b0=tts_pad(f32 [h]), b1=codec_emb(f32 [vocab, h]), b2=cp_emb_packed(f32), b3=codes(u32),
// b4=out(f32 [h]); a0=h, a1=n_res, a2=cp_vocab; grid=[ceil(h/256)], block=256
// =========================================================================
LF_KERNEL(tts_next_embed, TtsOpArgs) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int h = (int)a.a0;
    if (d >= h) return;
    const uint32_t* codes = (const uint32_t*)a.b3;
    float acc = ((const float*)a.b0)[d];
    acc += ((const float*)a.b1)[(size_t)codes[0] * (size_t)h + (size_t)d];
    int n_res = (int)a.a1;
    int cp_vocab = (int)a.a2;
    const float* cp = (const float*)a.b2;
    for (int i = 0; i < n_res; ++i) {
        acc += cp[((size_t)i * (size_t)cp_vocab + (size_t)codes[i + 1]) * (size_t)h + (size_t)d];
    }
    ((float*)a.b4)[d] = acc;
}
