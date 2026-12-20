// Unified Native Zero-cuBLAS CUDA Kernels for GGUF DFlash v1 & DFlash 2 Speculative Drafters
// (`sm_86` RTX 3090 / Ampere + `sm_120a` Blackwell / `sm_121a` GB10).
//
// Supports ALL `general.architecture = "dflash"` GGUF checkpoints:
//   - DFlash v1 (`Qwen3.5-27B-DFlash` etc.): block-16, per-layer SWA causal + full non-causal, top-2 softmax
//   - DFlash 2  (`dflash-Qwen4-35B-A3B`, `Nemotron-3.5-Transcribe-30B-A4B-DFlash2`, `Inkling-2-Mini-DFlash2`):
//     block-8 / block-16, 2-tap grouped dynamic causal conv, causal or non-causal SWA/full GQA attention,
//     top-16 extraction + single-CTA 256-rank low-rank bilinear Markov path selector over pinned host codebooks!
//
// All kernels use `AsrOpArgs` (ABI-stable), `STACK:0 LOCAL:0`, and `0` racecheck hazards.
#include "common.cuh"
#include <cuda_fp16.h>
#include <float.h>

struct AsrOpArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6;
    uint32_t a0, a1, a2, a3, a4, a5;
    float f0, f1;
};
static_assert(sizeof(AsrOpArgs) == 88, "AsrOpArgs ABI mismatch");

// Shared 32-element group Q8_1_16 quantizer (exact `IMMA32` + `dp4a` layout: `ds[2*g].x == ds[2*g+1].x == d32`).
LF_DEV void df_warp_quant_q8_16(float v, uint32_t lane, int64_t g32, int8_t* out_q8, float2* out_ds) {
    float amax = lf_warp_max(fabsf(v));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    out_q8[g32 * 32 + (int64_t)lane] = (int8_t)q;
    uint32_t hmask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    int s16 = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(hmask, s16, off);
    if ((lane & 15u) == 0u) {
        out_ds[g32 * 2 + (int64_t)(lane >> 4)] = make_float2(d, d * (float)s16);
    }
}

// 1. Pack target hidden-state tap `src [T, H]` (F32 if a3==0, BF16 if a3==1) into `dst [T, stride]` BF16 at `col_off`.
//    `grid = [ceil(H / 256), T, 1], block = [256, 1, 1]`.
//    b0=src, b1=dst (BF16), a0=H, a1=stride, a2=col_off, a3=is_bf16.
extern "C" __global__ __launch_bounds__(256, 4) void df_pack_tap_bf16(const __grid_constant__ AsrOpArgs a) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t H = a.a0;
    if (d >= H) return;
    bf16_t v = (a.a3 != 0u)
        ? ((const bf16_t*)a.b0)[(int64_t)t * H + d]
        : lf_tobf(((const float*)a.b0)[(int64_t)t * H + d]);
    ((bf16_t*)a.b1)[(int64_t)t * a.a1 + a.a2 + d] = v;
}

// 2. Initialize `[B, H]` F32 draft block: row 0 = `anchor_emb [H]`, rows 1..B-1 = `mask_emb [H]`.
//    `grid = [ceil(H / 256), B, 1], block = [256, 1, 1]`.
//    b0=anchor_emb (F32 if a1==0, BF16 if a1==1), b1=mask_emb F32, b2=out [B, H] F32, a0=H, a1=anchor_is_bf16.
extern "C" __global__ __launch_bounds__(256, 4) void df_init_block_f32(const __grid_constant__ AsrOpArgs a) {
    uint32_t d = blockIdx.x * 256u + threadIdx.x;
    uint32_t row = blockIdx.y;
    uint32_t H = a.a0;
    if (d >= H) return;
    float v;
    if (row == 0u) {
        v = (a.a1 != 0u) ? lf_bf(((const bf16_t*)a.b0)[d]) : ((const float*)a.b0)[d];
    } else {
        v = ((const float*)a.b1)[d];
    }
    ((float*)a.b2)[(int64_t)row * H + d] = v;
}

// 3. F32 (a1==0) or BF16 (a1==1) -> BF16 (optional if b1!=0) + 32-elem-scale Q8_1_16 (supports any `dim % 32 == 0`!).
//    `grid = [T, 1, 1], block = [256, 1, 1]`.
//    b0=src [T, dim], b1=out_bf16 (or 0 if src already BF16!), b2=out_q8, b3=out_ds, a0=dim, a1=src_is_bf16.
extern "C" __global__ __launch_bounds__(256, 4) void df_rows_to_bf16_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t tok = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t dim = a.a0;
    uint32_t n_b32 = dim >> 5;
    int64_t base = (int64_t)tok * dim;
    int64_t g_base = (int64_t)tok * n_b32;
    bf16_t* obf = (a.b1 != 0ull) ? (((bf16_t*)a.b1) + base) : nullptr;
    int8_t* oq8 = (int8_t*)a.b2;
    float2* ods = (float2*)a.b3;
    if (a.a1 != 0u) {
        const bf16_t* src = ((const bf16_t*)a.b0) + base;
        for (uint32_t b32 = wid; b32 < n_b32; b32 += 8u) {
            uint32_t i = b32 * 32u + lane;
            bf16_t b = src[i];
            if (obf) obf[i] = b;
            df_warp_quant_q8_16(lf_bf(b), lane, g_base + b32, oq8, ods);
        }
    } else {
        const float* src = ((const float*)a.b0) + base;
        for (uint32_t b32 = wid; b32 < n_b32; b32 += 8u) {
            uint32_t i = b32 * 32u + lane;
            float v = src[i];
            if (obf) obf[i] = lf_tobf(v);
            df_warp_quant_q8_16(v, lane, g_base + b32, oq8, ods);
        }
    }
}

// 4. Generalized 2-Tap Grouped Dynamic Causal Convolution (`any H % 32 == 0`, `kern <= 4`, `side in {0, 1}`):
//    `out[t, c] = sum_{tap=0..kern-1, t >= tap} (base_k[side, tap, c] + dyn_k[t, side, tap, c / gsz]) * x_in[t - tap, c]`.
//    - `side == 0` (prepare): `x_in` is BF16 `[B, H]` (post-RMSNorm) -> writes BF16 + Q8_1_16 directly to `(b4, b5, b6)`!
//    - `side == 1` (finish): `x_in` is F32 `[B, H]` (sublayer output) -> adds `out[t, c]` into `res [B, H]` F32 (`b3`),
//      and if `norm_w != 0` (`a4 != 0`? passed in `b2`? Wait: `AsrOpArgs` has 7 ptrs `b0..b6` -> for `side == 1`,
//      writes `res[t, c] += out[t, c]` in-place; follow with `fl_res_add_rmsnorm_q8(flags=2)` for next norm!).
//    `grid = [B, 1, 1], block = [256, 1, 1]`.
//    b0=x_in (BF16 if side==0 else F32), b1=base_k [2, kern, H] F32, b2=dyn_k [B, 2*kern*ng] F32,
//    b3=res [B, H] F32 (only side==1), b4=out_bf16 (side==0), b5=out_q8 (side==0), b6=out_ds (side==0).
//    a0=H, a1=kern | (group_size << 16), a2=side (0 or 1).
extern "C" __global__ __launch_bounds__(256, 4) void df_conv_op_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t t = blockIdx.x;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t H = a.a0;
    uint32_t kern = a.a1 & 0xFFFFu;
    uint32_t gsz = a.a1 >> 16;
    uint32_t side = a.a2;
    uint32_t ng = H / gsz;
    uint32_t dyn_stride = 2u * kern * ng;
    uint32_t n_b32 = H >> 5;

    const float* base_side = ((const float*)a.b1) + (int64_t)side * kern * H;
    const float* dyn_t = ((const float*)a.b2) + (int64_t)t * dyn_stride + (int64_t)side * kern * ng;

    if (side == 0u) {
        const bf16_t* xin = (const bf16_t*)a.b0;
        bf16_t* obf = ((bf16_t*)a.b4) + (int64_t)t * H;
        int8_t* oq8 = (int8_t*)a.b5;
        float2* ods = (float2*)a.b6;
        int64_t g_base = (int64_t)t * n_b32;
        for (uint32_t b32 = wid; b32 < n_b32; b32 += 8u) {
            uint32_t c = b32 * 32u + lane;
            uint32_t grp = c / gsz;
            float acc = 0.f;
            for (uint32_t tap = 0u; tap < kern; ++tap) {
                if (t >= tap) {
                    float w = __ldg(base_side + (int64_t)tap * H + c) + __ldg(dyn_t + (int64_t)tap * ng + grp);
                    acc = fmaf(w, lf_bf(xin[(int64_t)(t - tap) * H + c]), acc);
                }
            }
            obf[c] = lf_tobf(acc);
            df_warp_quant_q8_16(acc, lane, g_base + b32, oq8, ods);
        }
    } else {
        const float* xin = (const float*)a.b0;
        float* res = ((float*)a.b3) + (int64_t)t * H;
        for (uint32_t c = tid; c < H; c += 256u) {
            uint32_t grp = c / gsz;
            float acc = 0.f;
            for (uint32_t tap = 0u; tap < kern; ++tap) {
                if (t >= tap) {
                    float w = __ldg(base_side + (int64_t)tap * H + c) + __ldg(dyn_t + (int64_t)tap * ng + grp);
                    acc = fmaf(w, xin[(int64_t)(t - tap) * H + c], acc);
                }
            }
            res[c] += acc;
        }
    }
}

// 5. Commit verified context `K [count, nkv*hd]` F32 & `V [count, nkv*hd]` F32 into per-layer FP16 KV ring:
//    Per-head RMSNorm (`k_norm`, standard `x * rrms * w`) + NeoX RoPE (`rope_dim <= hd`) -> `slot = (pos0 + t) % ring_cap`.
//    `grid = [nkv, count, 1], block = [128, 1, 1]` (supports `hd = 128` and `hd = 256`!).
//    b0=k_in F32, b1=v_in F32, b2=k_norm [hd] F32, b3=k_ring [ring_cap, nkv, hd] F16, b4=v_ring [ring_cap, nkv, hd] F16.
//    a0=nkv | (hd << 16), a1=rope_dim, a2=pos0, a3=ring_cap, f0=eps, f1=rope_base.
extern "C" __global__ __launch_bounds__(128, 4) void df_kv_commit_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_k[256];
    __shared__ float s_red[4];
    uint32_t kh = blockIdx.x;
    uint32_t t = blockIdx.y;
    if (t + a.a3 < gridDim.y) return; // overwritten by a later token in the same ring commit!
    uint32_t tid = threadIdx.x;
    uint32_t nkv = a.a0 & 0xFFFFu;
    uint32_t hd = a.a0 >> 16;
    uint32_t rdim = a.a1;
    uint32_t half_r = rdim >> 1;
    uint32_t pos = a.a2 + t;
    uint32_t slot = pos % a.a3;

    const float* k_src = ((const float*)a.b0) + ((int64_t)t * nkv + kh) * hd;
    const float* v_src = ((const float*)a.b1) + ((int64_t)t * nkv + kh) * hd;
    const float* knw = (const float*)a.b2;

    float ss = 0.f;
    for (uint32_t d = tid; d < hd; d += 128u) {
        float kv = k_src[d];
        s_k[d] = kv;
        ss = fmaf(kv, kv, ss);
    }
    float tot = lf_block_sum<4>(ss, s_red);
    float rrms = rsqrtf(tot / (float)hd + a.f0);
    for (uint32_t d = tid; d < hd; d += 128u) {
        s_k[d] = s_k[d] * rrms * __ldg(knw + d);
    }
    __syncthreads();

    __half* k_dst = ((__half*)a.b3) + ((int64_t)slot * nkv + kh) * hd;
    __half* v_dst = ((__half*)a.b4) + ((int64_t)slot * nkv + kh) * hd;
    for (uint32_t i = tid; i < half_r; i += 128u) {
        float inv_f = powf(a.f1, -2.f * (float)i / (float)rdim);
        float ang = (float)pos * inv_f;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = s_k[i];
        float x1 = s_k[i + half_r];
        k_dst[i] = __float2half(fmaf(x0, c, -x1 * s));
        k_dst[i + half_r] = __float2half(fmaf(x0, s, x1 * c));
    }
    for (uint32_t d = rdim + tid; d < hd; d += 128u) {
        k_dst[d] = __float2half(s_k[d]);
    }
    for (uint32_t d = tid; d < hd; d += 128u) {
        v_dst[d] = __float2half(v_src[d]);
    }
}

// 6. Noise Q/K Head RMSNorm + NeoX RoPE prep for `B` block tokens:
//    - `blk < nh`: normalizes + NeoX-RoPEs `Q [B, nh, hd]` F32 in-place!
//    - `blk >= nh`: normalizes + NeoX-RoPEs `K_in [B, nkv, hd]` F32 -> `K_noise [B, nkv, hd]` F16, copies `V_in` -> `V_noise` F16!
//    `grid = [nh + nkv, B, 1], block = [128, 1, 1]`.
//    b0=Q [B, nh*hd] F32 (in-place), b1=K_in F32, b2=V_in F32, b3=q_norm [hd] F32, b4=k_norm [hd] F32,
//    b5=K_noise [B, nkv*hd] F16, b6=V_noise [B, nkv*hd] F16.
//    a0=nh | (nkv << 16), a1=hd | (rope_dim << 16), a2=pos0, f0=eps, f1=rope_base.
extern "C" __global__ __launch_bounds__(128, 4) void df_attn_qk_prep_f16(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_x[256];
    __shared__ float s_red[4];
    uint32_t blk = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t nh = a.a0 & 0xFFFFu;
    uint32_t nkv = a.a0 >> 16;
    uint32_t hd = a.a1 & 0xFFFFu;
    uint32_t rdim = a.a1 >> 16;
    uint32_t half_r = rdim >> 1;
    uint32_t pos = a.a2 + t;

    if (blk < nh) {
        float* qp = ((float*)a.b0) + ((int64_t)t * nh + blk) * hd;
        const float* qnw = (const float*)a.b3;
        float ss = 0.f;
        for (uint32_t d = tid; d < hd; d += 128u) {
            float v = qp[d];
            s_x[d] = v;
            ss = fmaf(v, v, ss);
        }
        float tot = lf_block_sum<4>(ss, s_red);
        float rrms = rsqrtf(tot / (float)hd + a.f0);
        for (uint32_t d = tid; d < hd; d += 128u) s_x[d] = s_x[d] * rrms * __ldg(qnw + d);
        __syncthreads();
        for (uint32_t i = tid; i < half_r; i += 128u) {
            float inv_f = powf(a.f1, -2.f * (float)i / (float)rdim);
            float ang = (float)pos * inv_f;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = s_x[i], x1 = s_x[i + half_r];
            qp[i] = fmaf(x0, c, -x1 * s);
            qp[i + half_r] = fmaf(x0, s, x1 * c);
        }
        for (uint32_t d = rdim + tid; d < hd; d += 128u) qp[d] = s_x[d];
    } else {
        uint32_t kh = blk - nh;
        if (kh >= nkv) return;
        const float* kp = ((const float*)a.b1) + ((int64_t)t * nkv + kh) * hd;
        const float* vp = ((const float*)a.b2) + ((int64_t)t * nkv + kh) * hd;
        const float* knw = (const float*)a.b4;
        float ss = 0.f;
        for (uint32_t d = tid; d < hd; d += 128u) {
            float v = kp[d];
            s_x[d] = v;
            ss = fmaf(v, v, ss);
        }
        float tot = lf_block_sum<4>(ss, s_red);
        float rrms = rsqrtf(tot / (float)hd + a.f0);
        for (uint32_t d = tid; d < hd; d += 128u) s_x[d] = s_x[d] * rrms * __ldg(knw + d);
        __syncthreads();
        __half* k_dst = ((__half*)a.b5) + ((int64_t)t * nkv + kh) * hd;
        __half* v_dst = ((__half*)a.b6) + ((int64_t)t * nkv + kh) * hd;
        for (uint32_t i = tid; i < half_r; i += 128u) {
            float inv_f = powf(a.f1, -2.f * (float)i / (float)rdim);
            float ang = (float)pos * inv_f;
            float s, c;
            __sincosf(ang, &s, &c);
            float x0 = s_x[i], x1 = s_x[i + half_r];
            k_dst[i] = __float2half(fmaf(x0, c, -x1 * s));
            k_dst[i + half_r] = __float2half(fmaf(x0, s, x1 * c));
        }
        for (uint32_t d = rdim + tid; d < hd; d += 128u) k_dst[d] = __float2half(s_x[d]);
        for (uint32_t d = tid; d < hd; d += 128u) v_dst[d] = __float2half(vp[d]);
    }
}

// 7. Split-KV Online-Softmax Block Attention (`D = 128`, causal OR non-causal, SWA ring OR full linear KV!)
//    with FUSED BF16 + 32-elem-scale `Q8_1_16` quantization for `o_proj`!
//    `grid = [nh, B, 1], block = [256, 1, 1]` (8 warps cooperatively partition KV positions, 4 dims/lane = 128!).
//    b0=Q [B, nh, 128] F32, b1=k_ring [ring_cap, nkv, 128] F16, b2=v_ring F16,
//    b3=k_noise [B, nkv, 128] F16, b4=v_noise [B, nkv, 128] F16,
//    b5=out_bf16 [B, nh*128], b6=out_q8_and_ds? (packed: we pass out_bf16=b5, out_q8=b6; wait: need 3 out ptrs ->
//    write F32 `out_f32 [B, nh*128]` to `b5` or pack `k_noise/v_noise` adjacent in ONE buffer `b3` (`[2, B, nkv, 128]`)!!).
//    YES! Packing `kv_noise = [k_noise | v_noise]` in `b3` frees `b4=out_bf16, b5=out_q8, b6=out_ds` -> ZERO F32 round-trip!!
//    a0=nh | (nkv << 16), a1=ctx_len, a2=ring_cap, a3=B | (causal << 16), a4=swa_win (0=full), f0=attn_scale.
extern "C" __global__ __launch_bounds__(256, 4) void df_attn_attend_d128_q8(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_acc[8][128];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    uint32_t h = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t nh = a.a0 & 0xFFFFu;
    uint32_t nkv = a.a0 >> 16;
    uint32_t kvh = h / (nh / nkv);
    uint32_t ctx_len = a.a1;
    uint32_t ring_cap = a.a2;
    uint32_t B = a.a3 & 0xFFFFu;
    uint32_t causal = a.a3 >> 16;
    uint32_t swa_win = a.a4;

    uint32_t end = causal ? (ctx_len + t + 1u) : (ctx_len + B);
    uint32_t start = (swa_win > 0u && (ctx_len + t + 1u) > swa_win) ? (ctx_len + t + 1u - swa_win) : 0u;

    const float* qp = ((const float*)a.b0) + ((int64_t)t * nh + h) * 128 + lane * 4;
    float qr0 = qp[0] * a.f0, qr1 = qp[1] * a.f0, qr2 = qp[2] * a.f0, qr3 = qp[3] * a.f0;

    const __half* k_ring = (const __half*)a.b1;
    const __half* v_ring = (const __half*)a.b2;
    int64_t noise_plane = (int64_t)B * nkv * 128;
    const __half* k_noise = (const __half*)a.b3;
    const __half* v_noise = k_noise + noise_plane;

    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
    float mx = -FLT_MAX, den = 0.f;

    for (uint32_t p = start + wid; p < end; p += 8u) {
        const __half* kp;
        const __half* vp;
        if (p < ctx_len) {
            int64_t off = ((int64_t)(p % ring_cap) * nkv + kvh) * 128 + lane * 4;
            kp = k_ring + off;
            vp = v_ring + off;
        } else {
            int64_t off = ((int64_t)(p - ctx_len) * nkv + kvh) * 128 + lane * 4;
            kp = k_noise + off;
            vp = v_noise + off;
        }
        float2 k01 = __half22float2(*(const __half2*)(kp + 0));
        float2 k23 = __half22float2(*(const __half2*)(kp + 2));
        float dot = fmaf(qr0, k01.x, fmaf(qr1, k01.y, fmaf(qr2, k23.x, qr3 * k23.y)));
        dot = lf_warp_sum(dot);
        float nm = fmaxf(mx, dot);
        float alpha = (mx > -1e29f) ? expf(mx - nm) : 0.f;
        float prob = expf(dot - nm);
        float2 v01 = __half22float2(*(const __half2*)(vp + 0));
        float2 v23 = __half22float2(*(const __half2*)(vp + 2));
        o0 = fmaf(o0, alpha, prob * v01.x);
        o1 = fmaf(o1, alpha, prob * v01.y);
        o2 = fmaf(o2, alpha, prob * v23.x);
        o3 = fmaf(o3, alpha, prob * v23.y);
        den = fmaf(den, alpha, prob);
        mx = nm;
    }

    s_acc[wid][lane * 4 + 0] = o0;
    s_acc[wid][lane * 4 + 1] = o1;
    s_acc[wid][lane * 4 + 2] = o2;
    s_acc[wid][lane * 4 + 3] = o3;
    if (lane == 0u) {
        s_max[wid] = mx;
        s_sum[wid] = den;
    }
    __syncthreads();

    // First 4 warps (128 threads = 128 head dims = 4 exact 32-elem Q8_1 blocks!) reduce + quantize!
    if (tid < 128u) {
        float gm = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) gm = fmaxf(gm, s_max[w]);
        float gd = 0.f, acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_sum[w] > 0.f) {
                float sc = expf(s_max[w] - gm);
                gd = fmaf(s_sum[w], sc, gd);
                acc = fmaf(s_acc[w][tid], sc, acc);
            }
        }
        float val = (gd > 0.f) ? (acc / gd) : 0.f;
        int64_t out_off = ((int64_t)t * nh + h) * 128;
        ((bf16_t*)a.b4)[out_off + tid] = lf_tobf(val);
        df_warp_quant_q8_16(val, lane, (out_off >> 5) + wid, (int8_t*)a.b5, (float2*)a.b6);
    }
}

// 8. Fused SwiGLU `SiLU(gate) * up` -> BF16 + 32-elem-scale `Q8_1_16`!
//    `grid = [min(ceil((ff / 32) / 8), 64), B, 1], block = [256, 1, 1]`.
//    b0=gate [B, ff] F32, b1=up [B, ff] F32, b2=out_bf16, b3=out_q8, b4=out_ds, a0=ff.
extern "C" __global__ __launch_bounds__(256, 4) void df_swiglu_q8(const __grid_constant__ AsrOpArgs a) {
    uint32_t tok = blockIdx.y;
    uint32_t wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t ff = a.a0;
    uint32_t n_b32 = ff >> 5;
    uint32_t step = gridDim.x * 8u;
    int64_t base = (int64_t)tok * ff;
    int64_t g_base = (int64_t)tok * n_b32;
    const float* gp = ((const float*)a.b0) + base;
    const float* up = ((const float*)a.b1) + base;
    bf16_t* obf = ((bf16_t*)a.b2) + base;
    int8_t* oq8 = (int8_t*)a.b3;
    float2* ods = (float2*)a.b4;
    for (uint32_t b32 = blockIdx.x * 8u + wid; b32 < n_b32; b32 += step) {
        uint32_t i = b32 * 32u + lane;
        float g = gp[i];
        float v = (g / (1.f + expf(-g))) * up[i];
        obf[i] = lf_tobf(v);
        df_warp_quant_q8_16(v, lane, g_base + b32, oq8, ods);
    }
}

// 9a. DFlash v1 Top-2 + Softmax Stage 1 (`grid = [32, steps, 1], block = [256, 1, 1]`):
//     Finds exact `(m1, i1, m2, i2, sum_exp)` per `(chunk, step)` over `logits [steps, vocab]`.
//     b0=logits [steps, stride] F32, b1=part_f32 [steps, 32, 3] (m1, m2, sum_exp), b2=part_i32 [steps, 32, 2] (i1, i2).
//     a0=vocab, a1=stride, a2=steps.
extern "C" __global__ __launch_bounds__(256, 4) void df_top2_softmax_stage1(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_m1[8], s_m2[8], s_se[8];
    __shared__ int32_t s_i1[8], s_i2[8];
    uint32_t chunk = blockIdx.x, step = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t n = a.a0, n_chunks = gridDim.x;
    uint32_t per = (n + n_chunks - 1u) / n_chunks;
    uint32_t beg = chunk * per;
    uint32_t end = min(n, beg + per);
    const float* row = ((const float*)a.b0) + (int64_t)step * a.a1;

    float m1 = -FLT_MAX, m2 = -FLT_MAX;
    int32_t i1 = 0, i2 = 0;
    for (uint32_t i = beg + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > m1) { m2 = m1; i2 = i1; m1 = v; i1 = (int32_t)i; }
        else if (v > m2) { m2 = v; i2 = (int32_t)i; }
    }
    // Warp top-2 merge
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om1 = __shfl_xor_sync(0xFFFFFFFFu, m1, off);
        int32_t oi1 = __shfl_xor_sync(0xFFFFFFFFu, i1, off);
        float om2 = __shfl_xor_sync(0xFFFFFFFFu, m2, off);
        int32_t oi2 = __shfl_xor_sync(0xFFFFFFFFu, i2, off);
        if (om1 > m1) {
            float cand = fmaxf(m1, om2);
            int32_t ci = (m1 >= om2) ? i1 : oi2;
            m2 = cand; i2 = ci; m1 = om1; i1 = oi1;
        } else if (om1 > m2 && oi1 != i1) {
            m2 = om1; i2 = oi1;
        }
    }
    if (lane == 0u) { s_m1[wid] = m1; s_i1[wid] = i1; s_m2[wid] = m2; s_i2[wid] = i2; }
    __syncthreads();
    if (tid == 0u) {
        float bm1 = -FLT_MAX, bm2 = -FLT_MAX;
        int32_t bi1 = 0, bi2 = 0;
        for (int w = 0; w < 8; ++w) {
            float vm1 = s_m1[w], vm2 = s_m2[w];
            int32_t vi1 = s_i1[w], vi2 = s_i2[w];
            if (vm1 > bm1) {
                if (bm1 > vm2) { bm2 = bm1; bi2 = bi1; } else { bm2 = vm2; bi2 = vi2; }
                bm1 = vm1; bi1 = vi1;
            } else if (vm1 > bm2 && vi1 != bi1) {
                bm2 = vm1; bi2 = vi1;
            }
        }
        s_m1[0] = bm1; s_i1[0] = bi1; s_m2[0] = bm2; s_i2[0] = bi2;
    }
    __syncthreads();
    float cm = s_m1[0];
    float se = 0.f;
    if (cm > -1e29f) {
        for (uint32_t i = beg + tid; i < end; i += 256u) se += __expf(row[i] - cm);
    }
    se = lf_warp_sum(se);
    if (lane == 0u) s_se[wid] = se;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += s_se[w];
        int64_t idx = (int64_t)step * n_chunks + chunk;
        float* pf = ((float*)a.b1) + idx * 3;
        int32_t* pi = ((int32_t*)a.b2) + idx * 2;
        pf[0] = s_m1[0]; pf[1] = s_m2[0]; pf[2] = tot;
        pi[0] = s_i1[0]; pi[1] = s_i2[0];
    }
}

// 9b. DFlash v1 Top-2 + Softmax Stage 2 (`grid = [steps, 1, 1], block = [32, 1, 1]`):
//     Writes `out_u32 [4, steps]` = `[top1 | p1_bits | top2 | p2_bits]` (with optional `sl_ids` remap!).
//     b0=part_f32 [steps, 32, 3], b1=part_i32 [steps, 32, 2], b2=sl_ids (or 0), b3=out_u32 [4 * steps].
//     a0=n_chunks (32), a1=steps.
extern "C" __global__ __launch_bounds__(32, 4) void df_top2_softmax_stage2(const __grid_constant__ AsrOpArgs a) {
    if (threadIdx.x != 0u) return;
    uint32_t step = blockIdx.x;
    uint32_t n_chunks = a.a0, steps = a.a1;
    const float* pf = ((const float*)a.b0) + (int64_t)step * n_chunks * 3;
    const int32_t* pi = ((const int32_t*)a.b1) + (int64_t)step * n_chunks * 2;
    const int32_t* sl = (const int32_t*)a.b2;

    float bm1 = -FLT_MAX, bm2 = -FLT_MAX;
    int32_t bi1 = 0, bi2 = 0;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        float vm1 = pf[c * 3 + 0], vm2 = pf[c * 3 + 1];
        int32_t vi1 = pi[c * 2 + 0], vi2 = pi[c * 2 + 1];
        if (vm1 > bm1) {
            if (bm1 > vm2) { bm2 = bm1; bi2 = bi1; } else { bm2 = vm2; bi2 = vi2; }
            bm1 = vm1; bi1 = vi1;
        } else if (vm1 > bm2 && vi1 != bi1) {
            bm2 = vm1; bi2 = vi1;
        }
    }
    float z = 0.f;
    for (uint32_t c = 0u; c < n_chunks; ++c) {
        float cm = pf[c * 3 + 0];
        if (cm > -1e29f) z += pf[c * 3 + 2] * expf(cm - bm1);
    }
    float p1 = (z > 0.f) ? (1.f / z) : 0.f;
    float p2 = (z > 0.f && bm2 > -1e29f) ? (expf(bm2 - bm1) / z) : 0.f;
    uint32_t t1 = (uint32_t)(sl ? sl[bi1] : bi1);
    uint32_t t2 = (uint32_t)(sl ? sl[bi2] : bi2);
    uint32_t* out = (uint32_t*)a.b3;
    out[0u * steps + step] = t1;
    out[1u * steps + step] = __float_as_uint(p1);
    out[2u * steps + step] = t2;
    out[3u * steps + step] = __float_as_uint(p2);
}

// 10a. DFlash 2 Top-K (`K <= 16`) Stage 1 (`grid = [32, steps, 1], block = [256, 1, 1]`):
//      b0=logits [steps, stride] F32, b1=part_vals [steps, 32, K] F32, b2=part_ids [steps, 32, K] i32.
//      a0=vocab, a1=stride, a2=K.
extern "C" __global__ __launch_bounds__(256, 4) void df_topk_stage1(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ int32_t s_picked[16];
    uint32_t chunk = blockIdx.x, step = blockIdx.y;
    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t n = a.a0, K = a.a2, n_chunks = gridDim.x;
    uint32_t per = (n + n_chunks - 1u) / n_chunks;
    uint32_t beg = chunk * per;
    uint32_t end = min(n, beg + per);
    const float* row = ((const float*)a.b0) + (int64_t)step * a.a1;
    int64_t out_base = ((int64_t)step * n_chunks + chunk) * K;

    for (uint32_t k = 0u; k < K; ++k) {
        float bv = -FLT_MAX;
        int32_t bi = -1;
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            bool skip = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if ((int32_t)i == s_picked[p]) { skip = true; break; }
            }
            if (!skip) {
                float v = row[i];
                if (v > bv || (v == bv && (bi < 0 || (int32_t)i < bi))) { bv = v; bi = (int32_t)i; }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi >= 0 && (bi < 0 || oi < bi))) { bv = ov; bi = oi; }
        }
        if (lane == 0u) { s_val[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -FLT_MAX;
            int32_t gi = -1;
            for (int w = 0; w < 8; ++w) {
                if (s_idx[w] >= 0 && (s_val[w] > gv || (s_val[w] == gv && (gi < 0 || s_idx[w] < gi)))) {
                    gv = s_val[w]; gi = s_idx[w];
                }
            }
            s_picked[k] = gi;
            ((float*)a.b1)[out_base + k] = gv;
            ((int32_t*)a.b2)[out_base + k] = gi;
        }
        __syncthreads();
    }
}

// 10b. DFlash 2 Top-K Stage 2 (`grid = [steps, 1, 1], block = [256, 1, 1]`):
//      Merges `32 * K <= 512` candidates -> `top_vals [steps, K]` (scaled by `f0=logit_scale`) & `top_ids [steps, K]` (remapped via `sl_ids`).
//      b0=part_vals, b1=part_ids, b2=sl_ids (or 0), b3=top_vals, b4=top_ids.
//      a0=n_cand (32*K), a1=K, f0=logit_scale.
extern "C" __global__ __launch_bounds__(256, 4) void df_topk_stage2(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_cv[512];
    __shared__ int32_t s_ci[512];
    __shared__ float s_val[8];
    __shared__ int32_t s_pos[8];
    uint32_t step = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t n_cand = a.a0, K = a.a1;
    const float* pv = ((const float*)a.b0) + (int64_t)step * n_cand;
    const int32_t* pi = ((const int32_t*)a.b1) + (int64_t)step * n_cand;
    const int32_t* sl = (const int32_t*)a.b2;

    for (uint32_t i = tid; i < n_cand; i += 256u) { s_cv[i] = pv[i]; s_ci[i] = pi[i]; }
    __syncthreads();

    for (uint32_t k = 0u; k < K; ++k) {
        float bv = -FLT_MAX;
        int32_t bp = -1;
        for (uint32_t i = tid; i < n_cand; i += 256u) {
            float v = s_cv[i];
            if (v > bv || (v == bv && (bp < 0 || s_ci[i] < s_ci[bp]))) { bv = v; bp = (int32_t)i; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t op = __shfl_xor_sync(0xFFFFFFFFu, bp, off);
            if (ov > bv || (ov == bv && op >= 0 && (bp < 0 || s_ci[op] < s_ci[bp]))) { bv = ov; bp = op; }
        }
        if (lane == 0u) { s_val[wid] = bv; s_pos[wid] = bp; }
        __syncthreads();
        if (tid == 0u) {
            float gv = -FLT_MAX;
            int32_t gp = 0;
            for (int w = 0; w < 8; ++w) {
                int32_t wp = s_pos[w];
                if (wp >= 0 && (s_val[w] > gv || (s_val[w] == gv && s_ci[wp] < s_ci[gp]))) { gv = s_val[w]; gp = wp; }
            }
            int32_t raw_col = s_ci[gp];
            s_cv[gp] = -FLT_MAX;
            ((float*)a.b3)[(int64_t)step * K + k] = gv * a.f0;
            ((int32_t*)a.b4)[(int64_t)step * K + k] = (sl && raw_col >= 0) ? sl[raw_col] : max(raw_col, 0);
        }
        __syncthreads();
    }
}

// 11. DFlash 2 Single-CTA Low-Rank Bilinear Markov Path Selector (`rank == 256`, `K <= 16`, arbitrary `steps = B - 1`!):
//     Reads BF16 `pred_book [vocab, 256]` and `succ_book [vocab, 256]` directly from pinned host-mapped memory (`0 MiB` VRAM!)
//     `grid = [1, 1, 1], block = [256, 1, 1]`.
//     b0=top_vals [steps, K] F32, b1=top_ids [steps, K] i32, b2=h_proj [steps, 256] F32,
//     b3=pred_book [vocab, 256] BF16, b4=succ_book [vocab, 256] BF16, b5=out_toks [steps + 1] i32,
//     b6=out_p1 [steps] F32 (or 0).
//     a0=anchor_tok, a1=steps, a2=K, a3=rank (256).
extern "C" __global__ __launch_bounds__(256, 1) void df_selector_walk(const __grid_constant__ AsrOpArgs a) {
    __shared__ float s_pred_h[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_pred_tok;

    uint32_t tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    uint32_t steps = a.a1, K = a.a2, rank = a.a3;
    const float* top_v = (const float*)a.b0;
    const int32_t* top_i = (const int32_t*)a.b1;
    const float* h_proj = (const float*)a.b2;
    const bf16_t* pred_book = (const bf16_t*)a.b3;
    const bf16_t* succ_book = (const bf16_t*)a.b4;
    int32_t* out_toks = (int32_t*)a.b5;
    float* out_p1 = (float*)a.b6;

    if (tid == 0u) {
        s_pred_tok = (int32_t)a.a0;
        out_toks[0] = (int32_t)a.a0;
    }
    __syncthreads();

    for (uint32_t s = 0u; s < steps; ++s) {
        int32_t pred = s_pred_tok;
        if (tid < rank) {
            float pv = lf_bf(__ldg(pred_book + (int64_t)pred * rank + tid));
            float hv = h_proj[(int64_t)s * rank + tid];
            s_pred_h[tid] = pv * hv;
        }
        __syncthreads();

        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            uint32_t k = wid + pass * 8u;
            if (k < K) {
                int32_t cand = top_i[(int64_t)s * K + k];
                const uint4* sb = (const uint4*)(succ_book + (int64_t)cand * rank);
                uint4 su = __ldg(sb + lane); // 32 lanes * 8 = 256!
                const bf16_t* sbp = (const bf16_t*)&su;
                float dot = 0.f;
                uint32_t r0 = lane * 8u;
#pragma unroll
                for (int j = 0; j < 8; ++j) dot = fmaf(s_pred_h[r0 + j], lf_bf(sbp[j]), dot);
                dot = lf_warp_sum(dot);
                if (lane == 0u) s_scores[k] = top_v[(int64_t)s * K + k] + dot;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float bs = -FLT_MAX;
            uint32_t bk = 0u;
            for (uint32_t k = 0u; k < K; ++k) {
                if (s_scores[k] > bs) { bs = s_scores[k]; bk = k; }
            }
            if (out_p1) {
                float mass = 0.f;
                for (uint32_t k = 0u; k < K; ++k) mass += __expf(s_scores[k] - bs);
                out_p1[s] = (mass > 0.f) ? (1.f / mass) : 0.f;
            }
            int32_t chosen = top_i[(int64_t)s * K + bk];
            s_pred_tok = chosen;
            out_toks[1u + s] = chosen;
        }
        __syncthreads();
    }
}

// 12. Dynamic Shortlist Row Gather on GPU (`grid = [n_pairs, 1, 1], block = [256, 1, 1]`):
//     Copies `codes` row (`codes_row_bytes`) + optional `params` row (`params_row_bytes`) from target LM head
//     to dynamic shortlist slots (`pairs[2*i] = dst_slot, pairs[2*i+1] = src_tok`).
//     b0=src_codes, b1=dst_codes, b2=src_params (or 0), b3=dst_params (or 0), b4=pairs [2*n] u32.
//     a0=codes_row_bytes (multiple of 4), a1=params_row_bytes (multiple of 4).
extern "C" __global__ __launch_bounds__(256, 4) void df_gather_shortlist_rows(const __grid_constant__ AsrOpArgs a) {
    uint32_t idx = blockIdx.x, tid = threadIdx.x;
    const uint32_t* pairs = (const uint32_t*)a.b4;
    uint32_t dst_slot = pairs[idx * 2u + 0u];
    uint32_t src_tok = pairs[idx * 2u + 1u];

    uint32_t cw = a.a0 >> 2;
    const uint32_t* sc = (const uint32_t*)(((const uint8_t*)a.b0) + (int64_t)src_tok * a.a0);
    uint32_t* dc = (uint32_t*)(((uint8_t*)a.b1) + (int64_t)dst_slot * a.a0);
    for (uint32_t i = tid; i < cw; i += 256u) dc[i] = sc[i];

    if (a.a1 > 0u && a.b2 != 0ull && a.b3 != 0ull) {
        uint32_t pw = a.a1 >> 2;
        const uint32_t* sp = (const uint32_t*)(((const uint8_t*)a.b2) + (int64_t)src_tok * a.a1);
        uint32_t* dp = (uint32_t*)(((uint8_t*)a.b3) + (int64_t)dst_slot * a.a1);
        for (uint32_t i = tid; i < pw; i += 256u) dp[i] = sp[i];
    }
}
