// Native zero-cuBLAS CUDA kernel suite for Meta Muse Glimmer 1.0 / 1.5 (`muse-glimmer`, 30B dense):
// - Embedding lookup + unweighted RMSNorm (`eps = 1e-5`) + `blk.0.attn_norm` -> BF16 + `Q8_1_16`
// - 4-in-1 fused post-norm (`1e-8`) + residual add + optional BF16 DFlash-2 tap + pre-norm (`1e-5`) -> BF16 + `Q8_1_16`
// - Per-head `hd = 128` Q/K RMSNorm + conditional normal interleaved RoPE (`theta = 500000`) + hybrid FP16 SWA / Q8_0 Global KV
// - Tensor-Core `HMMA.16816` GQA-16 (`16 Q : 1 KV`) Split-K decode & block-16 verify + inline `sigmoid(gate)` epilogue
// - Tensor-Core `HMMA.16816` FlashAttention-2 prefill with inline `sigmoid(gate)` + `Q8_1_16` output quant
// - Fused `[gate | up]` / split SwiGLU -> BF16 + `Q8_1_16`
// - Fused `logit_scale` + `softcap * tanhf(x / softcap)` + deterministic lowest-ID tie-breaking 2-stage argmax
#include "qsc_common.cuh"
#include <float.h>

struct GlimmerElemArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    float* h;
    const float* sub_in;
    const float* post_norm_w;
    const float* pre_norm_w;
    bf16_t* taps_bf16;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t m;
    int32_t dim;
    int32_t tap_or_flags;
    int32_t n_taps;
    float post_eps;
    float pre_eps;
};

struct GlimmerAttnArgs {
    float* q_out;
    const float* qkvg_or_q;
    const float* k_in;
    const float* v_in;
    const float* gate_in;
    const float* qk_norms;
    uint32_t* kv_cache;
    float* part_o;
    float2* part_ml;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    const uint32_t* frame;
    int32_t m;
    int32_t layer_slot;
    int32_t kv_len;
    int32_t n_head;
    int32_t n_kv;
    int32_t n_swa;
    int32_t split_k_and_flags;
    int32_t gate_row_stride;
    float eps;
    float rope_base;
    float kq_scale;
    int32_t _pad;
};

struct GlimmerHeadArgs {
    float* logits;
    float* part_vals;
    uint32_t* part_idxs;
    uint32_t* out_ids;
    int32_t m;
    int32_t vocab;
    int32_t num_parts;
    int32_t apply_in_place;
    float logit_scale;
    float softcap;
};

static_assert(sizeof(GlimmerElemArgs) == 104, "GlimmerElemArgs ABI mismatch");
static_assert(sizeof(GlimmerAttnArgs) == 152, "GlimmerAttnArgs ABI mismatch");
static_assert(sizeof(GlimmerHeadArgs) == 56, "GlimmerHeadArgs ABI mismatch");

LF_DEV uint32_t gl_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV uint32_t gl_pack_half2(float x, float y) {
    __half2 h2 = __floats2half2_rn(x, y);
    return *(const uint32_t*)&h2;
}

LF_DEV float2 gl_unpack_half2(uint32_t u) {
    __half2 h2 = *(const __half2*)&u;
    return __half22float2(h2);
}

LF_DEV void gl_warp_store_bf16_q8(
    float raw_v,
    int64_t elem_off,
    int64_t ds16_off,
    bf16_t* dst_bf16,
    int8_t* dst_q8,
    float2* dst_ds
) {
    int lane = (int)threadIdx.x & 31;
    bf16_t b = lf_tobf(raw_v);
    if (dst_bf16) dst_bf16[elem_off + lane] = b;
    if (!dst_q8 || !dst_ds) return;
    float v = lf_bf(b);
    float amax = lf_warp_max(fabsf(v));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    dst_q8[elem_off + lane] = (int8_t)q;
    int s16 = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s16 += __shfl_xor_sync(0xffffffffu, s16, off);
    }
    if (lane == 0) {
        dst_ds[ds16_off] = make_float2(d, d * (float)s16);
    } else if (lane == 16) {
        dst_ds[ds16_off + 1] = make_float2(d, d * (float)s16);
    }
}

LF_DEV void gl_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t + col_off;
        int b_src_base = n << 2;
        float sum0 = 0.f, sum1 = 0.f;
        for (int half_k = 0; half_k < 2; ++half_k) {
            for (int kt_i = 0; kt_i < 4; ++kt_i) {
                uint32_t aw0 = __shfl_sync(0xffffffffu, half_k == 0 ? a[0] : a[2], (g << 2) | kt_i);
                uint32_t aw1 = __shfl_sync(0xffffffffu, half_k == 0 ? a[1] : a[3], (g << 2) | kt_i);
                uint32_t bw  = __shfl_sync(0xffffffffu, half_k == 0 ? b0 : b1, b_src_base | kt_i);
                const bf16_t* a0p = (const bf16_t*)&aw0;
                const bf16_t* a1p = (const bf16_t*)&aw1;
                const bf16_t* bp  = (const bf16_t*)&bw;
                sum0 += lf_bf(a0p[0]) * lf_bf(bp[0]) + lf_bf(a0p[1]) * lf_bf(bp[1]);
                sum1 += lf_bf(a1p[0]) * lf_bf(bp[0]) + lf_bf(a1p[1]) * lf_bf(bp[1]);
            }
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

LF_DEV void gl_ldsm4_k(uint32_t (&r)[4], const bf16_t (&kt)[32][136], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = &kt[key_base + (lm >> 1) * 8 + lr][dim_base + (lm & 1) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)&kt[key_base + g][dim_base + 2 * t];
    r[1] = *(const uint32_t*)&kt[key_base + g][dim_base + 8 + 2 * t];
    r[2] = *(const uint32_t*)&kt[key_base + 8 + g][dim_base + 2 * t];
    r[3] = *(const uint32_t*)&kt[key_base + 8 + g][dim_base + 8 + 2 * t];
#endif
}

LF_DEV void gl_ldsm4_vt(uint32_t (&r)[4], const bf16_t (&vt)[32][136], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = &vt[key_base + (lm & 1) * 8 + lr][dim_base + (lm >> 1) * 8];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = gl_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + g]));
    r[1] = gl_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + g]));
    r[2] = gl_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + 8 + g]));
    r[3] = gl_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + 8 + g]));
#endif
}

LF_DEV void gl_warp_load_kv128_f4(const uint32_t* head_src, int lane, bool kv_q8, float (&out)[4]) {
    if (!kv_q8) {
        uint2 u = __ldg(((const uint2*)head_src) + lane);
        float2 p0 = gl_unpack_half2(u.x);
        float2 p1 = gl_unpack_half2(u.y);
        out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
    } else {
        uint32_t sw = (lane < 2) ? __ldg(head_src + lane) : 0u;
        uint32_t s01 = __shfl_sync(0xffffffffu, sw, 0);
        uint32_t s23 = __shfl_sync(0xffffffffu, sw, 1);
        float2 f01 = gl_unpack_half2(s01);
        float2 f23 = gl_unpack_half2(s23);
        int blk = lane >> 3;
        float d = (blk < 2) ? ((blk == 0) ? f01.x : f01.y) : ((blk == 2) ? f23.x : f23.y);
        uint32_t pk = __ldg(head_src + 2 + lane);
        out[0] = (float)(int8_t)(pk & 0xFFu) * d;
        out[1] = (float)(int8_t)((pk >> 8) & 0xFFu) * d;
        out[2] = (float)(int8_t)((pk >> 16) & 0xFFu) * d;
        out[3] = (float)(int8_t)((pk >> 24) & 0xFFu) * d;
    }
}

LF_DEV void gl_store_kv128(uint32_t* head_dst, float val, int tid, int wid, int lane, bool kv_q8, uint32_t* sm_sc) {
    if (!kv_q8) {
        float peer = __shfl_xor_sync(0xffffffffu, val, 1);
        if ((lane & 1) == 0) {
            head_dst[tid >> 1] = gl_pack_half2(val, peer);
        }
    } else {
        float amax = lf_warp_max(fabsf(val));
        __half dh = __float2half(amax / 127.f);
        float d = __half2float(dh);
        float inv = (d > 0.f) ? (1.f / d) : 0.f;
        int q = max(-127, min(127, __float2int_rn(val * inv)));
        int q1 = __shfl_xor_sync(0xffffffffu, q, 1);
        int q2 = __shfl_xor_sync(0xffffffffu, q, 2);
        int q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
        if ((lane & 3) == 0) {
            uint32_t pk = ((uint32_t)q & 0xFFu)
                        | (((uint32_t)q1 & 0xFFu) << 8)
                        | (((uint32_t)q2 & 0xFFu) << 16)
                        | (((uint32_t)q3 & 0xFFu) << 24);
            head_dst[2 + (tid >> 2)] = pk;
        }
        if (lane == 0) {
            sm_sc[wid] = (uint32_t)__half_as_ushort(dh);
        }
        __syncthreads();
        if (tid == 0) {
            head_dst[0] = sm_sc[0] | (sm_sc[1] << 16);
            head_dst[1] = sm_sc[2] | (sm_sc[3] << 16);
        }
    }
}

// 1. Embedding lookup + unweighted RMSNorm (`pre_eps`) -> `h[M, dim]`, then `blk.0.attn_norm` (`pre_norm_w`, `pre_eps`)
// -> `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [M, 1, 1], block = [256, 1, 1]` (or 512).
extern "C" __global__ __launch_bounds__(512, 3) void gl_embed_unweighted_rmsnorm_prenorm_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    __shared__ float sm[16];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;

    int tok = a.tokens[row];
    const bf16_t* erow = a.embed_w + (int64_t)tok * a.dim;
    float* hrow = a.h + (int64_t)row * a.dim;

    float ss_e = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float v = lf_bf(erow[i]);
        ss_e += v * v;
    }
    ss_e = lf_warp_sum(ss_e);
    if (lane == 0) sm[wid] = ss_e;
    __syncthreads();

    float tot_e = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_e += sm[w];
    float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);

    float ss_h = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float hv = lf_bf(erow[i]) * sc_e;
        hrow[i] = hv;
        ss_h += hv * hv;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm[wid] = ss_h;
    __syncthreads();

    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    int n_b32 = a.dim >> 5;
    int64_t r_elem = (int64_t)row * a.dim;
    int64_t r_ds = (int64_t)row * (a.dim >> 4);
    for (int b32 = wid; b32 < n_b32; b32 += n_warps) {
        int col = b32 * 32 + lane;
        float v = hrow[col] * sc_h * __ldg(a.pre_norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// 2. 4-in-1 Fused Post-Norm (`post_norm_w`, `post_eps = 1e-8`) + Residual Add (`h += y_norm`)
// + Optional BF16 DFlash-2 Tap (`taps_bf16[row, tap_slot, :]` when `tap_or_flags >= 0`)
// + Next Pre-Norm (`pre_norm_w`, `pre_eps = 1e-5`) -> `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [M, 1, 1], block = [256 or 512, 1, 1]`.
extern "C" __global__ __launch_bounds__(512, 3) void gl_postnorm_res_tap_prenorm_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    __shared__ float sm[16];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;

    const float* yrow = a.sub_in + (int64_t)row * a.dim;
    float* hrow = a.h + (int64_t)row * a.dim;

    float ss_y = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float yv = yrow[i];
        ss_y += yv * yv;
    }
    ss_y = lf_warp_sum(ss_y);
    if (lane == 0) sm[wid] = ss_y;
    __syncthreads();

    float tot_y = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_y += sm[w];
    float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

    bool do_tap = (a.tap_or_flags >= 0) && (a.taps_bf16 != nullptr) && (a.tap_or_flags < a.n_taps);
    bf16_t* tap_dst = do_tap
        ? (a.taps_bf16 + ((int64_t)row * a.n_taps + a.tap_or_flags) * a.dim)
        : nullptr;

    float ss_h = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float hv = hrow[i] + yrow[i] * sc_y * __ldg(a.post_norm_w + i);
        hrow[i] = hv;
        if (tap_dst) tap_dst[i] = lf_tobf(hv);
        ss_h += hv * hv;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm[wid] = ss_h;
    __syncthreads();

    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    int n_b32 = a.dim >> 5;
    int64_t r_elem = (int64_t)row * a.dim;
    int64_t r_ds = (int64_t)row * (a.dim >> 4);
    for (int b32 = wid; b32 < n_b32; b32 += n_warps) {
        int col = b32 * 32 + lane;
        float v = hrow[col] * sc_h * __ldg(a.pre_norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// 3. Per-head `hd = 128` Q/K RMSNorm + conditional normal interleaved RoPE (`(2*i, 2*i+1)`, `theta = 500000`)
// + KV cache write (uncompressed FP16 when `kv_q8 == false`, `Q8_0` when `kv_q8 == true`).
// `grid = [n_head + n_kv, M, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_qk_norm_rope_kv(const __grid_constant__ GlimmerAttnArgs a) {
    lf_pdl_wait();
    __shared__ float sm_ss[4];
    __shared__ float sm_vec[128];
    __shared__ uint32_t sm_sc[4];

    int wg = (int)blockIdx.x;
    int tok = (int)blockIdx.y;
    if (tok >= a.m || wg >= a.n_head + a.n_kv) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool use_rope = (a.split_k_and_flags & 0x20000) != 0;
    bool fused = (a.split_k_and_flags & 0x40000) != 0;
    uint32_t pos = a.frame[0] + (uint32_t)tok;

    int q_dim = a.n_head * 128;
    int kv_dim = a.n_kv * 128;
    int qkvg_stride = q_dim + 2 * kv_dim + q_dim;

    if (wg < a.n_head) {
        int h = wg;
        const float* q_src = fused
            ? (a.qkvg_or_q + (int64_t)tok * qkvg_stride + h * 128)
            : (a.qkvg_or_q + ((int64_t)tok * a.n_head + h) * 128);
        float qv = q_src[tid];
        float ss = lf_warp_sum(qv * qv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.eps);
        sm_vec[tid] = qv * sc * __ldg(a.qk_norms + tid);
        __syncthreads();

        float out_q;
        if (use_rope) {
            int pair = tid >> 1;
            float x0 = sm_vec[pair * 2];
            float x1 = sm_vec[pair * 2 + 1];
            float freq = powf(a.rope_base, -(float)(pair * 2) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            out_q = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            out_q = sm_vec[tid];
        }
        a.q_out[((int64_t)tok * a.n_head + h) * 128 + tid] = out_q;
    } else {
        int kh = wg - a.n_head;
        const float* k_src = fused
            ? (a.qkvg_or_q + (int64_t)tok * qkvg_stride + q_dim + kh * 128)
            : (a.k_in + ((int64_t)tok * a.n_kv + kh) * 128);
        const float* v_src = fused
            ? (a.qkvg_or_q + (int64_t)tok * qkvg_stride + q_dim + kv_dim + kh * 128)
            : (a.v_in + ((int64_t)tok * a.n_kv + kh) * 128);

        float kv = k_src[tid];
        float ss = lf_warp_sum(kv * kv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.eps);
        sm_vec[tid] = kv * sc * __ldg(a.qk_norms + 128 + tid);
        __syncthreads();

        float k_rot;
        if (use_rope) {
            int pair = tid >> 1;
            float x0 = sm_vec[pair * 2];
            float x1 = sm_vec[pair * 2 + 1];
            float freq = powf(a.rope_base, -(float)(pair * 2) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            k_rot = sm_vec[tid];
        }
        float vv = v_src[tid];

        int head_u32 = kv_q8 ? 34 : 64;
        int64_t slot_stride = 2LL * a.n_kv * head_u32;
        uint32_t slot = (a.n_swa > 0) ? (pos % (uint32_t)a.kv_len) : pos;
        uint32_t* k_dst = a.kv_cache + ((int64_t)a.layer_slot * a.kv_len + slot) * slot_stride + (int64_t)kh * head_u32;
        uint32_t* v_dst = k_dst + (int64_t)a.n_kv * head_u32;

        gl_store_kv128(k_dst, k_rot, tid, wid, lane, kv_q8, sm_sc);
        __syncthreads();
        gl_store_kv128(v_dst, vv, tid, wid, lane, kv_q8, sm_sc);
    }
    lf_pdl_launch();
}

// 4a. Tensor-Core `HMMA.16816.F32.BF16` GQA-16 (`16 Q : 1 KV`) Split-K Decode & Verify (`M = 1..16`):
// Packs up to `128` queries (`8 tokens x 16 Q-heads`) per CTA so every 32-key KV tile is read ONCE
// across all `16..128` queries on Tensor Cores!
// `grid = [ceil(M / toks_per_cta), n_kv, split_k], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 1) void gl_attn_gqa16_tc_part(const __grid_constant__ GlimmerAttnArgs a) {
    lf_pdl_wait();
    union SharedPart {
        struct {
            bf16_t k[32][136];
            bf16_t v[32][136];
        } kv;
        float out[16][132]; // 16 rows staged per warp pass (8.25 KiB) -> 100% coalesced FP32 part_o stores!
    };
    __shared__ __align__(128) SharedPart sm;

    int kh = (int)blockIdx.y;
    int sk = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (kh >= a.n_kv || sk >= split_k || a.m <= 0) { lf_pdl_launch(); return; }

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= a.m) { lf_pdl_launch(); return; }
    int n_toks = min(toks_per_cta, a.m - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int base_pos = (int)a.frame[0] + tok_base;

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo_all = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi_all = q_pos_max;
    int total_keys = k_hi_all - k_lo_all + 1;
    int n_tiles = (total_keys + 31) >> 5;
    int t_per = (n_tiles + split_k - 1) / split_k;
    int t_lo = sk * t_per;
    int t_hi = min(n_tiles, t_lo + t_per);

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;

    if (t_lo >= t_hi) {
        if (t == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = (r == 0) ? q_idx_a : q_idx_b;
                if (qi < total_q) {
                    int tok_i = tok_base + (qi / group);
                    int head_i = kh * group + (qi % group);
                    int64_t pidx = ((int64_t)tok_i * split_k + sk) * a.n_head + head_i;
                    a.part_ml[pidx] = make_float2(-INFINITY, 0.f);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    int k_lo = k_lo_all + t_lo * 32;
    int k_hi = min(k_hi_all, k_lo_all + t_hi * 32 - 1);

    int q_pos_a = base_pos + (q_idx_a / group);
    int q_pos_b = base_pos + (q_idx_b / group);
    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf[8][4];
    {
        int q_tok_a = q_pos_a - base_pos;
        int q_hd_a  = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_pos_b - base_pos;
        int q_hd_b  = kh * group + (q_idx_b - q_tok_b * group);
        const float* qr_a = (q_idx_a < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            qf[ks][0] = qr_a ? gl_pack_bf16x2(qr_a[d0], qr_a[d0 + 1]) : 0u;
            qf[ks][1] = qr_b ? gl_pack_bf16x2(qr_b[d0], qr_b[d0 + 1]) : 0u;
            qf[ks][2] = qr_a ? gl_pack_bf16x2(qr_a[d1], qr_a[d1 + 1]) : 0u;
            qf[ks][3] = qr_b ? gl_pack_bf16x2(qr_b[d1], qr_b[d1 + 1]) : 0u;
        }
    }

    int head_u32 = kv_q8 ? 34 : 64;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kh * head_u32;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kh) * head_u32;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            int kp = k0 + kr;
            if (kp <= k_hi) {
                int slot = (a.n_swa > 0) ? (kp % a.kv_len) : kp;
                int64_t off = (int64_t)slot * slot_stride;
                float kf[4], vf[4];
                gl_warp_load_kv128_f4(k_layer + off, lane, kv_q8, kf);
                gl_warp_load_kv128_f4(v_layer + off, lane, kv_q8, vf);
                *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(gl_pack_bf16x2(kf[0], kf[1]), gl_pack_bf16x2(kf[2], kf[3]));
                *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(gl_pack_bf16x2(vf[0], vf[1]), gl_pack_bf16x2(vf[2], vf[3]));
            } else {
                *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(0u, 0u);
                *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if (wid * 16 < total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k, 16 * np, 16 * ks);
                    gl_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                    gl_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < total_q) && (k0 + 31 <= k_hi) && (k0 + 31 <= q_pos_min)
                && (a.n_swa <= 0 || (q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= q_sc; s[nt][1] *= q_sc; s[nt][2] *= q_sc; s[nt][3] *= q_sc;
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                bool qv_a = (q_idx_a < total_q);
                bool qv_b = (q_idx_b < total_q);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qpos = (r == 0) ? q_pos_a : q_pos_b;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        bool valid = qok && (kp <= k_hi) && (kp <= qpos) && (a.n_swa <= 0 || (qpos - kp < a.n_swa));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            float val = s[nt][c] * q_sc;
                            s[nt][c] = val;
                            m_tile[r] = fmaxf(m_tile[r], val);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float m_new = fmaxf(M[r], m_tile[r]);
                if (m_new > -FLT_MAX) {
                    float alpha = (M[r] == -FLT_MAX) ? 0.f : exp2f(M[r] - m_new);
                    l[r] *= alpha;
#pragma unroll
                    for (int dp = 0; dp < 16; ++dp) {
                        o[dp][2 * r + 0] *= alpha;
                        o[dp][2 * r + 1] *= alpha;
                    }
                    M[r] = m_new;
                }
            }
            float p_sum[2] = {0.f, 0.f};
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float p0 = exp2f(s[nt][0] - M[0]);
                    float p1 = exp2f(s[nt][1] - M[0]);
                    float p2 = exp2f(s[nt][2] - M[1]);
                    float p3 = exp2f(s[nt][3] - M[1]);
                    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
                    p_sum[0] += p0 + p1;
                    p_sum[1] += p2 + p3;
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int r = c >> 1;
                        float sv = s[nt][c];
                        float pv = (sv > -FLT_MAX) ? exp2f(sv - M[r]) : 0.f;
                        s[nt][c] = pv;
                        p_sum[r] += pv;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                l[r] += p_sum[r];
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t pa[4] = {
                    gl_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                    gl_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                    gl_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    gl_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    gl_ldsm4_vt(b, sm.kv.v, 16 * kk, 16 * dp);
                    gl_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                    gl_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    // Stage 16 query rows per warp pass through `sm.out[16][132]` -> 100% coalesced FP32 writes to `part_o`!
    for (int w_pass = 0; w_pass < 8; ++w_pass) {
        if (w_pass * 16 >= total_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < total_q) {
                    if (t == 0) {
                        int tok_i = tok_base + (qi / group);
                        int head_i = kh * group + (qi % group);
                        int64_t pidx = ((int64_t)tok_i * split_k + sk) * a.n_head + head_i;
                        a.part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                    }
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int d = 8 * nt + 2 * t;
                        sm.out[local_r][d]     = o[nt][2 * r + 0];
                        sm.out[local_r][d + 1] = o[nt][2 * r + 1];
                    }
                }
            }
        }
        __syncthreads();
        for (int lr = wid; lr < 16; lr += 8) {
            int qi = w_pass * 16 + lr;
            if (qi < total_q) {
                int tok_i = tok_base + (qi / group);
                int head_i = kh * group + (qi % group);
                int64_t pidx = ((int64_t)tok_i * split_k + sk) * a.n_head + head_i;
                float* dst = a.part_o + pidx * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    dst[b32 * 32 + lane] = sm.out[lr][b32 * 32 + lane];
                }
            }
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// 4b. Combine Split-K partials (`part_o`, `part_ml`), multiply inline by `sigmoid(gate)`,
// and write `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`) — zero separate `attn_gate` kernel!
// `grid = [n_head, M, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_attn_reduce_gate_q8(const __grid_constant__ GlimmerAttnArgs a) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3

    float m_tot = -INFINITY;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 ml = a.part_ml[((int64_t)m * split_k + sk) * a.n_head + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.f;
    float o_tot = 0.f;
    if (isfinite(m_tot)) {
        for (int sk = 0; sk < split_k; ++sk) {
            int64_t pidx = ((int64_t)m * split_k + sk) * a.n_head + h;
            float2 ml = a.part_ml[pidx];
            if (ml.y > 0.f) {
                float w = expf(ml.x - m_tot);
                l_tot += ml.y * w;
                o_tot += a.part_o[pidx * 128 + tid] * w;
            }
        }
    }
    float sdpa = (l_tot > 0.f) ? (o_tot / l_tot) : 0.f;
    float gv = __ldg(a.gate_in + (int64_t)m * a.gate_row_stride + h * 128 + tid);
    float gated = sdpa / (1.f + expf(-gv));

    int64_t h_off = ((int64_t)m * a.n_head + h) * 128;
    gl_warp_store_bf16_q8(
        gated,
        h_off + wid * 32,
        ((int64_t)m * a.n_head + h) * 8 + wid * 2,
        a.out_bf16,
        a.out_q8,
        a.out_ds
    );
    lf_pdl_launch();
}

// 5. GQA-Grouped FlashAttention-2 Tensor-Core (`HMMA.16816.F32.BF16`) Prefill (`M > 16`)
// with inline `sigmoid(gate)` epilogue + `out_bf16` & `Q8_1_16` (`17.4 KiB` SMEM -> `5+ CTAs/SM`, `STACK:0`!).
// `grid = [ceil(M / toks_per_cta), n_kv, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 1) void gl_attn_prefill_tc(const __grid_constant__ GlimmerAttnArgs a) {
    union SharedFa2 {
        struct {
            bf16_t k[32][136];
            bf16_t v[32][136];
        } kv;
        float out[16][132];
    };
    __shared__ __align__(128) SharedFa2 sm;

    int kh = (int)blockIdx.y;
    if (kh >= a.n_kv || a.m <= 0) return;

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int base_pos = (int)a.frame[0] + tok_base;

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    int q_pos_a = base_pos + (q_idx_a / group);
    int q_pos_b = base_pos + (q_idx_b / group);
    constexpr float LOG2E = 1.4426950408889634074f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf[8][4];
    {
        int q_tok_a = q_pos_a - base_pos;
        int q_hd_a  = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_pos_b - base_pos;
        int q_hd_b  = kh * group + (q_idx_b - q_tok_b * group);
        const float* qr_a = (q_idx_a < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            qf[ks][0] = qr_a ? gl_pack_bf16x2(qr_a[d0], qr_a[d0 + 1]) : 0u;
            qf[ks][1] = qr_b ? gl_pack_bf16x2(qr_b[d0], qr_b[d0 + 1]) : 0u;
            qf[ks][2] = qr_a ? gl_pack_bf16x2(qr_a[d1], qr_a[d1 + 1]) : 0u;
            qf[ks][3] = qr_b ? gl_pack_bf16x2(qr_b[d1], qr_b[d1 + 1]) : 0u;
        }
    }

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi = q_pos_max;
    int k_slot = (a.n_swa > 0) ? (k_lo % a.kv_len) : k_lo;

    int head_u32 = kv_q8 ? 34 : 64;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kh * head_u32;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kh) * head_u32;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            int kp = k0 + kr;
            if (kp <= k_hi) {
                int slot;
                if (a.n_swa <= 0) {
                    slot = kp;
                } else if (a.kv_len >= 64) {
                    slot = k_slot + kr;
                    if (slot >= a.kv_len) slot -= a.kv_len;
                } else {
                    slot = kp % a.kv_len;
                }
                int64_t off = (int64_t)slot * slot_stride;
                float kf[4], vf[4];
                gl_warp_load_kv128_f4(k_layer + off, lane, kv_q8, kf);
                gl_warp_load_kv128_f4(v_layer + off, lane, kv_q8, vf);
                *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(gl_pack_bf16x2(kf[0], kf[1]), gl_pack_bf16x2(kf[2], kf[3]));
                *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(gl_pack_bf16x2(vf[0], vf[1]), gl_pack_bf16x2(vf[2], vf[3]));
            } else {
                *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(0u, 0u);
                *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(0u, 0u);
            }
        }
        if (a.n_swa > 0 && a.kv_len >= 64) {
            k_slot += 32;
            if (k_slot >= a.kv_len) k_slot -= a.kv_len;
        }
        __syncthreads();

        if (wid * 16 < total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k, 16 * np, 16 * ks);
                    gl_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                    gl_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < total_q) && (k0 + 31 <= q_pos_min)
                && (a.n_swa <= 0 || (q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= q_sc; s[nt][1] *= q_sc; s[nt][2] *= q_sc; s[nt][3] *= q_sc;
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                bool qv_a = (q_idx_a < total_q);
                bool qv_b = (q_idx_b < total_q);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qpos = (r == 0) ? q_pos_a : q_pos_b;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        bool valid = qok && (kp <= qpos) && (a.n_swa <= 0 || (qpos - kp < a.n_swa));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            float val = s[nt][c] * q_sc;
                            s[nt][c] = val;
                            m_tile[r] = fmaxf(m_tile[r], val);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                float m_new = fmaxf(M[r], m_tile[r]);
                if (m_new > -FLT_MAX) {
                    float alpha = (M[r] == -FLT_MAX) ? 0.f : exp2f(M[r] - m_new);
                    l[r] *= alpha;
#pragma unroll
                    for (int dp = 0; dp < 16; ++dp) {
                        o[dp][2 * r + 0] *= alpha;
                        o[dp][2 * r + 1] *= alpha;
                    }
                    M[r] = m_new;
                }
            }
            float p_sum[2] = {0.f, 0.f};
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float p0 = exp2f(s[nt][0] - M[0]);
                    float p1 = exp2f(s[nt][1] - M[0]);
                    float p2 = exp2f(s[nt][2] - M[1]);
                    float p3 = exp2f(s[nt][3] - M[1]);
                    s[nt][0] = p0; s[nt][1] = p1; s[nt][2] = p2; s[nt][3] = p3;
                    p_sum[0] += p0 + p1;
                    p_sum[1] += p2 + p3;
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int r = c >> 1;
                        float sv = s[nt][c];
                        float pv = (sv > -FLT_MAX) ? exp2f(sv - M[r]) : 0.f;
                        s[nt][c] = pv;
                        p_sum[r] += pv;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                l[r] += p_sum[r];
            }
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                uint32_t pa[4] = {
                    gl_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                    gl_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                    gl_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    gl_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    gl_ldsm4_vt(b, sm.kv.v, 16 * kk, 16 * dp);
                    gl_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                    gl_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize in FP32, apply `sigmoid(gate)` inline, and store `out_bf16` + `Q8_1_16`!
    for (int w_pass = 0; w_pass < 8; ++w_pass) {
        if (w_pass * 16 >= total_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < total_q) {
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int d = 8 * nt + 2 * t;
                        sm.out[local_r][d]     = o[nt][2 * r + 0] * inv_l;
                        sm.out[local_r][d + 1] = o[nt][2 * r + 1] * inv_l;
                    }
                }
            }
        }
        __syncthreads();
        for (int lr = wid; lr < 16; lr += 8) {
            int qi = w_pass * 16 + lr;
            if (qi < total_q) {
                int tok_i = tok_base + (qi / group);
                int head_i = kh * group + (qi % group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                const float* gate_h = a.gate_in + (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = __ldg(gate_h + d);
                    float gated = sm.out[lr][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
}

// 6. SwiGLU (`silu(gate) * up`) -> `out_bf16` (for W4A4 `sm_120a` `ffn_down` prefill) + `Q8_1_16` (`out_q8`, `out_ds`).
// Supports fused `[gate | up]` (`tap_or_flags & 1 != 0`, `sub_in` has stride `2 * dim`) or split (`sub_in`, `post_norm_w`).
// `grid = [ceil(dim / 256), M, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_swiglu_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int row = (int)blockIdx.y;
    if (row >= a.m || col >= a.dim) { lf_pdl_launch(); return; }

    int wid = (int)threadIdx.x >> 5;
    int b32 = (int)blockIdx.x * 8 + wid;
    bool fused = (a.tap_or_flags & 1) != 0;
    float gv, uv;
    if (fused) {
        const float* gu = a.sub_in + (int64_t)row * (2 * a.dim);
        gv = gu[col];
        uv = gu[a.dim + col];
    } else {
        gv = a.sub_in[(int64_t)row * a.dim + col];
        uv = a.post_norm_w[(int64_t)row * a.dim + col];
    }
    float sw = (gv / (1.f + expf(-gv))) * uv;
    gl_warp_store_bf16_q8(
        sw,
        (int64_t)row * a.dim + b32 * 32,
        (int64_t)row * (a.dim >> 4) + b32 * 2,
        a.out_bf16,
        a.out_q8,
        a.out_ds
    );
    lf_pdl_launch();
}

// 7a. Stage 1 of `logit_scale` + `softcap * tanhf(x / softcap)` + deterministic lowest-ID tie-breaking argmax.
// `grid = [num_parts, M, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_logit_softcap_argmax(const __grid_constant__ GlimmerHeadArgs a) {
    lf_pdl_wait();
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];

    int part = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    if (row >= a.m || part >= a.num_parts || a.vocab <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int stride = a.num_parts * 256;
    float* lrow = a.logits + (int64_t)row * a.vocab;
    float inv_cap = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (int idx = part * 256 + tid; idx < a.vocab; idx += stride) {
        float v = lrow[idx] * a.logit_scale;
        if (a.softcap > 0.f) {
            v = a.softcap * tanhf(v * inv_cap);
        }
        if (a.apply_in_place != 0) {
            lrow[idx] = v;
        }
        if (v > best_v || (v == best_v && (uint32_t)idx < best_i)) {
            best_v = v;
            best_i = (uint32_t)idx;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < 8) ? sm_v[lane] : -INFINITY;
        uint32_t idx = (lane < 8) ? sm_i[lane] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) {
            int64_t p_off = (int64_t)row * a.num_parts + part;
            a.part_vals[p_off] = v;
            a.part_idxs[p_off] = idx;
        }
    }
    lf_pdl_launch();
}

// 7b. Stage 2 deterministic lowest-ID tie-breaking argmax reduction (`num_parts <= 64` -> `out_ids[M]`).
// `grid = [1, M, 1], block = [64, 1, 1]`.
extern "C" __global__ __launch_bounds__(64, 8) void gl_logit_argmax_stage2(const __grid_constant__ GlimmerHeadArgs a) {
    lf_pdl_wait();
    __shared__ float sm_v[2];
    __shared__ uint32_t sm_i[2];

    int row = (int)blockIdx.y;
    if (row >= a.m || a.num_parts <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..63
    int wid = tid >> 5;         // 0..1
    int lane = tid & 31;

    float v = (tid < a.num_parts) ? a.part_vals[(int64_t)row * a.num_parts + tid] : -INFINITY;
    uint32_t idx = (tid < a.num_parts) ? a.part_idxs[(int64_t)row * a.num_parts + tid] : 0xFFFFFFFFu;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, v, off);
        uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > v || (ov == v && oi < idx)) {
            v = ov;
            idx = oi;
        }
    }
    if (lane == 0) {
        sm_v[wid] = v;
        sm_i[wid] = idx;
    }
    __syncthreads();

    if (tid == 0) {
        float v0 = sm_v[0], v1 = sm_v[1];
        uint32_t i0 = sm_i[0], i1 = sm_i[1];
        if (v1 > v0 || (v1 == v0 && i1 < i0)) {
            i0 = i1;
        }
        a.out_ids[row] = i0;
    }
    lf_pdl_launch();
}
