// Native zero-cuBLAS / zero-NCCL CUDA kernel suite for RecursiveSI Flint v1.1 (`flint`):
// - Host-mapped BF16 embedding lookup, fused residual-add + RMSNorm + inline `Q8_1_16` quant
// - Per-head `hd=128` Q/K RMSNorm + conditional NeoX RoPE + `F16` / `Q8_0` SWA-513 ring & Global NoPE KV store
// - GQA-8 shared-KV Split-K (`SK=16`) decode (`fl_attn_decode_gqa8_part`) + FlashAttention-2 `HMMA.16816` Tensor-Core
//   prefill (`fl_attn_prefill_tc`) with learned `attn_sinks[h]` & fused `Q8_1_16` output quant
// - 256-expert Sigmoid / Softmax top-6 router (`M=1` fused & `M>8` parallel) + vectorized `float4` MoE combine
#include "qsc_common.cuh"

struct FlintElemArgs {
    const int32_t* tokens;
    const bf16_t* embed_w;
    float* h;
    const void* sub_in;
    const float* norm_w;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t m;
    int32_t dim;
    int32_t flags; // bit 0 = sub_in is bf16_t*, bit 1 = skip residual add (RMSNorm only)
    float eps;
};

struct FlintAttnArgs {
    float* q;
    const float* k_in;   // separate K [M, n_kv*128], OR fused QKV [M, (n_head + 2*n_kv)*128] when bit 18 set
    const float* v_in;   // separate V [M, n_kv*128] (unused when bit 18 set)
    const float* qk_norms;
    const float* sinks;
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
    int32_t split_k_and_flags; // [15:0]=split_k, bit 16=kv_q8, bit 17=use_rope, bit 18=fused_qkv
    float eps;
    float rope_base;
    float kq_scale;
};

struct FlintMoeArgs {
    const float* router_logits;
    int32_t* out_ids;
    float* out_weights;
    int32_t* expert_offsets;
    int32_t* dst2src;
    const float* gate_in; // separate gate [M, dim], OR fused [gate; up] [M, 2*dim] when bit 10 set
    const float* up_in;   // separate up [M, dim] (unused when bit 10 set)
    bf16_t* sw_bf16;
    int8_t* sw_q8;
    float2* sw_ds;
    const float* exp_partials;
    const float* sh_down;
    const float* sh_gate_w;
    const bf16_t* sh_input;
    void* h_or_bf16;
    const float* next_norm_w;
    bf16_t* next_bf16;
    int8_t* next_q8;
    float2* next_ds;
    int32_t m;
    int32_t dim;
    int32_t n_experts;
    int32_t top_k;
    int32_t gating_and_flags; // [7:0]=gating_func (1=softmax,2=sigmoid), bit 8=weights_norm, bit 9=write_bf16_partial, bit 10=fused_gu
    float route_scale;
    float eps;
};

static_assert(sizeof(FlintElemArgs) == 80, "FlintElemArgs ABI mismatch");
static_assert(sizeof(FlintAttnArgs) == 136, "FlintAttnArgs ABI mismatch");
static_assert(sizeof(FlintMoeArgs) == 184, "FlintMoeArgs ABI mismatch");

LF_DEV uint32_t fl_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV uint32_t fl_pack_half2(float x, float y) {
    __half2 h2 = __floats2half2_rn(x, y);
    return *(const uint32_t*)&h2;
}

LF_DEV float2 fl_unpack_half2(uint32_t u) {
    __half2 h2 = *(const __half2*)&u;
    return __half22float2(h2);
}

LF_DEV void fl_warp_store_bf16_q8(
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

LF_DEV void fl_mma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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

LF_DEV void fl_ldsm4_k(uint32_t (&r)[4], const bf16_t (&kt)[32][136], int key_base, int dim_base) {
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

LF_DEV void fl_ldsm4_vt(uint32_t (&r)[4], const bf16_t (&vt)[32][136], int key_base, int dim_base) {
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
    r[0] = fl_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + g]));
    r[1] = fl_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + g]));
    r[2] = fl_pack_bf16x2(lf_bf(vt[key_base + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 2 * t + 1][dim_base + 8 + g]));
    r[3] = fl_pack_bf16x2(lf_bf(vt[key_base + 8 + 2 * t][dim_base + 8 + g]), lf_bf(vt[key_base + 8 + 2 * t + 1][dim_base + 8 + g]));
#endif
}

// Warp-coalesced 128-dim KV load (1 warp = 1 KV head slot -> 4 floats/lane at `lane*4 + 0..3`).
LF_DEV void fl_warp_load_kv128_f4(const uint32_t* head_src, int lane, bool kv_q8, float (&out)[4]) {
    if (!kv_q8) {
        uint2 u = __ldg(((const uint2*)head_src) + lane);
        float2 p0 = fl_unpack_half2(u.x);
        float2 p1 = fl_unpack_half2(u.y);
        out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
    } else {
        uint32_t sw = (lane < 2) ? __ldg(head_src + lane) : 0u;
        uint32_t s01 = __shfl_sync(0xffffffffu, sw, 0);
        uint32_t s23 = __shfl_sync(0xffffffffu, sw, 1);
        float2 f01 = fl_unpack_half2(s01);
        float2 f23 = fl_unpack_half2(s23);
        int blk = lane >> 3; // 0..3 (32 dims = 8 lanes per Q8_0 sub-block)
        float d = (blk < 2) ? ((blk == 0) ? f01.x : f01.y) : ((blk == 2) ? f23.x : f23.y);
        uint32_t pk = __ldg(head_src + 2 + lane);
        out[0] = (float)(int8_t)(pk & 0xFFu) * d;
        out[1] = (float)(int8_t)((pk >> 8) & 0xFFu) * d;
        out[2] = (float)(int8_t)((pk >> 16) & 0xFFu) * d;
        out[3] = (float)(int8_t)((pk >> 24) & 0xFFu) * d;
    }
}

// 1. Embedding lookup (`grid = [M, 1, 1], block = [256, 1, 1]`): reads host-mapped BF16 `embed_w` -> F32 `h[M, dim]`.
LF_KERNEL(fl_embed_lookup, FlintElemArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.x;
    if (m >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }
    int tok = a.tokens[m];
    const bf16_t* erow = a.embed_w + (int64_t)tok * a.dim;
    float* hrow = a.h + (int64_t)m * a.dim;
    for (int i = (int)threadIdx.x; i < a.dim; i += 256) {
        hrow[i] = lf_bf(erow[i]);
    }
    lf_pdl_launch();
}

// 2. Optional residual add (`h += sub_in`, F32 or BF16) + RMSNorm(`h`, `norm_w`) -> `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// Supports dynamic `blockDim.x` in `{256, 512, 1024}` (`dim % 32 == 0`), `STACK:0, LOCAL:0`!
// With `1024` threads on `dim = 5120`, each warp handles only 5 blocks of 32 floats (cuts Qwen3.5 norm from 16 us -> ~3.5 us!).
LF_KERNEL(fl_res_add_rmsnorm_q8, FlintElemArgs) {
    lf_pdl_wait();
    __shared__ float sm[32];
    int m = (int)blockIdx.x;
    if (m >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = (int)blockDim.x >> 5;
    int n = a.dim;
    int n_blk32 = n >> 5;
    int64_t base = (int64_t)m * n;
    bool sub_bf16 = (a.flags & 1) != 0;
    bool skip_add = (a.flags & 2) != 0 || (a.sub_in == nullptr);

    float ss = 0.f;
    float* hp = a.h + base;
    int n4 = n >> 2;
    float4* h4 = (float4*)hp;
    if (skip_add) {
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v = h4[i4];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else if (!sub_bf16) {
        const float4* s4 = (const float4*)(((const float*)a.sub_in) + base);
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v = h4[i4];
            float4 sv = __ldg(s4 + i4);
            v.x += sv.x; v.y += sv.y; v.z += sv.z; v.w += sv.w;
            h4[i4] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        const uint2* sb = (const uint2*)(((const bf16_t*)a.sub_in) + base);
        for (int i4 = tid; i4 < n4; i4 += (int)blockDim.x) {
            float4 v = h4[i4];
            uint2 u = __ldg(sb + i4);
            const bf16_t* bp = (const bf16_t*)&u;
            v.x += lf_bf(bp[0]); v.y += lf_bf(bp[1]); v.z += lf_bf(bp[2]); v.w += lf_bf(bp[3]);
            h4[i4] = v;
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }

    ss = lf_warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float tot = (lane < n_warps) ? sm[lane] : 0.f;
    float sc = rsqrtf(lf_warp_sum(tot) / (float)n + a.eps);

    if (a.norm_w != nullptr) {
        int64_t ds_base = (int64_t)m * (n >> 4);
        for (int b32 = wid; b32 < n_blk32; b32 += n_warps) {
            int i = b32 * 32 + lane;
            float y = hp[i] * sc * __ldg(a.norm_w + i);
            fl_warp_store_bf16_q8(y, base + b32 * 32, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
    }
    lf_pdl_launch();
}

// 3. Per-head Q/K RMSNorm (`hd = 128`) + conditional NeoX RoPE + `F16` / `Q8_0` KV store into SWA ring or Global pool.
// Supports both separate `(q, k_in, v_in)` and fused QKV (`bit 18`: `k_in` = `[M, (n_head + 2*n_kv)*128]`, writes Q to `a.q`).
// `grid = [n_head + n_kv, M, 1], block = [128, 1, 1]`.
LF_KERNEL(fl_qk_norm_rope_kv, FlintAttnArgs) {
    lf_pdl_wait();
    __shared__ float sm[4];
    __shared__ float sm_rope[128];
    int wg = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m || wg >= a.n_head + a.n_kv) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    uint32_t pos_phys = a.frame[0] + (uint32_t)m;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool use_rope = (a.split_k_and_flags & 0x20000) != 0;
    bool fused_qkv = (a.split_k_and_flags & 0x40000) != 0;
    bool seg_mode = (a.split_k_and_flags & 0x80000) != 0;
    uint32_t pos_rope = seg_mode ? a.frame[4 + m] : pos_phys;
    bool is_q = (wg < a.n_head);

    float val = 0.f;
    float vv = 0.f;
    if (fused_qkv) {
        int64_t row_off = (int64_t)m * (a.n_head + 2 * a.n_kv) * 128;
        if (is_q) {
            val = a.k_in[row_off + (int64_t)wg * 128 + tid];
        } else {
            int kh = wg - a.n_head;
            val = a.k_in[row_off + (int64_t)(a.n_head + kh) * 128 + tid];
            vv = a.k_in[row_off + (int64_t)(a.n_head + a.n_kv + kh) * 128 + tid];
        }
    } else if (is_q) {
        val = a.q[((int64_t)m * a.n_head + wg) * 128 + tid];
    } else {
        int kh = wg - a.n_head;
        int64_t off = ((int64_t)m * a.n_kv + kh) * 128 + tid;
        val = a.k_in[off];
        vv = a.v_in[off];
    }

    float ss = lf_warp_sum(val * val);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
    __syncthreads();
    val *= sc * a.qk_norms[(is_q ? 0 : 128) + tid];

    if (use_rope) {
        sm_rope[tid] = val;
        __syncthreads();
        int pair = (tid < 64) ? tid : (tid - 64);
        float freq = powf(a.rope_base, -2.f * (float)pair * (1.f / 128.f));
        float ang = (float)pos_rope * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sm_rope[pair];
        float x1 = sm_rope[pair + 64];
        val = (tid < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        __syncthreads();
    }

    if (is_q) {
        a.q[((int64_t)m * a.n_head + wg) * 128 + tid] = val;
        lf_pdl_launch();
        return;
    }

    int kh = wg - a.n_head;
    uint32_t kv_slot = (a.n_swa > 0) ? (pos_phys % (uint32_t)a.kv_len) : pos_phys;
    if (!kv_q8) {
        float kv1 = __shfl_xor_sync(0xffffffffu, val, 1);
        float vv1 = __shfl_xor_sync(0xffffffffu, vv, 1);
        if ((tid & 1) == 0) {
            int64_t slot_stride = 2LL * a.n_kv * 64;
            int64_t base = ((int64_t)a.layer_slot * a.kv_len + kv_slot) * slot_stride;
            a.kv_cache[base + (int64_t)kh * 64 + (tid >> 1)] = fl_pack_half2(val, kv1);
            a.kv_cache[base + (int64_t)(a.n_kv + kh) * 64 + (tid >> 1)] = fl_pack_half2(vv, vv1);
        }
    } else {
        int64_t slot_stride = 2LL * a.n_kv * 34;
        int64_t base = ((int64_t)a.layer_slot * a.kv_len + kv_slot) * slot_stride;
        auto store_q8_head = [&](uint32_t* dst, float v) {
            float amax = lf_warp_max(fabsf(v));
            float d_f16 = __half2float(__float2half(amax / 127.f));
            float inv = (d_f16 > 0.f) ? (1.f / d_f16) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            int q1 = __shfl_xor_sync(0xffffffffu, q, 1);
            int q2 = __shfl_xor_sync(0xffffffffu, q, 2);
            int q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
            if ((lane & 3) == 0) {
                uint32_t pk = ((uint32_t)q & 0xFFu) | (((uint32_t)q1 & 0xFFu) << 8)
                            | (((uint32_t)q2 & 0xFFu) << 16) | (((uint32_t)q3 & 0xFFu) << 24);
                dst[2 + wid * 8 + (lane >> 2)] = pk;
            }
            if (lane == 0) sm[wid] = d_f16;
            __syncthreads();
            if (tid < 2) {
                dst[tid] = fl_pack_half2(sm[tid * 2], sm[tid * 2 + 1]);
            }
            __syncthreads();
        };
        store_q8_head(a.kv_cache + base + (int64_t)kh * 34, val);
        store_q8_head(a.kv_cache + base + (int64_t)(a.n_kv + kh) * 34, vv);
    }
    lf_pdl_launch();
}

LF_DEV float fl_load_kv128(const uint32_t* head_src, int tid, int wid, bool kv_q8) {
    if (!kv_q8) {
        float2 p = fl_unpack_half2(head_src[tid >> 1]);
        return ((tid & 1) != 0) ? p.y : p.x;
    }
    float2 ds = fl_unpack_half2(head_src[wid >> 1]);
    float d = ((wid & 1) != 0) ? ds.y : ds.x;
    uint32_t pk = head_src[2 + (tid >> 2)];
    int8_t q = (int8_t)((pk >> (8 * (tid & 3))) & 0xFFu);
    return (float)q * d;
}

// 4a. Reference per-head Split-K attention (kept for unit-test parity & non-GQA-8 fallback).
// `grid = [n_head, split_k, M], block = [128, 1, 1]`.
LF_KERNEL(fl_attn_splitk_part, FlintAttnArgs) {
    __shared__ float sm[4];
    int h = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || sk >= split_k || m >= a.m) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    uint32_t q_pos = a.frame[0] + (uint32_t)m;
    uint32_t k_min = (a.n_swa > 0 && q_pos + 1u > (uint32_t)a.n_swa) ? (q_pos + 1u - (uint32_t)a.n_swa) : 0u;
    uint32_t total_k = q_pos + 1u - k_min;
    uint32_t per = (total_k + (uint32_t)split_k - 1u) / (uint32_t)split_k;
    uint32_t p_lo = k_min + (uint32_t)sk * per;
    uint32_t p_hi = min(q_pos + 1u, p_lo + per);

    int gqa_rep = a.n_head / a.n_kv;
    int kvh = h / gqa_rep;
    float qv = a.q[((int64_t)m * a.n_head + h) * 128 + tid] * a.kq_scale;

    int head_u32 = kv_q8 ? 34 : 64;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float acc = 0.f;

    for (uint32_t p = p_lo; p < p_hi; ++p) {
        uint32_t slot = (a.n_swa > 0) ? (p % (uint32_t)a.kv_len) : p;
        int64_t off = (int64_t)slot * slot_stride;
        float kv = fl_load_kv128(k_layer + off, tid, wid, kv_q8);
        float prod = lf_warp_sum(qv * kv);
        if (lane == 0) sm[wid] = prod;
        __syncthreads();
        float score = sm[0] + sm[1] + sm[2] + sm[3];
        float m_new = fmaxf(m_max, score);
        float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
        float w = expf(score - m_new);
        float vv = fl_load_kv128(v_layer + off, tid, wid, kv_q8);
        acc = acc * alpha + w * vv;
        l_sum = l_sum * alpha + w;
        m_max = m_new;
        __syncthreads();
    }

    int64_t pidx = ((int64_t)m * split_k + sk) * a.n_head + h;
    a.part_o[pidx * 128 + tid] = acc;
    if (tid == 0) {
        a.part_ml[pidx] = make_float2(m_max, l_sum);
    }
}

// 4b. High-throughput GQA-8 Shared-KV Split-K Decode / Verify (`1 <= m <= 8`, `gqa_rep <= 8`):
// 8 warps = up to 8 Q-heads sharing 1 KV head; streams 8-token KV tiles ONCE (8x less VRAM BW!),
// zero barriers per token, warp-coalesced Q8_0 / F16 loads!
// `grid = [n_kv, split_k, m], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 6) void fl_attn_decode_gqa8_part(const __grid_constant__ FlintAttnArgs a) {
    lf_pdl_wait();
    __shared__ __align__(16) uint2 s_k[8][33]; // [8 tokens][32 lanes x 4 f16s = 128 dims] (bank-conflict-free!)
    __shared__ __align__(16) uint2 s_v[8][33];

    int kvh = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m_idx = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (kvh >= a.n_kv || sk >= split_k || m_idx >= a.m || a.m <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;  // 0..31 -> dims [lane*4 .. lane*4+3]
    int gqa_rep = a.n_head / a.n_kv;
    int h = kvh * gqa_rep + wid;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;

    uint32_t q_pos = a.frame[0] + (uint32_t)m_idx;
    uint32_t k_min = (a.n_swa > 0 && q_pos + 1u > (uint32_t)a.n_swa) ? (q_pos + 1u - (uint32_t)a.n_swa) : 0u;
    uint32_t total_k = q_pos + 1u - k_min;
    uint32_t per = (total_k + (uint32_t)split_k - 1u) / (uint32_t)split_k;
    uint32_t p_lo = k_min + (uint32_t)sk * per;
    uint32_t p_hi = min(q_pos + 1u, p_lo + per);

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (wid < gqa_rep && p_lo < p_hi) {
        float4 q4 = __ldg((const float4*)(a.q + ((int64_t)m_idx * a.n_head + h) * 128 + lane * 4));
        q0 = q4.x * a.kq_scale;
        q1 = q4.y * a.kq_scale;
        q2 = q4.z * a.kq_scale;
        q3 = q4.w * a.kq_scale;
    }

    int head_u32 = kv_q8 ? 34 : 64;
    int64_t slot_stride = 2LL * a.n_kv * head_u32;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kvh * head_u32;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kvh) * head_u32;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 8u) {
        uint32_t n_tile = min(8u, p_hi - p_base);
        if ((uint32_t)wid < n_tile) {
            uint32_t p = p_base + (uint32_t)wid;
            uint32_t slot = (a.n_swa > 0) ? (p % (uint32_t)a.kv_len) : p;
            int64_t off = (int64_t)slot * slot_stride;
            if (!kv_q8) {
                s_k[wid][lane] = __ldg(((const uint2*)(k_layer + off)) + lane);
                s_v[wid][lane] = __ldg(((const uint2*)(v_layer + off)) + lane);
            } else {
                float kf[4], vf[4];
                fl_warp_load_kv128_f4(k_layer + off, lane, true, kf);
                fl_warp_load_kv128_f4(v_layer + off, lane, true, vf);
                s_k[wid][lane] = make_uint2(fl_pack_half2(kf[0], kf[1]), fl_pack_half2(kf[2], kf[3]));
                s_v[wid][lane] = make_uint2(fl_pack_half2(vf[0], vf[1]), fl_pack_half2(vf[2], vf[3]));
            }
        }
        __syncthreads();

        if (wid < gqa_rep) {
#pragma unroll
            for (uint32_t t = 0; t < n_tile; ++t) {
                uint2 ku = s_k[t][lane];
                float2 k01 = fl_unpack_half2(ku.x);
                float2 k23 = fl_unpack_half2(ku.y);
                float score = lf_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                float m_new = fmaxf(m_max, score);
                float alpha = isfinite(m_max) ? __expf(m_max - m_new) : 0.f;
                float w = __expf(score - m_new);
                uint2 vu = s_v[t][lane];
                float2 v01 = fl_unpack_half2(vu.x);
                float2 v23 = fl_unpack_half2(vu.y);
                a0 = fmaf(a0, alpha, w * v01.x);
                a1 = fmaf(a1, alpha, w * v01.y);
                a2 = fmaf(a2, alpha, w * v23.x);
                a3 = fmaf(a3, alpha, w * v23.y);
                l_sum = fmaf(l_sum, alpha, w);
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (wid < gqa_rep) {
        int64_t pidx = ((int64_t)m_idx * split_k + sk) * a.n_head + h;
        *(float4*)(a.part_o + pidx * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            a.part_ml[pidx] = make_float2(m_max, l_sum);
        }
    }
    lf_pdl_launch();
}

// 4c. GQA-Grouped FlashAttention-2 Tensor-Core (`HMMA.16816.F32.BF16`) Prefill with learned `attn_sinks[h]`
// & fused `Q8_1_16` output quant! Packs `128` queries (`8` warps x `16` Q-rows = `16 toks x 8 heads` per CTA)
// so `K` & `V` tiles are read ONCE per 16 tokens (16x KV reuse!), zero div/mod in the K loop, hardware `exp2f`
// (`MUFU.EX2`) via `LOG2E`-prescaled Q, and branchless unmasked interior tiles!
// `grid = [ceil(M / toks_per_cta), n_kv, 1], block = [256, 1, 1]` (`group` divides 128, e.g. 1, 2, 4, 8, 16).
extern "C" __global__ LF_LB_SM121(256, 2, 1) void fl_attn_prefill_tc(const __grid_constant__ FlintAttnArgs a) {
    union SharedBuf {
        struct {
            bf16_t k[32][136];
            bf16_t v[32][136];
        } kv;
        bf16_t out[128][128];
    };
    __shared__ __align__(128) SharedBuf sm;

    int kh = (int)blockIdx.y;
    if (kh >= a.n_kv || a.m <= 0) return;

    bool seg_mode = (a.split_k_and_flags & 0x80000) != 0;
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[2];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= seg_len) return;
    int n_toks = min(toks_per_cta, seg_len - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int pos0 = (int)a.frame[0];
    int base_pos = pos0 + tok_base;

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    // Hoist integer division OUT of the entire K loop (keep live reg count minimal -> STACK:0, 2 CTAs/SM!)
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
        const float* qr_a = (q_idx_a < total_q) ? (a.q + ((int64_t)(seg_off + tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (a.q + ((int64_t)(seg_off + tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            qf[ks][0] = qr_a ? fl_pack_bf16x2(qr_a[d0], qr_a[d0 + 1]) : 0u;
            qf[ks][1] = qr_b ? fl_pack_bf16x2(qr_b[d0], qr_b[d0 + 1]) : 0u;
            qf[ks][2] = qr_a ? fl_pack_bf16x2(qr_a[d1], qr_a[d1 + 1]) : 0u;
            qf[ks][3] = qr_b ? fl_pack_bf16x2(qr_b[d1], qr_b[d1 + 1]) : 0u;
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
        // Cooperatively decode 32 K and 32 V rows across 8 warps (only 4 rows/warp; zero modulo when kv_len >= 64!)
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            int kp = k0 + kr;
            if (kp <= k_hi) {
                int slot;
                if (seg_mode) {
                    int kp_phys = (kp >= pos0) ? (pos0 + seg_off + (kp - pos0)) : kp;
                    slot = (a.n_swa > 0) ? (kp_phys % a.kv_len) : kp_phys;
                } else if (a.n_swa <= 0) {
                    slot = kp;
                } else if (a.kv_len >= 64) {
                    slot = k_slot + kr;
                    if (slot >= a.kv_len) slot -= a.kv_len;
                } else {
                    slot = kp % a.kv_len;
                }
                int64_t off = (int64_t)slot * slot_stride;
                float kf[4], vf[4];
                fl_warp_load_kv128_f4(k_layer + off, lane, kv_q8, kf);
                fl_warp_load_kv128_f4(v_layer + off, lane, kv_q8, vf);
                *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(fl_pack_bf16x2(kf[0], kf[1]), fl_pack_bf16x2(kf[2], kf[3]));
                *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(fl_pack_bf16x2(vf[0], vf[1]), fl_pack_bf16x2(vf[2], vf[3]));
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
                    fl_ldsm4_k(b, sm.kv.k, 16 * np, 16 * ks);
                    fl_mma_bf16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                    fl_mma_bf16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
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
                    fl_pack_bf16x2(s[2 * kk][0], s[2 * kk][1]),
                    fl_pack_bf16x2(s[2 * kk][2], s[2 * kk][3]),
                    fl_pack_bf16x2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    fl_pack_bf16x2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    fl_ldsm4_vt(b, sm.kv.v, 16 * kk, 16 * dp);
                    fl_mma_bf16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                    fl_mma_bf16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: fold learned `attn_sinks[head_i]` (in log2 domain!) and stage BF16 output into `sm.out[128][128]`
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        int qi = (r == 0) ? q_idx_a : q_idx_b;
        if (qi < total_q) {
            int head_i = kh * group + (qi % group);
            float sink_l2 = a.sinks[head_i] * LOG2E;
            float m_tot = (l[r] > 0.f) ? fmaxf(M[r], sink_l2) : sink_l2;
            float sc_o = (l[r] > 0.f) ? exp2f(M[r] - m_tot) : 0.f;
            float l_tot = l[r] * sc_o + exp2f(sink_l2 - m_tot);
            float inv_l = (l_tot > 0.f) ? (sc_o / l_tot) : 0.f;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int d = 8 * nt + 2 * t;
                *(uint32_t*)&sm.out[qi][d] = fl_pack_bf16x2(
                    o[nt][2 * r + 0] * inv_l,
                    o[nt][2 * r + 1] * inv_l
                );
            }
        }
    }
    __syncthreads();

    // Warp-coalesced store `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`) across 8 warps
    for (int qi = wid; qi < total_q; qi += 8) {
        int tok_i = seg_off + tok_base + (qi / group);
        int head_i = kh * group + (qi % group);
        int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
        int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
#pragma unroll
        for (int b32 = 0; b32 < 4; ++b32) {
            float v = lf_bf(sm.out[qi][b32 * 32 + lane]);
            fl_warp_store_bf16_q8(v, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
    }
}

// 5. Merge Split-K partials with learned `attn_sinks[h]` and write `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [n_head, M, 1], block = [128, 1, 1]`.
LF_KERNEL(fl_attn_reduce_sink_q8, FlintAttnArgs) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    float sink = a.sinks[h];
    float m_tot = sink;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 ml = a.part_ml[((int64_t)m * split_k + sk) * a.n_head + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = expf(sink - m_tot);
    float o_tot = 0.f;
    for (int sk = 0; sk < split_k; ++sk) {
        int64_t pidx = ((int64_t)m * split_k + sk) * a.n_head + h;
        float2 ml = a.part_ml[pidx];
        if (ml.y > 0.f) {
            float w = expf(ml.x - m_tot);
            l_tot += ml.y * w;
            o_tot += a.part_o[pidx * 128 + tid] * w;
        }
    }
    float out_v = o_tot / l_tot;
    int64_t h_off = ((int64_t)m * a.n_head + h) * 128;
    fl_warp_store_bf16_q8(out_v, h_off + wid * 32, ((int64_t)m * a.n_head + h) * 8 + wid * 2, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}


// 5b. Hy-MT3 (`hunyuan-dense`) single-pass fused residual-add + RMSNorm + `Q8_1_16` quantize.
// One CTA per row, 8 contiguous elements per thread (`dim == blockDim.x * 8`, dim % 32 == 0):
// loads `h` and `sub_in` once into registers, writes `h`, and derives bf16 + `Q8_1_16`
// (`32`-element amax per 4 threads, `16`-element sum per 2 threads) with no second global read.
// `grid = [M, 1, 1], block = [dim / 8, 1, 1]`.
LF_KERNEL(hy_res_add_rmsnorm_q8, FlintElemArgs) {
    lf_pdl_wait();
    __shared__ float sm[32];
    int m = (int)blockIdx.x;
    if (m >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = (int)blockDim.x >> 5;
    int n = a.dim;
    int64_t base = (int64_t)m * n;
    int off = tid * 8;
    bool sub_bf16 = (a.flags & 1) != 0;
    bool skip_add = (a.flags & 2) != 0 || a.sub_in == nullptr;

    float4 h0 = *(const float4*)(a.h + base + off);
    float4 h1 = *(const float4*)(a.h + base + off + 4);
    if (!skip_add) {
        if (!sub_bf16) {
            const float4* s4 = (const float4*)(((const float*)a.sub_in) + base + off);
            float4 s0 = __ldg(s4);
            float4 s1 = __ldg(s4 + 1);
            h0.x += s0.x; h0.y += s0.y; h0.z += s0.z; h0.w += s0.w;
            h1.x += s1.x; h1.y += s1.y; h1.z += s1.z; h1.w += s1.w;
        } else {
            const uint2* sb = (const uint2*)(((const bf16_t*)a.sub_in) + base + off);
            uint2 u0 = __ldg(sb);
            uint2 u1 = __ldg(sb + 1);
            const bf16_t* bp0 = (const bf16_t*)&u0;
            const bf16_t* bp1 = (const bf16_t*)&u1;
            h0.x += lf_bf(bp0[0]); h0.y += lf_bf(bp0[1]); h0.z += lf_bf(bp0[2]); h0.w += lf_bf(bp0[3]);
            h1.x += lf_bf(bp1[0]); h1.y += lf_bf(bp1[1]); h1.z += lf_bf(bp1[2]); h1.w += lf_bf(bp1[3]);
        }
        *(float4*)(a.h + base + off) = h0;
        *(float4*)(a.h + base + off + 4) = h1;
    }

    // Issue the `norm_w` loads before the reduction barrier so their latency overlaps the warp sums.
    if (a.norm_w == nullptr) { lf_pdl_launch(); return; }
    float4 w0 = __ldg((const float4*)(a.norm_w + off));
    float4 w1 = __ldg((const float4*)(a.norm_w + off + 4));

    float ss = 0.f;
    ss = fmaf(h0.x, h0.x, fmaf(h0.y, h0.y, fmaf(h0.z, h0.z, fmaf(h0.w, h0.w, ss))));
    ss = fmaf(h1.x, h1.x, fmaf(h1.y, h1.y, fmaf(h1.z, h1.z, fmaf(h1.w, h1.w, ss))));
    ss = lf_warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float tot = (lane < n_warps) ? sm[lane] : 0.f;
    float sc = rsqrtf(lf_warp_sum(tot) / (float)n + a.eps);
    float y[8] = {
        h0.x * sc * w0.x, h0.y * sc * w0.y, h0.z * sc * w0.z, h0.w * sc * w0.w,
        h1.x * sc * w1.x, h1.y * sc * w1.y, h1.z * sc * w1.z, h1.w * sc * w1.w,
    };
    bf16_t b[8];
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = lf_tobf(y[i]);
        v[i] = lf_bf(b[i]);
    }
    if (a.out_bf16) {
        uint4 p;
        p.x = (uint32_t)__bfloat16_as_ushort(b[0]) | ((uint32_t)__bfloat16_as_ushort(b[1]) << 16);
        p.y = (uint32_t)__bfloat16_as_ushort(b[2]) | ((uint32_t)__bfloat16_as_ushort(b[3]) << 16);
        p.z = (uint32_t)__bfloat16_as_ushort(b[4]) | ((uint32_t)__bfloat16_as_ushort(b[5]) << 16);
        p.w = (uint32_t)__bfloat16_as_ushort(b[6]) | ((uint32_t)__bfloat16_as_ushort(b[7]) << 16);
        *(uint4*)(a.out_bf16 + base + off) = p;
    }
    if (!a.out_q8 || !a.out_ds) { lf_pdl_launch(); return; }

    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q[8];
    int s16 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(v[i] * inv)));
        s16 += q[i];
    }
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    uint32_t p0 = ((uint32_t)(uint8_t)q[0]) | ((uint32_t)(uint8_t)q[1] << 8)
                | ((uint32_t)(uint8_t)q[2] << 16) | ((uint32_t)(uint8_t)q[3] << 24);
    uint32_t p1 = ((uint32_t)(uint8_t)q[4]) | ((uint32_t)(uint8_t)q[5] << 8)
                | ((uint32_t)(uint8_t)q[6] << 16) | ((uint32_t)(uint8_t)q[7] << 24);
    *(uint2*)(a.out_q8 + base + off) = make_uint2(p0, p1);
    if ((tid & 1) == 0) {
        int64_t ds16 = (int64_t)m * (n >> 4) + (tid >> 1);
        a.out_ds[ds16] = make_float2(d, d * (float)s16);
    }
    lf_pdl_launch();
}

// 5c. Hy-MT3 split-parallel Split-K attention reduce: `grid = [n_head * 4, M, 1], block = [128, 1, 1]`
// (4 groups x 32-dim chunk). Block `(h, chunk)` owns 32 dims of head h; each of its 4 warps merges
// 1/4 of the partials, then combines in shared memory and writes bf16 + `Q8_1_16` for that 32-dim block.
LF_KERNEL(hy_attn_reduce_sink_q8, FlintAttnArgs) {
    lf_pdl_wait();
    __shared__ float2 s_ml[64];
    __shared__ float s_o[4][32];
    __shared__ float s_l[4];
    int h = (int)blockIdx.x >> 2;
    int chunk = (int)blockIdx.x & 3;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m || split_k <= 0 || split_k > 64) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    if (tid < split_k) s_ml[tid] = a.part_ml[((int64_t)m * split_k + tid) * a.n_head + h];
    __syncthreads();

    float sink = a.sinks[h];
    float m_tot = sink;
    for (int sk = 0; sk < split_k; ++sk) {
        float2 ml = s_ml[sk];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    int grp = tid >> 5;
    int lane = tid & 31;
    int dim = chunk * 32 + lane;
    float o = 0.f;
    float l = 0.f;
    for (int sk = grp; sk < split_k; sk += 4) {
        float2 ml = s_ml[sk];
        if (ml.y > 0.f) {
            float w = expf(ml.x - m_tot);
            l += ml.y * w;
            o += a.part_o[(((int64_t)m * split_k + sk) * a.n_head + h) * 128 + dim] * w;
        }
    }
    s_o[grp][lane] = o;
    if (lane == 0) s_l[grp] = l;
    __syncthreads();
    if (grp == 0) {
        float o_tot = s_o[0][lane] + s_o[1][lane] + s_o[2][lane] + s_o[3][lane];
        float l_tot = expf(sink - m_tot) + s_l[0] + s_l[1] + s_l[2] + s_l[3];
        float out_v = o_tot / l_tot;
        int64_t h_off = ((int64_t)m * a.n_head + h) * 128;
        fl_warp_store_bf16_q8(out_v, h_off + chunk * 32, ((int64_t)m * a.n_head + h) * 8 + chunk * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// 6a. Single-CTA 256-expert Sigmoid / Softmax top-K router + `expert_offsets` & `dst2src` (optimal for `M <= 8`).
// `grid = [1, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(fl_router_topk, FlintMoeArgs) {
    lf_pdl_wait();
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    int gfunc = a.gating_and_flags & 0xFF;
    bool w_norm = (a.gating_and_flags & 0x100) != 0;
    if (ne > 256 || k_sel <= 0 || k_sel > 8 || a.m <= 0) { lf_pdl_launch(); return; }

    s_counts[tid] = 0;
    __syncthreads();

    for (int m = wid; m < a.m; m += 8) {
        const float* rl = a.router_logits + (int64_t)m * ne;
        float sv[8];
        if (gfunc == 1) {
            float lv[8];
            float mx = -INFINITY;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                lv[q] = (ei < ne) ? rl[ei] : -INFINITY;
                mx = fmaxf(mx, lv[q]);
            }
            mx = lf_warp_max(mx);
            float lsum = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                sv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
                lsum += sv[q];
            }
            float inv_e = 1.f / lf_warp_sum(lsum);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                sv[q] = (ei < ne) ? (sv[q] * inv_e) : -1.f;
            }
        } else {
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                sv[q] = (ei < ne) ? lf_sigmoid(rl[ei]) : -1.f;
            }
        }

        float sel_w[8];
        float wsum = 0.f;
        for (int r = 0; r < k_sel; ++r) {
            float best_p = -1.f;
            int best_e = 0x7fffffff;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int ei = lane + 32 * q;
                if (sv[q] > best_p || (sv[q] == best_p && ei < best_e)) {
                    best_p = sv[q];
                    best_e = ei;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (op > best_p || (op == best_p && oe < best_e)) {
                    best_p = op;
                    best_e = oe;
                }
            }
            best_e = min(best_e, ne - 1);
            if ((best_e & 31) == lane) sv[best_e >> 5] = -1.f;
            if (lane == 0) {
                a.out_ids[(int64_t)m * k_sel + r] = best_e;
                if (a.m == 1) a.expert_offsets[ne + 1 + r] = best_e;
                atomicAdd(&s_counts[best_e], 1);
                sel_w[r] = best_p;
                wsum += best_p;
            }
        }
        if (lane == 0) {
            float scale = w_norm ? (a.route_scale / fmaxf(wsum, 6.103515625e-5f)) : a.route_scale;
            for (int r = 0; r < k_sel; ++r) {
                a.out_weights[(int64_t)m * k_sel + r] = sel_w[r] * scale;
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < ne; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < ne) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < ne) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) a.expert_offsets[ne] = running;
    } else if (wid == 1 && a.m > 1) {
        int n_act = 0;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            for (int base_e = 0; base_e < ne; base_e += 32) {
                int ex = base_e + lane;
                int cnt = (ex < ne) ? s_counts[ex] : 0;
                int active = (pass == 0) ? (cnt >= 4) : (cnt == (4 - pass));
                uint32_t mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    int pos = n_act + __popc(mask & ((1u << lane) - 1u));
                    if (pos < 128) a.expert_offsets[ne + 2 + pos] = ex;
                }
                n_act += __popc(mask);
            }
        }
        if (lane == 0) a.expert_offsets[ne + 1] = (n_act < 128) ? n_act : 128;
    }
    __syncthreads();

    int total_pairs = a.m * k_sel;
    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
    lf_pdl_launch();
}

// 6b. Multi-CTA parallel top-K router stage 1 for large prefill `M > 8` (`grid = [ceil(M / 8), 1, 1], block = [256, 1, 1]`).
LF_KERNEL(fl_router_topk_stage1, FlintMoeArgs) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int m = (int)blockIdx.x * 8 + wid;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    int gfunc = a.gating_and_flags & 0xFF;
    bool w_norm = (a.gating_and_flags & 0x100) != 0;
    if (m >= a.m || ne > 256 || k_sel <= 0 || k_sel > 8) return;

    const float* rl = a.router_logits + (int64_t)m * ne;
    float sv[8];
    if (gfunc == 1) {
        float lv[8];
        float mx = -INFINITY;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            lv[q] = (ei < ne) ? rl[ei] : -INFINITY;
            mx = fmaxf(mx, lv[q]);
        }
        mx = lf_warp_max(mx);
        float lsum = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            sv[q] = (ei < ne) ? expf(lv[q] - mx) : 0.f;
            lsum += sv[q];
        }
        float inv_e = 1.f / lf_warp_sum(lsum);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            sv[q] = (ei < ne) ? (sv[q] * inv_e) : -1.f;
        }
    } else {
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            sv[q] = (ei < ne) ? lf_sigmoid(rl[ei]) : -1.f;
        }
    }

    float sel_w[8];
    float wsum = 0.f;
    for (int r = 0; r < k_sel; ++r) {
        float best_p = -1.f;
        int best_e = 0x7fffffff;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            int ei = lane + 32 * q;
            if (sv[q] > best_p || (sv[q] == best_p && ei < best_e)) {
                best_p = sv[q];
                best_e = ei;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
            if (op > best_p || (op == best_p && oe < best_e)) {
                best_p = op;
                best_e = oe;
            }
        }
        best_e = min(best_e, ne - 1);
        if ((best_e & 31) == lane) sv[best_e >> 5] = -1.f;
        if (lane == 0) {
            a.out_ids[(int64_t)m * k_sel + r] = best_e;
            sel_w[r] = best_p;
            wsum += best_p;
        }
    }
    if (lane == 0) {
        float scale = w_norm ? (a.route_scale / fmaxf(wsum, 6.103515625e-5f)) : a.route_scale;
        for (int r = 0; r < k_sel; ++r) {
            a.out_weights[(int64_t)m * k_sel + r] = sel_w[r] * scale;
        }
    }
}

// 6c. Histogram + exclusive scan + scatter `dst2src` after `fl_router_topk_stage1` (`grid = [1, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(fl_router_topk_stage2, FlintMoeArgs) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int total_pairs = a.m * a.top_k;
    if (ne > 256 || total_pairs <= 0) return;

    s_counts[tid] = 0;
    s_cursor[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += 256) {
        atomicAdd(&s_counts[a.out_ids[i]], 1);
    }
    __syncthreads();

    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < ne; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < ne) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < ne) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) a.expert_offsets[ne] = running;
    }
    __syncthreads();

    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
}

// 7. Dense / Shared-expert SwiGLU -> `sw_bf16` + `Q8_1_16` (`sw_q8`, `sw_ds`).
// Supports both separate `(gate_in, up_in)` and fused `[gate ; up]` (`bit 10` in `gating_and_flags`).
// `grid = [ceil(dim / 256), M, 1], block = [256, 1, 1]`.
LF_KERNEL(fl_swiglu_q8, FlintMoeArgs) {
    lf_pdl_wait();
    int m = (int)blockIdx.y;
    if (m >= a.m) { lf_pdl_launch(); return; }
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = a.dim >> 5;
    int step = (int)gridDim.x * 8;
    int64_t off = (int64_t)m * a.dim;
    int64_t ds_row = (int64_t)m * (a.dim >> 4);
    bool fused_gu = (a.gating_and_flags & 0x400) != 0;
    for (int b32 = (int)blockIdx.x * 8 + wid; b32 < n_blk32; b32 += step) {
        int i = b32 * 32 + lane;
        float g = fused_gu ? __ldg(a.gate_in + off * 2 + i) : __ldg(a.gate_in + off + i);
        float u = fused_gu ? __ldg(a.gate_in + off * 2 + a.dim + i) : __ldg(a.up_in + off + i);
        float y = lf_silu(g) * u;
        fl_warp_store_bf16_q8(y, off + b32 * 32, ds_row + b32 * 2, a.sw_bf16, a.sw_q8, a.sw_ds);
    }
    lf_pdl_launch();
}

// 8. Vectorized `float4` MoE `top_k` partial sum + always-active `sh_down` + either:
//    - `TP=2` (`gating_and_flags & 0x200`): write BF16 partial into `h_or_bf16` for `tp2_push_sum_bf16`
//    - `TP=1`: `h += acc` + optional fused `next_norm_w` RMSNorm -> `next_bf16`/`next_q8`/`next_ds`!
// `grid = [M, 1, 1], block = [256, 1, 1]` (`dim % 32 == 0`).
LF_KERNEL(fl_moe_shexp_combine, FlintMoeArgs) {
    lf_pdl_wait();
    __shared__ float sm[8];
    int m = (int)blockIdx.x;
    if (m >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.dim;
    int n4 = n >> 2;
    int64_t cbase = (int64_t)m * n;
    int64_t dbase = (int64_t)m * a.top_k * n;
    bool write_bf16 = (a.gating_and_flags & 0x200) != 0;
    float gate = 1.f;
    if (a.sh_gate_w) {
        float dot = 0.f;
        for (int i = tid; i < n; i += 256) {
            dot = fmaf(lf_bf(a.sh_input[cbase + i]), a.sh_gate_w[i], dot);
        }
        gate = lf_sigmoid(lf_block_sum<8>(dot, sm));
    }

    float4* h4 = write_bf16 ? nullptr : (float4*)(((float*)a.h_or_bf16) + cbase);
    const float4* sh4 = a.sh_down ? (const float4*)(a.sh_down + cbase) : nullptr;
    float ss = 0.f;
    for (int i4 = tid; i4 < n4; i4 += 256) {
        float4 acc = sh4 ? __ldg(sh4 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        acc.x *= gate; acc.y *= gate; acc.z *= gate; acc.w *= gate;
        for (int k = 0; k < a.top_k; ++k) {
            float4 ep = __ldg(((const float4*)(a.exp_partials + dbase + (int64_t)k * n)) + i4);
            acc.x += ep.x; acc.y += ep.y; acc.z += ep.z; acc.w += ep.w;
        }
        if (write_bf16) {
            uint2* dst2 = (uint2*)(((bf16_t*)a.h_or_bf16) + cbase);
            dst2[i4] = make_uint2(fl_pack_bf16x2(acc.x, acc.y), fl_pack_bf16x2(acc.z, acc.w));
            continue;
        }
        float4 v = h4[i4];
        v.x += acc.x; v.y += acc.y; v.z += acc.z; v.w += acc.w;
        h4[i4] = v;
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    if (!write_bf16 && a.next_norm_w != nullptr) {
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (lane < 8) ? sm[lane] : 0.f;
        float sc = rsqrtf(lf_warp_sum(tot) / (float)n + a.eps);
        const float* h = ((const float*)a.h_or_bf16) + cbase;
        int n_blk32 = n >> 5;
        int64_t ds_base = (int64_t)m * (n >> 4);
        for (int b32 = wid; b32 < n_blk32; b32 += 8) {
            int i = b32 * 32 + lane;
            float y = h[i] * sc * a.next_norm_w[i];
            fl_warp_store_bf16_q8(y, cbase + b32 * 32, ds_base + b32 * 2, a.next_bf16, a.next_q8, a.next_ds);
        }
    }
    lf_pdl_launch();
}
