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

// Multi-wave M=16 CUDA Graphs run faster without `griddepcontrol` CTA serialization barriers.
#undef lf_pdl_wait
#undef lf_pdl_launch
#define lf_pdl_wait() ((void)0)
#define lf_pdl_launch() ((void)0)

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

// `GlimmerAttnArgs::split_k_and_flags` bit layout:
//   bits  0..15 (`0x0000FFFF`): `split_k`
//   bit  16     (`0x00010000`): `kv_q8` (`Q8_0` KV cache vs IEEE `FP16` KV cache)
//   bit  17     (`0x00020000`): `use_rope`
//   bit  18     (`0x00040000`): `fused_qkvg`
//   bit  19     (`0x00080000`): `wide_q256` (`M <= 64` 512-thread `gl_attn_gqa16_tc_part_m16`)
//   bit  20     (`0x00100000`): `GL_ATTN_FLAG_BF16_IO` — `qkvg_or_q`, `k_in`, `v_in`, `q_out`, and `gate_in`
//                               are `bf16_t*` (with `gate_row_stride` still in elements, e.g. `8704` fused / `4096` split).
//   bit  21     (`0x00200000`): `GL_ATTN_FLAG_PAGED_BATCHED` — `gl_attn_reduce_gate_q8` reads per-row `q_pos` from `((const int32_t*)a.frame)[m]`.
#define GL_ATTN_FLAG_BF16_IO 0x100000
#define GL_ATTN_FLAG_PAGED_BATCHED 0x200000
#define GL_TAP_POSTNORM_BF16_IN (1 << 16)
#define GL_ELEM_FLAG_BF16_H (1 << 17)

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

struct GlimmerPagedAttnArgs {
    float* q_out;
    const float* qkvg_or_q;
    const float* k_in;
    const float* v_in;
    const float* qk_norms;
    uint32_t* kv_pool;
    const int32_t* row_slots;
    const int32_t* row_positions;
    const int32_t* page_table;
    float* part_o;
    float2* part_ml;
    const uint32_t* row_tree_masks;
    int32_t m;
    int32_t layer_slot;
    int32_t n_pool_layers;
    int32_t kv_len;
    int32_t max_pages_per_slot;
    int32_t n_head;
    int32_t n_kv;
    int32_t n_swa;
    int32_t split_k_and_flags;
    float eps;
    float rope_base;
    float kq_scale;
};
static_assert(sizeof(GlimmerPagedAttnArgs) == 144, "GlimmerPagedAttnArgs ABI mismatch");

struct GlimmerPagedTreeCompactRec {
    int32_t slot_id;
    int32_t p0;
    int32_t count;
    int32_t _pad;
    uint64_t packed_lo;
    uint64_t packed_hi;
};
static_assert(sizeof(GlimmerPagedTreeCompactRec) == 32, "GlimmerPagedTreeCompactRec ABI mismatch");

struct GlimmerDf2Args {
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    uint64_t p4;
    uint64_t p5;
    uint64_t p6;
    uint64_t p7;
    uint64_t p8;
    uint64_t p9;
    int32_t i0;
    int32_t i1;
    int32_t i2;
    int32_t i3;
    int32_t i4;
    int32_t i5;
    float f0;
    float f1;
};
static_assert(sizeof(GlimmerDf2Args) == 112, "GlimmerDf2Args ABI mismatch");

LF_DEV uint32_t gl_pack_bf16x2(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV float gl_bf2_lo(uint32_t w) { return __uint_as_float((w & 0xFFFFu) << 16); }
LF_DEV float gl_bf2_hi(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }

LF_DEV void gl_unpack_bf16x8(uint4 u, float (&v)[8]) {
    v[0] = gl_bf2_lo(u.x); v[1] = gl_bf2_hi(u.x);
    v[2] = gl_bf2_lo(u.y); v[3] = gl_bf2_hi(u.y);
    v[4] = gl_bf2_lo(u.z); v[5] = gl_bf2_hi(u.z);
    v[6] = gl_bf2_lo(u.w); v[7] = gl_bf2_hi(u.w);
}

LF_DEV uint4 gl_pack_bf16x8(const float (&v)[8]) {
    return make_uint4(
        gl_pack_bf16x2(v[0], v[1]),
        gl_pack_bf16x2(v[2], v[3]),
        gl_pack_bf16x2(v[4], v[5]),
        gl_pack_bf16x2(v[6], v[7])
    );
}

LF_DEV void gl_load_q2(const float* q_out, int64_t row_off128, int d, bool bf16_io, float& q0, float& q1) {
    if (bf16_io) {
        uint32_t w = __ldg((const uint32_t*)(((const bf16_t*)q_out) + row_off128 + d));
        q0 = gl_bf2_lo(w);
        q1 = gl_bf2_hi(w);
    } else {
        float2 f2 = __ldg((const float2*)(q_out + row_off128 + d));
        q0 = f2.x;
        q1 = f2.y;
    }
}

LF_DEV float2 gl_load_gate2(const float* gate_in, int64_t off, int idx2, bool bf16_io) {
    if (bf16_io) {
        uint32_t w = __ldg(((const uint32_t*)(((const bf16_t*)gate_in) + off)) + idx2);
        return make_float2(gl_bf2_lo(w), gl_bf2_hi(w));
    }
    return __ldg(((const float2*)(gate_in + off)) + idx2);
}

LF_DEV float gl_load_gate1(const float* gate_in, int64_t off, int d, bool bf16_io) {
    if (bf16_io) {
        return lf_bf(__ldg(((const bf16_t*)gate_in) + off + d));
    }
    return __ldg(gate_in + off + d);
}

LF_DEV bool gl_attn_bf16_io_ep(int32_t flags) {
    int32_t f;
    asm volatile("mov.b32 %0, %1;" : "=r"(f) : "r"(flags));
    return (f & GL_ATTN_FLAG_BF16_IO) != 0;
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
    if (!dst_q8 || !dst_ds) {
        if (dst_bf16) {
            float peer = __shfl_xor_sync(0xffffffffu, raw_v, 1);
            if ((lane & 1) == 0) {
                ((uint32_t*)(dst_bf16 + elem_off))[lane >> 1] = gl_pack_bf16x2(raw_v, peer);
            }
        }
        return;
    }
    bf16_t b = lf_tobf(raw_v);
    if (dst_bf16) dst_bf16[elem_off + lane] = b;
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

LF_DEV void gl_mma_f16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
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
                float2 a0f = gl_unpack_half2(__shfl_sync(0xffffffffu, half_k == 0 ? a[0] : a[2], (g << 2) | kt_i));
                float2 a1f = gl_unpack_half2(__shfl_sync(0xffffffffu, half_k == 0 ? a[1] : a[3], (g << 2) | kt_i));
                float2 bf  = gl_unpack_half2(__shfl_sync(0xffffffffu, half_k == 0 ? b0 : b1, b_src_base | kt_i));
                sum0 += a0f.x * bf.x + a0f.y * bf.y;
                sum1 += a1f.x * bf.x + a1f.y * bf.y;
            }
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

LF_DEV void gl_cp_async16_pred(void* smem, const void* g, bool ok) {
#if LF_ARCH >= 800
    int sz = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(lf_smem_u32(smem)), "l"(g), "r"(sz) : "memory");
#else
    *(uint4*)smem = ok ? *(const uint4*)g : make_uint4(0u, 0u, 0u, 0u);
#endif
}

LF_DEV void gl_cp_async8_pred(void* smem, const void* g, bool ok) {
#if LF_ARCH >= 800
    int sz = ok ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                 :: "r"(lf_smem_u32(smem)), "l"(g), "r"(sz) : "memory");
#else
    *(uint2*)smem = ok ? *(const uint2*)g : make_uint2(0u, 0u);
#endif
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

LF_DEV void gl_ldsm4_k_swz(uint32_t (&r)[4], const bf16_t (&kt)[32][128], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    int row = key_base + (lm >> 1) * 8 + lr;
    int col = (dim_base + (lm & 1) * 8) ^ ((row & 7) << 3);
    const void* p = &kt[row][col];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int r0 = key_base + g, r1 = key_base + 8 + g;
    r[0] = *(const uint32_t*)&kt[r0][(dim_base + 2 * t) ^ ((r0 & 7) << 3)];
    r[1] = *(const uint32_t*)&kt[r0][(dim_base + 8 + 2 * t) ^ ((r0 & 7) << 3)];
    r[2] = *(const uint32_t*)&kt[r1][(dim_base + 2 * t) ^ ((r1 & 7) << 3)];
    r[3] = *(const uint32_t*)&kt[r1][(dim_base + 8 + 2 * t) ^ ((r1 & 7) << 3)];
#endif
}

LF_DEV void gl_ldsm4_vt_swz(uint32_t (&r)[4], const bf16_t (&vt)[32][128], int key_base, int dim_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    int row = key_base + (lm & 1) * 8 + lr;
    int col = (dim_base + (lm >> 1) * 8) ^ ((row & 7) << 3);
    const void* p = &vt[row][col];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    const uint16_t (&vt16)[32][128] = (const uint16_t (&)[32][128])vt;
    auto pk = [&](int r0, int c0) -> uint32_t {
        uint16_t lo = vt16[r0][c0 ^ ((r0 & 7) << 3)];
        uint16_t hi = vt16[r0 + 1][c0 ^ (((r0 + 1) & 7) << 3)];
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };
    r[0] = pk(key_base + 2 * t, dim_base + g);
    r[1] = pk(key_base + 8 + 2 * t, dim_base + g);
    r[2] = pk(key_base + 2 * t, dim_base + 8 + g);
    r[3] = pk(key_base + 8 + 2 * t, dim_base + 8 + g);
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
extern "C" __global__ __launch_bounds__(512, 2) void gl_embed_unweighted_rmsnorm_prenorm_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    __shared__ float sm0[16];
    __shared__ float sm1[16];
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

    if (bdim == 512 && a.dim <= 8192 && (a.dim & 7) == 0) {
        __shared__ __align__(16) bf16_t s_row[8192];
        int n8 = a.dim >> 3;
        const uint4* erow8 = (const uint4*)erow;
        for (int base = tid; base < n8; base += 1024) {
            int b1 = base + 512;
            uint4 u0 = __ldg(erow8 + base);
            uint4 u1 = (b1 < n8) ? __ldg(erow8 + b1) : make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)s_row)[base] = u0;
            if (b1 < n8) ((uint4*)s_row)[b1] = u1;
        }
        __syncthreads();
        float ss_e = 0.f;
        for (int i = tid; i < a.dim; i += bdim) {
            float v = lf_bf(s_row[i]);
            ss_e += v * v;
        }
        ss_e = lf_warp_sum(ss_e);
        if (lane == 0) sm0[wid] = ss_e;
        __syncthreads();
        float tot_e = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_e += sm0[w];
        float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);
        float ss_h = 0.f;
        for (int i = tid; i < a.dim; i += bdim) {
            float hv = lf_bf(s_row[i]) * sc_e;
            hrow[i] = hv;
            ss_h += hv * hv;
        }
        ss_h = lf_warp_sum(ss_h);
        if (lane == 0) sm1[wid] = ss_h;
        __syncthreads();
        float tot_h = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_h += sm1[w];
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
        return;
    }

    float ss_e = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float v = lf_bf(erow[i]);
        ss_e += v * v;
    }
    ss_e = lf_warp_sum(ss_e);
    if (lane == 0) sm0[wid] = ss_e;
    __syncthreads();

    float tot_e = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_e += sm0[w];
    float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);

    float ss_h = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float hv = lf_bf(erow[i]) * sc_e;
        hrow[i] = hv;
        ss_h += hv * hv;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm1[wid] = ss_h;
    __syncthreads();

    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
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

// 1b. Multimodal image-span pre-norm from pre-normalized `h[M, dim]` (skipping `embed_w` + unweighted `embed_norm`)
// -> `blk.0.attn_norm` (`pre_norm_w`, `pre_eps`) -> `out_bf16` + optional `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [M, 1, 1], block = [256 or 512, 1, 1]`.
extern "C" __global__ __launch_bounds__(512, 2) void gl_prenorm_from_h_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    __shared__ float sm0[16];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;

    const float* hrow = a.h + (int64_t)row * a.dim;
    float ss_h = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float hv = hrow[i];
        ss_h += hv * hv;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm0[wid] = ss_h;
    __syncthreads();

    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm0[w];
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
extern "C" __global__ __launch_bounds__(512, 1) void gl_postnorm_res_tap_prenorm_q8(const __grid_constant__ GlimmerElemArgs a) {
    lf_pdl_wait();
    __shared__ float sm0[16];
    __shared__ float sm1[16];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;

    const float* yrow = a.sub_in + (int64_t)row * a.dim;
    float* hrow = a.h + (int64_t)row * a.dim;
    bf16_t* hrow_bf = ((bf16_t*)a.h) + (int64_t)row * a.dim;
    int tap_slot = (a.tap_or_flags == -1) ? -1 : (int)(int16_t)(a.tap_or_flags & 0xFFFF);
    bool bf16_h = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0);
    bool do_tap = (tap_slot >= 0) && (a.taps_bf16 != nullptr) && (tap_slot < a.n_taps);
    bf16_t* tap_dst = do_tap
        ? (a.taps_bf16 + ((int64_t)row * a.n_taps + tap_slot) * a.dim)
        : nullptr;

    // Ultra-fast `float4` (`128`-bit `LDG.128` / `STG.128`) register-cached path when `!out_q8` (`bdim == 512, dim <= 8192`)!
    if ((!a.out_q8 || !a.out_ds) && bdim == 512 && a.dim <= 8192 && (a.dim & 3) == 0) {
        int n4 = a.dim >> 2;
        const float4* y4 = (const float4*)yrow;
        float4* h4 = (float4*)hrow;
        uint2* h2_bf = (uint2*)hrow_bf;
        const float4* pw4 = (const float4*)a.post_norm_w;
        const float4* nw4 = (const float4*)a.pre_norm_w;
        uint2* out_u2 = (uint2*)(a.out_bf16 + (int64_t)row * a.dim);
        uint2* tap_u2 = (uint2*)tap_dst;

        float4 ry[4];
        float4 rh[4];
        float ss_y = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i4 = tid + k * 512;
            if (i4 < n4) {
                float4 yv = __ldg(y4 + i4);
                float4 hv;
                if (bf16_h) {
                    uint2 u = __ldg(h2_bf + i4);
                    hv = make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
                } else {
                    hv = __ldg(h4 + i4);
                }
                ry[k] = yv;
                rh[k] = hv;
                ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
            } else {
                ry[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                rh[k] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        ss_y = lf_warp_sum(ss_y);
        if (lane == 0) sm0[wid] = ss_y;
        __syncthreads();

        float tot_y = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_y += sm0[w];
        float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

        float ss_h = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i4 = tid + k * 512;
            if (i4 < n4) {
                float4 pw = __ldg(pw4 + i4);
                float4 hv;
                hv.x = fmaf(ry[k].x * sc_y, pw.x, rh[k].x);
                hv.y = fmaf(ry[k].y * sc_y, pw.y, rh[k].y);
                hv.z = fmaf(ry[k].z * sc_y, pw.z, rh[k].z);
                hv.w = fmaf(ry[k].w * sc_y, pw.w, rh[k].w);
                rh[k] = hv;
                uint2 packed_h = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
                if (bf16_h) {
                    h2_bf[i4] = packed_h;
                } else {
                    h4[i4] = hv;
                }
                if (tap_u2) {
                    tap_u2[i4] = packed_h;
                }
                ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            }
        }
        ss_h = lf_warp_sum(ss_h);
        if (lane == 0) sm1[wid] = ss_h;
        __syncthreads();

        float tot_h = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_h += sm1[w];
        float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i4 = tid + k * 512;
            if (i4 < n4) {
                float4 nw = __ldg(nw4 + i4);
                out_u2[i4] = make_uint2(
                    gl_pack_bf16x2(rh[k].x * sc_h * nw.x, rh[k].y * sc_h * nw.y),
                    gl_pack_bf16x2(rh[k].z * sc_h * nw.z, rh[k].w * sc_h * nw.w)
                );
            }
        }
        lf_pdl_launch();
        return;
    }

    // Fast register-cached single-read path for `bdim == 512 && a.dim <= 8192` (`dim = 6656` -> 13 elems/thread, 0 re-reads!)
    if (bdim == 512 && a.dim <= 8192 && (a.dim & 31) == 0) {
        float ry[16];
        float rh[16];
        float ss_y = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int i = tid + k * 512;
            if (i < a.dim) {
                float yv = __ldg(yrow + i);
                float hv = bf16_h ? lf_bf(__ldg(hrow_bf + i)) : __ldg(hrow + i);
                ry[k] = yv;
                rh[k] = hv;
                ss_y += yv * yv;
            } else {
                ry[k] = 0.f;
                rh[k] = 0.f;
            }
        }
        ss_y = lf_warp_sum(ss_y);
        if (lane == 0) sm0[wid] = ss_y;
        __syncthreads();

        float tot_y = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_y += sm0[w];
        float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

        float ss_h = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int i = tid + k * 512;
            if (i < a.dim) {
                float hv = rh[k] + ry[k] * sc_y * __ldg(a.post_norm_w + i);
                rh[k] = hv;
                if (bf16_h) hrow_bf[i] = lf_tobf(hv); else hrow[i] = hv;
                if (tap_dst) tap_dst[i] = lf_tobf(hv);
                ss_h += hv * hv;
            }
        }
        ss_h = lf_warp_sum(ss_h);
        if (lane == 0) sm1[wid] = ss_h;
        __syncthreads();

        float tot_h = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot_h += sm1[w];
        float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

        int64_t r_elem = (int64_t)row * a.dim;
        int64_t r_ds = (int64_t)row * (a.dim >> 4);
        int n_b32 = a.dim >> 5;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int b32 = wid + k * 16;
            if (b32 < n_b32) {
                int col = b32 * 32 + lane;
                float v = rh[k] * sc_h * __ldg(a.pre_norm_w + col);
                gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
            }
        }
        lf_pdl_launch();
        return;
    }

    float ss_y = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float yv = yrow[i];
        ss_y += yv * yv;
    }
    ss_y = lf_warp_sum(ss_y);
    if (lane == 0) sm0[wid] = ss_y;
    __syncthreads();

    float tot_y = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
    float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

    float ss_h = 0.f;
    for (int i = tid; i < a.dim; i += bdim) {
        float h_prev = bf16_h ? lf_bf(hrow_bf[i]) : hrow[i];
        float hv = h_prev + yrow[i] * sc_y * __ldg(a.post_norm_w + i);
        if (bf16_h) hrow_bf[i] = lf_tobf(hv); else hrow[i] = hv;
        if (tap_dst) tap_dst[i] = lf_tobf(hv);
        ss_h += hv * hv;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm1[wid] = ss_h;
    __syncthreads();

    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    int n_b32 = a.dim >> 5;
    int64_t r_elem = (int64_t)row * a.dim;
    int64_t r_ds = (int64_t)row * (a.dim >> 4);
    for (int b32 = wid; b32 < n_b32; b32 += n_warps) {
        int col = b32 * 32 + lane;
        float hv = bf16_h ? lf_bf(hrow_bf[col]) : hrow[col];
        float v = hv * sc_h * __ldg(a.pre_norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// 3. Per-head `hd = 128` Q/K RMSNorm + conditional normal interleaved RoPE (`(2*i, 2*i+1)`, `theta = 500000`)
// + KV cache write (uncompressed FP16 when `kv_q8 == false`, `Q8_0` when `kv_q8 == true`).
// `grid = [n_head + n_kv, M (or ceil(M / 4) when bf16_io && !kv_q8), 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_qk_norm_rope_kv(const __grid_constant__ GlimmerAttnArgs a) {
    lf_pdl_wait();
    int wg = (int)blockIdx.x;
    if (wg >= a.n_head + a.n_kv || a.m <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool use_rope = (a.split_k_and_flags & 0x20000) != 0;
    bool fused = (a.split_k_and_flags & 0x40000) != 0;
    bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
    int q_dim = a.n_head * 128;
    int kv_dim = a.n_kv * 128;
    int qkvg_stride = q_dim + 2 * kv_dim + q_dim;

    // Vectorized warp-only `uint2` (`bf16x4` / `half2x2`) + `float4` (`qk_norms`) fast path (`0` SMEM, `0` `__syncthreads()`!):
    if (bf16_io && !kv_q8) {
        bool multi_tok = (int)gridDim.y < a.m;
        int tok = multi_tok ? ((int)blockIdx.y * 4 + wid) : (int)blockIdx.y;
        if (tok >= a.m) { lf_pdl_launch(); return; }

        uint32_t pos = a.frame[0] + (uint32_t)tok;
        uint32_t rope_pos = pos;
        if (a.frame[2] == 2u) {
            const uint64_t* masks64 = (const uint64_t*)(a.frame + 4);
            rope_pos = a.frame[0] + (uint32_t)__popcll(masks64[tok]) - 1u;
        } else if (a.frame[2] != 0u) {
            rope_pos = a.frame[0] + (uint32_t)__popc(a.frame[3 + tok]) - 1u;
        }

        float sn0 = 0.f, cs0 = 1.f, sn1 = 0.f, cs1 = 1.f;
        if (use_rope && (multi_tok || wid == 0)) {
            int p0 = 2 * lane;
            int p1 = 2 * lane + 1;
            __sincosf((float)rope_pos * powf(a.rope_base, -(float)(p0 * 2) * (1.f / 128.f)), &sn0, &cs0);
            __sincosf((float)rope_pos * powf(a.rope_base, -(float)(p1 * 2) * (1.f / 128.f)), &sn1, &cs1);
        }

        if (wg < a.n_head) {
            if (!multi_tok && wid != 0) { lf_pdl_launch(); return; }
            int h = wg;
            int64_t q_off = fused
                ? ((int64_t)tok * qkvg_stride + h * 128)
                : (((int64_t)tok * a.n_head + h) * 128);
            uint2 qu = __ldg(((const uint2*)(((const bf16_t*)a.qkvg_or_q) + q_off)) + lane);
            float q0 = gl_bf2_lo(qu.x), q1 = gl_bf2_hi(qu.x), q2 = gl_bf2_lo(qu.y), q3 = gl_bf2_hi(qu.y);
            float ss = lf_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sc = rsqrtf(ss * (1.f / 128.f) + a.eps);
            float4 nw = __ldg(((const float4*)a.qk_norms) + lane);
            float x0 = q0 * sc * nw.x, x1 = q1 * sc * nw.y, x2 = q2 * sc * nw.z, x3 = q3 * sc * nw.w;
            if (use_rope) {
                float r0 = x0 * cs0 - x1 * sn0, r1 = x0 * sn0 + x1 * cs0;
                float r2 = x2 * cs1 - x3 * sn1, r3 = x2 * sn1 + x3 * cs1;
                x0 = r0; x1 = r1; x2 = r2; x3 = r3;
            }
            uint2* q_dst2 = (uint2*)(((bf16_t*)a.q_out) + ((int64_t)tok * a.n_head + h) * 128);
            q_dst2[lane] = make_uint2(gl_pack_bf16x2(x0, x1), gl_pack_bf16x2(x2, x3));
        } else {
            int kh = wg - a.n_head;
            int64_t k_off = fused
                ? ((int64_t)tok * qkvg_stride + q_dim + kh * 128)
                : (((int64_t)tok * a.n_kv + kh) * 128);
            int64_t v_off = fused
                ? ((int64_t)tok * qkvg_stride + q_dim + kv_dim + kh * 128)
                : (((int64_t)tok * a.n_kv + kh) * 128);
            int64_t slot_stride = 2LL * a.n_kv * 64;
            uint32_t slot = (a.n_swa > 0) ? (pos % (uint32_t)a.kv_len) : pos;
            uint32_t* k_dst = a.kv_cache + ((int64_t)a.layer_slot * a.kv_len + slot) * slot_stride + (int64_t)kh * 64;
            uint32_t* v_dst = k_dst + (int64_t)a.n_kv * 64;

            if (multi_tok || wid == 0) {
                const bf16_t* k_src = (fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.k_in) + k_off;
                uint2 ku = __ldg(((const uint2*)k_src) + lane);
                float k0 = gl_bf2_lo(ku.x), k1 = gl_bf2_hi(ku.x), k2 = gl_bf2_lo(ku.y), k3 = gl_bf2_hi(ku.y);
                float ss = lf_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                float sc = rsqrtf(ss * (1.f / 128.f) + a.eps);
                float4 nw = __ldg(((const float4*)(a.qk_norms + 128)) + lane);
                float x0 = k0 * sc * nw.x, x1 = k1 * sc * nw.y, x2 = k2 * sc * nw.z, x3 = k3 * sc * nw.w;
                if (use_rope) {
                    float r0 = x0 * cs0 - x1 * sn0, r1 = x0 * sn0 + x1 * cs0;
                    float r2 = x2 * cs1 - x3 * sn1, r3 = x2 * sn1 + x3 * cs1;
                    x0 = r0; x1 = r1; x2 = r2; x3 = r3;
                }
                ((uint2*)k_dst)[lane] = make_uint2(gl_pack_half2(x0, x1), gl_pack_half2(x2, x3));
            }
            if (multi_tok || wid == 1) {
                const bf16_t* v_src = (fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.v_in) + v_off;
                uint2 vu = __ldg(((const uint2*)v_src) + lane);
                ((uint2*)v_dst)[lane] = make_uint2(
                    gl_pack_half2(gl_bf2_lo(vu.x), gl_bf2_hi(vu.x)),
                    gl_pack_half2(gl_bf2_lo(vu.y), gl_bf2_hi(vu.y))
                );
            }
        }
        lf_pdl_launch();
        return;
    }

    __shared__ float sm_ss[4];
    __shared__ float sm_vec[128];
    __shared__ uint32_t sm_sc[4];

    int tok = (int)blockIdx.y;
    if (tok >= a.m) { lf_pdl_launch(); return; }

    uint32_t pos = a.frame[0] + (uint32_t)tok;
    uint32_t rope_pos = pos;
    if (a.frame[2] == 2u) {
        const uint64_t* masks64 = (const uint64_t*)(a.frame + 4);
        rope_pos = a.frame[0] + (uint32_t)__popcll(masks64[tok]) - 1u;
    } else if (a.frame[2] != 0u) {
        rope_pos = a.frame[0] + (uint32_t)__popc(a.frame[3 + tok]) - 1u;
    }

    if (wg < a.n_head) {
        int h = wg;
        int64_t q_off = fused
            ? ((int64_t)tok * qkvg_stride + h * 128)
            : (((int64_t)tok * a.n_head + h) * 128);
        float qv = bf16_io
            ? lf_bf(__ldg(((const bf16_t*)a.qkvg_or_q) + q_off + tid))
            : a.qkvg_or_q[q_off + tid];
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
            float ang = (float)rope_pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            out_q = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            out_q = sm_vec[tid];
        }
        int64_t q_dst_idx = ((int64_t)tok * a.n_head + h) * 128 + tid;
        if (bf16_io) {
            ((bf16_t*)a.q_out)[q_dst_idx] = lf_tobf(out_q);
        } else {
            a.q_out[q_dst_idx] = out_q;
        }
    } else {
        int kh = wg - a.n_head;
        int64_t k_off = fused
            ? ((int64_t)tok * qkvg_stride + q_dim + kh * 128)
            : (((int64_t)tok * a.n_kv + kh) * 128);
        int64_t v_off = fused
            ? ((int64_t)tok * qkvg_stride + q_dim + kv_dim + kh * 128)
            : (((int64_t)tok * a.n_kv + kh) * 128);

        float kv = bf16_io
            ? lf_bf(__ldg((fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.k_in) + k_off + tid))
            : (fused ? a.qkvg_or_q[k_off + tid] : a.k_in[k_off + tid]);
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
            float ang = (float)rope_pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            k_rot = sm_vec[tid];
        }
        float vv = bf16_io
            ? lf_bf(__ldg((fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.v_in) + v_off + tid))
            : (fused ? a.qkvg_or_q[v_off + tid] : a.v_in[v_off + tid]);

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

// 4a. Tensor-Core `HMMA.16816.F32.F16` + 2-stage `cp.async.cg` GQA-16 (`16 Q : 1 KV`) Split-K Decode & Verify (`M = 1..8`):
// Packs up to `128` queries (`8 tokens x 16 Q-heads`) per CTA so every 32-key KV tile is read ONCE
// across all `16..128` queries directly in IEEE `FP16` (`49,196 B` XOR-swizzled SMEM, `2 CTAs/SM`, `0` spills on `sm_120+`)!
// `grid = [ceil(M / toks_per_cta), n_kv, split_k], block = [256, 1, 1]`.
#if LF_ARCH >= 1200
#define GL_PART_BOUNDS __launch_bounds__(256, 2)
#define GL_PART_QF_CUT 4
#else
#define GL_PART_BOUNDS __launch_bounds__(256, 1)
#define GL_PART_QF_CUT 5
#endif
extern "C" __global__ GL_PART_BOUNDS void gl_attn_gqa16_tc_part(const __grid_constant__ GlimmerAttnArgs a) {
    lf_pdl_wait();
    struct SharedPartSwz {
        bf16_t k[2][32][128];
        bf16_t v[2][32][128];
    };
    struct SharedInv256 {
        const uint32_t* k_layer;
        const uint32_t* v_layer;
        int slot_stride;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
    };
    __shared__ __align__(128) SharedPartSwz sm_kv;
    __shared__ __align__(16) uint32_t s_q_hi[128][(8 - GL_PART_QF_CUT) * 8];
    __shared__ SharedInv256 s_inv;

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
    bool tree = a.frame[2] != 0;
    int root = (int)a.frame[0];

    int q_pos_min = tree ? root : base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo_all = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi_all = q_pos_max;
    int total_keys = k_hi_all - k_lo_all + 1;
    int n_tiles = (total_keys + 31) >> 5;
    int active_sk = min(split_k, max(1, n_tiles));
    if (sk >= active_sk) {
        lf_pdl_launch();
        return;
    }
    int t_per = (n_tiles + active_sk - 1) / active_sk;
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

    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf_lo[GL_PART_QF_CUT][4];
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group;
        int q_hd_a  = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_idx_b / group;
        int q_hd_b  = kh * group + (q_idx_b - q_tok_b * group);
        int64_t qoff_a = ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q);
        bool has_b = (q_idx_b < total_q);
#pragma unroll
        for (int ks = 0; ks < GL_PART_QF_CUT; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            qf_lo[ks][0] = has_a ? gl_pack_half2(a0, a1) : 0u;
            qf_lo[ks][1] = has_b ? gl_pack_half2(b0, b1) : 0u;
            qf_lo[ks][2] = has_a ? gl_pack_half2(a2, a3) : 0u;
            qf_lo[ks][3] = has_b ? gl_pack_half2(b2, b3) : 0u;
        }
#pragma unroll
        for (int ks = GL_PART_QF_CUT; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            int c0 = (ks - GL_PART_QF_CUT) * 8 + t;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            s_q_hi[q_idx_a][c0]     = has_a ? gl_pack_half2(a0, a1) : 0u;
            s_q_hi[q_idx_b][c0]     = has_b ? gl_pack_half2(b0, b1) : 0u;
            s_q_hi[q_idx_a][c0 + 4] = has_a ? gl_pack_half2(a2, a3) : 0u;
            s_q_hi[q_idx_b][c0 + 4] = has_b ? gl_pack_half2(b2, b3) : 0u;
        }
        if (tid == 0) {
            int head_u32 = kv_q8 ? 34 : 64;
            int slot_stride = 2 * a.n_kv * head_u32;
            s_inv.k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kh * head_u32;
            s_inv.v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kh) * head_u32;
            s_inv.slot_stride = slot_stride;
            s_inv.k_hi = k_hi;
            s_inv.q_pos_min = q_pos_min;
            s_inv.q_pos_max = q_pos_max;
            s_inv.total_q = total_q;
            s_inv.group = group;
            s_inv.tok_base = tok_base;
        }
        __syncthreads();
    }

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_fp16_kv_stage = [&](int st_i, int k_base) {
#pragma unroll
        for (int ht = 0; ht < 2; ++ht) {
            int idx = tid + ht * 256;
            int kr = idx >> 4;
            int u4_c = idx & 15;
            int swz_col = (u4_c ^ (kr & 7)) * 8;
            int kp = k_base + kr;
            bool ok = (kp <= s_inv.k_hi);
            int slot = ok ? ((a.n_swa > 0) ? (kp % a.kv_len) : kp) : 0;
            const void* sk_p = ok ? (const void*)(s_inv.k_layer + (int64_t)slot * s_inv.slot_stride + u4_c * 4) : (const void*)s_inv.k_layer;
            const void* sv_p = ok ? (const void*)(s_inv.v_layer + (int64_t)slot * s_inv.slot_stride + u4_c * 4) : (const void*)s_inv.v_layer;
            gl_cp_async16_pred(&sm_kv.k[st_i][kr][swz_col], sk_p, ok);
            gl_cp_async16_pred(&sm_kv.v[st_i][kr][swz_col], sv_p, ok);
        }
        lf_cp_async_commit();
    };

    int st = 0;
    if (!kv_q8 && k_lo <= s_inv.k_hi) {
        issue_fp16_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= s_inv.k_hi; k0 += 32) {
        if (!kv_q8) {
            if (k0 + 32 <= s_inv.k_hi) {
                issue_fp16_kv_stage(st ^ 1, k0 + 32);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
        } else {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                int kr = step * 8 + wid;
                int swz_col = (lane * 4) ^ ((kr & 7) << 3);
                int kp = k0 + kr;
                if (kp <= s_inv.k_hi) {
                    int slot = (a.n_swa > 0) ? (kp % a.kv_len) : kp;
                    int64_t off = (int64_t)slot * s_inv.slot_stride;
                    float kf[4], vf[4];
                    gl_warp_load_kv128_f4(s_inv.k_layer + off, lane, true, kf);
                    gl_warp_load_kv128_f4(s_inv.v_layer + off, lane, true, vf);
                    *(uint2*)&sm_kv.k[0][kr][swz_col] = make_uint2(gl_pack_half2(kf[0], kf[1]), gl_pack_half2(kf[2], kf[3]));
                    *(uint2*)&sm_kv.v[0][kr][swz_col] = make_uint2(gl_pack_half2(vf[0], vf[1]), gl_pack_half2(vf[2], vf[3]));
                } else {
                    *(uint2*)&sm_kv.k[0][kr][swz_col] = make_uint2(0u, 0u);
                    *(uint2*)&sm_kv.v[0][kr][swz_col] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < GL_PART_QF_CUT; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k_swz(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = GL_PART_QF_CUT; ks < 8; ++ks) {
                int c0 = (ks - GL_PART_QF_CUT) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k_swz(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.k_hi) && (k0 + 31 <= s_inv.q_pos_min)
                && (a.n_swa <= 0 || (s_inv.q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= q_sc; s[nt][1] *= q_sc; s[nt][2] *= q_sc; s[nt][3] *= q_sc;
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int grp = s_inv.group;
                int tb = s_inv.tok_base;
                int rt = (int)a.frame[0];
                uint32_t tr_mode = a.frame[2];
                bool is_tr = (tr_mode != 0u);
                bool qv_a = (q_idx_a < s_inv.total_q);
                bool qv_b = (q_idx_b < s_inv.total_q);
                int qta = tb + (q_idx_a / grp);
                int qtb = tb + (q_idx_b / grp);
                int qpa = rt + qta;
                int qpb = rt + qtb;
                const uint64_t* masks64_part = (const uint64_t*)(a.frame + 4);
                uint64_t aa = (is_tr && qv_a)
                    ? ((tr_mode == 2u) ? masks64_part[qta] : (uint64_t)a.frame[3 + qta])
                    : 0ULL;
                uint64_t ab = (is_tr && qv_b)
                    ? ((tr_mode == 2u) ? masks64_part[qtb] : (uint64_t)a.frame[3 + qtb])
                    : 0ULL;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qpos = (r == 0) ? qpa : qpb;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        uint64_t ancestors = (r == 0) ? aa : ab;
                        int logical = is_tr ? (rt + __popcll(ancestors) - 1) : qpos;
                        int rel = kp - rt;
                        bool visible = is_tr
                            ? (kp < rt || ((uint32_t)rel < 64u && (((ancestors >> (uint32_t)rel) & 1ULL) != 0ULL)))
                            : (kp <= qpos);
                        bool valid = qok && (kp <= s_inv.k_hi) && visible && (a.n_swa <= 0 || (logical - kp < a.n_swa));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            float val = s[nt][c] * q_sc; s[nt][c] = val; m_tile[r] = fmaxf(m_tile[r], val);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
            bool tile_all_zero_fp16 = __all_sync(
                0xffffffffu,
                (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
            );
            if (!tile_all_zero_fp16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                        gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                        gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        gl_ldsm4_vt_swz(b, sm_kv.v[st], 16 * kk, 16 * dp);
                        gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        if (!kv_q8) st ^= 1;
    }

    if (wid * 16 < s_inv.total_q) {
        int ep_split_k = a.split_k_and_flags & 0xFFFF;
        int ep_kh = (int)blockIdx.y;
        int ep_sk = (int)blockIdx.z;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = wid * 16 + r * 8 + g;
            if (qi < s_inv.total_q) {
                int tok_i = s_inv.tok_base + (qi / s_inv.group);
                int head_i = ep_kh * s_inv.group + (qi % s_inv.group);
                int64_t pidx = ((int64_t)tok_i * ep_split_k + ep_sk) * a.n_head + head_i;
                if (t == 0) {
                    a.part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                }
                float2* dst2 = (float2*)(a.part_o + pidx * 128);
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    dst2[4 * nt + t] = make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                }
            }
        }
    }
    lf_pdl_launch();
}
#undef GL_PART_QF_CUT
#undef GL_PART_BOUNDS

// 4a-wide. `512`-thread (`16`-warp = `256` queries/CTA = `16` verify tokens x `16` Q-heads in `gx = 1`!)
// Tensor-Core `HMMA.16816.F32.F16` + 2-stage `cp.async.cg` GQA-16 Split-K Verify (`9 <= M <= 64`):
// cuts Global NoPE KV traffic in HALF (`1x` vs `2x`) with `75,820 B` SMEM (`0` spills on `sm_120+`).
extern "C" __global__ __launch_bounds__(512, 1) void gl_attn_gqa16_tc_part_m16(const __grid_constant__ GlimmerAttnArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    lf_pdl_wait();
    struct SharedKv512 {
        bf16_t k[2][32][136];
        bf16_t v[2][32][136];
    };
    struct SharedInv512 {
        const uint32_t* k_layer;
        const uint32_t* v_layer;
        int slot_stride;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
    };
    __shared__ __align__(128) SharedKv512 sm_kv;
    __shared__ __align__(16) uint32_t s_q_hi[256][40];
    __shared__ SharedInv512 s_inv;

    int kh = (int)blockIdx.y;
    int sk = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (kh >= a.n_kv || sk >= split_k || a.m <= 0) { lf_pdl_launch(); return; }

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 256 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= a.m) { lf_pdl_launch(); return; }
    int n_toks = min(toks_per_cta, a.m - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..15
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    int base_pos = (int)a.frame[0] + tok_base;
    bool tree = a.frame[2] != 0;
    int root = (int)a.frame[0];

    int q_pos_min = tree ? root : base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo_all = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi_all = q_pos_max;
    int total_keys = k_hi_all - k_lo_all + 1;
    int n_tiles = (total_keys + 31) >> 5;
    int active_sk = min(split_k, max(1, n_tiles));
    if (sk >= active_sk) {
        lf_pdl_launch();
        return;
    }
    int t_per = (n_tiles + active_sk - 1) / active_sk;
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

    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf_lo[3][4];
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group;
        int q_hd_a  = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_idx_b / group;
        int q_hd_b  = kh * group + (q_idx_b - q_tok_b * group);
        int64_t qoff_a = ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q);
        bool has_b = (q_idx_b < total_q);
#pragma unroll
        for (int ks = 0; ks < 3; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            qf_lo[ks][0] = has_a ? gl_pack_half2(a0, a1) : 0u;
            qf_lo[ks][1] = has_b ? gl_pack_half2(b0, b1) : 0u;
            qf_lo[ks][2] = has_a ? gl_pack_half2(a2, a3) : 0u;
            qf_lo[ks][3] = has_b ? gl_pack_half2(b2, b3) : 0u;
        }
#pragma unroll
        for (int ks = 3; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            int c0 = (ks - 3) * 8 + t;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            s_q_hi[q_idx_a][c0]     = has_a ? gl_pack_half2(a0, a1) : 0u;
            s_q_hi[q_idx_b][c0]     = has_b ? gl_pack_half2(b0, b1) : 0u;
            s_q_hi[q_idx_a][c0 + 4] = has_a ? gl_pack_half2(a2, a3) : 0u;
            s_q_hi[q_idx_b][c0 + 4] = has_b ? gl_pack_half2(b2, b3) : 0u;
        }
        if (tid == 0) {
            int head_u32 = kv_q8 ? 34 : 64;
            int slot_stride = 2 * a.n_kv * head_u32;
            s_inv.k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kh * head_u32;
            s_inv.v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kh) * head_u32;
            s_inv.slot_stride = slot_stride;
            s_inv.k_hi = k_hi;
            s_inv.q_pos_min = q_pos_min;
            s_inv.q_pos_max = q_pos_max;
            s_inv.total_q = total_q;
            s_inv.group = group;
            s_inv.tok_base = tok_base;
        }
        __syncthreads();
    }

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_fp16_kv_stage = [&](int st_i, int k_base) {
        int kr = tid >> 4;
        int u4_c = tid & 15;
        int kp = k_base + kr;
        bool ok = (kp <= s_inv.k_hi);
        int slot = ok ? ((a.n_swa > 0) ? (kp % a.kv_len) : kp) : 0;
        const void* sk_p = ok ? (const void*)(s_inv.k_layer + (int64_t)slot * s_inv.slot_stride + u4_c * 4) : (const void*)s_inv.k_layer;
        const void* sv_p = ok ? (const void*)(s_inv.v_layer + (int64_t)slot * s_inv.slot_stride + u4_c * 4) : (const void*)s_inv.v_layer;
        gl_cp_async16_pred(&sm_kv.k[st_i][kr][u4_c * 8], sk_p, ok);
        gl_cp_async16_pred(&sm_kv.v[st_i][kr][u4_c * 8], sv_p, ok);
        lf_cp_async_commit();
    };

    int st = 0;
    if (!kv_q8 && k_lo <= s_inv.k_hi) {
        issue_fp16_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= s_inv.k_hi; k0 += 32) {
        if (!kv_q8) {
            if (k0 + 32 <= s_inv.k_hi) {
                issue_fp16_kv_stage(st ^ 1, k0 + 32);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
        } else {
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                int kr = step * 16 + wid;
                int kp = k0 + kr;
                if (kp <= s_inv.k_hi) {
                    int slot = (a.n_swa > 0) ? (kp % a.kv_len) : kp;
                    int64_t off = (int64_t)slot * s_inv.slot_stride;
                    float kf[4], vf[4];
                    gl_warp_load_kv128_f4(s_inv.k_layer + off, lane, true, kf);
                    gl_warp_load_kv128_f4(s_inv.v_layer + off, lane, true, vf);
                    *(uint2*)&sm_kv.k[0][kr][lane * 4] = make_uint2(gl_pack_half2(kf[0], kf[1]), gl_pack_half2(kf[2], kf[3]));
                    *(uint2*)&sm_kv.v[0][kr][lane * 4] = make_uint2(gl_pack_half2(vf[0], vf[1]), gl_pack_half2(vf[2], vf[3]));
                } else {
                    *(uint2*)&sm_kv.k[0][kr][lane * 4] = make_uint2(0u, 0u);
                    *(uint2*)&sm_kv.v[0][kr][lane * 4] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 3; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = 3; ks < 8; ++ks) {
                int c0 = (ks - 3) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.k_hi) && (k0 + 31 <= s_inv.q_pos_min)
                && (a.n_swa <= 0 || (s_inv.q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= q_sc; s[nt][1] *= q_sc; s[nt][2] *= q_sc; s[nt][3] *= q_sc;
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int grp = s_inv.group;
                int tb = s_inv.tok_base;
                int rt = (int)a.frame[0];
                uint32_t tr_mode = a.frame[2];
                bool is_tr = (tr_mode != 0u);
                bool qv_a = (q_idx_a < s_inv.total_q);
                bool qv_b = (q_idx_b < s_inv.total_q);
                int qta = tb + (q_idx_a / grp);
                int qtb = tb + (q_idx_b / grp);
                int qpa = rt + qta;
                int qpb = rt + qtb;
                const uint64_t* masks64_m16 = (const uint64_t*)(a.frame + 4);
                uint64_t aa = (is_tr && qv_a)
                    ? ((tr_mode == 2u) ? masks64_m16[qta] : (uint64_t)a.frame[3 + qta])
                    : 0ULL;
                uint64_t ab = (is_tr && qv_b)
                    ? ((tr_mode == 2u) ? masks64_m16[qtb] : (uint64_t)a.frame[3 + qtb])
                    : 0ULL;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qpos = (r == 0) ? qpa : qpb;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        uint64_t ancestors = (r == 0) ? aa : ab;
                        int logical = is_tr ? (rt + __popcll(ancestors) - 1) : qpos;
                        int rel = kp - rt;
                        bool visible = is_tr
                            ? (kp < rt || ((uint32_t)rel < 64u && (((ancestors >> (uint32_t)rel) & 1ULL) != 0ULL)))
                            : (kp <= qpos);
                        bool valid = qok && (kp <= s_inv.k_hi) && visible && (a.n_swa <= 0 || (logical - kp < a.n_swa));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            float val = s[nt][c] * q_sc; s[nt][c] = val; m_tile[r] = fmaxf(m_tile[r], val);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
            bool tile_all_zero_fp16 = __all_sync(
                0xffffffffu,
                (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
            );
            if (!tile_all_zero_fp16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                        gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                        gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        gl_ldsm4_vt(b, sm_kv.v[st], 16 * kk, 16 * dp);
                        gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        if (!kv_q8) st ^= 1;
    }

    if (wid * 16 < s_inv.total_q) {
        int ep_split_k = a.split_k_and_flags & 0xFFFF;
        int ep_kh = (int)blockIdx.y;
        int ep_sk = (int)blockIdx.z;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = wid * 16 + r * 8 + g;
            if (qi < s_inv.total_q) {
                int tok_i = s_inv.tok_base + (qi / s_inv.group);
                int head_i = ep_kh * s_inv.group + (qi % s_inv.group);
                int64_t pidx = ((int64_t)tok_i * ep_split_k + ep_sk) * a.n_head + head_i;
                if (t == 0) {
                    a.part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                }
                float2* dst2 = (float2*)(a.part_o + pidx * 128);
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    dst2[4 * nt + t] = make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                }
            }
        }
    }
    lf_pdl_launch();
#endif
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

    int active_sk;
    if ((a.split_k_and_flags & GL_ATTN_FLAG_PAGED_BATCHED) != 0) {
        int q_pos = max(0, ((const int32_t*)a.frame)[m]);
        int k_lo_all = (a.n_swa > 0 && q_pos + 1 > a.n_swa + 31) ? (q_pos + 1 - a.n_swa - 31) : 0;
        int n_tiles = (q_pos - k_lo_all + 32) >> 5;
        active_sk = min(split_k, max(1, n_tiles));
    } else {
        int group = a.n_head / a.n_kv;
        int q_cap = ((a.split_k_and_flags & 0x80000) != 0) ? 256 : 128;
        int toks_per_cta = max(1, q_cap / group);
        int tok_base = (m / toks_per_cta) * toks_per_cta;
        int n_toks = min(toks_per_cta, a.m - tok_base);
        int base_pos = (int)a.frame[0] + tok_base;
        int q_pos_min = (a.frame[2] != 0) ? (int)a.frame[0] : base_pos;
        int q_pos_max = base_pos + n_toks - 1;
        int k_lo_all = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
        int n_tiles = (q_pos_max - k_lo_all + 32) >> 5;
        active_sk = min(split_k, max(1, n_tiles));
    }

    float m_tot = -INFINITY;
    for (int sk = 0; sk < active_sk; ++sk) {
        float2 ml = a.part_ml[((int64_t)m * split_k + sk) * a.n_head + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.f;
    float o_tot = 0.f;
    if (isfinite(m_tot)) {
        for (int sk = 0; sk < active_sk; ++sk) {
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
    bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
    float gv = gl_load_gate1(a.gate_in, (int64_t)m * a.gate_row_stride + h * 128, tid, bf16_io);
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

// 4c. Multi-slot paged batched Q/K RMSNorm + conditional NeoX RoPE + per-slot SWA-2048 ring / 256-token paged Global KV write.
// Each row `r in 0..m` reads `(slot_id = row_slots[r], pos = row_positions[r])`.
// `grid = [n_head + n_kv, M (or ceil(M / 4) when bf16_io && !kv_q8), 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_qk_norm_rope_kv_paged_batched(
    const __grid_constant__ GlimmerPagedAttnArgs a
) {
    lf_pdl_wait();
    int wg = (int)blockIdx.x;
    if (wg >= a.n_head + a.n_kv || a.m <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool use_rope = (a.split_k_and_flags & 0x20000) != 0;
    bool fused = (a.split_k_and_flags & 0x40000) != 0;
    bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
    int q_dim = a.n_head * 128;
    int kv_dim = a.n_kv * 128;
    int qkvg_stride = q_dim + 2 * kv_dim + q_dim;

    if (bf16_io && !kv_q8) {
        bool multi_tok = (int)gridDim.y < a.m;
        int tok = multi_tok ? ((int)blockIdx.y * 4 + wid) : (int)blockIdx.y;
        if (tok >= a.m) { lf_pdl_launch(); return; }

        int slot_id = a.row_slots[tok];
        int pos_i = a.row_positions[tok];
        if (slot_id < 0 || pos_i < 0) { lf_pdl_launch(); return; }
        uint32_t pos = (uint32_t)pos_i;
        uint32_t rope_pos = pos;
        if (a.row_tree_masks) {
            uint32_t mask = a.row_tree_masks[tok];
            if (mask != 0u) {
                uint32_t wi = 31u - (uint32_t)__clz(mask);
                rope_pos = (pos - wi) + (uint32_t)__popc(mask) - 1u;
            }
        }

        float sn0 = 0.f, cs0 = 1.f, sn1 = 0.f, cs1 = 1.f;
        if (use_rope && (multi_tok || wid == 0)) {
            int p0 = 2 * lane;
            int p1 = 2 * lane + 1;
            __sincosf((float)rope_pos * powf(a.rope_base, -(float)(p0 * 2) * (1.f / 128.f)), &sn0, &cs0);
            __sincosf((float)rope_pos * powf(a.rope_base, -(float)(p1 * 2) * (1.f / 128.f)), &sn1, &cs1);
        }

        if (wg < a.n_head) {
            if (!multi_tok && wid != 0) { lf_pdl_launch(); return; }
            int h = wg;
            int64_t q_off = fused
                ? ((int64_t)tok * qkvg_stride + h * 128)
                : (((int64_t)tok * a.n_head + h) * 128);
            uint2 qu = __ldg(((const uint2*)(((const bf16_t*)a.qkvg_or_q) + q_off)) + lane);
            float q0 = gl_bf2_lo(qu.x), q1 = gl_bf2_hi(qu.x), q2 = gl_bf2_lo(qu.y), q3 = gl_bf2_hi(qu.y);
            float ss = lf_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            float sc = rsqrtf(ss * (1.f / 128.f) + a.eps);
            float4 nw = __ldg(((const float4*)a.qk_norms) + lane);
            float x0 = q0 * sc * nw.x, x1 = q1 * sc * nw.y, x2 = q2 * sc * nw.z, x3 = q3 * sc * nw.w;
            if (use_rope) {
                float r0 = x0 * cs0 - x1 * sn0, r1 = x0 * sn0 + x1 * cs0;
                float r2 = x2 * cs1 - x3 * sn1, r3 = x2 * sn1 + x3 * cs1;
                x0 = r0; x1 = r1; x2 = r2; x3 = r3;
            }
            uint2* q_dst2 = (uint2*)(((bf16_t*)a.q_out) + ((int64_t)tok * a.n_head + h) * 128);
            q_dst2[lane] = make_uint2(gl_pack_bf16x2(x0, x1), gl_pack_bf16x2(x2, x3));
        } else {
            int kh = wg - a.n_head;
            int64_t k_off = fused
                ? ((int64_t)tok * qkvg_stride + q_dim + kh * 128)
                : (((int64_t)tok * a.n_kv + kh) * 128);
            int64_t v_off = fused
                ? ((int64_t)tok * qkvg_stride + q_dim + kv_dim + kh * 128)
                : (((int64_t)tok * a.n_kv + kh) * 128);
            int64_t slot_stride = 2LL * a.n_kv * 64;
            uint32_t* k_dst;
            if (a.n_swa > 0) {
                uint32_t ring_slot = pos % (uint32_t)a.kv_len;
                k_dst = a.kv_pool
                    + (((int64_t)slot_id * a.n_pool_layers + a.layer_slot) * a.kv_len + ring_slot) * slot_stride
                    + (int64_t)kh * 64;
            } else {
                int phys_page = a.page_table[(int64_t)slot_id * a.max_pages_per_slot + (pos >> 8)];
                if (phys_page < 0) { lf_pdl_launch(); return; }
                k_dst = a.kv_pool
                    + (((int64_t)phys_page * a.n_pool_layers + a.layer_slot) * 256 + (pos & 255u)) * slot_stride
                    + (int64_t)kh * 64;
            }
            uint32_t* v_dst = k_dst + (int64_t)a.n_kv * 64;

            if (multi_tok || wid == 0) {
                const bf16_t* k_src = (fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.k_in) + k_off;
                uint2 ku = __ldg(((const uint2*)k_src) + lane);
                float k0 = gl_bf2_lo(ku.x), k1 = gl_bf2_hi(ku.x), k2 = gl_bf2_lo(ku.y), k3 = gl_bf2_hi(ku.y);
                float ss = lf_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
                float sc = rsqrtf(ss * (1.f / 128.f) + a.eps);
                float4 nw = __ldg(((const float4*)(a.qk_norms + 128)) + lane);
                float x0 = k0 * sc * nw.x, x1 = k1 * sc * nw.y, x2 = k2 * sc * nw.z, x3 = k3 * sc * nw.w;
                if (use_rope) {
                    float r0 = x0 * cs0 - x1 * sn0, r1 = x0 * sn0 + x1 * cs0;
                    float r2 = x2 * cs1 - x3 * sn1, r3 = x2 * sn1 + x3 * cs1;
                    x0 = r0; x1 = r1; x2 = r2; x3 = r3;
                }
                ((uint2*)k_dst)[lane] = make_uint2(gl_pack_half2(x0, x1), gl_pack_half2(x2, x3));
            }
            if (multi_tok || wid == 1) {
                const bf16_t* v_src = (fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.v_in) + v_off;
                uint2 vu = __ldg(((const uint2*)v_src) + lane);
                ((uint2*)v_dst)[lane] = make_uint2(
                    gl_pack_half2(gl_bf2_lo(vu.x), gl_bf2_hi(vu.x)),
                    gl_pack_half2(gl_bf2_lo(vu.y), gl_bf2_hi(vu.y))
                );
            }
        }
        lf_pdl_launch();
        return;
    }

    __shared__ float sm_ss[4];
    __shared__ float sm_vec[128];
    __shared__ uint32_t sm_sc[4];

    int tok = (int)blockIdx.y;
    if (tok >= a.m) { lf_pdl_launch(); return; }
    int slot_id = a.row_slots[tok];
    int pos_i = a.row_positions[tok];
    if (slot_id < 0 || pos_i < 0) { lf_pdl_launch(); return; }
    uint32_t pos = (uint32_t)pos_i;
    uint32_t rope_pos = pos;
    if (a.row_tree_masks) {
        uint32_t mask = a.row_tree_masks[tok];
        if (mask != 0u) {
            uint32_t wi = 31u - (uint32_t)__clz(mask);
            rope_pos = (pos - wi) + (uint32_t)__popc(mask) - 1u;
        }
    }

    if (wg < a.n_head) {
        int h = wg;
        int64_t q_off = fused
            ? ((int64_t)tok * qkvg_stride + h * 128)
            : (((int64_t)tok * a.n_head + h) * 128);
        float qv = bf16_io
            ? lf_bf(__ldg(((const bf16_t*)a.qkvg_or_q) + q_off + tid))
            : a.qkvg_or_q[q_off + tid];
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
            float ang = (float)rope_pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            out_q = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            out_q = sm_vec[tid];
        }
        int64_t q_dst_idx = ((int64_t)tok * a.n_head + h) * 128 + tid;
        if (bf16_io) {
            ((bf16_t*)a.q_out)[q_dst_idx] = lf_tobf(out_q);
        } else {
            a.q_out[q_dst_idx] = out_q;
        }
    } else {
        int kh = wg - a.n_head;
        int64_t k_off = fused
            ? ((int64_t)tok * qkvg_stride + q_dim + kh * 128)
            : (((int64_t)tok * a.n_kv + kh) * 128);
        int64_t v_off = fused
            ? ((int64_t)tok * qkvg_stride + q_dim + kv_dim + kh * 128)
            : (((int64_t)tok * a.n_kv + kh) * 128);

        float kv = bf16_io
            ? lf_bf(__ldg((fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.k_in) + k_off + tid))
            : (fused ? a.qkvg_or_q[k_off + tid] : a.k_in[k_off + tid]);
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
            float ang = (float)rope_pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = ((tid & 1) == 0) ? (x0 * cs - x1 * sn) : (x0 * sn + x1 * cs);
        } else {
            k_rot = sm_vec[tid];
        }
        float vv = bf16_io
            ? lf_bf(__ldg((fused ? (const bf16_t*)a.qkvg_or_q : (const bf16_t*)a.v_in) + v_off + tid))
            : (fused ? a.qkvg_or_q[v_off + tid] : a.v_in[v_off + tid]);

        int head_u32 = kv_q8 ? 34 : 64;
        int64_t slot_stride = 2LL * a.n_kv * head_u32;
        uint32_t* k_dst;
        if (a.n_swa > 0) {
            uint32_t ring_slot = pos % (uint32_t)a.kv_len;
            k_dst = a.kv_pool
                + (((int64_t)slot_id * a.n_pool_layers + a.layer_slot) * a.kv_len + ring_slot) * slot_stride
                + (int64_t)kh * head_u32;
        } else {
            int phys_page = a.page_table[(int64_t)slot_id * a.max_pages_per_slot + (pos >> 8)];
            if (phys_page < 0) { lf_pdl_launch(); return; }
            k_dst = a.kv_pool
                + (((int64_t)phys_page * a.n_pool_layers + a.layer_slot) * 256 + (pos & 255u)) * slot_stride
                + (int64_t)kh * head_u32;
        }
        uint32_t* v_dst = k_dst + (int64_t)a.n_kv * head_u32;

        gl_store_kv128(k_dst, k_rot, tid, wid, lane, kv_q8, sm_sc);
        __syncthreads();
        gl_store_kv128(v_dst, vv, tid, wid, lane, kv_q8, sm_sc);
    }
    lf_pdl_launch();
}

// 4d. Multi-slot paged batched Tensor-Core `HMMA.16816.F32.F16` + 2-stage `cp.async.cg` GQA-16 (`16 Q : 1 KV`) Split-K
// Decode, Batched `DFlash-2` Verify (`M = B * W`), and Ragged Prefill:
// CTA `(row_r, kh, sk)` computes all `group` (`16`) GQA query heads of row `row_r` (`100%` `m16n8k16` tile utilization
// for a single independent row!) against `(slot_id = row_slots[row_r], q_pos = row_positions[row_r])`,
// reading either per-slot `FP16` SWA-2048 ring or `256`-token paged `FP16`/`Q8_0` Global KV (`36.1 KiB` SMEM, `2 CTAs/SM`, `0` spills).
// `grid = [M, n_kv, split_k], block = [256, 1, 1]`.
#if LF_ARCH >= 1200
#define GL_PAGED_PART_BOUNDS __launch_bounds__(256, 2)
#define GL_PAGED_QF_CUT 4
#else
#define GL_PAGED_PART_BOUNDS __launch_bounds__(256, 1)
#define GL_PAGED_QF_CUT 5
#endif
extern "C" __global__ GL_PAGED_PART_BOUNDS void gl_attn_paged_batched_gqa16_tc_part(
    const __grid_constant__ GlimmerPagedAttnArgs a
) {
    lf_pdl_wait();
    struct SharedPagedSwz {
        bf16_t k[2][32][128];
        bf16_t v[2][32][128];
    };
    struct SharedPagedInv {
        const uint32_t* swa_k_base;
        const int32_t* slot_page_table;
        int slot_stride;
        int v_head_delta;
        int k_hi;
        int group;
        int total_q;
        int min_rt;
        int max_logical;
        int row_q_pos[4];
        uint32_t row_tmask[4];
        int row_rt[4];
        int row_logical[4];
    };
    __shared__ __align__(128) SharedPagedSwz sm_kv;
    __shared__ __align__(16) uint32_t s_q_hi[64][(8 - GL_PAGED_QF_CUT) * 8];
    __shared__ SharedPagedInv s_inv;

    int rows_per_cta = max(1, (a.split_k_and_flags >> 24) & 0x1F);
    int row_base = (int)blockIdx.x * rows_per_cta;
    int kh = (int)blockIdx.y;
    int sk = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (row_base >= a.m || kh >= a.n_kv || sk >= split_k || a.m <= 0) { lf_pdl_launch(); return; }
    int n_rows = min(rows_per_cta, min(4, a.m - row_base));

    int slot_id = a.row_slots[row_base];
    int q_pos0 = a.row_positions[row_base];
    if (slot_id < 0 || q_pos0 < 0) { lf_pdl_launch(); return; }

    int group = min(32, a.n_head / a.n_kv);
    int total_q = min(64, n_rows * group);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;

    int k_lo_all = 0x7fffffff;
    int k_hi_all = -1;
    int min_rt = 0x7fffffff;
    int max_logical = 0;
    for (int ri = 0; ri < n_rows; ++ri) {
        int qp_i = a.row_positions[row_base + ri];
        uint32_t tm_i = a.row_tree_masks ? a.row_tree_masks[row_base + ri] : 0u;
        int rt_i = tm_i ? (qp_i - (31 - __clz(tm_i))) : qp_i;
        int lg_i = tm_i ? (rt_i + __popc(tm_i) - 1) : qp_i;
        int klo_i = (a.n_swa > 0 && rt_i + 1 > a.n_swa) ? (rt_i + 1 - a.n_swa) : 0;
        k_lo_all = min(k_lo_all, klo_i);
        k_hi_all = max(k_hi_all, qp_i);
        min_rt = min(min_rt, tm_i ? rt_i : (qp_i + 1));
        max_logical = max(max_logical, lg_i);
        if (tid == ri) {
            s_inv.row_q_pos[ri] = qp_i;
            s_inv.row_tmask[ri] = tm_i;
            s_inv.row_rt[ri] = rt_i;
            s_inv.row_logical[ri] = lg_i;
        }
    }
    int total_keys = k_hi_all - k_lo_all + 1;
    int n_tiles = (total_keys + 31) >> 5;
    int active_sk = min(split_k, max(1, n_tiles));

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;

    int t_per = (n_tiles + active_sk - 1) / active_sk;
    int t_lo = sk * t_per;
    int t_hi = min(n_tiles, t_lo + t_per);

    if (sk >= active_sk || t_lo >= t_hi) {
        if (t == 0 && wid * 16 < total_q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = (r == 0) ? q_idx_a : q_idx_b;
                if (qi < total_q) {
                    int ri = qi / group;
                    int head_i = kh * group + (qi - ri * group);
                    int64_t pidx = ((int64_t)(row_base + ri) * split_k + sk) * a.n_head + head_i;
                    a.part_ml[pidx] = make_float2(-INFINITY, 0.f);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    int k_lo = k_lo_all + t_lo * 32;
    int k_hi = min(k_hi_all, k_lo_all + t_hi * 32 - 1);

    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf_lo[GL_PAGED_QF_CUT][4];
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        bool has_a = (q_idx_a < total_q);
        bool has_b = (q_idx_b < total_q);
        int ri_a = has_a ? (q_idx_a / group) : 0;
        int ri_b = has_b ? (q_idx_b / group) : 0;
        int q_hd_a = kh * group + (q_idx_a - ri_a * group);
        int q_hd_b = kh * group + (q_idx_b - ri_b * group);
        int64_t qoff_a = ((int64_t)(row_base + ri_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(row_base + ri_b) * a.n_head + q_hd_b) * 128;
#pragma unroll
        for (int ks = 0; ks < GL_PAGED_QF_CUT; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            qf_lo[ks][0] = has_a ? gl_pack_half2(a0, a1) : 0u;
            qf_lo[ks][1] = has_b ? gl_pack_half2(b0, b1) : 0u;
            qf_lo[ks][2] = has_a ? gl_pack_half2(a2, a3) : 0u;
            qf_lo[ks][3] = has_b ? gl_pack_half2(b2, b3) : 0u;
        }
        if (wid * 16 < total_q) {
#pragma unroll
            for (int ks = GL_PAGED_QF_CUT; ks < 8; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                int c0 = (ks - GL_PAGED_QF_CUT) * 8 + t;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
                if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
                if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
                if (q_idx_a < 64) {
                    s_q_hi[q_idx_a][c0]     = has_a ? gl_pack_half2(a0, a1) : 0u;
                    s_q_hi[q_idx_a][c0 + 4] = has_a ? gl_pack_half2(a2, a3) : 0u;
                }
                if (q_idx_b < 64) {
                    s_q_hi[q_idx_b][c0]     = has_b ? gl_pack_half2(b0, b1) : 0u;
                    s_q_hi[q_idx_b][c0 + 4] = has_b ? gl_pack_half2(b2, b3) : 0u;
                }
            }
        }
        if (tid == 0) {
            int head_u32 = kv_q8 ? 34 : 64;
            int slot_stride = 2 * a.n_kv * head_u32;
            s_inv.swa_k_base = (a.n_swa > 0)
                ? (a.kv_pool + ((int64_t)slot_id * a.n_pool_layers + a.layer_slot) * a.kv_len * slot_stride + (int64_t)kh * head_u32)
                : nullptr;
            s_inv.slot_page_table = (a.n_swa > 0)
                ? nullptr
                : (a.page_table + (int64_t)slot_id * a.max_pages_per_slot);
            s_inv.slot_stride = slot_stride;
            s_inv.v_head_delta = a.n_kv * head_u32;
            s_inv.k_hi = k_hi;
            s_inv.group = group;
            s_inv.total_q = total_q;
            s_inv.min_rt = min_rt;
            s_inv.max_logical = max_logical;
        }
        __syncthreads();
    }

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_fp16_kv_stage = [&](int st_i, int k_base) {
        if (a.n_swa > 0) {
#pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                int idx = tid + ht * 256;
                int kr = idx >> 4;
                int u4_c = idx & 15;
                int swz_col = (u4_c ^ (kr & 7)) * 8;
                int kp = k_base + kr;
                bool ok = (kp <= s_inv.k_hi);
                int ring_slot = ok ? (kp % a.kv_len) : 0;
                const uint32_t* tk = s_inv.swa_k_base + (int64_t)ring_slot * s_inv.slot_stride + u4_c * 4;
                const uint32_t* tv = tk + s_inv.v_head_delta;
                gl_cp_async16_pred(&sm_kv.k[st_i][kr][swz_col], ok ? (const void*)tk : (const void*)a.kv_pool, ok);
                gl_cp_async16_pred(&sm_kv.v[st_i][kr][swz_col], ok ? (const void*)tv : (const void*)a.kv_pool, ok);
            }
        } else {
            // `k_base` is 32-token aligned (`k_lo_all == 0`), so `[k_base .. k_base + 31]` always lies inside one 256-token page.
            int phys_page = (k_base <= s_inv.k_hi) ? s_inv.slot_page_table[k_base >> 8] : -1;
            bool page_ok = (phys_page >= 0);
            const uint32_t* page_k0 = page_ok
                ? (a.kv_pool
                    + (((int64_t)phys_page * a.n_pool_layers + a.layer_slot) * 256 + (k_base & 255)) * s_inv.slot_stride
                    + (int64_t)kh * 64)
                : a.kv_pool;
#pragma unroll
            for (int ht = 0; ht < 2; ++ht) {
                int idx = tid + ht * 256;
                int kr = idx >> 4;
                int u4_c = idx & 15;
                int swz_col = (u4_c ^ (kr & 7)) * 8;
                int kp = k_base + kr;
                bool ok = page_ok && (kp <= s_inv.k_hi);
                const uint32_t* tk = page_k0 + (int64_t)kr * s_inv.slot_stride + u4_c * 4;
                const uint32_t* tv = tk + s_inv.v_head_delta;
                gl_cp_async16_pred(&sm_kv.k[st_i][kr][swz_col], ok ? (const void*)tk : (const void*)a.kv_pool, ok);
                gl_cp_async16_pred(&sm_kv.v[st_i][kr][swz_col], ok ? (const void*)tv : (const void*)a.kv_pool, ok);
            }
        }
        lf_cp_async_commit();
    };

    int st = 0;
    if (!kv_q8 && k_lo <= s_inv.k_hi) {
        issue_fp16_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= s_inv.k_hi; k0 += 32) {
        if (!kv_q8) {
            if (k0 + 32 <= s_inv.k_hi) {
                issue_fp16_kv_stage(st ^ 1, k0 + 32);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
        } else {
            int phys_page = (a.n_swa > 0) ? 0 : ((k0 <= s_inv.k_hi) ? s_inv.slot_page_table[k0 >> 8] : -1);
            bool page_ok = (a.n_swa > 0) || (phys_page >= 0);
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                int kr = step * 8 + wid;
                int swz_col = (lane * 4) ^ ((kr & 7) << 3);
                int kp = k0 + kr;
                if (page_ok && kp <= s_inv.k_hi) {
                    const uint32_t* tk = (a.n_swa > 0)
                        ? (s_inv.swa_k_base + (int64_t)(kp % a.kv_len) * s_inv.slot_stride)
                        : (a.kv_pool
                            + (((int64_t)phys_page * a.n_pool_layers + a.layer_slot) * 256 + (kp & 255)) * s_inv.slot_stride
                            + (int64_t)kh * 34);
                    float kf[4], vf[4];
                    gl_warp_load_kv128_f4(tk, lane, true, kf);
                    gl_warp_load_kv128_f4(tk + s_inv.v_head_delta, lane, true, vf);
                    *(uint2*)&sm_kv.k[0][kr][swz_col] = make_uint2(gl_pack_half2(kf[0], kf[1]), gl_pack_half2(kf[2], kf[3]));
                    *(uint2*)&sm_kv.v[0][kr][swz_col] = make_uint2(gl_pack_half2(vf[0], vf[1]), gl_pack_half2(vf[2], vf[3]));
                } else {
                    *(uint2*)&sm_kv.k[0][kr][swz_col] = make_uint2(0u, 0u);
                    *(uint2*)&sm_kv.v[0][kr][swz_col] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < GL_PAGED_QF_CUT; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k_swz(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = GL_PAGED_QF_CUT; ks < 8; ++ks) {
                int c0 = (ks - GL_PAGED_QF_CUT) * 8 + t;
                int qa_s = q_idx_a & 63;
                int qb_s = q_idx_b & 63;
                uint32_t qh[4] = {
                    s_q_hi[qa_s][c0],     s_q_hi[qb_s][c0],
                    s_q_hi[qa_s][c0 + 4], s_q_hi[qb_s][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k_swz(b, sm_kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q)
                && (k0 + 31 < s_inv.min_rt)
                && (a.n_swa <= 0 || (s_inv.max_logical - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] *= q_sc; s[nt][1] *= q_sc; s[nt][2] *= q_sc; s[nt][3] *= q_sc;
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int grp = s_inv.group;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qi_cur = (r == 0) ? q_idx_a : q_idx_b;
                        bool qok = (qi_cur < s_inv.total_q);
                        int ri = qok ? ((grp == 16) ? (qi_cur >> 4) : ((grp == 8) ? (qi_cur >> 3) : (qi_cur / grp))) : 0;
                        int qp = s_inv.row_q_pos[ri];
                        uint32_t tmask = s_inv.row_tmask[ri];
                        int rt = s_inv.row_rt[ri];
                        int logical = s_inv.row_logical[ri];
                        int rel = kp - rt;
                        bool visible = tmask
                            ? (kp < rt || ((uint32_t)rel < 32u && (((tmask >> (uint32_t)rel) & 1u) != 0u)))
                            : (kp <= qp);
                        bool valid = qok && (kp <= s_inv.k_hi) && visible && (a.n_swa <= 0 || (logical - kp < a.n_swa));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            float val = s[nt][c] * q_sc; s[nt][c] = val; m_tile[r] = fmaxf(m_tile[r], val);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
            bool tile_all_zero_fp16 = __all_sync(
                0xffffffffu,
                (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
            );
            if (!tile_all_zero_fp16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                        gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                        gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        gl_ldsm4_vt_swz(b, sm_kv.v[st], 16 * kk, 16 * dp);
                        gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        if (!kv_q8) st ^= 1;
    }

    if (wid * 16 < s_inv.total_q) {
        int ep_split_k = a.split_k_and_flags & 0xFFFF;
        int ep_kh = (int)blockIdx.y;
        int ep_sk = (int)blockIdx.z;
        bool fused_gate_out = (a.split_k_and_flags & 0x800000) != 0;
        if (fused_gate_out) {
            const uint32_t* gate_bf2 = (const uint32_t*)a.k_in;
            uint32_t* out_bf2 = (uint32_t*)a.v_in;
            int gate_stride_u32 = (a.n_head + a.n_kv) * 128; // (2*nh + 2*nkv)*128 bf16 = (nh + nkv)*128 u32
            int out_stride_u32 = a.n_head * 64;              // nh*128 bf16 = nh*64 u32
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < s_inv.total_q) {
                    int ri = qi / s_inv.group;
                    int head_i = ep_kh * s_inv.group + (qi - ri * s_inv.group);
                    int m_row = row_base + ri;
                    float lr = l[r];
                    bool l_pos = (lr > 0.f);
                    const uint32_t* g_row = gate_bf2 + (int64_t)m_row * gate_stride_u32 + head_i * 64;
                    uint32_t* d_row = out_bf2 + (int64_t)m_row * out_stride_u32 + head_i * 64;
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int u_idx = 4 * nt + t;
                        uint32_t gw = __ldg(g_row + u_idx);
                        float g0 = __uint_as_float((gw & 0xFFFFu) << 16);
                        float g1 = __uint_as_float(gw & 0xFFFF0000u);
                        float sdpa0 = l_pos ? (o[nt][2 * r + 0] / lr) : 0.f;
                        float sdpa1 = l_pos ? (o[nt][2 * r + 1] / lr) : 0.f;
                        float v0 = sdpa0 / (1.f + expf(-g0));
                        float v1 = sdpa1 / (1.f + expf(-g1));
                        d_row[u_idx] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < s_inv.total_q) {
                    int ri = qi / s_inv.group;
                    int head_i = ep_kh * s_inv.group + (qi - ri * s_inv.group);
                    int64_t pidx = ((int64_t)(row_base + ri) * ep_split_k + ep_sk) * a.n_head + head_i;
                    if (t == 0) {
                        a.part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                    }
                    float2* dst2 = (float2*)(a.part_o + pidx * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        dst2[4 * nt + t] = make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}
#undef GL_PAGED_QF_CUT
#undef GL_PAGED_PART_BOUNDS

// 5a. GQA-Grouped FlashAttention-2 Tensor-Core (`HMMA.16816.F16` + 2-stage `cp.async.cg`) for uncompressed `FP16` KV
// (`2 CTAs/SM`, `__launch_bounds__(256, 2)`, `47 KiB` SMEM, `STACK:0, LOCAL:0`!).
#if LF_ARCH >= 1200
#define GL_FA2_BOUNDS __launch_bounds__(256, 2)
#else
#define GL_FA2_BOUNDS __launch_bounds__(256, 1)
#endif
extern "C" __global__ GL_FA2_BOUNDS void gl_attn_prefill_tc(const __grid_constant__ GlimmerAttnArgs a) {
    union SharedFa2Fp16 {
        struct {
            bf16_t k[2][32][136];
            bf16_t v[2][32][136];
        } kv;
        float out[16][132];
    };
    struct SharedInvFa2 {
        const uint32_t* k_layer;
        const uint32_t* v_layer;
        int64_t slot_stride;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
    };
    __shared__ __align__(128) SharedFa2Fp16 sm;
    __shared__ __align__(16) uint32_t s_q_hi[128][24];
    __shared__ SharedInvFa2 s_inv;

    int kh = (int)blockIdx.y;
    if (kh >= a.n_kv || a.m <= 0) return;

    int group_init = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group_init);
    int tok_base_init = (int)blockIdx.x * toks_per_cta;
    if (tok_base_init >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base_init);
    int total_q_init = n_toks * group_init;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int base_pos_init = (int)a.frame[0] + tok_base_init;
    int k_lo = (a.n_swa > 0 && base_pos_init + 1 > a.n_swa) ? (base_pos_init + 1 - a.n_swa) : 0;
    if (tid == 0) {
        int64_t ss = 2LL * a.n_kv * 64;
        s_inv.slot_stride = ss;
        s_inv.k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * ss + (int64_t)kh * 64;
        s_inv.v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * ss + (int64_t)(a.n_kv + kh) * 64;
        s_inv.k_hi = base_pos_init + n_toks - 1;
        s_inv.q_pos_min = base_pos_init;
        s_inv.q_pos_max = base_pos_init + n_toks - 1;
        s_inv.total_q = total_q_init;
        s_inv.group = group_init;
        s_inv.tok_base = tok_base_init;
    }

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    constexpr float LOG2E = 1.4426950408889634074f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf_lo[5][4];
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group_init;
        int q_hd_a  = kh * group_init + (q_idx_a - q_tok_a * group_init);
        int q_tok_b = q_idx_b / group_init;
        int q_hd_b  = kh * group_init + (q_idx_b - q_tok_b * group_init);
        int64_t qoff_a = ((int64_t)(tok_base_init + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base_init + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q_init);
        bool has_b = (q_idx_b < total_q_init);
#pragma unroll
        for (int ks = 0; ks < 5; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            qf_lo[ks][0] = has_a ? gl_pack_half2(a0 * q_sc, a1 * q_sc) : 0u;
            qf_lo[ks][1] = has_b ? gl_pack_half2(b0 * q_sc, b1 * q_sc) : 0u;
            qf_lo[ks][2] = has_a ? gl_pack_half2(a2 * q_sc, a3 * q_sc) : 0u;
            qf_lo[ks][3] = has_b ? gl_pack_half2(b2 * q_sc, b3 * q_sc) : 0u;
        }
#pragma unroll
        for (int ks = 5; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            int c0 = (ks - 5) * 8 + t;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
            if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
            s_q_hi[q_idx_a][c0]     = has_a ? gl_pack_half2(a0 * q_sc, a1 * q_sc) : 0u;
            s_q_hi[q_idx_b][c0]     = has_b ? gl_pack_half2(b0 * q_sc, b1 * q_sc) : 0u;
            s_q_hi[q_idx_a][c0 + 4] = has_a ? gl_pack_half2(a2 * q_sc, a3 * q_sc) : 0u;
            s_q_hi[q_idx_b][c0 + 4] = has_b ? gl_pack_half2(b2 * q_sc, b3 * q_sc) : 0u;
        }
        __syncthreads();
    }

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_fp16_kv_stage = [&](int st_i, int k_base) {
        const uint32_t* kl = s_inv.k_layer;
        const uint32_t* vl = s_inv.v_layer;
        int64_t ss = s_inv.slot_stride;
        int khi = s_inv.k_hi;
        for (int idx = tid; idx < 512; idx += (int)blockDim.x) {
            int kr = idx >> 4;
            int u4_c = idx & 15;
            int kp = k_base + kr;
            bool ok = (kp <= khi);
            int slot = ok ? ((a.n_swa > 0) ? (kp % a.kv_len) : kp) : 0;
            const void* sk_p = ok ? (const void*)(kl + (int64_t)slot * ss + u4_c * 4) : (const void*)kl;
            const void* sv_p = ok ? (const void*)(vl + (int64_t)slot * ss + u4_c * 4) : (const void*)vl;
            gl_cp_async16_pred(&sm.kv.k[st_i][kr][u4_c * 8], sk_p, ok);
            gl_cp_async16_pred(&sm.kv.v[st_i][kr][u4_c * 8], sv_p, ok);
        }
        lf_cp_async_commit();
    };

    int st = 0;
    if (k_lo <= s_inv.k_hi) {
        issue_fp16_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= s_inv.k_hi; k0 += 32) {
        if (k0 + 32 <= s_inv.k_hi) {
            issue_fp16_kv_stage(st ^ 1, k0 + 32);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 5; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = 5; ks < 8; ++ks) {
                int c0 = (ks - 5) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.q_pos_min)
                && (a.n_swa <= 0 || (s_inv.q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int tot_q = s_inv.total_q;
                int grp;
                asm volatile("mov.b32 %0, %1;" : "=r"(grp) : "r"(s_inv.group));
                int bp = s_inv.q_pos_min;
                bool qv_a = (q_idx_a < tot_q);
                bool qv_b = (q_idx_b < tot_q);
                int q_pos_a = bp + (q_idx_a / grp);
                int q_pos_b = bp + (q_idx_b / grp);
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
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
            bool tile_all_zero_fp16 = __all_sync(
                0xffffffffu,
                (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
            );
            if (!tile_all_zero_fp16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                        gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                        gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        gl_ldsm4_vt(b, sm.kv.v[st], 16 * kk, 16 * dp);
                        gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }

    int ep_tot_q = s_inv.total_q;
    int ep_tok_base = s_inv.tok_base;
    int ep_group = s_inv.group;
    int ep_kh = (int)blockIdx.y;
    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < ep_tot_q) {
            bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < ep_tot_q) {
                    int tok_i = ep_tok_base + (qi / ep_group);
                    int head_i = ep_kh * ep_group + (qi % ep_group);
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                    int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                    uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int idx2 = 4 * nt + t;
                        float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                        float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                        float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                        dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        }
        return;
    }

    int n_warps = (int)blockDim.x >> 5;
    for (int w_pass = 0; w_pass < n_warps; ++w_pass) {
        if (w_pass * 16 >= ep_tot_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < ep_tot_q) {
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
        bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
        for (int lr = wid; lr < 16; lr += n_warps) {
            int qi = w_pass * 16 + lr;
            if (qi < ep_tot_q) {
                int tok_i = ep_tok_base + (qi / ep_group);
                int head_i = ep_kh * ep_group + (qi % ep_group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
                    float gated = sm.out[lr][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
}

#if LF_ARCH >= 1200
LF_DEV void gl_mma_mxfp8_m16n8k32_sm120(
    float (&d)[4], const uint32_t (&ra)[4], const uint32_t (&rb)[2], uint32_t sfa, uint32_t sfb
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X."
        "f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]),
          "r"(rb[0]), "r"(rb[1]),
          "r"(sfa), "r"(sfb)
    );
}

LF_DEV uint16_t gl_f32x2_to_e4m3x2_sm120(float v0, float v1) {
    uint16_t e01;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(v1), "f"(v0));
    return e01;
}

LF_DEV float gl_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

LF_DEV uint32_t gl_f32x4_to_e4m3x4_sm120(float v0, float v1, float v2, float v3) {
    uint16_t e01 = gl_f32x2_to_e4m3x2_sm120(v0, v1);
    uint16_t e23 = gl_f32x2_to_e4m3x2_sm120(v2, v3);
    return (uint32_t)e01 | ((uint32_t)e23 << 16);
}

LF_DEV void gl_ceil_ue8m0_sm120(float max_abs, uint32_t& ue8_out, float& inv_out) {
    if (max_abs <= 0.f) {
        ue8_out = 127u;
        inv_out = 0.f;
        return;
    }
    uint32_t bits = __float_as_uint(max_abs * (1.f / 448.f));
    int ue8 = min(254, max(1, (int)((bits + 0x007FFFFFu) >> 23)));
    ue8_out = (uint32_t)ue8;
    inv_out = __uint_as_float((uint32_t)(254 - ue8) << 23);
}
#endif

// 5a-mxfp8-pack. Backfill `[32 * blk32_start .. pack_end)` from authoritative `FP16` SWA/Global KV into
// `8,448`-byte `(blk_slot, kh)` `MXFP8` prefill shadow blocks (`4096 B K_mxfp8 + 4096 B Vt_mxfp8 + 128 B Ks_ue8 + 128 B Vs_ue8`).
// `grid = [num_blks32, n_kv, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 4) void gl_pack_kv_mxfp8_from_fp16_sm120(
    const __grid_constant__ GlimmerDf2Args p
) {
#if LF_ARCH < 1200
    (void)p;
#else
    __shared__ uint32_t sm_vh2[32][65];

    int blk32 = p.i4 + (int)blockIdx.x;
    int kh = (int)blockIdx.y;
    int kv_len = p.i1;
    int n_kv = p.i2;
    bool is_swa = (p.i3 != 0);
    int pack_end = p.i5;
    if (kh >= n_kv || kv_len <= 0) return;

    int n_blk32 = kv_len >> 5;
    int blk_slot = is_swa ? (blk32 % n_blk32) : blk32;
    int64_t slot_stride = 2LL * n_kv * 64;
    const uint32_t* k_layer = ((const uint32_t*)p.p0) + (int64_t)p.i0 * kv_len * slot_stride + (int64_t)kh * 64;
    const uint32_t* v_layer = k_layer + (int64_t)n_kv * 64;

    constexpr int64_t BLK_BYTES = 8448;
    uint8_t* dst = ((uint8_t*)p.p1) + (((int64_t)p.i0 * n_blk32 + blk_slot) * n_kv + kh) * BLK_BYTES;
    uint32_t* dst_k  = (uint32_t*)(dst + 0);
    uint32_t* dst_vt = (uint32_t*)(dst + 4096);
    uint32_t* dst_ks = (uint32_t*)(dst + 8192);
    uint8_t*  dst_vs = dst + 8320;

    int tid = (int)threadIdx.x; // 0..127
    int kr_k = tid >> 2;        // 0..31
    int t4 = tid & 3;           // 0..3
    int kp_k = blk32 * 32 + kr_k;
    bool k_live = (kp_k < pack_end);
    int slot_k = k_live ? (is_swa ? (kp_k % kv_len) : kp_k) : 0;
    const uint32_t* k_row = k_layer + (int64_t)slot_k * slot_stride;

    uint32_t ks_packed = 0u;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint2 lo2 = k_live ? __ldg((const uint2*)(k_row + ks * 16 + t4 * 2)) : make_uint2(0u, 0u);
        uint2 hi2 = k_live ? __ldg((const uint2*)(k_row + ks * 16 + 8 + t4 * 2)) : make_uint2(0u, 0u);
        float2 f01 = gl_unpack_half2(lo2.x);
        float2 f23 = gl_unpack_half2(lo2.y);
        float2 f45 = gl_unpack_half2(hi2.x);
        float2 f67 = gl_unpack_half2(hi2.y);
        float bmax = fmaxf(
            fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y))),
            fmaxf(fmaxf(fabsf(f45.x), fabsf(f45.y)), fmaxf(fabsf(f67.x), fabsf(f67.y)))
        );
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        uint32_t ue8;
        float inv_s;
        gl_ceil_ue8m0_sm120(bmax, ue8, inv_s);
        ks_packed |= (ue8 & 0xFFu) << (8 * ks);

        uint32_t w0 = gl_f32x4_to_e4m3x4_sm120(f01.x * inv_s, f01.y * inv_s, f23.x * inv_s, f23.y * inv_s);
        uint32_t w1 = gl_f32x4_to_e4m3x4_sm120(f45.x * inv_s, f45.y * inv_s, f67.x * inv_s, f67.y * inv_s);
        ((uint2*)(dst_k + kr_k * 32 + ks * 8))[t4] = make_uint2(w0, w1);
    }
    if (t4 == 0) {
        dst_ks[kr_k] = ks_packed;
    }

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        int idx = pass * 128 + tid; // 0..511
        int kr = idx >> 4;          // 0..31
        int u4_c = idx & 15;        // 0..15
        int kp = blk32 * 32 + kr;
        uint4 vu4;
        if (kp < pack_end) {
            int slot_v = is_swa ? (kp % kv_len) : kp;
            vu4 = __ldg((const uint4*)(v_layer + (int64_t)slot_v * slot_stride + u4_c * 4));
        } else {
            vu4 = make_uint4(0u, 0u, 0u, 0u);
        }
        sm_vh2[kr][u4_c * 4 + 0] = vu4.x;
        sm_vh2[kr][u4_c * 4 + 1] = vu4.y;
        sm_vh2[kr][u4_c * 4 + 2] = vu4.z;
        sm_vh2[kr][u4_c * 4 + 3] = vu4.w;
    }
    __syncthreads();

    int h2_col = tid >> 1;
    bool hi_half = (tid & 1) != 0;
    float vmax = 0.f;
#pragma unroll
    for (int kr = 0; kr < 32; ++kr) {
        float2 f2 = gl_unpack_half2(sm_vh2[kr][h2_col]);
        float v = hi_half ? f2.y : f2.x;
        vmax = fmaxf(vmax, fabsf(v));
    }
    uint32_t v_ue8;
    float v_inv_s;
    gl_ceil_ue8m0_sm120(vmax, v_ue8, v_inv_s);
    dst_vs[(tid & 7) * 16 + (tid >> 3)] = (uint8_t)v_ue8;

    uint32_t w_v[2][4];
#pragma unroll
    for (int half16 = 0; half16 < 2; ++half16) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            int kr_lo = half16 * 16 + u * 2;
            float2 a2 = gl_unpack_half2(sm_vh2[kr_lo + 0][h2_col]);
            float2 b2 = gl_unpack_half2(sm_vh2[kr_lo + 1][h2_col]);
            float2 c2 = gl_unpack_half2(sm_vh2[kr_lo + 8][h2_col]);
            float2 d2 = gl_unpack_half2(sm_vh2[kr_lo + 9][h2_col]);
            float v0 = (hi_half ? a2.y : a2.x) * v_inv_s;
            float v1 = (hi_half ? b2.y : b2.x) * v_inv_s;
            float v2 = (hi_half ? c2.y : c2.x) * v_inv_s;
            float v3 = (hi_half ? d2.y : d2.x) * v_inv_s;
            w_v[half16][u] = gl_f32x4_to_e4m3x4_sm120(v0, v1, v2, v3);
        }
    }
    ((uint4*)(dst_vt + tid * 8))[0] = make_uint4(w_v[0][0], w_v[1][0], w_v[0][1], w_v[1][1]);
    ((uint4*)(dst_vt + tid * 8))[1] = make_uint4(w_v[0][2], w_v[1][2], w_v[0][3], w_v[1][3]);
#endif
}

// 5a-mxfp8. `229.2 TFLOPS` Blackwell `QMMA.MXFP8.16832` GQA-Grouped FlashAttention-3 Prefill
// (`256` threads, `2 CTAs/SM`, `16.5 KiB` XOR-swizzled SMEM, `0` `s_q_hi` SMEM spill, descending `blockIdx.x`).
extern "C" __global__ __launch_bounds__(256, 2) void gl_attn_prefill_mxfp8_sm120(
    const __grid_constant__ GlimmerAttnArgs a
) {
#if LF_ARCH < 1200
    (void)a;
#else
    union SharedFa3Mxfp8 {
        struct {
            uint32_t k[3][32][32];
            uint32_t vt[3][128][8];
            uint32_t ks[3][32];
            uint4 vs[3][8];
        } kv;
        float out[16][132];
    };
    struct SharedInvFa3 {
        const uint8_t* layer_base;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
        int n_blk32;
        int kv_head;
    };
    __shared__ __align__(128) SharedFa3Mxfp8 sm;
    __shared__ SharedInvFa3 s_inv;

    bool per_q_head = (a._pad == 1);
    int by = (int)blockIdx.y;
    int gqa_group = a.n_head / a.n_kv;
    int kh = per_q_head ? (by / gqa_group) : by;
    if ((per_q_head ? (by >= a.n_head) : (kh >= a.n_kv)) || a.m <= 0) return;

    int group_init = per_q_head ? 1 : gqa_group;
    int head_base_init = per_q_head ? by : (kh * group_init);
    int toks_per_cta = max(1, 128 / group_init);
    int num_q_blocks = (a.m + toks_per_cta - 1) / toks_per_cta;
    int q_blk = num_q_blocks - 1 - (int)blockIdx.x;
    if (q_blk < 0) return;
    int tok_base_init = q_blk * toks_per_cta;
    if (tok_base_init >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base_init);
    int total_q_init = n_toks * group_init;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int base_pos_init = (int)a.frame[0] + tok_base_init;
    int k_lo_raw = (a.n_swa > 0 && base_pos_init + 1 > a.n_swa) ? (base_pos_init + 1 - a.n_swa) : 0;
    int k_lo = k_lo_raw & ~31;
    constexpr int64_t BLK_BYTES = 8448;
    if (tid == 0) {
        int nb = a.kv_len >> 5;
        s_inv.layer_base = ((const uint8_t*)a.kv_cache) + (int64_t)a.layer_slot * nb * a.n_kv * BLK_BYTES;
        s_inv.k_hi = base_pos_init + n_toks - 1;
        s_inv.q_pos_min = base_pos_init;
        s_inv.q_pos_max = base_pos_init + n_toks - 1;
        s_inv.total_q = total_q_init;
        s_inv.group = group_init;
        s_inv.tok_base = tok_base_init;
        s_inv.n_blk32 = nb;
        s_inv.kv_head = kh;
    }

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    constexpr float LOG2E = 1.4426950408889634074f;

    uint32_t q_ra[4][4];
    uint32_t q_sfa_packed = 0u;
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group_init;
        int q_hd_a  = head_base_init + (q_idx_a - q_tok_a * group_init);
        int q_tok_b = q_idx_b / group_init;
        int q_hd_b  = head_base_init + (q_idx_b - q_tok_b * group_init);
        int64_t qoff_a = ((int64_t)(tok_base_init + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base_init + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q_init);
        bool has_b = (q_idx_b < total_q_init);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d0 = 32 * ks + 4 * t;
            int d1 = d0 + 16;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            if (has_a) {
                gl_load_q2(a.q_out, qoff_a, d0,     bf16_io, a0, a1);
                gl_load_q2(a.q_out, qoff_a, d0 + 2, bf16_io, a2, a3);
                gl_load_q2(a.q_out, qoff_a, d1,     bf16_io, a4, a5);
                gl_load_q2(a.q_out, qoff_a, d1 + 2, bf16_io, a6, a7);
            }
            float amax_a = fmaxf(
                fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7)))
            );
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            uint32_t ue8_a;
            float inv_a;
            gl_ceil_ue8m0_sm120(amax_a, ue8_a, inv_a);

            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            float b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
            if (has_b) {
                gl_load_q2(a.q_out, qoff_b, d0,     bf16_io, b0, b1);
                gl_load_q2(a.q_out, qoff_b, d0 + 2, bf16_io, b2, b3);
                gl_load_q2(a.q_out, qoff_b, d1,     bf16_io, b4, b5);
                gl_load_q2(a.q_out, qoff_b, d1 + 2, bf16_io, b6, b7);
            }
            float amax_b = fmaxf(
                fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))),
                fmaxf(fmaxf(fabsf(b4), fabsf(b5)), fmaxf(fabsf(b6), fabsf(b7)))
            );
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            uint32_t ue8_b;
            float inv_b;
            gl_ceil_ue8m0_sm120(amax_b, ue8_b, inv_b);

            q_ra[ks][0] = gl_f32x4_to_e4m3x4_sm120(a0 * inv_a, a1 * inv_a, a2 * inv_a, a3 * inv_a);
            q_ra[ks][1] = gl_f32x4_to_e4m3x4_sm120(b0 * inv_b, b1 * inv_b, b2 * inv_b, b3 * inv_b);
            q_ra[ks][2] = gl_f32x4_to_e4m3x4_sm120(a4 * inv_a, a5 * inv_a, a6 * inv_a, a7 * inv_a);
            q_ra[ks][3] = gl_f32x4_to_e4m3x4_sm120(b4 * inv_b, b5 * inv_b, b6 * inv_b, b7 * inv_b);
            uint32_t sfa_ks = (lane & 1) ? ue8_b : ue8_a;
            q_sfa_packed |= (sfa_ks & 0xFFu) << (8 * ks);
        }
    }
    __syncthreads();

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_mxfp8_kv_stage = [&](int st_i, int k_base) {
        int blk32 = k_base >> 5;
        int blk_slot = (a.n_swa > 0) ? (blk32 % s_inv.n_blk32) : blk32;
        const uint8_t* blk_p = s_inv.layer_base + ((int64_t)blk_slot * a.n_kv + s_inv.kv_head) * BLK_BYTES;
        int kr = tid >> 3;
        int ku4 = tid & 7;
        gl_cp_async16_pred(&sm.kv.k[st_i][kr][(ku4 ^ ((kr & 3) << 1)) * 4], blk_p + tid * 16, true);
        int vd = tid >> 1;
        int vu4 = tid & 1;
        gl_cp_async16_pred(&sm.kv.vt[st_i][vd][(vu4 ^ ((vd >> 2) & 1)) * 4], blk_p + 4096 + tid * 16, true);
        if (tid < 8) {
            gl_cp_async16_pred(&((uint4*)&sm.kv.ks[st_i][0])[tid], blk_p + 8192 + tid * 16, true);
        } else if (tid < 16) {
            int u = tid - 8;
            gl_cp_async16_pred(&sm.kv.vs[st_i][u], blk_p + 8320 + u * 16, true);
        }
        lf_cp_async_commit();
    };

    int st = 0;
    int k_hi_blk = s_inv.k_hi & ~31;
    if (k_hi_blk >= k_lo) {
        issue_mxfp8_kv_stage(0, k_hi_blk);
        if (k_hi_blk - 32 >= k_lo) {
            issue_mxfp8_kv_stage(1, k_hi_blk - 32);
        }
    }

    for (int k0 = k_hi_blk; k0 >= k_lo; k0 -= 32) {
        if (k0 - 32 >= k_lo) {
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();
        if (k0 - 64 >= k_lo) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_mxfp8_kv_stage(st2, k0 - 64);
        }

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t sfa = (q_sfa_packed >> (8 * ks)) & 0xFFu;
                int k_u2 = ((ks ^ (g & 3)) << 2) + t;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int kr = 8 * nt + g;
                    uint2 rb2 = ((const uint2*)&sm.kv.k[st][kr][0])[k_u2];
                    uint32_t rb[2] = { rb2.x, rb2.y };
                    uint32_t sfb = (sm.kv.ks[st][kr] >> (8 * ks)) & 0xFFu;
                    gl_mma_mxfp8_m16n8k32_sm120(s[nt], q_ra[ks], rb, sfa, sfb);
                }
            }

            float kq_log2e = a.kq_scale * LOG2E;
            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.q_pos_min)
                && (a.n_swa <= 0 || (s_inv.q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int tot_q = s_inv.total_q;
                int grp = s_inv.group;
                int bp = s_inv.q_pos_min;
                bool qv_a = (q_idx_a < tot_q);
                bool qv_b = (q_idx_b < tot_q);
                int q_pos_a = bp + (q_idx_a / grp);
                int q_pos_b = bp + (q_idx_b / grp);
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
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
                if (m_tile[r] > -FLT_MAX) m_tile[r] *= kq_log2e;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
                    float alpha = (M[r] == -FLT_MAX) ? 0.f : gl_fast_exp2f(M[r] - m_new);
                    l[r] *= alpha;
#pragma unroll
                    for (int dp = 0; dp < 16; ++dp) {
                        o[dp][2 * r + 0] *= alpha;
                        o[dp][2 * r + 1] *= alpha;
                    }
                    M[r] = m_new;
                }
            }
            bool skip_all = ((m_tile[0] == -FLT_MAX) || (m_tile[0] < M[0] - 30.0f))
                && ((m_tile[1] == -FLT_MAX) || (m_tile[1] < M[1] - 30.0f));
            if (!__all_sync(0xffffffffu, skip_all)) {
                float p_sum[2] = {0.f, 0.f};
                float bias0 = 8.f - M[0];
                float bias1 = 8.f - M[1];
                if (full_interior) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float p0 = gl_fast_exp2f(fmaf(s[nt][0], kq_log2e, bias0));
                        float p1 = gl_fast_exp2f(fmaf(s[nt][1], kq_log2e, bias0));
                        float p2 = gl_fast_exp2f(fmaf(s[nt][2], kq_log2e, bias1));
                        float p3 = gl_fast_exp2f(fmaf(s[nt][3], kq_log2e, bias1));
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
                            float bias = (r == 0) ? bias0 : bias1;
                            float pv = (sv > -FLT_MAX) ? gl_fast_exp2f(fmaf(sv, kq_log2e, bias)) : 0.f;
                            s[nt][c] = pv;
                            p_sum[r] += pv;
                        }
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                    p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                    l[r] = fmaf(p_sum[r], 1.f / 256.f, l[r]);
                }

                bool row0_zero = (m_tile[0] == -FLT_MAX) || (m_tile[0] < M[0] - 19.0f);
                bool row1_zero = (m_tile[1] == -FLT_MAX) || (m_tile[1] < M[1] - 19.0f);
                if (!__all_sync(0xffffffffu, row0_zero && row1_zero)) {
                    uint32_t pa[4];
#pragma unroll
                    for (int hk = 0; hk < 2; ++hk) {
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            uint16_t e_lo = gl_f32x2_to_e4m3x2_sm120(
                                s[2 * hk + 0][2 * r + 0],
                                s[2 * hk + 0][2 * r + 1]
                            );
                            uint16_t e_hi = gl_f32x2_to_e4m3x2_sm120(
                                s[2 * hk + 1][2 * r + 0],
                                s[2 * hk + 1][2 * r + 1]
                            );
                            pa[2 * hk + r] = (uint32_t)e_lo | ((uint32_t)e_hi << 16);
                        }
                    }
                    int vt_u2 = t ^ ((g >> 1) & 2);
                    uint4 vs_u4 = sm.kv.vs[st][g];
                    uint32_t vs_w[4] = { vs_u4.x, vs_u4.y, vs_u4.z, vs_u4.w };
#pragma unroll
                    for (int nt_d = 0; nt_d < 16; ++nt_d) {
                        int d_col = 8 * nt_d + g;
                        uint2 rb2 = ((const uint2*)&sm.kv.vt[st][d_col][0])[vt_u2];
                        uint32_t rb[2] = { rb2.x, rb2.y };
                        uint32_t sfb = (vs_w[nt_d >> 2] >> (8 * (nt_d & 3))) & 0xFFu;
                        gl_mma_mxfp8_m16n8k32_sm120(o[nt_d], pa, rb, 119u, sfb);
                    }
                }
            }
        }
        st = (st == 2) ? 0 : (st + 1);
    }
    __syncthreads();

    int ep_tot_q = s_inv.total_q;
    int ep_tok_base = s_inv.tok_base;
    int ep_group = s_inv.group;
    int ep_kh = (int)blockIdx.y;
    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < ep_tot_q) {
            bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < ep_tot_q) {
                    int tok_i = ep_tok_base + (qi / ep_group);
                    int head_i = ep_kh * ep_group + (qi % ep_group);
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                    int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                    uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int idx2 = 4 * nt + t;
                        float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                        float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                        float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                        dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        }
        return;
    }

    int n_warps = (int)blockDim.x >> 5;
    for (int w_pass = 0; w_pass < n_warps; ++w_pass) {
        if (w_pass * 16 >= ep_tot_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < ep_tot_q) {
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
        bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
        for (int lr = wid; lr < 16; lr += n_warps) {
            int qi = w_pass * 16 + lr;
            if (qi < ep_tot_q) {
                int tok_i = ep_tok_base + (qi / ep_group);
                int head_i = ep_kh * ep_group + (qi % ep_group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
                    float gated = sm.out[lr][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 5a-mxfp8-slab. L2-Slabbed (`K_SLAB = 65,536` keys = `16.50 MiB/head` <= `52%` of GB10's `32 MiB` L2)
// Blackwell `QMMA.MXFP8.16832` Global NoPE FlashAttention-3 Prefill (`256` threads, `2 CTAs/SM`, `<= 128` regs, `0` spills):
// Launches one `(kh = a._pad & 0xFF, slab_idx = a._pad >> 8)` slab at a time (`grid = [gx, 1, 1]`), keeping the
// entire `16.50 MiB` KV slab resident in L2 across all query waves instead of thrashing DRAM at `128K..1M` context,
// merging exact running `(M, l, O)` in `a.part_ml` / `a.part_o` with zero extra scratch allocation.
extern "C" __global__ __launch_bounds__(256, 2) void gl_attn_prefill_mxfp8_slab_sm120(
    const __grid_constant__ GlimmerAttnArgs a
) {
#if LF_ARCH < 1200
    (void)a;
#else
    union SharedFa3Mxfp8Slab {
        struct {
            uint32_t k[2][32][32];
            uint32_t vt[2][128][8];
            uint32_t ks[2][32];
            uint4 vs[2][8];
        } kv;
        float out[16][132];
    };
    struct SharedInvFa3Slab {
        const uint8_t* layer_base;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
        int n_blk32;
        int kh;
        int slab_lo;
        int slab_hi;
        int frame0;
    };
    __shared__ __align__(128) SharedFa3Mxfp8Slab sm;
    __shared__ SharedInvFa3Slab s_inv;

    int kh_init = a._pad & 0xFF;
    int slab_idx_init = a._pad >> 8;
    if (kh_init < 0 || kh_init >= a.n_kv || slab_idx_init < 0 || a.m <= 0) return;

    int group_init = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group_init);
    int num_q_blocks = (a.m + toks_per_cta - 1) / toks_per_cta;
    int q_blk = num_q_blocks - 1 - (int)blockIdx.x;
    if (q_blk < 0) return;
    int tok_base_init = q_blk * toks_per_cta;
    if (tok_base_init >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base_init);
    int total_q_init = n_toks * group_init;

    int frame0_init = (int)a.frame[0];
    int base_pos_init = frame0_init + tok_base_init;
    int q_max_init = base_pos_init + n_toks - 1;
    int k_lo = slab_idx_init * 65536;
    int slab_hi_init = k_lo + 65535;
    if (q_max_init < k_lo) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    constexpr int64_t BLK_BYTES = 8448;
    if (tid == 0) {
        int nb = a.kv_len >> 5;
        s_inv.layer_base = ((const uint8_t*)a.kv_cache) + (int64_t)a.layer_slot * nb * a.n_kv * BLK_BYTES;
        s_inv.k_hi = min(slab_hi_init, q_max_init);
        s_inv.q_pos_min = base_pos_init;
        s_inv.q_pos_max = q_max_init;
        s_inv.total_q = total_q_init;
        s_inv.group = group_init;
        s_inv.tok_base = tok_base_init;
        s_inv.n_blk32 = nb;
        s_inv.kh = kh_init;
        s_inv.slab_lo = k_lo;
        s_inv.slab_hi = slab_hi_init;
        s_inv.frame0 = frame0_init;
    }

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    constexpr float LOG2E = 1.4426950408889634074f;

    uint32_t q_ra[4][4];
    uint32_t q_sfa_packed = 0u;
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group_init;
        int q_hd_a  = kh_init * group_init + (q_idx_a - q_tok_a * group_init);
        int q_tok_b = q_idx_b / group_init;
        int q_hd_b  = kh_init * group_init + (q_idx_b - q_tok_b * group_init);
        int64_t qoff_a = ((int64_t)(tok_base_init + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base_init + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q_init);
        bool has_b = (q_idx_b < total_q_init);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d0 = 32 * ks + 4 * t;
            int d1 = d0 + 16;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            if (has_a) {
                gl_load_q2(a.q_out, qoff_a, d0,     bf16_io, a0, a1);
                gl_load_q2(a.q_out, qoff_a, d0 + 2, bf16_io, a2, a3);
                gl_load_q2(a.q_out, qoff_a, d1,     bf16_io, a4, a5);
                gl_load_q2(a.q_out, qoff_a, d1 + 2, bf16_io, a6, a7);
            }
            float amax_a = fmaxf(
                fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7)))
            );
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            uint32_t ue8_a;
            float inv_a;
            gl_ceil_ue8m0_sm120(amax_a, ue8_a, inv_a);

            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            float b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
            if (has_b) {
                gl_load_q2(a.q_out, qoff_b, d0,     bf16_io, b0, b1);
                gl_load_q2(a.q_out, qoff_b, d0 + 2, bf16_io, b2, b3);
                gl_load_q2(a.q_out, qoff_b, d1,     bf16_io, b4, b5);
                gl_load_q2(a.q_out, qoff_b, d1 + 2, bf16_io, b6, b7);
            }
            float amax_b = fmaxf(
                fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))),
                fmaxf(fmaxf(fabsf(b4), fabsf(b5)), fmaxf(fabsf(b6), fabsf(b7)))
            );
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            uint32_t ue8_b;
            float inv_b;
            gl_ceil_ue8m0_sm120(amax_b, ue8_b, inv_b);

            q_ra[ks][0] = gl_f32x4_to_e4m3x4_sm120(a0 * inv_a, a1 * inv_a, a2 * inv_a, a3 * inv_a);
            q_ra[ks][1] = gl_f32x4_to_e4m3x4_sm120(b0 * inv_b, b1 * inv_b, b2 * inv_b, b3 * inv_b);
            q_ra[ks][2] = gl_f32x4_to_e4m3x4_sm120(a4 * inv_a, a5 * inv_a, a6 * inv_a, a7 * inv_a);
            q_ra[ks][3] = gl_f32x4_to_e4m3x4_sm120(b4 * inv_b, b5 * inv_b, b6 * inv_b, b7 * inv_b);
            uint32_t sfa_ks = (lane & 1) ? ue8_b : ue8_a;
            q_sfa_packed |= (sfa_ks & 0xFFu) << (8 * ks);
        }
    }
    __syncthreads();

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_mxfp8_kv_stage = [&](int st_i, int k_base) {
        int blk_slot = k_base >> 5;
        const uint8_t* blk_p = s_inv.layer_base + ((int64_t)blk_slot * a.n_kv + s_inv.kh) * BLK_BYTES;
        int kr = tid >> 3;
        int ku4 = tid & 7;
        gl_cp_async16_pred(&sm.kv.k[st_i][kr][(ku4 ^ ((kr & 3) << 1)) * 4], blk_p + tid * 16, true);
        int vd = tid >> 1;
        int vu4 = tid & 1;
        gl_cp_async16_pred(&sm.kv.vt[st_i][vd][(vu4 ^ ((vd >> 2) & 1)) * 4], blk_p + 4096 + tid * 16, true);
        if (tid < 8) {
            gl_cp_async16_pred(&((uint4*)&sm.kv.ks[st_i][0])[tid], blk_p + 8192 + tid * 16, true);
        } else if (tid < 16) {
            int u = tid - 8;
            gl_cp_async16_pred(&sm.kv.vs[st_i][u], blk_p + 8320 + u * 16, true);
        }
        lf_cp_async_commit();
    };

    int st = 0;
    if (k_lo <= s_inv.k_hi) {
        issue_mxfp8_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= s_inv.k_hi; k0 += 32) {
        if (k0 + 32 <= s_inv.k_hi) {
            issue_mxfp8_kv_stage(st ^ 1, k0 + 32);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t sfa = (q_sfa_packed >> (8 * ks)) & 0xFFu;
                int k_u2 = ((ks ^ (g & 3)) << 2) + t;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int kr = 8 * nt + g;
                    uint2 rb2 = ((const uint2*)&sm.kv.k[st][kr][0])[k_u2];
                    uint32_t rb[2] = { rb2.x, rb2.y };
                    uint32_t sfb = (sm.kv.ks[st][kr] >> (8 * ks)) & 0xFFu;
                    gl_mma_mxfp8_m16n8k32_sm120(s[nt], q_ra[ks], rb, sfa, sfb);
                }
            }

            float kq_log2e = a.kq_scale * LOG2E;
            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.q_pos_min);
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int tot_q = s_inv.total_q;
                int grp = s_inv.group;
                int bp = s_inv.q_pos_min;
                bool qv_a = (q_idx_a < tot_q);
                bool qv_b = (q_idx_b < tot_q);
                int q_pos_a = bp + (q_idx_a / grp);
                int q_pos_b = bp + (q_idx_b / grp);
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        int kp = k0 + 8 * nt + 2 * t + (c & 1);
                        int r = c >> 1;
                        int qpos = (r == 0) ? q_pos_a : q_pos_b;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        if (!(qok && (kp <= qpos))) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
                if (m_tile[r] > -FLT_MAX) m_tile[r] *= kq_log2e;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
                    float alpha = (M[r] == -FLT_MAX) ? 0.f : gl_fast_exp2f(M[r] - m_new);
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
            float bias0 = 8.f - M[0];
            float bias1 = 8.f - M[1];
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float p0 = gl_fast_exp2f(fmaf(s[nt][0], kq_log2e, bias0));
                    float p1 = gl_fast_exp2f(fmaf(s[nt][1], kq_log2e, bias0));
                    float p2 = gl_fast_exp2f(fmaf(s[nt][2], kq_log2e, bias1));
                    float p3 = gl_fast_exp2f(fmaf(s[nt][3], kq_log2e, bias1));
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
                        float bias = (r == 0) ? bias0 : bias1;
                        float pv = (sv > -FLT_MAX) ? gl_fast_exp2f(fmaf(sv, kq_log2e, bias)) : 0.f;
                        s[nt][c] = pv;
                        p_sum[r] += pv;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                l[r] = fmaf(p_sum[r], 1.f / 256.f, l[r]);
            }

            bool row0_zero = (m_tile[0] == -FLT_MAX) || (m_tile[0] < M[0] - 19.0f);
            bool row1_zero = (m_tile[1] == -FLT_MAX) || (m_tile[1] < M[1] - 19.0f);
            if (!__all_sync(0xffffffffu, row0_zero && row1_zero)) {
                uint32_t pa[4];
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        uint16_t e_lo = gl_f32x2_to_e4m3x2_sm120(
                            s[2 * hk + 0][2 * r + 0],
                            s[2 * hk + 0][2 * r + 1]
                        );
                        uint16_t e_hi = gl_f32x2_to_e4m3x2_sm120(
                            s[2 * hk + 1][2 * r + 0],
                            s[2 * hk + 1][2 * r + 1]
                        );
                        pa[2 * hk + r] = (uint32_t)e_lo | ((uint32_t)e_hi << 16);
                    }
                }
                int vt_u2 = t ^ ((g >> 1) & 2);
                uint4 vs_u4 = sm.kv.vs[st][g];
                uint32_t vs_w[4] = { vs_u4.x, vs_u4.y, vs_u4.z, vs_u4.w };
#pragma unroll
                for (int nt_d = 0; nt_d < 16; ++nt_d) {
                    int d_col = 8 * nt_d + g;
                    uint2 rb2 = ((const uint2*)&sm.kv.vt[st][d_col][0])[vt_u2];
                    uint32_t rb[2] = { rb2.x, rb2.y };
                    uint32_t sfb = (vs_w[nt_d >> 2] >> (8 * (nt_d & 3))) & 0xFFu;
                    gl_mma_mxfp8_m16n8k32_sm120(o[nt_d], pa, rb, 119u, sfb);
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }

    int ep_tot_q = s_inv.total_q;
    int ep_tok_base = s_inv.tok_base;
    int ep_group = s_inv.group;
    int ep_kh = s_inv.kh;
    int ep_slab_lo = s_inv.slab_lo;
    int ep_slab_hi = s_inv.slab_hi;
    int ep_frame0 = s_inv.frame0;

    if (wid * 16 < ep_tot_q) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = wid * 16 + r * 8 + g;
            if (qi < ep_tot_q) {
                int tok_i = ep_tok_base + (qi / ep_group);
                int qpos = ep_frame0 + tok_i;
                if (qpos >= ep_slab_lo) {
                    int head_i = ep_kh * ep_group + (qi % ep_group);
                    int64_t pidx = (int64_t)tok_i * a.n_head + head_i;
                    if (ep_slab_lo > 0) {
                        float2 prev_ml = a.part_ml[pidx];
                        float m_prev = prev_ml.x;
                        float l_prev = prev_ml.y;
                        float m_cur = M[r];
                        float m_new = fmaxf(m_prev, m_cur);
                        float a_prev = (m_new > -FLT_MAX && m_prev > -FLT_MAX) ? gl_fast_exp2f(m_prev - m_new) : 0.f;
                        float a_cur  = (m_new > -FLT_MAX && m_cur  > -FLT_MAX) ? gl_fast_exp2f(m_cur  - m_new) : 0.f;
                        M[r] = m_new;
                        l[r] = l_prev * a_prev + l[r] * a_cur;
#pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            int d = 8 * nt + 2 * t;
                            float2 p2 = *(const float2*)(a.part_o + pidx * 128 + d);
                            o[nt][2 * r + 0] = p2.x * a_prev + o[nt][2 * r + 0] * a_cur;
                            o[nt][2 * r + 1] = p2.y * a_prev + o[nt][2 * r + 1] * a_cur;
                        }
                    }
                    if (ep_slab_hi < qpos) {
                        if (t == 0) {
                            a.part_ml[pidx] = make_float2(M[r], l[r]);
                        }
#pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            int d = 8 * nt + 2 * t;
                            *(float2*)(a.part_o + pidx * 128 + d) =
                                make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                        }
                    }
                }
            }
        }
    }

    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < ep_tot_q) {
            bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < ep_tot_q) {
                    int tok_i = ep_tok_base + (qi / ep_group);
                    int qpos = ep_frame0 + tok_i;
                    if (qpos >= ep_slab_lo && ep_slab_hi >= qpos) {
                        int head_i = ep_kh * ep_group + (qi % ep_group);
                        float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                        int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                        uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                        for (int nt = 0; nt < 16; ++nt) {
                            int idx2 = 4 * nt + t;
                            float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                            float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                            float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                            dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                        }
                    }
                }
            }
        }
        return;
    }

    int n_warps = (int)blockDim.x >> 5;
    for (int w_pass = 0; w_pass < n_warps; ++w_pass) {
        if (w_pass * 16 >= ep_tot_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < ep_tot_q) {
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
        bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
        for (int lr = wid; lr < 16; lr += n_warps) {
            int qi = w_pass * 16 + lr;
            int tok_i = ep_tok_base + (qi / ep_group);
            int qpos = ep_frame0 + tok_i;
            if (qi < ep_tot_q && qpos >= ep_slab_lo && ep_slab_hi >= qpos) {
                int head_i = ep_kh * ep_group + (qi % ep_group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
                    float gated = sm.out[lr][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 5a-mxfp8-q256. `16`-token (`256`-query, `512` threads = `16` warps, `1 CTA/SM`, `16.5 KiB` SMEM, `0` spills)
// Blackwell `QMMA.MXFP8.16832` GQA-Grouped FlashAttention-3 Prefill, halving MXFP8 KV DRAM/L2 traffic vs `q128`.
extern "C" __global__ __launch_bounds__(512, 1) void gl_attn_prefill_mxfp8_q256_sm120(
    const __grid_constant__ GlimmerAttnArgs a
) {
#if LF_ARCH < 1200
    (void)a;
#else
    union SharedFa3Mxfp8Q256 {
        struct {
            uint32_t k[3][32][32];
            uint32_t vt[3][128][8];
            uint32_t ks[3][32];
            uint4 vs[3][8];
        } kv;
        float out[16][132];
    };
    struct SharedInvFa3Q256 {
        const uint8_t* layer_base;
        int k_hi;
        int q_pos_min;
        int q_pos_max;
        int total_q;
        int group;
        int tok_base;
        int n_blk32;
    };
    __shared__ __align__(128) SharedFa3Mxfp8Q256 sm;
    __shared__ SharedInvFa3Q256 s_inv;

    int kh = (int)blockIdx.y;
    if (kh >= a.n_kv || a.m <= 0) return;

    int group_init = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 256 / group_init);
    int num_q_blocks = (a.m + toks_per_cta - 1) / toks_per_cta;
    int q_blk = num_q_blocks - 1 - (int)blockIdx.x;
    if (q_blk < 0) return;
    int tok_base_init = q_blk * toks_per_cta;
    if (tok_base_init >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base_init);
    int total_q_init = n_toks * group_init;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int base_pos_init = (int)a.frame[0] + tok_base_init;
    int k_lo_raw = (a.n_swa > 0 && base_pos_init + 1 > a.n_swa) ? (base_pos_init + 1 - a.n_swa) : 0;
    int k_lo = k_lo_raw & ~31;
    constexpr int64_t BLK_BYTES = 8448;
    if (tid == 0) {
        int nb = a.kv_len >> 5;
        s_inv.layer_base = ((const uint8_t*)a.kv_cache) + (int64_t)a.layer_slot * nb * a.n_kv * BLK_BYTES;
        s_inv.k_hi = base_pos_init + n_toks - 1;
        s_inv.q_pos_min = base_pos_init;
        s_inv.q_pos_max = base_pos_init + n_toks - 1;
        s_inv.total_q = total_q_init;
        s_inv.group = group_init;
        s_inv.tok_base = tok_base_init;
        s_inv.n_blk32 = nb;
    }

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    constexpr float LOG2E = 1.4426950408889634074f;

    uint32_t q_ra[4][4];
    uint32_t q_sfa_packed = 0u;
    {
        bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;
        int q_tok_a = q_idx_a / group_init;
        int q_hd_a  = kh * group_init + (q_idx_a - q_tok_a * group_init);
        int q_tok_b = q_idx_b / group_init;
        int q_hd_b  = kh * group_init + (q_idx_b - q_tok_b * group_init);
        int64_t qoff_a = ((int64_t)(tok_base_init + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base_init + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q_init);
        bool has_b = (q_idx_b < total_q_init);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d0 = 32 * ks + 4 * t;
            int d1 = d0 + 16;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
            if (has_a) {
                gl_load_q2(a.q_out, qoff_a, d0,     bf16_io, a0, a1);
                gl_load_q2(a.q_out, qoff_a, d0 + 2, bf16_io, a2, a3);
                gl_load_q2(a.q_out, qoff_a, d1,     bf16_io, a4, a5);
                gl_load_q2(a.q_out, qoff_a, d1 + 2, bf16_io, a6, a7);
            }
            float amax_a = fmaxf(
                fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7)))
            );
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 1));
            amax_a = fmaxf(amax_a, __shfl_xor_sync(0xffffffffu, amax_a, 2));
            uint32_t ue8_a;
            float inv_a;
            gl_ceil_ue8m0_sm120(amax_a, ue8_a, inv_a);

            float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
            float b4 = 0.f, b5 = 0.f, b6 = 0.f, b7 = 0.f;
            if (has_b) {
                gl_load_q2(a.q_out, qoff_b, d0,     bf16_io, b0, b1);
                gl_load_q2(a.q_out, qoff_b, d0 + 2, bf16_io, b2, b3);
                gl_load_q2(a.q_out, qoff_b, d1,     bf16_io, b4, b5);
                gl_load_q2(a.q_out, qoff_b, d1 + 2, bf16_io, b6, b7);
            }
            float amax_b = fmaxf(
                fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))),
                fmaxf(fmaxf(fabsf(b4), fabsf(b5)), fmaxf(fabsf(b6), fabsf(b7)))
            );
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 1));
            amax_b = fmaxf(amax_b, __shfl_xor_sync(0xffffffffu, amax_b, 2));
            uint32_t ue8_b;
            float inv_b;
            gl_ceil_ue8m0_sm120(amax_b, ue8_b, inv_b);

            q_ra[ks][0] = gl_f32x4_to_e4m3x4_sm120(a0 * inv_a, a1 * inv_a, a2 * inv_a, a3 * inv_a);
            q_ra[ks][1] = gl_f32x4_to_e4m3x4_sm120(b0 * inv_b, b1 * inv_b, b2 * inv_b, b3 * inv_b);
            q_ra[ks][2] = gl_f32x4_to_e4m3x4_sm120(a4 * inv_a, a5 * inv_a, a6 * inv_a, a7 * inv_a);
            q_ra[ks][3] = gl_f32x4_to_e4m3x4_sm120(b4 * inv_b, b5 * inv_b, b6 * inv_b, b7 * inv_b);
            uint32_t sfa_ks = (lane & 1) ? ue8_b : ue8_a;
            q_sfa_packed |= (sfa_ks & 0xFFu) << (8 * ks);
        }
    }
    __syncthreads();

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_mxfp8_kv_stage = [&](int st_i, int k_base) {
        int blk32 = k_base >> 5;
        int blk_slot = (a.n_swa > 0) ? (blk32 % s_inv.n_blk32) : blk32;
        const uint8_t* blk_p = s_inv.layer_base + ((int64_t)blk_slot * a.n_kv + (int)blockIdx.y) * BLK_BYTES;
        if (tid < 256) {
            int kr = tid >> 3;
            int ku4 = tid & 7;
            gl_cp_async16_pred(&sm.kv.k[st_i][kr][(ku4 ^ ((kr & 3) << 1)) * 4], blk_p + tid * 16, true);
        } else {
            int t2 = tid - 256;
            int vd = t2 >> 1;
            int vu4 = t2 & 1;
            gl_cp_async16_pred(&sm.kv.vt[st_i][vd][(vu4 ^ ((vd >> 2) & 1)) * 4], blk_p + 4096 + t2 * 16, true);
        }
        if (tid < 8) {
            gl_cp_async16_pred(&((uint4*)&sm.kv.ks[st_i][0])[tid], blk_p + 8192 + tid * 16, true);
        } else if (tid < 16) {
            int u = tid - 8;
            gl_cp_async16_pred(&sm.kv.vs[st_i][u], blk_p + 8320 + u * 16, true);
        }
        lf_cp_async_commit();
    };

    int st = 0;
    int k_hi_blk = s_inv.k_hi & ~31;
    if (k_hi_blk >= k_lo) {
        issue_mxfp8_kv_stage(0, k_hi_blk);
        if (k_hi_blk - 32 >= k_lo) {
            issue_mxfp8_kv_stage(1, k_hi_blk - 32);
        }
    }

    for (int k0 = k_hi_blk; k0 >= k_lo; k0 -= 32) {
        if (k0 - 32 >= k_lo) {
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();
        if (k0 - 64 >= k_lo) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_mxfp8_kv_stage(st2, k0 - 64);
        }

        if (wid * 16 < s_inv.total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t sfa = (q_sfa_packed >> (8 * ks)) & 0xFFu;
                int k_u2 = ((ks ^ (g & 3)) << 2) + t;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int kr = 8 * nt + g;
                    uint2 rb2 = ((const uint2*)&sm.kv.k[st][kr][0])[k_u2];
                    uint32_t rb[2] = { rb2.x, rb2.y };
                    uint32_t sfb = (sm.kv.ks[st][kr] >> (8 * ks)) & 0xFFu;
                    gl_mma_mxfp8_m16n8k32_sm120(s[nt], q_ra[ks], rb, sfa, sfb);
                }
            }

            float kq_log2e = a.kq_scale * LOG2E;
            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < s_inv.total_q) && (k0 + 31 <= s_inv.q_pos_min)
                && (a.n_swa <= 0 || (s_inv.q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                int tot_q = s_inv.total_q;
                int grp = s_inv.group;
                int bp = s_inv.q_pos_min;
                bool qv_a = (q_idx_a < tot_q);
                bool qv_b = (q_idx_b < tot_q);
                int q_pos_a = bp + (q_idx_a / grp);
                int q_pos_b = bp + (q_idx_b / grp);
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
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
                        }
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 1));
                m_tile[r] = fmaxf(m_tile[r], __shfl_xor_sync(0xffffffffu, m_tile[r], 2));
                if (m_tile[r] > -FLT_MAX) m_tile[r] *= kq_log2e;
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
                    float alpha = (M[r] == -FLT_MAX) ? 0.f : gl_fast_exp2f(M[r] - m_new);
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
            float bias0 = 8.f - M[0];
            float bias1 = 8.f - M[1];
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    float p0 = gl_fast_exp2f(fmaf(s[nt][0], kq_log2e, bias0));
                    float p1 = gl_fast_exp2f(fmaf(s[nt][1], kq_log2e, bias0));
                    float p2 = gl_fast_exp2f(fmaf(s[nt][2], kq_log2e, bias1));
                    float p3 = gl_fast_exp2f(fmaf(s[nt][3], kq_log2e, bias1));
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
                        float bias = (r == 0) ? bias0 : bias1;
                        float pv = (sv > -FLT_MAX) ? gl_fast_exp2f(fmaf(sv, kq_log2e, bias)) : 0.f;
                        s[nt][c] = pv;
                        p_sum[r] += pv;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 1);
                p_sum[r] += __shfl_xor_sync(0xffffffffu, p_sum[r], 2);
                l[r] = fmaf(p_sum[r], 1.f / 256.f, l[r]);
            }

            bool row0_zero = (m_tile[0] == -FLT_MAX) || (m_tile[0] < M[0] - 19.0f);
            bool row1_zero = (m_tile[1] == -FLT_MAX) || (m_tile[1] < M[1] - 19.0f);
            if (!__all_sync(0xffffffffu, row0_zero && row1_zero)) {
                uint32_t pa[4];
#pragma unroll
                for (int hk = 0; hk < 2; ++hk) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        uint16_t e_lo = gl_f32x2_to_e4m3x2_sm120(
                            s[2 * hk + 0][2 * r + 0],
                            s[2 * hk + 0][2 * r + 1]
                        );
                        uint16_t e_hi = gl_f32x2_to_e4m3x2_sm120(
                            s[2 * hk + 1][2 * r + 0],
                            s[2 * hk + 1][2 * r + 1]
                        );
                        pa[2 * hk + r] = (uint32_t)e_lo | ((uint32_t)e_hi << 16);
                    }
                }
                int vt_u2 = t ^ ((g >> 1) & 2);
                uint4 vs_u4 = sm.kv.vs[st][g];
                uint32_t vs_w[4] = { vs_u4.x, vs_u4.y, vs_u4.z, vs_u4.w };
#pragma unroll
                for (int nt_d = 0; nt_d < 16; ++nt_d) {
                    int d_col = 8 * nt_d + g;
                    uint2 rb2 = ((const uint2*)&sm.kv.vt[st][d_col][0])[vt_u2];
                    uint32_t rb[2] = { rb2.x, rb2.y };
                    uint32_t sfb = (vs_w[nt_d >> 2] >> (8 * (nt_d & 3))) & 0xFFu;
                    gl_mma_mxfp8_m16n8k32_sm120(o[nt_d], pa, rb, 119u, sfb);
                }
            }
        }
        st = (st == 2) ? 0 : (st + 1);
    }
    __syncthreads();

    int ep_tot_q = s_inv.total_q;
    int ep_tok_base = s_inv.tok_base;
    int ep_group = s_inv.group;
    int ep_kh = (int)blockIdx.y;
    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < ep_tot_q) {
            bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < ep_tot_q) {
                    int tok_i = ep_tok_base + (qi / ep_group);
                    int head_i = ep_kh * ep_group + (qi % ep_group);
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                    int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                    uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int idx2 = 4 * nt + t;
                        float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                        float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                        float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                        dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        }
        return;
    }

    for (int w_pass = 0; w_pass < 16; ++w_pass) {
        if (w_pass * 16 >= ep_tot_q) break;
        if (wid == w_pass) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int local_r = r * 8 + g;
                int qi = w_pass * 16 + local_r;
                if (qi < ep_tot_q) {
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
        bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
        if (wid < 16) {
            int qi = w_pass * 16 + wid;
            if (qi < ep_tot_q) {
                int tok_i = ep_tok_base + (qi / ep_group);
                int head_i = ep_kh * ep_group + (qi % ep_group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
                    float gated = sm.out[wid][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 5a-wide. `16`-token (`256`-query, `512`-thread = `16` warps) GQA-Grouped FlashAttention-2 Tensor-Core
// (`HMMA.16816.F16` + 2-stage `cp.async.cg`) for Global NoPE uncompressed `FP16` KV (`66.0 KiB` SMEM on `sm_120+`,
// halving Global KV sweeps across long-context chunks `known_pos0 + m >= 2048`!).
extern "C" __global__ __launch_bounds__(512, 1) void gl_attn_prefill_tc_q256(const __grid_constant__ GlimmerAttnArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    union SharedFa2Fp16Q256 {
        struct {
            bf16_t k[2][32][136];
            bf16_t v[2][32][136];
        } kv;
        float out[16][132];
    };
    __shared__ __align__(128) SharedFa2Fp16Q256 sm;
    __shared__ __align__(16) uint32_t s_q_hi[256][32];

    int kh = (int)blockIdx.y;
    if (kh >= a.n_kv || a.m <= 0) return;

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 256 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= a.m) return;
    int n_toks = min(toks_per_cta, a.m - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    int base_pos = (int)a.frame[0] + tok_base;

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    constexpr float LOG2E = 1.4426950408889634074f;
    float q_sc = a.kq_scale * LOG2E;

    uint32_t qf_lo[4][4];
    {
        int q_tok_a = q_idx_a / group;
        int q_hd_a  = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_idx_b / group;
        int q_hd_b  = kh * group + (q_idx_b - q_tok_b * group);
        if ((a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0) {
            const bf16_t* qr_a = (q_idx_a < total_q) ? (((const bf16_t*)a.q_out) + ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
            const bf16_t* qr_b = (q_idx_b < total_q) ? (((const bf16_t*)a.q_out) + ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                qf_lo[ks][0] = qr_a ? gl_pack_half2(lf_bf(qr_a[d0]) * q_sc, lf_bf(qr_a[d0 + 1]) * q_sc) : 0u;
                qf_lo[ks][1] = qr_b ? gl_pack_half2(lf_bf(qr_b[d0]) * q_sc, lf_bf(qr_b[d0 + 1]) * q_sc) : 0u;
                qf_lo[ks][2] = qr_a ? gl_pack_half2(lf_bf(qr_a[d1]) * q_sc, lf_bf(qr_a[d1 + 1]) * q_sc) : 0u;
                qf_lo[ks][3] = qr_b ? gl_pack_half2(lf_bf(qr_b[d1]) * q_sc, lf_bf(qr_b[d1 + 1]) * q_sc) : 0u;
            }
#pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                int c0 = (ks - 4) * 8 + t;
                s_q_hi[q_idx_a][c0]     = qr_a ? gl_pack_half2(lf_bf(qr_a[d0]) * q_sc, lf_bf(qr_a[d0 + 1]) * q_sc) : 0u;
                s_q_hi[q_idx_b][c0]     = qr_b ? gl_pack_half2(lf_bf(qr_b[d0]) * q_sc, lf_bf(qr_b[d0 + 1]) * q_sc) : 0u;
                s_q_hi[q_idx_a][c0 + 4] = qr_a ? gl_pack_half2(lf_bf(qr_a[d1]) * q_sc, lf_bf(qr_a[d1 + 1]) * q_sc) : 0u;
                s_q_hi[q_idx_b][c0 + 4] = qr_b ? gl_pack_half2(lf_bf(qr_b[d1]) * q_sc, lf_bf(qr_b[d1 + 1]) * q_sc) : 0u;
            }
        } else {
            const float* qr_a = (q_idx_a < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
            const float* qr_b = (q_idx_b < total_q) ? (a.q_out + ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                qf_lo[ks][0] = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
                qf_lo[ks][1] = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
                qf_lo[ks][2] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
                qf_lo[ks][3] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
            }
#pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                int c0 = (ks - 4) * 8 + t;
                s_q_hi[q_idx_a][c0]     = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
                s_q_hi[q_idx_b][c0]     = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
                s_q_hi[q_idx_a][c0 + 4] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
                s_q_hi[q_idx_b][c0 + 4] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
            }
        }
        __syncthreads();
    }

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi = q_pos_max;

    int64_t slot_stride = 2LL * a.n_kv * 64;
    const uint32_t* k_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)kh * 64;
    const uint32_t* v_layer = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride + (int64_t)(a.n_kv + kh) * 64;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    auto issue_fp16_kv_stage = [&](int st_i, int k_base) {
        int kr = tid >> 4;
        int u4_c = tid & 15;
        int kp = k_base + kr;
        bool ok = (kp <= k_hi);
        int slot = ok ? ((a.n_swa > 0) ? (kp % a.kv_len) : kp) : 0;
        const void* sk_p = ok ? (const void*)(k_layer + (int64_t)slot * slot_stride + u4_c * 4) : (const void*)k_layer;
        const void* sv_p = ok ? (const void*)(v_layer + (int64_t)slot * slot_stride + u4_c * 4) : (const void*)v_layer;
        gl_cp_async16_pred(&sm.kv.k[st_i][kr][u4_c * 8], sk_p, ok);
        gl_cp_async16_pred(&sm.kv.v[st_i][kr][u4_c * 8], sv_p, ok);
        lf_cp_async_commit();
    };

    int st = 0;
    if (k_lo <= k_hi) {
        issue_fp16_kv_stage(0, k_lo);
    }

    for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
        if (k0 + 32 <= k_hi) {
            issue_fp16_kv_stage(st ^ 1, k0 + 32);
            lf_cp_async_wait<1>();
        } else {
            lf_cp_async_wait<0>();
        }
        __syncthreads();

        if (wid * 16 < total_q) {
            float s[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                int c0 = (ks - 4) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm.kv.k[st], 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < total_q) && (k0 + 31 <= q_pos_min)
                && (a.n_swa <= 0 || (q_pos_max - k0 < a.n_swa));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    m_tile[0] = fmaxf(m_tile[0], fmaxf(s[nt][0], s[nt][1]));
                    m_tile[1] = fmaxf(m_tile[1], fmaxf(s[nt][2], s[nt][3]));
                }
            } else {
                bool qv_a = (q_idx_a < total_q);
                bool qv_b = (q_idx_b < total_q);
                int q_pos_a = base_pos + (q_idx_a / group);
                int q_pos_b = base_pos + (q_idx_b / group);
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
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
            bool tile_all_zero_fp16 = __all_sync(
                0xffffffffu,
                (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
            );
            if (!tile_all_zero_fp16) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t pa[4] = {
                        gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                        gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                        gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                        gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                    };
#pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b[4];
                        gl_ldsm4_vt(b, sm.kv.v[st], 16 * kk, 16 * dp);
                        gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                        gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                    }
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }

    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < total_q) {
            bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < total_q) {
                    int tok_i = tok_base + (qi / group);
                    int head_i = kh * group + (qi % group);
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                    int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                    uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int idx2 = 4 * nt + t;
                        float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                        float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                        float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                        dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        }
        return;
    }

    int n_warps = (int)blockDim.x >> 5;
    for (int w_pass = 0; w_pass < n_warps; ++w_pass) {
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
        bool bf16_io = gl_attn_bf16_io_ep(a.split_k_and_flags);
        for (int lr = wid; lr < 16; lr += n_warps) {
            int qi = w_pass * 16 + lr;
            if (qi < total_q) {
                int tok_i = tok_base + (qi / group);
                int head_i = kh * group + (qi % group);
                int64_t h_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
                int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
                    float gated = sm.out[lr][d] / (1.f + expf(-gv));
                    gl_warp_store_bf16_q8(gated, h_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
                }
            }
        }
        __syncthreads();
    }
#endif
}

// 5b. GQA-Grouped FlashAttention-2 Tensor-Core with 2-stage `cp.async` double-buffered `Q8_0` KV
// (`HMMA.16816.F16` on `kv_q8`, `35.0 KiB` SMEM <= `48 KiB` on all archs, `STACK:0, LOCAL:0`!).
extern "C" __global__ __launch_bounds__(256, 1) void gl_attn_prefill_q8_tc(const __grid_constant__ GlimmerAttnArgs a) {
    union SharedFa2Q8 {
        struct {
            uint32_t k_q8[2][32][36];
            uint32_t v_q8[2][32][36];
            bf16_t k[32][136];
            bf16_t v[32][136];
        } kv;
        float out[16][132];
    };
    __shared__ __align__(128) SharedFa2Q8 sm;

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
    int base_pos = (int)a.frame[0] + tok_base;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool bf16_io = (a.split_k_and_flags & GL_ATTN_FLAG_BF16_IO) != 0;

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
        int64_t qoff_a = ((int64_t)(tok_base + q_tok_a) * a.n_head + q_hd_a) * 128;
        int64_t qoff_b = ((int64_t)(tok_base + q_tok_b) * a.n_head + q_hd_b) * 128;
        bool has_a = (q_idx_a < total_q);
        bool has_b = (q_idx_b < total_q);
        if (kv_q8) {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
                if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
                if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
                qf[ks][0] = has_a ? gl_pack_half2(a0 * q_sc, a1 * q_sc) : 0u;
                qf[ks][1] = has_b ? gl_pack_half2(b0 * q_sc, b1 * q_sc) : 0u;
                qf[ks][2] = has_a ? gl_pack_half2(a2 * q_sc, a3 * q_sc) : 0u;
                qf[ks][3] = has_b ? gl_pack_half2(b2 * q_sc, b3 * q_sc) : 0u;
            }
        } else {
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d0 = 16 * ks + 2 * t;
                int d1 = d0 + 8;
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
                if (has_a) { gl_load_q2(a.q_out, qoff_a, d0, bf16_io, a0, a1); gl_load_q2(a.q_out, qoff_a, d1, bf16_io, a2, a3); }
                if (has_b) { gl_load_q2(a.q_out, qoff_b, d0, bf16_io, b0, b1); gl_load_q2(a.q_out, qoff_b, d1, bf16_io, b2, b3); }
                qf[ks][0] = has_a ? gl_pack_bf16x2(a0, a1) : 0u;
                qf[ks][1] = has_b ? gl_pack_bf16x2(b0, b1) : 0u;
                qf[ks][2] = has_a ? gl_pack_bf16x2(a2, a3) : 0u;
                qf[ks][3] = has_b ? gl_pack_bf16x2(b2, b3) : 0u;
            }
        }
    }

    int q_pos_min = base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi = q_pos_max;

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

    if (kv_q8) {
        bool k_odd = (((uintptr_t)k_layer & 15u) != 0u);
        bool v_odd = (((uintptr_t)v_layer & 15u) != 0u);
        int k_sm_off = k_odd ? 2 : 0;
        int v_sm_off = v_odd ? 2 : 0;

        auto issue_q8_kv_stage = [&](int st_i, int k_base) {
            int kr16 = tid >> 3;
            int c16  = (tid & 7) * 4;
            int kp16 = k_base + kr16;
            bool ok16 = (kp16 <= k_hi);
            int slot16 = ok16 ? ((a.n_swa > 0) ? (kp16 % a.kv_len) : kp16) : 0;
            const uint32_t* gk_row16 = ok16 ? (k_layer + (int64_t)slot16 * slot_stride) : k_layer;
            const uint32_t* gv_row16 = ok16 ? (v_layer + (int64_t)slot16 * slot_stride) : v_layer;
            gl_cp_async16_pred(&sm.kv.k_q8[st_i][kr16][(k_odd ? 4 : 0) + c16], gk_row16 + (k_odd ? 2 : 0) + c16, ok16);
            gl_cp_async16_pred(&sm.kv.v_q8[st_i][kr16][(v_odd ? 4 : 0) + c16], gv_row16 + (v_odd ? 2 : 0) + c16, ok16);
            if (tid < 32) {
                int kp8 = k_base + tid;
                bool ok8 = (kp8 <= k_hi);
                int slot8 = ok8 ? ((a.n_swa > 0) ? (kp8 % a.kv_len) : kp8) : 0;
                const uint32_t* gk_row8 = ok8 ? (k_layer + (int64_t)slot8 * slot_stride) : k_layer;
                const uint32_t* gv_row8 = ok8 ? (v_layer + (int64_t)slot8 * slot_stride) : v_layer;
                gl_cp_async8_pred(&sm.kv.k_q8[st_i][tid][k_odd ? 2 : 32], gk_row8 + (k_odd ? 0 : 32), ok8);
                gl_cp_async8_pred(&sm.kv.v_q8[st_i][tid][v_odd ? 2 : 32], gv_row8 + (v_odd ? 0 : 32), ok8);
            }
            lf_cp_async_commit();
        };

        int st = 0;
        if (k_lo <= k_hi) {
            issue_q8_kv_stage(0, k_lo);
        }

        int blk = lane >> 3;
        for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
            if (k0 + 32 <= k_hi) {
                issue_q8_kv_stage(st ^ 1, k0 + 32);
                lf_cp_async_wait<1>();
            } else {
                lf_cp_async_wait<0>();
            }
            __syncthreads();

#pragma unroll
            for (int step = 0; step < 4; ++step) {
                int kr = step * 8 + wid;
                if (k0 + kr <= k_hi) {
                    const uint32_t* ks_row = &sm.kv.k_q8[st][kr][k_sm_off];
                    const uint32_t* vs_row = &sm.kv.v_q8[st][kr][v_sm_off];
                    float2 k_sc2 = gl_unpack_half2((blk < 2) ? ks_row[0] : ks_row[1]);
                    float2 v_sc2 = gl_unpack_half2((blk < 2) ? vs_row[0] : vs_row[1]);
                    float kd = (blk & 1) ? k_sc2.y : k_sc2.x;
                    float vd = (blk & 1) ? v_sc2.y : v_sc2.x;
                    uint32_t kpk = ks_row[2 + lane];
                    uint32_t vpk = vs_row[2 + lane];
                    *(uint2*)&sm.kv.k[kr][lane * 4] = make_uint2(
                        gl_pack_half2((float)(int8_t)(kpk & 0xFFu) * kd, (float)(int8_t)((kpk >> 8) & 0xFFu) * kd),
                        gl_pack_half2((float)(int8_t)((kpk >> 16) & 0xFFu) * kd, (float)(int8_t)((kpk >> 24) & 0xFFu) * kd)
                    );
                    *(uint2*)&sm.kv.v[kr][lane * 4] = make_uint2(
                        gl_pack_half2((float)(int8_t)(vpk & 0xFFu) * vd, (float)(int8_t)((vpk >> 8) & 0xFFu) * vd),
                        gl_pack_half2((float)(int8_t)((vpk >> 16) & 0xFFu) * vd, (float)(int8_t)((vpk >> 24) & 0xFFu) * vd)
                    );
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
                        gl_mma_f16_m16n8k16(s[2 * np], qf[ks], b[0], b[1]);
                        gl_mma_f16_m16n8k16(s[2 * np + 1], qf[ks], b[2], b[3]);
                    }
                }

                float m_tile[2] = {-FLT_MAX, -FLT_MAX};
                bool full_interior = (q_idx_b < total_q) && (k0 + 31 <= q_pos_min)
                    && (a.n_swa <= 0 || (q_pos_max - k0 < a.n_swa));
                if (full_interior) {
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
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
                                m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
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
                    if (m_tile[r] > M[r]) {
                        float m_new = m_tile[r];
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
                bool tile_all_zero_fp16 = __all_sync(
                    0xffffffffu,
                    (m_tile[0] < M[0] - 25.0f) && (m_tile[1] < M[1] - 25.0f)
                );
                if (!tile_all_zero_fp16) {
#pragma unroll
                    for (int kk = 0; kk < 2; ++kk) {
                        uint32_t pa[4] = {
                            gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                            gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                            gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                            gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                        };
#pragma unroll
                        for (int dp = 0; dp < 8; ++dp) {
                            uint32_t b[4];
                            gl_ldsm4_vt(b, sm.kv.v, 16 * kk, 16 * dp);
                            gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                            gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                        }
                    }
                }
            }
            st ^= 1;
        }
        __syncthreads();
    } else {
        for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
#pragma unroll
            for (int step = 0; step < 4; ++step) {
                int kr = step * 8 + wid;
                int kp = k0 + kr;
                if (kp <= k_hi) {
                    int slot = (a.n_swa > 0) ? (kp % a.kv_len) : kp;
                    int64_t off = (int64_t)slot * slot_stride;
                    float kf[4], vf[4];
                    gl_warp_load_kv128_f4(k_layer + off, lane, false, kf);
                    gl_warp_load_kv128_f4(v_layer + off, lane, false, vf);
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
                    if (m_tile[r] > M[r]) {
                        float m_new = m_tile[r];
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
    }

    // Zero-barrier direct `bf16x2` (`uint32_t`) epilogue when `!out_q8` (`sm_120a` W4A4/W4A16/MXFP8)!
    if (!a.out_q8 || !a.out_ds) {
        if (wid * 16 < total_q) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = wid * 16 + r * 8 + g;
                if (qi < total_q) {
                    int tok_i = tok_base + (qi / group);
                    int head_i = kh * group + (qi % group);
                    float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
                    int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
                    uint32_t* dst_u32 = (uint32_t*)(a.out_bf16 + ((int64_t)tok_i * a.n_head + head_i) * 128);
#pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        int idx2 = 4 * nt + t;
                        float2 g2 = gl_load_gate2(a.gate_in, goff, idx2, bf16_io);
                        float v0 = (o[nt][2 * r + 0] * inv_l) / (1.f + expf(-g2.x));
                        float v1 = (o[nt][2 * r + 1] * inv_l) / (1.f + expf(-g2.y));
                        dst_u32[idx2] = gl_pack_bf16x2(v0, v1);
                    }
                }
            }
        }
        return;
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
                int64_t goff = (int64_t)tok_i * a.gate_row_stride + head_i * 128;
#pragma unroll
                for (int b32 = 0; b32 < 4; ++b32) {
                    int d = b32 * 32 + lane;
                    float gv = gl_load_gate1(a.gate_in, goff, d, bf16_io);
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
    int row = (int)blockIdx.y;
    bool fused = (a.tap_or_flags & 1) != 0;
    // Fast `float4` vectorized BF16-only path when `out_q8 == nullptr` (`(dim & 3) == 0`, `grid.x = ceil(dim / 1024)`):
    if ((!a.out_q8 || !a.out_ds) && (a.dim & 3) == 0 && (int)gridDim.x * 256 < a.dim) {
        int col4 = ((int)blockIdx.x * 256 + (int)threadIdx.x) * 4;
        if (row >= a.m || col4 >= a.dim) { lf_pdl_launch(); return; }
        float4 g4, u4;
        if (fused) {
            const float* gu = a.sub_in + (int64_t)row * (2 * a.dim);
            g4 = __ldg((const float4*)(gu + col4));
            u4 = __ldg((const float4*)(gu + a.dim + col4));
        } else {
            g4 = __ldg((const float4*)(a.sub_in + (int64_t)row * a.dim + col4));
            u4 = __ldg((const float4*)(a.post_norm_w + (int64_t)row * a.dim + col4));
        }
        float s0 = (g4.x / (1.f + expf(-g4.x))) * u4.x;
        float s1 = (g4.y / (1.f + expf(-g4.y))) * u4.y;
        float s2 = (g4.z / (1.f + expf(-g4.z))) * u4.z;
        float s3 = (g4.w / (1.f + expf(-g4.w))) * u4.w;
        *(uint2*)(a.out_bf16 + (int64_t)row * a.dim + col4) =
            make_uint2(gl_pack_bf16x2(s0, s1), gl_pack_bf16x2(s2, s3));
        lf_pdl_launch();
        return;
    }

    int col = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (row >= a.m || col >= a.dim) { lf_pdl_launch(); return; }

    int wid = (int)threadIdx.x >> 5;
    int b32 = (int)blockIdx.x * 8 + wid;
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

#if LF_ARCH >= 1200
LF_DEV uint32_t gl_e2m1x8_pack_sm120(const float* v, float inv_s) {
    uint16_t b0, b1, b2, b3;
    asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n\tcvt.u16.u8 %0, b;\n\t}"
        : "=h"(b0) : "f"(v[1] * inv_s), "f"(v[0] * inv_s));
    asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n\tcvt.u16.u8 %0, b;\n\t}"
        : "=h"(b1) : "f"(v[3] * inv_s), "f"(v[2] * inv_s));
    asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n\tcvt.u16.u8 %0, b;\n\t}"
        : "=h"(b2) : "f"(v[5] * inv_s), "f"(v[4] * inv_s));
    asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %1, %2;\n\tcvt.u16.u8 %0, b;\n\t}"
        : "=h"(b3) : "f"(v[7] * inv_s), "f"(v[6] * inv_s));
    return (uint32_t)(b0 & 0xFFu)
         | ((uint32_t)(b1 & 0xFFu) << 8)
         | ((uint32_t)(b2 & 0xFFu) << 16)
         | ((uint32_t)(b3 & 0xFFu) << 24);
}

LF_DEV void gl_quant64_bf16reg_to_nvfp4_sm120(
    const uint32_t (&bf2)[32],
    float inv_o,
    int mb,
    int mr8,
    int ks,
    int n_b64,
    uint2* x_fp4,
    uint32_t* x_sf
) {
    uint2 q_sub[4];
    uint8_t sc_sub[4];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        float fv[16];
        float bmax = 0.f;
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t w = bf2[sub * 8 + p];
            float v0 = gl_bf2_lo(w) * inv_o;
            float v1 = gl_bf2_hi(w) * inv_o;
            fv[p * 2 + 0] = v0;
            fv[p * 2 + 1] = v1;
            bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if (bmax <= 0.f) {
            q_sub[sub] = make_uint2(0u, 0u);
            sc_sub[sub] = 0u;
        } else {
            float sc_f = fminf(bmax * (1.f / 6.f), 448.f);
            uint16_t e4m3_p;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3_p) : "f"(0.f), "f"(sc_f));
            uint8_t sb = (uint8_t)(e4m3_p & 0x7Fu);
            if (sb == 0x7Fu) sb = 0x7Eu;
            uint16_t cp = (uint16_t)sb;
            uint32_t h2;
            asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(cp));
            float s_val = __half2float(__ushort_as_half((uint16_t)(h2 & 0xFFFFu)));
            float inv_s = (s_val > 0.f) ? __frcp_rn(s_val) : 0.f;
            q_sub[sub] = make_uint2(
                gl_e2m1x8_pack_sm120(fv + 0, inv_s),
                gl_e2m1x8_pack_sm120(fv + 8, inv_s)
            );
            sc_sub[sub] = sb;
        }
    }
    int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
    x_fp4[base + 0] = make_uint2(q_sub[0].x, q_sub[2].x);
    x_fp4[base + 1] = make_uint2(q_sub[0].y, q_sub[2].y);
    x_fp4[base + 2] = make_uint2(q_sub[1].x, q_sub[3].x);
    x_fp4[base + 3] = make_uint2(q_sub[1].y, q_sub[3].y);
    x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] =
        (uint32_t)sc_sub[0] | ((uint32_t)sc_sub[1] << 8) | ((uint32_t)sc_sub[2] << 16) | ((uint32_t)sc_sub[3] << 24);
}
#endif

// 6b. Fused SwiGLU (`silu(gate) * up`) + BF16-rounded `NVFP4` activation quantizer (`grid = [m_pad8, 1, 1], block = [<=320, 1, 1]`):
extern "C" __global__ __launch_bounds__(320, 2) void gl_swiglu_quant_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m_pad8 = (a.m + 7) & ~7;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad8 || a.dim <= 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4));

    if (m_row >= a.m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    bool fused = (a.tap_or_flags & 1) != 0;
    bool bf16_in = (a.tap_or_flags & 2) != 0;
    bool pre_swiglu_bf16 = (a.tap_or_flags & 4) != 0;
    const bf16_t* pre_swi_row = ((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim;
    const float* g_row_f = fused ? (a.sub_in + (int64_t)m_row * (2 * a.dim)) : (a.sub_in + (int64_t)m_row * a.dim);
    const float* u_row_f = fused ? (g_row_f + a.dim) : (a.post_norm_w + (int64_t)m_row * a.dim);
    const bf16_t* g_row_bf = fused
        ? (((const bf16_t*)a.sub_in) + (int64_t)m_row * (2 * a.dim))
        : (((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim);
    const bf16_t* u_row_bf = fused
        ? (g_row_bf + a.dim)
        : (((const bf16_t*)a.post_norm_w) + (int64_t)m_row * a.dim);
    int n4 = a.dim >> 2;
    __shared__ float s_wmax[16];

    auto load_gu4 = [&](int c4, float4& g4, float4& u4) {
        if (bf16_in) {
            uint2 gw = __ldg(((const uint2*)g_row_bf) + c4);
            uint2 uw = __ldg(((const uint2*)u_row_bf) + c4);
            g4 = make_float4(gl_bf2_lo(gw.x), gl_bf2_hi(gw.x), gl_bf2_lo(gw.y), gl_bf2_hi(gw.y));
            u4 = make_float4(gl_bf2_lo(uw.x), gl_bf2_hi(uw.x), gl_bf2_lo(uw.y), gl_bf2_hi(uw.y));
        } else {
            g4 = __ldg(((const float4*)g_row_f) + c4);
            u4 = __ldg(((const float4*)u_row_f) + c4);
        }
    };

    // Fast single-pass warp-coalesced global read + conflict-free SMEM `64`-elem block transpose (`H_ff <= 19968 = 312 * 64`).
    if (n_b64 <= 312 && n_b64 <= bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[312][33];
        float amax = 0.f;
        for (int c4 = tid; c4 < n4; c4 += bdim) {
            uint32_t p01, p23;
            if (pre_swiglu_bf16) {
                uint2 pw = __ldg(((const uint2*)pre_swi_row) + c4);
                p01 = pw.x;
                p23 = pw.y;
            } else {
                float4 g4, u4;
                load_gu4(c4, g4, u4);
                float s0 = (g4.x / (1.f + expf(-g4.x))) * u4.x;
                float s1 = (g4.y / (1.f + expf(-g4.y))) * u4.y;
                float s2 = (g4.z / (1.f + expf(-g4.z))) * u4.z;
                float s3 = (g4.w / (1.f + expf(-g4.w))) * u4.w;
                p01 = gl_pack_bf16x2(s0, s1);
                p23 = gl_pack_bf16x2(s2, s3);
            }
            int ks = c4 >> 4;
            int q2 = (c4 & 15) * 2;
            s_bf2[ks][q2 + 0] = p01;
            s_bf2[ks][q2 + 1] = p23;
            amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
            amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float amax = 0.f;
    for (int c4 = tid; c4 < n4; c4 += bdim) {
        uint32_t p01, p23;
        if (pre_swiglu_bf16) {
            uint2 pw = __ldg(((const uint2*)pre_swi_row) + c4);
            p01 = pw.x;
            p23 = pw.y;
        } else {
            float4 g4, u4;
            load_gu4(c4, g4, u4);
            p01 = gl_pack_bf16x2((g4.x / (1.f + expf(-g4.x))) * u4.x, (g4.y / (1.f + expf(-g4.y))) * u4.y);
            p23 = gl_pack_bf16x2((g4.z / (1.f + expf(-g4.z))) * u4.z, (g4.w / (1.f + expf(-g4.w))) * u4.w);
        }
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            if (pre_swiglu_bf16) {
                uint2 pw = __ldg(((const uint2*)pre_swi_row) + ks * 16 + q);
                bf2[q * 2 + 0] = pw.x;
                bf2[q * 2 + 1] = pw.y;
            } else {
                float4 g4, u4;
                load_gu4(ks * 16 + q, g4, u4);
                bf2[q * 2 + 0] = gl_pack_bf16x2((g4.x / (1.f + expf(-g4.x))) * u4.x, (g4.y / (1.f + expf(-g4.y))) * u4.y);
                bf2[q * 2 + 1] = gl_pack_bf16x2((g4.z / (1.f + expf(-g4.z))) * u4.z, (g4.w / (1.f + expf(-g4.w))) * u4.w);
            }
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// 2b. Fused `post_attention_norm` + Residual Add (`h += y_norm`) + `ffn_norm` + BF16-rounded `NVFP4` Quantizer (`block = [<=256, 1, 1]`):
extern "C" __global__ __launch_bounds__(256, 2) void gl_postnorm_res_prenorm_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m_pad8 = (a.m + 7) & ~7;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad8 || a.dim <= 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4));

    if (m_row >= a.m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    __shared__ float s_wmax[16];
    bool bf16_in = (a.tap_or_flags >= 0) && ((a.tap_or_flags & 2) != 0);
    bool bf16_h = (a.tap_or_flags >= 0) && ((a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0);
    const float4* y4 = (const float4*)(a.sub_in + (int64_t)m_row * a.dim);
    const uint2* y4_bf = (const uint2*)(((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim);
    float4* h4 = (float4*)(a.h + (int64_t)m_row * a.dim);
    uint2* h2_bf = (uint2*)(((bf16_t*)a.h) + (int64_t)m_row * a.dim);
    const float4* pw4 = (const float4*)a.post_norm_w;
    const float4* nw4 = (const float4*)a.pre_norm_w;
    int n4 = a.dim >> 2;
    auto load_y4 = [&](int i4) -> float4 {
        if (bf16_in) {
            uint2 u = __ldg(y4_bf + i4);
            return make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        }
        return __ldg(y4 + i4);
    };
    auto load_h4 = [&](int i4) -> float4 {
        if (bf16_h) {
            uint2 u = __ldg(h2_bf + i4);
            return make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        }
        return __ldg(h4 + i4);
    };

    // Fast single-read register-cached warp-coalesced path + conflict-free SMEM `64`-elem block transpose
    // (`dim <= 8192 = 128 * 64`, `dim = 6656` -> `4` `uint4`s/thread when `bf16_h`, `0` global re-reads!).
    if (n_b64 <= 128 && n_b64 <= bdim && n4 <= 8 * bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[128][33];
        float amax = 0.f;
        if (bf16_h) {
            int n8 = a.dim >> 3;
            const uint4* y_u4_bf = (const uint4*)y4_bf;
            uint4* h_u4 = (uint4*)h2_bf;
            uint4 ry_u4[4];
            uint4 rh_u4[4];
            float ss_y = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    uint4 yu;
                    float yv[8];
                    if (bf16_in) {
                        yu = __ldg(y_u4_bf + i8);
                        gl_unpack_bf16x8(yu, yv);
                    } else {
                        float4 ya = __ldg(y4 + 2 * i8);
                        float4 yb = __ldg(y4 + 2 * i8 + 1);
                        yv[0] = ya.x; yv[1] = ya.y; yv[2] = ya.z; yv[3] = ya.w;
                        yv[4] = yb.x; yv[5] = yb.y; yv[6] = yb.z; yv[7] = yb.w;
                        yu = gl_pack_bf16x8(yv);
                    }
                    ry_u4[k] = yu;
                    rh_u4[k] = __ldg(h_u4 + i8);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_y += yv[j] * yv[j];
                } else {
                    ry_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                    rh_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            ss_y = lf_warp_sum(ss_y);
            if (lane == 0) sm0[wid] = ss_y;
            __syncthreads();
            float tot_y = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
            float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float yv[8], hv[8];
                    gl_unpack_bf16x8(ry_u4[k], yv);
                    gl_unpack_bf16x8(rh_u4[k], hv);
                    float4 pw0 = __ldg(pw4 + 2 * i8);
                    float4 pw1 = __ldg(pw4 + 2 * i8 + 1);
                    hv[0] = fmaf(yv[0] * sc_y, pw0.x, hv[0]);
                    hv[1] = fmaf(yv[1] * sc_y, pw0.y, hv[1]);
                    hv[2] = fmaf(yv[2] * sc_y, pw0.z, hv[2]);
                    hv[3] = fmaf(yv[3] * sc_y, pw0.w, hv[3]);
                    hv[4] = fmaf(yv[4] * sc_y, pw1.x, hv[4]);
                    hv[5] = fmaf(yv[5] * sc_y, pw1.y, hv[5]);
                    hv[6] = fmaf(yv[6] * sc_y, pw1.z, hv[6]);
                    hv[7] = fmaf(yv[7] * sc_y, pw1.w, hv[7]);
                    uint4 hu = gl_pack_bf16x8(hv);
                    h_u4[i8] = hu;
                    rh_u4[k] = hu;
                    gl_unpack_bf16x8(hu, hv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_h += hv[j] * hv[j];
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float hv[8];
                    gl_unpack_bf16x8(rh_u4[k], hv);
                    float4 nw0 = __ldg(nw4 + 2 * i8);
                    float4 nw1 = __ldg(nw4 + 2 * i8 + 1);
                    uint32_t p01 = gl_pack_bf16x2(hv[0] * sc_h * nw0.x, hv[1] * sc_h * nw0.y);
                    uint32_t p23 = gl_pack_bf16x2(hv[2] * sc_h * nw0.z, hv[3] * sc_h * nw0.w);
                    uint32_t p45 = gl_pack_bf16x2(hv[4] * sc_h * nw1.x, hv[5] * sc_h * nw1.y);
                    uint32_t p67 = gl_pack_bf16x2(hv[6] * sc_h * nw1.z, hv[7] * sc_h * nw1.w);
                    int ks = i8 >> 3;
                    int q4 = (i8 & 7) * 4;
                    s_bf2[ks][q4 + 0] = p01;
                    s_bf2[ks][q4 + 1] = p23;
                    s_bf2[ks][q4 + 2] = p45;
                    s_bf2[ks][q4 + 3] = p67;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p45)), fabsf(gl_bf2_hi(p45))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p67)), fabsf(gl_bf2_hi(p67))));
                }
            }
        } else {
            float4 ry[8];
            float4 rh[8];
            float ss_y = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 yv = load_y4(i4);
                    float4 hv = __ldg(h4 + i4);
                    ry[k] = yv;
                    rh[k] = hv;
                    ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
                } else {
                    ry[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                    rh[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            ss_y = lf_warp_sum(ss_y);
            if (lane == 0) sm0[wid] = ss_y;
            __syncthreads();
            float tot_y = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
            float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 pw = __ldg(pw4 + i4);
                    float4 hv;
                    hv.x = fmaf(ry[k].x * sc_y, pw.x, rh[k].x);
                    hv.y = fmaf(ry[k].y * sc_y, pw.y, rh[k].y);
                    hv.z = fmaf(ry[k].z * sc_y, pw.z, rh[k].z);
                    hv.w = fmaf(ry[k].w * sc_y, pw.w, rh[k].w);
                    rh[k] = hv;
                    h4[i4] = hv;
                    ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 nw = __ldg(nw4 + i4);
                    uint32_t p01 = gl_pack_bf16x2(rh[k].x * sc_h * nw.x, rh[k].y * sc_h * nw.y);
                    uint32_t p23 = gl_pack_bf16x2(rh[k].z * sc_h * nw.z, rh[k].w * sc_h * nw.w);
                    int ks = i4 >> 4;
                    int q2 = (i4 & 15) * 2;
                    s_bf2[ks][q2 + 0] = p01;
                    s_bf2[ks][q2 + 1] = p23;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float ss_y = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 yv = load_y4(i4);
        ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
    }
    ss_y = lf_warp_sum(ss_y);
    if (lane == 0) sm0[wid] = ss_y;
    __syncthreads();
    float tot_y = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
    float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

    float ss_h = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 yv = load_y4(i4);
        float4 hv = load_h4(i4);
        float4 pw = __ldg(pw4 + i4);
        hv.x = fmaf(yv.x * sc_y, pw.x, hv.x);
        hv.y = fmaf(yv.y * sc_y, pw.y, hv.y);
        hv.z = fmaf(yv.z * sc_y, pw.z, hv.z);
        hv.w = fmaf(yv.w * sc_y, pw.w, hv.w);
        if (bf16_h) {
            uint2 hu = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
            h2_bf[i4] = hu;
            hv = make_float4(gl_bf2_lo(hu.x), gl_bf2_hi(hu.x), gl_bf2_lo(hu.y), gl_bf2_hi(hu.y));
        } else {
            h4[i4] = hv;
        }
        ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm1[wid] = ss_h;
    __syncthreads();
    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    float amax = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 hv = load_h4(i4);
        float4 nw = __ldg(nw4 + i4);
        uint32_t p01 = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
        uint32_t p23 = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        const float4* nw4k = nw4 + ks * 16;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            float4 hv = load_h4(ks * 16 + q);
            float4 nw = __ldg(nw4k + q);
            bf2[q * 2 + 0] = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
            bf2[q * 2 + 1] = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// 2c. Warp-coalesced `BF16 [m, dim]` (`(const bf16_t*)a.sub_in`) -> repacked `NVFP4` (`a.out_q8`, `a.out_ds` + `x_outer`)
// for `wo` prefill input (`grid = [m_pad8, 1, 1], block = [128 or 256, 1, 1]`).
extern "C" __global__ __launch_bounds__(256, 2) void gl_quant_bf16_to_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m_pad8 = (a.m + 7) & ~7;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad8 || a.dim <= 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4));

    if (m_row >= a.m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    __shared__ float s_wmax[16];
    const uint2* in_u2 = (const uint2*)(((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim);
    int n4 = a.dim >> 2;

    if (n_b64 <= 128 && n_b64 <= bdim && n4 <= 8 * bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[128][33];
        float amax = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int i4 = tid + k * bdim;
            if (i4 < n4) {
                uint2 u = __ldg(in_u2 + i4);
                int ks = i4 >> 4;
                int q2 = (i4 & 15) * 2;
                s_bf2[ks][q2 + 0] = u.x;
                s_bf2[ks][q2 + 1] = u.y;
                amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(u.x)), fabsf(gl_bf2_hi(u.x))));
                amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(u.y)), fabsf(gl_bf2_hi(u.y))));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float amax = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        uint2 u = __ldg(in_u2 + i4);
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(u.x)), fabsf(gl_bf2_hi(u.x))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(u.y)), fabsf(gl_bf2_hi(u.y))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        const uint2* in_k = in_u2 + ks * 16;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            uint2 u = __ldg(in_k + q);
            bf2[q * 2 + 0] = u.x;
            bf2[q * 2 + 1] = u.y;
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// 1c. Warp-coalesced Embedding Lookup + Unweighted RMSNorm (`pre_eps`) -> `h[m, dim]` + `blk.0.attn_norm` (`pre_norm_w`, `pre_eps`)
// -> repacked `NVFP4` (`out_q8`, `out_ds` + `x_outer`), `grid = [m_pad8, 1, 1], block = [128 or 256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 2) void gl_embed_unweighted_rmsnorm_prenorm_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m_pad8 = (a.m + 7) & ~7;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad8 || a.dim <= 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4));

    if (m_row >= a.m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    __shared__ float s_wmax[16];
    bool bf16_h = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0);
    int tok = a.tokens[m_row];
    const uint2* e_u2 = (const uint2*)(a.embed_w + (int64_t)tok * a.dim);
    float4* h4 = (float4*)(a.h + (int64_t)m_row * a.dim);
    uint2* h2_bf = (uint2*)(((bf16_t*)a.h) + (int64_t)m_row * a.dim);
    const float4* nw4 = (const float4*)a.pre_norm_w;
    int n4 = a.dim >> 2;

    if (n_b64 <= 128 && n_b64 <= bdim && n4 <= 8 * bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[128][33];
        float amax = 0.f;
        if (bf16_h) {
            int n8 = a.dim >> 3;
            const uint4* e_u4 = (const uint4*)e_u2;
            uint4* h_u4 = (uint4*)h2_bf;
            uint4 re_u4[4];
            float ss_e = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    uint4 u = __ldg(e_u4 + i8);
                    re_u4[k] = u;
                    float ev[8];
                    gl_unpack_bf16x8(u, ev);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_e += ev[j] * ev[j];
                } else {
                    re_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            ss_e = lf_warp_sum(ss_e);
            if (lane == 0) sm0[wid] = ss_e;
            __syncthreads();
            float tot_e = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_e += sm0[w];
            float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float hv[8];
                    gl_unpack_bf16x8(re_u4[k], hv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) hv[j] *= sc_e;
                    uint4 hu = gl_pack_bf16x8(hv);
                    h_u4[i8] = hu;
                    re_u4[k] = hu;
                    gl_unpack_bf16x8(hu, hv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_h += hv[j] * hv[j];
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float hv[8];
                    gl_unpack_bf16x8(re_u4[k], hv);
                    float4 nw0 = __ldg(nw4 + 2 * i8);
                    float4 nw1 = __ldg(nw4 + 2 * i8 + 1);
                    uint32_t p01 = gl_pack_bf16x2(hv[0] * sc_h * nw0.x, hv[1] * sc_h * nw0.y);
                    uint32_t p23 = gl_pack_bf16x2(hv[2] * sc_h * nw0.z, hv[3] * sc_h * nw0.w);
                    uint32_t p45 = gl_pack_bf16x2(hv[4] * sc_h * nw1.x, hv[5] * sc_h * nw1.y);
                    uint32_t p67 = gl_pack_bf16x2(hv[6] * sc_h * nw1.z, hv[7] * sc_h * nw1.w);
                    if (a.out_bf16) {
                        ((uint4*)(a.out_bf16 + (int64_t)m_row * a.dim))[i8] = make_uint4(p01, p23, p45, p67);
                    }
                    int ks = i8 >> 3;
                    int q4 = (i8 & 7) * 4;
                    s_bf2[ks][q4 + 0] = p01;
                    s_bf2[ks][q4 + 1] = p23;
                    s_bf2[ks][q4 + 2] = p45;
                    s_bf2[ks][q4 + 3] = p67;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p45)), fabsf(gl_bf2_hi(p45))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p67)), fabsf(gl_bf2_hi(p67))));
                }
            }
        } else {
            float4 rh[8];
            float ss_e = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    uint2 u = __ldg(e_u2 + i4);
                    float4 ev = make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
                    rh[k] = ev;
                    ss_e += ev.x * ev.x + ev.y * ev.y + ev.z * ev.z + ev.w * ev.w;
                } else {
                    rh[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            ss_e = lf_warp_sum(ss_e);
            if (lane == 0) sm0[wid] = ss_e;
            __syncthreads();
            float tot_e = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_e += sm0[w];
            float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 hv = make_float4(rh[k].x * sc_e, rh[k].y * sc_e, rh[k].z * sc_e, rh[k].w * sc_e);
                    rh[k] = hv;
                    h4[i4] = hv;
                    ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 nw = __ldg(nw4 + i4);
                    uint32_t p01 = gl_pack_bf16x2(rh[k].x * sc_h * nw.x, rh[k].y * sc_h * nw.y);
                    uint32_t p23 = gl_pack_bf16x2(rh[k].z * sc_h * nw.z, rh[k].w * sc_h * nw.w);
                    if (a.out_bf16) {
                        ((uint2*)(a.out_bf16 + (int64_t)m_row * a.dim))[i4] = make_uint2(p01, p23);
                    }
                    int ks = i4 >> 4;
                    int q2 = (i4 & 15) * 2;
                    s_bf2[ks][q2 + 0] = p01;
                    s_bf2[ks][q2 + 1] = p23;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float ss_e = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        uint2 u = __ldg(e_u2 + i4);
        float4 ev = make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        ss_e += ev.x * ev.x + ev.y * ev.y + ev.z * ev.z + ev.w * ev.w;
    }
    ss_e = lf_warp_sum(ss_e);
    if (lane == 0) sm0[wid] = ss_e;
    __syncthreads();
    float tot_e = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_e += sm0[w];
    float sc_e = rsqrtf(tot_e / (float)a.dim + a.pre_eps);

    float ss_h = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        uint2 u = __ldg(e_u2 + i4);
        float4 hv = make_float4(
            gl_bf2_lo(u.x) * sc_e, gl_bf2_hi(u.x) * sc_e,
            gl_bf2_lo(u.y) * sc_e, gl_bf2_hi(u.y) * sc_e
        );
        if (bf16_h) {
            uint2 hu = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
            h2_bf[i4] = hu;
            hv = make_float4(gl_bf2_lo(hu.x), gl_bf2_hi(hu.x), gl_bf2_lo(hu.y), gl_bf2_hi(hu.y));
        } else {
            h4[i4] = hv;
        }
        ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm1[wid] = ss_h;
    __syncthreads();
    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    float amax = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 hv = bf16_h
            ? make_float4(gl_bf2_lo(h2_bf[i4].x), gl_bf2_hi(h2_bf[i4].x), gl_bf2_lo(h2_bf[i4].y), gl_bf2_hi(h2_bf[i4].y))
            : h4[i4];
        float4 nw = __ldg(nw4 + i4);
        uint32_t p01 = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
        uint32_t p23 = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        const float4* nw4k = nw4 + ks * 16;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            int i4 = ks * 16 + q;
            float4 hv = bf16_h
                ? make_float4(gl_bf2_lo(h2_bf[i4].x), gl_bf2_hi(h2_bf[i4].x), gl_bf2_lo(h2_bf[i4].y), gl_bf2_hi(h2_bf[i4].y))
                : h4[i4];
            float4 nw = __ldg(nw4k + q);
            bf2[q * 2 + 0] = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
            bf2[q * 2 + 1] = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// 1d. Multimodal image-span pre-norm from overridden `h[m, dim]` (`row_off = a.tap_or_flags`, `span_m = a.n_taps`,
// `full_m = a.m`) -> `blk.0.attn_norm` (`pre_norm_w`, `pre_eps`) -> in-place repacked `NVFP4` rows `[row_off .. row_off + span_m)`
// (`grid = [span_m, 1, 1], block = [128 or 256, 1, 1]`; disjoint per-row `mr8` slots preserve neighboring text rows!).
extern "C" __global__ __launch_bounds__(256, 2) void gl_prenorm_from_h_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int local_row = (int)blockIdx.x;
    if (local_row >= a.n_taps || a.dim <= 0) return;
    bool bf16_h = (a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0;
    int row_off = a.tap_or_flags & ~GL_ELEM_FLAG_BF16_H;
    int m_row = row_off + local_row;
    if (m_row < 0 || m_row >= a.m) return;

    int m_pad8 = (a.m + 7) & ~7;
    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4));

    __shared__ float sm0[16];
    __shared__ float s_wmax[16];
    const float4* h4 = (const float4*)(a.h + (int64_t)m_row * a.dim);
    const uint2* h2_bf = (const uint2*)(((const bf16_t*)a.h) + (int64_t)m_row * a.dim);
    const float4* nw4 = (const float4*)a.pre_norm_w;
    int n4 = a.dim >> 2;
    auto load_h4 = [&](int i4) -> float4 {
        if (bf16_h) {
            uint2 u = __ldg(h2_bf + i4);
            return make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        }
        return __ldg(h4 + i4);
    };

    if (n_b64 <= 128 && n_b64 <= bdim && n4 <= 8 * bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[128][33];
        float amax = 0.f;
        if (bf16_h) {
            int n8 = a.dim >> 3;
            const uint4* h_u4 = (const uint4*)h2_bf;
            uint4 rh_u4[4];
            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    uint4 u = __ldg(h_u4 + i8);
                    rh_u4[k] = u;
                    float hv[8];
                    gl_unpack_bf16x8(u, hv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_h += hv[j] * hv[j];
                } else {
                    rh_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm0[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm0[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float hv[8];
                    gl_unpack_bf16x8(rh_u4[k], hv);
                    float4 nw0 = __ldg(nw4 + 2 * i8);
                    float4 nw1 = __ldg(nw4 + 2 * i8 + 1);
                    uint32_t p01 = gl_pack_bf16x2(hv[0] * sc_h * nw0.x, hv[1] * sc_h * nw0.y);
                    uint32_t p23 = gl_pack_bf16x2(hv[2] * sc_h * nw0.z, hv[3] * sc_h * nw0.w);
                    uint32_t p45 = gl_pack_bf16x2(hv[4] * sc_h * nw1.x, hv[5] * sc_h * nw1.y);
                    uint32_t p67 = gl_pack_bf16x2(hv[6] * sc_h * nw1.z, hv[7] * sc_h * nw1.w);
                    int ks = i8 >> 3;
                    int q4 = (i8 & 7) * 4;
                    s_bf2[ks][q4 + 0] = p01;
                    s_bf2[ks][q4 + 1] = p23;
                    s_bf2[ks][q4 + 2] = p45;
                    s_bf2[ks][q4 + 3] = p67;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p45)), fabsf(gl_bf2_hi(p45))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p67)), fabsf(gl_bf2_hi(p67))));
                }
            }
        } else {
            float4 rh[8];
            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 hv = __ldg(h4 + i4);
                    rh[k] = hv;
                    ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                } else {
                    rh[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm0[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm0[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 nw = __ldg(nw4 + i4);
                    uint32_t p01 = gl_pack_bf16x2(rh[k].x * sc_h * nw.x, rh[k].y * sc_h * nw.y);
                    uint32_t p23 = gl_pack_bf16x2(rh[k].z * sc_h * nw.z, rh[k].w * sc_h * nw.w);
                    int ks = i4 >> 4;
                    int q2 = (i4 & 15) * 2;
                    s_bf2[ks][q2 + 0] = p01;
                    s_bf2[ks][q2 + 1] = p23;
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float ss_h = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 hv = load_h4(i4);
        ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm0[wid] = ss_h;
    __syncthreads();
    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm0[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    float amax = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 hv = load_h4(i4);
        float4 nw = __ldg(nw4 + i4);
        uint32_t p01 = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
        uint32_t p23 = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        const float4* nw4k = nw4 + ks * 16;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            float4 hv = load_h4(ks * 16 + q);
            float4 nw = __ldg(nw4k + q);
            bf2[q * 2 + 0] = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
            bf2[q * 2 + 1] = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// 2d. Warp-coalesced 4-in-1 `post_ffw_norm` (`post_eps`) + Residual Add (`h += y_norm`)
// + Optional BF16 DFlash-2 Tap (`taps_bf16[row, tap_slot, :]`) + Next Pre-Norm (`pre_norm_w`, `pre_eps`)
// -> repacked `NVFP4` (`out_q8`, `out_ds` + `x_outer`) and/or `BF16` (`out_bf16` on final layer for `w_output`).
// `a.tap_or_flags` layout:
//   low 16 bits (`(int16_t)(a.tap_or_flags & 0xFFFF)`): signed `tap_slot` (`-1` = none, `0..n_taps-1` = tap index)
//   bit 16 (`GL_TAP_POSTNORM_BF16_IN = 1 << 16`, ignored when `tap_or_flags == -1`): `sub_in` is `bf16_t*` instead of `float*`.
extern "C" __global__ __launch_bounds__(256, 2) void gl_postnorm_res_tap_prenorm_nvfp4_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    bool want_nvfp4 = (a.out_q8 != nullptr) && (a.out_ds != nullptr);
    bool want_bf16 = (a.out_bf16 != nullptr);
    bool want_prenorm = (a.pre_norm_w != nullptr) && (want_nvfp4 || want_bf16);
    int m_pad8 = (a.m + 7) & ~7;
    int m_lim = want_nvfp4 ? m_pad8 : a.m;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_lim || a.dim <= 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = want_nvfp4 ? (float*)((uint8_t*)a.out_ds + (int64_t)m_pad8 * (a.dim >> 4)) : nullptr;

    if (m_row >= a.m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    int tap_slot = (a.tap_or_flags == -1) ? -1 : (int)(int16_t)(a.tap_or_flags & 0xFFFF);
    bool bf16_in = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_TAP_POSTNORM_BF16_IN) != 0);
    bool bf16_h = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0);
    bool do_tap = (tap_slot >= 0) && (a.taps_bf16 != nullptr) && (tap_slot < a.n_taps);
    uint2* tap_u2 = do_tap ? (uint2*)(a.taps_bf16 + ((int64_t)m_row * a.n_taps + tap_slot) * a.dim) : nullptr;
    uint2* out_u2 = want_bf16 ? (uint2*)(a.out_bf16 + (int64_t)m_row * a.dim) : nullptr;

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    __shared__ float s_wmax[16];
    const float4* y4 = (const float4*)(a.sub_in + (int64_t)m_row * a.dim);
    const uint2* y4_bf = (const uint2*)(((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim);
    float4* h4 = (float4*)(a.h + (int64_t)m_row * a.dim);
    uint2* h2_bf = (uint2*)(((bf16_t*)a.h) + (int64_t)m_row * a.dim);
    const float4* pw4 = (const float4*)a.post_norm_w;
    const float4* nw4 = (const float4*)a.pre_norm_w;
    int n4 = a.dim >> 2;
    auto load_y4 = [&](int i4) -> float4 {
        if (bf16_in) {
            uint2 u = __ldg(y4_bf + i4);
            return make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        }
        return __ldg(y4 + i4);
    };
    auto load_h4 = [&](int i4) -> float4 {
        if (bf16_h) {
            uint2 u = __ldg(h2_bf + i4);
            return make_float4(gl_bf2_lo(u.x), gl_bf2_hi(u.x), gl_bf2_lo(u.y), gl_bf2_hi(u.y));
        }
        return __ldg(h4 + i4);
    };

    if (n_b64 <= 128 && n_b64 <= bdim && n4 <= 8 * bdim && (a.dim & 63) == 0) {
        __shared__ uint32_t s_bf2[128][33];
        float amax = 0.f;
        if (bf16_h) {
            int n8 = a.dim >> 3;
            const uint4* y_u4_bf = (const uint4*)y4_bf;
            uint4* h_u4 = (uint4*)h2_bf;
            uint4* tap_u4 = (uint4*)tap_u2;
            uint4* out_u4 = (uint4*)out_u2;
            uint4 ry_u4[4];
            uint4 rh_u4[4];
            float ss_y = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    uint4 yu;
                    float yv[8];
                    if (bf16_in) {
                        yu = __ldg(y_u4_bf + i8);
                        gl_unpack_bf16x8(yu, yv);
                    } else {
                        float4 ya = __ldg(y4 + 2 * i8);
                        float4 yb = __ldg(y4 + 2 * i8 + 1);
                        yv[0] = ya.x; yv[1] = ya.y; yv[2] = ya.z; yv[3] = ya.w;
                        yv[4] = yb.x; yv[5] = yb.y; yv[6] = yb.z; yv[7] = yb.w;
                        yu = gl_pack_bf16x8(yv);
                    }
                    ry_u4[k] = yu;
                    rh_u4[k] = __ldg(h_u4 + i8);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_y += yv[j] * yv[j];
                } else {
                    ry_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                    rh_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            ss_y = lf_warp_sum(ss_y);
            if (lane == 0) sm0[wid] = ss_y;
            __syncthreads();
            float tot_y = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
            float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float yv[8], hv[8];
                    gl_unpack_bf16x8(ry_u4[k], yv);
                    gl_unpack_bf16x8(rh_u4[k], hv);
                    float4 pw0 = __ldg(pw4 + 2 * i8);
                    float4 pw1 = __ldg(pw4 + 2 * i8 + 1);
                    hv[0] = fmaf(yv[0] * sc_y, pw0.x, hv[0]);
                    hv[1] = fmaf(yv[1] * sc_y, pw0.y, hv[1]);
                    hv[2] = fmaf(yv[2] * sc_y, pw0.z, hv[2]);
                    hv[3] = fmaf(yv[3] * sc_y, pw0.w, hv[3]);
                    hv[4] = fmaf(yv[4] * sc_y, pw1.x, hv[4]);
                    hv[5] = fmaf(yv[5] * sc_y, pw1.y, hv[5]);
                    hv[6] = fmaf(yv[6] * sc_y, pw1.z, hv[6]);
                    hv[7] = fmaf(yv[7] * sc_y, pw1.w, hv[7]);
                    uint4 hu = gl_pack_bf16x8(hv);
                    h_u4[i8] = hu;
                    if (tap_u4) tap_u4[i8] = hu;
                    rh_u4[k] = hu;
                    gl_unpack_bf16x8(hu, hv);
#pragma unroll
                    for (int j = 0; j < 8; ++j) ss_h += hv[j] * hv[j];
                }
            }
            if (!want_prenorm) return;

            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int i8 = tid + k * bdim;
                if (i8 < n8) {
                    float hv[8];
                    gl_unpack_bf16x8(rh_u4[k], hv);
                    float4 nw0 = __ldg(nw4 + 2 * i8);
                    float4 nw1 = __ldg(nw4 + 2 * i8 + 1);
                    uint32_t p01 = gl_pack_bf16x2(hv[0] * sc_h * nw0.x, hv[1] * sc_h * nw0.y);
                    uint32_t p23 = gl_pack_bf16x2(hv[2] * sc_h * nw0.z, hv[3] * sc_h * nw0.w);
                    uint32_t p45 = gl_pack_bf16x2(hv[4] * sc_h * nw1.x, hv[5] * sc_h * nw1.y);
                    uint32_t p67 = gl_pack_bf16x2(hv[6] * sc_h * nw1.z, hv[7] * sc_h * nw1.w);
                    if (out_u4) out_u4[i8] = make_uint4(p01, p23, p45, p67);
                    if (want_nvfp4) {
                        int ks = i8 >> 3;
                        int q4 = (i8 & 7) * 4;
                        s_bf2[ks][q4 + 0] = p01;
                        s_bf2[ks][q4 + 1] = p23;
                        s_bf2[ks][q4 + 2] = p45;
                        s_bf2[ks][q4 + 3] = p67;
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p45)), fabsf(gl_bf2_hi(p45))));
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p67)), fabsf(gl_bf2_hi(p67))));
                    }
                }
            }
        } else {
            float4 ry[8];
            float4 rh[8];
            float ss_y = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 yv = load_y4(i4);
                    float4 hv = __ldg(h4 + i4);
                    ry[k] = yv;
                    rh[k] = hv;
                    ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
                } else {
                    ry[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                    rh[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
            ss_y = lf_warp_sum(ss_y);
            if (lane == 0) sm0[wid] = ss_y;
            __syncthreads();
            float tot_y = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
            float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

            float ss_h = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 pw = __ldg(pw4 + i4);
                    float4 hv;
                    hv.x = fmaf(ry[k].x * sc_y, pw.x, rh[k].x);
                    hv.y = fmaf(ry[k].y * sc_y, pw.y, rh[k].y);
                    hv.z = fmaf(ry[k].z * sc_y, pw.z, rh[k].z);
                    hv.w = fmaf(ry[k].w * sc_y, pw.w, rh[k].w);
                    rh[k] = hv;
                    h4[i4] = hv;
                    if (tap_u2) {
                        tap_u2[i4] = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
                    }
                    ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
                }
            }
            if (!want_prenorm) return;

            ss_h = lf_warp_sum(ss_h);
            if (lane == 0) sm1[wid] = ss_h;
            __syncthreads();
            float tot_h = 0.f;
            for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
            float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i4 = tid + k * bdim;
                if (i4 < n4) {
                    float4 nw = __ldg(nw4 + i4);
                    uint32_t p01 = gl_pack_bf16x2(rh[k].x * sc_h * nw.x, rh[k].y * sc_h * nw.y);
                    uint32_t p23 = gl_pack_bf16x2(rh[k].z * sc_h * nw.z, rh[k].w * sc_h * nw.w);
                    if (out_u2) out_u2[i4] = make_uint2(p01, p23);
                    if (want_nvfp4) {
                        int ks = i4 >> 4;
                        int q2 = (i4 & 15) * 2;
                        s_bf2[ks][q2 + 0] = p01;
                        s_bf2[ks][q2 + 1] = p23;
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                    }
                }
            }
        }
        if (!want_nvfp4) return;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) s_wmax[wid] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            uint32_t bf2[32];
#pragma unroll
            for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float ss_y = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 yv = load_y4(i4);
        ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
    }
    ss_y = lf_warp_sum(ss_y);
    if (lane == 0) sm0[wid] = ss_y;
    __syncthreads();
    float tot_y = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
    float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

    float ss_h = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 yv = load_y4(i4);
        float4 hv = load_h4(i4);
        float4 pw = __ldg(pw4 + i4);
        hv.x = fmaf(yv.x * sc_y, pw.x, hv.x);
        hv.y = fmaf(yv.y * sc_y, pw.y, hv.y);
        hv.z = fmaf(yv.z * sc_y, pw.z, hv.z);
        hv.w = fmaf(yv.w * sc_y, pw.w, hv.w);
        uint2 hu = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
        if (bf16_h) {
            h2_bf[i4] = hu;
            hv = make_float4(gl_bf2_lo(hu.x), gl_bf2_hi(hu.x), gl_bf2_lo(hu.y), gl_bf2_hi(hu.y));
        } else {
            h4[i4] = hv;
        }
        if (tap_u2) {
            tap_u2[i4] = hu;
        }
        ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    if (!want_prenorm) return;

    ss_h = lf_warp_sum(ss_h);
    if (lane == 0) sm1[wid] = ss_h;
    __syncthreads();
    float tot_h = 0.f;
    for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
    float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

    float amax = 0.f;
    for (int i4 = tid; i4 < n4; i4 += bdim) {
        float4 hv = load_h4(i4);
        float4 nw = __ldg(nw4 + i4);
        uint32_t p01 = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
        uint32_t p23 = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        if (out_u2) out_u2[i4] = make_uint2(p01, p23);
        if (want_nvfp4) {
            amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
            amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
        }
    }
    if (!want_nvfp4) return;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) s_wmax[wid] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        const float4* nw4k = nw4 + ks * 16;
#pragma unroll
        for (int q = 0; q < 16; ++q) {
            float4 hv = load_h4(ks * 16 + q);
            float4 nw = __ldg(nw4k + q);
            bf2[q * 2 + 0] = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
            bf2[q * 2 + 1] = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// Fused `post_ffn_norm(sub_in)` + `BF16` residual `h += y_norm` + optional `taps_bf16` + `next_attn_norm(h)`
// -> direct two-term (`q0` at `2 * m_row`, `q1` at `2 * m_row + 1`) repacked `NVFP4` (`dim <= 8,192`, `(dim & 63) == 0`),
// eliminating 51 separate `qsc_quant_x_nvfp4_2term_sm120` launches + `d_xn_bf16` DRAM round-trips per round!
extern "C" __global__ __launch_bounds__(256, 2) void gl_postnorm_res_tap_prenorm_nvfp4_2term_sm120(const __grid_constant__ GlimmerElemArgs a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m_pad4 = (a.m + 3) & ~3;
    int m2_pad8 = m_pad4 << 1;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad4 || a.dim <= 0 || (a.dim & 63) != 0) return;

    int mb = m_row >> 2;
    int mr8_0 = (m_row & 3) << 1;
    int mr8_1 = mr8_0 + 1;
    int n_b64 = a.dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.out_q8;
    uint32_t* x_sf = (uint32_t*)a.out_ds;
    float* x_outer = (float*)((uint8_t*)a.out_ds + (int64_t)m2_pad8 * (a.dim >> 4));

    if (m_row >= a.m) {
        if (tid == 0) {
            x_outer[2 * m_row + 0] = 0.f;
            x_outer[2 * m_row + 1] = 0.f;
        }
        for (int ks = tid; ks < n_b64; ks += bdim) {
            for (int term = 0; term < 2; ++term) {
                int mr8 = mr8_0 + term;
                int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
                x_fp4[base + 0] = make_uint2(0u, 0u);
                x_fp4[base + 1] = make_uint2(0u, 0u);
                x_fp4[base + 2] = make_uint2(0u, 0u);
                x_fp4[base + 3] = make_uint2(0u, 0u);
                x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
            }
        }
        return;
    }

    int tap_slot = (a.tap_or_flags == -1) ? -1 : (int)(int16_t)(a.tap_or_flags & 0xFFFF);
    bool bf16_in = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_TAP_POSTNORM_BF16_IN) != 0);
    bool bf16_h = (a.tap_or_flags != -1) && ((a.tap_or_flags & GL_ELEM_FLAG_BF16_H) != 0);
    bool do_tap = (tap_slot >= 0) && (a.taps_bf16 != nullptr) && (tap_slot < a.n_taps);
    uint2* tap_u2 = do_tap ? (uint2*)(a.taps_bf16 + ((int64_t)m_row * a.n_taps + tap_slot) * a.dim) : nullptr;

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    __shared__ float s_wmax[16];
    __shared__ uint32_t s_bf2[128][33];

    const float4* y4 = (const float4*)(a.sub_in + (int64_t)m_row * a.dim);
    const uint2* y4_bf = (const uint2*)(((const bf16_t*)a.sub_in) + (int64_t)m_row * a.dim);
    float4* h4 = (float4*)(a.h + (int64_t)m_row * a.dim);
    uint2* h2_bf = (uint2*)(((bf16_t*)a.h) + (int64_t)m_row * a.dim);
    const float4* pw4 = (const float4*)a.post_norm_w;
    const float4* nw4 = (const float4*)a.pre_norm_w;
    int n4 = a.dim >> 2;

    float amax0 = 0.f;
    if (bf16_h) {
        int n8 = a.dim >> 3;
        const uint4* y_u4_bf = (const uint4*)y4_bf;
        uint4* h_u4 = (uint4*)h2_bf;
        uint4* tap_u4 = (uint4*)tap_u2;
        uint4 ry_u4[4];
        uint4 rh_u4[4];
        float ss_y = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i8 = tid + k * bdim;
            if (i8 < n8) {
                uint4 yu;
                float yv[8];
                if (bf16_in) {
                    yu = __ldg(y_u4_bf + i8);
                    gl_unpack_bf16x8(yu, yv);
                } else {
                    float4 ya = __ldg(y4 + 2 * i8);
                    float4 yb = __ldg(y4 + 2 * i8 + 1);
                    yv[0] = ya.x; yv[1] = ya.y; yv[2] = ya.z; yv[3] = ya.w;
                    yv[4] = yb.x; yv[5] = yb.y; yv[6] = yb.z; yv[7] = yb.w;
                    yu = gl_pack_bf16x8(yv);
                }
                ry_u4[k] = yu;
                rh_u4[k] = __ldg(h_u4 + i8);
#pragma unroll
                for (int j = 0; j < 8; ++j) ss_y += yv[j] * yv[j];
            } else {
                ry_u4[k] = make_uint4(0u, 0u, 0u, 0u);
                rh_u4[k] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        ss_y = lf_warp_sum(ss_y);
        if (lane == 0) sm0[wid] = ss_y;
        __syncthreads();
        float tot_y = 0.f;
        for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
        float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

        float ss_h = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i8 = tid + k * bdim;
            if (i8 < n8) {
                float yv[8], hv[8];
                gl_unpack_bf16x8(ry_u4[k], yv);
                gl_unpack_bf16x8(rh_u4[k], hv);
                float4 pw0 = __ldg(pw4 + 2 * i8);
                float4 pw1 = __ldg(pw4 + 2 * i8 + 1);
                hv[0] = fmaf(yv[0] * sc_y, pw0.x, hv[0]);
                hv[1] = fmaf(yv[1] * sc_y, pw0.y, hv[1]);
                hv[2] = fmaf(yv[2] * sc_y, pw0.z, hv[2]);
                hv[3] = fmaf(yv[3] * sc_y, pw0.w, hv[3]);
                hv[4] = fmaf(yv[4] * sc_y, pw1.x, hv[4]);
                hv[5] = fmaf(yv[5] * sc_y, pw1.y, hv[5]);
                hv[6] = fmaf(yv[6] * sc_y, pw1.z, hv[6]);
                hv[7] = fmaf(yv[7] * sc_y, pw1.w, hv[7]);
                uint4 hu = gl_pack_bf16x8(hv);
                h_u4[i8] = hu;
                if (tap_u4) tap_u4[i8] = hu;
                rh_u4[k] = hu;
                gl_unpack_bf16x8(hu, hv);
#pragma unroll
                for (int j = 0; j < 8; ++j) ss_h += hv[j] * hv[j];
            }
        }
        ss_h = lf_warp_sum(ss_h);
        if (lane == 0) sm1[wid] = ss_h;
        __syncthreads();
        float tot_h = 0.f;
        for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
        float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i8 = tid + k * bdim;
            if (i8 < n8) {
                float hv[8];
                gl_unpack_bf16x8(rh_u4[k], hv);
                float4 nw0 = __ldg(nw4 + 2 * i8);
                float4 nw1 = __ldg(nw4 + 2 * i8 + 1);
                uint32_t p01 = gl_pack_bf16x2(hv[0] * sc_h * nw0.x, hv[1] * sc_h * nw0.y);
                uint32_t p23 = gl_pack_bf16x2(hv[2] * sc_h * nw0.z, hv[3] * sc_h * nw0.w);
                uint32_t p45 = gl_pack_bf16x2(hv[4] * sc_h * nw1.x, hv[5] * sc_h * nw1.y);
                uint32_t p67 = gl_pack_bf16x2(hv[6] * sc_h * nw1.z, hv[7] * sc_h * nw1.w);
                int ks = i8 >> 3;
                int q4 = (i8 & 7) * 4;
                s_bf2[ks][q4 + 0] = p01;
                s_bf2[ks][q4 + 1] = p23;
                s_bf2[ks][q4 + 2] = p45;
                s_bf2[ks][q4 + 3] = p67;
                amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p45)), fabsf(gl_bf2_hi(p45))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p67)), fabsf(gl_bf2_hi(p67))));
            }
        }
    } else {
        float ss_y = 0.f;
        for (int i4 = tid; i4 < n4; i4 += bdim) {
            float4 yv = bf16_in
                ? make_float4(gl_bf2_lo(y4_bf[i4].x), gl_bf2_hi(y4_bf[i4].x), gl_bf2_lo(y4_bf[i4].y), gl_bf2_hi(y4_bf[i4].y))
                : __ldg(y4 + i4);
            ss_y += yv.x * yv.x + yv.y * yv.y + yv.z * yv.z + yv.w * yv.w;
        }
        ss_y = lf_warp_sum(ss_y);
        if (lane == 0) sm0[wid] = ss_y;
        __syncthreads();
        float tot_y = 0.f;
        for (int w = 0; w < n_warps; ++w) tot_y += sm0[w];
        float sc_y = rsqrtf(tot_y / (float)a.dim + a.post_eps);

        float ss_h = 0.f;
        for (int i4 = tid; i4 < n4; i4 += bdim) {
            float4 yv = bf16_in
                ? make_float4(gl_bf2_lo(y4_bf[i4].x), gl_bf2_hi(y4_bf[i4].x), gl_bf2_lo(y4_bf[i4].y), gl_bf2_hi(y4_bf[i4].y))
                : __ldg(y4 + i4);
            float4 pw = __ldg(pw4 + i4);
            float4 hv = __ldg(h4 + i4);
            hv.x = fmaf(yv.x * sc_y, pw.x, hv.x);
            hv.y = fmaf(yv.y * sc_y, pw.y, hv.y);
            hv.z = fmaf(yv.z * sc_y, pw.z, hv.z);
            hv.w = fmaf(yv.w * sc_y, pw.w, hv.w);
            h4[i4] = hv;
            if (tap_u2) tap_u2[i4] = make_uint2(gl_pack_bf16x2(hv.x, hv.y), gl_pack_bf16x2(hv.z, hv.w));
            ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
        ss_h = lf_warp_sum(ss_h);
        if (lane == 0) sm1[wid] = ss_h;
        __syncthreads();
        float tot_h = 0.f;
        for (int w = 0; w < n_warps; ++w) tot_h += sm1[w];
        float sc_h = rsqrtf(tot_h / (float)a.dim + a.pre_eps);

        for (int i4 = tid; i4 < n4; i4 += bdim) {
            float4 hv = __ldg(h4 + i4);
            float4 nw = __ldg(nw4 + i4);
            uint32_t p01 = gl_pack_bf16x2(hv.x * sc_h * nw.x, hv.y * sc_h * nw.y);
            uint32_t p23 = gl_pack_bf16x2(hv.z * sc_h * nw.z, hv.w * sc_h * nw.w);
            int ks = i4 >> 4;
            int q2 = (i4 & 15) * 2;
            s_bf2[ks][q2 + 0] = p01;
            s_bf2[ks][q2 + 1] = p23;
            amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p01)), fabsf(gl_bf2_hi(p01))));
            amax0 = fmaxf(amax0, fmaxf(fabsf(gl_bf2_lo(p23)), fabsf(gl_bf2_hi(p23))));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
    if (lane == 0) s_wmax[wid] = amax0;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 0.f;
    }
    __syncthreads();
    float outer0 = s_wmax[0];
    float inv_o0 = (outer0 > 0.f) ? (1.f / outer0) : 0.f;
    if (tid == 0) x_outer[2 * m_row + 0] = outer0;

    auto e2m1_f32 = [](uint32_t nib) -> float {
        uint32_t mag = nib & 7u;
        float v = (mag < 4u) ? (0.5f * (float)mag) : ((mag < 6u) ? (float)(mag - 2u) : ((mag == 6u) ? 4.0f : 6.0f));
        return (nib & 8u) ? -v : v;
    };

    float amax1 = 0.f;
    if (tid < n_b64) {
        uint32_t bf2[32];
#pragma unroll
        for (int w = 0; w < 32; ++w) bf2[w] = s_bf2[tid][w];
        uint2 q0_sub[4];
        uint8_t sc0_sub[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float fv[16];
            float bmax = 0.f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t w = bf2[sub * 8 + p];
                float v0 = gl_bf2_lo(w) * inv_o0;
                float v1 = gl_bf2_hi(w) * inv_o0;
                fv[p * 2 + 0] = v0;
                fv[p * 2 + 1] = v1;
                bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
            }
            float deq_sc = 0.f;
            uint2 qp = make_uint2(0u, 0u);
            uint8_t sb = 0u;
            if (bmax > 0.f) {
                float sc_f = fminf(bmax * (1.f / 6.f), 448.f);
                uint16_t e4m3_p;
                asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3_p) : "f"(0.f), "f"(sc_f));
                sb = (uint8_t)(e4m3_p & 0x7Fu);
                if (sb == 0x7Fu) sb = 0x7Eu;
                uint16_t cp = (uint16_t)sb;
                uint32_t h2;
                asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(cp));
                float s_val = __half2float(__ushort_as_half((uint16_t)(h2 & 0xFFFFu)));
                float inv_s = (s_val > 0.f) ? __frcp_rn(s_val) : 0.f;
                qp = make_uint2(
                    gl_e2m1x8_pack_sm120(fv + 0, inv_s),
                    gl_e2m1x8_pack_sm120(fv + 8, inv_s)
                );
                deq_sc = s_val * outer0;
            }
            q0_sub[sub] = qp;
            sc0_sub[sub] = sb;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t w = bf2[sub * 8 + p];
                uint32_t pk = (p < 4) ? qp.x : qp.y;
                int sh0 = (p & 3) * 8;
                float r0 = gl_bf2_lo(w) - e2m1_f32((pk >> sh0) & 0xFu) * deq_sc;
                float r1 = gl_bf2_hi(w) - e2m1_f32((pk >> (sh0 + 4)) & 0xFu) * deq_sc;
                uint32_t rw = gl_pack_bf16x2(r0, r1);
                s_bf2[tid][sub * 8 + p] = rw;
                amax1 = fmaxf(amax1, fmaxf(fabsf(gl_bf2_lo(rw)), fabsf(gl_bf2_hi(rw))));
            }
        }
        int64_t base0 = ((int64_t)mb * n_b64 + tid) * 32 + (mr8_0 << 2);
        x_fp4[base0 + 0] = make_uint2(q0_sub[0].x, q0_sub[2].x);
        x_fp4[base0 + 1] = make_uint2(q0_sub[0].y, q0_sub[2].y);
        x_fp4[base0 + 2] = make_uint2(q0_sub[1].x, q0_sub[3].x);
        x_fp4[base0 + 3] = make_uint2(q0_sub[1].y, q0_sub[3].y);
        x_sf[((int64_t)mb * n_b64 + tid) * 8 + mr8_0] =
            (uint32_t)sc0_sub[0] | ((uint32_t)sc0_sub[1] << 8) | ((uint32_t)sc0_sub[2] << 16) | ((uint32_t)sc0_sub[3] << 24);
    }
    __syncthreads();
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, off));
    if (lane == 0) s_wmax[wid] = amax1;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 0.f;
    }
    __syncthreads();
    float outer1 = s_wmax[0];
    float inv_o1 = (outer1 > 0.f) ? (1.f / outer1) : 0.f;
    if (tid == 0) x_outer[2 * m_row + 1] = outer1;
    if (tid < n_b64) {
        uint32_t rbf2[32];
#pragma unroll
        for (int w = 0; w < 32; ++w) rbf2[w] = s_bf2[tid][w];
        gl_quant64_bf16reg_to_nvfp4_sm120(rbf2, inv_o1, mb, mr8_1, tid, n_b64, x_fp4, x_sf);
    }
#endif
}

// 7a. Stage 1 of `logit_scale` + `softcap * tanhf(x / softcap)` + deterministic lowest-ID tie-breaking argmax.
// - Standard mode (`apply_in_place` in `0 | 1`): `grid = [num_parts, M, 1], block = [256, 1, 1]`.
// - Scale+softcap-only mode (`apply_in_place == 2`): `grid = [ceil(M * vocab / 1024), 1, 1], block = [256, 1, 1]`,
//   applies `logit_scale` + `softcap` in-place across `logits[0 .. M * vocab]` without touching `part_vals`/`out_ids`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_logit_softcap_argmax(const __grid_constant__ GlimmerHeadArgs a) {
    lf_pdl_wait();
    if (a.apply_in_place == 2) {
        int64_t total = (int64_t)a.m * (int64_t)a.vocab;
        int64_t base = ((int64_t)blockIdx.x * 256 + (int)threadIdx.x) * 4;
        if (base >= total || a.m <= 0 || a.vocab <= 0) { lf_pdl_launch(); return; }
        float inv_cap = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
        if (base + 4 <= total && ((((uintptr_t)(a.logits + base)) & 15u) == 0u)) {
            float4 v4 = ((const float4*)(a.logits + base))[0];
            v4.x *= a.logit_scale;
            v4.y *= a.logit_scale;
            v4.z *= a.logit_scale;
            v4.w *= a.logit_scale;
            if (a.softcap > 0.f) {
                v4.x = a.softcap * tanhf(v4.x * inv_cap);
                v4.y = a.softcap * tanhf(v4.y * inv_cap);
                v4.z = a.softcap * tanhf(v4.z * inv_cap);
                v4.w = a.softcap * tanhf(v4.w * inv_cap);
            }
            ((float4*)(a.logits + base))[0] = v4;
        } else {
            int64_t hi = (base + 4 < total) ? (base + 4) : total;
            for (int64_t i = base; i < hi; ++i) {
                float v = a.logits[i] * a.logit_scale;
                if (a.softcap > 0.f) v = a.softcap * tanhf(v * inv_cap);
                a.logits[i] = v;
            }
        }
        lf_pdl_launch();
        return;
    }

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

// 7c. Wide Stage 2 deterministic lowest-ID tie-breaking argmax reduction for fused per-CTA `NVFP4` `w_output`
// (`num_parts = ceil(vocab / 128) <= 4096+` -> `out_ids[m]`, `grid = [m, 1, 1], block = [256, 1, 1]`).
extern "C" __global__ __launch_bounds__(256, 4) void gl_argmax_stage2(const __grid_constant__ GlimmerHeadArgs a) {
    lf_pdl_wait();
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];

    int row = (int)blockIdx.x;
    if (row >= a.m || a.num_parts <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* pv = a.part_vals + (int64_t)row * a.num_parts;
    const uint32_t* pi = a.part_idxs + (int64_t)row * a.num_parts;

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    for (int p = tid; p < a.num_parts; p += 256) {
        float v = pv[p];
        uint32_t idx = pi[p];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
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
            a.out_ids[row] = idx;
        }
    }
    lf_pdl_launch();
}

// ============================================================================
// Glimmer 1.5 Non-Causal Block-16 DFlash-2 Drafter Kernels (`gl_df2_*`)
// ============================================================================

// D1. Initialize `[M, dim]` block (`row 0 = raw embed_w[frame[1]]`, `rows 1..M-1 = embed_w[mask_id]`) -> `h[M, dim]`,
// and fuse `blk.0.attn_norm` (`norm_w`, `eps`) -> `out_bf16` + `Q8_1_16 (out_q8, out_ds)`.
// p0 = frame (const u32*: frame[0]=pos0, frame[1]=anchor), p1 = embed_w (const bf16_t*), p2 = h (float*),
// p3 = norm_w (const float*), p4 = out_bf16 (bf16_t*), p5 = out_q8 (int8_t*), p6 = out_ds (float2*).
// i0 = M, i1 = dim, i2 = mask_id; f0 = eps. `grid = [M, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_init_block(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm[8];
    __shared__ __align__(16) bf16_t s_row[8192];
    int row = (int)blockIdx.x;
    int m = a.i0;
    int dim = a.i1;
    if (row >= m || dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint32_t* frame = (const uint32_t*)a.p0;
    const bf16_t* embed_w = (const bf16_t*)a.p1;
    float* hrow = ((float*)a.p2) + (int64_t)row * dim;
    const float* norm_w = (const float*)a.p3;
    const bf16_t* erow;
    if (row == 0) {
        uint32_t tok = frame[1];
        erow = embed_w + (int64_t)tok * dim;
    } else {
        erow = (const bf16_t*)a.p7;
    }

    float sc;
    if (dim <= 8192 && (dim & 7) == 0) {
        int n8 = dim >> 3;
        const uint4* erow8 = (const uint4*)erow;
        int base = tid;
        uint4 u0 = (base < n8) ? __ldg(erow8 + base) : make_uint4(0u, 0u, 0u, 0u);
        int i1 = base + 256;
        uint4 u1 = (i1 < n8) ? __ldg(erow8 + i1) : make_uint4(0u, 0u, 0u, 0u);
        int i2 = base + 512;
        uint4 u2 = (i2 < n8) ? __ldg(erow8 + i2) : make_uint4(0u, 0u, 0u, 0u);
        int i3 = base + 768;
        uint4 u3 = (i3 < n8) ? __ldg(erow8 + i3) : make_uint4(0u, 0u, 0u, 0u);
        if (base < n8) ((uint4*)s_row)[base] = u0;
        if (i1 < n8) ((uint4*)s_row)[i1] = u1;
        if (i2 < n8) ((uint4*)s_row)[i2] = u2;
        if (i3 < n8) ((uint4*)s_row)[i3] = u3;
        __syncthreads();
        float ss = 0.f;
        for (int i = tid; i < dim; i += 256) {
            float v = lf_bf(s_row[i]);
            hrow[i] = v;
            ss += v * v;
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sc = rsqrtf(tot / (float)dim + a.f0);
    } else {
        float ss = 0.f;
        for (int i = tid; i < dim; i += 256) {
            float v = lf_bf(erow[i]);
            hrow[i] = v;
            ss += v * v;
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sc = rsqrtf(tot / (float)dim + a.f0);
    }

    int n_b32 = dim >> 5;
    int64_t r_elem = (int64_t)row * dim;
    int64_t r_ds = (int64_t)row * (dim >> 4);
    bf16_t* out_bf16 = (bf16_t*)a.p4;
    int8_t* out_q8 = (int8_t*)a.p5;
    float2* out_ds = (float2*)a.p6;
    for (int b32 = wid; b32 < n_b32; b32 += 8) {
        int col = b32 * 32 + lane;
        float v = hrow[col] * sc * __ldg(norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
    }
    lf_pdl_launch();
}

// D2. F32 RMSNorm (`in_f32 [M, dim]`, `norm_w [dim]`, `eps`) -> `out_bf16` + `Q8_1_16 (out_q8, out_ds)`.
// p0 = in_f32, p1 = norm_w, p2 = out_bf16, p3 = out_q8, p4 = out_ds; i0 = M, i1 = dim; f0 = eps.
// `grid = [M, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_rmsnorm_q8(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm[8];
    int row = (int)blockIdx.x;
    int m = a.i0;
    int dim = a.i1;
    if (row >= m || dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const float* xrow = ((const float*)a.p0) + (int64_t)row * dim;
    const float* norm_w = (const float*)a.p1;

    float ss = 0.f;
    for (int i = tid; i < dim; i += 256) {
        float v = xrow[i];
        ss += v * v;
    }
    ss = lf_warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) / (float)dim + a.f0);

    int n_b32 = dim >> 5;
    int64_t r_elem = (int64_t)row * dim;
    int64_t r_ds = (int64_t)row * (dim >> 4);
    bf16_t* out_bf16 = (bf16_t*)a.p2;
    int8_t* out_q8 = (int8_t*)a.p3;
    float2* out_ds = (float2*)a.p4;
    for (int b32 = wid; b32 < n_b32; b32 += 8) {
        int col = b32 * 32 + lane;
        float v = xrow[col] * sc * __ldg(norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
    }
    lf_pdl_launch();
}

// D3. Two-tap grouped (`group_size = 16`) causal dynamic convolution inside the `0..M-1` block:
// - `side == 0`: `grid = [ceil(dim / 256), M, 1], block = [256, 1, 1]` (or `[M, 1, 1]` when `gridDim.y == 1`);
//   reads BF16 `x_in` (`p0`), `dyn_f32 [M, 4 * ng]` (`p1`), F32 `base [2, 2, dim]` (`p2`),
//   and writes `out_bf16` (`p5`) + `Q8_1_16 (out_q8=p6, out_ds=p7)` with ZERO barriers!
// - `side == 1`: `grid = [M, 1, 1], block = [256 or 512, 1, 1]`; reads F32 `x_in` (`p0`), `dyn_f32` (`p1`),
//   F32 `base` (`p2`), adds into F32 residual `h [M, dim]` (`p3`), and fuses `RMSNorm(h, next_norm_w=p4, eps=f0)`!
extern "C" __global__ __launch_bounds__(512, 2) void gl_df2_dyn_conv2_q8(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm[16];
    int side = a.i2 & 1;
    bool x_is_bf16 = (a.i2 & 2) != 0;
    int m = a.i0;
    int dim = a.i1;
    int gsz = a.i3;
    int row = (side == 0 && gridDim.y > 1) ? (int)blockIdx.y : (int)blockIdx.x;
    if (row >= m || dim <= 0 || gsz <= 0) { lf_pdl_launch(); return; }
    int block_w = (a.i4 > 0) ? a.i4 : m;
    int wi = row % block_w;

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = bdim >> 5;
    int ng = dim / gsz;
    int dyn_stride = 4 * ng;
    const float* dyn_r = ((const float*)a.p1) + (int64_t)row * dyn_stride + side * 2 * ng;
    const float* base_s = ((const float*)a.p2) + (int64_t)side * 2 * dim;
    bf16_t* out_bf16 = (bf16_t*)a.p5;
    int8_t* out_q8 = (int8_t*)a.p6;
    float2* out_ds = (float2*)a.p7;
    int n_b32 = dim >> 5;
    int64_t r_elem = (int64_t)row * dim;
    int64_t r_ds = (int64_t)row * (dim >> 4);

    if (side == 0) {
        const bf16_t* x_bf = (const bf16_t*)a.p0;
        if (gridDim.y > 1) {
            int b32 = (int)blockIdx.x * n_warps + wid;
            if (b32 < n_b32) {
                int col = b32 * 32 + lane;
                int grp = col / gsz;
                float c0 = __ldg(base_s + col) + __ldg(dyn_r + grp);
                float y = lf_bf(__ldg(x_bf + (int64_t)row * dim + col)) * c0;
                if (wi > 0) {
                    float c1 = __ldg(base_s + dim + col) + __ldg(dyn_r + ng + grp);
                    y = fmaf(lf_bf(__ldg(x_bf + (int64_t)(row - 1) * dim + col)), c1, y);
                }
                gl_warp_store_bf16_q8(y, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
            }
        } else {
            for (int b32 = wid; b32 < n_b32; b32 += n_warps) {
                int col = b32 * 32 + lane;
                int grp = col / gsz;
                float c0 = base_s[col] + dyn_r[grp];
                float y = lf_bf(x_bf[(int64_t)row * dim + col]) * c0;
                if (wi > 0) {
                    float c1 = base_s[dim + col] + dyn_r[ng + grp];
                    y = fmaf(lf_bf(x_bf[(int64_t)(row - 1) * dim + col]), c1, y);
                }
                gl_warp_store_bf16_q8(y, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
            }
        }
    } else if (bdim == 256 && dim <= 4096 && (dim & 31) == 0 && !x_is_bf16) {
        const float* x_f = (const float*)a.p0;
        float* hrow = ((float*)a.p3) + (int64_t)row * dim;
        const float* next_norm_w = (const float*)a.p4;
        float rh[16];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int col = tid + k * 256;
            if (col < dim) {
                int grp = (gsz == 16) ? (col >> 4) : (col / gsz);
                float c0 = __ldg(base_s + col) + __ldg(dyn_r + grp);
                float y = __ldg(x_f + (int64_t)row * dim + col) * c0;
                if (wi > 0) {
                    float c1 = __ldg(base_s + dim + col) + __ldg(dyn_r + ng + grp);
                    y = fmaf(__ldg(x_f + (int64_t)(row - 1) * dim + col), c1, y);
                }
                float hv = __ldg(hrow + col) + y;
                rh[k] = hv;
                hrow[col] = hv;
                ss += hv * hv;
            } else {
                rh[k] = 0.f;
            }
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += sm[w];
        float sc = rsqrtf(tot / (float)dim + a.f0);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int b32 = wid + k * 8;
            if (b32 < n_b32) {
                int col = b32 * 32 + lane;
                float v = rh[k] * sc * __ldg(next_norm_w + col);
                gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
            }
        }
    } else if (bdim == 512 && dim <= 8192 && (dim & 31) == 0) {
        const float* x_f = (const float*)a.p0;
        const bf16_t* x_bf = (const bf16_t*)a.p0;
        float* hrow = ((float*)a.p3) + (int64_t)row * dim;
        const float* next_norm_w = (const float*)a.p4;
        float rh[16];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int col = tid + k * 512;
            if (col < dim) {
                int grp = (gsz == 16) ? (col >> 4) : (col / gsz);
                float c0 = __ldg(base_s + col) + __ldg(dyn_r + grp);
                float xv0 = x_is_bf16 ? lf_bf(__ldg(x_bf + (int64_t)row * dim + col)) : __ldg(x_f + (int64_t)row * dim + col);
                float y = xv0 * c0;
                if (wi > 0) {
                    float c1 = __ldg(base_s + dim + col) + __ldg(dyn_r + ng + grp);
                    float xv1 = x_is_bf16 ? lf_bf(__ldg(x_bf + (int64_t)(row - 1) * dim + col)) : __ldg(x_f + (int64_t)(row - 1) * dim + col);
                    y = fmaf(xv1, c1, y);
                }
                float hv = __ldg(hrow + col) + y;
                rh[k] = hv;
                hrow[col] = hv;
                ss += hv * hv;
            } else {
                rh[k] = 0.f;
            }
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 16; ++w) tot += sm[w];
        float sc = rsqrtf(tot / (float)dim + a.f0);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            int b32 = wid + k * 16;
            if (b32 < n_b32) {
                int col = b32 * 32 + lane;
                float v = rh[k] * sc * __ldg(next_norm_w + col);
                gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
            }
        }
    } else {
        const float* x_f = (const float*)a.p0;
        const bf16_t* x_bf = (const bf16_t*)a.p0;
        float* hrow = ((float*)a.p3) + (int64_t)row * dim;
        const float* next_norm_w = (const float*)a.p4;
        float ss = 0.f;
        for (int col = tid; col < dim; col += bdim) {
            int grp = (gsz == 16) ? (col >> 4) : (col / gsz);
            float c0 = base_s[col] + dyn_r[grp];
            float xv0 = x_is_bf16 ? lf_bf(x_bf[(int64_t)row * dim + col]) : x_f[(int64_t)row * dim + col];
            float y = xv0 * c0;
            if (wi > 0) {
                float c1 = base_s[dim + col] + dyn_r[ng + grp];
                float xv1 = x_is_bf16 ? lf_bf(x_bf[(int64_t)(row - 1) * dim + col]) : x_f[(int64_t)(row - 1) * dim + col];
                y = fmaf(xv1, c1, y);
            }
            float hv = hrow[col] + y;
            hrow[col] = hv;
            ss += hv * hv;
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = 0.f;
        for (int w = 0; w < n_warps; ++w) tot += sm[w];
        float sc = rsqrtf(tot / (float)dim + a.f0);
        for (int b32 = wid; b32 < n_b32; b32 += n_warps) {
            int col = b32 * 32 + lane;
            float v = hrow[col] * sc * __ldg(next_norm_w + col);
            gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
        }
    }
    lf_pdl_launch();
}

#if LF_ARCH >= 1200
LF_DEV uint2 gl_df2_conv2_quad_bf2(
    const bf16_t* x_cur,
    const bf16_t* x_prev,
    const float* base_s,
    const float* dyn_r,
    int dim,
    int ng,
    int gsz,
    int c,
    float d0_g,
    float d1_g
) {
    uint2 x0_u2 = __ldg((const uint2*)(x_cur + c));
    float4 b0_4 = __ldg((const float4*)(base_s + c));
    float c0_0 = b0_4.x + ((gsz == 16) ? d0_g : __ldg(dyn_r + (c + 0) / gsz));
    float c0_1 = b0_4.y + ((gsz == 16) ? d0_g : __ldg(dyn_r + (c + 1) / gsz));
    float c0_2 = b0_4.z + ((gsz == 16) ? d0_g : __ldg(dyn_r + (c + 2) / gsz));
    float c0_3 = b0_4.w + ((gsz == 16) ? d0_g : __ldg(dyn_r + (c + 3) / gsz));
    float y0 = gl_bf2_lo(x0_u2.x) * c0_0;
    float y1 = gl_bf2_hi(x0_u2.x) * c0_1;
    float y2 = gl_bf2_lo(x0_u2.y) * c0_2;
    float y3 = gl_bf2_hi(x0_u2.y) * c0_3;
    if (x_prev) {
        uint2 x1_u2 = __ldg((const uint2*)(x_prev + c));
        float4 b1_4 = __ldg((const float4*)(base_s + dim + c));
        float c1_0 = b1_4.x + ((gsz == 16) ? d1_g : __ldg(dyn_r + ng + (c + 0) / gsz));
        float c1_1 = b1_4.y + ((gsz == 16) ? d1_g : __ldg(dyn_r + ng + (c + 1) / gsz));
        float c1_2 = b1_4.z + ((gsz == 16) ? d1_g : __ldg(dyn_r + ng + (c + 2) / gsz));
        float c1_3 = b1_4.w + ((gsz == 16) ? d1_g : __ldg(dyn_r + ng + (c + 3) / gsz));
        y0 = fmaf(gl_bf2_lo(x1_u2.x), c1_0, y0);
        y1 = fmaf(gl_bf2_hi(x1_u2.x), c1_1, y1);
        y2 = fmaf(gl_bf2_lo(x1_u2.y), c1_2, y2);
        y3 = fmaf(gl_bf2_hi(x1_u2.y), c1_3, y3);
    }
    return make_uint2(gl_pack_bf16x2(y0, y1), gl_pack_bf16x2(y2, y3));
}
#endif

// D3b. Fused side-0 2-tap grouped (`group_size = 16`) causal dynamic convolution + BF16-rounded `NVFP4`
// activation quantizer (`grid = [m_pad8, 1, 1], block = [<=320, 1, 1]`):
// p0 = x_bf16 [m, dim], p1 = dyn_f32 [m, 4 * ng], p2 = base [2, 2, dim], p5 = opt_out_bf16 (or 0),
// p6 = x_fp4, p7 = x_sf (+ x_outer at p7 + m_pad8 * (dim / 16)); i0 = m, i1 = dim, i2 = side (0), i3 = gsz.
extern "C" __global__ __launch_bounds__(320, 1) void gl_df2_dyn_conv2_nvfp4_sm120(const __grid_constant__ GlimmerDf2Args a) {
#if LF_ARCH < 1200
    (void)a;
#else
    int m = a.i0;
    int dim = a.i1;
    int side = a.i2;
    int gsz = a.i3;
    int m_pad8 = (m + 7) & ~7;
    int m_row = (int)blockIdx.x;
    if (m_row >= m_pad8 || dim <= 0 || gsz <= 0 || (dim & 63) != 0) return;

    int mb = m_row >> 3;
    int mr8 = m_row & 7;
    int n_b64 = dim >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.p6;
    uint32_t* x_sf = (uint32_t*)a.p7;
    float* x_outer = (float*)((uint8_t*)a.p7 + (int64_t)m_pad8 * (dim >> 4));

    if (m_row >= m) {
        if (tid == 0) x_outer[m_row] = 0.f;
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(0u, 0u);
            x_fp4[base + 1] = make_uint2(0u, 0u);
            x_fp4[base + 2] = make_uint2(0u, 0u);
            x_fp4[base + 3] = make_uint2(0u, 0u);
            x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0u;
        }
        return;
    }

    int ng = dim / gsz;
    int dyn_stride = 4 * ng;
    int block_w = (a.i4 > 0) ? a.i4 : m;
    const bf16_t* x_cur = ((const bf16_t*)a.p0) + (int64_t)m_row * dim;
    const bf16_t* x_prev = ((m_row % block_w) > 0) ? (x_cur - dim) : nullptr;
    const float* dyn_r = ((const float*)a.p1) + (int64_t)m_row * dyn_stride + side * 2 * ng;
    const float* base_s = ((const float*)a.p2) + (int64_t)side * 2 * dim;
    uint32_t* out_bf2 = a.p5 ? (uint32_t*)(((bf16_t*)a.p5) + (int64_t)m_row * dim) : nullptr;
    __shared__ float s_wmax[16];

    if (n_b64 <= bdim) {
        uint32_t bf2[32];
        float amax = 0.f;
        if (tid < n_b64) {
            int col0 = tid * 64;
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int c_sub = col0 + sub * 16;
                float d0_g = (gsz == 16) ? __ldg(dyn_r + tid * 4 + sub) : 0.f;
                float d1_g = (gsz == 16 && x_prev) ? __ldg(dyn_r + ng + tid * 4 + sub) : 0.f;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int c = c_sub + q * 4;
                    uint2 p = gl_df2_conv2_quad_bf2(x_cur, x_prev, base_s, dyn_r, dim, ng, gsz, c, d0_g, d1_g);
                    bf2[sub * 8 + q * 2 + 0] = p.x;
                    bf2[sub * 8 + q * 2 + 1] = p.y;
                    if (out_bf2) {
                        out_bf2[(c >> 1) + 0] = p.x;
                        out_bf2[(c >> 1) + 1] = p.y;
                    }
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p.x)), fabsf(gl_bf2_hi(p.x))));
                    amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p.y)), fabsf(gl_bf2_hi(p.y))));
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
        __syncthreads();
        if (tid < 16) {
            float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
            if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
        }
        __syncthreads();
        float outer = s_wmax[0];
        float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
        if (tid == 0) x_outer[m_row] = outer;
        if (tid < n_b64) {
            gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, tid, n_b64, x_fp4, x_sf);
        }
        return;
    }

    float amax = 0.f;
    for (int col4 = tid * 4; col4 < dim; col4 += bdim * 4) {
        int grp = col4 >> 4;
        float d0_g = (gsz == 16) ? __ldg(dyn_r + grp) : 0.f;
        float d1_g = (gsz == 16 && x_prev) ? __ldg(dyn_r + ng + grp) : 0.f;
        uint2 p = gl_df2_conv2_quad_bf2(x_cur, x_prev, base_s, dyn_r, dim, ng, gsz, col4, d0_g, d1_g);
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p.x)), fabsf(gl_bf2_hi(p.x))));
        amax = fmaxf(amax, fmaxf(fabsf(gl_bf2_lo(p.y)), fabsf(gl_bf2_hi(p.y))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax;
    __syncthreads();
    if (tid < 16) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffu, v, off));
        if (tid == 0) s_wmax[0] = (v > 0.f) ? (v * (1.f / (448.f * 6.f))) : 1.f;
    }
    __syncthreads();
    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;
    if (tid == 0) x_outer[m_row] = outer;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        uint32_t bf2[32];
        int col0 = ks * 64;
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int c_sub = col0 + sub * 16;
            float d0_g = (gsz == 16) ? __ldg(dyn_r + ks * 4 + sub) : 0.f;
            float d1_g = (gsz == 16 && x_prev) ? __ldg(dyn_r + ng + ks * 4 + sub) : 0.f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int c = c_sub + q * 4;
                uint2 p = gl_df2_conv2_quad_bf2(x_cur, x_prev, base_s, dyn_r, dim, ng, gsz, c, d0_g, d1_g);
                bf2[sub * 8 + q * 2 + 0] = p.x;
                bf2[sub * 8 + q * 2 + 1] = p.y;
                if (out_bf2) {
                    out_bf2[(c >> 1) + 0] = p.x;
                    out_bf2[(c >> 1) + 1] = p.y;
                }
            }
        }
        gl_quant64_bf16reg_to_nvfp4_sm120(bf2, inv_o, mb, mr8, ks, n_b64, x_fp4, x_sf);
    }
#endif
}

// D4. Commit `count` projected context K/V rows (`attn_k_norm` + normal interleaved RoPE at `frame[0] + tok`)
// into FP16 `[win, nkv * 64 u32]` K and V rings.
// p0 = kv_or_k (const float*), p1 = v_in (const float*, 0 when fused `[K | V]`), p2 = k_norm (const float* [128]),
// p3 = k_ring (uint32_t*), p4 = v_ring (uint32_t*), p5 = frame (const uint32_t*: frame[0] = start_pos).
// i0 = count, i1 = nkv, i2 = win, i3 = fused_kv (0|1); f0 = eps, f1 = rope_base.
// `grid = [nkv, count, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_kv_commit(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm_ss[4];
    __shared__ float sm_k[128];

    int kh = (int)blockIdx.x;
    int tok = (int)blockIdx.y;
    int count = a.i0;
    int nkv = a.i1;
    int win = a.i2;
    bool fused = (a.i3 != 0);
    if (kh >= nkv || tok >= count) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kv_dim = nkv * 128;
    const float* k_src = fused
        ? (((const float*)a.p0) + (int64_t)tok * (2 * kv_dim) + kh * 128)
        : (((const float*)a.p0) + ((int64_t)tok * nkv + kh) * 128);
    const float* v_src = fused
        ? (((const float*)a.p0) + (int64_t)tok * (2 * kv_dim) + kv_dim + kh * 128)
        : (((const float*)a.p1) + ((int64_t)tok * nkv + kh) * 128);
    const float* k_norm = (const float*)a.p2;
    uint32_t pos = ((const uint32_t*)a.p5)[0] + (uint32_t)tok;

    float kv = k_src[tid];
    float ss = lf_warp_sum(kv * kv);
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
    sm_k[tid] = kv * sc * __ldg(k_norm + tid);
    __syncthreads();

    int half_d = 64;
    float k_rot;
    if (tid < half_d) {
        float x0 = sm_k[tid];
        float x1 = sm_k[tid + half_d];
        float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
        float ang = (float)pos * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        k_rot = x0 * cs - x1 * sn;
    } else {
        int i = tid - half_d;
        float x0 = sm_k[i];
        float x1 = sm_k[i + half_d];
        float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
        float ang = (float)pos * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        k_rot = x0 * sn + x1 * cs;
    }
    float vv = v_src[tid];

    uint32_t slot = pos % (uint32_t)win;
    int64_t h_off = ((int64_t)slot * nkv + kh) * 64;
    float k_peer = __shfl_xor_sync(0xffffffffu, k_rot, 1);
    float v_peer = __shfl_xor_sync(0xffffffffu, vv, 1);
    if ((lane & 1) == 0) {
        ((uint32_t*)a.p3)[h_off + (tid >> 1)] = gl_pack_half2(k_rot, k_peer);
        ((uint32_t*)a.p4)[h_off + (tid >> 1)] = gl_pack_half2(vv, v_peer);
    }
    lf_pdl_launch();
}

// D5a. Prepare block-M (`M <= 16`) noise Q/K/V (`attn_q_norm`/`attn_k_norm` + normal interleaved RoPE at `frame[0] + row`).
// p0 = qkv_or_q (const float*), p1 = k_in (const float*), p2 = v_in (const float*), p3 = qk_norms (const float* [256]),
// p4 = q_out (float* [M, nh*128]), p5 = k_noise (uint32_t* [M, nkv*64]), p6 = v_noise (uint32_t* [M, nkv*64]),
// p7 = frame (const uint32_t*: frame[0] = ctx_pos).
// i0 = M, i1 = nh, i2 = nkv, i3 = fused_qkv (0|1); f0 = eps, f1 = rope_base.
// `grid = [nh + nkv, M, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_qkv_prep(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm_ss[4];
    __shared__ float sm_v[128];

    int wg = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    bool fused = (a.i3 != 0);
    if (row >= m || wg >= nh + nkv) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_dim = nh * 128;
    int kv_dim = nkv * 128;
    int qkv_stride = q_dim + 2 * kv_dim;
    const float* qk_norms = (const float*)a.p3;
    uint32_t pos = ((const uint32_t*)a.p7)[0] + (uint32_t)row;

    if (wg < nh) {
        int h = wg;
        const float* q_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + h * 128)
            : (((const float*)a.p0) + ((int64_t)row * nh + h) * 128);
        float qv = q_src[tid];
        float ss = lf_warp_sum(qv * qv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
        sm_v[tid] = qv * sc * __ldg(qk_norms + tid);
        __syncthreads();

        int half_d = 64;
        float q_rot;
        if (tid < half_d) {
            float x0 = sm_v[tid];
            float x1 = sm_v[tid + half_d];
            float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            q_rot = x0 * cs - x1 * sn;
        } else {
            int i = tid - half_d;
            float x0 = sm_v[i];
            float x1 = sm_v[i + half_d];
            float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            q_rot = x0 * sn + x1 * cs;
        }
        ((float*)a.p4)[((int64_t)row * nh + h) * 128 + tid] = q_rot;
    } else {
        int kh = wg - nh;
        const float* k_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + q_dim + kh * 128)
            : (((const float*)a.p1) + ((int64_t)row * nkv + kh) * 128);
        const float* v_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + q_dim + kv_dim + kh * 128)
            : (((const float*)a.p2) + ((int64_t)row * nkv + kh) * 128);
        float kv = k_src[tid];
        float ss = lf_warp_sum(kv * kv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
        sm_v[tid] = kv * sc * __ldg(qk_norms + 128 + tid);
        __syncthreads();

        int half_d = 64;
        float k_rot;
        if (tid < half_d) {
            float x0 = sm_v[tid];
            float x1 = sm_v[tid + half_d];
            float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = x0 * cs - x1 * sn;
        } else {
            int i = tid - half_d;
            float x0 = sm_v[i];
            float x1 = sm_v[i + half_d];
            float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = x0 * sn + x1 * cs;
        }
        float vv = v_src[tid];

        int64_t h_off = ((int64_t)row * nkv + kh) * 64;
        float k_peer = __shfl_xor_sync(0xffffffffu, k_rot, 1);
        float v_peer = __shfl_xor_sync(0xffffffffu, vv, 1);
        if ((lane & 1) == 0) {
            ((uint32_t*)a.p5)[h_off + (tid >> 1)] = gl_pack_half2(k_rot, k_peer);
            ((uint32_t*)a.p6)[h_off + (tid >> 1)] = gl_pack_half2(vv, v_peer);
        }
    }
    lf_pdl_launch();
}

// D5b. Non-causal (`causal == 0`) or causal (`causal == 1`) DFlash-2 SWA-2048 Ring + Block-M Attention:
// 4 warps = 4 Q heads sharing 1 KV head (`32Q / 8KV = GQA-4`) for one block row `row ∈ 0..M-1`!
// Every 4-token KV tile is loaded ONCE per 4 Q heads; attends to committed ring keys `[max(0, ctx_pos - win) .. ctx_pos)`
// PLUS all `M` noise keys `0..M-1` when `causal == 0` (or `0..=row` when `causal == 1`), writing `out_bf16` + `Q8_1_16`!
// p0 = q_in (const float*), p1 = k_ring (const uint32_t*), p2 = v_ring (const uint32_t*),
// p3 = k_noise (const uint32_t*), p4 = v_noise (const uint32_t*),
// p5 = out_bf16 (bf16_t*), p6 = out_q8 (int8_t*), p7 = out_ds (float2*), p8 = frame (const uint32_t*: frame[0]=ctx_pos).
// i0 = M, i1 = nh, i2 = nkv, i3 = win, i4 = causal (0 = non-causal Glimmer 1.5, 1 = causal); f0 = kq_scale.
// `grid = [nkv, M, 1], block = [128, 1, 1]` (4 warps x 32 lanes; each lane holds 4 floats = 128 dims!).
extern "C" __global__ __launch_bounds__(128, 4) void gl_df2_attn_prep_noncausal(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ __align__(16) uint2 s_k[4][33];
    __shared__ __align__(16) uint2 s_v[4][33];

    int kh = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    int win = a.i3;
    bool causal = (a.i4 != 0);
    if (kh >= nkv || row >= m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> Q head offset within KV group
    int lane = tid & 31;  // 0..31 -> dims [lane*4 .. lane*4+3]
    int group = nh / nkv; // 4 for Glimmer DFlash-2 (32 / 8)
    uint32_t ctx_pos = ((const uint32_t*)a.p8)[0];
    // Sliding window of `win` (2048) ending at query's logical position `ctx_pos + row` (or `ctx_pos` for non-causal ctx):
    // In DFlash-2 SWA-2048: committed context keys in `[max(0, (ctx_pos + row + 1) - win) .. ctx_pos)` or `[max(0, ctx_pos - win) .. ctx_pos)`.
    // Wait: check `dflash.metal` / `qwen4_dflash2.cu`: `win_start = (ctx_pos > win) ? (ctx_pos - win) : 0`!
    uint32_t win_start = (ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t n_ctx = ctx_pos - win_start;
    uint32_t n_noise = causal ? (uint32_t)(row + 1) : (uint32_t)m;
    uint32_t total_k = n_ctx + n_noise;

    const float* q_base = (const float*)a.p0;
    const uint32_t* k_ring = (const uint32_t*)a.p1;
    const uint32_t* v_ring = (const uint32_t*)a.p2;
    const uint32_t* k_noise = (const uint32_t*)a.p3;
    const uint32_t* v_noise = (const uint32_t*)a.p4;

    // Loop `g_off` in steps of 4 in case `group > 4` (for `32/8`, `group == 4` -> single iteration!).
    for (int g_off = 0; g_off < group; g_off += 4) {
        int h = kh * group + g_off + wid;
        bool h_ok = (g_off + wid < group);
        float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
        if (h_ok) {
            float4 q4 = __ldg((const float4*)(q_base + ((int64_t)row * nh + h) * 128 + lane * 4));
            q0 = q4.x * a.f0;
            q1 = q4.y * a.f0;
            q2 = q4.z * a.f0;
            q3 = q4.w * a.f0;
        }

        float m_max = -INFINITY;
        float l_sum = 0.f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

        for (uint32_t k_idx = 0; k_idx < total_k; k_idx += 4u) {
            uint32_t n_tile = min(4u, total_k - k_idx);
            if ((uint32_t)wid < n_tile) {
                uint32_t ki = k_idx + (uint32_t)wid;
                if (ki < n_ctx) {
                    uint32_t slot = (win_start + ki) % (uint32_t)win;
                    int64_t off = ((int64_t)slot * nkv + kh) * 64;
                    s_k[wid][lane] = __ldg(((const uint2*)(k_ring + off)) + lane);
                    s_v[wid][lane] = __ldg(((const uint2*)(v_ring + off)) + lane);
                } else {
                    uint32_t ni = ki - n_ctx;
                    int64_t off = ((int64_t)ni * nkv + kh) * 64;
                    s_k[wid][lane] = __ldg(((const uint2*)(k_noise + off)) + lane);
                    s_v[wid][lane] = __ldg(((const uint2*)(v_noise + off)) + lane);
                }
            }
            __syncthreads();

            if (h_ok) {
                for (uint32_t t = 0; t < n_tile; ++t) {
                    uint2 ku = s_k[t][lane];
                    float2 k01 = gl_unpack_half2(ku.x);
                    float2 k23 = gl_unpack_half2(ku.y);
                    float score = lf_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                    float m_new = fmaxf(m_max, score);
                    float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
                    float w = expf(score - m_new);
                    uint2 vu = s_v[t][lane];
                    float2 v01 = gl_unpack_half2(vu.x);
                    float2 v23 = gl_unpack_half2(vu.y);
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

        if (h_ok) {
            float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
            float out4[4] = {a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l};
            // Repack `[lane*4 .. lane*4+3]` across 32 lanes into 4 contiguous 32-lane Q8_1_16 blocks!
            // Store via `s_k[wid]` (`32 x 4` floats as `float4`? `s_k` is `uint2` = 8 bytes; use `gl_warp_store_bf16_q8` via `__shfl_sync`!).
            int64_t h_off = ((int64_t)row * nh + h) * 128;
            int64_t ds_off = ((int64_t)row * nh + h) * 8;
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                int dim_idx = b32 * 32 + lane;
                int src_lane = dim_idx >> 2;
                int comp = dim_idx & 3;
                float c0 = __shfl_sync(0xffffffffu, out4[0], src_lane);
                float c1 = __shfl_sync(0xffffffffu, out4[1], src_lane);
                float c2 = __shfl_sync(0xffffffffu, out4[2], src_lane);
                float c3 = __shfl_sync(0xffffffffu, out4[3], src_lane);
                float val = (comp < 2) ? ((comp == 0) ? c0 : c1) : ((comp == 2) ? c2 : c3);
                gl_warp_store_bf16_q8(val, h_off + b32 * 32, ds_off + b32 * 2, (bf16_t*)a.p5, (int8_t*)a.p6, (float2*)a.p7);
            }
        }
    }
    lf_pdl_launch();
}

// D5c. Tensor-Core `HMMA.16816.F16` Split-K GQA-4 DFlash-2 SWA-4096 Ring + Block-M Attention (`M * group <= 128`):
// Packs ALL `M` noise tokens x `group` Q-heads (`<= 128` queries, e.g. `16 x 4 = 64` queries) into ONE CTA
// (`grid = [1, nkv, split_k], block = [256, 1, 1]`), reading the 4,096-token FP16 KV ring ONCE (instead of `16x`!)
// directly into `ldmatrix` + `HMMA.16816.F16` with `split_k`-way SM parallelism!
// p0 = q_in (const float* [M, nh*128]), p1 = k_ring (const uint32_t*), p2 = v_ring (const uint32_t*),
// p3 = k_noise (const uint32_t*), p4 = v_noise (const uint32_t*),
// p5 = part_o (float* [M * split_k * nh * 128]), p6 = part_ml (float2* [M * split_k * nh]),
// p8 = frame (const uint32_t*: frame[0] = ctx_pos).
// i0 = M, i1 = nh, i2 = nkv, i3 = win, i4 = causal (0 = non-causal, 1 = causal), i5 = split_k; f0 = kq_scale.
extern "C" __global__ __launch_bounds__(256, 1) void gl_df2_attn_tc_part(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    struct SharedDf2Kv {
        bf16_t k[32][136];
        bf16_t v[32][136];
    };
    __shared__ __align__(128) SharedDf2Kv sm_kv;
    __shared__ __align__(16) uint32_t s_q_hi[128][32];

    int kh = (int)blockIdx.y;
    int sk = (int)blockIdx.z;
    int m = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    int win = a.i3;
    bool causal = (a.i4 != 0);
    int split_k = a.i5;
    if (kh >= nkv || sk >= split_k || m <= 0) { lf_pdl_launch(); return; }

    int group = nh / nkv;
    int total_q = m * group;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    uint32_t ctx_pos = ((const uint32_t*)a.p8)[0];
    uint32_t win_start = (ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t n_ctx = ctx_pos - win_start;
    uint32_t total_k = n_ctx + (uint32_t)m;
    int n_tiles = (int)((total_k + 31u) >> 5);
    int active_sk = min(split_k, max(1, n_tiles));
    if (sk >= active_sk) { lf_pdl_launch(); return; }

    int t_per = (n_tiles + active_sk - 1) / active_sk;
    int t_lo = sk * t_per;
    int t_hi = min(n_tiles, t_lo + t_per);

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    float* part_o = (float*)a.p5;
    float2* part_ml = (float2*)a.p6;

    if (t_lo >= t_hi) {
        if (t == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = (r == 0) ? q_idx_a : q_idx_b;
                if (qi < total_q) {
                    int tok_i = qi / group;
                    int head_i = kh * group + (qi % group);
                    part_ml[((int64_t)tok_i * split_k + sk) * nh + head_i] = make_float2(-INFINITY, 0.f);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    uint32_t k_lo = (uint32_t)(t_lo * 32);
    uint32_t k_hi = min(total_k - 1u, (uint32_t)(t_hi * 32 - 1));
    int q_row_a = q_idx_a / group;
    int q_row_b = q_idx_b / group;
    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.f0 * LOG2E;

    uint32_t qf_lo[4][4];
    {
        const float* q_base = (const float*)a.p0;
        int q_hd_a = kh * group + (q_idx_a - q_row_a * group);
        int q_hd_b = kh * group + (q_idx_b - q_row_b * group);
        const float* qr_a = (q_idx_a < total_q) ? (q_base + ((int64_t)q_row_a * nh + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (q_base + ((int64_t)q_row_b * nh + q_hd_b) * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            qf_lo[ks][0] = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
            qf_lo[ks][1] = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
            qf_lo[ks][2] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
            qf_lo[ks][3] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
        }
#pragma unroll
        for (int ks = 4; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            int c0 = (ks - 4) * 8 + t;
            s_q_hi[q_idx_a][c0]     = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_b][c0]     = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_a][c0 + 4] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_b][c0 + 4] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
        }
    }

    const uint32_t* k_ring = (const uint32_t*)a.p1;
    const uint32_t* v_ring = (const uint32_t*)a.p2;
    const uint32_t* k_noise = (const uint32_t*)a.p3;
    const uint32_t* v_noise = (const uint32_t*)a.p4;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    for (uint32_t k0 = k_lo; k0 <= k_hi; k0 += 32u) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            uint32_t ki = k0 + (uint32_t)kr;
            if (ki <= k_hi) {
                if (ki < n_ctx) {
                    uint32_t slot = (win_start + ki) % (uint32_t)win;
                    int64_t off = ((int64_t)slot * nkv + kh) * 64;
                    *(uint2*)&sm_kv.k[kr][lane * 4] = __ldg(((const uint2*)(k_ring + off)) + lane);
                    *(uint2*)&sm_kv.v[kr][lane * 4] = __ldg(((const uint2*)(v_ring + off)) + lane);
                } else {
                    uint32_t ni = ki - n_ctx;
                    int64_t off = ((int64_t)ni * nkv + kh) * 64;
                    *(uint2*)&sm_kv.k[kr][lane * 4] = __ldg(((const uint2*)(k_noise + off)) + lane);
                    *(uint2*)&sm_kv.v[kr][lane * 4] = __ldg(((const uint2*)(v_noise + off)) + lane);
                }
            } else {
                *(uint2*)&sm_kv.k[kr][lane * 4] = make_uint2(0u, 0u);
                *(uint2*)&sm_kv.v[kr][lane * 4] = make_uint2(0u, 0u);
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
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k, 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                int c0 = (ks - 4) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k, 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < total_q) && (k0 + 31u <= k_hi) && (!causal || (k0 + 31u < n_ctx));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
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
                        uint32_t ki = k0 + (uint32_t)(8 * nt + 2 * t + (c & 1));
                        int r = c >> 1;
                        int qrow = (r == 0) ? q_row_a : q_row_b;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        bool valid = qok && (ki <= k_hi) && (!causal || ki < n_ctx + (uint32_t)(qrow + 1));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
                    gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                    gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                    gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    gl_ldsm4_vt(b, sm_kv.v, 16 * kk, 16 * dp);
                    gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                    gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (wid * 16 < total_q) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = wid * 16 + r * 8 + g;
            if (qi < total_q) {
                int tok_i = qi / group;
                int head_i = kh * group + (qi % group);
                int64_t pidx = ((int64_t)tok_i * split_k + sk) * nh + head_i;
                if (t == 0) {
                    part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                }
                float2* dst2 = (float2*)(part_o + pidx * 128);
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    dst2[4 * nt + t] = make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                }
            }
        }
    }
    lf_pdl_launch();
}

// D5d. Combine DFlash-2 Split-K partials (`part_o`, `part_ml`) into `out_bf16` (+ optional `Q8_1_16`):
// p0 = part_o (const float*), p1 = part_ml (const float2*),
// p5 = out_bf16 (bf16_t*), p6 = out_q8 (int8_t*), p7 = out_ds (float2*), p8 = frame (const uint32_t*).
// i0 = M, i1 = nh, i3 = win, i5 = split_k.
// `grid = [nh, M, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_attn_reduce(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int win = a.i3;
    int split_k = a.i5;
    if (h >= nh || row >= m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3

    uint32_t ctx_pos = ((const uint32_t*)a.p8)[0];
    uint32_t win_start = (ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t total_k = (ctx_pos - win_start) + (uint32_t)m;
    int n_tiles = (int)((total_k + 31u) >> 5);
    int active_sk = min(split_k, max(1, n_tiles));

    const float* part_o = (const float*)a.p0;
    const float2* part_ml = (const float2*)a.p1;
    float m_tot = -INFINITY;
    for (int sk = 0; sk < active_sk; ++sk) {
        float2 ml = part_ml[((int64_t)row * split_k + sk) * nh + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.f;
    float o_tot = 0.f;
    if (isfinite(m_tot)) {
        for (int sk = 0; sk < active_sk; ++sk) {
            int64_t pidx = ((int64_t)row * split_k + sk) * nh + h;
            float2 ml = part_ml[pidx];
            if (ml.y > 0.f) {
                float w = expf(ml.x - m_tot);
                l_tot += ml.y * w;
                o_tot += part_o[pidx * 128 + tid] * w;
            }
        }
    }
    float val = (l_tot > 0.f) ? (o_tot / l_tot) : 0.f;
    int64_t h_off = ((int64_t)row * nh + h) * 128;
    int64_t ds_off = ((int64_t)row * nh + h) * 8;
    gl_warp_store_bf16_q8(val, h_off + wid * 32, ds_off + wid * 2, (bf16_t*)a.p5, (int8_t*)a.p6, (float2*)a.p7);
    lf_pdl_launch();
}

// D6a. Parallel Stage-1 Top-16 Extraction (`grid = [n_chunks, steps, 1], block = [256, 1, 1]`):
// Each CTA scans `chunk` of `sl_len` logits for `step ∈ 0..steps-1`, applies optional `logit_scale` (`f0`)
// + `softcap` (`f1`), maps through optional `sl_ids` (`p1`, null = identity), and writes 16 sorted `(val, vocab_id)`
// pairs to `part_vals[step * n_chunks + chunk, 16]` (`p2`) & `part_ids[...]` (`p3`).
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_topk16_stage1(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_val[2][8];
    __shared__ int32_t s_tid[2][8];
    __shared__ int32_t s_vid[2][8];

    int chunk = (int)blockIdx.x;
    int step = (int)blockIdx.y;
    int bi = (int)blockIdx.z;
    int steps = a.i0;
    int sl_len = a.i1;
    int n_chunks = a.i2;
    int top_k = a.i3; // <= 16
    bool logits_bf16 = (a.i4 & 0x10000) != 0;
    bool logits_fp16 = (a.i4 & 0x20000) != 0;
    int block_w = a.i4 & 0xFFFF;
    if (step >= steps || chunk >= n_chunks || top_k <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int64_t lrow_idx = (block_w > 0) ? ((int64_t)bi * block_w + 1 + step) : (int64_t)step;
    int64_t out_step = (block_w > 0) ? ((int64_t)bi * steps + step) : (int64_t)step;
    const float* lrow = ((const float*)a.p0) + lrow_idx * sl_len;
    const bf16_t* lrow_bf = ((const bf16_t*)a.p0) + lrow_idx * sl_len;
    const __half* lrow_h = ((const __half*)a.p0) + lrow_idx * sl_len;
    const int32_t* sl_ids = (const int32_t*)a.p1;
    int align_m = (logits_bf16 || logits_fp16) ? 7 : 3;
    int per = (((sl_len + n_chunks - 1) / n_chunks) + align_m) & ~align_m;
    int lo = min(sl_len, chunk * per);
    int hi = min(sl_len, lo + per);
    float sc = a.f0;
    float cap = a.f1;
    float inv_cap = (cap > 0.f) ? (1.f / cap) : 0.f;

    // Single-pass global memory scan: each thread retains its top-4 `(val, vid, raw)` in registers,
    // using a sound monotonic `raw_floor` guard to skip `tanhf` and `sl_ids` loads on >99.5% of tokens!
    float tv[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float tr[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    int32_t ti[4] = {-1, -1, -1, -1};
    float raw_floor = -FLT_MAX;
    const float raw_margin = (sc > 1e-6f) ? (1e-2f / sc) : 1e-2f;
    const float sat_raw = (cap > 0.f && sc > 1e-6f) ? ((8.0f * cap) / sc) : FLT_MAX;

    auto consider = [&](float raw, int idx) {
        if (ti[3] >= 0 && sc > 0.f && raw < raw_floor) return;
        float v = raw * sc;
        if (cap > 0.f) v = cap * tanhf(v * inv_cap);
        int32_t vid = sl_ids ? __ldg(sl_ids + idx) : idx;
        if (ti[3] < 0 || v > tv[3] || (v == tv[3] && vid < ti[3])) {
            tv[3] = v;
            tr[3] = raw;
            ti[3] = vid;
#pragma unroll
            for (int j = 3; j > 0; --j) {
                if (ti[j - 1] < 0 || tv[j] > tv[j - 1] || (tv[j] == tv[j - 1] && ti[j] < ti[j - 1])) {
                    float sv = tv[j - 1]; tv[j - 1] = tv[j]; tv[j] = sv;
                    float sr = tr[j - 1]; tr[j - 1] = tr[j]; tr[j] = sr;
                    int32_t si = ti[j - 1]; ti[j - 1] = ti[j]; ti[j] = si;
                }
            }
            if (ti[3] >= 0 && sc > 0.f) {
                raw_floor = (cap > 0.f && tv[3] >= cap - 1e-4f)
                    ? sat_raw
                    : (tr[3] - raw_margin);
            }
        }
    };

    if (logits_fp16) {
        if ((((uintptr_t)(lrow_h + lo)) & 15u) == 0u) {
            int vec_hi = lo + ((hi - lo) & ~7);
            for (int base = lo + tid * 8; base < vec_hi; base += 2048) {
                uint4 u4 = __ldg((const uint4*)(lrow_h + base));
                float2 f01 = __half22float2(*(const __half2*)&u4.x);
                float2 f23 = __half22float2(*(const __half2*)&u4.y);
                float2 f45 = __half22float2(*(const __half2*)&u4.z);
                float2 f67 = __half22float2(*(const __half2*)&u4.w);
                consider(f01.x, base + 0); consider(f01.y, base + 1);
                consider(f23.x, base + 2); consider(f23.y, base + 3);
                consider(f45.x, base + 4); consider(f45.y, base + 5);
                consider(f67.x, base + 6); consider(f67.y, base + 7);
            }
            for (int idx = vec_hi + tid; idx < hi; idx += 256) {
                consider(__half2float(__ldg(lrow_h + idx)), idx);
            }
        } else {
            for (int idx = lo + tid; idx < hi; idx += 256) {
                consider(__half2float(__ldg(lrow_h + idx)), idx);
            }
        }
    } else if (logits_bf16) {
        if ((((uintptr_t)(lrow_bf + lo)) & 15u) == 0u) {
            int vec_hi = lo + ((hi - lo) & ~7);
            for (int base = lo + tid * 8; base < vec_hi; base += 2048) {
                uint4 u4 = __ldg((const uint4*)(lrow_bf + base));
                const bf16_t* bp = (const bf16_t*)&u4;
#pragma unroll
                for (int j = 0; j < 8; ++j) consider(lf_bf(bp[j]), base + j);
            }
            for (int idx = vec_hi + tid; idx < hi; idx += 256) {
                consider(lf_bf(__ldg(lrow_bf + idx)), idx);
            }
        } else {
            for (int idx = lo + tid; idx < hi; idx += 256) {
                consider(lf_bf(__ldg(lrow_bf + idx)), idx);
            }
        }
    } else if ((((uintptr_t)(lrow + lo)) & 15u) == 0u) {
        int vec_hi = lo + ((hi - lo) & ~3);
        for (int base = lo + tid * 4; base < vec_hi; base += 1024) {
            float4 v4 = __ldg((const float4*)(lrow + base));
            consider(v4.x, base + 0);
            consider(v4.y, base + 1);
            consider(v4.z, base + 2);
            consider(v4.w, base + 3);
        }
        for (int idx = vec_hi + tid; idx < hi; idx += 256) {
            consider(__ldg(lrow + idx), idx);
        }
    } else {
        for (int idx = lo + tid; idx < hi; idx += 256) {
            consider(__ldg(lrow + idx), idx);
        }
    }

    int64_t out_base = (out_step * n_chunks + chunk) * top_k;
    float* dst_v = ((float*)a.p2) + out_base;
    int32_t* dst_i = ((int32_t*)a.p3) + out_base;

    int cur = 0;
    for (int k = 0; k < top_k; ++k) {
        int buf = k & 1;
        int32_t cur_vid = (cur == 0) ? ti[0] : ((cur == 1) ? ti[1] : ((cur == 2) ? ti[2] : ((cur == 3) ? ti[3] : -1)));
        float cur_val = (cur == 0) ? tv[0] : ((cur == 1) ? tv[1] : ((cur == 2) ? tv[2] : ((cur == 3) ? tv[3] : -FLT_MAX)));
        bool has = (cur_vid >= 0);
        float best_v = has ? cur_val : -FLT_MAX;
        int32_t best_t = has ? tid : -1;
        int32_t best_vid = has ? cur_vid : 0x7FFFFFFF;

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t ot = __shfl_xor_sync(0xffffffffu, best_t, off);
            int32_t ovi = __shfl_xor_sync(0xffffffffu, best_vid, off);
            if (ot >= 0 && (best_t < 0 || ov > best_v || (ov == best_v && ovi < best_vid))) {
                best_v = ov;
                best_t = ot;
                best_vid = ovi;
            }
        }
        if (lane == 0) {
            s_val[buf][wid] = best_v;
            s_tid[buf][wid] = best_t;
            s_vid[buf][wid] = best_vid;
        }
        __syncthreads();

        float gv = -FLT_MAX;
        int32_t gt = -1;
        int32_t gvi = 0x7FFFFFFF;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            int32_t wt = s_tid[buf][w];
            if (wt < 0) continue;
            float wv = s_val[buf][w];
            int32_t wvi = s_vid[buf][w];
            if (gt < 0 || wv > gv || (wv == gv && wvi < gvi)) {
                gv = wv;
                gt = wt;
                gvi = wvi;
            }
        }
        if (gt >= 0) {
            if (tid == gt) {
                dst_v[k] = gv;
                dst_i[k] = gvi;
                ++cur;
            }
        } else if (tid == 0) {
            dst_v[k] = -FLT_MAX;
            dst_i[k] = 0;
        }
    }
    lf_pdl_launch();
}

// D6b. Stage-2 Top-16 Merge (`grid = [steps, 1, 1], block = [256, 1, 1]`):
// Merges `n_chunks * top_k` (`<= 512`) stage-1 candidates per step into final `top_vals[step, top_k]` (`p2`) & `top_ids[step, top_k]` (`p3`).
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_topk16_stage2(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_val[8];
    __shared__ int32_t s_pos[8];
    __shared__ int32_t s_vid[8];
    __shared__ int32_t s_picked[16];

    int step = (int)blockIdx.x;
    int steps = a.i0;
    int n_chunks = a.i2;
    int top_k = a.i3;
    if (step >= steps || top_k <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int total = n_chunks * top_k;
    const float* src_v = ((const float*)a.p0) + (int64_t)step * total;
    const int32_t* src_i = ((const int32_t*)a.p1) + (int64_t)step * total;
    float* dst_v = ((float*)a.p2) + (int64_t)step * top_k;
    int32_t* dst_i = ((int32_t*)a.p3) + (int64_t)step * top_k;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -FLT_MAX;
        int32_t best_p = -1;
        int32_t best_vid = 0x7FFFFFFF;
        for (int idx = tid; idx < total; idx += 256) {
            float v = src_v[idx];
            if (v <= -FLT_MAX * 0.5f) continue;
            bool skip = false;
            for (int p = 0; p < k; ++p) {
                if (s_picked[p] == idx) { skip = true; break; }
            }
            if (skip) continue;
            int32_t vid = src_i[idx];
            if (best_p < 0 || v > best_v || (v == best_v && vid < best_vid)) {
                best_v = v;
                best_p = idx;
                best_vid = vid;
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t op = __shfl_xor_sync(0xffffffffu, best_p, off);
            int32_t ovi = __shfl_xor_sync(0xffffffffu, best_vid, off);
            if (op >= 0 && (best_p < 0 || ov > best_v || (ov == best_v && ovi < best_vid))) {
                best_v = ov;
                best_p = op;
                best_vid = ovi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_pos[wid] = best_p;
            s_vid[wid] = best_vid;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = -FLT_MAX;
            int32_t gp = -1;
            int32_t gvid = 0x7FFFFFFF;
            for (int w = 0; w < 8; ++w) {
                int32_t wp = s_pos[w];
                if (wp < 0) continue;
                float wv = s_val[w];
                int32_t wvid = s_vid[w];
                if (gp < 0 || wv > gv || (wv == gv && wvid < gvid)) {
                    gv = wv;
                    gp = wp;
                    gvid = wvid;
                }
            }
            s_picked[k] = gp;
            dst_v[k] = gv;
            dst_i[k] = (gp >= 0) ? gvid : 0;
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// D7. Rank-256 Low-Rank Bilinear Candidate Path Walk (`grid = [1, 1, 1], block = [256, 1, 1]`):
// p0 = frame (const uint32_t*: frame[1] = anchor), p1 = h_proj (const float* [steps, rank]),
// p2 = pred_book (const bf16_t* [vocab, rank]), p3 = succ_book (const bf16_t* [vocab, rank]),
// p4 = top_vals (const float* [steps, top_k]), p5 = top_ids (const int32_t* [steps, top_k]),
// p6 = out_block (uint32_t* [1 + steps]: out_block[0] = anchor, out_block[1..=steps] = proposals).
// i0 = steps (n_draft <= 15), i1 = rank (256), i2 = top_k (16).
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_selector_walk(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_pred_h[256];
    __shared__ float s_scores[16];
    __shared__ int32_t s_pred_tok;

    int bi = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int steps = a.i0;
    int rank = a.i1;
    int top_k = a.i2;
    int block_w = a.i3;

    const uint32_t* frame = (const uint32_t*)a.p0;
    const float* h_proj = ((const float*)a.p1) + (block_w > 0 ? ((int64_t)(bi * block_w + 1) * rank) : 0);
    const bf16_t* pred_book = (const bf16_t*)a.p2;
    const bf16_t* succ_book = (const bf16_t*)a.p3;
    const float* top_vals = ((const float*)a.p4) + (block_w > 0 ? ((int64_t)bi * steps * top_k) : 0);
    const int32_t* top_ids = ((const int32_t*)a.p5) + (block_w > 0 ? ((int64_t)bi * steps * top_k) : 0);
    uint32_t* out_block = ((uint32_t*)a.p6) + (block_w > 0 ? ((int64_t)bi * block_w) : 0);

    if (tid == 0) {
        uint32_t anc = (block_w > 0) ? frame[bi] : frame[1];
        s_pred_tok = (int32_t)anc;
        out_block[0] = anc;
    }
    __syncthreads();

    for (int step = 0; step < steps; ++step) {
        int pred = s_pred_tok;
        if (tid < rank) {
            float pv = lf_bf(__ldg(pred_book + (int64_t)pred * rank + tid));
            float hv = h_proj[(int64_t)step * rank + tid];
            s_pred_h[tid] = pv * hv;
        }
        __syncthreads();

        for (int pass = 0; pass < 2; ++pass) {
            int k = wid + pass * 8;
            if (k < top_k) {
                int cand = top_ids[(int64_t)step * top_k + k];
                float dot = 0.f;
                for (int r = lane; r < rank; r += 32) {
                    dot = fmaf(s_pred_h[r], lf_bf(__ldg(succ_book + (int64_t)cand * rank + r)), dot);
                }
                dot = lf_warp_sum(dot);
                if (lane == 0) {
                    s_scores[k] = top_vals[(int64_t)step * top_k + k] + dot;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            float best_s = -FLT_MAX;
            int best_cand = 0x7FFFFFFF;
            for (int k = 0; k < top_k; ++k) {
                float sc = s_scores[k];
                int cand = top_ids[(int64_t)step * top_k + k];
                if (sc > best_s || (sc == best_s && cand < best_cand)) {
                    best_s = sc;
                    best_cand = cand;
                }
            }
            s_pred_tok = best_cand;
            out_block[1 + step] = (uint32_t)best_cand;
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// D7a. Precompute `[15, 16, 16]` Rank-256 Bilinear Markov Transition Lattice (`grid = [16, steps, 1], block = [256, 1, 1]`):
// - `(col = 0, step = 0)` computes the `16` anchor->step-0 scores `<pred[frame[1]] * h_proj[0], succ[top_i[0, k]]>` into `trans_out[0..16]`.
// - `(col < top_k, step >= 1)` computes the `16` step-(s-1)->step-s scores `<pred[top_i[step-1, col]] * h_proj[step], succ[top_i[step, k]]>`
//   into `trans_out[16 + ((step - 1) * 16 + col) * 16 + k]`.
// p0 = frame (frame[1] = anchor), p1 = h_proj [steps, rank], p2 = pred_book [vocab, rank],
// p3 = succ_book [vocab, rank], p5 = top_ids [steps, top_k], p8 = trans_out [16 + (steps - 1) * 256].
// i0 = steps (<= 15), i1 = rank (256), i2 = top_k (<= 16).
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_transitions(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_pred_h[256];

    int col = (int)blockIdx.x;
    int step = (int)blockIdx.y;
    int bi = (int)blockIdx.z;
    int steps = a.i0;
    int rank = a.i1;
    int top_k = a.i2;
    int block_w = a.i3;
    if (step >= steps || top_k <= 0) { lf_pdl_launch(); return; }
    if (step == 0) {
        if (col != 0) { lf_pdl_launch(); return; }
    } else if (col >= top_k) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint32_t* frame = (const uint32_t*)a.p0;
    const float* h_proj = ((const float*)a.p1) + (block_w > 0 ? ((int64_t)(bi * block_w + 1) * rank) : 0);
    const bf16_t* pred_book = (const bf16_t*)a.p2;
    const bf16_t* succ_book = (const bf16_t*)a.p3;
    const int32_t* top_ids = ((const int32_t*)a.p5) + (block_w > 0 ? ((int64_t)bi * steps * top_k) : 0);
    int64_t trans_stride = 16 + (int64_t)max(0, steps - 1) * 256;
    float* trans_out = ((float*)a.p8) + (block_w > 0 ? ((int64_t)bi * trans_stride) : 0);
    float beta = 1.0f;
    if (block_w == 0) {
        if (frame[7] == 0x54524545u) {
            beta = (step == 0) ? __uint_as_float(frame[4]) : __uint_as_float(frame[5]);
        }
    } else if (a.i4 != 0) {
        beta = (step == 0) ? a.f0 : a.f1;
    }

    int32_t pred_tok = (step == 0)
        ? (int32_t)((block_w > 0) ? frame[bi] : frame[1])
        : top_ids[(int64_t)(step - 1) * top_k + col];
    if (tid < rank) {
        float pv = lf_bf(__ldg(pred_book + (int64_t)pred_tok * rank + tid));
        float hv = h_proj[(int64_t)step * rank + tid];
        s_pred_h[tid] = pv * hv;
    }
    __syncthreads();

    int out_base = (step == 0) ? 0 : (16 + ((step - 1) * 16 + col) * 16);
    for (int pass = 0; pass < 2; ++pass) {
        int k = wid + pass * 8;
        if (k < top_k) {
            int32_t cand = top_ids[(int64_t)step * top_k + k];
            float dot = 0.f;
            if (rank == 256) {
                const uint4* sb = (const uint4*)(succ_book + (int64_t)cand * 256);
                uint4 su = __ldg(sb + lane);
                const bf16_t* sbp = (const bf16_t*)&su;
                int r0 = lane * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = fmaf(s_pred_h[r0 + j], lf_bf(sbp[j]), dot);
                }
            } else {
                for (int r = lane; r < rank; r += 32) {
                    dot = fmaf(s_pred_h[r], lf_bf(__ldg(succ_book + (int64_t)cand * rank + r)), dot);
                }
            }
            dot = lf_warp_sum(dot);
            if (lane == 0) {
                trans_out[out_base + k] = dot * beta;
            }
        }
    }
    lf_pdl_launch();
}

// D7b. Exact 15-Step `16x16` Backward-Discounted Viterbi Bellman DP Selector (`grid = [1, 1, 1], block = [256, 1, 1]`):
// p0 = frame (frame[1] = anchor), p4 = top_vals [steps, top_k], p5 = top_ids [steps, top_k],
// p6 = out_block [1 + steps], p8 = trans_out [16 + (steps - 1) * 256].
// i0 = steps (<= 15), i2 = top_k (<= 16), f0 = future discount gamma in [0, 1]
// (`gamma = 1` -> undiscounted Viterbi; `gamma = 0` -> myopic Markov walk; `gamma in (0, 1)` -> speculative horizon-discounted Bellman DP).
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_selector_viterbi(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_dp[16];
    __shared__ float s_prev_dp[16];
    __shared__ uint8_t s_nextptr[16][16];

    int bi = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int steps = a.i0;
    int K = a.i2;
    int block_w = a.i3;
    float gamma = a.f0;
    const uint32_t* frame = (const uint32_t*)a.p0;
    uint32_t anc = (block_w > 0) ? frame[bi] : frame[1];
    int64_t trans_stride = 16 + (int64_t)max(0, steps - 1) * 256;
    const float* top_vals = ((const float*)a.p4) + (block_w > 0 ? ((int64_t)bi * steps * K) : 0);
    const int32_t* top_ids = ((const int32_t*)a.p5) + (block_w > 0 ? ((int64_t)bi * steps * K) : 0);
    uint32_t* out_block = ((uint32_t*)a.p6) + (block_w > 0 ? ((int64_t)bi * block_w) : 0);
    const float* trans_out = ((const float*)a.p8) + (block_w > 0 ? ((int64_t)bi * trans_stride) : 0);

    if (steps <= 0 || K <= 0) {
        if (tid == 0) out_block[0] = anc;
        lf_pdl_launch();
        return;
    }

    if (tid < 16) {
        s_dp[tid] = (tid < K) ? top_vals[(int64_t)(steps - 1) * K + tid] : -FLT_MAX;
    }
    __syncthreads();

    int p = tid >> 4; // 0..15 (predecessor candidate column at step s-1)
    int k = tid & 15; // 0..15 (successor candidate column at step s)
    for (int s = steps - 1; s >= 1; --s) {
        float cand_v = (p < K && k < K)
            ? (trans_out[16 + ((s - 1) * 16 + p) * 16 + k] + s_dp[k])
            : -FLT_MAX;
        int32_t succ_vid = (k < K) ? top_ids[(int64_t)s * K + k] : 0x7FFFFFFF;
        int best_k = k;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, cand_v, off);
            int32_t ovid = __shfl_xor_sync(0xffffffffu, succ_vid, off);
            int ok = __shfl_xor_sync(0xffffffffu, best_k, off);
            if (ov > cand_v || (ov == cand_v && (ovid < succ_vid || (ovid == succ_vid && ok < best_k)))) {
                cand_v = ov;
                succ_vid = ovid;
                best_k = ok;
            }
        }
        if (k == 0 && p < K) {
            s_prev_dp[p] = fmaf(gamma, cand_v, top_vals[(int64_t)(s - 1) * K + p]);
            s_nextptr[s - 1][p] = (uint8_t)best_k;
        }
        __syncthreads();
        if (tid < K) {
            s_dp[tid] = s_prev_dp[tid];
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_block[0] = anc;
        float best_v = -FLT_MAX;
        int32_t best_vid = 0x7FFFFFFF;
        int cur_k = 0;
        for (int c = 0; c < K; ++c) {
            float v = trans_out[c] + s_dp[c];
            int32_t vid = top_ids[c];
            if (v > best_v || (v == best_v && vid < best_vid)) {
                best_v = v;
                best_vid = vid;
                cur_k = c;
            }
        }
        for (int s = 0; s < steps; ++s) {
            out_block[1 + s] = (uint32_t)top_ids[(int64_t)s * K + cur_k];
            if (s + 1 < steps) {
                cur_k = (int)s_nextptr[s][cur_k];
            }
        }
    }
    lf_pdl_launch();
}

// D7c. Zero-Sync 2-Edge/Thread `16`/`32`-Node Best-First Tree Selector (`grid = [1, 1, 1], block = [256, 1, 1]`):
// Consumes precomputed `trans_out` (`p9`) with zero codebook global loads inside the selection loop,
// holds 1024 frontier edges (`frontier0..frontier3` = 64 parents x 16 children), and writes:
// - `out_toks[0..tree_nodes]` (`p6`)
// - `out_parent[0..tree_nodes]` (`p7`, `out_parent[0] = 0`, `out_parent[i] = parent(i)` for `i in 1..tree_nodes`)
// - `out_frame` (`p8`: `[pos0, tree_nodes, 1, u32_masks...]` for `<= 32`, or `[pos0, tree_nodes, 2, 0, u64_masks...]` for `33..=64`)!
// p0 = frame (frame[1] = anchor, frame[2] = pos0), p4 = top_vals [steps, top_k], p5 = top_ids [steps, top_k],
// p6 = out_toks, p7 = out_parent, p8 = out_frame, p9 = trans_out.
// i0 = steps (<= 15), i2 = top_k (<= 16), i3 = tree_nodes (16, 32, 48, or 64), f0 = inverse temperature.
extern "C" __global__ __launch_bounds__(256, 1) void gl_df2_selector_tree(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_scores[16];
    __shared__ uint32_t depth[64];
    __shared__ uint8_t pred_col[64];
    __shared__ uint64_t anc_mask[64];
    __shared__ float path_score[64];
    __shared__ float s_cutoff;
    __shared__ float s_best_score;
    __shared__ float warp_val[8];
    __shared__ int warp_idx[8];

    float frontier0 = -FLT_MAX;
    float frontier1 = -FLT_MAX;
    float frontier2 = -FLT_MAX;
    float frontier3 = -FLT_MAX;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t steps = (uint32_t)a.i0;
    uint32_t K = (uint32_t)a.i2;
    uint32_t tree_nodes = (uint32_t)max(1, min(64, a.i3));
    bool mode64 = (tree_nodes > 32u);
    const uint32_t* frame = (const uint32_t*)a.p0;
    float inv_temp = (frame[3] != 0u) ? __uint_as_float(frame[3]) : a.f0;
    float log_gamma = (frame[7] == 0x54524545u) ? __uint_as_float(frame[6]) : a.f1;
    const float* top_v = (const float*)a.p4;
    const int32_t* top_i = (const int32_t*)a.p5;
    uint32_t* out_toks = (uint32_t*)a.p6;
    uint32_t* out_parent = (uint32_t*)a.p7;
    uint32_t* out_frame = (uint32_t*)a.p8;
    uint64_t* out_masks64 = out_frame ? (uint64_t*)(out_frame + 4) : nullptr;
    const float* trans_out = (const float*)a.p9;

    if (tid == 0) {
        uint32_t anc = frame[1];
        uint32_t pos0 = frame[2];
        out_toks[0] = anc;
        if (out_parent) out_parent[0] = 0u;
        depth[0] = 0u;
        pred_col[0] = 0u;
        anc_mask[0] = 1ULL;
        path_score[0] = 0.f;
        if (out_frame) {
            out_frame[0] = pos0;
            out_frame[1] = tree_nodes;
            if (mode64) {
                out_frame[2] = 2u;
                out_frame[3] = 0u;
                out_masks64[0] = 1ULL;
            } else {
                out_frame[2] = 1u;
                out_frame[3] = 1u;
            }
        }
    }
    __syncthreads();

    for (uint32_t node = 0; node + 1u < tree_nodes; ++node) {
        uint32_t s = depth[node];
        if (s < steps && K > 0u) {
            uint32_t trans_base = (node == 0u)
                ? 0u
                : (16u + ((s - 1u) * 16u + (uint32_t)pred_col[node]) * 16u);
            if ((uint32_t)tid < K) {
                s_scores[tid] = top_v[(int64_t)s * (int64_t)K + tid] + trans_out[trans_base + (uint32_t)tid];
            }
            __syncthreads();

            if (tid == 0) {
                float bs = -FLT_MAX;
                for (uint32_t k = 0; k < K; ++k) {
                    if (s_scores[k] > bs) bs = s_scores[k];
                }
                s_best_score = bs;
                float mass = 0.f;
                for (uint32_t k = 0; k < K; ++k) {
                    mass += __expf((s_scores[k] - bs) * inv_temp);
                }
                s_cutoff = path_score[node] - __logf(mass) + log_gamma;
            }
            __syncthreads();

            uint32_t k = (uint32_t)tid & 15u;
            uint32_t p_grp = (uint32_t)(tid >> 4);
            if (k < K && (node & 15u) == p_grp) {
                float f = s_cutoff + (s_scores[k] - s_best_score) * inv_temp;
                if (!isfinite(f)) f = -FLT_MAX;
                uint32_t bank = node >> 4;
                if (bank == 0u) frontier0 = f;
                else if (bank == 1u) frontier1 = f;
                else if (bank == 2u) frontier2 = f;
                else frontier3 = f;
            }
        }

        float value = frontier0;
        int win = tid;
        if (frontier1 > value) {
            value = frontier1;
            win = 256 + tid;
        }
        if (frontier2 > value) {
            value = frontier2;
            win = 512 + tid;
        }
        if (frontier3 > value) {
            value = frontier3;
            win = 768 + tid;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float v = __shfl_down_sync(0xffffffffu, value, off);
            int i = __shfl_down_sync(0xffffffffu, win, off);
            if (v > value || (v == value && i < win)) {
                value = v;
                win = i;
            }
        }
        if (lane == 0) {
            warp_val[wid] = value;
            warp_idx[wid] = win;
        }
        __syncthreads();

        float best_wv = warp_val[0];
        int edge = warp_idx[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            float wv = warp_val[i];
            int wi = warp_idx[i];
            if (wv > best_wv || (wv == best_wv && wi < edge)) {
                best_wv = wv;
                edge = wi;
            }
        }

        if (tid == (edge & 255)) {
            uint32_t child = 1u + node;
            if (best_wv > -FLT_MAX * 0.5f) {
                uint32_t parent = (uint32_t)(edge >> 4);
                uint32_t col = (uint32_t)(edge & 15);
                uint32_t d = depth[parent];
                uint32_t tok = (uint32_t)top_i[(int64_t)d * (int64_t)K + col];
                uint64_t mask = anc_mask[parent] | (1ULL << child);
                out_toks[child] = tok;
                if (out_parent) out_parent[child] = parent;
                depth[child] = d + 1u;
                pred_col[child] = (uint8_t)col;
                anc_mask[child] = mask;
                int ebank = edge >> 8;
                path_score[child] = (ebank == 0)
                    ? frontier0
                    : ((ebank == 1) ? frontier1 : ((ebank == 2) ? frontier2 : frontier3));
                if (out_frame) {
                    if (mode64) out_masks64[child] = mask;
                    else out_frame[3u + child] = (uint32_t)mask;
                }
                if (ebank == 0) frontier0 = -FLT_MAX;
                else if (ebank == 1) frontier1 = -FLT_MAX;
                else if (ebank == 2) frontier2 = -FLT_MAX;
                else frontier3 = -FLT_MAX;
            } else {
                uint64_t mask = anc_mask[0] | (1ULL << child);
                out_toks[child] = out_toks[0];
                if (out_parent) out_parent[child] = 0u;
                depth[child] = steps;
                pred_col[child] = 0u;
                anc_mask[child] = mask;
                path_score[child] = -FLT_MAX;
                if (out_frame) {
                    if (mode64) out_masks64[child] = mask;
                    else out_frame[3u + child] = (uint32_t)mask;
                }
            }
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// D7d. Batched Multi-Slot Best-First Tree Selector (`grid = [B, 1, 1], block = [256, 1, 1]`, `tree_w <= 32`):
// CTA `bi` builds slot `bi`'s `tree_w`-node best-first DFlash-2 tree (`steps = a.i0 <= 15`, `K = a.i2 <= 16`)
// from `top_vals[bi * steps * K ..]` (`p4`), `top_ids[bi * steps * K ..]` (`p5`), and `trans_out[bi * trans_stride ..]` (`p9`),
// writing `out_toks[bi * tree_w + wi]` (`p6`), `out_parent[bi * tree_w + wi]` (`p7`), and `out_masks32[bi * tree_w + wi]` (`p8`).
extern "C" __global__ __launch_bounds__(256, 2) void gl_df2_selector_tree_batched(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float s_scores[16];
    __shared__ uint32_t depth[32];
    __shared__ uint8_t pred_col[32];
    __shared__ uint32_t anc_mask[32];
    __shared__ float path_score[32];
    __shared__ float s_cutoff;
    __shared__ float s_best_score;
    __shared__ float warp_val[8];
    __shared__ int warp_idx[8];

    float frontier0 = -FLT_MAX;
    float frontier1 = -FLT_MAX;

    int bi = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t steps = (uint32_t)a.i0;
    uint32_t K = (uint32_t)a.i2;
    uint32_t tree_nodes = (uint32_t)max(2, min(32, a.i3));
    float inv_temp = a.f0;
    float log_gamma = a.f1;

    int64_t trans_stride = 16 + (int64_t)max(0, (int)steps - 1) * 256;
    uint32_t anc = ((const uint32_t*)a.p0)[bi];
    const float* top_v = ((const float*)a.p4) + (int64_t)bi * steps * K;
    const int32_t* top_i = ((const int32_t*)a.p5) + (int64_t)bi * steps * K;
    uint32_t* out_toks = ((uint32_t*)a.p6) + (int64_t)bi * tree_nodes;
    uint32_t* out_parent = ((uint32_t*)a.p7) + (int64_t)bi * tree_nodes;
    uint32_t* out_masks32 = ((uint32_t*)a.p8) + (int64_t)bi * tree_nodes;
    const float* trans_out = ((const float*)a.p9) + (int64_t)bi * trans_stride;

    if (tid == 0) {
        out_toks[0] = anc;
        if (out_parent) out_parent[0] = 0u;
        if (out_masks32) out_masks32[0] = 1u;
        depth[0] = 0u;
        pred_col[0] = 0u;
        anc_mask[0] = 1u;
        path_score[0] = 0.f;
    }
    __syncthreads();

    for (uint32_t node = 0; node + 1u < tree_nodes; ++node) {
        uint32_t s = depth[node];
        if (s < steps && K > 0u) {
            uint32_t trans_base = (node == 0u)
                ? 0u
                : (16u + ((s - 1u) * 16u + (uint32_t)pred_col[node]) * 16u);
            if ((uint32_t)tid < K) {
                s_scores[tid] = top_v[(int64_t)s * (int64_t)K + tid] + trans_out[trans_base + (uint32_t)tid];
            }
            __syncthreads();

            if (tid == 0) {
                float bs = -FLT_MAX;
                for (uint32_t k = 0; k < K; ++k) {
                    if (s_scores[k] > bs) bs = s_scores[k];
                }
                s_best_score = bs;
                float mass = 0.f;
                for (uint32_t k = 0; k < K; ++k) {
                    mass += __expf((s_scores[k] - bs) * inv_temp);
                }
                s_cutoff = path_score[node] - __logf(mass) + log_gamma;
            }
            __syncthreads();

            uint32_t k = (uint32_t)tid & 15u;
            uint32_t p_grp = (uint32_t)(tid >> 4);
            if (k < K && (node & 15u) == p_grp) {
                float f = s_cutoff + (s_scores[k] - s_best_score) * inv_temp;
                if (!isfinite(f)) f = -FLT_MAX;
                if ((node >> 4) == 0u) frontier0 = f;
                else frontier1 = f;
            }
        }

        float value = frontier0;
        int win = tid;
        if (frontier1 > value) {
            value = frontier1;
            win = 256 + tid;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float v = __shfl_down_sync(0xffffffffu, value, off);
            int i = __shfl_down_sync(0xffffffffu, win, off);
            if (v > value || (v == value && i < win)) {
                value = v;
                win = i;
            }
        }
        if (lane == 0) {
            warp_val[wid] = value;
            warp_idx[wid] = win;
        }
        __syncthreads();

        float best_wv = warp_val[0];
        int edge = warp_idx[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            float wv = warp_val[i];
            int wi = warp_idx[i];
            if (wv > best_wv || (wv == best_wv && wi < edge)) {
                best_wv = wv;
                edge = wi;
            }
        }

        if (tid == (edge & 255)) {
            uint32_t child = 1u + node;
            if (best_wv > -FLT_MAX * 0.5f) {
                uint32_t parent = (uint32_t)(edge >> 4);
                uint32_t col = (uint32_t)(edge & 15);
                uint32_t d = depth[parent];
                uint32_t tok = (uint32_t)top_i[(int64_t)d * (int64_t)K + col];
                uint32_t mask = anc_mask[parent] | (1u << child);
                out_toks[child] = tok;
                if (out_parent) out_parent[child] = parent;
                if (out_masks32) out_masks32[child] = mask;
                depth[child] = d + 1u;
                pred_col[child] = (uint8_t)col;
                anc_mask[child] = mask;
                int ebank = edge >> 8;
                path_score[child] = (ebank == 0) ? frontier0 : frontier1;
                if (ebank == 0) frontier0 = -FLT_MAX;
                else frontier1 = -FLT_MAX;
            } else {
                uint32_t mask = 1u | (1u << child);
                out_toks[child] = anc;
                if (out_parent) out_parent[child] = 0u;
                if (out_masks32) out_masks32[child] = mask;
                depth[child] = steps;
                pred_col[child] = 0u;
                anc_mask[child] = mask;
                path_score[child] = -FLT_MAX;
            }
        }
        __syncthreads();
    }
    lf_pdl_launch();
}

// D7e. Zero-Sync Logical-Depth RNG Seed Mapper for Sampled (`T > 0`) Tree Verification:
// - Single-slot (`i1 == 0`, `grid = [1, 1, 1], block = [64, 1, 1]`): reads `d_frame` (`p0`: `frame[2] == 1` u32 masks
//   at `frame[3 + j]` or `frame[2] == 2` u64 masks at `((uint64_t*)(frame + 4))[j]`), computes `depth = popc(mask) - 1`,
//   and writes `out_seeds[j] = depth_seeds[min(depth, 15)]` for `j < i0`.
// - Multi-slot (`i1 > 0`, `grid = [B, 1, 1], block = [32, 1, 1]`): reads `d_row_tree_masks[bi * verify_w + wi]` (`p0`),
//   computes `depth = popc(mask) - 1`, and writes `out_seeds[bi * verify_w + wi] = depth_seeds[bi * 16 + min(depth, 15)]`.
extern "C" __global__ __launch_bounds__(64, 1) void gl_fill_tree_sample_seeds(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    const uint64_t* depth_seeds = (const uint64_t*)a.p1;
    uint64_t* out_seeds = (uint64_t*)a.p2;
    if (a.i1 <= 0) {
        int j = (int)threadIdx.x;
        if (j < a.i0) {
            const uint32_t* frame = (const uint32_t*)a.p0;
            uint32_t mode = frame[2];
            uint32_t d = 0u;
            if (mode == 2u) {
                uint64_t mask = ((const uint64_t*)(frame + 4))[j];
                d = (mask != 0ULL) ? (uint32_t)(__popcll(mask) - 1) : 0u;
            } else if (mode == 1u) {
                uint32_t mask = frame[3 + j];
                d = (mask != 0u) ? (uint32_t)(__popc(mask) - 1) : 0u;
            } else {
                d = (uint32_t)j;
            }
            if (d > 15u) d = 15u;
            out_seeds[j] = depth_seeds[d];
        }
    } else {
        int bi = (int)blockIdx.x;
        int wi = (int)threadIdx.x;
        if (bi < a.i0 && wi < a.i1) {
            int row = bi * a.i1 + wi;
            uint32_t mask = ((const uint32_t*)a.p0)[row];
            uint32_t d = (mask != 0u) ? (uint32_t)(__popc(mask) - 1) : (uint32_t)wi;
            if (d > 15u) d = 15u;
            out_seeds[row] = depth_seeds[(int64_t)bi * 16 + d];
        }
    }
    lf_pdl_launch();
}

// D8f. Race-Free Multi-Slot Paged FP16 Tree KV Path Compaction (`grid = [n_layer * n_kv, n_compact_slots, 1], block = [512, 1, 1]`):
// Compacts accepted root-to-leaf tree path `src = path[r]` -> `r` (`r in 0..count`, `count <= 16`) across both
// per-slot `FP16` SWA-2048 rings (`p0`) and `256`-token paged `FP16` Global KV (`p1`, via `page_table` `p2`,
// resolving `in_page` and `out_page` independently per warp so paths straddling a 256-token page boundary are exact!).
// `p3 = const GlimmerPagedTreeCompactRec* [n_compact_slots]`, `i0 = n_compact_slots`, `i1 = n_swa_layers`,
// `i2 = n_glob_layers`, `i3 = n_kv`, `i4 = swa_ring_len`, `i5 = max_pages_per_slot`.
extern "C" __global__ __launch_bounds__(512, 1) void gl_commit_path_paged_batched(const __grid_constant__ GlimmerDf2Args a) {
    int ci = (int)blockIdx.y;
    if (ci >= a.i0) return;
    int n_swa_layers = a.i1;
    int n_glob_layers = a.i2;
    int n_kv = a.i3;
    int total_layers = n_swa_layers + n_glob_layers;
    int lk = (int)blockIdx.x;
    if (lk >= total_layers * n_kv || n_kv <= 0) return;

    int layer = lk / n_kv;
    int kh = lk - layer * n_kv;
    uint32_t r = threadIdx.x >> 5;   // 0..15
    uint32_t lane = threadIdx.x & 31;// 0..31 (`0..15` = K uint4s, `16..31` = V uint4s)
    int is_v = (int)(lane >> 4);
    int u4_c = (int)(lane & 15u);
    int64_t slot_stride = 2LL * n_kv * 64;
    int64_t plane_u32_off = ((int64_t)is_v * n_kv + kh) * 64 + u4_c * 4;

    const GlimmerPagedTreeCompactRec rec = ((const GlimmerPagedTreeCompactRec*)a.p3)[ci];
    uint32_t count = (uint32_t)max(0, min(16, rec.count));
    uint32_t src = (uint32_t)(((rec.packed_lo >> (4u * r)) & 15ULL) | (((rec.packed_hi >> (4u * r)) & 15ULL) << 4));

    bool glob_q8 = (a.f0 > 0.5f);
    if (layer >= n_swa_layers && glob_q8) {
        int glob_slot = layer - n_swa_layers;
        int64_t q8_stride = 2LL * n_kv * 34;
        const uint32_t* k_in = nullptr;
        const uint32_t* v_in = nullptr;
        uint32_t* k_out = nullptr;
        uint32_t* v_out = nullptr;
        if (r < count && lane < 17u) {
            uint32_t in_pos = (uint32_t)rec.p0 + src;
            uint32_t out_pos = (uint32_t)rec.p0 + r;
            uint32_t* glob_pool = (uint32_t*)a.p1;
            const int32_t* pt = (const int32_t*)a.p2 + (int64_t)rec.slot_id * a.i5;
            int in_page = pt[in_pos >> 8];
            int out_page = pt[out_pos >> 8];
            if (in_page >= 0 && out_page >= 0) {
                k_in = glob_pool
                    + (((int64_t)in_page * n_glob_layers + glob_slot) * 256 + (in_pos & 255u)) * q8_stride
                    + (int64_t)kh * 34;
                v_in = k_in + (int64_t)n_kv * 34;
                k_out = glob_pool
                    + (((int64_t)out_page * n_glob_layers + glob_slot) * 256 + (out_pos & 255u)) * q8_stride
                    + (int64_t)kh * 34;
                v_out = k_out + (int64_t)n_kv * 34;
            }
        }
        uint2 vk = make_uint2(0u, 0u);
        uint2 vv = make_uint2(0u, 0u);
        if (k_in) {
            vk = ((const uint2*)k_in)[lane];
            vv = ((const uint2*)v_in)[lane];
        }
        __syncthreads();
        if (k_out && src != r) {
            ((uint2*)k_out)[lane] = vk;
            ((uint2*)v_out)[lane] = vv;
        }
        return;
    }

    uint32_t* in_u32 = nullptr;
    uint32_t* out_u32 = nullptr;
    if (r < count) {
        uint32_t in_pos = (uint32_t)rec.p0 + src;
        uint32_t out_pos = (uint32_t)rec.p0 + r;
        if (layer < n_swa_layers) {
            uint32_t* swa_pool = (uint32_t*)a.p0;
            uint32_t ring_len = (uint32_t)a.i4;
            uint32_t in_ring = in_pos % ring_len;
            uint32_t out_ring = out_pos % ring_len;
            int64_t layer_base = ((int64_t)rec.slot_id * n_swa_layers + layer) * ring_len;
            in_u32 = swa_pool + (layer_base + in_ring) * slot_stride + plane_u32_off;
            out_u32 = swa_pool + (layer_base + out_ring) * slot_stride + plane_u32_off;
        } else {
            int glob_slot = layer - n_swa_layers;
            uint32_t* glob_pool = (uint32_t*)a.p1;
            const int32_t* pt = (const int32_t*)a.p2 + (int64_t)rec.slot_id * a.i5;
            int in_page = pt[in_pos >> 8];
            int out_page = pt[out_pos >> 8];
            if (in_page >= 0 && out_page >= 0) {
                in_u32 = glob_pool
                    + (((int64_t)in_page * n_glob_layers + glob_slot) * 256 + (in_pos & 255u)) * slot_stride
                    + plane_u32_off;
                out_u32 = glob_pool
                    + (((int64_t)out_page * n_glob_layers + glob_slot) * 256 + (out_pos & 255u)) * slot_stride
                    + plane_u32_off;
            }
        }
    }

    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (in_u32) v = *(const uint4*)in_u32;
    __syncthreads();
    if (out_u32 && src != r) *(uint4*)out_u32 = v;
}

// ============================================================================
// Multi-Slot Paged Batched DFlash-2 Kernels (`C = 2..64`, `PAGE_SIZE = 256`)
// ============================================================================

// D8a. Vectorized BF16 row gather (`dst[r, cols] = src[src_rows[r], cols]`).
// p0 = src (const bf16_t*), p1 = src_rows (const int32_t* [count]), p2 = dst (bf16_t* [count, cols]).
// i0 = count, i1 = cols. `grid = [count, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_gather_bf16_rows(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    int r = (int)blockIdx.x;
    int count = a.i0;
    int cols = a.i1;
    if (r >= count || cols <= 0) { lf_pdl_launch(); return; }
    int src_r = ((const int32_t*)a.p1)[r];
    if (src_r < 0) { lf_pdl_launch(); return; }
    const bf16_t* src = ((const bf16_t*)a.p0) + (int64_t)src_r * cols;
    bf16_t* dst = ((bf16_t*)a.p2) + (int64_t)r * cols;
    int tid = (int)threadIdx.x;
    if ((cols & 7) == 0) {
        int n8 = cols >> 3;
        const uint4* s8 = (const uint4*)src;
        uint4* d8 = (uint4*)dst;
        for (int i = tid; i < n8; i += 256) {
            d8[i] = __ldg(s8 + i);
        }
    } else {
        for (int i = tid; i < cols; i += 256) {
            dst[i] = src[i];
        }
    }
    lf_pdl_launch();
}

// D8b. Commit `count` projected context K/V rows (`(row_slots[tok], row_positions[tok])`) into
// `[total_pages, n_layer, 2_kv_planes, 256, nkv, 64_u32]` FP16 paged DFlash-2 KV pool.
// p0 = kv_or_k (const float*), p1 = v_in (const float*, 0 when fused), p2 = k_norm (const float* [128]),
// p3 = kv_pages (uint32_t*), p4 = page_table (const int32_t* [n_slots, max_pages_per_slot]),
// p5 = row_slots (const int32_t* [count]), p6 = row_positions (const uint32_t* [count]).
// i0 = count, i1 = nkv, i2 = ring_cap, i3 = fused_kv | (layer_idx << 8) | (n_layer << 16), i4 = max_pages_per_slot;
// f0 = eps, f1 = rope_base. `grid = [nkv, count, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_kv_commit_paged_batched(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm_ss[4];
    __shared__ float sm_k[128];

    int kh = (int)blockIdx.x;
    int tok = (int)blockIdx.y;
    int count = a.i0;
    int nkv = a.i1;
    uint32_t ring_cap = (uint32_t)a.i2;
    bool fused = ((a.i3 & 0xFF) != 0);
    int layer_idx = (a.i3 >> 8) & 0xFF;
    int n_layer = (a.i3 >> 16) & 0xFF;
    int max_pages_per_slot = a.i4;
    if (kh >= nkv || tok >= count || ring_cap == 0u || max_pages_per_slot <= 0) { lf_pdl_launch(); return; }

    int slot = ((const int32_t*)a.p5)[tok];
    uint32_t pos = ((const uint32_t*)a.p6)[tok];
    uint32_t rpos = pos % ring_cap;
    int32_t phys_page = ((const int32_t*)a.p4)[(int64_t)slot * max_pages_per_slot + (rpos >> 8)];
    if (phys_page < 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int kv_dim = nkv * 128;
    const float* k_src = fused
        ? (((const float*)a.p0) + (int64_t)tok * (2 * kv_dim) + kh * 128)
        : (((const float*)a.p0) + ((int64_t)tok * nkv + kh) * 128);
    const float* v_src = fused
        ? (((const float*)a.p0) + (int64_t)tok * (2 * kv_dim) + kv_dim + kh * 128)
        : (((const float*)a.p1) + ((int64_t)tok * nkv + kh) * 128);
    const float* k_norm = (const float*)a.p2;

    float kv = k_src[tid];
    float ss = lf_warp_sum(kv * kv);
    if (lane == 0) sm_ss[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
    sm_k[tid] = kv * sc * __ldg(k_norm + tid);
    __syncthreads();

    int half_d = 64;
    float k_rot;
    if (tid < half_d) {
        float x0 = sm_k[tid];
        float x1 = sm_k[tid + half_d];
        float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
        float ang = (float)pos * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        k_rot = x0 * cs - x1 * sn;
    } else {
        int i = tid - half_d;
        float x0 = sm_k[i];
        float x1 = sm_k[i + half_d];
        float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
        float ang = (float)pos * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        k_rot = x0 * sn + x1 * cs;
    }
    float vv = v_src[tid];

    uint32_t in_page = rpos & 255u;
    int64_t plane_u32 = (int64_t)256 * nkv * 64;
    int64_t k_off = (((((int64_t)phys_page * n_layer + layer_idx) * 2 + 0) * 256 + in_page) * nkv + kh) * 64;
    float k_peer = __shfl_xor_sync(0xffffffffu, k_rot, 1);
    float v_peer = __shfl_xor_sync(0xffffffffu, vv, 1);
    if ((lane & 1) == 0) {
        uint32_t* kv_pages = (uint32_t*)a.p3;
        kv_pages[k_off + (tid >> 1)] = gl_pack_half2(k_rot, k_peer);
        kv_pages[k_off + plane_u32 + (tid >> 1)] = gl_pack_half2(vv, v_peer);
    }
    lf_pdl_launch();
}

// D8c. Batched `[B * W, dim]` block init (`wi == 0 -> embed_w[anchors[bi]]`, `wi > 0 -> mask_embed`) + fused `blk.0.attn_norm`.
// p0 = anchors (const uint32_t* [B]), p1 = embed_w (const bf16_t*), p2 = h (float* [B*W, dim]),
// p3 = norm_w (const float* [dim]), p4 = out_bf16 (bf16_t*), p5 = out_q8 (int8_t*), p6 = out_ds (float2*),
// p7 = mask_embed (const bf16_t* [dim]).
// i0 = total_m (B * W), i1 = dim, i2 = block_w (W); f0 = eps. `grid = [B * W, 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void gl_df2_init_block_batched(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm[8];
    __shared__ __align__(16) bf16_t s_row[8192];
    int row = (int)blockIdx.x;
    int m = a.i0;
    int dim = a.i1;
    int block_w = a.i2;
    if (row >= m || dim <= 0 || block_w <= 0) { lf_pdl_launch(); return; }

    int bi = row / block_w;
    int wi = row % block_w;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const uint32_t* anchors = (const uint32_t*)a.p0;
    const bf16_t* embed_w = (const bf16_t*)a.p1;
    float* hrow = ((float*)a.p2) + (int64_t)row * dim;
    const float* norm_w = (const float*)a.p3;
    const bf16_t* erow = (wi == 0)
        ? (embed_w + (int64_t)anchors[bi] * dim)
        : (const bf16_t*)a.p7;

    float sc;
    if (dim <= 8192 && (dim & 7) == 0) {
        int n8 = dim >> 3;
        const uint4* erow8 = (const uint4*)erow;
        for (int i = tid; i < n8; i += 256) {
            ((uint4*)s_row)[i] = __ldg(erow8 + i);
        }
        __syncthreads();
        float ss = 0.f;
        for (int i = tid; i < dim; i += 256) {
            float v = lf_bf(s_row[i]);
            hrow[i] = v;
            ss += v * v;
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sc = rsqrtf(tot / (float)dim + a.f0);
    } else {
        float ss = 0.f;
        for (int i = tid; i < dim; i += 256) {
            float v = lf_bf(erow[i]);
            hrow[i] = v;
            ss += v * v;
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        sc = rsqrtf(tot / (float)dim + a.f0);
    }

    int n_b32 = dim >> 5;
    int64_t r_elem = (int64_t)row * dim;
    int64_t r_ds = (int64_t)row * (dim >> 4);
    bf16_t* out_bf16 = (bf16_t*)a.p4;
    int8_t* out_q8 = (int8_t*)a.p5;
    float2* out_ds = (float2*)a.p6;
    for (int b32 = wid; b32 < n_b32; b32 += 8) {
        int col = b32 * 32 + lane;
        float v = hrow[col] * sc * __ldg(norm_w + col);
        gl_warp_store_bf16_q8(v, r_elem + b32 * 32, r_ds + b32 * 2, out_bf16, out_q8, out_ds);
    }
    lf_pdl_launch();
}

// D8d. Batched `[B * W]` noise Q/K/V prep (`attn_q_norm`/`attn_k_norm` + interleaved RoPE at `slot_positions[bi] + wi`).
// p0 = qkv_or_q, p1 = k_in, p2 = v_in, p3 = qk_norms, p4 = q_out [B*W, nh*128],
// p5 = k_noise [B*W, nkv*64], p6 = v_noise [B*W, nkv*64], p7 = slot_positions (const uint32_t* [B]).
// i0 = total_m (B * W), i1 = nh, i2 = nkv, i3 = fused_qkv (0|1), i4 = block_w (W); f0 = eps, f1 = rope_base.
// `grid = [nh + nkv, B * W, 1], block = [128, 1, 1]`.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_qkv_prep_batched(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ float sm_ss[4];
    __shared__ float sm_v[128];

    int wg = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    bool fused = (a.i3 != 0);
    int block_w = a.i4;
    if (row >= m || wg >= nh + nkv || block_w <= 0) { lf_pdl_launch(); return; }

    int bi = row / block_w;
    int wi = row % block_w;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int q_dim = nh * 128;
    int kv_dim = nkv * 128;
    int qkv_stride = q_dim + 2 * kv_dim;
    const float* qk_norms = (const float*)a.p3;
    uint32_t pos = ((const uint32_t*)a.p7)[bi] + (uint32_t)wi;

    if (wg < nh) {
        int h = wg;
        const float* q_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + h * 128)
            : (((const float*)a.p0) + ((int64_t)row * nh + h) * 128);
        float qv = q_src[tid];
        float ss = lf_warp_sum(qv * qv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
        sm_v[tid] = qv * sc * __ldg(qk_norms + tid);
        __syncthreads();

        int half_d = 64;
        float q_rot;
        if (tid < half_d) {
            float x0 = sm_v[tid];
            float x1 = sm_v[tid + half_d];
            float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            q_rot = x0 * cs - x1 * sn;
        } else {
            int i = tid - half_d;
            float x0 = sm_v[i];
            float x1 = sm_v[i + half_d];
            float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            q_rot = x0 * sn + x1 * cs;
        }
        ((float*)a.p4)[((int64_t)row * nh + h) * 128 + tid] = q_rot;
    } else {
        int kh = wg - nh;
        const float* k_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + q_dim + kh * 128)
            : (((const float*)a.p1) + ((int64_t)row * nkv + kh) * 128);
        const float* v_src = fused
            ? (((const float*)a.p0) + (int64_t)row * qkv_stride + q_dim + kv_dim + kh * 128)
            : (((const float*)a.p2) + ((int64_t)row * nkv + kh) * 128);
        float kv = k_src[tid];
        float ss = lf_warp_sum(kv * kv);
        if (lane == 0) sm_ss[wid] = ss;
        __syncthreads();
        float sc = rsqrtf((sm_ss[0] + sm_ss[1] + sm_ss[2] + sm_ss[3]) * (1.f / 128.f) + a.f0);
        sm_v[tid] = kv * sc * __ldg(qk_norms + 128 + tid);
        __syncthreads();

        int half_d = 64;
        float k_rot;
        if (tid < half_d) {
            float x0 = sm_v[tid];
            float x1 = sm_v[tid + half_d];
            float freq = powf(a.f1, -(float)(2 * tid) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = x0 * cs - x1 * sn;
        } else {
            int i = tid - half_d;
            float x0 = sm_v[i];
            float x1 = sm_v[i + half_d];
            float freq = powf(a.f1, -(float)(2 * i) * (1.f / 128.f));
            float ang = (float)pos * freq;
            float sn, cs;
            __sincosf(ang, &sn, &cs);
            k_rot = x0 * sn + x1 * cs;
        }
        float vv = v_src[tid];

        int64_t h_off = ((int64_t)row * nkv + kh) * 64;
        float k_peer = __shfl_xor_sync(0xffffffffu, k_rot, 1);
        float v_peer = __shfl_xor_sync(0xffffffffu, vv, 1);
        if ((lane & 1) == 0) {
            ((uint32_t*)a.p5)[h_off + (tid >> 1)] = gl_pack_half2(k_rot, k_peer);
            ((uint32_t*)a.p6)[h_off + (tid >> 1)] = gl_pack_half2(vv, v_peer);
        }
    }
    lf_pdl_launch();
}

// D8e. Tensor-Core `HMMA.16816.F16` Multi-Slot Paged Batched DFlash-2 Attention (`W * group <= 128`):
// `grid = [B, nkv, split_k], block = [256, 1, 1]`. Each CTA `(bi, kh, sk)` loads all `W * group` noise queries
// of slot `bi` and attends strictly to slot `bi`'s committed draft KV pages `[win_start .. ctx_pos)` + slot `bi`'s
// `W` noise rows `[bi * W .. bi * W + W)` (`0` cross-slot leakage!).
// p0 = q_in [B*W, nh*128], p1 = kv_pages, p2 = page_table [n_slots, max_pages_per_slot],
// p3 = k_noise [B*W, nkv*64], p4 = v_noise [B*W, nkv*64],
// p5 = part_o [B*W*split_k*nh*128], p6 = part_ml [B*W*split_k*nh],
// p7 = slot_ids (const int32_t* [B]), p8 = slot_positions (const uint32_t* [B]).
// i0 = block_w (W), i1 = nh, i2 = nkv, i3 = win,
// i4 = causal | (layer_idx << 8) | (n_layer << 16) | (B << 24),
// i5 = split_k | (max_pages_per_slot << 16); f0 = kq_scale.
extern "C" __global__ __launch_bounds__(256, 1) void gl_df2_attn_paged_tc_part(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    struct SharedDf2Kv {
        bf16_t k[32][136];
        bf16_t v[32][136];
    };
    __shared__ __align__(128) SharedDf2Kv sm_kv;
    __shared__ __align__(16) uint32_t s_q_hi[128][32];

    int bi = (int)blockIdx.x;
    int kh = (int)blockIdx.y;
    int sk = (int)blockIdx.z;
    int block_w = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    int win = a.i3;
    bool causal = ((a.i4 & 0xFF) != 0);
    int layer_idx = (a.i4 >> 8) & 0xFF;
    int n_layer = (a.i4 >> 16) & 0xFF;
    int batch_b = (a.i4 >> 24) & 0xFF;
    int split_k = a.i5 & 0xFFFF;
    int max_pages_per_slot = (a.i5 >> 16) & 0xFFFF;
    if (bi >= batch_b || kh >= nkv || sk >= split_k || block_w <= 0 || max_pages_per_slot <= 0) {
        lf_pdl_launch();
        return;
    }

    int slot_id = ((const int32_t*)a.p7)[bi];
    uint32_t ctx_pos = ((const uint32_t*)a.p8)[bi];
    uint32_t ring_cap = (uint32_t)max_pages_per_slot * 256u;
    uint32_t win_start = (win > 0 && ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t n_ctx = ctx_pos - win_start;
    uint32_t total_k = n_ctx + (uint32_t)block_w;
    int n_tiles = (int)((total_k + 31u) >> 5);
    int active_sk = min(split_k, max(1, n_tiles));
    if (sk >= active_sk) { lf_pdl_launch(); return; }

    int group = nh / nkv;
    int total_q = block_w * group;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;

    int t_per = (n_tiles + active_sk - 1) / active_sk;
    int t_lo = sk * t_per;
    int t_hi = min(n_tiles, t_lo + t_per);

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    float* part_o = (float*)a.p5;
    float2* part_ml = (float2*)a.p6;
    int row_base = bi * block_w;

    if (t_lo >= t_hi) {
        if (t == 0) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                int qi = (r == 0) ? q_idx_a : q_idx_b;
                if (qi < total_q) {
                    int tok_i = row_base + (qi / group);
                    int head_i = kh * group + (qi % group);
                    part_ml[((int64_t)tok_i * split_k + sk) * nh + head_i] = make_float2(-INFINITY, 0.f);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    uint32_t k_lo = (uint32_t)(t_lo * 32);
    uint32_t k_hi = min(total_k - 1u, (uint32_t)(t_hi * 32 - 1));
    int q_row_a = q_idx_a / group;
    int q_row_b = q_idx_b / group;
    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2 = 0.6931471805599453094f;
    float q_sc = a.f0 * LOG2E;

    uint32_t qf_lo[4][4];
    {
        const float* q_base = ((const float*)a.p0) + (int64_t)row_base * (nh * 128);
        int q_hd_a = kh * group + (q_idx_a - q_row_a * group);
        int q_hd_b = kh * group + (q_idx_b - q_row_b * group);
        const float* qr_a = (q_idx_a < total_q) ? (q_base + ((int64_t)q_row_a * nh + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (q_base + ((int64_t)q_row_b * nh + q_hd_b) * 128) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            qf_lo[ks][0] = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
            qf_lo[ks][1] = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
            qf_lo[ks][2] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
            qf_lo[ks][3] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
        }
#pragma unroll
        for (int ks = 4; ks < 8; ++ks) {
            int d0 = 16 * ks + 2 * t;
            int d1 = d0 + 8;
            int c0 = (ks - 4) * 8 + t;
            s_q_hi[q_idx_a][c0]     = qr_a ? gl_pack_half2(qr_a[d0] * q_sc, qr_a[d0 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_b][c0]     = qr_b ? gl_pack_half2(qr_b[d0] * q_sc, qr_b[d0 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_a][c0 + 4] = qr_a ? gl_pack_half2(qr_a[d1] * q_sc, qr_a[d1 + 1] * q_sc) : 0u;
            s_q_hi[q_idx_b][c0 + 4] = qr_b ? gl_pack_half2(qr_b[d1] * q_sc, qr_b[d1 + 1] * q_sc) : 0u;
        }
    }

    const uint32_t* kv_pages = (const uint32_t*)a.p1;
    const int32_t* slot_pt = ((const int32_t*)a.p2) + (int64_t)slot_id * max_pages_per_slot;
    const uint32_t* k_noise = ((const uint32_t*)a.p3) + (int64_t)row_base * (nkv * 64);
    const uint32_t* v_noise = ((const uint32_t*)a.p4) + (int64_t)row_base * (nkv * 64);
    int64_t plane_u32 = (int64_t)256 * nkv * 64;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    for (uint32_t k0 = k_lo; k0 <= k_hi; k0 += 32u) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            uint32_t ki = k0 + (uint32_t)kr;
            if (ki <= k_hi) {
                if (ki < n_ctx) {
                    uint32_t rpos = (win_start + ki) % ring_cap;
                    int32_t phys_page = __ldg(slot_pt + (rpos >> 8));
                    if (phys_page >= 0) {
                        uint32_t in_page = rpos & 255u;
                        int64_t k_off = (((((int64_t)phys_page * n_layer + layer_idx) * 2 + 0) * 256 + in_page) * nkv + kh) * 64;
                        *(uint2*)&sm_kv.k[kr][lane * 4] = __ldg(((const uint2*)(kv_pages + k_off)) + lane);
                        *(uint2*)&sm_kv.v[kr][lane * 4] = __ldg(((const uint2*)(kv_pages + k_off + plane_u32)) + lane);
                    } else {
                        *(uint2*)&sm_kv.k[kr][lane * 4] = make_uint2(0u, 0u);
                        *(uint2*)&sm_kv.v[kr][lane * 4] = make_uint2(0u, 0u);
                    }
                } else {
                    uint32_t ni = ki - n_ctx;
                    int64_t off = ((int64_t)ni * nkv + kh) * 64;
                    *(uint2*)&sm_kv.k[kr][lane * 4] = __ldg(((const uint2*)(k_noise + off)) + lane);
                    *(uint2*)&sm_kv.v[kr][lane * 4] = __ldg(((const uint2*)(v_noise + off)) + lane);
                }
            } else {
                *(uint2*)&sm_kv.k[kr][lane * 4] = make_uint2(0u, 0u);
                *(uint2*)&sm_kv.v[kr][lane * 4] = make_uint2(0u, 0u);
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
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k, 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qf_lo[ks], b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qf_lo[ks], b[2], b[3]);
                }
            }
#pragma unroll
            for (int ks = 4; ks < 8; ++ks) {
                int c0 = (ks - 4) * 8 + t;
                uint32_t qh[4] = {
                    s_q_hi[q_idx_a][c0],     s_q_hi[q_idx_b][c0],
                    s_q_hi[q_idx_a][c0 + 4], s_q_hi[q_idx_b][c0 + 4],
                };
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    gl_ldsm4_k(b, sm_kv.k, 16 * np, 16 * ks);
                    gl_mma_f16_m16n8k16(s[2 * np], qh, b[0], b[1]);
                    gl_mma_f16_m16n8k16(s[2 * np + 1], qh, b[2], b[3]);
                }
            }

            float m_tile[2] = {-FLT_MAX, -FLT_MAX};
            bool full_interior = (q_idx_b < total_q) && (k0 + 31u <= k_hi) && (!causal || (k0 + 31u < n_ctx));
            if (full_interior) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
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
                        uint32_t ki = k0 + (uint32_t)(8 * nt + 2 * t + (c & 1));
                        int r = c >> 1;
                        int qrow = (r == 0) ? q_row_a : q_row_b;
                        bool qok = (r == 0) ? qv_a : qv_b;
                        bool valid = qok && (ki <= k_hi) && (!causal || ki < n_ctx + (uint32_t)(qrow + 1));
                        if (!valid) {
                            s[nt][c] = -FLT_MAX;
                        } else {
                            m_tile[r] = fmaxf(m_tile[r], s[nt][c]);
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
                if (m_tile[r] > M[r]) {
                    float m_new = m_tile[r];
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
                    gl_pack_half2(s[2 * kk][0], s[2 * kk][1]),
                    gl_pack_half2(s[2 * kk][2], s[2 * kk][3]),
                    gl_pack_half2(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                    gl_pack_half2(s[2 * kk + 1][2], s[2 * kk + 1][3]),
                };
#pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    uint32_t b[4];
                    gl_ldsm4_vt(b, sm_kv.v, 16 * kk, 16 * dp);
                    gl_mma_f16_m16n8k16(o[2 * dp], pa, b[0], b[1]);
                    gl_mma_f16_m16n8k16(o[2 * dp + 1], pa, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

    if (wid * 16 < total_q) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = wid * 16 + r * 8 + g;
            if (qi < total_q) {
                int tok_i = row_base + (qi / group);
                int head_i = kh * group + (qi % group);
                int64_t pidx = ((int64_t)tok_i * split_k + sk) * nh + head_i;
                if (t == 0) {
                    part_ml[pidx] = (l[r] > 0.f) ? make_float2(M[r] * LN2, l[r]) : make_float2(-INFINITY, 0.f);
                }
                float2* dst2 = (float2*)(part_o + pidx * 128);
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    dst2[4 * nt + t] = make_float2(o[nt][2 * r + 0], o[nt][2 * r + 1]);
                }
            }
        }
    }
    lf_pdl_launch();
}

// D8f. Multi-Slot Split-K Reduce for `gl_df2_attn_paged_tc_part` (`grid = [nh, B * W, 1], block = [128, 1, 1]`):
// p0 = part_o, p1 = part_ml, p5 = out_bf16, p6 = out_q8, p7 = out_ds, p8 = slot_positions (const uint32_t* [B]).
// i0 = total_m (B * W), i1 = nh, i2 = block_w (W), i3 = win, i5 = split_k.
extern "C" __global__ __launch_bounds__(128, 6) void gl_df2_attn_paged_reduce(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int block_w = a.i2;
    int win = a.i3;
    int split_k = a.i5;
    if (h >= nh || row >= m || block_w <= 0) { lf_pdl_launch(); return; }

    int bi = row / block_w;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    uint32_t ctx_pos = ((const uint32_t*)a.p8)[bi];
    uint32_t win_start = (win > 0 && ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t total_k = (ctx_pos - win_start) + (uint32_t)block_w;
    int n_tiles = (int)((total_k + 31u) >> 5);
    int active_sk = min(split_k, max(1, n_tiles));

    const float* part_o = (const float*)a.p0;
    const float2* part_ml = (const float2*)a.p1;
    float m_tot = -INFINITY;
    for (int sk = 0; sk < active_sk; ++sk) {
        float2 ml = part_ml[((int64_t)row * split_k + sk) * nh + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.f;
    float o_tot = 0.f;
    if (isfinite(m_tot)) {
        for (int sk = 0; sk < active_sk; ++sk) {
            int64_t pidx = ((int64_t)row * split_k + sk) * nh + h;
            float2 ml = part_ml[pidx];
            if (ml.y > 0.f) {
                float w = expf(ml.x - m_tot);
                l_tot += ml.y * w;
                o_tot += part_o[pidx * 128 + tid] * w;
            }
        }
    }
    float val = (l_tot > 0.f) ? (o_tot / l_tot) : 0.f;
    int64_t h_off = ((int64_t)row * nh + h) * 128;
    int64_t ds_off = ((int64_t)row * nh + h) * 8;
    gl_warp_store_bf16_q8(val, h_off + wid * 32, ds_off + wid * 2, (bf16_t*)a.p5, (int8_t*)a.p6, (float2*)a.p7);
    lf_pdl_launch();
}

// D8g. SIMT Fallback Multi-Slot Paged Batched DFlash-2 Attention (`grid = [nkv, B * W, 1], block = [128, 1, 1]`):
// Used when `W * group > 128` or `LUNATIC_NO_DF2_TC_ATTN=1`.
extern "C" __global__ __launch_bounds__(128, 4) void gl_df2_attn_paged_noncausal(const __grid_constant__ GlimmerDf2Args a) {
    lf_pdl_wait();
    __shared__ __align__(16) uint2 s_k[4][33];
    __shared__ __align__(16) uint2 s_v[4][33];

    int kh = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    int m = a.i0;
    int nh = a.i1;
    int nkv = a.i2;
    int win = a.i3;
    bool causal = ((a.i4 & 0xFF) != 0);
    int layer_idx = (a.i4 >> 8) & 0xFF;
    int n_layer = (a.i4 >> 16) & 0xFF;
    int block_w = a.i5 & 0xFFFF;
    int max_pages_per_slot = (a.i5 >> 16) & 0xFFFF;
    if (kh >= nkv || row >= m || block_w <= 0 || max_pages_per_slot <= 0) { lf_pdl_launch(); return; }

    int bi = row / block_w;
    int wi = row % block_w;
    int slot_id = ((const int32_t*)a.p9)[bi];
    uint32_t ctx_pos = ((const uint32_t*)a.p8)[bi];
    uint32_t ring_cap = (uint32_t)max_pages_per_slot * 256u;
    uint32_t win_start = (win > 0 && ctx_pos > (uint32_t)win) ? (ctx_pos - (uint32_t)win) : 0u;
    uint32_t n_ctx = ctx_pos - win_start;
    uint32_t n_noise = causal ? (uint32_t)(wi + 1) : (uint32_t)block_w;
    uint32_t total_k = n_ctx + n_noise;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group = nh / nkv;
    int row_base = bi * block_w;

    const float* q_base = (const float*)a.p0;
    const uint32_t* kv_pages = (const uint32_t*)a.p1;
    const int32_t* slot_pt = ((const int32_t*)a.p2) + (int64_t)slot_id * max_pages_per_slot;
    const uint32_t* k_noise = ((const uint32_t*)a.p3) + (int64_t)row_base * (nkv * 64);
    const uint32_t* v_noise = ((const uint32_t*)a.p4) + (int64_t)row_base * (nkv * 64);
    int64_t plane_u32 = (int64_t)256 * nkv * 64;

    for (int g_off = 0; g_off < group; g_off += 4) {
        int h = kh * group + g_off + wid;
        bool h_ok = (g_off + wid < group);
        float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
        if (h_ok) {
            float4 q4 = __ldg((const float4*)(q_base + ((int64_t)row * nh + h) * 128 + lane * 4));
            q0 = q4.x * a.f0;
            q1 = q4.y * a.f0;
            q2 = q4.z * a.f0;
            q3 = q4.w * a.f0;
        }

        float m_max = -INFINITY;
        float l_sum = 0.f;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

        for (uint32_t k_idx = 0; k_idx < total_k; k_idx += 4u) {
            uint32_t n_tile = min(4u, total_k - k_idx);
            if ((uint32_t)wid < n_tile) {
                uint32_t ki = k_idx + (uint32_t)wid;
                if (ki < n_ctx) {
                    uint32_t rpos = (win_start + ki) % ring_cap;
                    int32_t phys_page = __ldg(slot_pt + (rpos >> 8));
                    if (phys_page >= 0) {
                        uint32_t in_page = rpos & 255u;
                        int64_t k_off = (((((int64_t)phys_page * n_layer + layer_idx) * 2 + 0) * 256 + in_page) * nkv + kh) * 64;
                        s_k[wid][lane] = __ldg(((const uint2*)(kv_pages + k_off)) + lane);
                        s_v[wid][lane] = __ldg(((const uint2*)(kv_pages + k_off + plane_u32)) + lane);
                    } else {
                        s_k[wid][lane] = make_uint2(0u, 0u);
                        s_v[wid][lane] = make_uint2(0u, 0u);
                    }
                } else {
                    uint32_t ni = ki - n_ctx;
                    int64_t off = ((int64_t)ni * nkv + kh) * 64;
                    s_k[wid][lane] = __ldg(((const uint2*)(k_noise + off)) + lane);
                    s_v[wid][lane] = __ldg(((const uint2*)(v_noise + off)) + lane);
                }
            }
            __syncthreads();

            if (h_ok) {
                for (uint32_t t = 0; t < n_tile; ++t) {
                    uint2 ku = s_k[t][lane];
                    float2 k01 = gl_unpack_half2(ku.x);
                    float2 k23 = gl_unpack_half2(ku.y);
                    float score = lf_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                    float m_new = fmaxf(m_max, score);
                    float alpha = isfinite(m_max) ? expf(m_max - m_new) : 0.f;
                    float w = expf(score - m_new);
                    uint2 vu = s_v[t][lane];
                    float2 v01 = gl_unpack_half2(vu.x);
                    float2 v23 = gl_unpack_half2(vu.y);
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

        if (h_ok) {
            float inv_l = (l_sum > 0.f) ? (1.f / l_sum) : 0.f;
            float out4[4] = {a0 * inv_l, a1 * inv_l, a2 * inv_l, a3 * inv_l};
            int64_t h_off = ((int64_t)row * nh + h) * 128;
            int64_t ds_off = ((int64_t)row * nh + h) * 8;
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                int dim_idx = b32 * 32 + lane;
                int src_lane = dim_idx >> 2;
                int comp = dim_idx & 3;
                float c0 = __shfl_sync(0xffffffffu, out4[0], src_lane);
                float c1 = __shfl_sync(0xffffffffu, out4[1], src_lane);
                float c2 = __shfl_sync(0xffffffffu, out4[2], src_lane);
                float c3 = __shfl_sync(0xffffffffu, out4[3], src_lane);
                float val = (comp < 2) ? ((comp == 0) ? c0 : c1) : ((comp == 2) ? c2 : c3);
                gl_warp_store_bf16_q8(val, h_off + b32 * 32, ds_off + b32 * 2, (bf16_t*)a.p5, (int8_t*)a.p6, (float2*)a.p7);
            }
        }
    }
    lf_pdl_launch();
}
