// Neutrino-2 CUDA kernels (`crates/cuda/src/neutrino.rs`).
//
// FP32 accumulation, deterministic per-row reduction order independent of batch size
// (so M=1 decode, EAGLE3 verification, prefill chunks and checkpoint restore agree).
// Fused packed (cyclic 4–8 bit) expert payloads are decoded inline; NF5 `k`/`v` weights
// stay packed and decode inline.
#include "common.cuh"

#define NEU_D 2304
#define NEU_HALF 1152
#define NEU_STRIDE 9216
#define NEU_VOCAB 200058
#define NEU_WINNERS 6256
#define NEU_CONV_ROWS 16
#define NEU_HISTORY_SIZE (48 * 6656 * 3)
#define NEU_VISIT_HISTORY (6656 * 3)

namespace {

struct alignas(8) h4 {
    __half x, y, z, w;
};

LF_DEV float4 h4_to_f4(h4 v) {
    float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}
LF_DEV h4 load_h4(const void* p) { return *reinterpret_cast<const h4*>(p); }
LF_DEV h4 ld4(const void* p) { return *reinterpret_cast<const h4*>(p); }
// Streaming (evict-first) loads for the large one-shot packed weight payloads.
LF_DEV uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
LF_DEV uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
LF_DEV uint32_t ld_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
LF_DEV uint32_t ld_cs_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
LF_DEV float dot4f(float4 a, float4 b) {
    float s = a.x * b.x;
    s += a.y * b.y;
    s += a.z * b.z;
    s += a.w * b.w;
    return s;
}
LF_DEV float dot4(h4 a, h4 b) { return dot4f(h4_to_f4(a), h4_to_f4(b)); }
LF_DEV float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
LF_DEV float warp_sum4(float v) {
    unsigned m = __activemask();
    v += __shfl_xor_sync(m, v, 1);
    v += __shfl_xor_sync(m, v, 2);
    return v;
}
LF_DEV float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
LF_DEV float warp_min(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
// Block-wide sum over 8 warps (`blockDim.x == 256`), broadcast to all threads.
LF_DEV float warp_max_i(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
LF_DEV int warp_min_i2(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int u = __shfl_xor_sync(0xffffffffu, v, off);
        v = min(v, u);
    }
    return v;
}
LF_DEV int warp_min_int(int v) {
    return warp_min_i2(v);
}

LF_DEV float block_sum8(float v, float* red) {
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float t = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) t += red[i];
    return t;
}
// Block-wide sum over 4 warps (`blockDim.x == 128`) or 2 warps.
LF_DEV float block_sum_n(float v, float* red, int nw) {
    int tid = threadIdx.x;
    v = warp_sum(v);
    if ((tid & 31) == 0) red[tid >> 5] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

__device__ const float NEU_NF4[16] = {-2.732589483f, -2.069017172f, -1.618046403f, -1.256231189f,
                                      -0.942340493f, -0.656759083f, -0.388048291f, -0.128395006f,
                                      0.128395006f,  0.388048291f,  0.656759083f,  0.942340493f,
                                      1.256231189f,  1.618046403f,  2.069017172f,  2.732589483f};
__device__ const float NEU_NF3[8] = {-2.151945591f, -1.343909264f, -0.756005287f, -0.245094195f,
                                     0.245094195f,  0.756005287f,  1.343909264f,  2.151945591f};
__device__ const float NEU_NF5[16] = {0.065979f,  0.19836426f, 0.3317871f,  0.46728516f,
                                      0.60546875f, 0.7480469f,  0.8955078f,  1.0498047f,
                                      1.2128906f, 1.3876953f,  1.5771484f,  1.7880859f,
                                      2.0292969f, 2.3183594f,  2.6914062f,  3.2617188f};

// Minimal trellis: 16-bit state -> expanded LUT code (low 12 bits index, bits 12..15 signs).
LF_DEV uint32_t neu_code(uint32_t st) {
    uint32_t v = st & 0xFFFFu;
    v ^= v >> 8;
    v = (v * 34997u) & 0xFFFFu;
    v ^= v >> 7;
    v = (v * 56109u) & 0xFFFFu;
    v ^= v >> 9;
    return (v & 1023u) | ((v >> 14) << 10) | ((v & 15360u) << 2);
}

// Shared 16-entry sign-mask table for the half4 LUT (`raw.x ^= m.x; raw.y ^= m.y`).
LF_DEV void init_sign_table(uint2* sh_sign, int tid) {
    if (tid < 16) {
        uint32_t s = (uint32_t)tid;
        uint32_t m0 = ((s & 1u) << 15) | ((s & 2u) << 30);
        uint32_t m1 = ((s & 4u) << 13) | ((s & 8u) << 28);
        sh_sign[tid] = make_uint2(m0, m1);
    }
}
LF_DEV float4 decode_lut(const __half* book, const uint2* sh_sign, uint32_t code) {
    uint2 raw = __ldg(reinterpret_cast<const uint2*>(book) + (code & 4095u));
    uint2 m = sh_sign[code >> 12];
    raw.x ^= m.x;
    raw.y ^= m.y;
    return h4_to_f4(*reinterpret_cast<const h4*>(&raw));
}

template <typename Fn>
LF_DEV void fused_block_apply(const uint8_t* group_base, uint32_t rate, uint32_t lane, uint32_t tile,
                              uint32_t blk, Fn fn) {
    uint32_t prev_blk = blk == 0 ? 8u : blk - 1u;
    const uint8_t* tbase = group_base + (size_t)tile * (576u * rate);
    const uint8_t* s = tbase + (size_t)blk * (64u * rate);
    const uint8_t* sp = tbase + (size_t)prev_blk * (64u * rate);
    if (rate == 4u) {
        uint2 p03 = ld_cs_u2(s + lane * 8u);
        uint32_t st = ld_cs_u16(sp + lane * 8u + 4u);
        uint32_t w = p03.x;
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            st = (st << 4) | (w >> 28);
            w <<= 4;
            fn(j, neu_code(st));
        }
        w = p03.y;
#pragma unroll
        for (uint32_t j = 8; j < 16; ++j) {
            st = (st << 4) | (w >> 28);
            w <<= 4;
            fn(j, neu_code(st));
        }
    } else if (rate == 8u) {
        uint4 p07 = ld_cs_u4(s + lane * 16u);
        uint32_t st = ld_cs_u16(sp + lane * 16u + 12u);
        uint32_t ws[4] = {p07.x, p07.y, p07.z, p07.w};
#pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            uint32_t w = ws[q];
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                fn(q * 4 + j, neu_code(st));
            }
        }
    } else {
        uint2 p03 = ld_cs_u2(s + lane * 8u);
        uint64_t b0 = ((uint64_t)p03.x << 32) | (uint64_t)p03.y;
        uint64_t b1;
        uint32_t st;
        if (rate == 5u) {
            uint32_t p4 = ld_cs_u16(s + 256u + lane * 2u);
            st = ld_cs_u16(sp + 256u + lane * 2u);
            b1 = (b0 << 40) | ((uint64_t)p4 << 24);
        } else if (rate == 6u) {
            uint32_t p45 = ld_cs_u32(s + 256u + lane * 4u);
            st = ld_cs_u16(sp + 256u + lane * 4u);
            b1 = (b0 << 48) | ((uint64_t)p45 << 16);
        } else {
            uint32_t p45 = ld_cs_u32(s + 256u + lane * 4u);
            uint32_t p6 = ld_cs_u16(s + 384u + lane * 2u);
            st = ld_cs_u16(sp + 384u + lane * 2u);
            b1 = (b0 << 56) | ((uint64_t)p45 << 24) | ((uint64_t)p6 << 8);
        }
        uint32_t rsh = 64u - rate;
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            st = (st << rate) | (uint32_t)(b0 >> rsh);
            b0 <<= rate;
            fn(j, neu_code(st));
        }
#pragma unroll
        for (uint32_t j = 8; j < 16; ++j) {
            st = (st << rate) | (uint32_t)(b1 >> rsh);
            b1 <<= rate;
            fn(j, neu_code(st));
        }
    }
}

LF_DEV const uint8_t* expert_group_base(const uint8_t* pay, const uint32_t* meta, uint32_t expert,
                                        int kind, uint32_t row_group) {
    uint32_t rate = meta[expert * 4 + kind];
    uint32_t start = meta[expert * 4 + 2 + kind];
    uint32_t tiles = kind == 0 ? 4u : 2u;
    return pay + start + (size_t)(row_group * tiles) * (576u * rate);
}

LF_DEV void store_history(float* h, float3 state) {
    h[0] = state.x;
    h[1] = state.y;
    h[2] = state.z;
}
LF_DEV void snapshot_history(float* h, float3 state, uint32_t row, uint32_t flags) {
    uint32_t interval = flags >> 16;
    if (interval && row + 1 < (flags & 65535u) && (row + 1) % interval == 0)
        store_history(h + (size_t)((row + 1) / interval) * NEU_HISTORY_SIZE, state);
}

} // namespace

// ================================================================ Arg mirrors
// (generated to match `crates/cuda/src/params.rs`; keep `static_assert`s in sync.)
struct NeuExpandArgs {
    uint64_t src; uint64_t meta; uint64_t dst;
    int32_t tiles; int32_t kind; int32_t head; int32_t _pad;
};
static_assert(sizeof(NeuExpandArgs) == 40, "NeuExpandArgs ABI mismatch");
struct NeuDepthArgs {
    uint64_t cur; uint64_t blocks; uint64_t q; uint64_t out;
    int32_t n_blocks; int32_t q_group; int32_t store; int32_t rows; int32_t groups;
};
static_assert(sizeof(NeuDepthArgs) == 56, "NeuDepthArgs ABI mismatch");
struct NeuRotateArgs {
    uint64_t x; uint64_t norm; uint64_t signs; uint64_t q; uint64_t rot; uint64_t normed;
    uint64_t rw;
    int32_t size; int32_t multi; int32_t down; int32_t rows; int32_t norm_rows; int32_t _pad;
};
static_assert(sizeof(NeuRotateArgs) == 80, "NeuRotateArgs ABI mismatch");
struct NeuRotOutArgs {
    uint64_t x; uint64_t sg; uint64_t q; uint64_t y; int32_t rows; int32_t out_f32;
};
static_assert(sizeof(NeuRotOutArgs) == 40, "NeuRotOutArgs ABI mismatch");
struct NeuNf4Args {
    uint64_t pay; uint64_t sc; uint64_t x; uint64_t y;
    int32_t k_groups; int32_t x_off_h4; int32_t x_row_stride_h4; int32_t out_row_stride;
    int32_t out_off; int32_t n_rows; int32_t rows; int32_t _pad;
};
static_assert(sizeof(NeuNf4Args) == 64, "NeuNf4Args ABI mismatch");
struct NeuNf3Args {
    uint64_t pay; uint64_t sc; uint64_t x; uint64_t y;
    int32_t k_groups; int32_t x_off_h4; int32_t x_row_stride_h4; int32_t out_row_stride;
    int32_t out_off; int32_t n_rows; int32_t rows; int32_t _pad;
};
static_assert(sizeof(NeuNf3Args) == 64, "NeuNf3Args ABI mismatch");
struct NeuNf5Args {
    uint64_t pay; uint64_t sc; uint64_t x; uint64_t y;
    int32_t x_off_h4; int32_t x_row_stride_h4; int32_t out_row_stride; int32_t out_off;
    int32_t n_rows; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuNf5Args) == 64, "NeuNf5Args ABI mismatch");
struct NeuDenseArgs {
    uint64_t w; uint64_t x; uint64_t y;
    int32_t k; int32_t x_off; int32_t x_row_stride; int32_t y_row_stride;
    int32_t y_off; int32_t n_rows; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuDenseArgs) == 64, "NeuDenseArgs ABI mismatch");
struct NeuCorrectionArgs {
    uint64_t w; uint64_t x; uint64_t y;
    int32_t rank; int32_t x_row_stride; int32_t y_row_stride; int32_t y_off;
    int32_t n_rows; int32_t rows; int32_t _pad; int32_t _pad2; int32_t _pad3;
};
static_assert(sizeof(NeuCorrectionArgs) == 64, "NeuCorrectionArgs ABI mismatch");
struct NeuNormPairArgs {
    uint64_t a; uint64_t b; uint64_t z;
    int32_t a_off; int32_t b_off; int32_t reuse; int32_t rows; int32_t _pad;
};
static_assert(sizeof(NeuNormPairArgs) == 48, "NeuNormPairArgs ABI mismatch");
struct NeuMsgGateArgs {
    uint64_t gain; uint64_t forget; uint64_t low; uint64_t mixed; uint64_t msg; uint64_t out;
    int32_t x_ch; int32_t y_ch; int32_t z_ch; int32_t rows;
};
static_assert(sizeof(NeuMsgGateArgs) == 64, "NeuMsgGateArgs ABI mismatch");
struct NeuResidualArgs {
    uint64_t x; uint64_t rw; uint64_t w; uint64_t history; uint64_t res; uint64_t out;
    int32_t hist_off; int32_t mixed; int32_t has_res; int32_t rows; int32_t interval;
};
static_assert(sizeof(NeuResidualArgs) == 72, "NeuResidualArgs ABI mismatch");
struct NeuUpdateKvArgs {
    uint64_t k; uint64_t v; uint64_t kw; uint64_t vw; uint64_t dynp; uint64_t history;
    uint64_t kv; uint64_t pos;
    int32_t hist_off; int32_t global; int32_t ring; int32_t rows; int32_t interval;
    int32_t head_base; int32_t shard; int32_t _pad;
};
static_assert(sizeof(NeuUpdateKvArgs) == 96, "NeuUpdateKvArgs ABI mismatch");
struct NeuAttnDecArgs {
    uint64_t q; uint64_t rel; uint64_t gate; uint64_t extra; uint64_t qscale; uint64_t rscale;
    uint64_t rproj; uint64_t cache; uint64_t pos; uint64_t y; uint64_t part;
    int32_t ring; int32_t global; int32_t n_splits; int32_t row; int32_t q_pos; int32_t single;
    int32_t head_base; int32_t kv_heads;
};
static_assert(sizeof(NeuAttnDecArgs) == 120, "NeuAttnDecArgs ABI mismatch");
struct NeuAttnPreArgs {
    uint64_t q; uint64_t rel; uint64_t gate; uint64_t extra; uint64_t qscale; uint64_t rscale;
    uint64_t rproj; uint64_t cache; uint64_t pos; uint64_t y;
    int32_t ring; int32_t global; int32_t rows; int32_t head_base; int32_t kv_heads; int32_t _pad;
};
static_assert(sizeof(NeuAttnPreArgs) == 104, "NeuAttnPreArgs ABI mismatch");
struct NeuExpertGemvArgs {
    uint64_t pay; uint64_t meta; uint64_t al; uint64_t ids; uint64_t x; uint64_t out; uint64_t book;
    int32_t n_slots; int32_t x_token_stride; int32_t x_route_stride; int32_t x_off; int32_t kind;
    int32_t n_experts;
};
static_assert(sizeof(NeuExpertGemvArgs) == 80, "NeuExpertGemvArgs ABI mismatch");
struct NeuExpertGemmArgs {
    uint64_t pay; uint64_t meta; uint64_t al; uint64_t slots; uint64_t group_expert;
    uint64_t group_len; uint64_t x; uint64_t out; uint64_t book;
    int32_t n_groups; int32_t x_token_stride; int32_t x_route_stride; int32_t x_off;
    int32_t kind; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuExpertGemmArgs) == 104, "NeuExpertGemmArgs ABI mismatch");
struct NeuRouteArgs {
    uint64_t scores; uint64_t bias; uint64_t ids; uint64_t rw;
    int32_t layer; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuRouteArgs) == 48, "NeuRouteArgs ABI mismatch");
struct NeuLinkArgs {
    uint64_t ids; uint64_t slots; uint64_t group_expert; uint64_t group_len; uint64_t n_groups_out;
    int32_t rows; int32_t max_groups;
};
static_assert(sizeof(NeuLinkArgs) == 48, "NeuLinkArgs ABI mismatch");
struct NeuTailArgs {
    uint64_t pay; uint64_t al; uint64_t x; uint64_t book; uint64_t y;
    int32_t x_off_h4; int32_t x_row_stride_h4; int32_t out_row_stride; int32_t out_off;
    int32_t n_rows; int32_t rows;
};
static_assert(sizeof(NeuTailArgs) == 64, "NeuTailArgs ABI mismatch");
struct NeuUnpermuteArgs {
    uint64_t logits; uint64_t perm; uint64_t result; uint64_t candidates;
    int32_t logits_stride; int32_t rows; int32_t write_scores; int32_t _pad;
};
static_assert(sizeof(NeuUnpermuteArgs) == 48, "NeuUnpermuteArgs ABI mismatch");
struct NeuCopyArgs {
    uint64_t src; uint64_t dst; int32_t n; int32_t src_off; int32_t dst_off; int32_t rows;
    int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuCopyArgs) == 40, "NeuCopyArgs ABI mismatch");
struct NeuTapArgs {
    uint64_t x; uint64_t taps; int32_t tap; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuTapArgs) == 32, "NeuTapArgs ABI mismatch");
struct NeuFuseArgs {
    uint64_t taps; uint64_t tap_norms; uint64_t mix; uint64_t y;
    int32_t rows; int32_t _pad; int32_t _pad2; int32_t _pad3;
};
static_assert(sizeof(NeuFuseArgs) == 48, "NeuFuseArgs ABI mismatch");
struct NeuDraftNormArgs {
    uint64_t x; uint64_t w; uint64_t y; uint64_t base; uint64_t pos;
    int32_t ch; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuDraftNormArgs) == 56, "NeuDraftNormArgs ABI mismatch");
struct NeuDraftInputArgs {
    uint64_t emb; uint64_t base; uint64_t bias; uint64_t gt; uint64_t gr; uint64_t rn;
    uint64_t h; uint64_t step;
    int32_t rows; int32_t _pad; int32_t _pad2; int32_t _pad3;
};
static_assert(sizeof(NeuDraftInputArgs) == 80, "NeuDraftInputArgs ABI mismatch");
struct NeuDraftKvArgs {
    uint64_t k; uint64_t v; uint64_t nw; uint64_t kv; uint64_t step; uint64_t q; uint64_t qw;
    uint64_t query;
    int32_t ctx_win; int32_t chain; int32_t rows; int32_t _pad;
};
static_assert(sizeof(NeuDraftKvArgs) == 80, "NeuDraftKvArgs ABI mismatch");
struct NeuDraftAttnArgs {
    uint64_t q; uint64_t ctx; uint64_t chain; uint64_t step; uint64_t y;
    int32_t win; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuDraftAttnArgs) == 56, "NeuDraftAttnArgs ABI mismatch");
struct NeuDraftAddArgs {
    uint64_t v; uint64_t h; int32_t n; int32_t rows; int32_t v_row_stride; int32_t h_row_stride;
};
static_assert(sizeof(NeuDraftAddArgs) == 32, "NeuDraftAddArgs ABI mismatch");
struct NeuDraftSiluArgs {
    uint64_t x; uint64_t u; uint64_t y; int32_t n; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuDraftSiluArgs) == 40, "NeuDraftSiluArgs ABI mismatch");
struct NeuDraftPickArgs {
    uint64_t x; uint64_t ids; uint64_t y; int32_t n; int32_t _pad; int32_t _pad2; int32_t _pad3;
};
static_assert(sizeof(NeuDraftPickArgs) == 40, "NeuDraftPickArgs ABI mismatch");
struct NeuRestoreArgs {
    uint64_t h; uint64_t step; int32_t snapshot_stride; int32_t rows; int32_t _pad; int32_t _pad2;
};
static_assert(sizeof(NeuRestoreArgs) == 32, "NeuRestoreArgs ABI mismatch");


struct NeuXchgArgs {
    uint64_t state; uint64_t src; uint64_t dst; uint64_t peer_inbox; uint64_t local_inbox;
    uint64_t remote_flag; uint64_t local_flag; uint64_t pack; uint64_t peer_inbox_host;
    int32_t elems; int32_t d; int32_t src_off; int32_t dst_off; int32_t add_local;
    int32_t row_stride; int32_t slot_stride; int32_t sync_idx;
    int32_t syncs_per_step; int32_t rows;
};
static_assert(sizeof(NeuXchgArgs) == 112, "NeuXchgArgs ABI mismatch");
struct NeuAddRowsArgs {
    uint64_t a; uint64_t b; uint64_t dst; int32_t n; int32_t stride; int32_t rows; int32_t _pad;
};
static_assert(sizeof(NeuAddRowsArgs) == 40, "NeuAddRowsArgs ABI mismatch");

struct NeuAttnProjArgs {
    uint64_t x;
    uint64_t pay[5];
    uint64_t sc[5];
    uint64_t out[5];
    int32_t x_row_stride_h4;
    int32_t out_row_stride;
    int32_t rows;
    int32_t k_groups;
    int32_t x_off[5];
    int32_t out_off[5];
    int32_t n_rows[5];
    int32_t kind[5];
    int32_t _pad;
};
static_assert(sizeof(NeuAttnProjArgs) == 232, "NeuAttnProjArgs ABI mismatch");
struct NeuGateRouteArgs {
    uint64_t w; uint64_t x; uint64_t bias; uint64_t ids; uint64_t rw; uint64_t scores;
    uint64_t counters; int32_t layer; int32_t rows; int32_t tp_rank; int32_t _pad;
};
static_assert(sizeof(NeuGateRouteArgs) == 72, "NeuGateRouteArgs ABI mismatch");

// ================================================================ Reference expander (tests)
LF_KERNEL(neu_expand, NeuExpandArgs) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t lane = i % 32u, j = (i / 32u) % 144u, tile = i / (32u * 144u);
    uint32_t expert = tile / (72u * (uint32_t)a.tiles);
    uint4 m = reinterpret_cast<const uint4*>(a.meta)[a.head ? 0 : expert];
    uint32_t r = a.kind == 0 ? m.x : m.y;
    uint32_t b = j / 16u, k = j % 16u;
    uint32_t start = (a.kind == 0 ? m.z : m.w) +
                     (a.head ? tile : tile % (72u * (uint32_t)a.tiles)) * 576u * r;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(a.src) + start;
    uint32_t shift = k * r % 32u;
    uint32_t buf = 0;
    for (int q = -1; q <= 1; q++) {
        int bit = (int)((j % 16u) * r) + q * 16;
        int block = (int)b;
        if (bit < 0) {
            block = (block + 8) % 9;
            bit += 16 * (int)r;
        }
        if (bit >= (int)(16u * r)) {
            block = (block + 1) % 9;
            bit -= 16 * (int)r;
        }
        uint32_t part = (uint32_t)bit / 16u;
        const uint8_t* s = base + (size_t)block * 64u * r;
        uint32_t at;
        if (r == 8u)
            at = lane * 16u + 2u * (part ^ 1u);
        else if (part < 4u)
            at = lane * 8u + 2u * (part ^ 1u);
        else if (part == r - 1u && (r & 1u))
            at = (r - 1u) * 64u + 2u * lane;
        else
            at = 256u + lane * 4u + 2u * ((part - 4u) ^ 1u);
        buf = (buf << 16) | (uint32_t)s[at] | ((uint32_t)s[at + 1] << 8);
        if (q == 0 && (shift % 16u) + r <= 16u) break;
    }
    uint16_t v = (uint16_t)(buf >> ((32u - ((shift % 16u) + r)) % 16u));
    v = (uint16_t)((v ^ (v >> 8)) * 34997u);
    v = (uint16_t)((v ^ (v >> 7)) * 56109u);
    uint32_t code = (uint32_t)(v ^ (v >> 9));
    uint32_t dst = ((i / 128u) * 32u + lane) * 4u + (j % 4u);
    reinterpret_cast<uint16_t*>(a.dst)[dst] =
        (uint16_t)((code & 1023u) | ((code >> 14) << 10) | ((code & 15360u) << 2));
}

// ================================================================ Depth mixer
LF_KERNEL(neu_depth, NeuDepthArgs) {
    const int row = blockIdx.y;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int stride = (int)blockDim.x;
    const int D4 = NEU_D / 4; // 576
    __shared__ float red[16];
    __shared__ float wk[16][5];
    __shared__ float wts[6];
    const float4* cur4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.cur) + (size_t)row * NEU_STRIDE);
    const float4* blocks4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.blocks) + (size_t)row * NEU_STRIDE);
    float4* out4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(a.out) + (size_t)row * NEU_STRIDE);
    const float4* q4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.q) + (size_t)(a.q_group + g) * NEU_D);
    const int nw = stride >> 5;
    float ss = 0.f;
    for (int i = tid; i < D4; i += stride) {
        float4 v = cur4[i];
        ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    float ws = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ws;
    __syncthreads();
    float st = 0.f;
    for (int i = 0; i < nw; ++i) st += red[i];
    float scale = rsqrtf(st / (float)NEU_D + 1e-6f);
    if (a.store) {
        for (int j = tid; j < NEU_D; j += stride) {
            float v = reinterpret_cast<const float*>(cur4)[j];
            reinterpret_cast<float*>(out4)[a.store - 1 + j] = v * scale;
        }
        return;
    }
    const int nb = a.n_blocks;
    float acc[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = tid; i < D4; i += stride) {
        float4 qv = q4[i];
        acc[nb] += dot4f(qv, cur4[i]);
        for (int k = 0; k < nb; ++k) acc[k] += dot4f(qv, blocks4[(size_t)k * D4 + i]);
    }
    for (int k = 0; k <= nb; ++k) {
        float v = warp_sum(acc[k]);
        if ((tid & 31) == 0) wk[tid >> 5][k] = v;
    }
    __syncthreads();
    if (tid == 0) {
        float sc[5];
        for (int k = 0; k <= nb; ++k) {
            float v = 0.f;
            for (int w = 0; w < nw; ++w) v += wk[w][k];
            sc[k] = v * (k == nb ? scale : 1.f) / 48.f;
        }
        float mx = sc[0];
        for (int k = 1; k <= nb; ++k) mx = fmaxf(mx, sc[k]);
        float den = 0.f;
        for (int k = 0; k <= nb; ++k) {
            wts[k] = expf(sc[k] - mx);
            den += wts[k];
        }
        wts[5] = 1.f / den;
    }
    __syncthreads();
    float4* outg = out4 + (size_t)g * D4;
    const float wn = wts[nb] * scale;
    const float inv = wts[5];
    for (int i = tid; i < D4; i += stride) {
        float4 v = cur4[i];
        float4 r = make_float4(v.x * wn, v.y * wn, v.z * wn, v.w * wn);
        for (int k = 0; k < nb; ++k) {
            float4 bl = blocks4[(size_t)k * D4 + i];
            float wk_ = wts[k];
            r.x += bl.x * wk_;
            r.y += bl.y * wk_;
            r.z += bl.z * wk_;
            r.w += bl.w * wk_;
        }
        outg[i] = make_float4(r.x * inv, r.y * inv, r.z * inv, r.w * inv);
    }
}

// ================================================================ Rotate (up / down)
LF_DEV void fwht_in_warp(float& v, int lane) {
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float u = __shfl_xor_sync(0xffffffffu, v, s);
        v = u + ((lane & s) ? -v : v);
    }
}

LF_KERNEL(neu_rotate, NeuRotateArgs) {
    const int row = blockIdx.y;
    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int size = a.size;
    const int group_row = g / 9;
    const int k = g % 9;
    if (!a.down) {
        const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row * NEU_STRIDE +
                         (size_t)group_row * NEU_D;
        const float* norm = reinterpret_cast<const float*>(a.norm) +
                            (size_t)(a.norm_rows ? group_row : 0) * NEU_D;
        const float* signs = reinterpret_cast<const float*>(a.signs);
        const float* q = reinterpret_cast<const float*>(a.q);
        float* normed = reinterpret_cast<float*>(a.normed) + (size_t)row * NEU_STRIDE +
                        (size_t)group_row * NEU_D;
        __half* rot = reinterpret_cast<__half*>(a.rot) + (size_t)row * NEU_STRIDE +
                      (size_t)group_row * NEU_D;
        __shared__ float red[8];
        __shared__ float sh[256];
        const int t = tid; // 0..255
        float xj[9];
        float ss = 0.f;
#pragma unroll
        for (int h = 0; h < 9; ++h) {
            float v = x[h * 256 + t];
            xj[h] = v;
            ss += v * v;
        }
        float total = block_sum8(ss, red);
        float scale = rsqrtf(total / (float)NEU_D + 1e-6f);
        float v = 0.f;
#pragma unroll 9
        for (int h = 0; h < 9; ++h) {
            int j = h * size + t;
            float av = xj[h] * scale * norm[j];
            if (h == k) normed[j] = av;
            v = fmaf(av * signs[j], q[k * 9 + h], v);
        }
        fwht_in_warp(v, t & 31);
        sh[t] = v;
        __syncthreads();
        const int wself = t >> 5; // 0..7
        const int lane = t & 31;
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sv = sh[w * 32 + lane];
            acc += (__popc(w & wself) & 1) ? -sv : sv;
        }
        rot[k * 256 + t] = __float2half(acc * rsqrtf((float)size));
    } else {
        // 512 threads: 4 h-groups x 128 t (2-3 h terms each) then a shared 4-way reduce.
        const int t = tid & 127;
        const int hg = tid >> 7; // 0..3
        const float* gu = reinterpret_cast<const float*>(a.x) + (size_t)row * (8 * NEU_D) +
                          (size_t)group_row * NEU_D;
        const float* signs = reinterpret_cast<const float*>(a.signs);
        const float* q = reinterpret_cast<const float*>(a.q);
        __half* rot = reinterpret_cast<__half*>(a.rot) + (size_t)row * NEU_STRIDE +
                      (size_t)group_row * NEU_HALF;
        __shared__ float sh[128];
        __shared__ float part[4][128];
        if (a.rw != 0ull &&
            reinterpret_cast<const float*>(a.rw)[(size_t)row * 8 + group_row] == 0.f) {
            if (hg == 0) rot[k * 128 + t] = __float2half(0.f);
            return;
        }
        float v = 0.f;
        for (int h = hg; h < 9; h += 4) {
            int j = h * 128 + t;
            float av = gu[j];
            av = 100.f * tanhf(av * 0.25f) * tanhf(gu[j + NEU_HALF] * 0.04f) / (1.f + expf(-av));
            v = fmaf(av * signs[j], q[k * 9 + h], v);
        }
        part[hg][t] = v;
        __syncthreads();
        if (hg == 0) {
            float vv = (part[0][t] + part[1][t]) + (part[2][t] + part[3][t]);
            // remap: 512-block layout -> 128 t in the first 4 warps
            fwht_in_warp(vv, t & 31);
            sh[t] = vv;
            __syncthreads();
            const int wself = t >> 5; // 0..3
            const int lane = t & 31;
            float acc = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float sv = sh[w * 32 + lane];
                acc += (__popc(w & wself) & 1) ? -sv : sv;
            }
            rot[k * 128 + t] = __float2half(acc * rsqrtf((float)size));
        } else {
            // Participate in the inner __syncthreads in lockstep.
            __syncthreads();
        }
    }
}

// ================================================================ RotateOutput (att -> rot)
LF_KERNEL(neu_rotate_out, NeuRotOutArgs) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int t = threadIdx.x; // 0..255
    const int wself = t >> 5, lane = t & 31;
    __shared__ float sh[4][8][32];
    const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row * NEU_STRIDE;
    const float* sg = reinterpret_cast<const float*>(a.sg);
    const float* q = reinterpret_cast<const float*>(a.q);
    __half* y = reinterpret_cast<__half*>(a.y) + (size_t)row * NEU_STRIDE;
    float a4[4];
    for (int h = 0; h < 4; ++h) {
        int z = t + h * 256;
        float v = 0.f;
#pragma unroll
        for (int b = 0; b < 3; ++b) v = fmaf(q[3 * g + b] * sg[b * 1024 + z], x[b * 1024 + z], v);
        fwht_in_warp(v, lane);
        sh[h][wself][lane] = v;
    }
    __syncthreads();
    float ah[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float acc = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sv = sh[h][w][lane];
            acc += (__popc(w & wself) & 1) ? -sv : sv;
        }
        ah[h] = acc;
    }
    if (a.out_f32) {
        float* yf = reinterpret_cast<float*>(a.y) + (size_t)row * NEU_STRIDE;
#pragma unroll
        for (int hp = 0; hp < 4; ++hp) {
            float v = ah[0] + ((hp & 1) ? -ah[1] : ah[1]) + ((hp & 2) ? -ah[2] : ah[2]) +
                      ((hp == 1 || hp == 2) ? -ah[3] : ah[3]);
            yf[g * 1024 + hp * 256 + t] = v / 32.f;
        }
        return;
    }
#pragma unroll
    for (int hp = 0; hp < 4; ++hp) {
        float v = ah[0] + ((hp & 1) ? -ah[1] : ah[1]) + ((hp & 2) ? -ah[2] : ah[2]) +
                  ((hp == 1 || hp == 2) ? -ah[3] : ah[3]);
        y[g * 1024 + hp * 256 + t] = __float2half(v / 32.f);
    }
}

// ================================================================ NF4 linear
LF_DEV void nf4_table_init(float* sh_nf4, int tid) {
    if (tid < 16) sh_nf4[tid] = NEU_NF4[tid];
}

// Single-token decode (rows == 1): block 512 (4 chunks x 4 splits), grid (n_rows/32, 1).
LF_KERNEL(neu_nf4, NeuNf4Args) {
    const int rg = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int nw = blockDim.x >> 5;
    const int splits = nw >> 2;
    const int lane = tid & 31;
    const int chunk = warp & 3;
    const int split = warp >> 2;
    const int n_groups = a.n_rows / 32;
    if (rg >= n_groups) return;
    const int t0 = blockIdx.y * 32;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf4[16];
    __shared__ float red[8][4][32];
    nf4_table_init(sh_nf4, tid);
    __syncthreads();
    const __half* xrow = x + (size_t)t0 * a.x_row_stride_h4 * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 2
    for (int cg = split; cg < a.k_groups; cg += splits) {
        uint32_t group = (uint32_t)rg * a.k_groups + cg;
        uint4 u = ld_cs_u4(pay + (size_t)group * 128 + chunk * 32 + lane);
        const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
        const uint32_t words[4] = {u.x, u.y, u.z, u.w};
        const __half* xb = xrow + (size_t)(a.x_off_h4 + cg * 32 + chunk * 8) * 4;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t b = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
            float4 wt = make_float4(sh_nf4[b & 15], sh_nf4[(b >> 4) & 15], sh_nf4[(b >> 8) & 15],
                                    sh_nf4[(b >> 12) & 15]);
            h4 xv = ld4(xb + k * 4);
            float4 xf = h4_to_f4(xv);
            g0 = fmaf(wt.x, xf.x, g0);
            g1 = fmaf(wt.y, xf.y, g1);
            g2 = fmaf(wt.z, xf.z, g2);
            g3 = fmaf(wt.w, xf.w, g3);
        }
        a0 += s * g0;
        a1 += s * g1;
        a2 += s * g2;
        a3 += s * g3;
    }
    red[split][chunk][lane] = (a0 + a1) + (a2 + a3);
    __syncthreads();
    if (split == 0 && chunk == 0) {
        float t0s = 0.f, t1s = 0.f, t2s = 0.f, t3s = 0.f;
#pragma unroll
        for (int sp2 = 0; sp2 < 8; ++sp2) {
            if (sp2 < splits) {
                t0s += red[sp2][0][lane];
                t1s += red[sp2][1][lane];
                t2s += red[sp2][2][lane];
                t3s += red[sp2][3][lane];
            }
        }
        y[(size_t)t0 * a.out_row_stride + a.out_off + rg * 32 + lane] = ((t0s + t1s) + t2s) + t3s;
    }
}

// Multi-token path (verify / prefill): block 512 (4 chunks x 4 splits), token phases of 8.
LF_KERNEL(neu_nf4_multi, NeuNf4Args) {
    const int rg = blockIdx.x;
    const int tile = blockIdx.y;
    const int tid = threadIdx.x; // 0..511
    const int tw = tid >> 5;     // 0..15
    const int chunk = tw & 3;
    const int split = tw >> 2;
    const int lane = tid & 31;
    const int n_groups = a.n_rows / 32;
    if (rg >= n_groups) return;
    const int t0 = tile * 32;
    const int ntok = min(32, a.rows - t0);
    if (ntok <= 0) return;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf4[16];
    __shared__ float red[4][4][32][8];
    nf4_table_init(sh_nf4, tid);
    __syncthreads();
    int nph = (ntok + 7) / 8;
    // Process token phases of 8 so accumulators stay in registers (8 per thread).
    for (int ph = 0; ph < nph; ++ph) {
        const int tb = ph * 8;
        const int tc = min(8, ntok - tb);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int cg = split; cg < a.k_groups; cg += 4) {
            uint32_t group = (uint32_t)rg * a.k_groups + cg;
            uint4 u = __ldg(pay + (size_t)group * 128 + chunk * 32 + lane);
            const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
            const uint32_t words[4] = {u.x, u.y, u.z, u.w};
            const int xh4 = a.x_off_h4 + cg * 32 + chunk * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t b = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
                float4 wt = make_float4(sh_nf4[b & 15] * s, sh_nf4[(b >> 4) & 15] * s,
                                        sh_nf4[(b >> 8) & 15] * s, sh_nf4[(b >> 12) & 15] * s);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < tc) {
                        h4 xv = ld4(x + (size_t)(t0 + tb + t) * a.x_row_stride_h4 * 4 +
                                    (size_t)(xh4 + k) * 4);
                        acc[t] += dot4f(wt, h4_to_f4(xv));
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) red[split][chunk][lane][t] = acc[t];
        __syncthreads();
        if (split == 0 && chunk == 0) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < tc) {
                    float total = 0.f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
#pragma unroll
                        for (int s2 = 0; s2 < 4; ++s2) total += red[s2][c][lane][t];
                    }
                    y[(size_t)(t0 + tb + t) * a.out_row_stride + a.out_off + rg * 32 + lane] = total;
                }
            }
        }
        __syncthreads();
    }
}

// ================================================================ NF3 linear (head tier 2)
LF_KERNEL(neu_nf3, NeuNf3Args) {
    const int rg = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int tw = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int ww = tw & 1;
    const int sp = tw >> 1;
    const int t0 = blockIdx.y * 32;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf3[8];
    __shared__ float red[4][2][32];
    if (tid < 8) sh_nf3[tid] = NEU_NF3[tid];
    __syncthreads();
    const __half* xrow = x + (size_t)t0 * a.x_row_stride_h4 * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int cg = sp; cg < a.k_groups; cg += 4) {
        uint32_t group = (uint32_t)rg * a.k_groups + cg;
        uint4 lo = __ldg(pay + (size_t)group * 96 + ww * 32 + lane);
        uint4 hi = __ldg(pay + (size_t)group * 96 + 64 + lane);
        const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
        const uint32_t low[4] = {lo.x, lo.y, lo.z, lo.w};
        const uint32_t high[4] = {hi.x, hi.y, hi.z, hi.w};
        const __half* xb = xrow + (size_t)(a.x_off_h4 + cg * 32 + ww * 16) * 4;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            uint32_t b = (low[k >> 2] >> (8 * (k & 3))) & 0xffu;
            uint32_t h = (high[ww * 2 + (k >> 3)] >> (4 * (k & 7))) & 0xfu;
            float4 wt = make_float4(sh_nf3[(b & 3) | ((h << 2) & 4)],
                                    sh_nf3[((b >> 2) & 3) | ((h << 1) & 4)],
                                    sh_nf3[((b >> 4) & 3) | (h & 4)],
                                    sh_nf3[((b >> 6) & 3) | ((h >> 1) & 4)]);
            h4 xv = ld4(xb + k * 4);
            float4 xf = h4_to_f4(xv);
            g0 = fmaf(wt.x, xf.x, g0);
            g1 = fmaf(wt.y, xf.y, g1);
            g2 = fmaf(wt.z, xf.z, g2);
            g3 = fmaf(wt.w, xf.w, g3);
        }
        a0 += s * g0;
        a1 += s * g1;
        a2 += s * g2;
        a3 += s * g3;
    }
    red[sp][ww][lane] = (a0 + a1) + (a2 + a3);
    __syncthreads();
    if (sp == 0 && ww == 0) {
        float total = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            total += red[0][c][lane];
            total += red[1][c][lane];
            total += red[2][c][lane];
            total += red[3][c][lane];
        }
        y[(size_t)t0 * a.out_row_stride + a.out_off + rg * 32 + lane] = total;
    }
}

// Multi-token NF3: block 64 (2 halves), token phases of 8.
LF_KERNEL(neu_nf3_multi, NeuNf3Args) {
    const int rg = blockIdx.x;
    const int tile = blockIdx.y;
    const int tid = threadIdx.x; // 0..63
    const int ww = tid >> 5;     // 0,1
    const int lane = tid & 31;
    const int t0 = tile * 32;
    const int ntok = min(32, a.rows - t0);
    if (ntok <= 0) return;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf3[8];
    __shared__ float red[2][32][8];
    if (tid < 8) sh_nf3[tid] = NEU_NF3[tid];
    __syncthreads();
    int nph = (ntok + 7) / 8;
    for (int ph = 0; ph < nph; ++ph) {
        const int tb = ph * 8;
        const int tc = min(8, ntok - tb);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int cg = 0; cg < a.k_groups; ++cg) {
            uint32_t group = (uint32_t)rg * a.k_groups + cg;
            uint4 lo = __ldg(pay + (size_t)group * 96 + ww * 32 + lane);
            uint4 hi = __ldg(pay + (size_t)group * 96 + 64 + lane);
            const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
            const uint32_t low[4] = {lo.x, lo.y, lo.z, lo.w};
            const uint32_t high[4] = {hi.x, hi.y, hi.z, hi.w};
            const int xh4 = a.x_off_h4 + cg * 32 + ww * 16;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint32_t b = (low[k >> 2] >> (8 * (k & 3))) & 0xffu;
                uint32_t h = (high[ww * 2 + (k >> 3)] >> (4 * (k & 7))) & 0xfu;
                float4 wt = make_float4(sh_nf3[(b & 3) | ((h << 2) & 4)] * s,
                                        sh_nf3[((b >> 2) & 3) | ((h << 1) & 4)] * s,
                                        sh_nf3[((b >> 4) & 3) | (h & 4)] * s,
                                        sh_nf3[((b >> 6) & 3) | ((h >> 1) & 4)] * s);
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < tc) {
                        h4 xv = ld4(x + (size_t)(t0 + tb + t) * a.x_row_stride_h4 * 4 +
                                    (size_t)(xh4 + k) * 4);
                        acc[t] += dot4f(wt, h4_to_f4(xv));
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) red[ww][lane][t] = acc[t];
        __syncthreads();
        if (ww == 0) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < tc) {
                    float total = red[0][lane][t] + red[1][lane][t];
                    y[(size_t)(t0 + tb + t) * a.out_row_stride + a.out_off + rg * 32 + lane] = total;
                }
            }
        }
        __syncthreads();
    }
}

// ================================================================ NF5 linear (k/v layers 6..17)
// Single-token decode: block 256 (2 chunks x 4 splits), grid (n_rows/32, 1).
LF_KERNEL(neu_nf5, NeuNf5Args) {
    const int rg = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int tw = tid >> 5;     // 0..7
    const int lane = tid & 31;
    const int ww = tw & 1;
    const int sp = tw >> 1;
    const int t0 = blockIdx.y * 32;
    const int col_blocks = 36;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf5[32];
    __shared__ float red[4][2][32];
    if (tid < 16) {
        sh_nf5[tid] = NEU_NF5[tid];
        sh_nf5[16 + tid] = -NEU_NF5[tid];
    }
    __syncthreads();
    const __half* xrow = x + (size_t)t0 * a.x_row_stride_h4 * 4;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int cg = sp; cg < col_blocks; cg += 4) {
        uint32_t group = (uint32_t)rg * col_blocks + cg;
        const uint4* g64 = pay + (size_t)group * 80;
        uint4 lo = ld_cs_u4(g64 + ww * 32 + lane);
        uint2 hh = ld_cs_u2(reinterpret_cast<const uint2*>(g64 + 64) + lane);
        uint32_t hbits = (ww == 0) ? hh.x : hh.y;
        const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
        const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
        const __half* xb = xrow + (size_t)(a.x_off_h4 + cg * 16 + ww * 8) * 4;
        float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t bits = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
            uint32_t qb = (hbits >> (4 * k)) & 0xfu;
            float4 wt;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t idx = (bits >> (4 * c)) & 15u;
                int bit = (qb >> c) & 1u;
                (&wt.x)[c] = sh_nf5[bit ? (int)idx : (31 - (int)idx)];
            }
            h4 xv = ld4(xb + k * 4);
            float4 xf = h4_to_f4(xv);
            g0 = fmaf(wt.x, xf.x, g0);
            g1 = fmaf(wt.y, xf.y, g1);
            g2 = fmaf(wt.z, xf.z, g2);
            g3 = fmaf(wt.w, xf.w, g3);
        }
        a0 += s * g0;
        a1 += s * g1;
        a2 += s * g2;
        a3 += s * g3;
    }
    red[sp][ww][lane] = (a0 + a1) + (a2 + a3);
    __syncthreads();
    if (sp == 0 && ww == 0) {
        float total = 0.f;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            total += red[0][c][lane];
            total += red[1][c][lane];
            total += red[2][c][lane];
            total += red[3][c][lane];
        }
        y[(size_t)t0 * a.out_row_stride + a.out_off + rg * 32 + lane] = total;
    }
}

// Multi-token NF5: block 512 (2 chunks x 8 splits), token phases of 8.
LF_KERNEL(neu_nf5_multi, NeuNf5Args) {
    const int rg = blockIdx.x;
    const int tile = blockIdx.y;
    const int tid = threadIdx.x; // 0..511
    const int tw = tid >> 5;     // 0..15
    const int lane = tid & 31;
    const int ww = tw & 1;
    const int sp = tw >> 1;      // 0..7
    const int t0 = tile * 32;
    const int ntok = min(32, a.rows - t0);
    if (ntok <= 0) return;
    const int col_blocks = 36;
    const uint4* pay = reinterpret_cast<const uint4*>(a.pay);
    const __half* sc = reinterpret_cast<const __half*>(a.sc);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.y);
    __shared__ float sh_nf5[32];
    __shared__ float red[8][2][32][8];
    if (tid < 16) {
        sh_nf5[tid] = NEU_NF5[tid];
        sh_nf5[16 + tid] = -NEU_NF5[tid];
    }
    __syncthreads();
    int nph = (ntok + 7) / 8;
    for (int ph = 0; ph < nph; ++ph) {
        const int tb = ph * 8;
        const int tc = min(8, ntok - tb);
        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int cg = sp; cg < col_blocks; cg += 8) {
            uint32_t group = (uint32_t)rg * col_blocks + cg;
            const uint4* g64 = pay + (size_t)group * 80;
            uint4 lo = __ldg(g64 + ww * 32 + lane);
            uint2 hh = __ldg(reinterpret_cast<const uint2*>(g64 + 64) + lane);
            uint32_t hbits = (ww == 0) ? hh.x : hh.y;
            const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
            const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
            const int xh4 = a.x_off_h4 + cg * 16 + ww * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t bits = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
                uint32_t qb = (hbits >> (4 * k)) & 0xfu;
                float4 wt;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t idx = (bits >> (4 * c)) & 15u;
                    int bit = (qb >> c) & 1u;
                    (&wt.x)[c] = sh_nf5[bit ? (int)idx : (31 - (int)idx)] * s;
                }
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < tc) {
                        h4 xv = ld4(x + (size_t)(t0 + tb + t) * a.x_row_stride_h4 * 4 +
                                    (size_t)(xh4 + k) * 4);
                        acc[t] += dot4f(wt, h4_to_f4(xv));
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) red[sp][ww][lane][t] = acc[t];
        __syncthreads();
        if (sp == 0 && ww == 0) {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < tc) {
                    float total = 0.f;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
#pragma unroll
                        for (int s2 = 0; s2 < 8; ++s2) total += red[s2][c][lane][t];
                    }
                    y[(size_t)(t0 + tb + t) * a.out_row_stride + a.out_off + rg * 32 + lane] = total;
                }
            }
        }
        __syncthreads();
    }
}


// ================================================================ Fused attention projections
// Grid (max_row_groups = 96, 5 tasks), block 512. Task kinds: 0 = NF4, 1 = NF5.
LF_KERNEL(neu_attn_proj, NeuAttnProjArgs) {
    // 1D grid over the packed (task, row-group) list: no empty CTAs for the smaller tasks.
    int bx = blockIdx.x;
    int task = 0;
    int nrgs = a.n_rows[0] >> 5;
    while (bx >= nrgs) {
        bx -= nrgs;
        task++;
        if (task >= 5) return;
        nrgs = a.n_rows[task] >> 5;
    }
    const int rg = bx;
    const int tid = threadIdx.x;
    const int tw = tid >> 5;     // warp index
    const int nw = blockDim.x >> 5;
    const int splits = nw >> 2;  // warps / 4 chunks
    const int splits2 = nw >> 1; // NF5: warps / 2 chunks
    const int lane = tid & 31;
    const uint64_t pay_u = a.pay[task];
    const __half* sc = reinterpret_cast<const __half*>(a.sc[task]);
    const __half* x = reinterpret_cast<const __half*>(a.x);
    float* y = reinterpret_cast<float*>(a.out[task]);
    const __half* xrow = x + (size_t)(blockIdx.y >= 0 ? a.rows : 0) * 0; // rows==1
    const __half* xbase = x + (size_t)a.x_off[task] * 4;
    if (a.kind[task] == 0) {
        // NF4: 4 chunks x 4 splits
        __shared__ float sh_nf4[16];
        __shared__ float red[4][4][32];
        if (tid < 16) sh_nf4[tid] = NEU_NF4[tid];
        __syncthreads();
        const int chunk = tw & 3;
        const int split = tw >> 2;
        const int k_groups = a.k_groups;
        const uint4* pay = reinterpret_cast<const uint4*>(pay_u);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 2
        for (int cg = split; cg < k_groups; cg += splits) {
            uint32_t group = (uint32_t)rg * k_groups + cg;
            uint4 u = ld_cs_u4(pay + (size_t)group * 128 + chunk * 32 + lane);
            const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
            const uint32_t words[4] = {u.x, u.y, u.z, u.w};
            const __half* xb = xbase + (size_t)(cg * 32 + chunk * 8) * 4;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t b = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
                float4 wt = make_float4(sh_nf4[b & 15], sh_nf4[(b >> 4) & 15], sh_nf4[(b >> 8) & 15],
                                        sh_nf4[(b >> 12) & 15]);
                h4 xv = ld4(xb + k * 4);
                float4 xf = h4_to_f4(xv);
                g0 = fmaf(wt.x, xf.x, g0);
                g1 = fmaf(wt.y, xf.y, g1);
                g2 = fmaf(wt.z, xf.z, g2);
                g3 = fmaf(wt.w, xf.w, g3);
            }
            a0 += s * g0;
            a1 += s * g1;
            a2 += s * g2;
            a3 += s * g3;
        }
        red[split][chunk][lane] = (a0 + a1) + (a2 + a3);
        __syncthreads();
        if (split == 0 && chunk == 0) {
            float t0s = 0.f, t1s = 0.f, t2s = 0.f, t3s = 0.f;
#pragma unroll
            for (int sp2 = 0; sp2 < 4; ++sp2) {
                if (sp2 < splits) {
                    t0s += red[sp2][0][lane];
                    t1s += red[sp2][1][lane];
                    t2s += red[sp2][2][lane];
                    t3s += red[sp2][3][lane];
                }
            }
            y[(size_t)a.out_off[task] + (size_t)rg * 32 + lane] = ((t0s + t1s) + t2s) + t3s;
        }
    } else {
        // NF5: 2 chunks x 8 splits
        __shared__ float sh_nf5[32];
        __shared__ float red[8][2][32];
        if (tid < 16) {
            sh_nf5[tid] = NEU_NF5[tid];
            sh_nf5[16 + tid] = -NEU_NF5[tid];
        }
        __syncthreads();
        const int col_blocks = 36;
        const int ww = tw & 1;
        const int sp = tw >> 1;
        const uint4* pay = reinterpret_cast<const uint4*>(pay_u);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll 2
        for (int cg = sp; cg < col_blocks; cg += splits2) {
            uint32_t group = (uint32_t)rg * col_blocks + cg;
            const uint4* g64 = pay + (size_t)group * 80;
            uint4 lo = ld_cs_u4(g64 + ww * 32 + lane);
            uint2 hh = ld_cs_u2(reinterpret_cast<const uint2*>(g64 + 64) + lane);
            uint32_t hbits = (ww == 0) ? hh.x : hh.y;
            const float s = __half2float(__ldg(sc + (size_t)group * 32 + lane));
            const uint32_t words[4] = {lo.x, lo.y, lo.z, lo.w};
            const __half* xb = xbase + (size_t)(cg * 16 + ww * 8) * 4;
            float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t bits = (words[k >> 1] >> ((k & 1) * 16)) & 0xffffu;
                uint32_t qb = (hbits >> (4 * k)) & 0xfu;
                float4 wt;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t idx = (bits >> (4 * c)) & 15u;
                    int bit = (qb >> c) & 1u;
                    (&wt.x)[c] = sh_nf5[bit ? (int)idx : (31 - (int)idx)];
                }
                h4 xv = ld4(xb + k * 4);
                float4 xf = h4_to_f4(xv);
                g0 = fmaf(wt.x, xf.x, g0);
                g1 = fmaf(wt.y, xf.y, g1);
                g2 = fmaf(wt.z, xf.z, g2);
                g3 = fmaf(wt.w, xf.w, g3);
            }
            a0 += s * g0;
            a1 += s * g1;
            a2 += s * g2;
            a3 += s * g3;
        }
        red[sp][ww][lane] = (a0 + a1) + (a2 + a3);
        __syncthreads();
        if (sp == 0 && ww == 0) {
            float total = 0.f;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
#pragma unroll
                for (int s2 = 0; s2 < 8; ++s2) {
                    if (s2 < splits2) total += red[s2][c][lane];
                }
            }
            y[(size_t)a.out_off[task] + (size_t)rg * 32 + lane] = total;
        }
    }
    (void)xrow;
}

// ================================================================ Fused mlp.gate + router
// Grid (rows * 16, 1), block 256 (8 warps = 8 logits per CTA). The last CTA of a row
// completes the top-8 router. `counters` is a zeroed u32[rows] buffer reset by the last CTA.
LF_KERNEL(neu_gate_route, NeuGateRouteArgs) {
    const int row = blockIdx.x >> 7;
    const int part = blockIdx.x & 127;
    if (row >= a.rows) return;
    const int tid = threadIdx.x; // 0..255 (8 warps per output logit)
    const int nw = (int)blockDim.x >> 5;
    __shared__ float red[16];
    const __half* w = reinterpret_cast<const __half*>(a.w) + (size_t)part * NEU_D;
    const float4* x4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.x) + (size_t)row * NEU_STRIDE);
    float acc = 0.f;
#pragma unroll 4
    for (int j = tid; j < 576; j += (int)blockDim.x) {
        h4 wv = ld4(w + (size_t)j * 4);
        acc += dot4f(h4_to_f4(wv), x4[j]);
    }
    float total = block_sum_n(acc, red, nw);
    float* scores = reinterpret_cast<float*>(a.scores) + (size_t)row * 128;
    if (tid == 0) scores[part] = total;
    __threadfence();
    __syncthreads();
    __shared__ unsigned int is_last;
    if (tid == 0) {
        unsigned int* cnt = reinterpret_cast<unsigned int*>(a.counters) + row;
        unsigned int prev = atomicAdd(cnt, 1u);
        is_last = (prev == 127u) ? 1u : 0u;
    }
    __syncthreads();
    if (!is_last) return;
    if (tid < 32) {
        const int lane = tid;
        const float* bias = reinterpret_cast<const float*>(a.bias) + (size_t)a.layer * 128;
        float a0 = 1.f / (1.f + expf(-__ldcg(scores + lane)));
        float a1 = 1.f / (1.f + expf(-__ldcg(scores + lane + 32)));
        float a2 = 1.f / (1.f + expf(-__ldcg(scores + lane + 64)));
        float a3 = 1.f / (1.f + expf(-__ldcg(scores + lane + 96)));
        float b0 = a0 + bias[lane];
        float b1 = a1 + bias[lane + 32];
        float b2 = a2 + bias[lane + 64];
        float b3 = a3 + bias[lane + 96];
        uint32_t oids[8];
        float orw[8];
        float tot = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float m = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
            int li = (b0 == m) ? 0 : ((b1 == m) ? 1 : ((b2 == m) ? 2 : 3));
            float mx = warp_max_i(m);
            int cand = (m == mx) ? (lane + 32 * li) : 0x7fffffff;
            int best = warp_min_i2(cand);
            int bk = best >> 5;
            float sel_own = (bk == 0) ? a0 : ((bk == 1) ? a1 : ((bk == 2) ? a2 : a3));
            float prob = __shfl_sync(0xffffffffu, sel_own, best & 31);
            if (lane == best - 32 * bk) {
                if (bk == 0) b0 = -INFINITY;
                else if (bk == 1) b1 = -INFINITY;
                else if (bk == 2) b2 = -INFINITY;
                else b3 = -INFINITY;
            }
            if (lane == 0) {
                oids[j] = (uint32_t)best;
                orw[j] = prob;
            }
            tot += prob;
        }
        if (lane == 0) {
            float mul = 8.f / (tot + 1e-20f);
            uint32_t* dst_ids = reinterpret_cast<uint32_t*>(a.ids) + (size_t)row * 8;
            float* dst_rw = reinterpret_cast<float*>(a.rw) + (size_t)row * 8;
            if (a.tp_rank >= 0) {
                const int rk = a.tp_rank;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t e = oids[j];
                    if ((int)(e >> 6) != rk) {
                        dst_ids[j] = 128u;
                        dst_rw[j] = 0.f;
                    } else {
                        dst_ids[j] = e - (uint32_t)rk * 64u;
                        dst_rw[j] = orw[j] * mul;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dst_ids[j] = oids[j];
                    dst_rw[j] = orw[j] * mul;
                }
            }
            reinterpret_cast<unsigned int*>(a.counters)[row] = 0u;
        }
    }
}

// ================================================================ Expert projections (fused packed payloads)
// Decode (`rows == 1`): grid (72 row-groups, 8 route slots), block 256 (8 warps).
LF_KERNEL(neu_expert_gemv, NeuExpertGemvArgs) {
    const int rg = blockIdx.x;
    const int slot = blockIdx.y;
    if (slot >= a.n_slots) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int nw = (int)blockDim.x >> 5;
    const uint32_t expert = reinterpret_cast<const uint32_t*>(a.ids)[slot];
    if (expert >= (uint32_t)a.n_experts) {
        if (warp == 0) {
            reinterpret_cast<float*>(a.out)[(size_t)slot * NEU_D + rg * 32 + lane] = 0.f;
        }
        return;
    }
    __shared__ uint2 sh_sign[16];
    __shared__ float red[8][32];
    init_sign_table(sh_sign, tid);
    __syncthreads();
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(a.meta);
    const int kind = a.kind;
    const uint32_t rate = meta[expert * 4 + kind];
    const uint8_t* group_base =
        expert_group_base(reinterpret_cast<const uint8_t*>(a.pay), meta, expert, kind, rg);
    const int n_blocks = kind == 0 ? 36 : 18;
    const __half* xrow = reinterpret_cast<const __half*>(a.x) +
                         (size_t)(slot / 8) * a.x_token_stride +
                         (size_t)(slot % 8) * a.x_route_stride + a.x_off;
    const __half* book = reinterpret_cast<const __half*>(a.book);
    float sum = 0.f;
    for (int b = warp; b < n_blocks; b += nw) {
        const uint32_t tile = b / 9, blk = b % 9;
        const __half* xb = xrow + (size_t)b * 64;
        fused_block_apply(group_base, rate, lane, tile, blk, [&](uint32_t j, uint32_t code) {
            float4 w = decode_lut(book, sh_sign, code);
            h4 xv = ld4(xb + j * 4);
            sum += dot4f(w, h4_to_f4(xv));
        });
    }
    red[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = 0.f;
        for (int w = 0; w < nw; ++w) total += red[w][lane];
        const __half* al = reinterpret_cast<const __half*>(a.al) + (size_t)expert * NEU_D + rg * 32 + lane;
        reinterpret_cast<float*>(a.out)[(size_t)slot * NEU_D + rg * 32 + lane] =
            (total * (1.f / 36.f)) * __half2float(*al);
    }
}

// Small route groups (verify widths <= 16): one gemv-style pass per route in the group.
LF_KERNEL(neu_expert_gemm1, NeuExpertGemmArgs) {
    const int rg = blockIdx.x;
    const int gd = blockIdx.y;
    if (gd >= a.n_groups) return;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t expert = reinterpret_cast<const uint32_t*>(a.group_expert)[gd];
    const int len = (int)reinterpret_cast<const uint32_t*>(a.group_len)[gd];
    if (len <= 0) return;
    __shared__ uint2 sh_sign[16];
    __shared__ float red[8][32];
    init_sign_table(sh_sign, tid);
    __syncthreads();
    const uint16_t* slots = reinterpret_cast<const uint16_t*>(a.slots) + (size_t)gd * 32;
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(a.meta);
    const uint32_t rate = meta[expert * 4 + a.kind];
    const uint8_t* group_base =
        expert_group_base(reinterpret_cast<const uint8_t*>(a.pay), meta, expert, a.kind, rg);
    const int n_blocks = a.kind == 0 ? 36 : 18;
    const __half* book = reinterpret_cast<const __half*>(a.book);
    const __half* al = reinterpret_cast<const __half*>(a.al) + (size_t)expert * NEU_D + rg * 32 + lane;
    const float scale = __half2float(*al);
    float* out = reinterpret_cast<float*>(a.out);
    for (int i = 0; i < len; ++i) {
        uint32_t slot = slots[i];
        const __half* xrow = reinterpret_cast<const __half*>(a.x) +
                             (size_t)(slot / 8) * a.x_token_stride +
                             (size_t)(slot % 8) * a.x_route_stride + a.x_off;
        float sum = 0.f;
        for (int b = warp; b < n_blocks; b += 8) {
            const uint32_t tile = b / 9, blk = b % 9;
            const __half* xb = xrow + (size_t)b * 64;
            fused_block_apply(group_base, rate, lane, tile, blk, [&](uint32_t j, uint32_t code) {
                float4 w = decode_lut(book, sh_sign, code);
                h4 xv = ld4(xb + j * 4);
                sum += dot4f(w, h4_to_f4(xv));
            });
        }
        red[warp][lane] = sum;
        __syncthreads();
        if (warp == 0) {
            float total = ((red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane])) +
                          ((red[4][lane] + red[5][lane]) + (red[6][lane] + red[7][lane]));
            out[(size_t)slot * NEU_D + rg * 32 + lane] = (total * (1.f / 36.f)) * scale;
        }
        __syncthreads();
    }
}

// Prefill route groups: decode each symbol once and reuse it across all routes in the group.
LF_KERNEL(neu_expert_gemm, NeuExpertGemmArgs) {
    const int rg = blockIdx.x;
    const int gd = blockIdx.y;
    if (gd >= a.n_groups) return;
    const int tid = threadIdx.x; // 0..127 (4 warps)
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t expert = reinterpret_cast<const uint32_t*>(a.group_expert)[gd];
    const int len = (int)reinterpret_cast<const uint32_t*>(a.group_len)[gd];
    if (len <= 0) return;
    if (len > 32) return;
    __shared__ uint2 sh_sign[16];
    __shared__ float red[32][4][32];
    init_sign_table(sh_sign, tid);
    __syncthreads();
    const uint16_t* slots = reinterpret_cast<const uint16_t*>(a.slots) + (size_t)gd * 32;
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(a.meta);
    const uint32_t rate = meta[expert * 4 + a.kind];
    const uint8_t* group_base =
        expert_group_base(reinterpret_cast<const uint8_t*>(a.pay), meta, expert, a.kind, rg);
    const int n_blocks = a.kind == 0 ? 36 : 18;
    const __half* book = reinterpret_cast<const __half*>(a.book);
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.f;
    for (int b = warp; b < n_blocks; b += 4) {
        const uint32_t tile = b / 9, blk = b % 9;
        float4 wbuf[16];
        fused_block_apply(group_base, rate, lane, tile, blk, [&](uint32_t j, uint32_t code) {
            wbuf[j] = decode_lut(book, sh_sign, code);
        });
        for (int i = 0; i < len; ++i) {
            uint32_t slot = slots[i];
            const __half* xrow = reinterpret_cast<const __half*>(a.x) +
                                 (size_t)(slot / 8) * a.x_token_stride +
                                 (size_t)(slot % 8) * a.x_route_stride + a.x_off +
                                 (size_t)b * 64;
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                h4 xv = ld4(xrow + j * 4);
                s += dot4f(wbuf[j], h4_to_f4(xv));
            }
            acc[i] += s;
        }
    }
    for (int i = 0; i < len; ++i) red[i][warp][lane] = acc[i];
    __syncthreads();
    const __half* al = reinterpret_cast<const __half*>(a.al) + (size_t)expert * NEU_D + rg * 32 + lane;
    const float scale = __half2float(*al);
    float* out = reinterpret_cast<float*>(a.out);
    for (int i = warp; i < len; i += 4) {
        float total = (red[i][0][lane] + red[i][1][lane]) + (red[i][2][lane] + red[i][3][lane]);
        uint32_t slot = slots[i];
        out[(size_t)slot * NEU_D + rg * 32 + lane] = (total * (1.f / 36.f)) * scale;
    }
}

// ================================================================ Dense half / float projections
LF_KERNEL(neu_dense_h, NeuDenseArgs) {
    const int orow = blockIdx.x;
    const int row_in = blockIdx.y;
    if (orow >= a.n_rows) return;
    const int tid = threadIdx.x;
    const int nw = blockDim.x >> 5;
    __shared__ float red[8];
    const __half* w = reinterpret_cast<const __half*>(a.w) + (size_t)orow * a.k;
    const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row_in * a.x_row_stride + a.x_off;
    float acc = 0.f;
    int k4 = a.k >> 2;
#pragma unroll 4
    for (int j = tid; j < k4; j += blockDim.x) {
        h4 wv = *reinterpret_cast<const h4*>(w + (size_t)j * 4);
        float4 xv = reinterpret_cast<const float4*>(x)[j];
        acc += dot4f(h4_to_f4(wv), xv);
    }
    for (int j = (k4 << 2) + tid; j < a.k; j += blockDim.x) acc += __half2float(w[j]) * x[j];
    float total = block_sum_n(acc, red, (int)nw);
    if (tid == 0)
        reinterpret_cast<float*>(a.y)[(size_t)row_in * a.y_row_stride + a.y_off + orow] = total;
}

LF_KERNEL(neu_dense_f, NeuDenseArgs) {
    const int orow = blockIdx.x;
    const int row_in = blockIdx.y;
    if (orow >= a.n_rows) return;
    const int tid = threadIdx.x;
    const int nw = blockDim.x >> 5;
    __shared__ float red[8];
    const float* w = reinterpret_cast<const float*>(a.w) + (size_t)orow * a.k;
    const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row_in * a.x_row_stride + a.x_off;
    float acc = 0.f;
    int k4 = a.k >> 2;
#pragma unroll 4
    for (int j = tid; j < k4; j += blockDim.x) {
        float4 wv = reinterpret_cast<const float4*>(w)[j];
        float4 xv = reinterpret_cast<const float4*>(x)[j];
        acc += dot4f(wv, xv);
    }
    for (int j = (k4 << 2) + tid; j < a.k; j += blockDim.x) acc += w[j] * x[j];
    float total = block_sum_n(acc, red, (int)nw);
    if (tid == 0)
        reinterpret_cast<float*>(a.y)[(size_t)row_in * a.y_row_stride + a.y_off + orow] = total;
}

// Low-rank output correction: y[row, y_off + i] += dot(w[i], x_low) (w half [n_rows, rank]).
LF_KERNEL(neu_correction, NeuCorrectionArgs) {
    const int row_in = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int orow = blockIdx.x * 4 + warp;
    if (orow >= a.n_rows) return;
    const __half* w = reinterpret_cast<const __half*>(a.w) + (size_t)orow * a.rank;
    const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row_in * a.x_row_stride;
    float v = 0.f;
    for (int j = lane; j < a.rank; j += 32) v += __half2float(w[j]) * x[j];
    v = warp_sum(v);
    if (lane == 0)
        reinterpret_cast<float*>(a.y)[(size_t)row_in * a.y_row_stride + a.y_off + orow] += v;
}

// Unit-RMS normalize the pair [a_ch, b_ch] slices of `a`/`b` into `z` (2*D floats per row).
LF_KERNEL(neu_normalize_pair, NeuNormPairArgs) {
    const int row = blockIdx.y;
    const int side = blockIdx.x + a.reuse;
    if (side >= 2) return;
    const int tid = threadIdx.x;
    const int nw = (int)blockDim.x >> 5;
    __shared__ float red[8];
    const float4* x4 = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(side ? a.b : a.a) + (size_t)row * NEU_STRIDE +
        (size_t)(side ? a.b_off : a.a_off) * NEU_D);
    float4* z4 = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(a.z) + (size_t)row * NEU_STRIDE + (size_t)side * NEU_D);
    const int D4 = NEU_D / 4; // 576
    float ss = 0.f;
    for (int j = tid; j < D4; j += (int)blockDim.x) {
        float4 v = x4[j];
        ss += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
    }
    float total = block_sum_n(ss, red, nw);
    float r = rsqrtf(total / (float)NEU_D + 1e-6f);
    for (int j = tid; j < D4; j += (int)blockDim.x) {
        float4 v = x4[j];
        z4[j] = make_float4(v.x * r, v.y * r, v.z * r, v.w * r);
    }
}

// Message gate: gate_i = tanh(gain_i . low), forget_i = tanh(forget_i . low);
// out[z_ch] = mixed[x_ch] * (1 - forget) + msg[y_ch] * gate. 8 output channels per CTA.
LF_KERNEL(neu_message_gate, NeuMsgGateArgs) {
    const int row = blockIdx.y;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.x * 8 + warp;
    if (i >= NEU_D) return;
    const __half* gain = reinterpret_cast<const __half*>(a.gain) + (size_t)i * 64;
    const __half* forget = reinterpret_cast<const __half*>(a.forget) + (size_t)i * 64;
    const float* low = reinterpret_cast<const float*>(a.low) + (size_t)row * NEU_STRIDE;
    float ag = 0.f, af = 0.f;
    for (int j = lane; j < 64; j += 32) {
        float lv = low[j];
        ag += __half2float(gain[j]) * lv;
        af += __half2float(forget[j]) * lv;
    }
    ag = warp_sum(ag);
    af = warp_sum(af);
    if (lane == 0) {
        float gt = tanhf(ag);
        float ft = tanhf(af);
        const float* mixed = reinterpret_cast<const float*>(a.mixed) + (size_t)row * NEU_STRIDE;
        const float* msg = reinterpret_cast<const float*>(a.msg) + (size_t)row * NEU_STRIDE;
        float* out = reinterpret_cast<float*>(a.out) + (size_t)row * NEU_STRIDE;
        out[(size_t)a.z_ch * NEU_D + i] =
            mixed[(size_t)a.x_ch * NEU_D + i] * (1.f - ft) + msg[(size_t)a.y_ch * NEU_D + i] * gt;
    }
}

LF_DEV float residual_input(const float* x, const float* rw, int j, int row, int mixed) {
    if (!mixed) return x[(size_t)row * NEU_STRIDE + j];
    float v = 0.f;
    for (int k = 0; k < 8; ++k) {
        float w = rw[(size_t)row * 8 + k];
        if (w != 0.f) v += x[((size_t)row * 8 + k) * NEU_D + j] * w;
    }
    return v;
}

LF_KERNEL(neu_residual, NeuResidualArgs) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= NEU_D) return;
    const int block = blockIdx.y;
    const int n = a.rows;
    const int start = block * NEU_CONV_ROWS;
    const int end = min(n, start + NEU_CONV_ROWS);
    const float* x = reinterpret_cast<const float*>(a.x);
    const float* rw = reinterpret_cast<const float*>(a.rw);
    const float4 w = reinterpret_cast<const float4*>(a.w)[i];
    float* h = reinterpret_cast<float*>(a.history) + a.hist_off + (size_t)i * 3;
    float3 state;
    if (start > 0) {
        state.x = residual_input(x, rw, i, start - 3, a.mixed);
        state.y = residual_input(x, rw, i, start - 2, a.mixed);
        state.z = residual_input(x, rw, i, start - 1, a.mixed);
    } else {
        state = make_float3(h[0], h[1], h[2]);
    }
    const uint32_t flags = (uint32_t)n | ((uint32_t)a.interval << 16);
    float* out = reinterpret_cast<float*>(a.out);
    const float* res = reinterpret_cast<const float*>(a.res);
    for (int row = start; row < end; ++row) {
        float v = residual_input(x, rw, i, row, a.mixed);
        float tap0 = state.x, tap1 = state.y, tap2 = state.z;
        state = make_float3(tap1, tap2, v);
        snapshot_history(h, state, (uint32_t)row, flags);
        float acc = v;
        acc += tap0 * w.x;
        acc += tap1 * w.y;
        acc += tap2 * w.z;
        acc += v * w.w;
        float r = acc * rsqrtf(5.f);
        if (a.has_res) r += res[(size_t)row * NEU_STRIDE + i];
        out[(size_t)row * NEU_STRIDE + i] = r;
    }
    if (start == 0) {
        if (n > NEU_CONV_ROWS) {
            state.x = residual_input(x, rw, i, n - 3, a.mixed);
            state.y = residual_input(x, rw, i, n - 2, a.mixed);
            state.z = residual_input(x, rw, i, n - 1, a.mixed);
        }
        store_history(h, state);
    }
}

LF_KERNEL(neu_update_kv, NeuUpdateKvArgs) {
    const int shard = a.shard;
    const int kh = shard ? 512 : 1024;
    const int row_elems = shard ? 1024 : 2048;
    const int i = blockIdx.x * 128 + threadIdx.x; // 0..(2*kh-1)
    if (i >= 2 * kh) return;
    const int block = blockIdx.y;
    const int block_g = blockIdx.x; // 128-channel block
    __shared__ float red[4];
    const bool val = i >= kh;
    const int j = i % kh;
    const int jg = a.head_base + j;
    const int n = a.rows;
    const int start = block * NEU_CONV_ROWS;
    const int end = min(n, start + NEU_CONV_ROWS);
    const float* input = reinterpret_cast<const float*>(val ? a.v : a.k);
    const float* w = reinterpret_cast<const float*>(val ? a.vw : a.kw);
    const float* dynp = reinterpret_cast<const float*>(a.dynp);
    float* h = reinterpret_cast<float*>(a.history) + a.hist_off + (size_t)i * 3;
    float3 state;
    if (start > 0) {
        state.x = input[(size_t)(start - 3) * NEU_STRIDE + jg];
        state.y = input[(size_t)(start - 2) * NEU_STRIDE + jg];
        state.z = input[(size_t)(start - 1) * NEU_STRIDE + jg];
    } else {
        state = make_float3(h[0], h[1], h[2]);
    }
    const uint32_t flags = (uint32_t)n | ((uint32_t)a.interval << 16);
    __half* kv = reinterpret_cast<__half*>(a.kv);
    const uint32_t pos = *reinterpret_cast<const uint32_t*>(a.pos);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int local_bg = shard ? (block_g & 3) : (val ? block_g - 8 : block_g);
    const int dyn_off = 24 + (val ? 32 : 0) + (a.head_base >> 7) * 4 + local_bg * 4;
    for (int row = start; row < end; ++row) {
        float av = input[(size_t)row * NEU_STRIDE + jg];
        float tap0 = state.x, tap1 = state.y, tap2 = state.z;
        state = make_float3(tap1, tap2, av);
        snapshot_history(h, state, (uint32_t)row, flags);
        if (a.global) {
            float u0 = w[3 * 1024 + jg] + dynp[(size_t)row * NEU_STRIDE + dyn_off + 3];
            float u1 = w[2 * 1024 + jg] + dynp[(size_t)row * NEU_STRIDE + dyn_off + 2];
            float u2 = w[1 * 1024 + jg] + dynp[(size_t)row * NEU_STRIDE + dyn_off + 1];
            float u3 = w[0 * 1024 + jg] + dynp[(size_t)row * NEU_STRIDE + dyn_off + 0];
            float acc = av;
            acc += tap0 * u0;
            acc += tap1 * u1;
            acc += tap2 * u2;
            acc += av * u3;
            av = acc / 3.f;
        } else {
            float4 wv = reinterpret_cast<const float4*>(w)[jg];
            float acc = av;
            acc += tap0 * wv.x;
            acc += tap1 * wv.y;
            acc += tap2 * wv.z;
            acc += av * wv.w;
            av = acc * rsqrtf(5.f);
        }
        float ss = warp_sum(av * av);
        if (lane == 0) red[warp] = ss;
        __syncthreads();
        float tot = (red[0] + red[1]) + (red[2] + red[3]);
        __syncthreads();
        if (val)
            av *= rsqrtf(tot / 128.f + 1e-6f);
        else
            av *= fminf(1.f, sqrtf(512.f / fmaxf(tot, 1e-6f)));
        kv[(size_t)((pos + (uint32_t)row) % (uint32_t)a.ring) * row_elems + i] = __float2half(av);
    }
    if (start == 0) {
        if (n > NEU_CONV_ROWS) {
            state.x = input[(size_t)(n - 3) * NEU_STRIDE + jg];
            state.y = input[(size_t)(n - 2) * NEU_STRIDE + jg];
            state.z = input[(size_t)(n - 1) * NEU_STRIDE + jg];
        }
        store_history(h, state);
    }
}

LF_KERNEL(neu_attn_dec_part, NeuAttnDecArgs) {
    const int kh = blockIdx.x;
    const int kv_heads = a.kv_heads;
    const int kv_row = kv_heads * 256;
    const int v_off = kv_heads * 128;
    const int split = blockIdx.y;
    const int row = blockIdx.z;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const uint32_t pos = *reinterpret_cast<const uint32_t*>(a.pos) + (uint32_t)row;
    const int q_pos = (int)pos;
    const int n = min(q_pos + 1, a.global ? a.ring : 1024);
    const int chunk = (n + a.n_splits - 1) / a.n_splits;
    const int d0 = split * chunk;
    const int d1 = min(n, d0 + chunk);
    const float* q = reinterpret_cast<const float*>(a.q) + (size_t)row * NEU_STRIDE;
    const float* rel = reinterpret_cast<const float*>(a.rel) + (size_t)row * NEU_STRIDE;
    const float* qscale = reinterpret_cast<const float*>(a.qscale);
    const float* rscale = reinterpret_cast<const float*>(a.rscale);
    const float* rproj = reinterpret_cast<const float*>(a.rproj);
    const float* extra = reinterpret_cast<const float*>(a.extra);
    const __half* cache = reinterpret_cast<const __half*>(a.cache);
    const float tau = a.global ? 1.f + 0.1f * logf(fmaxf(1.f, (float)(q_pos + 1) / 8192.f)) : 1.f;
    float4 aq[3];
    float rv[3];
    float bias[3];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const int head = a.head_base + kh * 3 + hh;
        float4 qv = reinterpret_cast<const float4*>(q + head * 128)[lane];
        float4 qs = reinterpret_cast<const float4*>(qscale + head * 128)[lane];
        qv.x *= qs.x;
        qv.y *= qs.y;
        qv.z *= qs.z;
        qv.w *= qs.w;
        float n2 = warp_sum(dot4f(qv, qv));
        float qn = tau * fminf(1.f, sqrtf(512.f / fmaxf(n2, 1e-6f))) * rsqrtf(128.f);
        aq[hh] = make_float4(qv.x * qn, qv.y * qn, qv.z * qn, qv.w * qn);
        float rp = lane < 16 ? rel[head * 16 + lane] * rscale[head * 16 + lane] : 0.f;
        float rn2 = warp_sum(rp * rp);
        rv[hh] = rp * tau * fminf(1.f, sqrtf(64.f / fmaxf(rn2, 1e-6f)));
        bias[hh] = extra[head];
    }
    float m[3], l[3];
    float4 acc[3];
    const bool empty = d0 >= d1;
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        m[hh] = empty ? -1e30f : 0.f;
        l[hh] = empty ? 0.f : 1.f;
        acc[hh] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int ring = a.ring;
    int cursor = empty ? 0 : (q_pos - (d0 + warp)) % ring;
    for (int d = d0 + warp; d < d1; d += 4) {
        const size_t kbase = (size_t)cursor * kv_row + (size_t)kh * 128;
        h4 kk = ld4(cache + kbase + lane * 4);
        h4 vv = ld4(cache + kbase + v_off + lane * 4);
        float4 kf = h4_to_f4(kk);
        float4 vf = h4_to_f4(vv);
        float rpb = (lane < 16 && d < 1024) ? rproj[lane * 1024 + d] : 0.f;
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float z = (lane < 16 && d < 1024) ? rv[hh] * rpb : 0.f;
            float s = warp_sum(dot4f(aq[hh], kf) + z) - bias[hh];
            float mx = fmaxf(m[hh], s);
            float v0 = expf(m[hh] - mx), v1 = expf(s - mx);
            acc[hh].x = acc[hh].x * v0 + v1 * vf.x;
            acc[hh].y = acc[hh].y * v0 + v1 * vf.y;
            acc[hh].z = acc[hh].z * v0 + v1 * vf.z;
            acc[hh].w = acc[hh].w * v0 + v1 * vf.w;
            l[hh] = l[hh] * v0 + v1;
            m[hh] = mx;
        }
        cursor = (cursor < 4 ? cursor + ring : cursor) - 4;
    }
    __shared__ float4 s_acc[3][4][32];
    __shared__ float s_m[3][4];
    __shared__ float s_l[3][4];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        s_acc[hh][warp][lane] = acc[hh];
        if (lane == 0) {
            s_m[hh][warp] = m[hh];
            s_l[hh][warp] = l[hh];
        }
    }
    __syncthreads();
    if (warp == 0) {
        float* part = reinterpret_cast<float*>(a.part);
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float* ph = part + ((((size_t)row * 8 + kh) * a.n_splits + split) * 3 + hh) * 132;
            float mm = fmaxf(fmaxf(s_m[hh][0], s_m[hh][1]), fmaxf(s_m[hh][2], s_m[hh][3]));
            float4 aa = make_float4(0.f, 0.f, 0.f, 0.f);
            float ll = 0.f;
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                float z = expf(s_m[hh][w] - mm);
                float4 p = s_acc[hh][w][lane];
                aa.x += p.x * z;
                aa.y += p.y * z;
                aa.z += p.z * z;
                aa.w += p.w * z;
                ll += s_l[hh][w] * z;
            }
            reinterpret_cast<float4*>(ph)[lane] = aa;
            if (lane == 0) {
                ph[128] = mm;
                ph[129] = ll;
            }
        }
    }
}

// Fused decode attention (`n_splits == 4`, block 512 = 4 splits x 4 warps): one CTA per KV head.
// Produces bit-identical results to `neu_attn_dec_part` + `neu_attn_dec_sum` (same reduction order).
LF_KERNEL(neu_attn_dec_fused, NeuAttnDecArgs) {
    const int kh = blockIdx.x;
    const int row = blockIdx.y;
    const int kv_heads = a.kv_heads;
    const int kv_row = kv_heads * 256;
    const int v_off = kv_heads * 128;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31;
    const int tw = tid >> 5;     // 0..15
    const int split = tw >> 2;   // 0..3
    const int sw = tw & 3;       // warp within split
    const uint32_t pos = *reinterpret_cast<const uint32_t*>(a.pos) + (uint32_t)row;
    const int q_pos = (int)pos;
    const int n = min(q_pos + 1, a.global ? a.ring : 1024);
    const int chunk = (n + a.n_splits - 1) / a.n_splits;
    const int d0 = split * chunk;
    const int d1 = min(n, d0 + chunk);
    const float* q = reinterpret_cast<const float*>(a.q) + (size_t)row * NEU_STRIDE;
    const float* rel = reinterpret_cast<const float*>(a.rel) + (size_t)row * NEU_STRIDE;
    const float* qscale = reinterpret_cast<const float*>(a.qscale);
    const float* rscale = reinterpret_cast<const float*>(a.rscale);
    const float* rproj = reinterpret_cast<const float*>(a.rproj);
    const float* extra = reinterpret_cast<const float*>(a.extra);
    const __half* cache = reinterpret_cast<const __half*>(a.cache);
    const float tau = a.global ? 1.f + 0.1f * logf(fmaxf(1.f, (float)(q_pos + 1) / 8192.f)) : 1.f;
    float4 aq[3];
    float rv[3];
    float bias[3];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        const int head = a.head_base + kh * 3 + hh;
        float4 qv = reinterpret_cast<const float4*>(q + head * 128)[lane];
        float4 qs = reinterpret_cast<const float4*>(qscale + head * 128)[lane];
        qv.x *= qs.x;
        qv.y *= qs.y;
        qv.z *= qs.z;
        qv.w *= qs.w;
        float n2 = warp_sum(dot4f(qv, qv));
        float qn = tau * fminf(1.f, sqrtf(512.f / fmaxf(n2, 1e-6f))) * rsqrtf(128.f);
        aq[hh] = make_float4(qv.x * qn, qv.y * qn, qv.z * qn, qv.w * qn);
        float rp = lane < 16 ? rel[head * 16 + lane] * rscale[head * 16 + lane] : 0.f;
        float rn2 = warp_sum(rp * rp);
        rv[hh] = rp * tau * fminf(1.f, sqrtf(64.f / fmaxf(rn2, 1e-6f)));
        bias[hh] = extra[head];
    }
    float m[3], l[3];
    float4 acc[3];
    const bool empty = d0 >= d1;
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        m[hh] = empty ? -1e30f : 0.f;
        l[hh] = empty ? 0.f : 1.f;
        acc[hh] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int ring = a.ring;
    int cursor = empty ? 0 : (q_pos - (d0 + sw)) % ring;
    for (int d = d0 + sw; d < d1; d += 4) {
        const size_t kbase = (size_t)cursor * kv_row + (size_t)kh * 128;
        h4 kk = ld4(cache + kbase + lane * 4);
        h4 vv = ld4(cache + kbase + v_off + lane * 4);
        float4 kf = h4_to_f4(kk);
        float4 vf = h4_to_f4(vv);
        float rpb = (lane < 16 && d < 1024) ? rproj[lane * 1024 + d] : 0.f;
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) {
            float z = (lane < 16 && d < 1024) ? rv[hh] * rpb : 0.f;
            float s = warp_sum(dot4f(aq[hh], kf) + z) - bias[hh];
            float mx = fmaxf(m[hh], s);
            float v0 = expf(m[hh] - mx), v1 = expf(s - mx);
            acc[hh].x = acc[hh].x * v0 + v1 * vf.x;
            acc[hh].y = acc[hh].y * v0 + v1 * vf.y;
            acc[hh].z = acc[hh].z * v0 + v1 * vf.z;
            acc[hh].w = acc[hh].w * v0 + v1 * vf.w;
            l[hh] = l[hh] * v0 + v1;
            m[hh] = mx;
        }
        cursor = (cursor < 4 ? cursor + ring : cursor) - 4;
    }
    __shared__ float4 s_sub[3][16][32];
    __shared__ float s_subm[3][16];
    __shared__ float s_subl[3][16];
    __shared__ __align__(16) float s_split[3][4][132];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) {
        s_sub[hh][tw][lane] = acc[hh];
        if (lane == 0) {
            s_subm[hh][tw] = m[hh];
            s_subl[hh][tw] = l[hh];
        }
    }
    __syncthreads();
    if (tw < 12) {
        const int head = tw >> 2;
        const int sp = tw & 3;
        int w0 = sp * 4;
        float mm = fmaxf(fmaxf(s_subm[head][w0 + 0], s_subm[head][w0 + 1]),
                         fmaxf(s_subm[head][w0 + 2], s_subm[head][w0 + 3]));
        float4 aa = make_float4(0.f, 0.f, 0.f, 0.f);
        float ll = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            float z = expf(s_subm[head][w0 + w] - mm);
            float4 p = s_sub[head][w0 + w][lane];
            aa.x += p.x * z;
            aa.y += p.y * z;
            aa.z += p.z * z;
            aa.w += p.w * z;
            ll += s_subl[head][w0 + w] * z;
        }
        float* ph = s_split[head][sp];
        reinterpret_cast<float4*>(ph)[lane] = aa;
        if (lane == 0) {
            ph[128] = mm;
            ph[129] = ll;
        }
    }
    __syncthreads();
    if (tw < 3) {
        const int head = tw;
        const int gh = a.head_base + kh * 3 + head;
        const float* base = s_split[head][0];
        float mm = -1e30f;
        for (int sp = 0; sp < 4; ++sp) mm = fmaxf(mm, s_split[head][sp][128]);
        float4 aa = make_float4(0.f, 0.f, 0.f, 0.f);
        float ll = 0.f;
        for (int sp = 0; sp < 4; ++sp) {
            const float* ph = s_split[head][sp];
            float z = expf(ph[128] - mm);
            float4 p = reinterpret_cast<const float4*>(ph)[lane];
            aa.x += p.x * z;
            aa.y += p.y * z;
            aa.z += p.z * z;
            aa.w += p.w * z;
            ll += ph[129] * z;
        }
        const float* gate = reinterpret_cast<const float*>(a.gate) + (size_t)row * NEU_STRIDE;
        float* y = reinterpret_cast<float*>(a.y) + (size_t)row * NEU_STRIDE;
        float4 g = reinterpret_cast<const float4*>(gate + gh * 128)[lane];
        float4 o;
        o.x = aa.x / ll / (1.f + expf(-g.x));
        o.y = aa.y / ll / (1.f + expf(-g.y));
        o.z = aa.z / ll / (1.f + expf(-g.z));
        o.w = aa.w / ll / (1.f + expf(-g.w));
        reinterpret_cast<float4*>(y + gh * 128)[lane] = o;
        (void)base;
    }
}

LF_KERNEL(neu_attn_dec_sum, NeuAttnDecArgs) {
    const int kh = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int row = blockIdx.y;
    const float* part = reinterpret_cast<const float*>(a.part);
    const float* gate = reinterpret_cast<const float*>(a.gate) + (size_t)row * NEU_STRIDE;
    float* y = reinterpret_cast<float*>(a.y) + (size_t)row * NEU_STRIDE;
    for (int hh = 0; hh < 3; ++hh) {
        const int head = a.head_base + kh * 3 + hh;
        const size_t row_base = ((size_t)row * 8 + kh) * (size_t)a.n_splits * 3 * 132;
        const float* base = part + row_base + (size_t)hh * 132;
        float mm = -1e30f;
        for (int s = 0; s < a.n_splits; ++s) mm = fmaxf(mm, base[(size_t)s * 3 * 132 + 128]);
        float4 aa = make_float4(0.f, 0.f, 0.f, 0.f);
        float ll = 0.f;
        for (int s = 0; s < a.n_splits; ++s) {
            const float* ph = base + (size_t)s * 3 * 132;
            float z = expf(ph[128] - mm);
            float4 p = reinterpret_cast<const float4*>(ph)[lane];
            aa.x += p.x * z;
            aa.y += p.y * z;
            aa.z += p.z * z;
            aa.w += p.w * z;
            ll += ph[129] * z;
        }
        float4 g = reinterpret_cast<const float4*>(gate + head * 128)[lane];
        float4 o;
        o.x = aa.x / ll / (1.f + expf(-g.x));
        o.y = aa.y / ll / (1.f + expf(-g.y));
        o.z = aa.z / ll / (1.f + expf(-g.z));
        o.w = aa.w / ll / (1.f + expf(-g.w));
        reinterpret_cast<float4*>(y + head * 128)[lane] = o;
    }
}

LF_KERNEL(neu_attn_prefill, NeuAttnPreArgs) {
    constexpr int BR = 32;
    constexpr int BC = 32;
    const int head = blockIdx.x;
    const int kh = head / 3;
    const int gh = a.head_base + head;
    const int kv_row = a.kv_heads * 256;
    const int v_off = a.kv_heads * 128;
    const int qtile = blockIdx.y;
    const int rows = a.rows;
    const int q_start = qtile * BR;
    const int q_len = min(BR, rows - q_start);
    if (q_len <= 0) return;
    const int r = threadIdx.x >> 2;
    const int sub = threadIdx.x & 3;
    __shared__ __half sh_kv[BC][132];
    __shared__ float sh_s[BR][33];
    __shared__ float sh_rel[BR][16];
    __shared__ float sh_bias[BR];
    __shared__ float sh_m[BR], sh_l[BR], sh_alpha[BR];
    __shared__ float sh_q[BR][128];

    const uint32_t base_pos = *reinterpret_cast<const uint32_t*>(a.pos);
    const float* q = reinterpret_cast<const float*>(a.q);
    const float* rel = reinterpret_cast<const float*>(a.rel);
    const float* gate = reinterpret_cast<const float*>(a.gate);
    const float* extra = reinterpret_cast<const float*>(a.extra);
    const float* qscale = reinterpret_cast<const float*>(a.qscale);
    const float* rscale = reinterpret_cast<const float*>(a.rscale);
    const float* rproj = reinterpret_cast<const float*>(a.rproj);
    const __half* cache = reinterpret_cast<const __half*>(a.cache);
    float* y = reinterpret_cast<float*>(a.y);
    const int ring = a.ring;
    const int max_win = a.global ? ring : 1024;
    const int q_min_pos = (int)base_pos + q_start;
    const int q_max_pos = q_min_pos + q_len - 1;
    const int k_min = (q_min_pos >= max_win - 1) ? q_min_pos - (max_win - 1) : 0;
    const int k_end = q_max_pos + 1;
    const int q_pos = q_min_pos + r;

    if (r < q_len) {
        const size_t base = (size_t)(q_start + r) * NEU_STRIDE + gh * 128 + sub * 32;
        float tmp[32];
        float n2 = 0.f;
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            tmp[d] = q[base + d] * qscale[gh * 128 + sub * 32 + d];
            n2 += tmp[d] * tmp[d];
        }
        n2 = warp_sum4(n2);
        float tau = a.global ? 1.f + 0.1f * logf(fmaxf(1.f, (float)(q_pos + 1) / 8192.f)) : 1.f;
        float qn = tau * fminf(1.f, sqrtf(512.f / fmaxf(n2, 1e-6f))) * rsqrtf(128.f);
#pragma unroll
        for (int d = 0; d < 32; ++d) sh_q[r][sub * 32 + d] = tmp[d] * qn;
        if (sub == 0) {
            float rv[16];
            float rn = 0.f;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                rv[c] = rel[(size_t)(q_start + r) * NEU_STRIDE + gh * 16 + c] *
                        rscale[gh * 16 + c];
                rn += rv[c] * rv[c];
            }
            float rs = tau * fminf(1.f, sqrtf(64.f / fmaxf(rn, 1e-6f)));
#pragma unroll
            for (int c = 0; c < 16; ++c) sh_rel[r][c] = rv[c] * rs;
            sh_bias[r] = extra[gh];
        }
    } else {
#pragma unroll
        for (int d = 0; d < 32; ++d) sh_q[r][sub * 32 + d] = 0.f;
        if (sub == 0) {
#pragma unroll
            for (int c = 0; c < 16; ++c) sh_rel[r][c] = 0.f;
            sh_bias[r] = 0.f;
        }
    }
    if (threadIdx.x < BR) {
        sh_m[threadIdx.x] = 0.f;
        sh_l[threadIdx.x] = 1.f;
        sh_alpha[threadIdx.x] = 1.f;
    }
    __syncthreads();

    float out[32];
#pragma unroll
    for (int d = 0; d < 32; ++d) out[d] = 0.f;

    for (int k_start = k_min; k_start < k_end; k_start += BC) {
        const int k_len = min(BC, k_end - k_start);
        for (int idx = threadIdx.x; idx < BC * 32; idx += 128) {
            int c = idx >> 5, h4i = idx & 31;
            h4 v;
            if (c < k_len) {
                int kp = (k_start + c) % ring;
                v = ld4(cache + (size_t)kp * kv_row + (size_t)kh * 128 + h4i * 4);
            } else {
                v = h4{__float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f)};
            }
            *reinterpret_cast<h4*>(&sh_kv[c][h4i * 4]) = v;
        }
        __syncthreads();
        const bool need_rproj = q_min_pos < (k_start + k_len - 1 + 1024);
        for (int c = 0; c < k_len; ++c) {
            float part = 0.f;
#pragma unroll
            for (int d = 0; d < 32; ++d) {
                float kd = __half2float(sh_kv[c][sub * 32 + d]);
                part += (r < q_len) ? (sh_q[r][sub * 32 + d] * kd) : 0.f;
            }
            part = warp_sum4(part);
            if (sub == (c & 3)) {
                float val = -1e30f;
                if (r < q_len) {
                    const int kpos = k_start + c;
                    const int dd = q_pos - kpos;
                    if (dd >= 0 && dd < max_win) {
                        val = part;
                        if (need_rproj && dd < 1024) {
                            float z = 0.f;
#pragma unroll
                            for (int ch = 0; ch < 16; ++ch) z += sh_rel[r][ch] * rproj[ch * 1024 + dd];
                            val += z;
                        }
                        val -= sh_bias[r];
                    }
                }
                sh_s[r][c] = val;
            }
        }
        __syncthreads();
        if (sub == 0 && r < q_len) {
            float mx = -1e30f;
            for (int c = 0; c < k_len; ++c) mx = fmaxf(mx, sh_s[r][c]);
            if (mx > -1e29f) {
                float m_old = sh_m[r];
                float m_new = fmaxf(m_old, mx);
                float alpha = expf(m_old - m_new);
                float lsum = 0.f;
                for (int c = 0; c < k_len; ++c) {
                    float p = (sh_s[r][c] > -1e29f) ? expf(sh_s[r][c] - m_new) : 0.f;
                    sh_s[r][c] = p;
                    lsum += p;
                }
                sh_alpha[r] = alpha;
                sh_l[r] = sh_l[r] * alpha + lsum;
                sh_m[r] = m_new;
            } else {
                for (int c = 0; c < k_len; ++c) sh_s[r][c] = 0.f;
                sh_alpha[r] = 1.f;
            }
        }
        __syncthreads();
        for (int idx = threadIdx.x; idx < BC * 32; idx += 128) {
            int c = idx >> 5, h4i = idx & 31;
            h4 v;
            if (c < k_len) {
                int kp = (k_start + c) % ring;
                v = ld4(cache + (size_t)kp * kv_row + v_off + (size_t)kh * 128 + h4i * 4);
            } else {
                v = h4{__float2half(0.f), __float2half(0.f), __float2half(0.f), __float2half(0.f)};
            }
            *reinterpret_cast<h4*>(&sh_kv[c][h4i * 4]) = v;
        }
        __syncthreads();
        if (r < q_len) {
            float alpha = sh_alpha[r];
#pragma unroll
            for (int d = 0; d < 32; ++d) out[d] *= alpha;
            for (int c = 0; c < k_len; ++c) {
                float p = sh_s[r][c];
                if (p != 0.f) {
#pragma unroll
                    for (int d = 0; d < 32; ++d)
                        out[d] += p * __half2float(sh_kv[c][sub * 32 + d]);
                }
            }
        }
        __syncthreads();
    }
    if (r < q_len) {
        const size_t base = (size_t)(q_start + r) * NEU_STRIDE + gh * 128 + sub * 32;
        const float inv_l = 1.f / sh_l[r];
#pragma unroll
        for (int d = 0; d < 32; ++d) {
            size_t idx = base + d;
            y[idx] = (out[d] * inv_l) / (1.f + expf(-gate[idx]));
        }
    }
}

// Fused message gate (decode rows == 1): RMS-normalize both pair slices, project the 64-row
// low-rank gate, then apply the message gate. All 64 CTAs of a row are co-resident (block 256,
// ~18.5 KiB smem), so the low-rank -> message-gate hand-off uses a device counter spin.

// ================================================================ TP=2 communication (f32 exact)
struct NeuXchgState {
    uint64_t step_gen;
    uint32_t cta_arrive[4];
    uint32_t _pad[2];
    uint64_t cta_done_seq[4];
};
static_assert(sizeof(NeuXchgState) == 64, "NeuXchgState size");

#define NEU_FLAG_DESC_WORD 7

LF_DEV void neu_st_release_sys_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile uint64_t*)p = v;
#endif
}
// Writes the 64-bit RDMA proxy descriptor into `rem_flag[NEU_FLAG_DESC_WORD]` (word [7], byte
// offset 56 — same 64B cacheline as `seq` at word [0], matching `RDMA_FLAG_DESC_BYTE_OFF`)
// immediately before the system-scope release store to `rem_flag[0]`.
// Layout: region_id = 0 (inbox), byte_off = 0, byte_len = payload bytes.
LF_DEV void neu_release_desc(uint64_t* rem_flag, uint64_t seq, uint32_t byte_len) {
    uint64_t desc = (uint64_t)byte_len;
#if LF_ARCH >= 700
    asm volatile("st.global.wt.u64 [%0], %1;"
                 :: "l"(rem_flag + NEU_FLAG_DESC_WORD), "l"(desc) : "memory");
#else
    *(volatile uint64_t*)(rem_flag + NEU_FLAG_DESC_WORD) = desc;
#endif
    neu_st_release_sys_u64(rem_flag, seq);
}
LF_DEV uint64_t neu_ld_acquire_sys_u64(const uint64_t* p) {
#if LF_ARCH >= 700
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    uint64_t v = *(volatile const uint64_t*)p;
    __threadfence_system();
    return v;
#endif
}
LF_DEV void neu_st_release_gpu_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence();
    *(volatile uint64_t*)p = v;
#endif
}
LF_DEV uint64_t neu_ld_acquire_gpu_u64(const uint64_t* p) {
#if LF_ARCH >= 700
    uint64_t v;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#else
    uint64_t v = *(volatile const uint64_t*)p;
    __threadfence();
    return v;
#endif
}
LF_DEV void neu_st_wt_u4(uint4* dst, uint4 v) {
#if LF_ARCH >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *dst = v;
#endif
}
LF_DEV uint4 neu_ld_cv_u4(const uint4* src) {
#if LF_ARCH >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

// 1 thread: bump step_gen once at the start of each body pass.
LF_KERNEL(neu_xchg_begin, NeuXchgArgs) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        reinterpret_cast<NeuXchgState*>(a.state)->step_gen += 1ull;
    }
}

// Single-token decode exchange: block 256 (one CTA). Handles `d <= 3072` floats (<= 3 uint4/thread).
// add_local=1: symmetric partial sum (`dst[dst_off..] = src[src_off..] + peer`).
// add_local=0: asymmetric half exchange (`peer` written into `dst[dst_off..]`, no add).
LF_KERNEL(neu_xchg_fast, NeuXchgArgs) {
    __shared__ uint32_t s_aborted;
    NeuXchgState* st = reinterpret_cast<NeuXchgState*>(a.state);
    const int slot = a.sync_idx & 3;
    const uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    const int tid = threadIdx.x;
    const int n4 = a.d / 4;
    const uint4* src = reinterpret_cast<const uint4*>(
        reinterpret_cast<const float*>(a.src) + a.src_off);
    uint4* dst = reinterpret_cast<uint4*>(
        reinterpret_cast<float*>(a.dst) + a.dst_off);
    uint4* peer = reinterpret_cast<uint4*>(a.peer_inbox) + (size_t)slot * (a.slot_stride / 4);
    const uint4* loc = reinterpret_cast<const uint4*>(a.local_inbox) + (size_t)slot * (a.slot_stride / 4);
    uint64_t* rem_flag = reinterpret_cast<uint64_t*>(a.remote_flag) + slot * 16;
    const uint64_t* loc_flag = reinterpret_cast<const uint64_t*>(a.local_flag) + slot * 16;
    uint4 v[3];
    int idx[3];
    bool has[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        idx[k] = tid + k * 256;
        has[k] = idx[k] < n4;
        if (has[k]) {
            v[k] = src[idx[k]];
            neu_st_wt_u4(peer + idx[k], v[k]);
        }
    }
    __syncthreads();
    if (tid == 0) {
        neu_release_desc(rem_flag, seq, (uint32_t)a.d * 4u);
        uint64_t f;
        while ((f = neu_ld_acquire_sys_u64(loc_flag)) < seq) {}
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) return;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        if (has[k]) {
            uint4 p = neu_ld_cv_u4(loc + idx[k]);
            if (a.add_local) {
                uint4 s = v[k];
                float4 fs = *reinterpret_cast<float4*>(&s);
                float4 fp = *reinterpret_cast<float4*>(&p);
                float4 o = make_float4(fs.x + fp.x, fs.y + fp.y, fs.z + fp.z, fs.w + fp.w);
                dst[idx[k]] = *reinterpret_cast<uint4*>(&o);
            } else {
                dst[idx[k]] = p;
            }
        }
    }
}

// Pack strided rows of `d` floats into a contiguous `pack` buffer (DMA path).
LF_KERNEL(neu_xchg_pack, NeuXchgArgs) {
    const int r = blockIdx.y;
    if (r >= a.rows) return;
    const int n4 = a.d / 4;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= n4) return;
    const float4* src = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.src) + (size_t)r * a.row_stride + a.src_off);
    float4* pack = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(a.pack) + (size_t)r * a.d);
    pack[idx] = src[idx];
}

// Multi-row DMA sum (also releases the peer flag after the stream-ordered DtoH copy).
LF_KERNEL(neu_xchg_sum, NeuXchgArgs) {
    __shared__ uint32_t s_aborted;
    NeuXchgState* st = reinterpret_cast<NeuXchgState*>(a.state);
    const int slot = a.sync_idx & 3;
    const uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    const uint64_t* loc_flag = reinterpret_cast<const uint64_t*>(a.local_flag) + slot * 16;
    uint64_t* rem_flag = reinterpret_cast<uint64_t*>(a.remote_flag) + slot * 16;
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        neu_release_desc(rem_flag, seq, (uint32_t)a.elems * 4u);
        uint64_t f;
        while ((f = neu_ld_acquire_sys_u64(loc_flag)) < seq) {}
        neu_st_release_gpu_u64(&st->cta_done_seq[slot], f);
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    } else if (threadIdx.x == 0) {
        uint64_t f;
        while ((f = neu_ld_acquire_gpu_u64(&st->cta_done_seq[slot])) < seq) {}
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) return;
    const int n4 = a.elems / 4;
    const int n4_row = a.d / 4;
    const int idx = blockIdx.x * 512 + threadIdx.x;
    if (idx >= n4) return;
    const int r = idx / n4_row;
    const int c4 = idx % n4_row;
    const uint4* inbox = reinterpret_cast<const uint4*>(a.local_inbox) +
                         (size_t)slot * (a.slot_stride / 4);
    const float4* src = reinterpret_cast<const float4*>(
        reinterpret_cast<const float*>(a.src) + (size_t)r * a.row_stride + a.src_off);
    float4* dst = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(a.dst) + (size_t)r * a.row_stride + a.dst_off);
    uint4 p = neu_ld_cv_u4(inbox + idx);
    if (a.add_local) {
        float4 fp = *reinterpret_cast<float4*>(&p);
        float4 fs = src[c4];
        dst[c4] = make_float4(fs.x + fp.x, fs.y + fp.y, fs.z + fp.z, fs.w + fp.w);
    } else {
        dst[c4] = *reinterpret_cast<float4*>(&p);
    }
}

// TP=2 expert-parallel route filter (in place): keep routes for `rank`, remap to 0..63, zero `rw`
// and set id=128 (skipped by link_routes / expert kernels) for the peer's routes.

// Convert rows of `n` f32 values to half (row-strided).

// Strided row-wise add: dst = a + b.
LF_KERNEL(neu_add_rows, NeuAddRowsArgs) {
    const int j = blockIdx.x * 256 + threadIdx.x;
    const int r = blockIdx.y;
    if (j >= a.n || r >= a.rows) return;
    const size_t off = (size_t)r * a.stride + j;
    reinterpret_cast<float*>(a.dst)[off] =
        reinterpret_cast<const float*>(a.a)[off] + reinterpret_cast<const float*>(a.b)[off];
}

// ================================================================ Router / route grouping
// Grid (rows, 1), block 32 (one warp per token row).
LF_KERNEL(neu_route, NeuRouteArgs) {
    const int row = blockIdx.x;
    if (row >= a.rows) return;
    const int lane = threadIdx.x; // 0..31
    const float* scores = reinterpret_cast<const float*>(a.scores) + (size_t)row * NEU_STRIDE;
    const float* bias = reinterpret_cast<const float*>(a.bias) + (size_t)a.layer * 128;
    float a0, a1, a2, a3, b0, b1, b2, b3;
    {
        int i0 = lane, i1 = lane + 32, i2 = lane + 64, i3 = lane + 96;
        a0 = 1.f / (1.f + expf(-scores[i0]));
        a1 = 1.f / (1.f + expf(-scores[i1]));
        a2 = 1.f / (1.f + expf(-scores[i2]));
        a3 = 1.f / (1.f + expf(-scores[i3]));
        b0 = a0 + bias[i0];
        b1 = a1 + bias[i1];
        b2 = a2 + bias[i2];
        b3 = a3 + bias[i3];
    }
    uint32_t oids[8];
    float orw[8];
    float tot = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float m = fmaxf(fmaxf(b0, b1), fmaxf(b2, b3));
        int li = (b0 == m) ? 0 : ((b1 == m) ? 1 : ((b2 == m) ? 2 : 3));
        float mx = warp_max_i(m);
        int cand = (m == mx) ? (lane + 32 * li) : 0x7fffffff;
        int best = warp_min_int(cand);
        int bk = best >> 5;
        float sel_own = (bk == 0) ? a0 : ((bk == 1) ? a1 : ((bk == 2) ? a2 : a3));
        float prob = __shfl_sync(0xffffffffu, sel_own, best & 31);
        if (lane == best - 32 * bk) {
            if (bk == 0) b0 = -INFINITY;
            else if (bk == 1) b1 = -INFINITY;
            else if (bk == 2) b2 = -INFINITY;
            else b3 = -INFINITY;
        }
        if (lane == 0) {
            oids[j] = (uint32_t)best;
            orw[j] = prob;
        }
        tot += prob;
    }
    if (lane == 0) {
        float mul = 8.f / (tot + 1e-20f);
        uint32_t* dst_ids = reinterpret_cast<uint32_t*>(a.ids) + (size_t)row * 8;
        float* dst_rw = reinterpret_cast<float*>(a.rw) + (size_t)row * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst_ids[j] = oids[j];
            dst_rw[j] = orw[j] * mul;
        }
    }
}

LF_KERNEL(neu_link_routes, NeuLinkArgs) {
    if (threadIdx.x != 0) return;
    __shared__ uint32_t counts[128];
    __shared__ int gidx[128];
    const uint32_t* ids = reinterpret_cast<const uint32_t*>(a.ids);
    uint16_t* slots = reinterpret_cast<uint16_t*>(a.slots);
    uint32_t* ge = reinterpret_cast<uint32_t*>(a.group_expert);
    uint32_t* gl = reinterpret_cast<uint32_t*>(a.group_len);
    for (int i = 0; i < 128; ++i) {
        counts[i] = 0;
        gidx[i] = -1;
    }
    for (int i = 0; i < a.max_groups; ++i) gl[i] = 0;
    uint32_t ng = 0;
    const int nslots = a.rows * 8;
    for (int s = 0; s < nslots; ++s) {
        uint32_t e = ids[s];
        if (e >= 128) continue;
        uint32_t c = counts[e];
        if ((c & 31u) == 0) {
            if ((int)ng >= a.max_groups) break;
            gidx[e] = (int)ng;
            ge[ng] = e;
            gl[ng] = 0;
            ng++;
        }
        uint32_t g = (uint32_t)gidx[e];
        slots[(size_t)g * 32 + (c & 31u)] = (uint16_t)s;
        counts[e] = c + 1;
        gl[g] += 1;
    }
    reinterpret_cast<uint32_t*>(a.n_groups_out)[0] = ng;
}

// ================================================================ Tier-3 head rows (fused rate 8)
LF_KERNEL(neu_tail, NeuTailArgs) {
    const int rg = blockIdx.x;
    const int row_t = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    __shared__ uint2 sh_sign[16];
    __shared__ float red[4][32];
    init_sign_table(sh_sign, tid);
    __syncthreads();
    const uint8_t* group_base =
        reinterpret_cast<const uint8_t*>(a.pay) + (size_t)rg * (4 * 576 * 8);
    const __half* xrow = reinterpret_cast<const __half*>(a.x) +
                         (size_t)row_t * a.x_row_stride_h4 * 4 + (size_t)a.x_off_h4 * 4;
    const __half* book = reinterpret_cast<const __half*>(a.book);
    float sum = 0.f;
    for (int b = warp; b < 36; b += 4) {
        const uint32_t tile = b / 9, blk = b % 9;
        const __half* xb = xrow + (size_t)b * 64;
        fused_block_apply(group_base, 8u, lane, tile, blk, [&](uint32_t j, uint32_t code) {
            float4 w = decode_lut(book, sh_sign, code);
            h4 xv = ld4(xb + j * 4);
            sum += dot4f(w, h4_to_f4(xv));
        });
    }
    red[warp][lane] = sum;
    __syncthreads();
    if (warp == 0) {
        float total = (red[0][lane] + red[1][lane]) + (red[2][lane] + red[3][lane]);
        const size_t r = (size_t)rg * 32 + lane;
        const __half* al = reinterpret_cast<const __half*>(a.al) + r;
        reinterpret_cast<float*>(a.y)[(size_t)row_t * a.out_row_stride + a.out_off + r] =
            (total * (1.f / 36.f)) * __half2float(*al);
    }
}

// ================================================================ Softcap unpermute + winners
LF_KERNEL(neu_unpermute, NeuUnpermuteArgs) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int i = blockIdx.x * 256 + tid;
    const float* logits = reinterpret_cast<const float*>(a.logits) + (size_t)row * a.logits_stride;
    const uint32_t* perm = reinterpret_cast<const uint32_t*>(a.perm);
    float score = -INFINITY;
    if (i < NEU_VOCAB) {
        float lg = __ldg(logits + perm[i]);
        score = 30.f * tanhf(lg / 30.f);
        if (a.write_scores && row == 0) reinterpret_cast<float*>(a.result)[i] = score;
    }
    float best = warp_max_i(score);
    uint32_t id = warp_min(score == best ? (uint32_t)i : 0xffffffffu);
    if ((tid & 31) == 0) {
        uint32_t* cand = reinterpret_cast<uint32_t*>(a.candidates) +
                         ((size_t)row * NEU_WINNERS + i / 32) * 2;
        cand[0] = __float_as_uint(best);
        cand[1] = id;
    }
}

LF_KERNEL(neu_copy, NeuCopyArgs) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.n) return;
    reinterpret_cast<float*>(a.dst)[(size_t)row * NEU_STRIDE + a.dst_off + i] =
        reinterpret_cast<const float*>(a.src)[(size_t)row * NEU_STRIDE + a.src_off + i];
}

// ================================================================ EAGLE3 draft kernels
LF_KERNEL(neu_tap, NeuTapArgs) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= NEU_D) return;
    reinterpret_cast<float*>(a.taps)[(size_t)row * NEU_STRIDE + (size_t)a.tap * NEU_D + i] =
        reinterpret_cast<const float*>(a.x)[(size_t)row * NEU_STRIDE + i];
}

LF_KERNEL(neu_fuse, NeuFuseArgs) {
    const int g = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* taps = reinterpret_cast<const float*>(a.taps) + (size_t)row * NEU_STRIDE;
    const float* tn = reinterpret_cast<const float*>(a.tap_norms);
    const float* mix = reinterpret_cast<const float*>(a.mix) + (size_t)g * NEU_STRIDE;
    float* y = reinterpret_cast<float*>(a.y) + (size_t)row * NEU_STRIDE + (size_t)g * NEU_D;
    float sum[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) sum[i] = 0.f;
    for (int k = 0; k < 4; ++k) {
        const float* x = taps + (size_t)k * NEU_D;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        float ss = 0.f;
        for (int i = tid; i < NEU_D / 4; i += 256) {
            float4 v = x4[i];
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        float total = block_sum8(ss, red);
        float scale = rsqrtf(total / (float)NEU_D + 1e-6f);
        for (int a_ = 0; a_ < 9; ++a_) {
            int j = tid + 256 * a_;
            if (j < NEU_D) sum[a_] += x[j] * scale * tn[k * NEU_D + j] * mix[k * NEU_D + j];
        }
        __syncthreads();
    }
    for (int a_ = 0; a_ < 9; ++a_) {
        int j = tid + 256 * a_;
        if (j < NEU_D) y[j] = sum[a_];
    }
}

LF_KERNEL(neu_draft_norm, NeuDraftNormArgs) {
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const float* x = reinterpret_cast<const float*>(a.x) + (size_t)row * NEU_STRIDE +
                     (size_t)a.ch * NEU_D;
    const float* w = reinterpret_cast<const float*>(a.w);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float ss = 0.f;
    for (int i = tid; i < NEU_D / 4; i += 256) {
        float4 v = x4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    float total = block_sum8(ss, red);
    float scale = rsqrtf(total / (float)NEU_D + 1e-6f);
    if (a.ch == 3) {
        uint32_t pos = *reinterpret_cast<const uint32_t*>(a.pos);
        float* base = reinterpret_cast<float*>(a.base) +
                      (size_t)((pos + (uint32_t)row) % (uint32_t)(1024 + 512)) * NEU_D;
        for (int j = tid; j < NEU_D; j += 256) base[j] = x[j] * scale * w[j];
    } else {
        __half* y = reinterpret_cast<__half*>(a.y) + (size_t)row * NEU_STRIDE;
        for (int j = tid; j < NEU_D; j += 256) y[j] = __float2half(x[j] * scale * w[j]);
    }
}

LF_KERNEL(neu_draft_input, NeuDraftInputArgs) {
    const int tid = threadIdx.x;
    __shared__ float red[8];
    const uint32_t* step = reinterpret_cast<const uint32_t*>(a.step);
    const float* emb = reinterpret_cast<const float*>(a.emb);
    const float* bias = reinterpret_cast<const float*>(a.bias);
    const float* gt = reinterpret_cast<const float*>(a.gt);
    const float* gr = reinterpret_cast<const float*>(a.gr);
    const float* rn = reinterpret_cast<const float*>(a.rn);
    float* h = reinterpret_cast<float*>(a.h);
    float scale = 0.f;
    if (step[1]) {
        float ss = 0.f;
        for (int j = tid; j < NEU_D; j += 256) ss += h[j] * h[j];
        float total = block_sum8(ss, red);
        scale = rsqrtf(total / (float)NEU_D + 1e-6f);
    }
    const float* base = reinterpret_cast<const float*>(a.base) +
                        (size_t)((step[0] - 1) % (uint32_t)(1024 + 512)) * NEU_D;
    for (int j = tid; j < NEU_D; j += 256) {
        float v = step[1] ? gr[j] * h[j] * scale * rn[j] : gt[j] * base[j];
        h[j] = emb[j] + bias[j] + v;
    }
}

LF_KERNEL(neu_draft_kv, NeuDraftKvArgs) {
    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int t = threadIdx.x;
    const bool is_q = head >= 8;
    const int j = (head % 8) * 128 + t;
    const uint32_t* step = reinterpret_cast<const uint32_t*>(a.step);
    const uint32_t pos = step[0] + (a.chain ? step[1] : (uint32_t)row);
    __shared__ float sh[128];
    __shared__ float r4[4];
    const float* src = is_q ? reinterpret_cast<const float*>(a.q) + (size_t)(head - 8) * 128
                            : reinterpret_cast<const float*>(a.k) + (size_t)row * NEU_STRIDE +
                                  (size_t)head * 128;
    float av = src[t];
    float ws = warp_sum(av * av);
    if ((t & 31) == 0) r4[t >> 5] = ws;
    __syncthreads();
    float tot = (r4[0] + r4[1]) + (r4[2] + r4[3]);
    float scale = rsqrtf(tot / 128.f + 1e-6f);
    const float* nw = reinterpret_cast<const float*>(is_q ? a.qw : a.nw);
    float x = av * scale * nw[t];
    sh[t] = x;
    __syncthreads();
    float angle = (float)pos * powf(1000000.f, -(float)(t % 64) / 64.f);
    float partner = sh[t ^ 64];
    float z = x * cosf(angle) + (t < 64 ? -1.f : 1.f) * partner * sinf(angle);
    if (is_q) {
        reinterpret_cast<float*>(a.query)[(size_t)(head - 8) * 128 + t] = z;
    } else {
        uint32_t offset = (a.chain ? step[1] : (pos % (uint32_t)a.ctx_win)) * 2048u;
        __half* kv = reinterpret_cast<__half*>(a.kv);
        kv[offset + j] = __float2half(z);
        kv[offset + j + 1024] =
            __float2half(reinterpret_cast<const float*>(a.v)[(size_t)row * NEU_STRIDE + j]);
    }
}

LF_KERNEL(neu_draft_attn, NeuDraftAttnArgs) {
    const int h = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, part = t >> 5;
    const uint32_t* step = reinterpret_cast<const uint32_t*>(a.step);
    const int past = min((int)step[0], a.win);
    float4 vec = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(a.q) + (size_t)h * 128)[lane];
    const float sc = rsqrtf(128.f);
    vec.x *= sc; vec.y *= sc; vec.z *= sc; vec.w *= sc;
    float mx = -1e30f, sum = 0.f;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    const __half* ctx = reinterpret_cast<const __half*>(a.ctx);
    const __half* chain = reinterpret_cast<const __half*>(a.chain);
    for (int k = part; k <= past + (int)step[1]; k += 4) {
        const __half* kvp;
        if (k < past) {
            int slot = ((int)step[0] - past + k) % (a.win + 512);
            kvp = ctx + (size_t)slot * 2048 + (size_t)(h / 3) * 128 + lane * 4;
        } else {
            kvp = chain + (size_t)(k - past) * 2048 + (size_t)(h / 3) * 128 + lane * 4;
        }
        h4 kk = ld4(kvp);
        h4 vv = ld4(kvp + 1024);
        float score = warp_sum(dot4f(vec, h4_to_f4(kk)));
        float m = fmaxf(mx, score);
        float aa = expf(mx - m), b = expf(score - m);
        sum = sum * aa + b;
        float4 vf = h4_to_f4(vv);
        acc.x = acc.x * aa + b * vf.x;
        acc.y = acc.y * aa + b * vf.y;
        acc.z = acc.z * aa + b * vf.z;
        acc.w = acc.w * aa + b * vf.w;
        mx = m;
    }
    __shared__ float4 partial[128];
    __shared__ float2 stats[4];
    partial[t] = acc;
    if (!lane) stats[part] = make_float2(sum, mx);
    __syncthreads();
    if (!part) {
        float mx2 = fmaxf(fmaxf(stats[0].y, stats[1].y), fmaxf(stats[2].y, stats[3].y));
        float s2 = 0.f;
        float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int k = 0; k < 4; ++k) {
            float aa = expf(stats[k].y - mx2);
            s2 += stats[k].x * aa;
            float4 p = partial[k * 32 + lane];
            a2.x += p.x * aa;
            a2.y += p.y * aa;
            a2.z += p.z * aa;
            a2.w += p.w * aa;
        }
        h4 o;
        o.x = __float2half(a2.x / s2);
        o.y = __float2half(a2.y / s2);
        o.z = __float2half(a2.z / s2);
        o.w = __float2half(a2.w / s2);
        reinterpret_cast<h4*>(a.y)[(size_t)h * 32 + lane] = o;
    }
}

LF_KERNEL(neu_draft_add, NeuDraftAddArgs) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.n) return;
    reinterpret_cast<float*>(a.h)[(size_t)row * a.h_row_stride + i] +=
        reinterpret_cast<const float*>(a.v)[(size_t)row * a.v_row_stride + i];
}

LF_KERNEL(neu_draft_silu, NeuDraftSiluArgs) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.n) return;
    float x = reinterpret_cast<const float*>(a.x)[(size_t)row * NEU_STRIDE + i];
    float u = reinterpret_cast<const float*>(a.u)[(size_t)row * NEU_STRIDE + i];
    reinterpret_cast<__half*>(a.y)[(size_t)row * NEU_STRIDE + i] =
        __float2half(x * u / (1.f + expf(-x)));
}

LF_KERNEL(neu_draft_pick, NeuDraftPickArgs) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int tid = threadIdx.x;
    float score = i < a.n ? reinterpret_cast<const float*>(a.x)[i] : -INFINITY;
    float best = warp_max_i(score);
    uint32_t tok = 0xffffffffu;
    if (i < a.n && score == best) tok = reinterpret_cast<const uint32_t*>(a.ids)[i];
    tok = warp_min(tok);
    if ((tid & 31) == 0) {
        uint32_t* y = reinterpret_cast<uint32_t*>(a.y) + (size_t)(i / 32) * 2;
        y[0] = __float_as_uint(best);
        y[1] = tok;
    }
}

LF_KERNEL(neu_restore, NeuRestoreArgs) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= a.rows) return;
    const uint32_t used = *reinterpret_cast<const uint32_t*>(a.step);
    float4* h = reinterpret_cast<float4*>(a.h);
    h[i] = h[i + (size_t)used * (size_t)(a.snapshot_stride / 4)];
}
