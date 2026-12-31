// Native zero-cuBLAS / zero-NCCL CUDA kernel suite for Meta Muse Glimmer 1.5 (`muse-glimmer`):
// - Unweighted embedding RMSNorm + pre-attn RMSNorm + inline `Q8_1_16` quant (`gl_emb_norm_q8`)
// - Fused post-attn/post-ffn RMSNorm + residual add + optional DFlash-2 tap (BF16) + next pre-norm + `Q8_1_16`
// - Per-head `hd=128` Q/K RMSNorm + interleaved RoPE (SWA layers only) + packed F16 GQA KV store
// - GQA shared-KV Split-K decode (`gl_attn_decode_gqa`), FlashAttention-2 HMMA prefill/verify with
//   split-K (`gl_q4k_attn_prefill_tc`), and fused gated-attention reduce+quant (`gl_q4k_attn_reduce_gate_q8`)
// - Generic N-rank (`N = 2 | 4`) host-mapped posted-write AllReduce + vocab-parallel argmax (`tpn_*`)
#include "qsc_common.cuh"
#include "glimmer_q4k.cuh"

struct GlimmerEmbArgs {
    const float* raw_emb;
    float* h;
    const float* pre_norm_w;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t m;
    int32_t dim;
    float eps;
    int32_t _pad;
};

struct GlimmerPostArgs {
    const void* sub_in;      // f32* or bf16_t* (bit0 flags)
    float* h;
    const float* post_norm_w;
    const float* pre_norm_w;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    bf16_t* tap_out;
    int32_t m;
    int32_t dim;
    int32_t flags;
    int32_t tap_col_off;
    int32_t tap_row_stride;
    float eps_post;
    float eps_pre;
    int32_t _pad;
};

struct GlimmerQ4kAttnArgs {
    float* q;
    const float* k_in;
    const float* v_in;
    const float* qk_norms;
    uint32_t* kv_cache;
    float* part_o;
    float2* part_ml;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    const float* gate;
    const int32_t* frame;
    int32_t m;
    int32_t n_head;
    int32_t n_kv;
    int32_t layer_slot;
    int32_t kv_len;
    int32_t n_swa;
    int32_t split_k;
    int32_t flags;
    float eps;
    float rope_base;
    float scale;
    int32_t _pad;
    const float* q_src;
    int32_t q_split;
    int32_t k_split;
    int32_t v_split;
    int32_t gate_split;
};
static_assert(sizeof(GlimmerQ4kAttnArgs) == 168, "GlimmerQ4kAttnArgs ABI mismatch");

struct GlimmerTpArgs {
    void* state;
    const float* local_in;
    float* sum_out;
    float* inboxes;
    uint64_t* flags;
    void* pkts;
    int32_t* out_toks;
    int32_t rank;
    int32_t n_ranks;
    int32_t slot_stride_elems;
    int32_t rows;
    int32_t hidden;
    int32_t sync_idx;
    int32_t syncs_per_step;
    int32_t local_vocab;
    int32_t vocab_offset;
    int32_t unpadded_vocab;
    int32_t _pad;
    int32_t _pad2;
};

static_assert(sizeof(GlimmerEmbArgs) == 64, "GlimmerEmbArgs ABI mismatch");
static_assert(sizeof(GlimmerPostArgs) == 96, "GlimmerPostArgs ABI mismatch");
static_assert(sizeof(GlimmerTpArgs) == 104, "GlimmerTpArgs ABI mismatch");

#define GLIMMER_TP_SLOTS 4
// Descriptor word index inside each 128B (16 x uint64_t) flag slot (byte offset 56, matching
// `RDMA_FLAG_DESC_BYTE_OFF` in `rdma_proxy.rs` and `TP2_FLAG_DESC_WORD` in `tp_comm.cu`).
#define GL_TP_FLAG_DESC_WORD 7
static const float GL_LOG2E = 1.4426950408889634074f;

struct GlimmerTpState {
    uint64_t step_gen;
    uint32_t cta_arrive[GLIMMER_TP_SLOTS];
    uint32_t _pad_cfg[2];
    uint64_t cta_done_seq[GLIMMER_TP_SLOTS];
};

struct GlimmerPkt {
    float max_val;
    int32_t best_tok;
    float pad0;
    int32_t pad1;
};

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

template<bool ALL_OUTPUTS = false>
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
    if (ALL_OUTPUTS || dst_bf16) dst_bf16[elem_off + lane] = b;
    if (!ALL_OUTPUTS && (!dst_q8 || !dst_ds)) return;
    float v = lf_bf(b);
#if LF_ARCH >= 800
    // Absolute values have the same ordering as their unsigned bit patterns.
    float amax = __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(fabsf(v))));
#else
    float amax = lf_warp_max(fabsf(v));
#endif
    float d = amax / 127.f;
    // In an all-zero warp v is zero, so any finite multiplier gives q=0.
    float inv = 127.f / (amax > 0.f ? amax : 1.f);
    int q = max(-127, min(127, __float2int_rn(v * inv)));
    dst_q8[elem_off + lane] = (int8_t)q;
#if LF_ARCH >= 800
    // One warp-wide REDUX for both 16-element groups. Biasing the signed
    // bytes makes each subtotal 0..4064, so there's no carry into its peer.
    int shift = lane & 16;
    unsigned sums = __reduce_add_sync(0xffffffffu, (unsigned)(q + 127) << shift);
    int s16 = (int)((sums >> shift) & 0xffffu) - 16 * 127;
#else
    int s16 = q;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        s16 += __shfl_xor_sync(0xffffffffu, s16, off);
    }
#endif
    if ((lane & 15) == 0) dst_ds[ds16_off + (lane >> 4)] = make_float2(d, d * (float)s16);
}

LF_DEV float gl_block_sum_n(float v, float* sm, int nwarps, bool reuse = true) {
    v = lf_warp_sum(v);
    int w = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (lane == 0) sm[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < nwarps; ++i) t += sm[i];
    if (reuse) __syncthreads();
    return t;
}

// ======================= Elementwise norm/residual/quant kernels =======================

// 0: Unweighted embedding RMSNorm -> h (f32 residual base), then pre-attn RMSNorm -> bf16 + Q8_1_16.
// grid = [m, 1, 1], block = [512, 1, 1] for H == 6656 (13 elems/thread), else [256, 1, 1] (generic).
LF_KERNEL(gl_emb_norm_q8, GlimmerEmbArgs) {
    lf_pdl_wait();
    __shared__ float sm[32];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nb = (int)blockDim.x;
    int nwarps = nb >> 5;
    int n = a.dim;
    int64_t base = (int64_t)row * n;

    if (n == 6656 && nb == 512) {
        float rv[13];
        float ss0 = 0.f;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int idx = k * 512 + tid;
            float v = a.raw_emb[base + idx];
            rv[k] = v;
            ss0 = fmaf(v, v, ss0);
        }
        float sc0 = rsqrtf(gl_block_sum_n(ss0, sm, nwarps) * (1.f / 6656.f) + a.eps);
        float hreg[13];
        float ss1 = 0.f;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int idx = k * 512 + tid;
            float hv = rv[k] * sc0;
            hreg[k] = hv;
            a.h[base + idx] = hv;
            ss1 = fmaf(hv, hv, ss1);
        }
        float sc1 = rsqrtf(gl_block_sum_n(ss1, sm, nwarps) * (1.f / 6656.f) + a.eps);
        int64_t ds_row = (int64_t)row * 416;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int b32 = k * 16 + wid;
            int idx = b32 * 32 + lane;
            float y = hreg[k] * sc1 * __ldg(a.pre_norm_w + idx);
            gl_warp_store_bf16_q8(y, base + b32 * 32, ds_row + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
        lf_pdl_launch();
        return;
    }

    float ss0 = 0.f;
    for (int i = tid; i < n; i += nb) {
        float v = a.raw_emb[base + i];
        ss0 = fmaf(v, v, ss0);
    }
    float sc0 = rsqrtf(gl_block_sum_n(ss0, sm, nwarps) / (float)n + a.eps);
    float ss1 = 0.f;
    for (int i = tid; i < n; i += nb) {
        float hv = a.raw_emb[base + i] * sc0;
        a.h[base + i] = hv;
        ss1 = fmaf(hv, hv, ss1);
    }
    float sc1 = rsqrtf(gl_block_sum_n(ss1, sm, nwarps) / (float)n + a.eps);
    int n_blk32 = n >> 5;
    int64_t ds_row = (int64_t)row * (n >> 4);
    for (int b32 = wid; b32 < n_blk32; b32 += nwarps) {
        int idx = b32 * 32 + lane;
        float y = a.h[base + idx] * sc1 * __ldg(a.pre_norm_w + idx);
        gl_warp_store_bf16_q8(y, base + b32 * 32, ds_row + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// 1: Fused post_norm(y) + residual h += post_norm(y) + optional DFlash2 tap + pre_norm(h) -> bf16/Q8_1_16.
// grid = [m, 1, 1], block = [512, 1, 1] for H == 6656, else [256, 1, 1].
template<bool MergePair>
__device__ __forceinline__ void gl_post_norm(const GlimmerPostArgs& a) {
    lf_pdl_wait();
    __shared__ float sm[32];
    int row = (int)blockIdx.x;
    if (row >= a.m || a.dim <= 0) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nb = (int)blockDim.x;
    int nwarps = nb >> 5;
    int n = a.dim;
    int64_t base = (int64_t)row * n;
    bool sub_bf16 = (a.flags & 1) != 0;
    const bf16_t* sub_b = (const bf16_t*)a.sub_in;
    const float* sub_f = (const float*)a.sub_in;

    if (n == 6656 && nb == 512 && !sub_bf16 && a.out_bf16 && a.out_q8 && a.out_ds) {
        // Gather the row and both weights before any residual/tap stores.
        // Otherwise alias checks serialize 13 global load/store pairs.
        float ry[13], residual[13], post[13], pre[13];
        float ss_y = 0.f;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int idx = k * 512 + tid;
            float yv = sub_f[base + idx];
            if (MergePair) yv += sub_f[(int64_t)a.m * 6656 + base + idx];
            ry[k] = yv;
            residual[k] = a.h[base + idx];
            post[k] = __ldg(a.post_norm_w + idx);
            pre[k] = __ldg(a.pre_norm_w + idx);
            ss_y = fmaf(yv, yv, ss_y);
        }
        // Use disjoint warp-sum slots; no second barrier for scratch reuse.
        float sc_y = rsqrtf(gl_block_sum_n(ss_y, sm, 16, false) * (1.f / 6656.f) + a.eps_post);
        float ss_h = 0.f;
        bool do_tap = a.tap_out != nullptr;
        int64_t tap_base = (int64_t)row * a.tap_row_stride + a.tap_col_off;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int idx = k * 512 + tid;
            float hv = residual[k] + ry[k] * sc_y * post[k];
            a.h[base + idx] = hv;
            ry[k] = hv;
            if (do_tap) a.tap_out[tap_base + idx] = lf_tobf(hv);
            ss_h = fmaf(hv, hv, ss_h);
        }
        float sc_h = rsqrtf(gl_block_sum_n(ss_h, sm + 16, 16, false) * (1.f / 6656.f) + a.eps_pre);
        int64_t ds_row = (int64_t)row * 416;
#pragma unroll
        for (int k = 0; k < 13; ++k) {
            int b32 = k * 16 + wid;
            float v = ry[k] * sc_h * pre[k];
            gl_warp_store_bf16_q8<true>(v, base + b32 * 32, ds_row + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
        lf_pdl_launch();
        return;
    }

    float ss_y = 0.f;
    for (int i = tid; i < n; i += nb) {
        float yv = sub_bf16 ? lf_bf(sub_b[base + i]) : sub_f[base + i];
        ss_y = fmaf(yv, yv, ss_y);
    }
    float sc_y = rsqrtf(gl_block_sum_n(ss_y, sm, nwarps) / (float)n + a.eps_post);
    bool do_tap = a.tap_out != nullptr;
    int64_t tap_base = (int64_t)row * a.tap_row_stride + a.tap_col_off;
    float ss_h = 0.f;
    for (int i = tid; i < n; i += nb) {
        float yv = sub_bf16 ? lf_bf(sub_b[base + i]) : sub_f[base + i];
        float hv = a.h[base + i] + yv * sc_y * __ldg(a.post_norm_w + i);
        a.h[base + i] = hv;
        if (do_tap) a.tap_out[tap_base + i] = lf_tobf(hv);
        ss_h = fmaf(hv, hv, ss_h);
    }
    float sc_h = rsqrtf(gl_block_sum_n(ss_h, sm, nwarps) / (float)n + a.eps_pre);
    int n_blk32 = n >> 5;
    int64_t ds_row = (int64_t)row * (n >> 4);
    for (int b32 = wid; b32 < n_blk32; b32 += nwarps) {
        int idx = b32 * 32 + lane;
        float v = a.h[base + idx] * sc_h * __ldg(a.pre_norm_w + idx);
        gl_warp_store_bf16_q8(v, base + b32 * 32, ds_row + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
    }
    lf_pdl_launch();
}

// ======================= Attention kernels =======================

extern "C" __global__ LF_LB_SM121(512, 2, 1) void gl_post_norm_res_pre_norm_q8(const __grid_constant__ GlimmerPostArgs a) {
    gl_post_norm<false>(a);
}

// Single GPU, H=6656: fold the two ordered Wo/down partials into the RMS input.
extern "C" __global__ __launch_bounds__(512, 1) void gl_post_norm_pair_q8(const __grid_constant__ GlimmerPostArgs a) {
    gl_post_norm<true>(a);
}

// 2: Per-head Q/K RMSNorm (`hd = 128`) + optional normal interleaved RoPE + packed F16 KV store.
// grid = [n_head + n_kv, m, 1], block = [128, 1, 1].
LF_KERNEL(gl_q4k_qk_norm_rope_kv, GlimmerQ4kAttnArgs) {
    lf_pdl_wait();
    __shared__ float sm[4];
    __shared__ float sv[128];
    int wg = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m || wg >= a.n_head + a.n_kv) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t pos = (uint32_t)(a.frame[0] + m);
    bool is_swa = (a.flags & 1) != 0;
    bool use_rope = (a.flags & 2) != 0;
    bool is_q = wg < a.n_head;

    float val, vv = 0.f;
    if (is_q) {
        int64_t idx = ((int64_t)m * a.n_head + wg) * 128 + tid;
        if (a.q_src != nullptr && a.q_split > 1) {
            int64_t plane = (int64_t)a.m * a.n_head * 128;
            float acc = 0.f;
#pragma unroll 2
            for (int sk = 0; sk < a.q_split; ++sk) acc += a.q_src[(int64_t)sk * plane + idx];
            val = acc;
        } else {
            val = a.q[idx];
        }
    } else {
        int kh = wg - a.n_head;
        int64_t idx = ((int64_t)m * a.n_kv + kh) * 128 + tid;
        // Narrow K/V projections can have many split planes. Fetch both
        // before the RMS barriers and preserve the original reduction order.
        int64_t plane = (int64_t)a.m * a.n_kv * 128;
        if (a.k_split == 26 && a.v_split == 26) {
            val = 0.f;
#pragma unroll
            for (int sk = 0; sk < 26; ++sk) {
                val += a.k_in[sk * plane + idx];
                vv += a.v_in[sk * plane + idx];
            }
        } else {
            val = a.k_in[idx];
            vv = a.v_in[idx];
#pragma unroll 4
            for (int sk = 1; sk < a.k_split; ++sk) val += a.k_in[sk * plane + idx];
#pragma unroll 4
            for (int sk = 1; sk < a.v_split; ++sk) vv += a.v_in[sk * plane + idx];
        }
    }
    float ss = val * val;
    ss = lf_warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float sc = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.f / 128.f) + a.eps);
    float w = __ldg(a.qk_norms + (is_q ? 0 : 128) + tid);
    sv[tid] = val * sc * w;
    __syncthreads();

    if (use_rope && tid < 64) {
        float x0 = sv[2 * tid];
        float x1 = sv[2 * tid + 1];
        float freq = powf(a.rope_base, -2.f * (float)tid * (1.f / 128.f));
        // Tree rows (`frame[2] == 1`) have distinct physical KV slots but share RoPE positions
        // at equal depth. Segmented batch rows (`frame[2] == 2`) read logical RoPE positions
        // from `frame[4 + m]`.
        uint32_t fmode = a.frame[2];
        uint32_t logical = (fmode == 1u)
            ? (a.frame[0] + __popc(a.frame[3 + m]) - 1)
            : ((fmode == 2u) ? a.frame[4 + m] : pos);
        float ang = (float)logical * freq;
        float sn, cs;
        __sincosf(ang, &sn, &cs);
        sv[2 * tid] = x0 * cs - x1 * sn;
        sv[2 * tid + 1] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (is_q) {
        a.q[((int64_t)m * a.n_head + wg) * 128 + tid] = sv[tid];
    } else {
        int kh = wg - a.n_head;
        uint32_t slot = is_swa ? (pos % (uint32_t)a.kv_len) : pos;
        int64_t slot_stride = 2LL * a.n_kv * 64;
        int64_t base = ((int64_t)a.layer_slot * a.kv_len + (int64_t)slot) * slot_stride;
        __half* kv = (__half*)(a.kv_cache + base);
        kv[kh * 128 + tid] = __float2half_rn(sv[tid]);
        kv[(a.n_kv + kh) * 128 + tid] = __float2half_rn(vv);
    }
    lf_pdl_launch();
}

// 3: GQA shared-KV Split-K decode attention (`m == 1`, packed F16 KV, log2-domain softmax).
// grid = [n_kv, split_k, 1], block = [gqa * 32, 1, 1] (gqa = n_head / n_kv in {8, 16}).
extern "C" __global__ __launch_bounds__(512, 2) void gl_attn_decode_gqa(const __grid_constant__ GlimmerQ4kAttnArgs a) {
    lf_pdl_wait();
    __shared__ __align__(16) uint2 s_k[8][32];
    __shared__ __align__(16) uint2 s_v[8][32];

    int kvh = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    if (kvh >= a.n_kv || sk >= a.split_k || a.m != 1) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gqa = a.n_head / a.n_kv;
    int h = kvh * gqa + wid;
    bool is_swa = (a.flags & 1) != 0;

    uint32_t q_pos = (uint32_t)a.frame[0];
    uint32_t k_min = (a.n_swa > 0 && q_pos + 1u > (uint32_t)a.n_swa) ? (q_pos + 1u - (uint32_t)a.n_swa) : 0u;
    uint32_t total_k = q_pos + 1u - k_min;
    uint32_t per = (total_k + (uint32_t)a.split_k - 1u) / (uint32_t)a.split_k;
    uint32_t p_lo = k_min + (uint32_t)sk * per;
    uint32_t p_hi = min(q_pos + 1u, p_lo + per);

    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (wid < gqa && p_lo < p_hi) {
        float4 q4 = __ldg((const float4*)(a.q + (int64_t)h * 128 + lane * 4));
        float qsc = a.scale * GL_LOG2E;
        q0 = q4.x * qsc;
        q1 = q4.y * qsc;
        q2 = q4.z * qsc;
        q3 = q4.w * qsc;
    }

    int64_t slot_stride = 2LL * a.n_kv * 64;
    const uint32_t* kv = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride;
    const uint32_t* k_layer = kv + (int64_t)kvh * 64;
    const uint32_t* v_layer = kv + (int64_t)(a.n_kv + kvh) * 64;

    float m_max = -INFINITY;
    float l_sum = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 8u) {
        uint32_t n_tile = min(8u, p_hi - p_base);
        if (wid < 8 && (uint32_t)wid < n_tile) {
            uint32_t p = p_base + (uint32_t)wid;
            uint32_t slot = is_swa ? (p % (uint32_t)a.kv_len) : p;
            int64_t off = (int64_t)slot * slot_stride;
            s_k[wid][lane] = __ldg(((const uint2*)(k_layer + off)) + lane);
            s_v[wid][lane] = __ldg(((const uint2*)(v_layer + off)) + lane);
        }
        __syncthreads();

        if (wid < gqa) {
#pragma unroll
            for (uint32_t t = 0; t < 8u; ++t) {
                if (t >= n_tile) break;
                uint2 ku = s_k[t][lane];
                float2 k01 = gl_unpack_half2(ku.x);
                float2 k23 = gl_unpack_half2(ku.y);
                float score = lf_warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
                float m_new = fmaxf(m_max, score);
                float alpha = isfinite(m_max) ? exp2f(m_max - m_new) : 0.f;
                float w = exp2f(score - m_new);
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

    if (wid < gqa) {
        int64_t pidx = (int64_t)sk * a.n_head + h;
        *(float4*)(a.part_o + pidx * 128 + lane * 4) = make_float4(a0, a1, a2, a3);
        if (lane == 0) {
            a.part_ml[pidx] = make_float2(m_max, l_sum);
        }
    }
    lf_pdl_launch();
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

LF_DEV void gl_warp_load_kv128_f4(const uint32_t* head_src, int lane, float (&out)[4]) {
    uint2 u = __ldg(((const uint2*)head_src) + lane);
    float2 p0 = gl_unpack_half2(u.x);
    float2 p1 = gl_unpack_half2(u.y);
    out[0] = p0.x; out[1] = p0.y; out[2] = p1.x; out[3] = p1.y;
}

// 4: GQA-16 FlashAttention-2 Tensor-Core prefill / verify attention (causal + SWA ring + split-K).
// grid = [ceil(m / toks_per_cta), n_kv, split_k], block = [256, 1, 1].
// Each warp carries 64 output accumulators plus Q and score fragments.
// Forcing two CTAs/SM spills these into local memory on Ampere.
extern "C" __global__ __launch_bounds__(256, 1) void gl_q4k_attn_prefill_tc(const __grid_constant__ GlimmerQ4kAttnArgs a) {
    union SharedBuf {
        struct {
            bf16_t k[32][136];
            bf16_t v[32][136];
        } kv;
        bf16_t out[128][128];
    };
    __shared__ __align__(128) SharedBuf sm;

    int kh = (int)blockIdx.y;
    bool seg_mode = (a.frame[2] == 2u);
    int sk = seg_mode ? 0 : (int)blockIdx.z;
    int seg_off = 0;
    int seg_len = a.m;
    if (seg_mode) {
        int stab = (int)a.frame[3];
        int s = (int)blockIdx.z;
        seg_off = (int)a.frame[stab + 2 * s];
        seg_len = (int)a.frame[stab + 2 * s + 1];
    }
    if (kh >= a.n_kv || seg_len <= 0) return;

    int group = a.n_head / a.n_kv;
    int toks_per_cta = max(1, 128 / group);
    int tok_base = (int)blockIdx.x * toks_per_cta;
    if (tok_base >= seg_len) return;
    int n_toks = min(toks_per_cta, seg_len - tok_base);
    int total_q = n_toks * group;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t = lane & 3;
    bool is_swa = (a.flags & 1) != 0;
    int base_pos = a.frame[0] + tok_base;

    int q_idx_a = wid * 16 + g;
    int q_idx_b = q_idx_a + 8;
    int q_pos_a = base_pos + (q_idx_a / group);
    int q_pos_b = base_pos + (q_idx_b / group);
    float q_sc = a.scale * GL_LOG2E;

    uint32_t qf[8][4];
    {
        int q_tok_a = q_pos_a - base_pos;
        int q_hd_a = kh * group + (q_idx_a - q_tok_a * group);
        int q_tok_b = q_pos_b - base_pos;
        int q_hd_b = kh * group + (q_idx_b - q_tok_b * group);
        const float* qr_a = (q_idx_a < total_q) ? (a.q + ((int64_t)(seg_off + tok_base + q_tok_a) * a.n_head + q_hd_a) * 128) : nullptr;
        const float* qr_b = (q_idx_b < total_q) ? (a.q + ((int64_t)(seg_off + tok_base + q_tok_b) * a.n_head + q_hd_b) * 128) : nullptr;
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

    // TP4 has eight local Q heads per KV: the two MMA row groups
    // in one warp can belong to different nodes. A partial tile can
    // leave the second group inactive, with no corresponding mask.
    bool tree = (a.frame[2] == 1u);
    int root = a.frame[0];
    uint32_t ancestor_a = tree && q_idx_a < total_q ? a.frame[3 + q_pos_a - root] : 0;
    uint32_t ancestor_b = tree && q_idx_b < total_q ? a.frame[3 + q_pos_b - root] : 0;
    // A later CTA may contain a shallow sibling. Start at the root's
    // SWA window and apply the logical lower bound per query below.
    int q_pos_min = tree ? root : base_pos;
    int q_pos_max = base_pos + n_toks - 1;
    int k_lo_all = (a.n_swa > 0 && q_pos_min + 1 > a.n_swa) ? (q_pos_min + 1 - a.n_swa) : 0;
    int k_hi_all = q_pos_max;
    int total_k = k_hi_all - k_lo_all + 1;
    int per = (total_k + a.split_k - 1) / a.split_k;
    int p_lo = k_lo_all + sk * per;
    int p_hi = min(k_hi_all + 1, p_lo + per);
    if (p_lo > p_hi) p_lo = p_hi;

    int64_t slot_stride = 2LL * a.n_kv * 64;
    const uint32_t* kv = a.kv_cache + (int64_t)a.layer_slot * a.kv_len * slot_stride;
    const uint32_t* k_layer = kv + (int64_t)kh * 64;
    const uint32_t* v_layer = kv + (int64_t)(a.n_kv + kh) * 64;

    float M[2] = {-FLT_MAX, -FLT_MAX};
    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int dp = 0; dp < 16; ++dp) {
        o[dp][0] = o[dp][1] = o[dp][2] = o[dp][3] = 0.f;
    }

    for (int k0 = p_lo; k0 < p_hi; k0 += 32) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int kr = step * 8 + wid;
            int kp = k0 + kr;
            if (kp < p_hi) {
                int kp_phys = (seg_mode && kp >= root) ? (root + seg_off + (kp - root)) : kp;
                int slot = is_swa ? (kp_phys % a.kv_len) : kp_phys;
                int64_t off = (int64_t)slot * slot_stride;
                float kf[4], vf[4];
                gl_warp_load_kv128_f4(k_layer + off, lane, kf);
                gl_warp_load_kv128_f4(v_layer + off, lane, vf);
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
            bool full_interior = (q_idx_b < total_q) && (k0 >= p_lo) && (k0 + 31 < p_hi)
                && (k0 + 31 <= q_pos_min) && (a.n_swa <= 0 || (q_pos_max - k0 < a.n_swa));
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
                        uint32_t ancestors = r == 0 ? ancestor_a : ancestor_b;
                        int logical_pos = root + __popc(ancestors) - 1;
                        bool visible = tree ? (kp < root || ((ancestors >> ((kp - root) & 31)) & 1u)) : kp <= qpos;
                        bool valid = qok && (kp >= p_lo) && (kp < p_hi) && visible
                            && (a.n_swa <= 0 || ((tree ? logical_pos : qpos) - kp < a.n_swa));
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

    if (a.split_k == 1) {
        // Single-split (prefill): stage ungated normalized BF16 -> warp-coalesced gate+Q8 store.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = (r == 0) ? q_idx_a : q_idx_b;
            if (qi < total_q) {
                float inv_l = (l[r] > 0.f) ? (1.f / l[r]) : 0.f;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int d = 8 * nt + 2 * t;
                    *(uint32_t*)&sm.out[qi][d] = gl_pack_bf16x2(
                        o[nt][2 * r + 0] * inv_l,
                        o[nt][2 * r + 1] * inv_l
                    );
                }
            }
        }
        __syncthreads();
        for (int qi = wid; qi < total_q; qi += 8) {
            int tok_i = seg_off + tok_base + (qi / group);
            int head_i = kh * group + (qi % group);
            int64_t g_off = ((int64_t)tok_i * a.n_head + head_i) * 128;
            int64_t ds_off = ((int64_t)tok_i * a.n_head + head_i) * 8;
#pragma unroll
            for (int b32 = 0; b32 < 4; ++b32) {
                int d = b32 * 32 + lane;
                float v = lf_bf(sm.out[qi][d]);
                if (a.gate != nullptr) {
                    float gv = a.gate[g_off + d];
                    if (a.gate_split > 1) {
                        int64_t plane = (int64_t)a.m * a.n_head * 128;
                        float acc = 0.f;
                        for (int sk = 0; sk < a.gate_split; ++sk) acc += a.gate[(int64_t)sk * plane + g_off + d];
                        gv = acc;
                    }
                    v *= lf_sigmoid(gv);
                }
                gl_warp_store_bf16_q8(v, g_off + b32 * 32, ds_off + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
            }
        }
    } else {
        // Split-K (verify): write raw (o, M, l) partials in log2 domain; reduce kernel applies gate.
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            int qi = (r == 0) ? q_idx_a : q_idx_b;
            if (qi < total_q) {
                int tok_i = tok_base + (qi / group);
                int head_i = kh * group + (qi % group);
                int64_t pidx = ((int64_t)sk * a.m + tok_i) * a.n_head + head_i;
                if (t == 0) {
                    a.part_ml[pidx] = make_float2(M[r], l[r]);
                }
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    int d = 8 * nt + 2 * t;
                    // The four lanes for a head fill one 32-byte sector.
                    ((float2*)a.part_o)[pidx * 64 + d / 2] = make_float2(o[nt][2 * r], o[nt][2 * r + 1]);
                }
            }
        }
    }
}

// 5: Merge Split-K attention partials, apply sigmoid(gate), store bf16 + Q8_1_16.
// grid = [n_head, m, 1], block = [128, 1, 1].
LF_KERNEL(gl_q4k_attn_reduce_gate_q8, GlimmerQ4kAttnArgs) {
    lf_pdl_wait();
    int h = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    if (h >= a.n_head || row >= a.m) { lf_pdl_launch(); return; }

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;
    int lane = tid & 31;
    int split_k = a.split_k;

    float m_tot = -INFINITY;
#pragma unroll 8
    for (int sk = 0; sk < split_k; ++sk) {
        float2 ml = a.part_ml[((int64_t)sk * a.m + row) * a.n_head + h];
        if (ml.y > 0.f) m_tot = fmaxf(m_tot, ml.x);
    }
    float l_tot = 0.f;
    float o_tot = 0.f;
    if (m_tot > -INFINITY) {
#pragma unroll 8
        for (int sk = 0; sk < split_k; ++sk) {
            int64_t pidx = ((int64_t)sk * a.m + row) * a.n_head + h;
            float2 ml = a.part_ml[pidx];
            if (ml.y > 0.f) {
                float w = exp2f(ml.x - m_tot);
                l_tot += ml.y * w;
                o_tot += a.part_o[pidx * 128 + tid] * w;
            }
        }
    }
    float v = (l_tot > 0.f) ? (o_tot / l_tot) : 0.f;
    if (a.gate != nullptr) {
        int64_t gidx = ((int64_t)row * a.n_head + h) * 128 + tid;
        float gv = a.gate[gidx];
        if (a.gate_split > 1) {
            int64_t plane = (int64_t)a.m * a.n_head * 128;
            float acc = 0.f;
            for (int sk = 0; sk < a.gate_split; ++sk) acc += a.gate[(int64_t)sk * plane + gidx];
            gv = acc;
        }
        v *= lf_sigmoid(gv);
    }
    int64_t h_off = ((int64_t)row * a.n_head + h) * 128;
    int64_t ds_off = ((int64_t)row * a.n_head + h) * 8;
    gl_warp_store_bf16_q8(v, h_off + wid * 32, ds_off + wid * 2, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}

// Short verification: 16 attention partitions, two gate planes, all
// outputs enabled. Empty partitions have (M,l,O)=(-FLT_MAX,0,0), so
// they contribute zero without branches. Each valid query sees itself.
LF_KERNEL(gl_attn_merge16_gate2_q8, GlimmerQ4kAttnArgs) {
    lf_pdl_wait();
    int tid = threadIdx.x, idx = blockIdx.y * a.n_head + blockIdx.x;
    int stride = a.m * a.n_head;
    float top = -INFINITY;
    float2 ml[16];
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        int p = i * stride + idx;
        ml[i] = a.part_ml[p];
        o[i] = a.part_o[p * 128 + tid];
        top = fmaxf(top, ml[i].x);
    }
    float l_tot = 0.f, o_tot = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        float w = exp2f(ml[i].x - top);
        l_tot += ml[i].y * w;
        o_tot += o[i] * w;
    }
    int elem = idx * 128 + tid;
    float v = o_tot / l_tot * lf_sigmoid(a.gate[elem] + a.gate[elem + stride * 128]);
    gl_warp_store_bf16_q8<true>(v, elem & ~31, (elem & ~31) >> 4, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}

// ======================= N-rank TP all-reduce & vocab-parallel argmax =======================

LF_DEV uint64_t gl_tp_ld_acquire_sys_u64(const uint64_t* p) {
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

LF_DEV uint64_t gl_tp_ld_acquire_gpu(const uint64_t* p) {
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

LF_DEV void gl_tp_st_release_sys_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile uint64_t*)p = v;
#endif
}

// Writes the 64-bit RDMA proxy descriptor into `own_flag[GL_TP_FLAG_DESC_WORD]` (word [7],
// byte offset 56) immediately before releasing `own_flag[0] = seq` when `n_ranks == 2`.
// Layout: bits [63:56] = region_id (0=inbox, 1=pkt, 2=bulk, 3=flag_only),
//         bits [55:32] = byte_off (0), bits [31:0] = byte_len.
LF_DEV void gl_tp_release_desc(
    uint64_t* own_flag,
    uint64_t seq,
    int n_ranks,
    uint32_t region_id,
    uint32_t byte_len
) {
    if (n_ranks == 2) {
        uint64_t desc = ((uint64_t)(region_id & 0xFFu) << 56) | (uint64_t)byte_len;
#if LF_ARCH >= 700
        asm volatile("st.global.wt.u64 [%0], %1;"
                     :: "l"(own_flag + GL_TP_FLAG_DESC_WORD), "l"(desc) : "memory");
#else
        *(volatile uint64_t*)(own_flag + GL_TP_FLAG_DESC_WORD) = desc;
#endif
    }
    gl_tp_st_release_sys_u64(own_flag, seq);
}

LF_DEV void gl_tp_st_release_gpu(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence();
    *(volatile uint64_t*)p = v;
#endif
}

LF_DEV void gl_tp_st_wt_u4(uint4* dst, uint4 v) {
#if LF_ARCH >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *dst = v;
#endif
}

LF_DEV uint4 gl_tp_ld_cv_u4(const uint4* src) {
#if LF_ARCH >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

// Shared-once layout: every rank writes its partial into its own slot in the shared host buffer
// (`[slot][rank]`), then each rank reads the other (N-1) slots. Saves (N-2) redundant pushes.
LF_DEV int64_t gl_tp_inbox_off(const GlimmerTpArgs& a, int slot, int rank) {
    return ((int64_t)slot * a.n_ranks + rank) * (int64_t)a.slot_stride_elems;
}

LF_DEV uint64_t* gl_tp_flag_ptr(const GlimmerTpArgs& a, int slot, int rank) {
    return a.flags + (((int64_t)slot * a.n_ranks + rank) * 16);
}

LF_DEV uint4* gl_tp_pkt_ptr(const GlimmerTpArgs& a, int slot, int rank, int row) {
    return (uint4*)a.pkts + (((int64_t)slot * a.n_ranks + rank) * 64 + row);
}

// 6: N-rank (N in {2,4}) posted-write F32 AllReduce. grid = [ctas (<=16), 1, 1], block = [256, 1, 1].
LF_KERNEL(tpn_push_sum_f32, GlimmerTpArgs) {
    __shared__ uint32_t s_aborted;
    lf_pdl_wait();
    GlimmerTpState* st = (GlimmerTpState*)a.state;
    int total = a.rows * a.hidden;
    if (total <= 0) { lf_pdl_launch(); return; }

    int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
    uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    int tid = (int)threadIdx.x;
    int gtid = (int)blockIdx.x * (int)blockDim.x + tid;
    int gstride = (int)gridDim.x * (int)blockDim.x;
    int n4 = total >> 2;

    // 1. Push local partial into own slot of the shared host buffer (single write).
    {
        float* own = a.inboxes + gl_tp_inbox_off(a, slot, a.rank);
        const uint4* src4 = (const uint4*)a.local_in;
        uint4* own4 = (uint4*)own;
        for (int i4 = gtid; i4 < n4; i4 += gstride) {
            gl_tp_st_wt_u4(own4 + i4, src4[i4]);
        }
        for (int i = (n4 << 2) + gtid; i < total; i += gstride) {
            *(volatile float*)(own + i) = a.local_in[i];
        }
    }

    __syncthreads();
    uint32_t byte_len = (uint32_t)total * 4u;
    if (gridDim.x == 1) {
        __threadfence_system();
        if (tid == 0) {
            gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 0u, byte_len);
        }
    } else {
        __threadfence_system();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->cta_arrive[slot], 1u);
            if (prev + 1u == gridDim.x) {
                st->cta_arrive[slot] = 0u;
                __threadfence_system();
                gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 0u, byte_len);
            }
        }
    }

    if (tid == 0) {
        uint64_t f = seq;
        if (gridDim.x == 1 || blockIdx.x == 0) {
            uint32_t ab = 0u;
            for (int src = 0; src < a.n_ranks; ++src) {
                if (src == a.rank) continue;
                const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
                uint64_t v;
                while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
                if (v == UINT64_MAX) { ab = 1u; break; }
            }
            f = ab ? UINT64_MAX : seq;
            if (gridDim.x > 1) {
                gl_tp_st_release_gpu(&st->cta_done_seq[slot], f);
            }
        } else {
            while ((f = gl_tp_ld_acquire_gpu(&st->cta_done_seq[slot])) < seq) {}
        }
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) { lf_pdl_launch(); return; }

    float4* out4 = (float4*)a.sum_out;
    for (int i4 = gtid; i4 < n4; i4 += gstride) {
        float4 acc = ((const float4*)a.local_in)[i4];
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint4* p4 = (const uint4*)(a.inboxes + gl_tp_inbox_off(a, slot, src));
            uint4 u = gl_tp_ld_cv_u4(p4 + i4);
            const float* p = (const float*)&u;
            acc.x += p[0]; acc.y += p[1]; acc.z += p[2]; acc.w += p[3];
        }
        out4[i4] = acc;
    }
    for (int i = (n4 << 2) + gtid; i < total; i += gstride) {
        float acc = a.local_in[i];
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const float* p = a.inboxes + gl_tp_inbox_off(a, slot, src);
            acc += *(volatile const float*)(p + i);
        }
        a.sum_out[i] = acc;
    }
    lf_pdl_launch();
}

// 6b: N-rank posted-write BF16-partial AllReduce (bulk prefill path, 2 B/elem payload, F32 sum output).
// grid = [ctas (<=16), 1, 1], block = [256, 1, 1].
LF_KERNEL(tpn_push_sum_bf16, GlimmerTpArgs) {
    __shared__ uint32_t s_aborted;
    lf_pdl_wait();
    GlimmerTpState* st = (GlimmerTpState*)a.state;
    int total = a.rows * a.hidden;
    if (total <= 0) { lf_pdl_launch(); return; }

    int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
    uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    int tid = (int)threadIdx.x;
    int gtid = (int)blockIdx.x * (int)blockDim.x + tid;
    int gstride = (int)gridDim.x * (int)blockDim.x;
    int n8 = total >> 3;
    const uint4* src8 = (const uint4*)a.local_in;

    // 1. Push local BF16 partial ONCE into own slot of the shared host buffer.
    {
        uint8_t* own = (uint8_t*)a.inboxes + gl_tp_inbox_off(a, slot, a.rank) * 2;
        uint4* own8 = (uint4*)own;
        for (int i8 = gtid; i8 < n8; i8 += gstride) {
            gl_tp_st_wt_u4(own8 + i8, src8[i8]);
        }
        const uint16_t* src16 = (const uint16_t*)a.local_in;
        for (int i = (n8 << 3) + gtid; i < total; i += gstride) {
            *(volatile uint16_t*)(own + i * 2) = src16[i];
        }
    }

    __syncthreads();
    uint32_t byte_len = (uint32_t)total * 2u;
    if (gridDim.x == 1) {
        __threadfence_system();
        if (tid == 0) {
            gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 0u, byte_len);
        }
    } else {
        __threadfence_system();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&st->cta_arrive[slot], 1u);
            if (prev + 1u == gridDim.x) {
                st->cta_arrive[slot] = 0u;
                __threadfence_system();
                gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 0u, byte_len);
            }
        }
    }

    if (tid == 0) {
        uint64_t f = seq;
        if (gridDim.x == 1 || blockIdx.x == 0) {
            uint32_t ab = 0u;
            for (int src = 0; src < a.n_ranks; ++src) {
                if (src == a.rank) continue;
                const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
                uint64_t v;
                while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
                if (v == UINT64_MAX) { ab = 1u; break; }
            }
            f = ab ? UINT64_MAX : seq;
            if (gridDim.x > 1) {
                gl_tp_st_release_gpu(&st->cta_done_seq[slot], f);
            }
        } else {
            while ((f = gl_tp_ld_acquire_gpu(&st->cta_done_seq[slot])) < seq) {}
        }
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) { lf_pdl_launch(); return; }

    // 2. Sum local + all peer BF16 partials in F32 (deterministic ascending source-rank order).
    float4* out4 = (float4*)a.sum_out;
    const bf16_t* loc_b = (const bf16_t*)a.local_in;
    for (int i8 = gtid; i8 < n8; i8 += gstride) {
        uint4 lv = src8[i8];
        const bf16_t* lb = (const bf16_t*)&lv;
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = lf_bf(lb[j]);
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint8_t* pbase = (const uint8_t*)a.inboxes + gl_tp_inbox_off(a, slot, src) * 2;
            uint4 u = gl_tp_ld_cv_u4((const uint4*)(pbase + (int64_t)i8 * 16));
            const bf16_t* pb = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += lf_bf(pb[j]);
        }
        out4[i8 * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        out4[i8 * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    for (int i = (n8 << 3) + gtid; i < total; i += gstride) {
        float acc = lf_bf(loc_b[i]);
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint8_t* pbase = (const uint8_t*)a.inboxes + gl_tp_inbox_off(a, slot, src) * 2;
            const uint16_t* pb = (const uint16_t*)pbase;
            uint16_t bits = *(volatile const uint16_t*)(pb + i);
            bf16_t bv = *(const bf16_t*)&bits;
            acc += lf_bf(bv);
        }
        a.sum_out[i] = acc;
    }
    lf_pdl_launch();
}

// 7: N-rank vocab-parallel greedy argmax (shared-slot packet exchange, rows <= 64).
LF_KERNEL(tpn_vocab_argmax, GlimmerTpArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ GlimmerPkt my_pkts[64];
    __shared__ uint32_t s_aborted;
    GlimmerTpState* st = (GlimmerTpState*)a.state;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
    uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    int rows = min(a.rows, 64);

    for (int r = 0; r < rows; ++r) {
        const float* lrow = a.local_in + (int64_t)r * a.local_vocab;
        float best_v = -INFINITY;
        int32_t best_i = a.vocab_offset;
        for (int c = tid; c < a.local_vocab; c += 256) {
            int32_t gid = a.vocab_offset + c;
            if (a.unpadded_vocab > 0 && gid >= a.unpadded_vocab) continue;
            float v = lrow[c];
            if (v > best_v || (v == best_v && gid < best_i)) {
                best_v = v;
                best_i = gid;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                GlimmerPkt p;
                p.max_val = bv;
                p.best_tok = bi;
                p.pad0 = 0.f;
                p.pad1 = 0;
                my_pkts[r] = p;
                gl_tp_st_wt_u4(gl_tp_pkt_ptr(a, slot, a.rank, r), *(const uint4*)&p);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 1u, (uint32_t)rows * 16u);
        uint32_t ab = 0u;
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
            uint64_t v;
            while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
            if (v == UINT64_MAX) { ab = 1u; break; }
        }
        s_aborted = ab;
    }
    __syncthreads();
    if (s_aborted) return;

    if (tid == 0) {
        for (int r = 0; r < rows; ++r) {
            float bv = my_pkts[r].max_val;
            int32_t bi = my_pkts[r].best_tok;
            for (int src = 0; src < a.n_ranks; ++src) {
                if (src == a.rank) continue;
                uint4 u = gl_tp_ld_cv_u4(gl_tp_pkt_ptr(a, slot, src, r));
                GlimmerPkt pp = *(const GlimmerPkt*)&u;
                if (pp.max_val > bv || (pp.max_val == bv && pp.best_tok < bi)) {
                    bv = pp.max_val;
                    bi = pp.best_tok;
                }
            }
            if (bi < 0 || (a.unpadded_vocab > 0 && bi >= a.unpadded_vocab)) bi = 0;
            a.out_toks[r] = bi;
        }
    }
}

// 7b: Fast N-rank vocab-parallel argmax from per-rank `q4_argmax_stage1` partials (64 candidates/row).
// `local_in` = part_vals f32 [rows, 64], `sum_out` = part_idxs i32 [rows, 64], `hidden` = num_parts.
LF_KERNEL(tpn_vocab_argmax_parts, GlimmerTpArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ GlimmerPkt my_pkts[64];
    __shared__ uint32_t s_aborted;
    GlimmerTpState* st = (GlimmerTpState*)a.state;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
    uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    int rows = min(a.rows, 64);
    int np = a.hidden;

    for (int r = 0; r < rows; ++r) {
        float best_v = -INFINITY;
        int32_t best_i = 0x7fffffff;
        if (tid < np) {
            int32_t local_idx = ((const int32_t*)a.sum_out)[(int64_t)r * np + tid];
            float v = a.local_in[(int64_t)r * np + tid];
            if (local_idx >= 0 && local_idx < a.local_vocab) {
                int32_t gid = a.vocab_offset + local_idx;
                if (a.unpadded_vocab <= 0 || gid < a.unpadded_vocab) {
                    best_v = v;
                    best_i = gid;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { s_val[wid] = best_v; s_idx[wid] = best_i; }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                GlimmerPkt p;
                p.max_val = bv;
                p.best_tok = bi;
                p.pad0 = 0.f;
                p.pad1 = 0;
                my_pkts[r] = p;
                gl_tp_st_wt_u4(gl_tp_pkt_ptr(a, slot, a.rank, r), *(const uint4*)&p);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 1u, (uint32_t)rows * 16u);
        uint32_t ab = 0u;
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
            uint64_t v;
            while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
            if (v == UINT64_MAX) { ab = 1u; break; }
        }
        s_aborted = ab;
    }
    __syncthreads();
    if (s_aborted) return;

    if (tid == 0) {
        for (int r = 0; r < rows; ++r) {
            float bv = my_pkts[r].max_val;
            int32_t bi = my_pkts[r].best_tok;
            for (int src = 0; src < a.n_ranks; ++src) {
                if (src == a.rank) continue;
                uint4 u = gl_tp_ld_cv_u4(gl_tp_pkt_ptr(a, slot, src, r));
                GlimmerPkt pp = *(const GlimmerPkt*)&u;
                if (pp.max_val > bv || (pp.max_val == bv && pp.best_tok < bi)) {
                    bv = pp.max_val;
                    bi = pp.best_tok;
                }
            }
            if (bi < 0 || (a.unpadded_vocab > 0 && bi >= a.unpadded_vocab)) bi = 0;
            a.out_toks[r] = bi;
        }
    }
}

// ======================= Copy-Engine DMA bulk all-reduce helpers =======================

LF_KERNEL(tpn_bulk_release, GlimmerTpArgs) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        GlimmerTpState* st = (GlimmerTpState*)a.state;
        int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
        uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
        uint32_t byte_len = (a.local_vocab > 0)
            ? (uint32_t)a.local_vocab
            : (uint32_t)((int64_t)a.rows * a.hidden * 2);
        __threadfence_system();
        gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 2u, byte_len);
    }
}

LF_KERNEL(tpn_bulk_release_wait, GlimmerTpArgs) {
    GlimmerTpState* st = (GlimmerTpState*)a.state;
    int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
    uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    if (threadIdx.x == 0) {
        uint32_t byte_len = (a.local_vocab > 0)
            ? (uint32_t)a.local_vocab
            : (uint32_t)((int64_t)a.rows * a.hidden * 2);
        __threadfence_system();
        gl_tp_release_desc(gl_tp_flag_ptr(a, slot, a.rank), seq, a.n_ranks, 2u, byte_len);
    }
    // Publish before polling, then issue all peer flag loads in parallel.
    __syncthreads();
    int src = (int)threadIdx.x;
    if (src < a.n_ranks && src != a.rank) {
        const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
        uint64_t v;
        while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
        (void)v;
    }
}

LF_KERNEL(tpn_bulk_wait, GlimmerTpArgs) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        GlimmerTpState* st = (GlimmerTpState*)a.state;
        int slot = a.sync_idx & (GLIMMER_TP_SLOTS - 1);
        uint64_t seq = st->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const uint64_t* fl = gl_tp_flag_ptr(a, slot, src);
            uint64_t v;
            while ((v = gl_tp_ld_acquire_sys_u64(fl)) < seq) {}
            if (v == UINT64_MAX) break;
        }
    }
}

// Sum local BF16 partial (`local_in`) with peer BF16 partials staged in GPU memory (`inboxes`, peer stride
// `slot_stride_elems` bf16 elements) into F32 `sum_out`. Deterministic ascending source-rank order.
LF_KERNEL(tpn_bulk_sum, GlimmerTpArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int gtid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    int gstride = (int)gridDim.x * (int)blockDim.x;
    int n8 = total >> 3;
    const bf16_t* loc = (const bf16_t*)a.local_in;
    const uint4* loc8 = (const uint4*)a.local_in;
    const uint8_t* stg = (const uint8_t*)a.inboxes;
    int64_t peer_bytes = (int64_t)a.slot_stride_elems * 2;
    float4* out4 = (float4*)a.sum_out;
    for (int i8 = gtid; i8 < n8; i8 += gstride) {
        uint4 lv = loc8[i8];
        const bf16_t* lb = (const bf16_t*)&lv;
        float acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = lf_bf(lb[j]);
        int pi = 0;
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            uint4 u = *(const uint4*)(stg + pi * peer_bytes + (int64_t)i8 * 16);
            const bf16_t* pb = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] += lf_bf(pb[j]);
            ++pi;
        }
        out4[i8 * 2] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        out4[i8 * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
    }
    for (int i = (n8 << 3) + gtid; i < total; i += gstride) {
        float acc = lf_bf(loc[i]);
        int pi = 0;
        for (int src = 0; src < a.n_ranks; ++src) {
            if (src == a.rank) continue;
            const bf16_t* pb = (const bf16_t*)(stg + pi * peer_bytes);
            acc += lf_bf(pb[i]);
            ++pi;
        }
        a.sum_out[i] = acc;
    }
}

// Block-scaled FP8 E4M3 (32-elem blocks + f16 scale) pack / DMA sum for bulk TP all-reduce.
// Packed layout: codes[total bytes] followed by scales[total/32 * 2 bytes]; requires total % 32 == 0.
LF_KERNEL(tpn_pack_fp8, GlimmerTpArgs) {
    int total = a.rows * a.hidden;
    int n_b32 = total >> 5;
    if (n_b32 <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * ((int)blockDim.x >> 5) + wid;
    int gwstride = (int)gridDim.x * ((int)blockDim.x >> 5);
    const bf16_t* src = (const bf16_t*)a.local_in;
    uint8_t* codes = (uint8_t*)a.sum_out;
    uint16_t* scales = (uint16_t*)(codes + total);
    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        int64_t idx = (int64_t)b32 * 32 + lane;
        float v = lf_bf(src[idx]);
        float amax = lf_warp_max(fabsf(v));
        __half d_h = __float2half(amax * (1.f / 448.f));
        float d = __half2float(d_h);
        float inv = (d > 0.f) ? (1.f / d) : 0.f;
        // One contiguous 32-byte sector per warp, no cross-lane packing.
        codes[idx] = lf_e4m3_from_f32(v * inv);
        if (lane == 0) {
            scales[b32] = __half_as_ushort(d_h);
        }
    }
}

// Sum local BF16 partial + peer packed FP8 partials staged in GPU memory. `slot_stride_elems` = packed slot bytes.
template<int PEERS>
LF_DEV void gl_sum_staged(const GlimmerTpArgs& a) {
    const int total = a.rows * a.hidden;
    const bf16_t* loc = (const bf16_t*)a.local_in;
    const uint8_t* stg = (const uint8_t*)a.inboxes;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int idx = tid; idx < total; idx += gridDim.x * blockDim.x) {
        float acc = lf_bf(loc[idx]);
        // Staging already excludes this rank and preserves ascending source
        // order. Issue independent peer loads together; each warp shares d.
#pragma unroll
        for (int pi = 0; pi < PEERS; ++pi) {
            const uint8_t* base = stg + (int64_t)pi * a.slot_stride_elems;
            float d = __half2float(((const __half*)(base + total))[idx >> 5]);
            acc += lf_e4m3_to_f32(base[idx]) * d;
        }
        a.sum_out[idx] = acc;
    }
}

LF_KERNEL(tpn_bulk_sum_fp8, GlimmerTpArgs) {
    if (a.n_ranks == 2) gl_sum_staged<1>(a);
    else gl_sum_staged<3>(a);
}

// ======================= Dedicated Q4_K M<=16 verify GEMM (fully-coalesced) =======================

struct GlimmerGemmArgs {
    const uint8_t* codes;
    const uint8_t* params;
    const int8_t* x_q8;
    const float2* x_ds;
    float* out;
    float* partials;
    int32_t n;
    int32_t k;
    int32_t m;
    int32_t split_k;
    int32_t out_is_bf16;
    int32_t compact_base;
};
static_assert(sizeof(GlimmerGemmArgs) == 72, "GlimmerGemmArgs ABI mismatch");

LF_DEV void gl_ldsm4_a(uint32_t (&r)[4], const bf16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    (void)sm_base; (void)stride; (void)row_base; (void)col_base;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
}

LF_DEV void gl_ldsm2_b(uint32_t (&b)[2], const bf16_t* smem, int stride_bf16, int row0, int col_bf16) {
#if LF_ARCH >= 800
    int lane = (int)(threadIdx.x & 31);
    int r = row0 + (lane & 7);
    int c = col_bf16 + ((lane >> 3) & 1) * 8;
    uint32_t addr = lf_smem_u32(smem + r * stride_bf16 + c);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(b[0]), "=r"(b[1]) : "r"(addr));
#else
    b[0] = b[1] = 0; (void)smem; (void)stride_bf16; (void)row0; (void)col_bf16;
#endif
}

LF_DEV void gl_imma_s8_m16n8k32_seed(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    const int32_t magic = 0x4B400000;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(magic)
    );
#else
    d[0] = d[1] = d[2] = d[3] = 0x4B400000;
#endif
}

LF_DEV float2 gl_magic_scale_pair(float dx) {
    float sx = __uint_as_float(__float_as_uint(dx) & ~3u);
    return make_float2(sx, -12582912.0f * sx);
}

// Dedicated Q4_K verify GEMM for `1 <= m <= 16`: 64 output rows/CTA, block 128 (4 warps),
// 128-element K tiles (64B contiguous code loads per row), register-prefetched next-tile loads
// overlapped with `IMMA.16832.S32.S8` compute, optional bf16/f32 output, optional split-K over
// 128-element K tiles (grid = [ceil(n / 64), split_k, 1]).
extern "C" __global__ __launch_bounds__(128, 4) void gl_gemm_q4k_m16(const __grid_constant__ GlimmerGemmArgs a) {
#if LF_ARCH >= 800
    constexpr int MAX_M = 16;
    int n_cta = (int)blockIdx.x * 64;
    int sk = (int)blockIdx.y;
    if (n_cta >= a.n || sk >= a.split_k || a.m <= 0 || a.m > MAX_M || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    int n_blocks = a.k >> 8;
    int n_b128 = a.k >> 7;
    int n_sub16 = a.k >> 4;
    int b128_lo = (int)(((int64_t)n_b128 * sk) / a.split_k);
    int b128_hi = (int)(((int64_t)n_b128 * (sk + 1)) / a.split_k);
    if (b128_lo >= b128_hi) return;
    int64_t rc_stride = (int64_t)n_blocks * 128;
    int64_t rp_stride = (int64_t)n_blocks * 16;

    __shared__ __align__(128) int8_t s_w[64][144];
    __shared__ __align__(128) int8_t s_x[2][MAX_M][144];
    __shared__ float s_dw[2][4][64];
    __shared__ float s_mw[2][4][64];
    __shared__ float2 s_dx[2][4][MAX_M];
    __shared__ float s_sx[2][4][MAX_M];

    int ldr = tid >> 1;
    int lgrp = tid & 1;
    int g_row = n_cta + ldr;
    bool ldr_ok = g_row < a.n;
    int64_t ldr_rc = (int64_t)g_row * rc_stride;
    int prow = tid & 63;
    bool pok = tid < 64 && (n_cta + prow) < a.n;
    int64_t prow_rp = (int64_t)(n_cta + prow) * rp_stride;

    const int8_t* xq = a.x_q8;
    float acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
    }

    auto load_x = [&](int b, int buf) {
        int mr = tid >> 3;
        int xc16 = (tid & 7) * 16;
        int8_t* dst = &s_x[buf][mr][xc16];
        if (mr < a.m) {
            lf_cp_async16(dst, xq + (int64_t)mr * a.k + b * 128 + xc16);
        } else {
            *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
        }
        lf_cp_async_commit();
    };
    auto load_w = [&](int b, uint4& v0, uint4& v1) {
        if (ldr_ok) {
            int blk = b >> 1;
            const uint8_t* cp = a.codes + ldr_rc + (int64_t)blk * 128 + (b & 1) * 64 + lgrp * 32;
            v0 = __ldg((const uint4*)(cp + 0));
            v1 = __ldg((const uint4*)(cp + 16));
        } else {
            v0 = make_uint4(0u, 0u, 0u, 0u);
            v1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto decode_w = [&](int b, uint4 v0, uint4 v1) {
        (void)b;
        int8_t* dst = &s_w[ldr][lgrp * 64];
        if (ldr_ok) {
            uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                *(uint32_t*)(dst + i * 4) = w[i] & 0x0F0F0F0Fu;
                *(uint32_t*)(dst + 32 + i * 4) = (w[i] >> 4) & 0x0F0F0F0Fu;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *(uint4*)(dst + i * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto load_scales = [&](int b, int buf, uint4 hdr) {
        if (pok) {
            const uint8_t* pp = a.params + prow_rp + (int64_t)(b >> 1) * 16;
            float d = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
            float mn = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
            int base = (b & 1) * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint8_t sc, mn6;
                qsc_scale_min_k4(base + j, pp + 4, sc, mn6);
                s_dw[buf][j][prow] = d * (float)sc;
                s_mw[buf][j][prow] = mn * (float)mn6;
            }
        } else if (tid < 64) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_dw[buf][j][tid] = 0.f;
                s_mw[buf][j][tid] = 0.f;
            }
        }
        if (tid < 4 * MAX_M) {
            int mr = tid >> 2;
            int ksub = tid & 3;
            if (mr < a.m) {
                int s16 = b * 8 + ksub * 2;
                float2 d0 = __ldg(a.x_ds + (int64_t)mr * n_sub16 + s16);
                float2 d1 = __ldg(a.x_ds + (int64_t)mr * n_sub16 + s16 + 1);
                s_dx[buf][ksub][mr] = gl_magic_scale_pair(d0.x);
                s_sx[buf][ksub][mr] = d0.y + d1.y;
            } else {
                s_dx[buf][ksub][mr] = make_float2(0.f, 0.f);
                s_sx[buf][ksub][mr] = 0.f;
            }
        }
    };
    auto load_hdr = [&](int b) -> uint4 {
        if (pok) {
            const uint8_t* pp = a.params + prow_rp + (int64_t)(b >> 1) * 16;
            return __ldg((const uint4*)pp);
        }
        return make_uint4(0u, 0u, 0u, 0u);
    };

    {
        uint4 v0, v1;
        load_w(b128_lo, v0, v1);
        decode_w(b128_lo, v0, v1);
        uint4 hdr = load_hdr(b128_lo);
        load_scales(b128_lo, 0, hdr);
        load_x(b128_lo, 0);
    }

    int cur = 0;
    for (int b128 = b128_lo; b128 < b128_hi; ++b128) {
        bool has_next = (b128 + 1 < b128_hi);
        lf_cp_async_wait<0>();
        __syncthreads();

        uint4 nv0 = make_uint4(0u, 0u, 0u, 0u), nv1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nhdr = make_uint4(0u, 0u, 0u, 0u);
        if (has_next) {
            load_x(b128 + 1, cur ^ 1);
            load_w(b128 + 1, nv0, nv1);
            nhdr = load_hdr(b128 + 1);
        }

#pragma unroll
        for (int ksub = 0; ksub < 4; ++ksub) {
            int col_bf = ksub * 16;
            uint32_t af[4];
            gl_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 72, wid * 16, col_bf);
            float dwa = s_dw[cur][ksub][wid * 16 + g];
            float dwb = s_dw[cur][ksub][wid * 16 + 8 + g];
            float mwa = s_mw[cur][ksub][wid * 16 + g];
            float mwb = s_mw[cur][ksub][wid * 16 + 8 + g];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t bf[2];
                gl_ldsm2_b(bf, (const bf16_t*)&s_x[cur][0][0], 72, mt * 8, col_bf);
                int32_t id[4];
                gl_imma_s8_m16n8k32_seed(id, af, bf[0], bf[1]);
                int m_a = mt * 8 + 2 * t0;
                int m_b = m_a + 1;
                float2 dxa = s_dx[cur][ksub][m_a];
                float2 dxb = s_dx[cur][ksub][m_b];
                float sxa = s_sx[cur][ksub][m_a];
                float sxb = s_sx[cur][ksub][m_b];
                acc[mt][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mt][0]);
                acc[mt][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mt][1]);
                acc[mt][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mt][2]);
                acc[mt][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mt][3]);
                acc[mt][0] = fmaf(-mwa, sxa, acc[mt][0]);
                acc[mt][1] = fmaf(-mwa, sxb, acc[mt][1]);
                acc[mt][2] = fmaf(-mwb, sxa, acc[mt][2]);
                acc[mt][3] = fmaf(-mwb, sxb, acc[mt][3]);
            }
        }
        __syncthreads();
        if (has_next) {
            decode_w(b128 + 1, nv0, nv1);
            load_scales(b128 + 1, cur ^ 1, nhdr);
        }
        cur ^= 1;
    }

    float* out_base = (a.split_k > 1) ? (a.partials + (int64_t)sk * a.m * a.n) : a.out;
    bf16_t* out_bf = (bf16_t*)a.out;
    bool obf = (a.split_k == 1) && (a.out_is_bf16 != 0);
    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m0 = mt * 8 + 2 * t0;
        int m1 = m0 + 1;
        if (m0 < a.m) {
            int64_t i0 = (int64_t)m0 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i0 + n0] = lf_tobf(acc[mt][0]); else out_base[i0 + n0] = acc[mt][0]; }
            if (n1 < a.n) { if (obf) out_bf[i0 + n1] = lf_tobf(acc[mt][2]); else out_base[i0 + n1] = acc[mt][2]; }
        }
        if (m1 < a.m) {
            int64_t i1 = (int64_t)m1 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i1 + n0] = lf_tobf(acc[mt][1]); else out_base[i1 + n0] = acc[mt][1]; }
            if (n1 < a.n) { if (obf) out_bf[i1 + n1] = lf_tobf(acc[mt][3]); else out_base[i1 + n1] = acc[mt][3]; }
        }
    }
#else
    (void)a;
#endif
}

// ======================= Tiled Q4_K M<=16 verify GEMM =======================
// Weight layout per 64-row tile: codes `[tile][block256][row_in_tile][128B]` and params
// `[tile][block256][row_in_tile][16B]`.  Every 256-block is 8 KiB of contiguous codes and
// 1 KiB of contiguous params, giving fully coalesced loads and 3 CTAs/SM occupancy.
extern "C" __global__ __launch_bounds__(128, 3) void gl_gemm_q4k_m16_tiled(const __grid_constant__ GlimmerGemmArgs a) {
#if LF_ARCH >= 800
    constexpr int MAX_M = 16;
    int tile = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int n_tiles = (a.n + 63) >> 6;
    if (tile >= n_tiles || sk >= a.split_k || a.m <= 0 || a.m > MAX_M || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    int n_blocks = a.k >> 8;
    int n_sub16 = a.k >> 4;
    int b_lo = (int)(((int64_t)n_blocks * sk) / a.split_k);
    int b_hi = (int)(((int64_t)n_blocks * (sk + 1)) / a.split_k);
    if (b_lo >= b_hi) return;

    int n_cta = tile * 64;
    int row_tid = tid >> 1;
    int half = tid & 1;
    int g_row = n_cta + row_tid;
    bool row_ok = g_row < a.n;
    int prow = tid & 63;
    bool pok = (tid < 64) && (n_cta + prow) < a.n;
    int x_mr = tid >> 3;
    int x_off = (tid & 7) * 32;
    bool x_ok = x_mr < a.m;
    int ds_ksub = tid & 7;
    bool ds_ok = x_ok;

    const uint8_t* tcodes = a.codes + (int64_t)tile * 64 * n_blocks * 128;
    const uint8_t* tparams = a.params + (int64_t)tile * 64 * n_blocks * 16;

    __shared__ __align__(128) int8_t s_w[64][272];
    __shared__ __align__(128) int8_t s_x[MAX_M][272];
    __shared__ float s_dw[8][64];
    __shared__ float s_mw[8][64];
    __shared__ float2 s_dx[8][MAX_M];
    __shared__ float s_sx[8][MAX_M];

    struct Next {
        uint4 nv[4];
        uint4 hdr;
        uint4 xlo, xhi;
        float2 d0, d1;
    };

    auto prefetch = [&](int b, Next& n) {
        if (row_ok) {
            const uint8_t* cp = tcodes + (int64_t)b * (64 * 128) + tid * 64;
            n.nv[0] = __ldg((const uint4*)(cp + 0));
            n.nv[1] = __ldg((const uint4*)(cp + 16));
            n.nv[2] = __ldg((const uint4*)(cp + 32));
            n.nv[3] = __ldg((const uint4*)(cp + 48));
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) n.nv[i] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (pok) {
            n.hdr = __ldg((const uint4*)(tparams + (int64_t)b * (64 * 16) + prow * 16));
        } else {
            n.hdr = make_uint4(0u, 0u, 0u, 0u);
        }
        if (x_ok) {
            const uint8_t* xp = (const uint8_t*)(a.x_q8 + (int64_t)x_mr * a.k + (int64_t)b * 256 + x_off);
            n.xlo = __ldg((const uint4*)(xp + 0));
            n.xhi = __ldg((const uint4*)(xp + 16));
        } else {
            n.xlo = make_uint4(0u, 0u, 0u, 0u);
            n.xhi = make_uint4(0u, 0u, 0u, 0u);
        }
        if (ds_ok) {
            int s16 = b * 16 + ds_ksub * 2;
            n.d0 = __ldg(a.x_ds + (int64_t)x_mr * n_sub16 + s16);
            n.d1 = __ldg(a.x_ds + (int64_t)x_mr * n_sub16 + s16 + 1);
        } else {
            n.d0 = make_float2(0.f, 0.f);
            n.d1 = make_float2(0.f, 0.f);
        }
    };

    auto commit = [&](const Next& n) {
        int8_t* base = &s_w[row_tid][half * 128];
        if (row_ok) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 v = n.nv[j];
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                int gl = j >> 1;
                int part = j & 1;
                int8_t* dst = base + gl * 64 + part * 16;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    *(uint32_t*)(dst + i * 4) = w[i] & 0x0F0F0F0Fu;
                    *(uint32_t*)(dst + 32 + i * 4) = (w[i] >> 4) & 0x0F0F0F0Fu;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                *(uint4*)(base + i * 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 64) {
            if (pok) {
                const uint8_t* pp = (const uint8_t*)&n.hdr;
                float d = __half2float(__ushort_as_half((uint16_t)(n.hdr.x & 0xFFFFu)));
                float mn = __half2float(__ushort_as_half((uint16_t)(n.hdr.x >> 16)));
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t sc, mn6;
                    qsc_scale_min_k4(j, pp + 4, sc, mn6);
                    s_dw[j][prow] = d * (float)sc;
                    s_mw[j][prow] = mn * (float)mn6;
                }
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    s_dw[j][prow] = 0.f;
                    s_mw[j][prow] = 0.f;
                }
            }
        }
        if (x_ok) {
            *(uint4*)(&s_x[x_mr][x_off]) = n.xlo;
            *(uint4*)(&s_x[x_mr][x_off + 16]) = n.xhi;
            s_dx[ds_ksub][x_mr] = gl_magic_scale_pair(n.d0.x);
            s_sx[ds_ksub][x_mr] = n.d0.y + n.d1.y;
        } else {
            s_dx[ds_ksub][x_mr] = make_float2(0.f, 0.f);
            s_sx[ds_ksub][x_mr] = 0.f;
        }
    };

    float acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
    }

    Next cur;
    prefetch(b_lo, cur);
    commit(cur);
    __syncthreads();

    for (int b = b_lo; b < b_hi; ++b) {
        bool has_next = (b + 1 < b_hi);
        Next nxt;
        if (has_next) prefetch(b + 1, nxt);

#pragma unroll
        for (int ksub = 0; ksub < 8; ++ksub) {
            int col_bf = ksub * 16;
            uint32_t af[4];
            gl_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 136, wid * 16, col_bf);
            float dwa = s_dw[ksub][wid * 16 + g];
            float dwb = s_dw[ksub][wid * 16 + 8 + g];
            float mwa = s_mw[ksub][wid * 16 + g];
            float mwb = s_mw[ksub][wid * 16 + 8 + g];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t bf[2];
                gl_ldsm2_b(bf, (const bf16_t*)&s_x[0][0], 136, mt * 8, col_bf);
                int32_t id[4];
                gl_imma_s8_m16n8k32_seed(id, af, bf[0], bf[1]);
                int m_a = mt * 8 + 2 * t0;
                int m_b = m_a + 1;
                float2 dxa = s_dx[ksub][m_a];
                float2 dxb = s_dx[ksub][m_b];
                float sxa = s_sx[ksub][m_a];
                float sxb = s_sx[ksub][m_b];
                acc[mt][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mt][0]);
                acc[mt][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mt][1]);
                acc[mt][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mt][2]);
                acc[mt][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mt][3]);
                acc[mt][0] = fmaf(-mwa, sxa, acc[mt][0]);
                acc[mt][1] = fmaf(-mwa, sxb, acc[mt][1]);
                acc[mt][2] = fmaf(-mwb, sxa, acc[mt][2]);
                acc[mt][3] = fmaf(-mwb, sxb, acc[mt][3]);
            }
        }
        __syncthreads();
        if (has_next) {
            commit(nxt);
            __syncthreads();
        }
    }

    float* out_base = (a.split_k > 1) ? (a.partials + (int64_t)sk * a.m * a.n) : a.out;
    bf16_t* out_bf = (bf16_t*)a.out;
    bool obf = (a.split_k == 1) && (a.out_is_bf16 != 0);
    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m0 = mt * 8 + 2 * t0;
        int m1 = m0 + 1;
        if (m0 < a.m) {
            int64_t i0 = (int64_t)m0 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i0 + n0] = lf_tobf(acc[mt][0]); else out_base[i0 + n0] = acc[mt][0]; }
            if (n1 < a.n) { if (obf) out_bf[i0 + n1] = lf_tobf(acc[mt][2]); else out_base[i0 + n1] = acc[mt][2]; }
        }
        if (m1 < a.m) {
            int64_t i1 = (int64_t)m1 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i1 + n0] = lf_tobf(acc[mt][1]); else out_base[i1 + n0] = acc[mt][1]; }
            if (n1 < a.n) { if (obf) out_bf[i1 + n1] = lf_tobf(acc[mt][3]); else out_base[i1 + n1] = acc[mt][3]; }
        }
    }
#else
    (void)a;
#endif
}

// ======================= Tiled Q4_K M=1 decode GEMV =======================
// Layout per 64-row tile: codes `[tile][block256][row][128B]`, params `[tile][block256][row][16B]`.
// Grid = [ceil(n/64), split_k, 1], block = 128 (4 warps). Each warp iterates a disjoint subset of
// 256-element K blocks over all 64 rows of the tile (lane owns rows lane and lane+32), then the
// CTA sums the four warps in shared memory and writes `out` (f32/bf16) or split-K partials.
template<bool Compact>
LF_DEV void gl_tiled_m1(const GlimmerGemmArgs& a, int tile, int sk) {
    if (a.m != 1 || a.k <= 0) return;
    int n_tiles = (a.n + 63) >> 6;
    if (tile >= n_tiles || sk >= a.split_k) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    // build_tiled_q4k zero-pads the last tile, so only stores need bounds checks.
    int n_blocks = a.k >> 8;
    int b_lo = (n_blocks * sk) / a.split_k;
    int b_hi = (n_blocks * (sk + 1)) / a.split_k;
    if (b_lo >= b_hi) return;

    const uint8_t* tcodes = a.codes + (int64_t)tile * n_blocks * (64 * 128);
    constexpr int stride = Compact ? 4 : 16;
    const uint8_t* tparams = a.params + (int64_t)tile * n_blocks * (64 * stride);
    const uint8_t* xq = (const uint8_t*)a.x_q8;
    float acc0 = 0.f, acc1 = 0.f;

    auto byte_of = [](uint4 h, int idx) -> uint32_t {
        uint32_t w = (idx < 4) ? h.y : ((idx < 8) ? h.z : h.w);
        return (w >> (8 * (idx & 3))) & 0xFFu;
    };
    auto scale_min = [&](uint4 h, int ib, float& sc, float& mn) {
        uint32_t sc6, mn6;
        if (ib < 4) {
            sc6 = byte_of(h, ib) & 63u;
            mn6 = byte_of(h, ib + 4) & 63u;
        } else {
            uint32_t qj4 = byte_of(h, ib + 4);
            sc6 = (qj4 & 0xFu) | ((byte_of(h, ib - 4) >> 6) << 4);
            mn6 = (qj4 >> 4) | ((byte_of(h, ib) >> 6) << 4);
        }
        sc = (float)sc6;
        mn = (float)mn6;
    };

    for (int b = b_lo + wid; b < b_hi; b += 4) {
        const uint8_t* pbase = tparams + (int64_t)b * (64 * stride);
        uint4 h0, h1;
        float d0, m0, d1, m1;
        if constexpr (Compact) {
            float2 dm0 = gl_compact_dm(__ldg((const uint32_t*)pbase + lane), a.compact_base);
            float2 dm1 = gl_compact_dm(__ldg((const uint32_t*)pbase + lane + 32), a.compact_base);
            d0 = dm0.x; m0 = dm0.y; d1 = dm1.x; m1 = dm1.y;
        } else {
            h0 = __ldg((const uint4*)(pbase + lane * 16));
            h1 = __ldg((const uint4*)(pbase + (lane + 32) * 16));
            d0 = __half2float(__ushort_as_half((uint16_t)h0.x));
            m0 = __half2float(__ushort_as_half((uint16_t)(h0.x >> 16)));
            d1 = __half2float(__ushort_as_half((uint16_t)h1.x));
            m1 = __half2float(__ushort_as_half((uint16_t)(h1.x >> 16)));
        }
        const uint8_t* cbase = tcodes + (int64_t)b * (64 * 128);
        const uint8_t* cr0 = cbase + lane * 128;
        const uint8_t* cr1 = cbase + (lane + 32) * 128;

#pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint4 v00 = __ldg((const uint4*)(cr0 + g * 32));
            uint4 v01 = __ldg((const uint4*)(cr0 + g * 32 + 16));
            uint4 v10 = __ldg((const uint4*)(cr1 + g * 32));
            uint4 v11 = __ldg((const uint4*)(cr1 + g * 32 + 16));
#pragma unroll
            for (int odd = 0; odd < 2; ++odd) {
                int ib32 = 2 * g + odd;
                int sh = odd * 4;
                int b32 = b * 8 + ib32;
                int4 xlo = __ldg((const int4*)(xq + (int64_t)b32 * 32));
                int4 xhi = __ldg((const int4*)(xq + (int64_t)b32 * 32 + 16));
                float2 ds0 = __ldg(a.x_ds + (int64_t)b32 * 2);
                float2 ds1 = __ldg(a.x_ds + (int64_t)b32 * 2 + 1);
                float sum_y = ds0.y + ds1.y;
                {
                    float sc = 1.f, mn = 1.f;
                    if constexpr (!Compact) scale_min(h0, ib32, sc, mn);
                    int id = __dp4a((int)((v00.x >> sh) & 0x0F0F0F0Fu), xlo.x,
                             __dp4a((int)((v00.y >> sh) & 0x0F0F0F0Fu), xlo.y,
                             __dp4a((int)((v00.z >> sh) & 0x0F0F0F0Fu), xlo.z,
                             __dp4a((int)((v00.w >> sh) & 0x0F0F0F0Fu), xlo.w, 0))));
                    id = __dp4a((int)((v01.x >> sh) & 0x0F0F0F0Fu), xhi.x,
                         __dp4a((int)((v01.y >> sh) & 0x0F0F0F0Fu), xhi.y,
                         __dp4a((int)((v01.z >> sh) & 0x0F0F0F0Fu), xhi.z,
                         __dp4a((int)((v01.w >> sh) & 0x0F0F0F0Fu), xhi.w, id))));
                    acc0 = fmaf(d0 * sc * ds0.x, (float)id, fmaf(-(m0 * mn), sum_y, acc0));
                }
                {
                    float sc = 1.f, mn = 1.f;
                    if constexpr (!Compact) scale_min(h1, ib32, sc, mn);
                    int id = __dp4a((int)((v10.x >> sh) & 0x0F0F0F0Fu), xlo.x,
                             __dp4a((int)((v10.y >> sh) & 0x0F0F0F0Fu), xlo.y,
                             __dp4a((int)((v10.z >> sh) & 0x0F0F0F0Fu), xlo.z,
                             __dp4a((int)((v10.w >> sh) & 0x0F0F0F0Fu), xlo.w, 0))));
                    id = __dp4a((int)((v11.x >> sh) & 0x0F0F0F0Fu), xhi.x,
                         __dp4a((int)((v11.y >> sh) & 0x0F0F0F0Fu), xhi.y,
                         __dp4a((int)((v11.z >> sh) & 0x0F0F0F0Fu), xhi.z,
                         __dp4a((int)((v11.w >> sh) & 0x0F0F0F0Fu), xhi.w, id))));
                    acc1 = fmaf(d1 * sc * ds0.x, (float)id, fmaf(-(m1 * mn), sum_y, acc1));
                }
            }
        }
    }

    __shared__ float s_acc[4][64];
    s_acc[wid][lane] = acc0;
    s_acc[wid][lane + 32] = acc1;
    __syncthreads();
    if (tid < 64) {
        int grow = tile * 64 + tid;
        if (grow < a.n) {
            float v = s_acc[0][tid] + s_acc[1][tid] + s_acc[2][tid] + s_acc[3][tid];
            if (a.split_k > 1) {
                a.partials[(int64_t)sk * a.n + grow] = v;
            } else if (a.out_is_bf16 != 0) {
                ((bf16_t*)a.out)[grow] = lf_tobf(v);
            } else {
                a.out[grow] = v;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void gl_gemv_q4k_m1_tiled(const __grid_constant__ GlimmerGemmArgs a) {
    if (a.compact_base) gl_tiled_m1<true>(a, blockIdx.x, blockIdx.y);
    else gl_tiled_m1<false>(a, blockIdx.x, blockIdx.y);
}

// ============ Tiled Q4_K M<=16 verify GEMM, 4 CTAs/SM (header-in-register) ============
// Keep scale headers in registers and both nibbles packed until after ldmatrix.
// Each register fragment supplies two consecutive K32 ops.
LF_DEV void gl_q4k_hdr_sc(uint4 h, int ib, float& sc, float& mn) {
    auto getb = [&](int idx) -> uint32_t {
        uint32_t w = (idx < 4) ? h.y : ((idx < 8) ? h.z : h.w);
        return (w >> (8 * (idx & 3))) & 0xFFu;
    };
    uint32_t sc6, mn6;
    if (ib < 4) {
        sc6 = getb(ib) & 63u;
        mn6 = getb(ib + 4) & 63u;
    } else {
        uint32_t q4 = getb(ib + 4);
        sc6 = (q4 & 0xFu) | ((getb(ib - 4) >> 6) << 4);
        mn6 = (q4 >> 4) | ((getb(ib) >> 6) << 4);
    }
    sc = (float)sc6;
    mn = (float)mn6;
}

// Verify transfers the original 144-byte GGUF blocks rather than sending
// 1 KiB of expanded floats per block. Keep the host's separate roundings.
extern "C" __global__ __launch_bounds__(256, 4) void gl_unpack_embedding_q4k(const __grid_constant__ GlimmerEmbArgs a) {
    int i = blockIdx.x, d = threadIdx.x;
    const uint8_t* src = (const uint8_t*)a.raw_emb + i * 144;
    uint4 h = *(const uint4*)src;
    int sub = d >> 5;
    float sc, mn;
    gl_q4k_hdr_sc(h, sub, sc, mn);
    float scale = __half2float(__ushort_as_half((uint16_t)h.x)) * sc;
    float bias = __half2float(__ushort_as_half((uint16_t)(h.x >> 16))) * mn;
    int q = (src[16 + (sub >> 1) * 32 + (d & 31)] >> ((sub & 1) * 4)) & 15;
    a.h[i * 256 + d] = __fmul_rn(scale, (float)q) - bias;
}

template<bool Compact, bool Grouped = false>
LF_DEV void gl_tiled_m16(const GlimmerGemmArgs& a, int tile, int sk) {
#if LF_ARCH >= 800
    constexpr int MAX_M = 16;
    int n_tiles = (a.n + 63) >> 6;
    if (tile >= n_tiles || sk >= a.split_k || a.m <= 0 || a.m > MAX_M || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    int n_blocks = a.k >> 8;
    int n_sub16 = a.k >> 4;
    int b_lo = (n_blocks * sk) / a.split_k;
    int b_hi = (n_blocks * (sk + 1)) / a.split_k;
    if (b_lo >= b_hi) return;

    int n_cta = tile * 64;
    int hrow0 = wid * 16 + g;
    int hrow1 = hrow0 + 8;
    int x_mr = tid >> 3;
    int x_off = (tid & 7) * 32;
    bool x_ok = x_mr < a.m;
    int ds_ksub = tid & 7;

    const uint8_t* tcodes = a.codes + (int64_t)tile * 64 * n_blocks * 128;
    constexpr int stride = Compact ? 4 : 16;
    const uint8_t* tparams = a.params + (int64_t)tile * 64 * n_blocks * stride;

    __shared__ __align__(128) uint8_t s_w[64][144];
    __shared__ __align__(128) int8_t s_x[MAX_M][272];
    __shared__ float2 s_dx[8][MAX_M];
    __shared__ float s_sx[8][MAX_M];

    struct Next {
        uint4 nv[4];
        uint4 h0, h1;
        uint4 xlo, xhi;
        float2 d0, d1;
    };

    auto prefetch = [&](int b, Next& n) {
        const uint8_t* cbase = tcodes + (int64_t)b * (64 * 128);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = k * 128 + tid;
            // All tiles, including the last one, have 64 physical rows.
            const uint4* src = (const uint4*)(cbase + c * 16);
            n.nv[k] = (Compact && Grouped) ? __ldg(src) : qsc_ldcs_l2_256_u4(src);
        }
        const uint8_t* pb = tparams + (int64_t)b * (64 * stride);
        if constexpr (Compact) {
            n.h0 = make_uint4(__ldg((const uint32_t*)pb + hrow0), 0, 0, 0);
            n.h1 = make_uint4(__ldg((const uint32_t*)pb + hrow1), 0, 0, 0);
        } else {
            n.h0 = __ldg((const uint4*)(pb + hrow0 * 16));
            n.h1 = __ldg((const uint4*)(pb + hrow1 * 16));
        }
        if (x_ok) {
            const uint8_t* xp = (const uint8_t*)(a.x_q8 + (int64_t)x_mr * a.k + (int64_t)b * 256 + x_off);
            n.xlo = __ldg((const uint4*)(xp + 0));
            n.xhi = __ldg((const uint4*)(xp + 16));
        } else {
            n.xlo = make_uint4(0u, 0u, 0u, 0u);
            n.xhi = make_uint4(0u, 0u, 0u, 0u);
        }
        if (x_ok) {
            int s16 = b * 16 + ds_ksub * 2;
            n.d0 = __ldg(a.x_ds + (int64_t)x_mr * n_sub16 + s16);
            n.d1 = __ldg(a.x_ds + (int64_t)x_mr * n_sub16 + s16 + 1);
        } else {
            n.d0 = make_float2(0.f, 0.f);
            n.d1 = make_float2(0.f, 0.f);
        }
    };

    auto commit = [&](const Next& n) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int c = k * 128 + tid;
            *(uint4*)&s_w[c >> 3][(c & 7) * 16] = n.nv[k];
        }
        if (x_ok) {
            *(uint4*)(&s_x[x_mr][x_off]) = n.xlo;
            *(uint4*)(&s_x[x_mr][x_off + 16]) = n.xhi;
            s_dx[ds_ksub][x_mr] = gl_magic_scale_pair(n.d0.x);
            s_sx[ds_ksub][x_mr] = n.d0.y + n.d1.y;
        } else {
            s_dx[ds_ksub][x_mr] = make_float2(0.f, 0.f);
            s_sx[ds_ksub][x_mr] = 0.f;
        }
    };

    float acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;
    }

    Next cur;
    prefetch(b_lo, cur);
    commit(cur);
    uint4 ch0 = cur.h0, ch1 = cur.h1;
    __syncthreads();

    for (int b = b_lo; b < b_hi; ++b) {
        bool has_next = (b + 1 < b_hi);
        Next nxt;
        if (has_next) prefetch(b + 1, nxt);

        float d0s = __half2float(__ushort_as_half((uint16_t)(ch0.x & 0xFFFFu)));
        float m0s = __half2float(__ushort_as_half((uint16_t)(ch0.x >> 16)));
        float d1s = __half2float(__ushort_as_half((uint16_t)(ch1.x & 0xFFFFu)));
        float m1s = __half2float(__ushort_as_half((uint16_t)(ch1.x >> 16)));
        uint32_t packed[4];
#pragma unroll
        for (int ksub = 0; ksub < 8; ++ksub) {
            float dwa, mwa, dwb, mwb;
            if constexpr (Compact) {
                float2 da = gl_compact_dm(ch0.x, a.compact_base);
                float2 db = gl_compact_dm(ch1.x, a.compact_base);
                dwa = da.x; mwa = da.y; dwb = db.x; mwb = db.y;
            } else {
                float sca, mna, scb, mnb;
                gl_q4k_hdr_sc(ch0, ksub, sca, mna);
                gl_q4k_hdr_sc(ch1, ksub, scb, mnb);
                dwa = d0s * sca; mwa = m0s * mna;
                dwb = d1s * scb; mwb = m1s * mnb;
            }
            int col_bf = ksub * 16;
            uint32_t af[4];
            if (!(ksub & 1)) gl_ldsm4_a(packed, (const bf16_t*)&s_w[0][0], 72, wid * 16, (ksub >> 1) * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) af[j] = (packed[j] >> (4 * (ksub & 1))) & 0x0f0f0f0fu;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t bf[2];
                gl_ldsm2_b(bf, (const bf16_t*)&s_x[0][0], 136, mt * 8, col_bf);
                int32_t id[4];
                gl_imma_s8_m16n8k32_seed(id, af, bf[0], bf[1]);
                int m_a = mt * 8 + 2 * t0;
                int m_b = m_a + 1;
                float2 dxa = s_dx[ksub][m_a];
                float2 dxb = s_dx[ksub][m_b];
                float sxa = s_sx[ksub][m_a];
                float sxb = s_sx[ksub][m_b];
                acc[mt][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mt][0]);
                acc[mt][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mt][1]);
                acc[mt][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mt][2]);
                acc[mt][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mt][3]);
                acc[mt][0] = fmaf(-mwa, sxa, acc[mt][0]);
                acc[mt][1] = fmaf(-mwa, sxb, acc[mt][1]);
                acc[mt][2] = fmaf(-mwb, sxa, acc[mt][2]);
                acc[mt][3] = fmaf(-mwb, sxb, acc[mt][3]);
            }
        }
        __syncthreads();
        if (has_next) {
            commit(nxt);
            __syncthreads();
            ch0 = nxt.h0;
            ch1 = nxt.h1;
        }
    }

    float* out_base = (a.split_k > 1) ? (a.partials + (int64_t)sk * a.m * a.n) : a.out;
    bf16_t* out_bf = (bf16_t*)a.out;
    bool obf = (a.split_k == 1) && (a.out_is_bf16 != 0);
    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m0 = mt * 8 + 2 * t0;
        int m1 = m0 + 1;
        if (m0 < a.m) {
            int64_t i0 = (int64_t)m0 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i0 + n0] = lf_tobf(acc[mt][0]); else out_base[i0 + n0] = acc[mt][0]; }
            if (n1 < a.n) { if (obf) out_bf[i0 + n1] = lf_tobf(acc[mt][2]); else out_base[i0 + n1] = acc[mt][2]; }
        }
        if (m1 < a.m) {
            int64_t i1 = (int64_t)m1 * a.n;
            if (n0 < a.n) { if (obf) out_bf[i1 + n0] = lf_tobf(acc[mt][1]); else out_base[i1 + n0] = acc[mt][1]; }
            if (n1 < a.n) { if (obf) out_bf[i1 + n1] = lf_tobf(acc[mt][3]); else out_base[i1 + n1] = acc[mt][3]; }
        }
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void gl_gemm_q4k_m16_tiled4(const __grid_constant__ GlimmerGemmArgs a) {
    gl_tiled_m16<false>(a, blockIdx.x, blockIdx.y);
}

extern "C" __global__ LF_LB_SM121(128, 4, 3) void gl_gemm_q4k_m16_compact(const __grid_constant__ GlimmerGemmArgs a) {
    gl_tiled_m16<true>(a, blockIdx.x, blockIdx.y);
}

// Pack independent projections into one grid without padding the narrow K/V
// projections or changing any matrix's split-K partition or reduction order.
struct GlimmerGemmGroup {
    GlimmerGemmArgs proj[4];
    int32_t end[4];
};
static_assert(sizeof(GlimmerGemmGroup) == 304, "GlimmerGemmGroup ABI mismatch");

template<bool DECODE, bool Compact = false>
LF_DEV void gl_tiled_group(const GlimmerGemmGroup& group) {
    int x = (int)blockIdx.x;
    int p = (x >= group.end[0]) + (x >= group.end[1]) + (x >= group.end[2]);
    if (p) x -= group.end[p - 1];
    const GlimmerGemmArgs& a = group.proj[p];
    int tiles = (a.n + 63) >> 6;
    if constexpr (DECODE) {
        if (a.compact_base) gl_tiled_m1<true>(a, x % tiles, x / tiles);
        else gl_tiled_m1<false>(a, x % tiles, x / tiles);
    } else {
        gl_tiled_m16<Compact, true>(a, x % tiles, x / tiles);
    }
}
extern "C" __global__ __launch_bounds__(128, 4) void gl_group_q4k_m16(const __grid_constant__ GlimmerGemmGroup a) {
    gl_tiled_group<false>(a);
}
extern "C" __global__ LF_LB_SM121(128, 4, 3) void gl_group_q4k_m16_compact(const __grid_constant__ GlimmerGemmGroup a) {
    gl_tiled_group<false, true>(a);
}
extern "C" __global__ __launch_bounds__(128, 4) void gl_group_q4k_m1(const __grid_constant__ GlimmerGemmGroup a) {
    gl_tiled_group<true>(a);
}

// Both FFN projections have identical shape and split count. Reduce the
// split planes in the same order as qsc_splitk_reduce_f32 before SwiGLU.
struct GlimmerSwigluArgs {
    const float* gate;
    const float* up;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t dim;
    int32_t split_k;
};
static_assert(sizeof(GlimmerSwigluArgs) == 48, "GlimmerSwigluArgs ABI mismatch");

LF_KERNEL(gl_q4k_swiglu_q8, GlimmerSwigluArgs) {
    lf_pdl_wait();
    int idx = ((int)blockIdx.y * a.dim) + (int)blockIdx.x * 256 + (int)threadIdx.x;
    int plane = (int)gridDim.y * a.dim;
    float gate = a.gate[idx];
    float up = a.up[idx];
    for (int sk = 1; sk < a.split_k; ++sk) {
        gate += a.gate[sk * plane + idx];
        up += a.up[sk * plane + idx];
    }
    int warp_base = idx & ~31;
    gl_warp_store_bf16_q8(lf_silu(gate) * up, warp_base, warp_base >> 4, a.out_bf16, a.out_q8, a.out_ds);
    lf_pdl_launch();
}

// ======================= BF16 M<=16 tensor-core GEMM =======================
LF_DEV void gl_hmma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

LF_DEV void gl_ldsm4_b_bf16(uint32_t (&r)[4], const bf16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = (int)(threadIdx.x & 31);
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    r[0] = r[1] = r[2] = r[3] = 0;
    (void)sm_base; (void)stride; (void)row_base; (void)col_base;
#endif
}

// A = BF16 weights `[n, k]` (k % 64 == 0), B = BF16 activations `[m, k]` (`1 <= m <= 16`),
// out = F32 (`mode & 0xFF == 1`) or BF16 (`mode & 0xFF == 0`), split-K encoded in `mode >> 8`.
// Grid = [ceil(n / 64), split_k, 1], block = 128.
extern "C" __global__ __launch_bounds__(128, 4) void gl_gemm_bf16_m16(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 800
    int tile = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int n_cta = tile * 64;
    if (n_cta >= a.n || a.k <= 0 || a.m <= 0 || a.m > 16) return;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    if (sk >= split_k) return;
    int n_b64 = a.k >> 6;
    int b_lo = (int)(((int64_t)n_b64 * sk) / split_k);
    int b_hi = (int)(((int64_t)n_b64 * (sk + 1)) / split_k);
    if (b_lo >= b_hi) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    __shared__ __align__(128) bf16_t s_w[64][72];
    __shared__ __align__(128) bf16_t s_x[16][72];
    float acc[2][4];
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.f;
    }
    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    const bf16_t* W = (const bf16_t*)a.codes;
    const bf16_t* X = (const bf16_t*)a.x;

    // Overlap reads of the next 64-column slice with the current HMMA tile.
    int row = tid >> 3, offset = (tid & 7) * 8;
    struct Stage { uint4 w[4], x; };
    auto load = [&](int b, Stage& r) {
        int k0 = b * 64 + offset;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            int gr = n_cta + row + 16 * i;
            r.w[i] = gr < a.n ? __ldg((const uint4*)(W + (int64_t)gr * a.k + k0)) : make_uint4(0,0,0,0);
        }
        r.x = row < a.m ? __ldg((const uint4*)(X + (int64_t)row * a.k + k0)) : make_uint4(0,0,0,0);
    };
    auto store_stage = [&](const Stage& r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*)&s_w[row + 16 * i][offset] = r.w[i];
        *(uint4*)&s_x[row][offset] = r.x;
    };
    Stage first;
    load(b_lo, first);
    store_stage(first);
    __syncthreads();
    for (int b = b_lo; b < b_hi; ++b) {
        Stage next;
        if (b + 1 < b_hi) load(b + 1, next);
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 16;
            uint32_t af[4];
            gl_ldsm4_a(af, &s_w[0][0], 72, wid * 16, ko);
            uint32_t bf[4];
            gl_ldsm4_b_bf16(bf, &s_x[0][0], 72, 0, ko);
            gl_hmma_bf16_m16n8k16(acc[0], af, bf[0], bf[1]);
            gl_hmma_bf16_m16n8k16(acc[1], af, bf[2], bf[3]);
        }
        if (b + 1 < b_hi) {
            __syncthreads();
            store_stage(next);
            __syncthreads();
        }
    }

    float* pf = (float*)a.out;
    bf16_t* ob = (bf16_t*)a.out;
    if (split_k > 1) pf += (int64_t)sk * a.m * a.n;
    bool write_bf = (split_k == 1) && (base_mode == 0);
    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;

    auto store = [&](int tok, int row, float v) {
        if (tok >= a.m || row >= a.n) return;
        v *= tsc;
        if (write_bf) ob[(int64_t)tok * a.n + row] = lf_tobf(v);
        else pf[(int64_t)tok * a.n + row] = v;
    };
#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int tokA = ni * 8 + 2 * t0;
        int tokB = tokA + 1;
        store(tokA, n0, acc[ni][0]);
        store(tokB, n0, acc[ni][1]);
        store(tokA, n1, acc[ni][2]);
        store(tokB, n1, acc[ni][3]);
    }
#else
    (void)a;
#endif
}
