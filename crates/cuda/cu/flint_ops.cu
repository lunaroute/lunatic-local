// Native zero-cuBLAS / zero-NCCL CUDA kernel suite for RecursiveSI Flint v1.1 (`flint`):
// - Host-mapped BF16 embedding lookup, fused residual-add + RMSNorm + inline `Q8_1_16` quant
// - Per-head `hd=128` Q/K RMSNorm + conditional NeoX RoPE + `F16` / `Q8_0` SWA-513 ring & Global NoPE KV store
// - Split-K (`SK=8`) online-softmax GQA-8 attention with learned `attn_sinks[h]`
// - 256-expert Sigmoid / Softmax top-6 router + always-active shared-expert MoE combine (`TP=1` & `TP=2`)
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
    const float* k_in;
    const float* v_in;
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
    int32_t split_k_and_flags; // [15:0]=split_k, bit 16=kv_q8, bit 17=use_rope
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
    const float* gate_in;
    const float* up_in;
    bf16_t* sw_bf16;
    int8_t* sw_q8;
    float2* sw_ds;
    const float* exp_partials;
    const float* sh_down;
    void* h_or_bf16;
    const float* next_norm_w;
    bf16_t* next_bf16;
    int8_t* next_q8;
    float2* next_ds;
    int32_t m;
    int32_t dim;
    int32_t n_experts;
    int32_t top_k;
    int32_t gating_and_flags; // [7:0]=gating_func (1=softmax,2=sigmoid), bit 8=weights_norm, bit 9=write_bf16_partial
    float route_scale;
    float eps;
};

static_assert(sizeof(FlintElemArgs) == 80, "FlintElemArgs ABI mismatch");
static_assert(sizeof(FlintAttnArgs) == 136, "FlintAttnArgs ABI mismatch");
static_assert(sizeof(FlintMoeArgs) == 168, "FlintMoeArgs ABI mismatch");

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

LF_DEV uint32_t fl_pack_half2(float x, float y) {
    __half2 h2 = __floats2half2_rn(x, y);
    return *(const uint32_t*)&h2;
}

LF_DEV float2 fl_unpack_half2(uint32_t u) {
    __half2 h2 = *(const __half2*)&u;
    return __half22float2(h2);
}

// 1. Embedding lookup (`grid = [M, 1, 1], block = [256, 1, 1]`): reads host-mapped BF16 `embed_w` -> F32 `h[M, dim]`.
LF_KERNEL(fl_embed_lookup, FlintElemArgs) {
    int m = (int)blockIdx.x;
    if (m >= a.m || a.dim <= 0) return;
    int tok = a.tokens[m];
    const bf16_t* erow = a.embed_w + (int64_t)tok * a.dim;
    float* hrow = a.h + (int64_t)m * a.dim;
    for (int i = (int)threadIdx.x; i < a.dim; i += 256) {
        hrow[i] = lf_bf(erow[i]);
    }
}

// 2. Optional residual add (`h += sub_in`, F32 or BF16) + RMSNorm(`h`, `norm_w`) -> `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [M, 1, 1], block = [256, 1, 1]` (`dim % 32 == 0`).
LF_KERNEL(fl_res_add_rmsnorm_q8, FlintElemArgs) {
    __shared__ float sm[8];
    int m = (int)blockIdx.x;
    if (m >= a.m || a.dim <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.dim;
    int64_t base = (int64_t)m * n;
    bool sub_bf16 = (a.flags & 1) != 0;
    bool skip_add = (a.flags & 2) != 0 || (a.sub_in == nullptr);

    float ss = 0.f;
    for (int i = tid; i < n; i += 256) {
        float v = a.h[base + i];
        if (!skip_add) {
            float sv = sub_bf16 ? lf_bf(((const bf16_t*)a.sub_in)[base + i]) : ((const float*)a.sub_in)[base + i];
            v += sv;
            a.h[base + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    ss = lf_warp_sum(ss);
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.f;
    float sc = rsqrtf(lf_warp_sum(tot) / (float)n + a.eps);

    if (a.norm_w != nullptr) {
        int n_blk32 = n >> 5;
        int64_t ds_base = (int64_t)m * (n >> 4);
        for (int b32 = wid; b32 < n_blk32; b32 += 8) {
            int i = b32 * 32 + lane;
            float y = a.h[base + i] * sc * a.norm_w[i];
            fl_warp_store_bf16_q8(y, base + b32 * 32, ds_base + b32 * 2, a.out_bf16, a.out_q8, a.out_ds);
        }
    }
}

// 3. Per-head Q/K RMSNorm (`hd = 128`) + conditional NeoX RoPE + `F16` / `Q8_0` KV store into SWA ring or Global pool.
// `grid = [n_head + n_kv, M, 1], block = [128, 1, 1]` (1 CTA per head, 4 warps = 128 threads = exact `hd`!).
LF_KERNEL(fl_qk_norm_rope_kv, FlintAttnArgs) {
    __shared__ float sm[4];
    __shared__ float sm_rope[128];
    int wg = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    if (m >= a.m || wg >= a.n_head + a.n_kv) return;

    int tid = (int)threadIdx.x; // 0..127
    int wid = tid >> 5;         // 0..3
    int lane = tid & 31;
    uint32_t pos = a.frame[0] + (uint32_t)m;
    bool kv_q8 = (a.split_k_and_flags & 0x10000) != 0;
    bool use_rope = (a.split_k_and_flags & 0x20000) != 0;
    bool is_q = (wg < a.n_head);

    float val = 0.f;
    float vv = 0.f;
    if (is_q) {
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
        float ang = (float)pos * freq;
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = sm_rope[pair];
        float x1 = sm_rope[pair + 64];
        val = (tid < 64) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        __syncthreads();
    }

    if (is_q) {
        a.q[((int64_t)m * a.n_head + wg) * 128 + tid] = val;
        return;
    }

    int kh = wg - a.n_head;
    uint32_t kv_slot = (a.n_swa > 0) ? (pos % (uint32_t)a.kv_len) : pos;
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
        // Q8_0 KV slot: 2 u32 scales (4 x f16) + 32 u32 codes = 34 u32/head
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

// 4. Split-K (`SK = 8`) online-softmax GQA-8 attention partial kernel (`hd = 128`, SWA-513 ring or Global NoPE).
// `grid = [n_head, split_k, M], block = [128, 1, 1]`.
LF_KERNEL(fl_attn_splitk_part, FlintAttnArgs) {
    __shared__ float sm[4];
    int h = (int)blockIdx.x;
    int sk = (int)blockIdx.y;
    int m = (int)blockIdx.z;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || sk >= split_k || m >= a.m) return;

    int tid = (int)threadIdx.x; // 0..127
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

// 5. Merge Split-K partials with learned `attn_sinks[h]` and write `out_bf16` + `Q8_1_16` (`out_q8`, `out_ds`).
// `grid = [n_head, M, 1], block = [128, 1, 1]`.
LF_KERNEL(fl_attn_reduce_sink_q8, FlintAttnArgs) {
    int h = (int)blockIdx.x;
    int m = (int)blockIdx.y;
    int split_k = a.split_k_and_flags & 0xFFFF;
    if (h >= a.n_head || m >= a.m) return;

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
}

// 6. 256-expert Sigmoid (gating_func=2) or Softmax (gating_func=1) top-K router + `expert_offsets` & `dst2src`.
// `grid = [1, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(fl_router_topk, FlintMoeArgs) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cursor[256];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int ne = a.n_experts;
    int k_sel = a.top_k;
    int gfunc = a.gating_and_flags & 0xFF;
    bool w_norm = (a.gating_and_flags & 0x100) != 0;
    if (ne > 256 || k_sel <= 0 || k_sel > 8 || a.m <= 0) return;

    s_counts[tid] = 0;
    __syncthreads();

    for (int m = wid; m < a.m; m += 8) {
        const float* rl = a.router_logits + (int64_t)m * ne;
        float sv[8];
        if (gfunc == 1) {
            // Softmax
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
            // Sigmoid (Flint v1.1 default!)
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
            if ((best_e & 31) == lane) sv[best_e >> 5] = -1.f;
            if (lane == 0) {
                a.out_ids[(int64_t)m * k_sel + r] = best_e;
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
    }
    __syncthreads();

    int total_pairs = a.m * k_sel;
    for (int i = tid; i < total_pairs; i += 256) {
        int ex = a.out_ids[i];
        int pos = atomicAdd(&s_cursor[ex], 1);
        a.dst2src[pos] = i;
    }
}

// 7. Dense / Shared-expert SwiGLU -> `sw_bf16` + `Q8_1_16` (`sw_q8`, `sw_ds`).
// `grid = [ceil(dim / 256), M, 1], block = [256, 1, 1]`.
LF_KERNEL(fl_swiglu_q8, FlintMoeArgs) {
    int m = (int)blockIdx.y;
    if (m >= a.m) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk32 = a.dim >> 5;
    int b32 = (int)blockIdx.x * 8 + wid;
    if (b32 >= n_blk32) return;

    int i = b32 * 32 + lane;
    int64_t off = (int64_t)m * a.dim;
    float y = lf_silu(a.gate_in[off + i]) * a.up_in[off + i];
    fl_warp_store_bf16_q8(y, off + b32 * 32, (int64_t)m * (a.dim >> 4) + b32 * 2, a.sw_bf16, a.sw_q8, a.sw_ds);
}

// 8. Fused MoE `top_k` partial sum + always-active `sh_down` + either:
//    - `TP=2` (`gating_and_flags & 0x200`): write BF16 partial into `h_or_bf16` for `tp2_push_sum_bf16`
//    - `TP=1`: `h += acc` + optional fused `next_norm_w` RMSNorm -> `next_bf16`/`next_q8`/`next_ds`!
// `grid = [M, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(fl_moe_shexp_combine, FlintMoeArgs) {
    __shared__ float sm[8];
    int m = (int)blockIdx.x;
    if (m >= a.m) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n = a.dim;
    int64_t cbase = (int64_t)m * n;
    int64_t dbase = (int64_t)m * a.top_k * n;
    bool write_bf16 = (a.gating_and_flags & 0x200) != 0;

    if (write_bf16) {
        bf16_t* dst = ((bf16_t*)a.h_or_bf16) + cbase;
        for (int i = tid; i < n; i += 256) {
            float acc = a.sh_down ? a.sh_down[cbase + i] : 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                acc += a.exp_partials[dbase + (int64_t)k * n + i];
            }
            dst[i] = lf_tobf(acc);
        }
        return;
    }

    float* h = ((float*)a.h_or_bf16) + cbase;
    float ss = 0.f;
    for (int i = tid; i < n; i += 256) {
        float acc = a.sh_down ? a.sh_down[cbase + i] : 0.f;
        for (int k = 0; k < a.top_k; ++k) {
            acc += a.exp_partials[dbase + (int64_t)k * n + i];
        }
        float v = h[i] + acc;
        h[i] = v;
        ss = fmaf(v, v, ss);
    }
    if (a.next_norm_w != nullptr) {
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[wid] = ss;
        __syncthreads();
        float tot = (lane < 8) ? sm[lane] : 0.f;
        float sc = rsqrtf(lf_warp_sum(tot) / (float)n + a.eps);
        int n_blk32 = n >> 5;
        int64_t ds_base = (int64_t)m * (n >> 4);
        for (int b32 = wid; b32 < n_blk32; b32 += 8) {
            int i = b32 * 32 + lane;
            float y = h[i] * sc * a.next_norm_w[i];
            fl_warp_store_bf16_q8(y, cbase + b32 * 32, ds_base + b32 * 2, a.next_bf16, a.next_q8, a.next_ds);
        }
    }
}
