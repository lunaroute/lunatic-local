// Zero-NCCL PCIe-only `TP=2` In-Graph Full-Duplex Posted-Write Push AllReduce & Vocab Reducers (`sm_86` + `sm_120a`).
// Capturable inside CUDA Graphs with zero per-token node updates (`uint64_t step_gen` monotonic sequence counter).
#include "common.cuh"

#define TP2_RING_SLOTS 4
// Descriptor word index inside each 128B (16 x uint64_t) flag slot.
// Word [0] holds `seq`; words [0..3] are used by 4-slice pipelined HostDmaFp8
// (`tp2_dma_signal_sub` / `tp2_dma_wait_sub`). Word [7] (byte offset 56) sits in the
// same 64B cacheline as word [0] while staying disjoint from [0..3].
#define TP2_FLAG_DESC_WORD 7

struct Tp2State {
    uint64_t step_gen;
    uint32_t cta_arrive[TP2_RING_SLOTS];
    uint32_t _pad_cfg[2];
    uint64_t cta_done_seq[TP2_RING_SLOTS];
};

LF_DEV void tp2_st_release_gpu_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence();
    *(volatile uint64_t*)p = v;
#endif
}

LF_DEV uint64_t tp2_ld_acquire_gpu_u64(const uint64_t* p) {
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

struct Tp2StepArgs {
    Tp2State* state;
};

struct Tp2AllReduceArgs {
    Tp2State* state;
    const bf16_t* local_in;
    const bf16_t* residual_in;  // optional (0 = none)
    const bf16_t* norm_w;       // optional (0 = skip rmsnorm)
    bf16_t* remote_inbox_base;  // [TP2_RING_SLOTS, slot_stride_elems]
    const bf16_t* local_inbox_base;
    uint64_t* remote_flags;     // [TP2_RING_SLOTS * 16] (128B cacheline stride: index = slot * 16)
    const uint64_t* local_flags;
    bf16_t* sum_out;            // written with `local + peer` (or `res + local + peer` if residual_in != 0)
    bf16_t* norm_out;           // optional (written when norm_w != 0)
    int8_t* q8_out;             // optional `Q8_1_16` codes (written when q8_out != 0 && norm_w != 0)
    float2* q8_ds_out;          // optional `Q8_1_16` `(d, d*sum)`
    int32_t rows;
    int32_t hidden;
    int32_t slot_stride_elems;
    int32_t sync_idx;
    int32_t syncs_per_step;
    float eps;
};

struct Tp2VocabPacket {
    float max_val;
    int32_t best_tok;
    float draft_val;
    int32_t _pad;
};

struct Tp2VocabRedArgs {
    Tp2State* state;
    const float* local_logits;      // [rows, local_vocab]
    const int32_t* draft_toks;      // optional [rows] (`anchor_tok[1..=rows]`, 0 = none)
    Tp2VocabPacket* remote_pkt_base;// [TP2_RING_SLOTS, 64]
    const Tp2VocabPacket* local_pkt_base;
    uint64_t* remote_flags;
    const uint64_t* local_flags;
    int32_t* out_toks;              // [rows]
    int32_t rows;
    int32_t local_vocab;
    int32_t vocab_offset;           // `0` on rank 0, `V / 2` on rank 1
    int32_t unpadded_vocab;
    int32_t sync_idx;
    int32_t syncs_per_step;
    float spec_margin;
    int32_t _pad;
};

LF_DEV void tp2_st_release_sys_u64(uint64_t* p, uint64_t v) {
#if LF_ARCH >= 700
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
#else
    __threadfence_system();
    *(volatile uint64_t*)p = v;
#endif
}

LF_DEV uint64_t tp2_ld_acquire_sys_u64(const uint64_t* p) {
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

// Writes the 64-bit RDMA proxy descriptor into `rem_flag[TP2_FLAG_DESC_WORD]` (word [7], byte
// offset 56 — same 64B cacheline as `rem_flag[0]`, disjoint from `rem_flag[0..3]` used by
// 4-slice pipelined HostDmaFp8) immediately before the system-scope release store to `rem_flag[0]`.
// Layout: bits [63:56] = region_id (0=inbox, 1=pkt, 2=bulk, 3=flag_only),
//         bits [55:32] = byte_off within slot (24 bits),
//         bits [31:0]  = byte_len.
LF_DEV void tp2_release_desc(
    uint64_t* rem_flag,
    uint64_t seq,
    uint32_t region_id,
    uint32_t byte_off,
    uint32_t byte_len
) {
    uint64_t desc = ((uint64_t)(region_id & 0xFFu) << 56)
                  | ((uint64_t)(byte_off & 0xFFFFFFu) << 32)
                  | (uint64_t)byte_len;
#if LF_ARCH >= 700
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(rem_flag + TP2_FLAG_DESC_WORD), "l"(desc) : "memory");
#else
    *(volatile uint64_t*)(rem_flag + TP2_FLAG_DESC_WORD) = desc;
#endif
    tp2_st_release_sys_u64(rem_flag, seq);
}

LF_DEV void tp2_st_wt_u4(uint4* dst, uint4 v) {
#if LF_ARCH >= 700
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *dst = v;
#endif
}

LF_DEV uint4 tp2_ld_cv_u4(const uint4* src) {
#if LF_ARCH >= 700
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
    return v;
#else
    return *src;
#endif
}

LF_DEV uint2 tp2_ld_cv_u2(const uint2* src) {
#if LF_ARCH >= 700
    uint2 v;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(src) : "memory");
    return v;
#else
    return *(volatile const uint2*)src;
#endif
}

LF_DEV uint16_t tp2_ld_cv_u16(const uint16_t* src) {
#if LF_ARCH >= 700
    uint16_t v;
    asm volatile("ld.global.cv.u16 %0, [%1];" : "=h"(v) : "l"(src) : "memory");
    return v;
#else
    return *(volatile const uint16_t*)src;
#endif
}

// Increments `state->step_gen` once at the start of each forward pass / graph replay.
LF_KERNEL(tp2_begin_step, Tp2StepArgs) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        a.state->step_gen += 1ull;
    }
}

// Multi-CTA-safe (`1 <= gridDim.x <= 16`, guaranteed co-resident on 82+ SMs) full-duplex posted-write push + sum:
// - Pushes `local_in[0..total_elems]` to `remote_inbox` via posted 16B `st.global.wt.v4.u32` PCIe writes.
// - Releases `remote_flags[slot * 16] = seq`, acquires `local_flags[slot * 16] == seq` via thread 0 + `__syncthreads()`.
// - Sums `local_in + peer_in (+ residual_in)` into `sum_out`, and when `gridDim.x == 1 && norm_w != nullptr`
//   fuses per-row `RMSNorm` (+ optional `Q8_1_16` quant) in the same launch!
template <bool FAST_RELEASE>
LF_DEV void tp2_push_sum_bf16_impl(const Tp2AllReduceArgs& a) {
    __shared__ float s_red[32];
    __shared__ uint32_t s_aborted;

    int total = a.rows * a.hidden;
    if (total <= 0) return;

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    bf16_t* rem_buf = a.remote_inbox_base + (int64_t)slot * a.slot_stride_elems;
    const bf16_t* loc_buf = a.local_inbox_base + (int64_t)slot * a.slot_stride_elems;
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;

    int tid = (int)threadIdx.x;
    int gtid = (int)blockIdx.x * (int)blockDim.x + tid;
    int gstride = (int)gridDim.x * (int)blockDim.x;

    // 1. Coalesced 16-byte (`8 x bf16`) posted PCIe writes into peer/host inbox.
    // R3-C3: On single-CTA fast decode (`FAST_RELEASE`, `n_u4 <= 1024`, no norm/residual), keep `local_in`
    // in registers (`lv0..lv3`) across the acquire spin so Phase 4 never re-reads `local_in` from memory!
    int n_u4 = total >> 3;
    const uint4* src_u4 = (const uint4*)a.local_in;
    uint4* rem_u4 = (uint4*)rem_buf;
    const int base_u4 = (int)blockIdx.x * 1024;
    bool use_reg_cache = FAST_RELEASE
        && (gridDim.x <= 8)
        && (blockDim.x == 256)
        && (a.norm_w == nullptr)
        && (a.residual_in == nullptr)
        && ((total & 7) == 0)
        && (n_u4 <= (int)gridDim.x * 1024);
    uint4 lv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv3 = make_uint4(0u, 0u, 0u, 0u);
    if (use_reg_cache) {
        const int i0 = base_u4 + tid;
        const int i1 = base_u4 + 256 + tid;
        const int i2 = base_u4 + 512 + tid;
        const int i3 = base_u4 + 768 + tid;
        if (i0 < n_u4) lv0 = src_u4[i0];
        if (i1 < n_u4) lv1 = src_u4[i1];
        if (i2 < n_u4) lv2 = src_u4[i2];
        if (i3 < n_u4) lv3 = src_u4[i3];
        if (i0 < n_u4) tp2_st_wt_u4(rem_u4 + i0, lv0);
        if (i1 < n_u4) tp2_st_wt_u4(rem_u4 + i1, lv1);
        if (i2 < n_u4) tp2_st_wt_u4(rem_u4 + i2, lv2);
        if (i3 < n_u4) tp2_st_wt_u4(rem_u4 + i3, lv3);
    } else {
        for (int i = gtid; i < n_u4; i += gstride) {
            tp2_st_wt_u4(rem_u4 + i, src_u4[i]);
        }
        for (int i = (n_u4 << 3) + gtid; i < total; i += gstride) {
            *(volatile uint16_t*)(rem_buf + i) = *(const uint16_t*)(a.local_in + i);
        }
    }

    // 2. System-scope release store once all participating CTAs finish pushing.
    // PTX MCM (`sm_70+`): `st.global.wt` -> `bar.cta.sync` -> `tid==0` `atom.add.acq_rel.gpu`
    // -> last-CTA `st.release.sys.global.u64` transitively orders all CTA payload writes before
    // the peer GPU's `ld.acquire.sys` without a 256-thread `fence.sc.sys` (`__threadfence_system()`).
    __syncthreads();
    uint32_t byte_len = (uint32_t)total * 2u;
    if (gridDim.x == 1) {
        if constexpr (!FAST_RELEASE) {
            __threadfence_system();
        }
        if (tid == 0) {
            tp2_release_desc(rem_flag, seq, 0u, 0u, byte_len);
        }
    } else {
        // Multi-CTA release has no upstream precedent for the fast-release path; keep the
        // system fence covering all participating CTAs' payload writes.
        __threadfence_system();
        if (tid == 0) {
            uint32_t prev;
#if LF_ARCH >= 700
            if constexpr (FAST_RELEASE) {
                asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;"
                             : "=r"(prev) : "l"(&a.state->cta_arrive[slot]) : "memory");
            } else {
                prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
            }
#else
            __threadfence();
            prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
#endif
            if (prev + 1u == gridDim.x) {
                a.state->cta_arrive[slot] = 0u;
                if constexpr (!FAST_RELEASE) {
                    __threadfence_system();
                }
                tp2_release_desc(rem_flag, seq, 0u, 0u, byte_len);
            }
        }
    }

    // 3. Single-leader PCIe acquire; sibling CTAs wake via on-card GPU-L2 `cta_done_seq[slot]`.
    if (tid == 0) {
        uint64_t f;
        if (gridDim.x == 1 || blockIdx.x == 0) {
            while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
            if (gridDim.x > 1) {
                tp2_st_release_gpu_u64(&a.state->cta_done_seq[slot], f);
            }
        } else {
            while ((f = tp2_ld_acquire_gpu_u64(&a.state->cta_done_seq[slot])) < seq) {}
        }
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) return;

    // 4. Coherent `ld.global.cv` sum (+ optional residual + optional single-CTA fused RMSNorm/Q8_1_16)
    const uint4* peer_u4 = (const uint4*)loc_buf;
    if (a.eps < 0.f && gridDim.x == 1) {
        // F32 in-place residual (`float* h = (float*)a.sum_out`) + optional F32 `norm_w` RMSNorm -> `norm_out` + `Q8_1_16`!
        int wid = tid >> 5;
        int lane = tid & 31;
        int nwarps = (int)blockDim.x >> 5;
        float pos_eps = -a.eps;
        float* h_all = (float*)a.sum_out;
        const float* nw = (const float*)a.norm_w;
        for (int r = 0; r < a.rows; ++r) {
            int64_t row_off = (int64_t)r * a.hidden;
            float* h = h_all + row_off;
            float sq = 0.f;
            int n_u4_row = a.hidden >> 3;
            const uint4* l_u4 = (const uint4*)(a.local_in + row_off);
            const uint4* p_u4 = (const uint4*)(loc_buf + row_off);
            float4* h4 = (float4*)h;
            for (int i8 = tid; i8 < n_u4_row; i8 += (int)blockDim.x) {
                uint4 lv = l_u4[i8];
                uint4 pv = tp2_ld_cv_u4(p_u4 + i8);
                const bf16_t* lp = (const bf16_t*)&lv;
                const bf16_t* pp = (const bf16_t*)&pv;
                float4 h_lo = h4[i8 * 2];
                float4 h_hi = h4[i8 * 2 + 1];
                h_lo.x += lf_bf(lp[0]) + lf_bf(pp[0]);
                h_lo.y += lf_bf(lp[1]) + lf_bf(pp[1]);
                h_lo.z += lf_bf(lp[2]) + lf_bf(pp[2]);
                h_lo.w += lf_bf(lp[3]) + lf_bf(pp[3]);
                h_hi.x += lf_bf(lp[4]) + lf_bf(pp[4]);
                h_hi.y += lf_bf(lp[5]) + lf_bf(pp[5]);
                h_hi.z += lf_bf(lp[6]) + lf_bf(pp[6]);
                h_hi.w += lf_bf(lp[7]) + lf_bf(pp[7]);
                h4[i8 * 2] = h_lo;
                h4[i8 * 2 + 1] = h_hi;
                sq = fmaf(h_lo.x, h_lo.x, fmaf(h_lo.y, h_lo.y, fmaf(h_lo.z, h_lo.z, fmaf(h_lo.w, h_lo.w, sq))));
                sq = fmaf(h_hi.x, h_hi.x, fmaf(h_hi.y, h_hi.y, fmaf(h_hi.z, h_hi.z, fmaf(h_hi.w, h_hi.w, sq))));
            }
            for (int c = (n_u4_row << 3) + tid; c < a.hidden; c += (int)blockDim.x) {
                uint16_t p_bits = tp2_ld_cv_u16(((const uint16_t*)loc_buf) + row_off + c);
                float pv = lf_bf(*(const bf16_t*)&p_bits);
                float lv = lf_bf(a.local_in[row_off + c]);
                float hv = h[c] + (lv + pv);
                h[c] = hv;
                sq = fmaf(hv, hv, sq);
            }
            if (nw != nullptr) {
                sq = lf_warp_sum(sq);
                if (lane == 0) s_red[wid] = sq;
                __syncthreads();
                float tot_sq = (lane < nwarps) ? s_red[lane] : 0.f;
                tot_sq = lf_warp_sum(tot_sq);
                float rstd = rsqrtf(tot_sq / (float)a.hidden + pos_eps);
                __syncthreads();

                if (a.q8_out != nullptr && (a.hidden % 32) == 0) {
                    for (int b32 = wid; b32 < a.hidden / 32; b32 += nwarps) {
                        int c = b32 * 32 + lane;
                        bf16_t n_bf = lf_tobf(h[c] * rstd * nw[c]);
                        if (a.norm_out) a.norm_out[row_off + c] = n_bf;
                        float nv = lf_bf(n_bf);
                        float amax = lf_warp_max(fabsf(nv));
                        float d = amax / 127.f;
                        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                        int q = max(-127, min(127, __float2int_rn(nv * inv)));
                        a.q8_out[row_off + c] = (int8_t)q;
                        int s16 = q;
#pragma unroll
                        for (int off = 8; off > 0; off >>= 1) {
                            s16 += __shfl_xor_sync(0xffffffffu, s16, off);
                        }
                        if (lane == 0) {
                            a.q8_ds_out[(int64_t)r * (a.hidden / 16) + b32 * 2] = make_float2(d, d * (float)s16);
                        } else if (lane == 16) {
                            a.q8_ds_out[(int64_t)r * (a.hidden / 16) + b32 * 2 + 1] = make_float2(d, d * (float)s16);
                        }
                    }
                } else if (a.norm_out != nullptr) {
                    for (int c = tid; c < a.hidden; c += (int)blockDim.x) {
                        a.norm_out[row_off + c] = lf_tobf(h[c] * rstd * nw[c]);
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    if (a.norm_w != nullptr && gridDim.x == 1) {
        int wid = tid >> 5;
        int lane = tid & 31;
        int nwarps = (int)blockDim.x >> 5;
        for (int r = 0; r < a.rows; ++r) {
            int64_t row_off = (int64_t)r * a.hidden;
            float sq = 0.f;
            for (int c = tid; c < a.hidden; c += (int)blockDim.x) {
                uint16_t p_bits = tp2_ld_cv_u16(((const uint16_t*)loc_buf) + row_off + c);
                float pv = lf_bf(*(const bf16_t*)&p_bits);
                float lv = lf_bf(a.local_in[row_off + c]);
                float rv = a.residual_in ? lf_bf(a.residual_in[row_off + c]) : 0.f;
                bf16_t h_bf = lf_tobf(rv + (lv + pv));
                a.sum_out[row_off + c] = h_bf;
                float hv = lf_bf(h_bf);
                sq = fmaf(hv, hv, sq);
            }
            sq = lf_warp_sum(sq);
            if (lane == 0) s_red[wid] = sq;
            __syncthreads();
            float tot_sq = (lane < nwarps) ? s_red[lane] : 0.f;
            tot_sq = lf_warp_sum(tot_sq);
            float rstd = rsqrtf(tot_sq / (float)a.hidden + a.eps);
            __syncthreads();

            if (a.q8_out != nullptr && (a.hidden % 32) == 0) {
                for (int b32 = wid; b32 < a.hidden / 32; b32 += nwarps) {
                    int c = b32 * 32 + lane;
                    bf16_t n_bf = lf_tobf(lf_bf(a.sum_out[row_off + c]) * rstd * lf_bf(a.norm_w[c]));
                    if (a.norm_out) a.norm_out[row_off + c] = n_bf;
                    float nv = lf_bf(n_bf);
                    float amax = lf_warp_max(fabsf(nv));
                    float d = amax / 127.f;
                    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                    int q = max(-127, min(127, __float2int_rn(nv * inv)));
                    a.q8_out[row_off + c] = (int8_t)q;
                    int s16 = q;
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        s16 += __shfl_xor_sync(0xffffffffu, s16, off);
                    }
                    if (lane == 0) {
                        a.q8_ds_out[(int64_t)r * (a.hidden / 16) + b32 * 2] = make_float2(d, d * (float)s16);
                    } else if (lane == 16) {
                        a.q8_ds_out[(int64_t)r * (a.hidden / 16) + b32 * 2 + 1] = make_float2(d, d * (float)s16);
                    }
                }
            } else if (a.norm_out != nullptr) {
                for (int c = tid; c < a.hidden; c += (int)blockDim.x) {
                    a.norm_out[row_off + c] = lf_tobf(lf_bf(a.sum_out[row_off + c]) * rstd * lf_bf(a.norm_w[c]));
                }
            }
            __syncthreads();
        }
        return;
    }

    const uint4* res_u4 = (const uint4*)a.residual_in;
    uint4* out_u4 = (uint4*)a.sum_out;
    if (use_reg_cache) {
        auto add_bf16_u4 = [](uint4 lv, uint4 pv) -> uint4 {
#if LF_ARCH >= 800
            __nv_bfloat162 a0 = *(__nv_bfloat162*)&lv.x, b0 = *(__nv_bfloat162*)&pv.x;
            __nv_bfloat162 a1 = *(__nv_bfloat162*)&lv.y, b1 = *(__nv_bfloat162*)&pv.y;
            __nv_bfloat162 a2 = *(__nv_bfloat162*)&lv.z, b2 = *(__nv_bfloat162*)&pv.z;
            __nv_bfloat162 a3 = *(__nv_bfloat162*)&lv.w, b3 = *(__nv_bfloat162*)&pv.w;
            __nv_bfloat162 r0 = __hadd2(a0, b0);
            __nv_bfloat162 r1 = __hadd2(a1, b1);
            __nv_bfloat162 r2 = __hadd2(a2, b2);
            __nv_bfloat162 r3 = __hadd2(a3, b3);
            return make_uint4(*(uint32_t*)&r0, *(uint32_t*)&r1, *(uint32_t*)&r2, *(uint32_t*)&r3);
#else
            const bf16_t* lp = (const bf16_t*)&lv;
            const bf16_t* pp = (const bf16_t*)&pv;
            uint4 ov;
            bf16_t* op = (bf16_t*)&ov;
#pragma unroll
            for (int k = 0; k < 8; ++k) op[k] = lf_tobf(lf_bf(lp[k]) + lf_bf(pp[k]));
            return ov;
#endif
        };
        const int i0 = base_u4 + tid;
        const int i1 = base_u4 + 256 + tid;
        const int i2 = base_u4 + 512 + tid;
        const int i3 = base_u4 + 768 + tid;
        uint4 pv0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pv1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pv2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pv3 = make_uint4(0u, 0u, 0u, 0u);
        if (i0 < n_u4) pv0 = tp2_ld_cv_u4(peer_u4 + i0);
        if (i1 < n_u4) pv1 = tp2_ld_cv_u4(peer_u4 + i1);
        if (i2 < n_u4) pv2 = tp2_ld_cv_u4(peer_u4 + i2);
        if (i3 < n_u4) pv3 = tp2_ld_cv_u4(peer_u4 + i3);
        if (i0 < n_u4) out_u4[i0] = add_bf16_u4(lv0, pv0);
        if (i1 < n_u4) out_u4[i1] = add_bf16_u4(lv1, pv1);
        if (i2 < n_u4) out_u4[i2] = add_bf16_u4(lv2, pv2);
        if (i3 < n_u4) out_u4[i3] = add_bf16_u4(lv3, pv3);
        return;
    }
    for (int i = gtid; i < n_u4; i += gstride) {
        uint4 lv = src_u4[i];
        uint4 pv = tp2_ld_cv_u4(peer_u4 + i);
        uint4 rv = res_u4 ? res_u4[i] : make_uint4(0, 0, 0, 0);
        const bf16_t* lp = (const bf16_t*)&lv;
        const bf16_t* pp = (const bf16_t*)&pv;
        const bf16_t* rp = (const bf16_t*)&rv;
        uint4 ov;
        bf16_t* op = (bf16_t*)&ov;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float sum = lf_bf(lp[k]) + lf_bf(pp[k]) + (res_u4 ? lf_bf(rp[k]) : 0.f);
            op[k] = lf_tobf(sum);
        }
        out_u4[i] = ov;
    }
    for (int i = (n_u4 << 3) + gtid; i < total; i += gstride) {
        uint16_t p_bits = tp2_ld_cv_u16(((const uint16_t*)loc_buf) + i);
        float sum = lf_bf(a.local_in[i]) + lf_bf(*(const bf16_t*)&p_bits) + (a.residual_in ? lf_bf(a.residual_in[i]) : 0.f);
        a.sum_out[i] = lf_tobf(sum);
    }
}

LF_KERNEL(tp2_push_sum_bf16, Tp2AllReduceArgs) { tp2_push_sum_bf16_impl<false>(a); }
LF_KERNEL(tp2_push_sum_bf16_fast, Tp2AllReduceArgs) { tp2_push_sum_bf16_impl<true>(a); }

// Warp-wide block-32 FP8 E4M3 quantize (`d = f16(amax / 448)`), shared by TX pack and RX local
// round-trip so Rank 0 and Rank 1 compute bit-identical `res + (fp8(r0) + fp8(r1))` sums.
LF_DEV uint8_t tp2_quant_e4m3_b32(float v, uint16_t& sc_u16, float& d) {
    float amax = lf_warp_max(fabsf(v));
    sc_u16 = __half_as_ushort(__float2half(amax * (1.f / 448.f)));
    d = __half2float(__ushort_as_half(sc_u16));
    float inv = (d > 0.f) ? (1.f / d) : 0.f;
    return lf_e4m3_from_f32(v * inv);
}

// Fused TP=2 BF16 AllReduce + 4-Stream HC (`block = [hidden / 4, 1, 1]`).
// Legacy rows 1..4: grid=[1,1,1], serial rows. Rows 5..8: grid=[rows,1,1],
// one consumer CTA per row; CTA 0 publishes the full payload. The host bounds the grid
// by SM count and disables PDL overlap; all CTAs must be able to make forward progress.
// Hyper-Connection Combine (`res_hc += bf16(local + peer) * inject_w`) + optional Next-Layer 4-Stream
// RMSNorm + `Q8_1_16` quant (`norm_w != nullptr`).
// Eliminates post-AllReduce launches and intermediate BF16 output round-trips.
// Pointer mapping on `Tp2AllReduceArgs`:
//   `local_in`    = `const bf16_t* [rows, hidden]`
//   `residual_in` = `const float*  [rows, 4]` (`inject_w`)
//   `norm_w`      = `const float*  [4, hidden]` (or `nullptr` for combine-only)
//   `sum_out`     = `float*        [rows, 4, hidden]` (`res_hc`, updated in-place)
//   `norm_out`    = `float*        [rows, 4, hidden]` (`d_xn_f32`, optional)
//   `q8_out`      = `int8_t*       [rows, 4, hidden]` (`d_xn_q8`, optional)
//   `q8_ds_out`   = `float2*       [rows, 4, hidden/16]` (`d_xn_ds`, optional)
extern "C" __global__ __launch_bounds__(1024, 1) void tp2_ar_hc_combine_norm_q8_v4(const __grid_constant__ Tp2AllReduceArgs a) {
    __shared__ float s_red[4][32];
    __shared__ uint32_t s_aborted;
    lf_pdl_wait();

    int n4 = a.hidden >> 2;
    int total = a.rows * a.hidden;
    bool row_parallel = gridDim.x > 1;
    if (total <= 0 || (a.hidden & 127) != 0 || a.hidden > 4096 || (int)blockDim.x != n4
        || (row_parallel && (a.rows < 5 || a.rows > 8 || (int)gridDim.x != a.rows))) {
        lf_pdl_launch();
        return;
    }

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = n4 >> 5;
    int n_sub16 = a.hidden >> 4;

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    bf16_t* rem_buf = a.remote_inbox_base + (int64_t)slot * a.slot_stride_elems;
    const bf16_t* loc_buf = a.local_inbox_base + (int64_t)slot * a.slot_stride_elems;
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;

    int n_u4 = total >> 3;
    const uint4* src_u4 = (const uint4*)a.local_in;
    uint4* rem_u4 = (uint4*)rem_buf;
    // One producer CTA pushes the complete small payload; the other CTAs only
    // consume rows. This preserves the existing single-CTA fast-release ordering
    // and avoids thousands of system fences and a cross-CTA producer barrier.
    if (!row_parallel || blockIdx.x == 0) {
        for (int i = tid; i < n_u4; i += n4) {
            tp2_st_wt_u4(rem_u4 + i, src_u4[i]);
        }
        __syncthreads();
        if (tid == 0) tp2_release_desc(rem_flag, seq, 0u, 0u, (uint32_t)total * 2u);
    }
    // Only CTA 0 polls across PCIe. GPU release/acquire fans out both readiness and
    // UINT64_MAX abort to sibling CTAs. No HC output is touched before this barrier.
    if (tid == 0) {
        uint64_t f;
        if (!row_parallel || blockIdx.x == 0) {
            while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
            if (row_parallel) tp2_st_release_gpu_u64(&a.state->cta_done_seq[slot], f);
        } else {
            while ((f = tp2_ld_acquire_gpu_u64(&a.state->cta_done_seq[slot])) < seq) {}
        }
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) {
        lf_pdl_launch();
        return;
    }

    float4* res4 = (float4*)a.sum_out;
    const float* inj = (const float*)a.residual_in;
    const float4* nw4 = (const float4*)a.norm_w;
    float4* out_f32_4 = (float4*)a.norm_out;
    uint32_t* out_q8_4 = (uint32_t*)a.q8_out;

    // Identical per-row lane assignment, BF16 sum rounding, FMA/reduction tree and
    // Q8 packing to the serial path. Only row ownership changes; shared reductions
    // are CTA-local. Stream completion protects ring reuse, as in the unfused transport.
    int row_begin = row_parallel ? (int)blockIdx.x : 0;
    int row_end = row_parallel ? row_begin + 1 : a.rows;
    for (int r = row_begin; r < row_end; ++r) {
        uint2 lv2 = __ldg(((const uint2*)a.local_in) + (int64_t)r * n4 + tid);
        uint2 pv2 = tp2_ld_cv_u2(((const uint2*)loc_buf) + (int64_t)r * n4 + tid);
        float s0, s1, s2, s3;
#if LF_ARCH >= 800
        __nv_bfloat162 la0 = *(__nv_bfloat162*)&lv2.x, pb0 = *(__nv_bfloat162*)&pv2.x;
        __nv_bfloat162 la1 = *(__nv_bfloat162*)&lv2.y, pb1 = *(__nv_bfloat162*)&pv2.y;
        __nv_bfloat162 sm0 = __hadd2(la0, pb0);
        __nv_bfloat162 sm1 = __hadd2(la1, pb1);
        uint32_t u0 = *(const uint32_t*)&sm0, u1 = *(const uint32_t*)&sm1;
        s0 = lf_bf(__ushort_as_bfloat16((uint16_t)(u0 & 0xFFFFu)));
        s1 = lf_bf(__ushort_as_bfloat16((uint16_t)(u0 >> 16)));
        s2 = lf_bf(__ushort_as_bfloat16((uint16_t)(u1 & 0xFFFFu)));
        s3 = lf_bf(__ushort_as_bfloat16((uint16_t)(u1 >> 16)));
#else
        bf16_t b0 = lf_tobf(lf_bf(__ushort_as_bfloat16((uint16_t)(lv2.x & 0xFFFFu))) + lf_bf(__ushort_as_bfloat16((uint16_t)(pv2.x & 0xFFFFu))));
        bf16_t b1 = lf_tobf(lf_bf(__ushort_as_bfloat16((uint16_t)(lv2.x >> 16)))     + lf_bf(__ushort_as_bfloat16((uint16_t)(pv2.x >> 16))));
        bf16_t b2 = lf_tobf(lf_bf(__ushort_as_bfloat16((uint16_t)(lv2.y & 0xFFFFu))) + lf_bf(__ushort_as_bfloat16((uint16_t)(pv2.y & 0xFFFFu))));
        bf16_t b3 = lf_tobf(lf_bf(__ushort_as_bfloat16((uint16_t)(lv2.y >> 16)))     + lf_bf(__ushort_as_bfloat16((uint16_t)(pv2.y >> 16))));
        s0 = lf_bf(b0); s1 = lf_bf(b1); s2 = lf_bf(b2); s3 = lf_bf(b3);
#endif

        float4 rv[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float iw = __ldg(inj + (int64_t)r * 4 + s);
            int64_t base4 = ((int64_t)r * 4 + s) * n4 + tid;
            float4 cur = res4[base4];
            cur.x = fmaf(s0, iw, cur.x);
            cur.y = fmaf(s1, iw, cur.y);
            cur.z = fmaf(s2, iw, cur.z);
            cur.w = fmaf(s3, iw, cur.w);
            res4[base4] = cur;
            rv[s] = cur;
            if (nw4 != nullptr) {
                float ss = fmaf(cur.x, cur.x, fmaf(cur.y, cur.y, fmaf(cur.z, cur.z, cur.w * cur.w)));
                ss = lf_warp_sum(ss);
                if (lane == 0) s_red[s][wid] = ss;
            }
        }
        if (nw4 != nullptr) {
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                int64_t base4 = ((int64_t)r * 4 + s) * n4 + tid;
                float tot = lf_warp_sum((lane < n_warps) ? s_red[s][lane] : 0.f);
                float sc = rsqrtf(tot / (float)a.hidden + a.eps);
                float4 nw = __ldg(nw4 + (int64_t)s * n4 + tid);
                float4 y = make_float4(rv[s].x * sc * nw.x, rv[s].y * sc * nw.y, rv[s].z * sc * nw.z, rv[s].w * sc * nw.w);
                if (out_f32_4) out_f32_4[base4] = y;
                if (out_q8_4 && a.q8_ds_out) {
                    float v0 = lf_rbf(y.x), v1 = lf_rbf(y.y), v2 = lf_rbf(y.z), v3 = lf_rbf(y.w);
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    float d = amax / 127.f;
                    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                    int q0 = max(-127, min(127, __float2int_rn(v0 * inv)));
                    int q1 = max(-127, min(127, __float2int_rn(v1 * inv)));
                    int q2 = max(-127, min(127, __float2int_rn(v2 * inv)));
                    int q3 = max(-127, min(127, __float2int_rn(v3 * inv)));
                    out_q8_4[base4] = ((uint32_t)(uint8_t)(int8_t)q0)
                                    | (((uint32_t)(uint8_t)(int8_t)q1) << 8)
                                    | (((uint32_t)(uint8_t)(int8_t)q2) << 16)
                                    | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
                    int s16 = q0 + q1 + q2 + q3;
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 2);
                    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
                    if ((lane & 3) == 0) {
                        a.q8_ds_out[((int64_t)r * 4 + s) * n_sub16 + (tid >> 2)] = make_float2(d, d * (float)s16);
                    }
                }
            }
            if (r + 1 < row_end) __syncthreads();
        }
    }
    lf_pdl_launch();
}

// Block-scaled 32-element `FP8 E4M3` PCIe AllReduce (`1.0625 B/elem` vs `2.0 B/elem` BF16 = `1.88x` less PCIe traffic!).
// Used for `M >= 8` verify & prefill chunks (`norm_w == 0 && (total % 32) == 0`), reusing the exact same ring slots:
//   - `[0 .. total)` bytes: `E4M3` payload (`total / 16` `uint4`s, 100% coalesced `st.global.wt.v4` / `ld.global.cv.v4`)
//   - `[align16(total) .. +2*(total/32))` bytes: `f16` per-32-elem scales
// `grid = [1..64, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_push_sum_fp8, Tp2AllReduceArgs) {
    __shared__ uint32_t s_aborted;
    int total = a.rows * a.hidden;
    int n_b32 = total >> 5;
    if (n_b32 <= 0) return;

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    uint8_t* rem_raw = (uint8_t*)(a.remote_inbox_base + (int64_t)slot * a.slot_stride_elems);
    const uint8_t* loc_raw = (const uint8_t*)(a.local_inbox_base + (int64_t)slot * a.slot_stride_elems);
    int64_t scale_byte_off = ((int64_t)total + 15LL) & ~15LL;
    uint16_t* rem_sc = (uint16_t*)(rem_raw + scale_byte_off);
    const uint16_t* loc_sc = (const uint16_t*)(loc_raw + scale_byte_off);
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * ((int)blockDim.x >> 5) + wid;
    int gwstride = (int)gridDim.x * ((int)blockDim.x >> 5);

    // 1. Warp-quantize each 32-element BF16 block -> 32B E4M3 + 2B f16 scale via posted PCIe writes
    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        float v = lf_bf(a.local_in[(int64_t)b32 * 32 + lane]);
        uint16_t sc_u16;
        float d;
        uint32_t q = (uint32_t)tp2_quant_e4m3_b32(v, sc_u16, d);
        uint32_t q1 = __shfl_xor_sync(0xffffffffu, q, 1);
        uint32_t q2 = __shfl_xor_sync(0xffffffffu, q, 2);
        uint32_t q3 = __shfl_xor_sync(0xffffffffu, q1, 2);
        uint32_t pk4 = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
        uint32_t w0 = __shfl_sync(0xffffffffu, pk4, (lane & 16) + 0);
        uint32_t w1 = __shfl_sync(0xffffffffu, pk4, (lane & 16) + 4);
        uint32_t w2 = __shfl_sync(0xffffffffu, pk4, (lane & 16) + 8);
        uint32_t w3 = __shfl_sync(0xffffffffu, pk4, (lane & 16) + 12);
        if (lane == 0 || lane == 16) {
            tp2_st_wt_u4(((uint4*)rem_raw) + (int64_t)b32 * 2 + (lane >> 4), make_uint4(w0, w1, w2, w3));
        }
        if (lane == 0) {
            *(volatile uint16_t*)(rem_sc + b32) = sc_u16;
        }
    }

    // 2. System fence + release flag + acquire peer flag
    __syncthreads();
    uint32_t fp8_bytes = (uint32_t)((scale_byte_off + (int64_t)n_b32 * 2 + 15LL) & ~15LL);
    if (gridDim.x == 1) {
        __threadfence_system();
        if (tid == 0) tp2_release_desc(rem_flag, seq, 0u, 0u, fp8_bytes);
    } else {
        __threadfence_system();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
            if (prev + 1u == gridDim.x) {
                a.state->cta_arrive[slot] = 0u;
                __threadfence_system();
                tp2_release_desc(rem_flag, seq, 0u, 0u, fp8_bytes);
            }
        }
    }
    if (tid == 0) {
        uint64_t f;
        while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) return;

    // 3. Coherent `ld.global.cv` E4M3 dequant + symmetric sum (+ optional residual) -> `sum_out`
    const uint4* peer_c4 = (const uint4*)loc_raw;
    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        uint16_t sc_u16 = (lane == 0) ? tp2_ld_cv_u16(loc_sc + b32) : 0u;
        sc_u16 = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sc_u16, 0);
        float d = __half2float(__ushort_as_half(sc_u16));

        uint4 p0 = (lane == 0) ? tp2_ld_cv_u4(peer_c4 + (int64_t)b32 * 2) : make_uint4(0, 0, 0, 0);
        uint4 p1 = (lane == 16) ? tp2_ld_cv_u4(peer_c4 + (int64_t)b32 * 2 + 1) : make_uint4(0, 0, 0, 0);
        uint4 pv = (lane < 16)
            ? make_uint4(__shfl_sync(0xffffffffu, p0.x, 0), __shfl_sync(0xffffffffu, p0.y, 0),
                         __shfl_sync(0xffffffffu, p0.z, 0), __shfl_sync(0xffffffffu, p0.w, 0))
            : make_uint4(__shfl_sync(0xffffffffu, p1.x, 16), __shfl_sync(0xffffffffu, p1.y, 16),
                         __shfl_sync(0xffffffffu, p1.z, 16), __shfl_sync(0xffffffffu, p1.w, 16));
        int w_idx = (lane >> 2) & 3;
        uint32_t word = (w_idx == 0) ? pv.x : ((w_idx == 1) ? pv.y : ((w_idx == 2) ? pv.z : pv.w));
        uint8_t code = (uint8_t)((word >> (8 * (lane & 3))) & 0xFFu);
        float peer_v = lf_e4m3_to_f32(code) * d;

        int64_t idx = (int64_t)b32 * 32 + lane;
        uint16_t loc_sc_u16;
        float loc_d;
        uint8_t loc_q = tp2_quant_e4m3_b32(lf_bf(a.local_in[idx]), loc_sc_u16, loc_d);
        float loc_v = lf_e4m3_to_f32(loc_q) * loc_d;
        float res_v = a.residual_in ? lf_bf(a.residual_in[idx]) : 0.f;
        a.sum_out[idx] = lf_tobf(res_v + (loc_v + peer_v));
    }
}

// ============================================================================
// Step 4: Hardware DMA Copy-Engine Prefill AllReduce (`5.7x` faster on PCIe!)
// ============================================================================

// Stage 1: Pack `local_in[total]` BF16 -> local GDDR6X `remote_inbox_base` (`d_dma_stage`) as block-scaled FP8 E4M3:
// layout = `[n_b32 * 32 bytes E4M3 | n_b32 * 2 bytes F16 scales]` (`total * 17 / 16` bytes, 100% coalesced!).
// `grid = [ctas, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_dma_pack_fp8, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int n_b32 = total >> 5;

    uint8_t* dst_raw = (uint8_t*)a.remote_inbox_base;
    uint16_t* dst_sc = (uint16_t*)(dst_raw + (int64_t)n_b32 * 32);

    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        int64_t idx = (int64_t)b32 * 32 + lane;
        float v = lf_bf(__ldg(a.local_in + idx));
        uint16_t sc_u16;
        float d;
        uint8_t q = tp2_quant_e4m3_b32(v, sc_u16, d);
        dst_raw[idx] = q;
        if (lane == 0) dst_sc[b32] = sc_u16;
    }
}

// Stage 2: 1-thread GPU-side release+acquire barrier between `cuMemcpyDtoHAsync` and `cuMemcpyHtoDAsync` (ZERO CPU sync!).
// `grid = [1, 1, 1], block = [1, 1, 1]`.
LF_KERNEL(tp2_dma_sync_flag, Tp2AllReduceArgs) {
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;
    uint32_t byte_len = (a.rows > 0 && a.hidden > 0) ? (uint32_t)((int64_t)a.rows * a.hidden * 2) : 0u;
    __threadfence_system();
    tp2_release_desc(rem_flag, seq, 0u, 0u, byte_len);
    uint64_t f;
    while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
    if (f == UINT64_MAX) return;
}

// Wave 4B: Split signal & wait for Full-Duplex 4-Slice Pipelined PCIe DMA AllReduce!
// `sync_idx` encodes `(sub << 16) | real_sync_idx` (`sub in 0..3`, using cacheline slots `rem_flag[sub]` / `loc_flag[sub]`).
LF_KERNEL(tp2_dma_signal_sub, Tp2AllReduceArgs) {
    int sub = (a.sync_idx >> 16) & 15;
    int sidx = a.sync_idx & 0xFFFF;
    int slot = sidx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)sidx;
    uint64_t* rem_flag = a.remote_flags + slot * 16 + sub;
    __threadfence_system();
    tp2_st_release_sys_u64(rem_flag, seq);
}

LF_KERNEL(tp2_dma_wait_sub, Tp2AllReduceArgs) {
    int sub = (a.sync_idx >> 16) & 15;
    int sidx = a.sync_idx & 0xFFFF;
    int slot = sidx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)sidx;
    const uint64_t* loc_flag = a.local_flags + slot * 16 + sub;
    while (tp2_ld_acquire_sys_u64(loc_flag) < seq) {}
}

// Stage 3a (FP8): Unpack peer FP8 E4M3 from local GDDR6X `local_inbox_base` (`d_dma_stage`) + sum `local_in` (+ optional `residual_in`) -> `sum_out`.
// `grid = [ctas, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_dma_unpack_sum_fp8, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int n_b32 = total >> 5;

    const uint8_t* src_raw = (const uint8_t*)a.local_inbox_base;
    const uint16_t* src_sc = (const uint16_t*)(src_raw + (int64_t)n_b32 * 32);

    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        uint16_t sc_u16 = (lane == 0) ? __ldg(src_sc + b32) : 0u;
        sc_u16 = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sc_u16, 0);
        float d = __half2float(__ushort_as_half(sc_u16));
        int64_t idx = (int64_t)b32 * 32 + lane;
        float peer_v = lf_e4m3_to_f32(__ldg(src_raw + idx)) * d;
        uint16_t loc_sc_u16;
        float loc_d;
        uint8_t loc_q = tp2_quant_e4m3_b32(lf_bf(__ldg(a.local_in + idx)), loc_sc_u16, loc_d);
        float loc_v = lf_e4m3_to_f32(loc_q) * loc_d;
        float res_v = a.residual_in ? lf_bf(__ldg(a.residual_in + idx)) : 0.f;
        a.sum_out[idx] = lf_tobf(res_v + (loc_v + peer_v));
    }
}

// Stage 3b (Exact BF16): Vectorized 128-bit sum of peer BF16 in local GDDR6X `local_inbox_base` + `local_in` (+ optional `residual_in`) -> `sum_out`.
// `grid = [ctas, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_dma_sum_bf16, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int tid = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int stride = (int)gridDim.x * 256;
    int n8 = total >> 3;
    const uint4* p8 = (const uint4*)a.local_inbox_base;
    const uint4* l8 = (const uint4*)a.local_in;
    const uint4* r8 = (const uint4*)a.residual_in;
    uint4* o8 = (uint4*)a.sum_out;
    for (int i8 = tid; i8 < n8; i8 += stride) {
        uint4 pv = __ldg(p8 + i8);
        uint4 lv = __ldg(l8 + i8);
        uint4 rv = a.residual_in ? __ldg(r8 + i8) : make_uint4(0u, 0u, 0u, 0u);
        uint4 ov;
        const bf16_t* pp = (const bf16_t*)&pv;
        const bf16_t* lp = (const bf16_t*)&lv;
        const bf16_t* rp = (const bf16_t*)&rv;
        bf16_t* op = (bf16_t*)&ov;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            op[j] = lf_tobf((a.residual_in ? lf_bf(rp[j]) : 0.f) + (lf_bf(lp[j]) + lf_bf(pp[j])));
        }
        o8[i8] = ov;
    }
}

// Vocab-parallel greedy + `--spec-margin` reducer (`grid = [1, 1, 1], block = [256, 1, 1]`, `rows <= 64`):
// Each rank reduces its local `[rows, local_vocab]` slice, exchanges `16 bytes/row` (`Tp2VocabPacket`),
// and deterministically picks the global argmax (with exact `--spec-margin` draft check) on both ranks!
// Row-parallel vocab argmax (`grid = [rows, 1, 1], block = [256, 1, 1]`).
// Each CTA owns one row (old version looped over all `rows` serially in a single CTA on one SM —
// ~200x off the bandwidth floor). Float4-vectorized scan; grid-wide arrive on `cta_arrive[slot]`
// (same protocol as `tp2_push_sum_fp8`) so the release flag is set only after every row's packet
// is written, then each CTA merges its own row.
LF_KERNEL(tp2_vocab_argmax_reduce, Tp2VocabRedArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ Tp2VocabPacket s_lp;
    __shared__ uint32_t s_aborted;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    int rows = min(a.rows, 64);
    int r = (int)blockIdx.x;
    if (r >= rows) {
        return;
    }

    Tp2VocabPacket* rem_pkt = a.remote_pkt_base + slot * 64;
    const Tp2VocabPacket* loc_pkt = a.local_pkt_base + slot * 64;
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;

    const float* lrow = a.local_logits + (int64_t)r * a.local_vocab;
    const int V = a.local_vocab;
    float best_v = -INFINITY;
    int32_t best_i = a.vocab_offset;
    if (a._pad == 2 && a.draft_toks != nullptr) {
        // Fast path: `local_logits` = stage1 part_vals, `draft_toks` = stage1 part_idxs.
        const int32_t* idx_row = a.draft_toks + (int64_t)r * V;
        for (int c = tid; c < V; c += 256) {
            int glob_id = a.vocab_offset + idx_row[c];
            float v = lrow[c];
            if (v > best_v || (v == best_v && glob_id < best_i)) {
                best_v = v;
                best_i = glob_id;
            }
        }
    } else if ((((uintptr_t)lrow) & 15u) == 0u) {
        // Vectorized scan: 4 floats per 16B load.
        const float4* lrow4 = (const float4*)lrow;
        const int n4 = V >> 2;
        const int unp = a.unpadded_vocab;
        for (int c = tid; c < n4; c += 256) {
            float4 f = lrow4[c];
            int g = a.vocab_offset + (c << 2);
            if (unp > 0 && g + 3 >= unp) {
                if (g + 0 < unp && (f.x > best_v || (f.x == best_v && g < best_i))) { best_v = f.x; best_i = g; }
                if (g + 1 < unp && (f.y > best_v || (f.y == best_v && g + 1 < best_i))) { best_v = f.y; best_i = g + 1; }
                if (g + 2 < unp && (f.z > best_v || (f.z == best_v && g + 2 < best_i))) { best_v = f.z; best_i = g + 2; }
                if (g + 3 < unp && (f.w > best_v || (f.w == best_v && g + 3 < best_i))) { best_v = f.w; best_i = g + 3; }
            } else {
                if (f.x > best_v || (f.x == best_v && g < best_i)) { best_v = f.x; best_i = g; }
                if (f.y > best_v || (f.y == best_v && g + 1 < best_i)) { best_v = f.y; best_i = g + 1; }
                if (f.z > best_v || (f.z == best_v && g + 2 < best_i)) { best_v = f.z; best_i = g + 2; }
                if (f.w > best_v || (f.w == best_v && g + 3 < best_i)) { best_v = f.w; best_i = g + 3; }
            }
        }
        for (int c = (n4 << 2) + tid; c < V; c += 256) {
            int glob_id = a.vocab_offset + c;
            if (unp > 0 && glob_id >= unp) continue;
            float v = lrow[c];
            if (v > best_v || (v == best_v && glob_id < best_i)) { best_v = v; best_i = glob_id; }
        }
    } else {
        for (int c = tid; c < V; c += 256) {
            int glob_id = a.vocab_offset + c;
            if (a.unpadded_vocab > 0 && glob_id >= a.unpadded_vocab) continue;
            float v = lrow[c];
            if (v > best_v || (v == best_v && glob_id < best_i)) {
                best_v = v;
                best_i = glob_id;
            }
        }
    }
    // Warp reduce (tie-break toward smaller token ID!)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float bv = (lane < 8) ? s_val[lane] : -INFINITY;
        int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            float dv = -INFINITY;
            if (a._pad != 2 && a.draft_toks != nullptr) {
                int dt = a.draft_toks[r];
                if (dt >= a.vocab_offset && dt < a.vocab_offset + V) {
                    dv = lrow[dt - a.vocab_offset];
                }
            }
            Tp2VocabPacket p;
            p.max_val = bv;
            p.best_tok = bi;
            p.draft_val = dv;
            p._pad = 0;
            s_lp = p;
            tp2_st_wt_u4(((uint4*)rem_pkt) + r, *(const uint4*)&p);
        }
    }
    __syncthreads();

    // Grid-wide arrive on `cta_arrive[slot]` (same protocol as `tp2_push_sum_fp8`): the release
    // flag is published only after every row's packet has been written by its CTA.
    // CTAs `r >= rows` returned early above, so exactly `rows` CTAs arrive here.
    if (tid == 0) {
        __threadfence_system();
        uint32_t pkt_bytes = (uint32_t)rows * 16u;
        if (rows == 1) {
            tp2_release_desc(rem_flag, seq, 1u, 0u, pkt_bytes);
        } else {
            uint32_t prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
            if (prev + 1u == (uint32_t)rows) {
                a.state->cta_arrive[slot] = 0u;
                __threadfence_system();
                tp2_release_desc(rem_flag, seq, 1u, 0u, pkt_bytes);
            }
        }
        uint64_t f;
        while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
        s_aborted = (f == UINT64_MAX) ? 1u : 0u;
    }
    __syncthreads();
    if (s_aborted) return;

    if (tid == 0) {
        Tp2VocabPacket lp = s_lp;
        uint4 pu4 = tp2_ld_cv_u4(((const uint4*)loc_pkt) + r);
        Tp2VocabPacket pp = *(const Tp2VocabPacket*)&pu4;
        float best_v = lp.max_val;
        int32_t best_i = lp.best_tok;
        if (pp.max_val > best_v || (pp.max_val == best_v && pp.best_tok < best_i)) {
            best_v = pp.max_val;
            best_i = pp.best_tok;
        }
        if (a._pad != 2 && a.draft_toks != nullptr && a.spec_margin > 0.f && (a._pad == 0 || r + 1 < rows)) {
            int dt = a.draft_toks[r];
            float dv = fmaxf(lp.draft_val, pp.draft_val);
            if (dt >= 0 && (a.unpadded_vocab <= 0 || dt < a.unpadded_vocab) && isfinite(dv)) {
                if (best_v - dv <= a.spec_margin) {
                    best_i = dt;
                }
            }
        }
        if (best_i < 0 || (a.unpadded_vocab > 0 && best_i >= a.unpadded_vocab)) best_i = 0;
        a.out_toks[r] = best_i;
    }
}

// Exact two-pass TP sampled-decoding candidate compaction. This deliberately
// does not reuse tp2_sample_topk_stage1: four winners per partition are not enough.
struct AsrOpArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6;
    uint32_t a0, a1, a2, a3, a4, a5;
    float f0, f1;
};
static_assert(sizeof(AsrOpArgs) == 88, "AsrOpArgs ABI mismatch");

// Integer comparisons preserve subnormals even with FTZ compiler flags. Treat
// +/-0 as equal, but carry the original bits through selection and output.
LF_DEV uint32_t tp_vocab_top64_key(uint32_t bits) {
    if ((bits & 0x7fffffffu) == 0u) return 0x80000000u;
    return lf_xor_b32(bits, (bits >> 31) ? 0xffffffffu : 0x80000000u);
}

LF_DEV bool tp_vocab_top64_better(uint32_t vb, uint32_t id, uint32_t ob, uint32_t oi) {
    uint32_t vk = tp_vocab_top64_key(vb), ok = tp_vocab_top64_key(ob);
    return vk > ok || (vk == ok && id < oi);
}

LF_DEV void tp_vocab_top64_warp(uint32_t& bits, uint32_t& id) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        uint32_t vb = __shfl_down_sync(0xffffffffu, bits, delta);
        uint32_t vi = __shfl_down_sync(0xffffffffu, id, delta);
        if (tp_vocab_top64_better(vb, vi, bits, id)) { bits = vb; id = vi; }
    }
}

// AsrOpArgs ABI (all other fields unused):
//   b0 = input, b1 = output (non-overlapping device buffers).
//   a0 = input width, a1 = vocab_offset, a2 = unpadded_vocab (exclusive ID bound),
//   a3 = mode: 0 dense float input [rows, a0]; 1 candidate input with a0=4096,
//        each row [4096 float values, 4096 u32 global IDs]; a1 ignored in mode 1.
//   a4 = candidates to retain per partition, 1..64; 0 keeps the legacy 64.
//        Both passes must use the same value. Packet strides remain fixed at 64.
// Launch exactly block=[256,1,1]. Pass 1: mode=0, grid=[64,rows,1], a0<=262144.
// Pass 2: mode=1, grid=[1,rows,1], b0=pass-1 output. Valid IDs must be unique per row
// (as produced by pass 1). Dense IDs a1+c must fit u32 and be < a2 to be valid.
// With parts=gridDim.x, output is per row [parts*64 floats, parts*64 u32 IDs],
// partition p at p*64 in each half. Partition p covers [p*a0/parts,(p+1)*a0/parts).
// Each partition emits descending values, ties by smaller global ID; ignore all
// nonfinite values and padding. Unused entries are (-inf, UINT32_MAX).
// The host may fall back if the top-k boundary is zero for CPU +/-0 semantics.
//
// Each partition has <=4096 inputs: retain ALL <=16 candidates/thread, not a
// truncated local shortlist. Scalar-indexed, fully unrolled arrays permit register
// allocation without local-memory indexing; a modest launch bound avoids an
// aggressive occupancy register cap (verify spill counts when building).
// Only the winning thread rescans its candidates after each shared winner reduction.
// Any global top-k entry is in its partition's top-k, so both passes are exact.
extern "C" __global__ __launch_bounds__(256, 1) void tp_vocab_top64(const __grid_constant__ AsrOpArgs a) {
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || a.a3 > 1 || a.a4 > 64 || (a.a3 == 0 && (a.a0 > 262144 || gridDim.x != 64))
        || (a.a3 == 1 && (a.a0 != 4096 || gridDim.x != 1))) return;

    const uint32_t invalid_bits = 0xff800000u, invalid_id = 0xffffffffu;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    const uint32_t parts = gridDim.x, width = a.a0;
    const uint32_t begin = blockIdx.x * width / parts;
    const uint32_t end = (blockIdx.x + 1) * width / parts;
    const uint64_t input_stride = (a.a3 == 0 ? 1ull : 2ull) * width;
    const uint32_t* input = (const uint32_t*)a.b0 + blockIdx.y * input_stride;
    const uint32_t output_width = parts * 64;
    const uint32_t keep = a.a4 ? a.a4 : 64;
    uint32_t* output = (uint32_t*)a.b1 + (uint64_t)blockIdx.y * output_width * 2;
    if (tid >= keep && tid < 64) {
        output[blockIdx.x * 64 + tid] = invalid_bits;
        output[output_width + blockIdx.x * 64 + tid] = invalid_id;
    }
    __shared__ uint32_t warp_bits[8], warp_ids[8], winner_id;

    uint32_t values[16], ids[16];
    uint32_t head_bits = invalid_bits, head_id = invalid_id;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        uint32_t c = begin + tid + j * 256;
        uint32_t bits = invalid_bits, id = invalid_id;
        if (c < end) {
            bits = input[c];
            if (a.a3 == 0) {
                uint64_t global_id = (uint64_t)a.a1 + c;
                if (global_id < a.a2) id = (uint32_t)global_id;
            } else {
                id = input[width + c];
            }
            if ((bits & 0x7f800000u) == 0x7f800000u || id >= a.a2) {
                bits = invalid_bits;
                id = invalid_id;
            }
        }
        values[j] = bits;
        ids[j] = id;
        if (tp_vocab_top64_better(bits, id, head_bits, head_id)) {
            head_bits = bits;
            head_id = id;
        }
    }

    #pragma unroll 1
    for (uint32_t rank = 0; rank < keep; ++rank) {
        uint32_t bits = head_bits, id = head_id;
        tp_vocab_top64_warp(bits, id);
        if (lane == 0) { warp_bits[warp] = bits; warp_ids[warp] = id; }
        __syncthreads();
        if (warp == 0) {
            bits = lane < 8 ? warp_bits[lane] : invalid_bits;
            id = lane < 8 ? warp_ids[lane] : invalid_id;
            tp_vocab_top64_warp(bits, id);
            if (lane == 0) {
                winner_id = id;
                uint32_t dst = blockIdx.x * 64 + rank;
                output[dst] = bits;
                output[output_width + dst] = id;
            }
        }
        __syncthreads();
        if (rank + 1 < keep && head_id != invalid_id && head_id == winner_id) {
            uint32_t removed = head_id;
            head_bits = invalid_bits;
            head_id = invalid_id;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ids[j] == removed) { values[j] = invalid_bits; ids[j] = invalid_id; }
                if (tp_vocab_top64_better(values[j], ids[j], head_bits, head_id)) {
                    head_bits = values[j];
                    head_id = ids[j];
                }
            }
        }
    }
}

// ============================================================================
// E5: In-Graph `TP=1` / `TP=2` GPU Top-K / Top-P / Min-P Sampler (`0` DtoH logits!)
// ============================================================================

struct Tp2SampleCfg {
    float inv_temp;
    float top_p;
    float min_p;
    int32_t top_k;
    uint64_t rng;
    uint64_t _pad;
};

LF_DEV bool tp2_cand_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

// Stage 1: `64 * rows` CTAs scan `local_logits[row, 0..local_vocab]` and write exact top-4 `(val, global_id)`
// per CTA (256 local candidates per row) into `out_toks` buffer laid out per row (`512` u32s/row):
//   - `[row*512 .. row*512+256)` floats: candidate logits
//   - `[row*512+256 .. row*512+512)` int32s: candidate global token IDs
// `grid = [64, rows, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_sample_topk_stage1, Tp2VocabRedArgs) {
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    int cta = (int)blockIdx.x;
    int row = (int)blockIdx.y;
    if (row >= a.rows) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float tv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t ti[4] = {0x7fffffff, 0x7fffffff, 0x7fffffff, 0x7fffffff};

    int n = a.local_vocab;
    const float* lrow = a.local_logits + (int64_t)row * n;
    int start = (int)((int64_t)cta * n / (int)gridDim.x);
    int end = (int)((int64_t)(cta + 1) * n / (int)gridDim.x);

    for (int c = start + tid; c < end; c += 256) {
        int32_t gid = a.vocab_offset + c;
        if (a.unpadded_vocab > 0 && gid >= a.unpadded_vocab) continue;
        float v = lrow[c];
        if (!isfinite(v)) continue;
        if (tp2_cand_better(v, gid, tv[3], ti[3])) {
            tv[3] = v; ti[3] = gid;
            if (tp2_cand_better(tv[3], ti[3], tv[2], ti[2])) {
                float fv = tv[2]; int32_t fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi;
            }
            if (tp2_cand_better(tv[2], ti[2], tv[1], ti[1])) {
                float fv = tv[1]; int32_t fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi;
            }
            if (tp2_cand_better(tv[1], ti[1], tv[0], ti[0])) {
                float fv = tv[0]; int32_t fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi;
            }
        }
    }

    float* out_v = ((float*)a.out_toks) + (int64_t)row * 512;
    int32_t* out_i = ((int32_t*)a.out_toks) + (int64_t)row * 512 + 256;

    // Extract exact top-4 candidates from this CTA in 4 fast block-argmax rounds
    for (int k = 0; k < 4; ++k) {
        float bv = tv[0];
        int32_t bi = ti[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (tp2_cand_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float gv = (lane < 8) ? s_v[lane] : -INFINITY;
            int32_t gi = (lane < 8) ? s_i[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, gv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, gi, off);
                if (tp2_cand_better(ov, oi, gv, gi)) { gv = ov; gi = oi; }
            }
            if (lane == 0) {
                s_v[0] = gv;
                s_i[0] = gi;
                out_v[cta * 4 + k] = gv;
                out_i[cta * 4 + k] = gi;
            }
        }
        __syncthreads();
        int32_t win_id = s_i[0];
        if (ti[0] == win_id) {
            tv[0] = tv[1]; ti[0] = ti[1];
            tv[1] = tv[2]; ti[1] = ti[2];
            tv[2] = tv[3]; ti[2] = ti[3];
            tv[3] = -INFINITY; ti[3] = 0x7fffffff;
        }
        __syncthreads();
    }
}

// Stage 2: Bitonic-sort 256 local candidates, exchange top-64 over `HostMappedPush` (`TP=2`, 512 B payload),
// merge top-128 in canonical `(val desc, global_id asc)` order, apply exact `top_k` / `min_p` / `temp` / `top_p`,
// and draw identically on both ranks into `out_toks[0]`.
// `local_logits` = packed stage-1 buffer (`[0..256)` f32 vals, `[256..512)` i32 global ids).
// `draft_toks` = `const Tp2SampleCfg*`.
// `remote_pkt_base == nullptr` runs single-GPU `TP=1` mode over top-128 local candidates.
// `grid = [1, 1, 1], block = [256, 1, 1]`.
LF_KERNEL(tp2_sample_reduce, Tp2VocabRedArgs) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_p[128];
    __shared__ uint32_t s_aborted;

    int tid = (int)threadIdx.x;
    const float* in_v = a.local_logits;
    const int32_t* in_i = ((const int32_t*)a.local_logits) + 256;
    s_v[tid] = in_v[tid];
    s_i[tid] = in_i[tid];
    __syncthreads();

    // 256-element bitonic sort descending by (val desc, global_id asc)
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float va = s_v[tid], vb = s_v[ixj];
                int32_t ia = s_i[tid], ib = s_i[ixj];
                bool a_better = tp2_cand_better(va, ia, vb, ib);
                if (desc ? !a_better : a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (a.remote_pkt_base != nullptr) {
        int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
        uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
        Tp2VocabPacket* rem_pkt = a.remote_pkt_base + slot * 64;
        const Tp2VocabPacket* loc_pkt = a.local_pkt_base + slot * 64;
        uint64_t* rem_flag = a.remote_flags + slot * 16;
        const uint64_t* loc_flag = a.local_flags + slot * 16;

        if (tid < 64) {
            Tp2VocabPacket p;
            p.max_val = s_v[tid];
            p.best_tok = s_i[tid];
            p.draft_val = 0.f;
            p._pad = 0;
            tp2_st_wt_u4(((uint4*)rem_pkt) + tid, *(const uint4*)&p);
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
            tp2_release_desc(rem_flag, seq, 1u, 0u, 64u * 16u);
            uint64_t f;
            while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
            s_aborted = (f == UINT64_MAX) ? 1u : 0u;
        }
        __syncthreads();
        if (s_aborted) return;
        if (tid >= 64 && tid < 128) {
            uint4 pu4 = tp2_ld_cv_u4(((const uint4*)loc_pkt) + (tid - 64));
            Tp2VocabPacket pp = *(const Tp2VocabPacket*)&pu4;
            s_v[tid] = pp.max_val;
            s_i[tid] = pp.best_tok;
        }
        __syncthreads();

        // 128-element bitonic sort across [my top-64, peer top-64]
        for (int k = 2; k <= 128; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                if (tid < 128) {
                    int ixj = tid ^ j;
                    if (ixj > tid) {
                        bool desc = ((tid & k) == 0);
                        float va = s_v[tid], vb = s_v[ixj];
                        int32_t ia = s_i[tid], ib = s_i[ixj];
                        bool a_better = tp2_cand_better(va, ia, vb, ib);
                        if (desc ? !a_better : a_better) {
                            s_v[tid] = vb; s_i[tid] = ib;
                            s_v[ixj] = va; s_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    if (tid == 0) {
        const Tp2SampleCfg* cfg = (const Tp2SampleCfg*)a.draft_toks;
        int n_cand = 128;
        if (cfg->top_k > 0 && cfg->top_k < n_cand) n_cand = cfg->top_k;
        float max_v = s_v[0];
        if (!isfinite(max_v)) {
            a.out_toks[0] = 0;
            return;
        }
        float inv_t = cfg->inv_temp;
        float min_p_val = (cfg->min_p > 0.f && cfg->min_p < 1.f)
            ? (max_v + logf(cfg->min_p) / inv_t)
            : -INFINITY;

        int eff_k = 0;
        float sum_p = 0.f;
        for (int j = 0; j < n_cand; ++j) {
            float v = s_v[j];
            if (!isfinite(v) || (j > 0 && v < min_p_val)) break;
            float p = expf((v - max_v) * inv_t);
            s_p[j] = p;
            sum_p += p;
            eff_k = j + 1;
        }
        if (eff_k == 0 || sum_p <= 0.f) {
            a.out_toks[0] = s_i[0];
            return;
        }

        float norm_p = sum_p;
        int nuc_k = eff_k;
        if (cfg->top_p > 0.f && cfg->top_p < 1.f) {
            float cut = cfg->top_p * sum_p;
            float acc = 0.f;
            for (int j = 0; j < eff_k; ++j) {
                acc += s_p[j];
                nuc_k = j + 1;
                if (acc >= cut) break;
            }
            norm_p = acc;
        }

        uint64_t z = cfg->rng + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        float u = (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
        float thresh = u * norm_p;
        float acc = 0.f;
        int32_t picked = s_i[nuc_k - 1];
        for (int j = 0; j < nuc_k; ++j) {
            acc += s_p[j];
            if (acc >= thresh) {
                picked = s_i[j];
                break;
            }
        }
        a.out_toks[0] = picked;
    }
}

// ============================================================================
// E6-STOCHASTIC-MTP: Lossless On-GPU Speculative Rejection Sampler (`m <= 4`)
// ============================================================================

struct Tp2SampleVerifyCfg {
    float inv_temp;
    float top_p;
    float min_p;
    int32_t top_k;
    uint64_t rng;
    int32_t drafts[4]; // `drafts[0..rows-1]` to verify; `rows <= 4`
};

LF_DEV float tp2_splitmix_u01(uint64_t seed) {
    uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    return (float)((z >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// Lossless speculative rejection sampling over `rows <= 4` verify positions (`grid = [1, 1, 1], block = [256, 1, 1]`):
// - `local_logits`: packed stage-1 buffer (`rows * 512` u32s)
// - `draft_toks`: `const Tp2SampleVerifyCfg*`
// - `remote_pkt_base` / `local_pkt_base`: `uint2*` slot bases in `inbox` (`rows * 64` `uint2`s = `512 B/row`) for `TP=2`,
//   or `nullptr` for `TP=1`!
// - `out_toks`: `[rows + 1]` i32 -> writes `out_toks[0..=n_acc]` (accepted drafts + exact residual/bonus draw) and `out_toks[rows] = n_acc`!
LF_KERNEL(tp2_sample_verify_reduce, Tp2VocabRedArgs) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float my_v[4][64];
    __shared__ int32_t my_i[4][64];
    __shared__ float s_p[128];
    __shared__ int32_t s_done;
    __shared__ uint32_t s_aborted;

    int tid = (int)threadIdx.x;
    int rows = min(a.rows, 4);
    if (rows <= 0) return;

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = (a.remote_pkt_base != nullptr)
        ? (a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx)
        : 0ull;
    uint2* rem_u2 = (uint2*)a.remote_pkt_base;
    const uint2* loc_u2 = (const uint2*)a.local_pkt_base;

    // 1. Sort all `rows` local top-256 slices -> top-64 per row (+ single-sync WC push for TP=2)
    for (int r = 0; r < rows; ++r) {
        const float* in_v = a.local_logits + (int64_t)r * 512;
        const int32_t* in_i = ((const int32_t*)a.local_logits) + (int64_t)r * 512 + 256;
        s_v[tid] = in_v[tid];
        s_i[tid] = in_i[tid];
        __syncthreads();

        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool desc = ((tid & k) == 0);
                    float va = s_v[tid], vb = s_v[ixj];
                    int32_t ia = s_i[tid], ib = s_i[ixj];
                    bool a_better = tp2_cand_better(va, ia, vb, ib);
                    if (desc ? !a_better : a_better) {
                        s_v[tid] = vb; s_i[tid] = ib;
                        s_v[ixj] = va; s_i[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid < 64) {
            my_v[r][tid] = s_v[tid];
            my_i[r][tid] = s_i[tid];
            if (rem_u2 != nullptr) {
                uint32_t px = __float_as_uint(s_v[tid]);
                uint32_t py = (uint32_t)s_i[tid];
                asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};"
                             :: "l"(rem_u2 + r * 64 + tid), "r"(px), "r"(py) : "memory");
            }
        }
        __syncthreads();
    }

    // 2. Single PCIe release/acquire for all `rows` top-64 packets!
    // Note: `a.remote_pkt_base` points into the inbox slot (`region_id = 0`), `rows * 64` `uint2`s = `rows * 512` B.
    if (a.remote_pkt_base != nullptr) {
        uint64_t* rem_flag = a.remote_flags + slot * 16;
        const uint64_t* loc_flag = a.local_flags + slot * 16;
        if (tid == 0) {
            __threadfence_system();
            tp2_release_desc(rem_flag, seq, 0u, 0u, (uint32_t)rows * 64u * 8u);
            uint64_t f;
            while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
            s_aborted = (f == UINT64_MAX) ? 1u : 0u;
        }
        __syncthreads();
        if (s_aborted) return;
    }

    if (tid == 0) {
        s_done = 0;
        a.out_toks[rows] = 0;
    }
    __syncthreads();

    // 3. Exact lossless speculative rejection sampling across `r = 0..rows`
    for (int r = 0; r < rows; ++r) {
        if (s_done != 0) break;

        if (tid < 64) {
            s_v[tid] = my_v[r][tid];
            s_i[tid] = my_i[r][tid];
        } else if (tid < 128) {
            if (loc_u2 != nullptr) {
                uint2 p;
                const uint32_t* src = (const uint32_t*)(loc_u2 + r * 64 + (tid - 64));
                asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(p.x), "=r"(p.y) : "l"(src) : "memory");
                s_v[tid] = __uint_as_float(p.x);
                s_i[tid] = (int32_t)p.y;
            } else {
                s_v[tid] = -INFINITY;
                s_i[tid] = 0x7fffffff;
            }
        }
        __syncthreads();

        if (loc_u2 != nullptr) {
            for (int k = 2; k <= 128; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    if (tid < 128) {
                        int ixj = tid ^ j;
                        if (ixj > tid) {
                            bool desc = ((tid & k) == 0);
                            float va = s_v[tid], vb = s_v[ixj];
                            int32_t ia = s_i[tid], ib = s_i[ixj];
                            bool a_better = tp2_cand_better(va, ia, vb, ib);
                            if (desc ? !a_better : a_better) {
                                s_v[tid] = vb; s_i[tid] = ib;
                                s_v[ixj] = va; s_i[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }

        if (tid == 0) {
            const Tp2SampleVerifyCfg* cfg = (const Tp2SampleVerifyCfg*)a.draft_toks;
            int n_cand = (loc_u2 != nullptr) ? 128 : 64;
            if (cfg->top_k > 0 && cfg->top_k < n_cand) n_cand = cfg->top_k;

            float max_v = s_v[0];
            if (!isfinite(max_v)) {
                a.out_toks[r] = 0;
                a.out_toks[rows] = r;
                s_done = 1;
            } else {
                float inv_t = cfg->inv_temp;
                float min_p_val = (cfg->min_p > 0.f && cfg->min_p < 1.f)
                    ? (max_v + logf(cfg->min_p) / inv_t)
                    : -INFINITY;
                int eff_k = 0;
                float sum_p = 0.f;
                for (int j = 0; j < n_cand; ++j) {
                    float v = s_v[j];
                    if (!isfinite(v) || (j > 0 && v < min_p_val)) break;
                    float p = expf((v - max_v) * inv_t);
                    s_p[j] = p;
                    sum_p += p;
                    eff_k = j + 1;
                }
                float norm_p = sum_p;
                int nuc_k = eff_k;
                if (cfg->top_p > 0.f && cfg->top_p < 1.f && eff_k > 0) {
                    float cut = cfg->top_p * sum_p;
                    float acc = 0.f;
                    for (int j = 0; j < eff_k; ++j) {
                        acc += s_p[j];
                        nuc_k = j + 1;
                        if (acc >= cut) break;
                    }
                    norm_p = acc;
                }

                if (r < rows - 1 && nuc_k > 0 && norm_p > 0.f) {
                    int32_t d_tok = cfg->drafts[r];
                    int d_pos = -1;
                    for (int j = 0; j < nuc_k; ++j) {
                        if (s_i[j] == d_tok) { d_pos = j; break; }
                    }
                    float p_d = (d_pos >= 0) ? (s_p[d_pos] / norm_p) : 0.f;
                    float u1 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2) * 0x9E3779B97F4A7C15ULL);
                    if (u1 < p_d) {
                        // Exact accept!
                        a.out_toks[r] = d_tok;
                        a.out_toks[rows] = r + 1;
                    } else {
                        // Exact reject -> draw bonus from residual P_res(x) = P(x)/(1 - P(d)) for x != d
                        float rem_sum = norm_p;
                        if (d_pos >= 0) {
                            rem_sum = fmaxf(0.f, norm_p - s_p[d_pos]);
                            s_p[d_pos] = 0.f;
                        }
                        int32_t picked = s_i[0];
                        if (rem_sum > 0.f) {
                            float u2 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2 + 1) * 0x9E3779B97F4A7C15ULL);
                            float thresh = u2 * rem_sum;
                            float acc = 0.f;
                            for (int j = 0; j < nuc_k; ++j) {
                                if (s_p[j] <= 0.f) continue;
                                picked = s_i[j];
                                acc += s_p[j];
                                if (acc >= thresh) break;
                            }
                        }
                        a.out_toks[r] = picked;
                        a.out_toks[rows] = r;
                        s_done = 1;
                    }
                } else {
                    // Bonus draw at final slot (all drafts accepted!)
                    int32_t picked = (nuc_k > 0) ? s_i[nuc_k - 1] : 0;
                    if (nuc_k > 0 && norm_p > 0.f) {
                        float u2 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2 + 1) * 0x9E3779B97F4A7C15ULL);
                        float thresh = u2 * norm_p;
                        float acc = 0.f;
                        for (int j = 0; j < nuc_k; ++j) {
                            acc += s_p[j];
                            if (acc >= thresh) { picked = s_i[j]; break; }
                        }
                    }
                    a.out_toks[r] = picked;
                    a.out_toks[rows] = r;
                    s_done = 1;
                }
            }
        }
        __syncthreads();
    }
}

// ======================= Zero-NCCL `TP=4` Shared-Once Host-Mapped Collectives =======================
// Layout across `TP2_RING_SLOTS = 4` slots and `4` ranks (`rank = (int)(uint64_t)a.local_flags` in `0..3`):
//   - `a.remote_inbox_base`: shared `bf16_t [4 slots][4 ranks][slot_stride_elems]`
//   - `a.remote_flags`:      shared `uint64_t [4 slots][4 ranks][16]` (128B cacheline per `(slot, rank)`)
//   - `a.remote_pkt_base`:   shared `Tp2VocabPacket [4 slots][4 ranks][64]`

LF_DEV bf16_t* tp4_inbox_ptr(bf16_t* base, int slot, int r, int stride) {
    return base + ((int64_t)slot * 4 + r) * (int64_t)stride;
}

LF_DEV uint64_t* tp4_flag_ptr(uint64_t* base, int slot, int r) {
    return base + ((int64_t)slot * 4 + r) * 16;
}

LF_DEV Tp2VocabPacket* tp4_pkt_ptr(Tp2VocabPacket* base, int slot, int r) {
    return base + ((int64_t)slot * 4 + r) * 64;
}

template <bool FAST_RELEASE>
LF_DEV void tp4_push_sum_bf16_impl(const Tp2AllReduceArgs& a) {
    lf_pdl_wait();
    int total = a.rows * a.hidden;
    if (total <= 0) { lf_pdl_launch(); return; }

    int rank = (int)(uint64_t)a.local_flags;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    bf16_t* own_buf = tp4_inbox_ptr(a.remote_inbox_base, slot, rank, a.slot_stride_elems);
    uint64_t* own_flag = tp4_flag_ptr(a.remote_flags, slot, rank);

    int tid = (int)threadIdx.x;
    int gtid = (int)blockIdx.x * (int)blockDim.x + tid;
    int gstride = (int)gridDim.x * (int)blockDim.x;
    int n_u4 = total >> 3;
    const uint4* src_u4 = (const uint4*)a.local_in;
    uint4* own_u4 = (uint4*)own_buf;

    const bool use_reg_cache = (gridDim.x == 1)
        && (blockDim.x == 256)
        && (a.residual_in == nullptr)
        && (a.norm_w == nullptr)
        && (a.eps >= 0.f)
        && ((total & 7) == 0)
        && (n_u4 <= 1280);
    uint4 lv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv3 = make_uint4(0u, 0u, 0u, 0u);
    uint4 lv4 = make_uint4(0u, 0u, 0u, 0u);
    if (use_reg_cache) {
        if (tid < n_u4)        { lv0 = src_u4[tid];        tp2_st_wt_u4(own_u4 + tid,        lv0); }
        if (tid + 256 < n_u4)  { lv1 = src_u4[tid + 256];  tp2_st_wt_u4(own_u4 + tid + 256,  lv1); }
        if (tid + 512 < n_u4)  { lv2 = src_u4[tid + 512];  tp2_st_wt_u4(own_u4 + tid + 512,  lv2); }
        if (tid + 768 < n_u4)  { lv3 = src_u4[tid + 768];  tp2_st_wt_u4(own_u4 + tid + 768,  lv3); }
        if (tid + 1024 < n_u4) { lv4 = src_u4[tid + 1024]; tp2_st_wt_u4(own_u4 + tid + 1024, lv4); }
    } else {
        for (int i = gtid; i < n_u4; i += gstride) {
            tp2_st_wt_u4(own_u4 + i, src_u4[i]);
        }
        for (int i = (n_u4 << 3) + gtid; i < total; i += gstride) {
            *(volatile uint16_t*)(own_buf + i) = *(const uint16_t*)(a.local_in + i);
        }
    }

    __syncthreads();
    if (gridDim.x == 1) {
        if constexpr (!FAST_RELEASE) {
            __threadfence_system();
        }
        if (tid == 0) {
            tp2_st_release_sys_u64(own_flag, seq);
        }
    } else {
        __threadfence_system();
        if (tid == 0) {
            uint32_t prev = atomicAdd(&a.state->cta_arrive[slot], 1u);
            if (prev + 1u == gridDim.x) {
                a.state->cta_arrive[slot] = 0u;
                __threadfence_system();
                tp2_st_release_sys_u64(own_flag, seq);
            }
        }
    }

    // 4-lane parallel PCIe flag acquire in Warp 0: all 3 peer flag reads fly concurrently across the root complex!
    if (gridDim.x == 1 || blockIdx.x == 0) {
        if (tid < 4 && tid != rank) {
            const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, tid);
            while (tp2_ld_acquire_sys_u64(fl) < seq) {}
        }
        if (gridDim.x > 1 && tid < 32) {
            __syncwarp();
            if (tid == 0) tp2_st_release_gpu_u64(&a.state->cta_done_seq[slot], seq);
        }
    } else if (tid == 0) {
        while (tp2_ld_acquire_gpu_u64(&a.state->cta_done_seq[slot]) < seq) {}
    }
    __syncthreads();

    int r_a = (rank == 0) ? 1 : 0;
    int r_b = (rank <= 1) ? 2 : 1;
    int r_c = (rank <= 2) ? 3 : 2;
    const uint4* pa_base = (const uint4*)tp4_inbox_ptr(a.remote_inbox_base, slot, r_a, a.slot_stride_elems);
    const uint4* pb_base = (const uint4*)tp4_inbox_ptr(a.remote_inbox_base, slot, r_b, a.slot_stride_elems);
    const uint4* pc_base = (const uint4*)tp4_inbox_ptr(a.remote_inbox_base, slot, r_c, a.slot_stride_elems);

    auto sum4_u4 = [&](int idx, uint4 lv_reg, bool have_reg) -> uint4 {
        uint4 lv = have_reg ? lv_reg : src_u4[idx];
        // Issue ALL 3 peers' coherent PCIe 16B loads simultaneously for 3x read MLP!
        uint4 va = tp2_ld_cv_u4(pa_base + idx);
        uint4 vb = tp2_ld_cv_u4(pb_base + idx);
        uint4 vc = tp2_ld_cv_u4(pc_base + idx);
        uint4 v[4];
        v[rank] = lv;
        v[r_a] = va;
        v[r_b] = vb;
        v[r_c] = vc;
        uint4 ov;
        bf16_t* op = (bf16_t*)&ov;
        const bf16_t* p0 = (const bf16_t*)&v[0];
        const bf16_t* p1 = (const bf16_t*)&v[1];
        const bf16_t* p2 = (const bf16_t*)&v[2];
        const bf16_t* p3 = (const bf16_t*)&v[3];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float s = ((lf_bf(p0[k]) + lf_bf(p1[k])) + lf_bf(p2[k])) + lf_bf(p3[k]);
            op[k] = lf_tobf(s);
        }
        return ov;
    };

    uint4* out_u4 = (uint4*)a.sum_out;
    if (use_reg_cache) {
        if (tid < n_u4)        out_u4[tid]        = sum4_u4(tid,        lv0, true);
        if (tid + 256 < n_u4)  out_u4[tid + 256]  = sum4_u4(tid + 256,  lv1, true);
        if (tid + 512 < n_u4)  out_u4[tid + 512]  = sum4_u4(tid + 512,  lv2, true);
        if (tid + 768 < n_u4)  out_u4[tid + 768]  = sum4_u4(tid + 768,  lv3, true);
        if (tid + 1024 < n_u4) out_u4[tid + 1024] = sum4_u4(tid + 1024, lv4, true);
        lf_pdl_launch();
        return;
    }

    const uint4* res_u4 = (const uint4*)a.residual_in;
    for (int i = gtid; i < n_u4; i += gstride) {
        uint4 ov = sum4_u4(i, make_uint4(0, 0, 0, 0), false);
        if (res_u4 != nullptr) {
            uint4 rv = res_u4[i];
            const bf16_t* rp = (const bf16_t*)&rv;
            bf16_t* op = (bf16_t*)&ov;
#pragma unroll
            for (int k = 0; k < 8; ++k) op[k] = lf_tobf(lf_bf(rp[k]) + lf_bf(op[k]));
        }
        out_u4[i] = ov;
    }
    for (int i = (n_u4 << 3) + gtid; i < total; i += gstride) {
        float acc = 0.f;
        for (int src = 0; src < 4; ++src) {
            if (src == rank) {
                acc += lf_bf(a.local_in[i]);
            } else {
                const uint16_t* p16 = (const uint16_t*)tp4_inbox_ptr(a.remote_inbox_base, slot, src, a.slot_stride_elems);
                uint16_t bits = tp2_ld_cv_u16(p16 + i);
                acc += lf_bf(*(const bf16_t*)&bits);
            }
        }
        if (a.residual_in != nullptr) acc += lf_bf(a.residual_in[i]);
        a.sum_out[i] = lf_tobf(acc);
    }
    lf_pdl_launch();
}

LF_KERNEL(tp4_push_sum_bf16, Tp2AllReduceArgs) { tp4_push_sum_bf16_impl<false>(a); }
LF_KERNEL(tp4_push_sum_bf16_fast, Tp2AllReduceArgs) { tp4_push_sum_bf16_impl<true>(a); }

// 1-warp (`grid = [1, 1, 1], block = [32, 1, 1]`) global Q8P/Q6KP threshold exchange (`1 <= rows <= 4`):
// Exchanges `thr[t] = __uint_as_float((uint32_t)meta[t * 4 + 3])` across all `TP=2` or `TP=4` ranks in 16 bytes
// so tail-vocabulary ranks tighten their rescore threshold to Rank 0's winning logit and skip 99.99% of rescores!
LF_KERNEL(tp2_q8p_sync_thr, Tp2VocabRedArgs) {
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int rows = min(a.rows, 4);
    if (rows <= 0) { lf_pdl_launch(); return; }
    uint64_t* meta = (uint64_t*)a.out_toks;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    uint4* rem_pkt = (uint4*)(a.remote_pkt_base + slot * 64);
    const uint4* loc_pkt = (const uint4*)(a.local_pkt_base + slot * 64);
    uint64_t* rem_flag = a.remote_flags + slot * 16;
    const uint64_t* loc_flag = a.local_flags + slot * 16;

    if (tid == 0) {
        uint32_t t0 = (rows > 0) ? (uint32_t)meta[0 * 4 + 3] : 0u;
        uint32_t t1 = (rows > 1) ? (uint32_t)meta[1 * 4 + 3] : 0u;
        uint32_t t2 = (rows > 2) ? (uint32_t)meta[2 * 4 + 3] : 0u;
        uint32_t t3 = (rows > 3) ? (uint32_t)meta[3 * 4 + 3] : 0u;
        uint4 my = make_uint4(t0, t1, t2, t3);
        tp2_st_wt_u4(rem_pkt, my);
        tp2_release_desc(rem_flag, seq, 1u, 0u, 16u);
        uint64_t f;
        while ((f = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}
        if (f != UINT64_MAX) {
            uint4 pr = tp2_ld_cv_u4(loc_pkt);
            if (rows > 0) meta[0 * 4 + 3] = (uint64_t)__float_as_uint(fmaxf(__uint_as_float(my.x), __uint_as_float(pr.x)));
            if (rows > 1) meta[1 * 4 + 3] = (uint64_t)__float_as_uint(fmaxf(__uint_as_float(my.y), __uint_as_float(pr.y)));
            if (rows > 2) meta[2 * 4 + 3] = (uint64_t)__float_as_uint(fmaxf(__uint_as_float(my.z), __uint_as_float(pr.z)));
            if (rows > 3) meta[3 * 4 + 3] = (uint64_t)__float_as_uint(fmaxf(__uint_as_float(my.w), __uint_as_float(pr.w)));
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(tp4_q8p_sync_thr, Tp2VocabRedArgs) {
    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int rows = min(a.rows, 4);
    if (rows <= 0) { lf_pdl_launch(); return; }
    int rank = (int)(uint64_t)a.local_flags;
    uint64_t* meta = (uint64_t*)a.out_toks;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    uint4 my = make_uint4(0u, 0u, 0u, 0u);
    if (tid == 0) {
        my.x = (rows > 0) ? (uint32_t)meta[0 * 4 + 3] : 0u;
        my.y = (rows > 1) ? (uint32_t)meta[1 * 4 + 3] : 0u;
        my.z = (rows > 2) ? (uint32_t)meta[2 * 4 + 3] : 0u;
        my.w = (rows > 3) ? (uint32_t)meta[3 * 4 + 3] : 0u;
        tp2_st_wt_u4((uint4*)tp4_pkt_ptr(a.remote_pkt_base, slot, rank), my);
        tp2_st_release_sys_u64(tp4_flag_ptr(a.remote_flags, slot, rank), seq);
    }
    __syncwarp();
    if (tid < 4 && tid != rank) {
        const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, tid);
        while (tp2_ld_acquire_sys_u64(fl) < seq) {}
    }
    __syncwarp();
    if (tid == 0) {
        float g0 = __uint_as_float(my.x), g1 = __uint_as_float(my.y);
        float g2 = __uint_as_float(my.z), g3 = __uint_as_float(my.w);
        for (int src = 0; src < 4; ++src) {
            if (src == rank) continue;
            uint4 pr = tp2_ld_cv_u4((const uint4*)tp4_pkt_ptr(a.remote_pkt_base, slot, src));
            g0 = fmaxf(g0, __uint_as_float(pr.x));
            g1 = fmaxf(g1, __uint_as_float(pr.y));
            g2 = fmaxf(g2, __uint_as_float(pr.z));
            g3 = fmaxf(g3, __uint_as_float(pr.w));
        }
        if (rows > 0) meta[0 * 4 + 3] = (uint64_t)__float_as_uint(g0);
        if (rows > 1) meta[1 * 4 + 3] = (uint64_t)__float_as_uint(g1);
        if (rows > 2) meta[2 * 4 + 3] = (uint64_t)__float_as_uint(g2);
        if (rows > 3) meta[3 * 4 + 3] = (uint64_t)__float_as_uint(g3);
    }
    lf_pdl_launch();
}

LF_KERNEL(tp4_dma_sync_flag, Tp2AllReduceArgs) {
    int rank = (int)(uint64_t)a.local_flags;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    __threadfence_system();
    tp2_st_release_sys_u64(tp4_flag_ptr(a.remote_flags, slot, rank), seq);
    for (int src = 0; src < 4; ++src) {
        if (src == rank) continue;
        const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, src);
        while (tp2_ld_acquire_sys_u64(fl) < seq) {}
    }
}

// Sub-stage barrier (`sub = (a.sync_idx >> 16) & 15`, `sidx = a.sync_idx & 0xFFFF`, `block = [32, 1, 1]`)
// for 2-stage Reduce-Scatter + All-Gather `TP=4` Copy-Engine FP8 DMA AllReduce!
LF_KERNEL(tp4_dma_sync_flag_sub, Tp2AllReduceArgs) {
    int tid = (int)threadIdx.x;
    int rank = (int)(uint64_t)a.local_flags;
    int sub = (a.sync_idx >> 16) & 15;
    int sidx = a.sync_idx & 0xFFFF;
    int slot = sidx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)sidx;
    if (tid == 0) {
        __threadfence_system();
        tp2_st_release_sys_u64(tp4_flag_ptr(a.remote_flags, slot, rank) + sub, seq);
    }
    __syncwarp();
    if (tid < 4 && tid != rank) {
        const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, tid) + sub;
        while (tp2_ld_acquire_sys_u64(fl) < seq) {}
    }
}

// Pack `local_in[total]` (`total % 128 == 0`) into 4 contiguous 256B-aligned quarter packets at stride `q_stride = a.slot_stride_elems`:
// quarter `q` (`0..3`) holds `[q_b32 * 32B E4M3 | q_b32 * 2B F16 scales]` (`q_b32 = (total / 32) / 4`).
LF_KERNEL(tp4_dma_pack_fp8_q4, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int n_b32 = total >> 5;
    int q_b32 = n_b32 >> 2;
    int64_t q_stride = (int64_t)a.slot_stride_elems;
    uint8_t* dst_base = (uint8_t*)a.remote_inbox_base;

    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        int q = b32 / q_b32;
        int lb = b32 - q * q_b32;
        int64_t idx = (int64_t)b32 * 32 + lane;
        float v = lf_bf(__ldg(a.local_in + idx));
        float amax = lf_warp_max(fabsf(v));
        uint16_t sc_u16 = __half_as_ushort(__float2half(amax * (1.f / 448.f)));
        float d = __half2float(__ushort_as_half(sc_u16));
        float inv = (d > 0.f) ? (1.f / d) : 0.f;
        uint8_t qb = lf_e4m3_from_f32(v * inv);
        uint8_t* q_raw = dst_base + (int64_t)q * q_stride;
        uint16_t* q_sc = (uint16_t*)(q_raw + (int64_t)q_b32 * 32);
        q_raw[(int64_t)lb * 32 + lane] = qb;
        if (lane == 0) q_sc[lb] = sc_u16;
    }
}

// Stage 1b (Reduce-Scatter sum + repack): sums all 4 ranks' FP8 contributions for owned quarter `rank` (`q_b32` blocks),
// repacks the reduced quarter into `a.norm_out` (`q_stride` bytes for Stage-2 All-Gather), and writes matching BF16
// into `a.sum_out[rank * (total / 4) .. (rank + 1) * (total / 4)]` so all 4 ranks stay 100% bit-identical!
LF_KERNEL(tp4_dma_rs_sum_repack_fp8, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int rank = (int)(uint64_t)a.local_flags;
    int64_t q_stride = (int64_t)a.slot_stride_elems;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int q_b32 = (total >> 5) >> 2;
    int64_t q_elem_off = (int64_t)rank * (int64_t)q_b32 * 32;

    const uint8_t* own_raw = (const uint8_t*)a.remote_inbox_base;
    const uint8_t* peer_base = (const uint8_t*)a.local_inbox_base;
    uint8_t* red_raw = (uint8_t*)a.norm_out;
    uint16_t* red_sc = (uint16_t*)(red_raw + (int64_t)q_b32 * 32);

    for (int lb = gwid; lb < q_b32; lb += gwstride) {
        int64_t l_idx = (int64_t)lb * 32 + lane;
        float vals[4];
        int pi = 0;
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            const uint8_t* raw = (src == rank) ? own_raw : (peer_base + (int64_t)pi * q_stride);
            if (src != rank) pi++;
            const uint16_t* sc_ptr = (const uint16_t*)(raw + (int64_t)q_b32 * 32);
            uint16_t sc_u16 = (lane == 0) ? __ldg(sc_ptr + lb) : 0u;
            sc_u16 = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sc_u16, 0);
            float d = __half2float(__ushort_as_half(sc_u16));
            vals[src] = lf_e4m3_to_f32(__ldg(raw + l_idx)) * d;
        }
        float sum = ((vals[0] + vals[1]) + vals[2]) + vals[3];
        if (a.residual_in != nullptr) sum += lf_bf(__ldg(a.residual_in + q_elem_off + l_idx));

        float amax = lf_warp_max(fabsf(sum));
        uint16_t sc_out = __half_as_ushort(__float2half(amax * (1.f / 448.f)));
        float d_out = __half2float(__ushort_as_half(sc_out));
        float inv_out = (d_out > 0.f) ? (1.f / d_out) : 0.f;
        uint8_t q_out = lf_e4m3_from_f32(sum * inv_out);
        red_raw[l_idx] = q_out;
        if (lane == 0) red_sc[lb] = sc_out;
        a.sum_out[q_elem_off + l_idx] = lf_tobf(lf_e4m3_to_f32(q_out) * d_out);
    }
}

// Stage 2b (All-Gather unpack): unpacks the 3 peer reduced quarters from `a.local_inbox_base` (`3 * q_stride` bytes)
// into `a.sum_out[q * (total / 4) .. (q + 1) * (total / 4)]` for `q != rank`!
LF_KERNEL(tp4_dma_ag_unpack_fp8, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int rank = (int)(uint64_t)a.local_flags;
    int64_t q_stride = (int64_t)a.slot_stride_elems;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int q_b32 = (total >> 5) >> 2;
    int total_peer_blks = 3 * q_b32;
    const uint8_t* peer_base = (const uint8_t*)a.local_inbox_base;

    for (int pb = gwid; pb < total_peer_blks; pb += gwstride) {
        int pi = pb / q_b32; // 0..2
        int lb = pb - pi * q_b32;
        int q = (pi < rank) ? pi : (pi + 1);
        const uint8_t* raw = peer_base + (int64_t)pi * q_stride;
        const uint16_t* sc_ptr = (const uint16_t*)(raw + (int64_t)q_b32 * 32);
        uint16_t sc_u16 = (lane == 0) ? __ldg(sc_ptr + lb) : 0u;
        sc_u16 = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sc_u16, 0);
        float d = __half2float(__ushort_as_half(sc_u16));
        int64_t l_idx = (int64_t)lb * 32 + lane;
        float v = lf_e4m3_to_f32(__ldg(raw + l_idx)) * d;
        a.sum_out[((int64_t)q * q_b32 + lb) * 32 + lane] = lf_tobf(v);
    }
}

// `a.remote_inbox_base` = local `dma_tx` (packed FP8 of `rank`),
// `a.local_inbox_base`  = local `dma_rx` (3 contiguous peer packed FP8 blocks at byte stride `a.slot_stride_elems`).
LF_KERNEL(tp4_dma_unpack_sum_fp8, Tp2AllReduceArgs) {
    int total = a.rows * a.hidden;
    if (total <= 0) return;
    int rank = (int)(uint64_t)a.local_flags;
    int stage_stride = a.slot_stride_elems;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int gwid = (int)blockIdx.x * 8 + wid;
    int gwstride = (int)gridDim.x * 8;
    int n_b32 = total >> 5;

    const uint8_t* own_raw = (const uint8_t*)a.remote_inbox_base;
    const uint8_t* peer_base = (const uint8_t*)a.local_inbox_base;

    for (int b32 = gwid; b32 < n_b32; b32 += gwstride) {
        int64_t idx = (int64_t)b32 * 32 + lane;
        float vals[4];
        int pi = 0;
#pragma unroll
        for (int src = 0; src < 4; ++src) {
            const uint8_t* raw = (src == rank) ? own_raw : (peer_base + (int64_t)pi * stage_stride);
            if (src != rank) pi++;
            const uint16_t* sc_ptr = (const uint16_t*)(raw + (int64_t)n_b32 * 32);
            uint16_t sc_u16 = (lane == 0) ? __ldg(sc_ptr + b32) : 0u;
            sc_u16 = (uint16_t)__shfl_sync(0xffffffffu, (uint32_t)sc_u16, 0);
            float d = __half2float(__ushort_as_half(sc_u16));
            vals[src] = lf_e4m3_to_f32(__ldg(raw + idx)) * d;
        }
        float sum = ((vals[0] + vals[1]) + vals[2]) + vals[3];
        if (a.residual_in != nullptr) sum += lf_bf(__ldg(a.residual_in + idx));
        a.sum_out[idx] = lf_tobf(sum);
    }
}

LF_KERNEL(tp4_vocab_argmax_reduce, Tp2VocabRedArgs) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ Tp2VocabPacket my_pkts[64];

    int rank = (int)(uint64_t)a.local_flags;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;

    Tp2VocabPacket* own_pkt = tp4_pkt_ptr(a.remote_pkt_base, slot, rank);
    uint64_t* own_flag = tp4_flag_ptr(a.remote_flags, slot, rank);
    int rows = min(a.rows, 64);

    for (int r = 0; r < rows; ++r) {
        const float* lrow = a.local_logits + (int64_t)r * a.local_vocab;
        float best_v = -INFINITY;
        int32_t best_i = a.vocab_offset;
        if (a._pad == 2 && a.draft_toks != nullptr) {
            const int32_t* idx_row = a.draft_toks + (int64_t)r * a.local_vocab;
            for (int c = tid; c < a.local_vocab; c += 256) {
                int glob_id = a.vocab_offset + idx_row[c];
                float v = lrow[c];
                if (v > best_v || (v == best_v && glob_id < best_i)) {
                    best_v = v;
                    best_i = glob_id;
                }
            }
        } else {
            for (int c = tid; c < a.local_vocab; c += 256) {
                int glob_id = a.vocab_offset + c;
                if (a.unpadded_vocab > 0 && glob_id >= a.unpadded_vocab) continue;
                float v = lrow[c];
                if (v > best_v || (v == best_v && glob_id < best_i)) {
                    best_v = v;
                    best_i = glob_id;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_val[wid] = best_v;
            s_idx[wid] = best_i;
        }
        __syncthreads();
        if (wid == 0) {
            float bv = (lane < 8) ? s_val[lane] : -INFINITY;
            int32_t bi = (lane < 8) ? s_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                float dv = -INFINITY;
                if (a._pad != 2 && a.draft_toks != nullptr) {
                    int dt = a.draft_toks[r];
                    if (dt >= a.vocab_offset && dt < a.vocab_offset + a.local_vocab) {
                        dv = lrow[dt - a.vocab_offset];
                    }
                }
                Tp2VocabPacket p;
                p.max_val = bv;
                p.best_tok = bi;
                p.draft_val = dv;
                p._pad = 0;
                my_pkts[r] = p;
                tp2_st_wt_u4(((uint4*)own_pkt) + r, *(const uint4*)&p);
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        tp2_st_release_sys_u64(own_flag, seq);
        for (int src = 0; src < 4; ++src) {
            if (src == rank) continue;
            const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, src);
            while (tp2_ld_acquire_sys_u64(fl) < seq) {}
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int r = 0; r < rows; ++r) {
            float best_v = -INFINITY;
            int32_t best_i = 0x7fffffff;
            float dv = -INFINITY;
            for (int src = 0; src < 4; ++src) {
                Tp2VocabPacket pp;
                if (src == rank) {
                    pp = my_pkts[r];
                } else {
                    const Tp2VocabPacket* sp = tp4_pkt_ptr(a.remote_pkt_base, slot, src);
                    uint4 pu4 = tp2_ld_cv_u4(((const uint4*)sp) + r);
                    pp = *(const Tp2VocabPacket*)&pu4;
                }
                if (pp.max_val > best_v || (pp.max_val == best_v && pp.best_tok < best_i)) {
                    best_v = pp.max_val;
                    best_i = pp.best_tok;
                }
                dv = fmaxf(dv, pp.draft_val);
            }
            if (a._pad != 2 && a.draft_toks != nullptr && a.spec_margin > 0.f && (a._pad == 0 || r + 1 < rows)) {
                int dt = a.draft_toks[r];
                if (dt >= 0 && (a.unpadded_vocab <= 0 || dt < a.unpadded_vocab) && isfinite(dv)) {
                    if (best_v - dv <= a.spec_margin) {
                        best_i = dt;
                    }
                }
            }
            if (best_i < 0 || (a.unpadded_vocab > 0 && best_i >= a.unpadded_vocab)) best_i = 0;
            a.out_toks[r] = best_i;
        }
    }
}

LF_KERNEL(tp4_sample_reduce, Tp2VocabRedArgs) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float s_p[256];

    int rank = (int)(uint64_t)a.local_flags;
    int tid = (int)threadIdx.x;
    const float* in_v = a.local_logits;
    const int32_t* in_i = ((const int32_t*)a.local_logits) + 256;
    s_v[tid] = in_v[tid];
    s_i[tid] = in_i[tid];
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float va = s_v[tid], vb = s_v[ixj];
                int32_t ia = s_i[tid], ib = s_i[ixj];
                bool a_better = tp2_cand_better(va, ia, vb, ib);
                if (desc ? !a_better : a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    Tp2VocabPacket* own_pkt = tp4_pkt_ptr(a.remote_pkt_base, slot, rank);
    uint64_t* own_flag = tp4_flag_ptr(a.remote_flags, slot, rank);

    float my_top_v = (tid < 64) ? s_v[tid] : -INFINITY;
    int32_t my_top_i = (tid < 64) ? s_i[tid] : 0x7fffffff;
    if (tid < 64) {
        Tp2VocabPacket p;
        p.max_val = my_top_v;
        p.best_tok = my_top_i;
        p.draft_val = 0.f;
        p._pad = 0;
        tp2_st_wt_u4(((uint4*)own_pkt) + tid, *(const uint4*)&p);
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
        tp2_st_release_sys_u64(own_flag, seq);
        for (int src = 0; src < 4; ++src) {
            if (src == rank) continue;
            const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, src);
            while (tp2_ld_acquire_sys_u64(fl) < seq) {}
        }
    }
    __syncthreads();

    int src_rank = tid >> 6; // 0..3
    int sub = tid & 63;
    if (src_rank == rank) {
        float lv = __shfl_sync(0xffffffffu, my_top_v, tid & 31);
        int32_t li = __shfl_sync(0xffffffffu, my_top_i, tid & 31);
        const Tp2VocabPacket* sp = tp4_pkt_ptr(a.remote_pkt_base, slot, src_rank);
        uint4 pu4 = tp2_ld_cv_u4(((const uint4*)sp) + sub);
        Tp2VocabPacket pp = *(const Tp2VocabPacket*)&pu4;
        (void)lv; (void)li;
        s_v[tid] = pp.max_val;
        s_i[tid] = pp.best_tok;
    } else {
        const Tp2VocabPacket* sp = tp4_pkt_ptr(a.remote_pkt_base, slot, src_rank);
        uint4 pu4 = tp2_ld_cv_u4(((const uint4*)sp) + sub);
        Tp2VocabPacket pp = *(const Tp2VocabPacket*)&pu4;
        s_v[tid] = pp.max_val;
        s_i[tid] = pp.best_tok;
    }
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid) {
                bool desc = ((tid & k) == 0);
                float va = s_v[tid], vb = s_v[ixj];
                int32_t ia = s_i[tid], ib = s_i[ixj];
                bool a_better = tp2_cand_better(va, ia, vb, ib);
                if (desc ? !a_better : a_better) {
                    s_v[tid] = vb; s_i[tid] = ib;
                    s_v[ixj] = va; s_i[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const Tp2SampleCfg* cfg = (const Tp2SampleCfg*)a.draft_toks;
        int n_cand = 256;
        if (cfg->top_k > 0 && cfg->top_k < n_cand) n_cand = cfg->top_k;
        float max_v = s_v[0];
        if (!isfinite(max_v)) {
            a.out_toks[0] = 0;
            return;
        }
        float inv_t = cfg->inv_temp;
        float min_p_val = (cfg->min_p > 0.f && cfg->min_p < 1.f)
            ? (max_v + logf(cfg->min_p) / inv_t)
            : -INFINITY;

        int eff_k = 0;
        float sum_p = 0.f;
        for (int j = 0; j < n_cand; ++j) {
            float v = s_v[j];
            if (!isfinite(v) || (j > 0 && v < min_p_val)) break;
            float p = expf((v - max_v) * inv_t);
            s_p[j] = p;
            sum_p += p;
            eff_k = j + 1;
        }
        if (eff_k == 0 || sum_p <= 0.f) {
            a.out_toks[0] = s_i[0];
            return;
        }

        float norm_p = sum_p;
        int nuc_k = eff_k;
        if (cfg->top_p > 0.f && cfg->top_p < 1.f) {
            float cut = cfg->top_p * sum_p;
            float acc = 0.f;
            for (int j = 0; j < eff_k; ++j) {
                acc += s_p[j];
                nuc_k = j + 1;
                if (acc >= cut) break;
            }
            norm_p = acc;
        }

        float u = tp2_splitmix_u01(cfg->rng);
        float thresh = u * norm_p;
        float acc = 0.f;
        int32_t picked = s_i[nuc_k - 1];
        for (int j = 0; j < nuc_k; ++j) {
            acc += s_p[j];
            if (acc >= thresh) {
                picked = s_i[j];
                break;
            }
        }
        a.out_toks[0] = picked;
    }
}

// `a.remote_pkt_base` = shared `bf16_t*` `inboxes` base (`[4 slots][4 ranks][slot_stride_elems]`),
// `a._pad`            = `slot_stride_elems` (`>= rows * 64 * 4` bf16s = `rows * 64` `uint2`s!).
LF_KERNEL(tp4_sample_verify_reduce, Tp2VocabRedArgs) {
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    __shared__ float my_v[4][64];
    __shared__ int32_t my_i[4][64];
    __shared__ float s_p[256];
    __shared__ int32_t s_done;

    int rank = (int)(uint64_t)a.local_flags;
    int tid = (int)threadIdx.x;
    int rows = min(a.rows, 4);
    if (rows <= 0) return;

    int slot = a.sync_idx & (TP2_RING_SLOTS - 1);
    int stride_bf16 = a._pad;
    uint64_t seq = a.state->step_gen * (uint64_t)a.syncs_per_step + (uint64_t)a.sync_idx;
    bf16_t* inbox_base = (bf16_t*)a.remote_pkt_base;
    uint2* own_u2 = (uint2*)tp4_inbox_ptr(inbox_base, slot, rank, stride_bf16);
    uint64_t* own_flag = tp4_flag_ptr(a.remote_flags, slot, rank);

    for (int r = 0; r < rows; ++r) {
        const float* in_v = a.local_logits + (int64_t)r * 512;
        const int32_t* in_i = ((const int32_t*)a.local_logits) + (int64_t)r * 512 + 256;
        s_v[tid] = in_v[tid];
        s_i[tid] = in_i[tid];
        __syncthreads();

        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool desc = ((tid & k) == 0);
                    float va = s_v[tid], vb = s_v[ixj];
                    int32_t ia = s_i[tid], ib = s_i[ixj];
                    bool a_better = tp2_cand_better(va, ia, vb, ib);
                    if (desc ? !a_better : a_better) {
                        s_v[tid] = vb; s_i[tid] = ib;
                        s_v[ixj] = va; s_i[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid < 64) {
            my_v[r][tid] = s_v[tid];
            my_i[r][tid] = s_i[tid];
            uint32_t px = __float_as_uint(s_v[tid]);
            uint32_t py = (uint32_t)s_i[tid];
            asm volatile("st.global.wt.v2.u32 [%0], {%1, %2};"
                         :: "l"(own_u2 + r * 64 + tid), "r"(px), "r"(py) : "memory");
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        tp2_st_release_sys_u64(own_flag, seq);
        for (int src = 0; src < 4; ++src) {
            if (src == rank) continue;
            const uint64_t* fl = tp4_flag_ptr(a.remote_flags, slot, src);
            while (tp2_ld_acquire_sys_u64(fl) < seq) {}
        }
        s_done = 0;
        a.out_toks[rows] = 0;
    }
    __syncthreads();

    int src_rank = tid >> 6;
    int sub = tid & 63;
    for (int r = 0; r < rows; ++r) {
        if (s_done != 0) break;

        if (src_rank == rank) {
            s_v[tid] = my_v[r][sub];
            s_i[tid] = my_i[r][sub];
        } else {
            const uint2* peer_u2 = (const uint2*)tp4_inbox_ptr(inbox_base, slot, src_rank, stride_bf16);
            uint2 p = tp2_ld_cv_u2(peer_u2 + r * 64 + sub);
            s_v[tid] = __uint_as_float(p.x);
            s_i[tid] = (int32_t)p.y;
        }
        __syncthreads();

        for (int k = 2; k <= 256; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                int ixj = tid ^ j;
                if (ixj > tid) {
                    bool desc = ((tid & k) == 0);
                    float va = s_v[tid], vb = s_v[ixj];
                    int32_t ia = s_i[tid], ib = s_i[ixj];
                    bool a_better = tp2_cand_better(va, ia, vb, ib);
                    if (desc ? !a_better : a_better) {
                        s_v[tid] = vb; s_i[tid] = ib;
                        s_v[ixj] = va; s_i[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }

        if (tid == 0) {
            const Tp2SampleVerifyCfg* cfg = (const Tp2SampleVerifyCfg*)a.draft_toks;
            int n_cand = 256;
            if (cfg->top_k > 0 && cfg->top_k < n_cand) n_cand = cfg->top_k;

            float max_v = s_v[0];
            if (!isfinite(max_v)) {
                a.out_toks[r] = 0;
                a.out_toks[rows] = r;
                s_done = 1;
            } else {
                float inv_t = cfg->inv_temp;
                float min_p_val = (cfg->min_p > 0.f && cfg->min_p < 1.f)
                    ? (max_v + logf(cfg->min_p) / inv_t)
                    : -INFINITY;
                int eff_k = 0;
                float sum_p = 0.f;
                for (int j = 0; j < n_cand; ++j) {
                    float v = s_v[j];
                    if (!isfinite(v) || (j > 0 && v < min_p_val)) break;
                    float p = expf((v - max_v) * inv_t);
                    s_p[j] = p;
                    sum_p += p;
                    eff_k = j + 1;
                }
                float norm_p = sum_p;
                int nuc_k = eff_k;
                if (cfg->top_p > 0.f && cfg->top_p < 1.f && eff_k > 0) {
                    float cut = cfg->top_p * sum_p;
                    float acc = 0.f;
                    for (int j = 0; j < eff_k; ++j) {
                        acc += s_p[j];
                        nuc_k = j + 1;
                        if (acc >= cut) break;
                    }
                    norm_p = acc;
                }

                if (r < rows - 1 && nuc_k > 0 && norm_p > 0.f) {
                    int32_t d_tok = cfg->drafts[r];
                    int d_pos = -1;
                    for (int j = 0; j < nuc_k; ++j) {
                        if (s_i[j] == d_tok) { d_pos = j; break; }
                    }
                    float p_d = (d_pos >= 0) ? (s_p[d_pos] / norm_p) : 0.f;
                    float u1 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2) * 0x9E3779B97F4A7C15ULL);
                    if (u1 < p_d) {
                        a.out_toks[r] = d_tok;
                        a.out_toks[rows] = r + 1;
                    } else {
                        float rem_sum = norm_p;
                        if (d_pos >= 0) {
                            rem_sum = fmaxf(0.f, norm_p - s_p[d_pos]);
                            s_p[d_pos] = 0.f;
                        }
                        int32_t picked = s_i[0];
                        if (rem_sum > 0.f) {
                            float u2 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2 + 1) * 0x9E3779B97F4A7C15ULL);
                            float thresh = u2 * rem_sum;
                            float acc = 0.f;
                            for (int j = 0; j < nuc_k; ++j) {
                                if (s_p[j] <= 0.f) continue;
                                picked = s_i[j];
                                acc += s_p[j];
                                if (acc >= thresh) break;
                            }
                        }
                        a.out_toks[r] = picked;
                        a.out_toks[rows] = r;
                        s_done = 1;
                    }
                } else {
                    int32_t picked = (nuc_k > 0) ? s_i[nuc_k - 1] : 0;
                    if (nuc_k > 0 && norm_p > 0.f) {
                        float u2 = tp2_splitmix_u01(cfg->rng + (uint64_t)(r * 2 + 1) * 0x9E3779B97F4A7C15ULL);
                        float thresh = u2 * norm_p;
                        float acc = 0.f;
                        for (int j = 0; j < nuc_k; ++j) {
                            acc += s_p[j];
                            if (acc >= thresh) { picked = s_i[j]; break; }
                        }
                    }
                    a.out_toks[r] = picked;
                    a.out_toks[rows] = r;
                    s_done = 1;
                }
            }
        }
        __syncthreads();
    }
}

// ======================= Pipeline-Parallel (`PP × TP`) Stage Handoff & Distributed PLE =======================
// 2-slot lock-free GPU-to-GPU ring buffer over write-combined host-mapped pinned DRAM (`HostMappedPush`):
// - Decode (`M <= 8`): single-kernel `pp_push_f32` / `pp_pull_f32` (100% CUDA-Graph capturable, zero CPU syncs, ~4 us/hop!)
// - Micro-batch pipelined prefill (`M > 8`): `pp_dma_wait_free` -> `cuMemcpyDtoHAsync_v2` -> `pp_dma_signal_ready` on producer,
//   `pp_dma_wait_ready` -> `cuMemcpyHtoDAsync_v2` -> `pp_dma_signal_free` on consumer (2 micro-batches in flight!).
struct PpTransferArgs {
    uint64_t* state_seq;      // device-local monotonic `uint64_t` sequence counter (starts at 0; incremented on each transfer)
    const float* src;         // producer device buffer `[elems]` (unused on pull/signal/wait)
    float* dst;               // consumer device buffer `[elems]` (unused on push/signal/wait)
    float* ring_base;         // host-mapped WC buffer `[2, slot_stride_elems]`
    uint64_t* ready_flags;    // host-mapped `[2 * 16]` (128B cacheline per slot)
    uint64_t* free_flags;     // host-mapped `[2 * 16]` (128B cacheline per slot)
    int32_t elems;
    int32_t slot_stride_elems;
    int32_t fixed_slot;       // `-1` = use `(seq - 1) & 1` (graphed decode), `0 | 1` = explicit slot (DMA prefill)
    int32_t _pad;
};

// Graphed single-CTA FP32 push (`grid = [1, 1, 1], block = [256, 1, 1]`) for decode (`M <= 8`, 40..320 KiB).
extern "C" __global__ __launch_bounds__(256, 1) void pp_push_f32(const __grid_constant__ PpTransferArgs a) {
    __shared__ uint64_t s_seq;
    int tid = (int)threadIdx.x;
    if (tid == 0) {
        uint64_t seq = (*a.state_seq) + 1ULL;
        *a.state_seq = seq;
        s_seq = seq;
        if (seq > 2ULL) {
            int slot = (int)((seq - 1ULL) & 1ULL);
            uint64_t need = seq - 2ULL;
            while (tp2_ld_acquire_sys_u64(a.free_flags + slot * 16) < need) {}
        }
    }
    __syncthreads();
    uint64_t seq = s_seq;
    int slot = (int)((seq - 1ULL) & 1ULL);
    float* ring_dst = a.ring_base + (int64_t)slot * a.slot_stride_elems;
    int n4 = a.elems >> 2;
    const float4* src4 = (const float4*)a.src;
    uint4* dst4 = (uint4*)ring_dst;
    for (int i = tid; i < n4; i += 256) {
        float4 v = __ldg(src4 + i);
        tp2_st_wt_u4(dst4 + i, *(const uint4*)&v);
    }
    for (int i = (n4 << 2) + tid; i < a.elems; i += 256) {
        *(volatile float*)(ring_dst + i) = a.src[i];
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        tp2_st_release_sys_u64(a.ready_flags + slot * 16, seq);
    }
}

// Graphed single-CTA FP32 pull (`grid = [1, 1, 1], block = [256, 1, 1]`) for decode (`M <= 8`).
extern "C" __global__ __launch_bounds__(256, 1) void pp_pull_f32(const __grid_constant__ PpTransferArgs a) {
    __shared__ uint64_t s_seq;
    int tid = (int)threadIdx.x;
    if (tid == 0) {
        uint64_t seq = (*a.state_seq) + 1ULL;
        *a.state_seq = seq;
        s_seq = seq;
        int slot = (int)((seq - 1ULL) & 1ULL);
        while (tp2_ld_acquire_sys_u64(a.ready_flags + slot * 16) < seq) {}
    }
    __syncthreads();
    uint64_t seq = s_seq;
    int slot = (int)((seq - 1ULL) & 1ULL);
    const float* ring_src = a.ring_base + (int64_t)slot * a.slot_stride_elems;
    int n4 = a.elems >> 2;
    const float4* src4 = (const float4*)ring_src;
    float4* dst4 = (float4*)a.dst;
    for (int i = tid; i < n4; i += 256) {
        uint4 v = tp2_ld_cv_u4((const uint4*)(src4 + i));
        dst4[i] = *(const float4*)&v;
    }
    for (int i = (n4 << 2) + tid; i < a.elems; i += 256) {
        a.dst[i] = *(const volatile float*)(ring_src + i);
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        tp2_st_release_sys_u64(a.free_flags + slot * 16, seq);
    }
}

// 1-thread Copy-Engine DMA pipeline sync helpers (zero SM occupancy during bulk PCIe memcpy!).
extern "C" __global__ __launch_bounds__(32, 1) void pp_dma_wait_free(const __grid_constant__ PpTransferArgs a) {
    if (threadIdx.x != 0) return;
    uint64_t seq = (*a.state_seq) + 1ULL;
    *a.state_seq = seq;
    if (seq > 2ULL) {
        int slot = (a.fixed_slot >= 0) ? (a.fixed_slot & 1) : (int)((seq - 1ULL) & 1ULL);
        uint64_t need = seq - 2ULL;
        while (tp2_ld_acquire_sys_u64(a.free_flags + slot * 16) < need) {}
    }
}

extern "C" __global__ __launch_bounds__(32, 1) void pp_dma_signal_ready(const __grid_constant__ PpTransferArgs a) {
    if (threadIdx.x != 0) return;
    uint64_t seq = *a.state_seq;
    int slot = (a.fixed_slot >= 0) ? (a.fixed_slot & 1) : (int)((seq - 1ULL) & 1ULL);
    __threadfence_system();
    tp2_st_release_sys_u64(a.ready_flags + slot * 16, seq);
}

extern "C" __global__ __launch_bounds__(32, 1) void pp_dma_wait_ready(const __grid_constant__ PpTransferArgs a) {
    if (threadIdx.x != 0) return;
    uint64_t seq = (*a.state_seq) + 1ULL;
    *a.state_seq = seq;
    int slot = (a.fixed_slot >= 0) ? (a.fixed_slot & 1) : (int)((seq - 1ULL) & 1ULL);
    while (tp2_ld_acquire_sys_u64(a.ready_flags + slot * 16) < seq) {}
}

extern "C" __global__ __launch_bounds__(32, 1) void pp_dma_signal_free(const __grid_constant__ PpTransferArgs a) {
    if (threadIdx.x != 0) return;
    uint64_t seq = *a.state_seq;
    int slot = (a.fixed_slot >= 0) ? (a.fixed_slot & 1) : (int)((seq - 1ULL) & 1ULL);
    __threadfence_system();
    tp2_st_release_sys_u64(a.free_flags + slot * 16, seq);
}

// Distributed all-GPU `VramSharded` PLE scatter/gather across `W = PP * TP` GPUs (e.g., 8x RTX 3090 -> 6.33 GiB/card!):
struct PpPleGatherArgs {
    uint64_t* state_seq;      // per-GPU monotonic counter (starts at 0)
    const bf16_t* local_bf16; // `[m, local_dim]` gathered by `q4_ple_gather_vram`
    bf16_t* shared_bf16;      // host-mapped WC `[2, max_m * full_dim]` (2-slot ring)
    bf16_t* dst_bf16;         // Stage 0 device `[m, full_dim]`
    uint64_t* ready_flags;    // host-mapped `[2, 16 * 16]` (slot * 256 + rank * 16)
    uint64_t* free_flags;     // host-mapped `[2, 16]` (Stage 0 signals when consumer finished slot)
    int32_t m;
    int32_t local_dim;
    int32_t full_dim;
    int32_t col_offset;
    int32_t rank_id;
    int32_t world_size;
    int32_t slot_stride_elems;
    int32_t stage0_tp_size;   // number of Stage-0 consumers (1 or 2) that read `shared_bf16`
};

extern "C" __global__ __launch_bounds__(256, 1) void pp_ple_scatter_bf16(const __grid_constant__ PpPleGatherArgs a) {
    __shared__ uint64_t s_seq;
    int tid = (int)threadIdx.x;
    if (tid == 0) {
        uint64_t seq = (*a.state_seq) + 1ULL;
        *a.state_seq = seq;
        s_seq = seq;
        if (seq > 2ULL) {
            int slot = (int)((seq - 1ULL) & 1ULL);
            uint64_t need = seq - 2ULL;
            int n_cons = (a.stage0_tp_size > 1) ? a.stage0_tp_size : 1;
            for (int c = 0; c < n_cons; ++c) {
                while (tp2_ld_acquire_sys_u64(a.free_flags + (slot * 2 + c) * 16) < need) {}
            }
        }
    }
    __syncthreads();
    uint64_t seq = s_seq;
    int slot = (int)((seq - 1ULL) & 1ULL);
    bf16_t* shared_slot = a.shared_bf16 + (int64_t)slot * a.slot_stride_elems;
    int ld4 = a.local_dim >> 2;
    int fd4 = a.full_dim >> 2;
    int co4 = a.col_offset >> 2;
    int total4 = a.m * ld4;
    for (int idx = tid; idx < total4; idx += 256) {
        int mi = idx / ld4;
        int c4 = idx - mi * ld4;
        uint2 v = __ldg(((const uint2*)a.local_bf16) + idx);
        uint2* dst2 = ((uint2*)shared_slot) + (int64_t)mi * fd4 + co4 + c4;
        asm volatile("st.global.wt.v2.u32 [%0], {%1,%2};\n" :: "l"(dst2), "r"(v.x), "r"(v.y) : "memory");
    }
    __syncthreads();
    __threadfence_system();
    if (tid == 0) {
        tp2_st_release_sys_u64(a.ready_flags + (slot * 16 + a.rank_id) * 16, seq);
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void pp_ple_pull_bf16(const __grid_constant__ PpPleGatherArgs a) {
    __shared__ uint64_t s_seq;
    int tid = (int)threadIdx.x;
    if (tid == 0) {
        uint64_t seq = (*a.state_seq) + 1ULL;
        *a.state_seq = seq;
        s_seq = seq;
        int slot = (int)((seq - 1ULL) & 1ULL);
        for (int r = 0; r < a.world_size; ++r) {
            while (tp2_ld_acquire_sys_u64(a.ready_flags + (slot * 16 + r) * 16) < seq) {}
        }
    }
    __syncthreads();
    uint64_t seq = s_seq;
    int slot = (int)((seq - 1ULL) & 1ULL);
    const bf16_t* shared_slot = a.shared_bf16 + (int64_t)slot * a.slot_stride_elems;
    int total8 = (a.m * a.full_dim) >> 3;
    const uint4* src8 = (const uint4*)shared_slot;
    uint4* dst8 = (uint4*)a.dst_bf16;
    for (int i = tid; i < total8; i += 256) {
        dst8[i] = tp2_ld_cv_u4(src8 + i);
    }
    for (int i = (total8 << 3) + tid; i < a.m * a.full_dim; i += 256) {
        a.dst_bf16[i] = *(const volatile bf16_t*)(shared_slot + i);
    }
    __syncthreads();
    __threadfence_system();
    int cons_id = (a.stage0_tp_size > 1) ? (a.rank_id % a.stage0_tp_size) : 0;
    if (tid == 0 && cons_id < 2) {
        tp2_st_release_sys_u64(a.free_flags + (slot * 2 + cons_id) * 16, seq);
    }
}
