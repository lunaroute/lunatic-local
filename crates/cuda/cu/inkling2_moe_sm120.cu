// Inkling 2 router + SM120 block-scaled MMA NVFP4 (`OMMA.SF.16864`) & MXFP8 (`QMMA.SF.16832`) MoE.
#include "inkling2_common.cuh"

// Quantize one 16-value block using `fouroversix_mae` (`routed_quant.cuh`), with row-hoisted encoder/decoder/outer.
LF_DEV void ink2_e2m1x2_enc_dec(float v0, float v1, uint8_t& byte_out, float& r0, float& r1) {
#if LF_ARCH >= 1000
    if (!isnan(v0) && !isnan(v1)) {
        unsigned short b16;
        uint32_t f16x2;
        asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %2, %3;\n\tcvt.u16.u8 %0, b;\n\tcvt.rn.f16x2.e2m1x2 %1, b;\n\t}"
            : "=h"(b16), "=r"(f16x2) : "f"(v1), "f"(v0));
        byte_out = (uint8_t)(b16 & 0xFFu);
        r0 = __half2float(__ushort_as_half((unsigned short)(f16x2 & 0xFFFFu)));
        r1 = __half2float(__ushort_as_half((unsigned short)(f16x2 >> 16)));
        return;
    }
#endif
    uint8_t c0 = lf_e2m1_from_f32(v0) & 0xFu;
    uint8_t c1 = lf_e2m1_from_f32(v1) & 0xFu;
    byte_out = c0 | (uint8_t)(c1 << 4);
    r0 = lf_e2m1_to_f32(c0);
    r1 = lf_e2m1_to_f32(c1);
}

LF_DEV void ink2_quant_nvfp4_blk16_hoisted(
    const float (&v)[16],
    float row_amax,
    float encoder,
    float decoder,
    float outer,
    uint64_t& packed64,
    uint8_t& scale_out
) {
    if (row_amax <= 0.f) {
        packed64 = 0ull;
        scale_out = 0;
        return;
    }
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));

    uint8_t b6, b4;
    lf_e4m3x2_from_f32(
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 1.f / 6.f)), 448.f),
        fminf(__fmul_rn(bmax, __fmul_rn(encoder, 0.25f)), 448.f),
        b6,
        b4
    );
    float s6 = lf_e4m3_to_f32(b6);
    float s4 = lf_e4m3_to_f32(b4);
    float sd6 = __fmul_rn(s6, decoder);
    float sd4 = __fmul_rn(s4, decoder);
    float inv6 = (sd6 > 0.f) ? fminf(__fdiv_rn(1.f, sd6), FLT_MAX) : 0.f;
    float inv4 = (sd4 > 0.f) ? fminf(__fdiv_rn(1.f, sd4), FLT_MAX) : 0.f;
    float so6 = __fmul_rn(s6, outer);
    float so4 = __fmul_rn(s4, outer);

    uint64_t p6 = 0ull, p4 = 0ull;
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        float x0 = v[2 * pair], x1 = v[2 * pair + 1];
        uint8_t pb6, pb4;
        float r6_0, r6_1, r4_0, r4_1;
        ink2_e2m1x2_enc_dec(__fmul_rn(x0, inv6), __fmul_rn(x1, inv6), pb6, r6_0, r6_1);
        ink2_e2m1x2_enc_dec(__fmul_rn(x0, inv4), __fmul_rn(x1, inv4), pb4, r4_0, r4_1);
        e6 = __fadd_rn(e6, fabsf(__fsub_rn(__fmul_rn(r6_0, so6), x0)));
        e6 = __fadd_rn(e6, fabsf(__fsub_rn(__fmul_rn(r6_1, so6), x1)));
        e4 = __fadd_rn(e4, fabsf(__fsub_rn(__fmul_rn(r4_0, so4), x0)));
        e4 = __fadd_rn(e4, fabsf(__fsub_rn(__fmul_rn(r4_1, so4), x1)));
        p6 |= (uint64_t)pb6 << (8 * pair);
        p4 |= (uint64_t)pb4 << (8 * pair);
    }
    if (e4 < e6) {
        packed64 = p4;
        scale_out = b4;
    } else {
        packed64 = p6;
        scale_out = b6;
    }
}

// SM120 hardware `OMMA.SF.16864` (`m16n8k64` E2M1 × E2M1 + UE4M3 4X scales) with portable fallback.
LF_DEV void ink2_mma_nvfp4_m16n8k64(
    float (&d)[4],
    const uint32_t (&ra)[4],
    const uint32_t (&rb)[2],
    uint32_t sfa,
    uint32_t sfb
) {
#if LF_ARCH >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col."
        "f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3}, {%10}, {0, 0}, {%11}, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(ra[0]), "r"(ra[1]), "r"(ra[2]), "r"(ra[3]),
          "r"(rb[0]), "r"(rb[1]),
          "r"(sfa), "r"(sfb)
    );
#else
    // Portable software mirror of SM120_16x8x64_TN_VS layout via warp shuffles (sm_75 tests).
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    // Broadcast sfa (`m_sf = 8*(lane%2) + g`) for m = g (even lane) and m = g + 8 (odd lane)
    int even_lane = g << 2;
    int odd_lane = even_lane | 1;
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, even_lane);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, odd_lane);

    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t0 + col_off;
        int src_lane_base = n << 2;
        uint32_t sfb_n = __shfl_sync(0xffffffffu, sfb, src_lane_base);
        float sum0 = 0.f, sum1 = 0.f;
        for (int sub = 0; sub < 4; ++sub) {
            // sub = 0..4 corresponds to 4×16 = 64 elements: k_blk = sub
            float sa0 = lf_e4m3_to_f32((sfa_m0 >> (8 * sub)) & 0xFFu);
            float sa1 = lf_e4m3_to_f32((sfa_m1 >> (8 * sub)) & 0xFFu);
            float sb = lf_e4m3_to_f32((sfb_n >> (8 * sub)) & 0xFFu);
            // Each 16-element k_blk spans two `t0` steps: `2*(sub%2)` and `2*(sub%2)+1`, in v2 = sub/2
            float blk0 = 0.f, blk1 = 0.f;
            for (int half_b = 0; half_b < 2; ++half_b) {
                int kt = (sub & 1) * 2 + half_b;
                int v2 = sub >> 1;
                uint32_t a_w0 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[0] : ra[2], (g << 2) | kt);
                uint32_t a_w1 = __shfl_sync(0xffffffffu, v2 == 0 ? ra[1] : ra[3], (g << 2) | kt);
                uint32_t b_w  = __shfl_sync(0xffffffffu, v2 == 0 ? rb[0] : rb[1], src_lane_base | kt);
                for (int nib = 0; nib < 8; ++nib) {
                    float bv = lf_e2m1_to_f32((b_w >> (4 * nib)) & 0xFu);
                    blk0 += lf_e2m1_to_f32((a_w0 >> (4 * nib)) & 0xFu) * bv;
                    blk1 += lf_e2m1_to_f32((a_w1 >> (4 * nib)) & 0xFu) * bv;
                }
            }
            sum0 += blk0 * sa0 * sb;
            sum1 += blk1 * sa1 * sb;
        }
        d[col_off] += sum0;
        d[2 + col_off] += sum1;
    }
#endif
}

// ink2_mma_mxfp8_m16n8k32 is defined in inkling2_common.cuh.

// Load NVFP4 MMA weight & scale tile (either warp-coalesced repacked `(a._pad & 1) != 0` or raw row-major).
LF_DEV void ink2_load_nvfp4_w_mma(
    uint32_t (&ra)[4],
    uint32_t& sfa,
    const uint8_t* w_exp,
    const uint8_t* ws_exp,
    int m_tile,
    int ks,
    int k64_steps,
    int K,
    int lane,
    int g,
    int t0,
    int m_sf,
    bool repacked
) {
    if (repacked) {
        int64_t tile_idx = (int64_t)(m_tile >> 4) * k64_steps + ks;
        uint4 q = __ldg(((const uint4*)w_exp) + tile_idx * 32 + lane);
        ra[0] = q.x;
        ra[1] = q.y;
        ra[2] = q.z;
        ra[3] = q.w;
        sfa = __ldg(((const uint32_t*)ws_exp) + tile_idx * 16 + m_sf);
    } else {
        const uint8_t* wr0 = w_exp + (int64_t)(m_tile + g) * (K / 2) + ks * 32;
        const uint8_t* wr1 = w_exp + (int64_t)(m_tile + g + 8) * (K / 2) + ks * 32;
        ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
        ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
        ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        sfa = __ldg((const uint32_t*)(ws_exp + (int64_t)(m_tile + m_sf) * (K / 16) + ks * 4));
    }
}

// Load MXFP8 MMA weight & scale tile (either warp-coalesced repacked `(a._pad & 1) != 0` or raw row-major).
LF_DEV void ink2_load_mxfp8_w_mma(
    uint32_t (&ra)[4],
    uint32_t& sfa,
    const uint8_t* w_exp,
    const uint8_t* ws_exp,
    int m_tile,
    int ks,
    int k32_steps,
    int K,
    int lane,
    int g,
    int t0,
    int m_sf,
    bool repacked
) {
    if (repacked) {
        int64_t tile_idx = (int64_t)(m_tile >> 4) * k32_steps + ks;
        uint4 q = __ldg(((const uint4*)w_exp) + tile_idx * 32 + lane);
        ra[0] = q.x;
        ra[1] = q.y;
        ra[2] = q.z;
        ra[3] = q.w;
        int64_t pair_idx = (int64_t)(m_tile >> 4) * (k32_steps >> 1) + (ks >> 1);
        uint16_t sp = __ldg(((const uint16_t*)ws_exp) + pair_idx * 16 + m_sf);
        sfa = (ks & 1) ? (uint32_t)(sp >> 8) : (uint32_t)(sp & 0xFFu);
    } else {
        const uint8_t* wr0 = w_exp + (int64_t)(m_tile + g) * K + ks * 32;
        const uint8_t* wr1 = w_exp + (int64_t)(m_tile + g + 8) * K + ks * 32;
        ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
        ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
        ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        sfa = (uint32_t)__ldg(ws_exp + (int64_t)(m_tile + m_sf) * k32_steps + ks);
    }
}

// Repack `[n_experts, rows, row_bytes]` (`rows % 16 == 0, row_bytes % 32 == 0`) into
// warp-coalesced `[n_experts, rows / 16, row_bytes / 32, 32] uint4` MMA tiles (`grid = [(rows/16)*(row_bytes/32), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_moe_codes_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_steps = a.row_bytes >> 5;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int lane = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * k_steps || lane >= 32) return;

    int mt = tile_idx / k_steps;
    int ks = tile_idx % k_steps;
    int m_tile = mt << 4;
    int g = lane >> 2;
    int t0 = lane & 3;
    const uint8_t* exp_base = a.src + (int64_t)eid * a.rows * a.row_bytes;
    const uint8_t* wr0 = exp_base + (int64_t)(m_tile + g) * a.row_bytes + ks * 32;
    const uint8_t* wr1 = exp_base + (int64_t)(m_tile + g + 8) * a.row_bytes + ks * 32;
    uint4 out_q = make_uint4(
        *(const uint32_t*)(wr0 + t0 * 4),
        *(const uint32_t*)(wr1 + t0 * 4),
        *(const uint32_t*)(wr0 + 16 + t0 * 4),
        *(const uint32_t*)(wr1 + 16 + t0 * 4)
    );
    ((uint4*)a.dst)[((int64_t)eid * m_tiles * k_steps + tile_idx) * 32 + lane] = out_q;
}

// Repack NVFP4 scales `[n_experts, rows, scale_cols]` (`rows % 16 == 0, scale_cols % 4 == 0`) into
// `[n_experts, rows / 16, scale_cols / 4, 16] uint32_t` (`grid = [(rows/16)*(scale_cols/4), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_nvfp4_scales_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_steps = a.row_bytes >> 2;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * k_steps || tid >= 16) return;

    int mt = tile_idx / k_steps;
    int ks = tile_idx % k_steps;
    int r = (mt << 4) + tid;
    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + ks * 4;
    ((uint32_t*)a.dst)[((int64_t)eid * m_tiles * k_steps + tile_idx) * 16 + tid] = *(const uint32_t*)src_p;
}

// Repack MXFP8 scales `[n_experts, rows, scale_cols]` (`rows % 16 == 0, scale_cols % 2 == 0`) into
// `[n_experts, rows / 16, scale_cols / 2, 16] uint16_t` (`grid = [(rows/16)*(scale_cols/2), n_experts, 1], block = [32, 1, 1]`).
LF_KERNEL(ink2_repack_mxfp8_scales_mma, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 4;
    int k_pairs = a.row_bytes >> 1;
    int pair_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || pair_idx >= m_tiles * k_pairs || tid >= 16) return;

    int mt = pair_idx / k_pairs;
    int kp = pair_idx % k_pairs;
    int r = (mt << 4) + tid;
    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + kp * 2;
    ((uint16_t*)a.dst)[((int64_t)eid * m_tiles * k_pairs + pair_idx) * 16 + tid] = *(const uint16_t*)src_p;
}

LF_KERNEL(ink2_route_topk8, Ink2RouteArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_sel[512];
    __shared__ float s_log[512];

    const float* lf = (const float*)a.logits + (int64_t)tok * a.n_experts;
    const bf16_t* lb = (const bf16_t*)a.logits + (int64_t)tok * a.n_experts;
    if (a.n_experts <= 128 && blockDim.x >= 32) {
        if (threadIdx.x < 32) {
            int lane = threadIdx.x;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            float r_sel[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
            float r_log[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int e = lane + 32 * q;
                if (e < a.n_experts) {
                    float l = a.logits_is_bf16 ? lf_bf(lb[e]) : lf[e];
                    r_log[q] = l;
                    r_sel[q] = 1.f / (1.f + expf(-l)) + (a.bias ? a.bias[e] : 0.f);
                }
            }
            float lps[16];
            float max_lp = -FLT_MAX;
            for (int k = 0; k < a.top_k; ++k) {
                float best_s = -FLT_MAX;
                int best_e = INT32_MAX;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int e = lane + 32 * q;
                    if (r_sel[q] > best_s || (r_sel[q] == best_s && e < best_e)) {
                        best_s = r_sel[q];
                        best_e = e;
                    }
                }
#pragma unroll
                for (int mask = 16; mask > 0; mask >>= 1) {
                    float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                    int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                    if (os > best_s || (os == best_s && oe < best_e)) {
                        best_s = os;
                        best_e = oe;
                    }
                }
                int win_lane = best_e & 31;
                int win_q = best_e >> 5;
                float my_log = (win_q == 0) ? r_log[0] : (win_q == 1 ? r_log[1] : (win_q == 2 ? r_log[2] : r_log[3]));
                float x = __shfl_sync(0xffffffffu, my_log, win_lane);
                float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                lps[k] = lp;
                max_lp = fmaxf(max_lp, lp);
                if (lane == 0) out_i[k] = best_e;
                if (lane == win_lane) {
                    if (win_q == 0) r_sel[0] = -FLT_MAX;
                    else if (win_q == 1) r_sel[1] = -FLT_MAX;
                    else if (win_q == 2) r_sel[2] = -FLT_MAX;
                    else r_sel[3] = -FLT_MAX;
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.top_k; ++k) {
                    lps[k] = expf(lps[k] - max_lp);
                    sum += lps[k];
                }
                float inv = a.route_scale / sum;
                for (int k = 0; k < a.top_k; ++k) {
                    out_w[k] = lps[k] * inv;
                }
            }
        }
        return;
    }

    for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) {
        float l = a.logits_is_bf16 ? lf_bf(lb[e]) : lf[e];
        float sig = 1.f / (1.f + expf(-l));
        s_log[e] = l;
        s_sel[e] = sig + (a.bias ? a.bias[e] : 0.f);
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
        float* out_w = a.out_weights + (int64_t)tok * a.top_k;
        float lps[16];
        float max_lp = -FLT_MAX;
        for (int k = 0; k < a.top_k; ++k) {
            float best_s = -FLT_MAX;
            int best_e = INT32_MAX;
            for (int e = lane; e < a.n_experts; e += 32) {
                float sv = s_sel[e];
                if (sv > best_s || (sv == best_s && e < best_e)) {
                    best_s = sv;
                    best_e = e;
                }
            }
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_e = oe;
                }
            }
            float x = s_log[best_e];
            float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
            lps[k] = lp;
            max_lp = fmaxf(max_lp, lp);
            if (lane == 0) {
                out_i[k] = best_e;
                s_sel[best_e] = -FLT_MAX;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                lps[k] = expf(lps[k] - max_lp);
                sum += lps[k];
            }
            float inv = a.route_scale / sum;
            for (int k = 0; k < a.top_k; ++k) {
                out_w[k] = lps[k] * inv;
            }
        }
    }
}

LF_KERNEL(ink2_moe_build_offsets, Ink2MoeBuildOffsetsArgs) {
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];
    for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.total_pairs; i += blockDim.x) {
        int e = a.ids[i];
        if (e >= 0 && e < a.n_experts) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        int running = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int e = base_e + lane;
            int cnt = (e < a.n_experts) ? s_counts[e] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (e < a.n_experts) {
                a.expert_offsets[e] = excl;
                s_cursor[e] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) {
            a.expert_offsets[a.n_experts] = running;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < a.total_pairs; i += blockDim.x) {
        int e = a.ids[i];
        if (e >= 0 && e < a.n_experts) {
            int pos = atomicAdd(&s_cursor[e], 1);
            a.dst2src[pos] = i;
        }
    }
}

LF_KERNEL(ink2_nvfp4_quant_x, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int row = blockIdx.x;
    if (row >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    __shared__ float s_scales[3];
    const bf16_t* src = a.x + (int64_t)row * a.hidden;

    float lmax = 0.f;
    if ((a.hidden & 7) == 0) {
        const uint4* s8 = (const uint4*)src;
        int n8 = a.hidden >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            uint4 u = s8[i];
            const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
        }
    }
    float amax = ink2_block_max(lmax, s_red);
    if (threadIdx.x == 0) {
        a.x_amax[row] = amax;
        if (amax > 0.f) {
            float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
            s_scales[0] = enc;
            s_scales[1] = __fdiv_rn(1.f, enc);
            s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
        }
    }
    __syncthreads();

    float enc = s_scales[0], dec = s_scales[1], out_s = s_scales[2];
    int n_blks = a.hidden / 16;
    uint64_t* dst_p = (uint64_t*)(a.x_q + (int64_t)row * (a.hidden / 2));
    uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[16];
        const uint4* blk8 = (const uint4*)(src + b * 16);
        uint4 u0 = blk8[0], u1 = blk8[1];
        const bf16_t* b0 = (const bf16_t*)&u0;
        const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = lf_bf(b0[i]);
            v[8 + i] = lf_bf(b1[i]);
        }
        uint64_t p64;
        uint8_t sc;
        ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
        dst_p[b] = p64;
        dst_s[b] = sc;
    }
    lf_pdl_launch();
}

// Grouped SM120 NVFP4 W13 + capped-SwiGLU + mid NVFP4 quantization:
// Grid: `(num_m_tiles, n_experts, 1)` or 1D over `(expert, n8_batch)`?
// Since `expert_offsets` is on device (CUDA Graph safe!), we launch a persistent/grid-stride pool of CTAs:
// Block = 128 threads (4 warps). Each CTA loops over `(expert, n8_batch)` work items dynamically from `expert_offsets`!
LF_KERNEL(ink2_nvfp4_w13_swiglu, Ink2MoeNvfp4Args) {
    __shared__ int32_t s_off[513];
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    // Prefill (`a.tokens > 16`) groups 32 tokens (4 × N=8 MMA tiles) per CTA so each expert weight tile
    __shared__ __align__(16) uint8_t s_bq[64][80];
    __shared__ __align__(16) uint32_t s_bs[64][2];
    __shared__ int32_t s_tok[64];

    bool stage64 = (a.tokens > 16) && ((a.hidden & 127) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        int cnt = s_off[e + 1] - s_off[e];
        total_batches += (cnt + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.hidden;
    int M_total = 2 * a.inter; // interleaved (gate, up)
    int k64_steps = K / 64;
    float rcp13 = 1.f / (1536.f * a.w13_denom[0]);
    const uint32_t zero_u32 = 0u;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * (K / 2);
        const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * (K / 16);
        float w_amax = a.w13_amax[eid];

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int pair_idx[8];
            int tok_idx[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                int p = (n < cnt) ? a.dst2src[base_pos + n] : 0;
                pair_idx[n] = p;
                tok_idx[n] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 4
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {zero_u32, zero_u32};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = a.x_q + (int64_t)tok_idx[g] * (K / 2) + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                        sfb = __ldg((const uint32_t*)(a.x_scale + (int64_t)tok_idx[g] * (K / 16) + ks * 4));
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
                float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
                float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
                float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
                float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
                if ((g & 1) == 0) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    for (int col_off = 0; col_off < 2; ++col_off) {
                        int n = 2 * t0 + col_off;
                        if (n < cnt) {
                            int pid = pair_idx[n];
                            float outer = a.x_amax[tok_idx[n]] * w_amax * rcp13;
                            float gamma = a.weights[pid];
                            float g0 = lf_rbf(lf_rbf(col_off == 0 ? d[0] : d[1]) * outer);
                            float u0 = lf_rbf(lf_rbf(col_off == 0 ? partner0 : partner1) * outer);
                            a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                            float g1 = lf_rbf(lf_rbf(col_off == 0 ? d[2] : d[3]) * outer);
                            float u1 = lf_rbf(lf_rbf(col_off == 0 ? partner2 : partner3) * outer);
                            a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                        }
                    }
                }
            }
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                int p = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
                s_tok[tid] = p / a.top_k;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k64_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* xr = a.x_q + (int64_t)s_tok[r] * (K / 2) + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)xr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint2 su = __ldg((const uint2*)(a.x_scale + (int64_t)s_tok[tid] * (K / 16) + ks0 * 4));
                            s_bs[tid][0] = su.x;
                            s_bs[tid][1] = su.y;
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = s_bs[r][sub];
                                    ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                        float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                        float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                        float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                        if ((g & 1) == 0) {
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = a.dst2src[base_pos + sb * 8 + n];
                                    int tok_i = pid / a.top_k;
                                    float outer = a.x_amax[tok_i] * w_amax * rcp13;
                                    float gamma = a.weights[pid];
                                    float g0 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer);
                                    float u0 = lf_rbf(lf_rbf(col_off == 0 ? partner0 : partner1) * outer);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                        lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                    float g1 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer);
                                    float u1 = lf_rbf(lf_rbf(col_off == 0 ? partner2 : partner3) * outer);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                        lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_tok[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                int p = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
                my_tok[sb] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {zero_u32, zero_u32};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* xr = a.x_q + (int64_t)my_tok[sb] * (K / 2) + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                                sfb = __ldg((const uint32_t*)(a.x_scale + (int64_t)my_tok[sb] * (K / 16) + ks * 4));
                            }
                            ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
                for (int sb = 0; sb < n_sb; ++sb) {
                    int cnt = min(8, cnt_tot - sb * 8);
                    float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                    float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                    float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                    float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                    if ((g & 1) == 0) {
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = a.dst2src[base_pos + sb * 8 + n];
                                int tid = pid / a.top_k;
                                float outer = a.x_amax[tid] * w_amax * rcp13;
                                float gamma = a.weights[pid];
                                float g0 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer);
                                float u0 = lf_rbf(lf_rbf(col_off == 0 ? partner0 : partner1) * outer);
                                a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                    lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                float g1 = lf_rbf(lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer);
                                float u1 = lf_rbf(lf_rbf(col_off == 0 ? partner2 : partner3) * outer);
                                a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                    lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_nvfp4_quant_mid, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int pid = blockIdx.x;
    int total = a.tokens * a.top_k;
    if (pid >= total) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    __shared__ float s_scales[3];
    const bf16_t* src = a.mid_bf16 + (int64_t)pid * a.inter;

    float lmax = 0.f;
    if ((a.inter & 7) == 0) {
        const uint4* s8 = (const uint4*)src;
        int n8 = a.inter >> 3;
        for (int i = threadIdx.x; i < n8; i += blockDim.x) {
            uint4 u = s8[i];
            const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
        }
    } else {
        for (int c = threadIdx.x; c < a.inter; c += blockDim.x) {
            lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
        }
    }
    float amax = ink2_block_max(lmax, s_red);
    if (threadIdx.x == 0) {
        a.mid_amax[pid] = amax;
        if (amax > 0.f) {
            float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
            s_scales[0] = enc;
            s_scales[1] = __fdiv_rn(1.f, enc);
            s_scales[2] = __fmul_rn(amax, 1.f / 1536.f);
        }
    }
    __syncthreads();

    float enc = s_scales[0], dec = s_scales[1], out_s = s_scales[2];
    int n_blks = a.inter / 16;
    uint64_t* dst_p = (uint64_t*)(a.mid_q + (int64_t)pid * (a.inter / 2));
    uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[16];
        const uint4* blk8 = (const uint4*)(src + b * 16);
        uint4 u0 = blk8[0], u1 = blk8[1];
        const bf16_t* b0 = (const bf16_t*)&u0;
        const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = lf_bf(b0[i]);
            v[8 + i] = lf_bf(b1[i]);
        }
        uint64_t p64;
        uint8_t sc;
        ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
        dst_p[b] = p64;
        dst_s[b] = sc;
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_nvfp4_w2, Ink2MoeNvfp4Args) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint8_t s_bq[64][80];
    __shared__ __align__(16) uint32_t s_bs[64][2];
    __shared__ int32_t s_pid[64];
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.inter & 127) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.inter;
    int M_total = a.hidden;
    int k64_steps = K / 64;
    float rcp2 = 1.f / (1536.f * a.w2_denom[0]);
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * (K / 2);
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * (K / 16);
        float w_amax = a.w2_amax[eid];

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int pair_idx[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                pair_idx[n] = (n < cnt) ? a.dst2src[base_pos + n] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 4
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = a.mid_q + (int64_t)pair_idx[g] * (K / 2) + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                        sfb = __ldg((const uint32_t*)(a.mid_scale + (int64_t)pair_idx[g] * (K / 16) + ks * 4));
                    }
                    ink2_mma_nvfp4_m16n8k64(d, ra, rb, sfa, sfb);
                }
                for (int col_off = 0; col_off < 2; ++col_off) {
                    int n = 2 * t0 + col_off;
                    if (n < cnt) {
                        int pid = pair_idx[n];
                        float outer = a.mid_amax[pid] * w_amax * rcp2;
                        a.partials[(int64_t)pid * M_total + m_tile + g] =
                            lf_rbf(col_off == 0 ? d[0] : d[1]) * outer;
                        a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                            lf_rbf(col_off == 0 ? d[2] : d[3]) * outer;
                    }
                }
            }
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                s_pid[tid] = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k64_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* mr = a.mid_q + (int64_t)s_pid[r] * (K / 2) + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)mr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint2 su = __ldg((const uint2*)(a.mid_scale + (int64_t)s_pid[tid] * (K / 16) + ks0 * 4));
                            s_bs[tid][0] = su.x;
                            s_bs[tid][1] = su.y;
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = s_bs[r][sub];
                                    ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
                    for (int sb = 0; sb < n_sb; ++sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = s_pid[sb * 8 + n];
                                float outer = a.mid_amax[pid] * w_amax * rcp2;
                                a.partials[(int64_t)pid * M_total + m_tile + g] =
                                    lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer;
                                a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                    lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer;
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_pid[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                my_pid[sb] = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k64_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_nvfp4_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k64_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* mr = a.mid_q + (int64_t)my_pid[sb] * (K / 2) + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                                sfb = __ldg((const uint32_t*)(a.mid_scale + (int64_t)my_pid[sb] * (K / 16) + ks * 4));
                            }
                            ink2_mma_nvfp4_m16n8k64(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
                for (int sb = 0; sb < n_sb; ++sb) {
                    int cnt = min(8, cnt_tot - sb * 8);
                    for (int col_off = 0; col_off < 2; ++col_off) {
                        int n = 2 * t0 + col_off;
                        if (n < cnt) {
                            int pid = a.dst2src[base_pos + sb * 8 + n];
                            float outer = a.mid_amax[pid] * w_amax * rcp2;
                            a.partials[(int64_t)pid * M_total + m_tile + g] =
                                lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]) * outer;
                            a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]) * outer;
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_moe_combine_partials, Ink2MoeNvfp4Args) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    if ((a.hidden & 3) == 0) {
        int h4 = a.hidden >> 2;
        for (int c4 = threadIdx.x; c4 < h4; c4 += blockDim.x) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < a.top_k; ++k) {
                float4 p = __ldg(((const float4*)a.partials) + ((int64_t)tok * a.top_k + k) * h4 + c4);
                sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
            }
            uint2 out_u;
            bf16_t* dst = (bf16_t*)&out_u;
            dst[0] = lf_tobf(sum.x); dst[1] = lf_tobf(sum.y); dst[2] = lf_tobf(sum.z); dst[3] = lf_tobf(sum.w);
            ((uint2*)(a.out + (int64_t)tok * a.hidden))[c4] = out_u;
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                sum += a.partials[((int64_t)tok * a.top_k + k) * a.hidden + c];
            }
            a.out[(int64_t)tok * a.hidden + c] = lf_tobf(sum);
        }
    }
    lf_pdl_launch();
}

// ---------------- MXFP8 (L20..23) ----------------

LF_KERNEL(ink2_mxfp8_quant_x, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int row = blockIdx.x;
    if (row >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    const bf16_t* src = a.x + (int64_t)row * a.hidden;
    int n_blks = a.hidden >> 5;
    uint8_t* dst_q = a.x_q + (int64_t)row * a.hidden;
    uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int b = wid; b < n_blks; b += nwarps) {
        float val = lf_bf(__ldg(src + b * 32 + lane));
        float bmax = lf_warp_max(fabsf(val));
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        if (lane == 0) dst_s[b] = ue;
        dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_w13_swiglu, Ink2MoeMxfp8Args) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint8_t s_bq[64][80];
    __shared__ __align__(16) uint8_t s_bs[64][4];
    __shared__ int32_t s_tok[64];
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.hidden & 63) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.hidden;
    int M_total = 2 * a.inter;
    int k32_steps = K / 32;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w13 + (int64_t)eid * M_total * K;
        const uint8_t* ws_exp = a.w13_scale + (int64_t)eid * M_total * k32_steps;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int pair_idx[8];
            int tok_idx[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                int p = (n < cnt) ? a.dst2src[base_pos + n] : 0;
                pair_idx[n] = p;
                tok_idx[n] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 4
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* xr = a.x_q + (int64_t)tok_idx[g] * K + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                        sfb = (uint32_t)__ldg(a.x_scale + (int64_t)tok_idx[g] * k32_steps + ks);
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
                float partner0 = __shfl_xor_sync(0xffffffffu, d[0], 4);
                float partner1 = __shfl_xor_sync(0xffffffffu, d[1], 4);
                float partner2 = __shfl_xor_sync(0xffffffffu, d[2], 4);
                float partner3 = __shfl_xor_sync(0xffffffffu, d[3], 4);
                if ((g & 1) == 0) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    for (int col_off = 0; col_off < 2; ++col_off) {
                        int n = 2 * t0 + col_off;
                        if (n < cnt) {
                            int pid = pair_idx[n];
                            float gamma = a.weights[pid];
                            float g0 = lf_rbf(col_off == 0 ? d[0] : d[1]);
                            float u0 = lf_rbf(col_off == 0 ? partner0 : partner1);
                            a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                            float g1 = lf_rbf(col_off == 0 ? d[2] : d[3]);
                            float u1 = lf_rbf(col_off == 0 ? partner2 : partner3);
                            a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                        }
                    }
                }
            }
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                int p = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
                s_tok[tid] = p / a.top_k;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k32_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* xr = a.x_q + (int64_t)s_tok[r] * K + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)xr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint16_t sc2 = __ldg((const uint16_t*)(a.x_scale + (int64_t)s_tok[tid] * k32_steps + ks0));
                            s_bs[tid][0] = (uint8_t)(sc2 & 0xFFu);
                            s_bs[tid][1] = (uint8_t)(sc2 >> 8);
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = (uint32_t)s_bs[r][sub];
                                    ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
                    int inter_c0 = (m_tile + g) >> 1;
                    int inter_c1 = (m_tile + g + 8) >> 1;
                    for (int sb = 0; sb < n_sb; ++sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                        float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                        float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                        float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                        if ((g & 1) == 0) {
                            for (int col_off = 0; col_off < 2; ++col_off) {
                                int n = 2 * t0 + col_off;
                                if (n < cnt) {
                                    int pid = a.dst2src[base_pos + sb * 8 + n];
                                    float gamma = a.weights[pid];
                                    float g0 = lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                    float u0 = lf_rbf(col_off == 0 ? partner0 : partner1);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                        lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                    float g1 = lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                                    float u1 = lf_rbf(col_off == 0 ? partner2 : partner3);
                                    a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                        lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_tok[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                int p = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
                my_tok[sb] = p / a.top_k;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* xr = a.x_q + (int64_t)my_tok[sb] * K + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
                                sfb = (uint32_t)__ldg(a.x_scale + (int64_t)my_tok[sb] * k32_steps + ks);
                            }
                            ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
                int inter_c0 = (m_tile + g) >> 1;
                int inter_c1 = (m_tile + g + 8) >> 1;
                for (int sb = 0; sb < n_sb; ++sb) {
                    int cnt = min(8, cnt_tot - sb * 8);
                    float partner0 = __shfl_xor_sync(0xffffffffu, d[sb][0], 4);
                    float partner1 = __shfl_xor_sync(0xffffffffu, d[sb][1], 4);
                    float partner2 = __shfl_xor_sync(0xffffffffu, d[sb][2], 4);
                    float partner3 = __shfl_xor_sync(0xffffffffu, d[sb][3], 4);
                    if ((g & 1) == 0) {
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = a.dst2src[base_pos + sb * 8 + n];
                                float gamma = a.weights[pid];
                                float g0 = lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                float u0 = lf_rbf(col_off == 0 ? partner0 : partner1);
                                a.mid_bf16[(int64_t)pid * a.inter + inter_c0] =
                                    lf_tobf(ink2_capped_swiglu(g0, u0, gamma, a.gate_cap, a.up_cap));
                                float g1 = lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                                float u1 = lf_rbf(col_off == 0 ? partner2 : partner3);
                                a.mid_bf16[(int64_t)pid * a.inter + inter_c1] =
                                    lf_tobf(ink2_capped_swiglu(g1, u1, gamma, a.gate_cap, a.up_cap));
                            }
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_quant_mid, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int pid = blockIdx.x;
    int total = a.tokens * a.top_k;
    if (pid >= total) {
        lf_pdl_launch();
        return;
    }
    const bf16_t* src = a.mid_bf16 + (int64_t)pid * a.inter;
    int n_blks = a.inter >> 5;
    uint8_t* dst_q = a.mid_q + (int64_t)pid * a.inter;
    uint8_t* dst_s = a.mid_scale + (int64_t)pid * n_blks;

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int b = wid; b < n_blks; b += nwarps) {
        float val = lf_bf(__ldg(src + b * 32 + lane));
        float bmax = lf_warp_max(fabsf(val));
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        if (lane == 0) dst_s[b] = ue;
        dst_q[b * 32 + lane] = lf_e4m3_from_f32(val * inv);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_w2, Ink2MoeMxfp8Args) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint8_t s_bq[64][80];
    __shared__ __align__(16) uint8_t s_bs[64][4];
    __shared__ int32_t s_pid[64];
    lf_pdl_wait();
    for (int e = threadIdx.x; e <= a.n_experts; e += blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    bool stage64 = (a.tokens > 16) && ((a.inter & 63) == 0);
    int chunk_shift = stage64 ? 6 : ((a.tokens > 16) ? 5 : 3);
    int chunk_sz = 1 << chunk_shift;
    int total_batches = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_batches += (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
    }

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int nwarps = blockDim.x >> 5;
    int K = a.inter;
    int M_total = a.hidden;
    int k32_steps = K / 32;
    const bool repacked = (a._pad & 1) != 0;

    for (int batch_idx = blockIdx.x; batch_idx < total_batches; batch_idx += gridDim.x) {
        int rem = batch_idx;
        int eid = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nb = (s_off[e + 1] - s_off[e] + chunk_sz - 1) >> chunk_shift;
            if (rem < nb) { eid = e; break; }
            rem -= nb;
        }
        int base_pos = s_off[eid] + (rem << chunk_shift);
        int cnt_tot = min(chunk_sz, s_off[eid + 1] - base_pos);
        int n_sb = (cnt_tot + 7) >> 3;

        const uint8_t* w_exp = a.w2 + (int64_t)eid * M_total * K;
        const uint8_t* ws_exp = a.w2_scale + (int64_t)eid * M_total * k32_steps;

        if (n_sb <= 1) {
            int cnt = cnt_tot;
            int pair_idx[8];
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                pair_idx[n] = (n < cnt) ? a.dst2src[base_pos + n] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 4
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
                    uint32_t rb[2] = {0u, 0u};
                    uint32_t sfb = 0u;
                    if (g < cnt) {
                        const uint8_t* mr = a.mid_q + (int64_t)pair_idx[g] * K + ks * 32;
                        rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                        rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                        sfb = (uint32_t)__ldg(a.mid_scale + (int64_t)pair_idx[g] * k32_steps + ks);
                    }
                    ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
                }
                for (int col_off = 0; col_off < 2; ++col_off) {
                    int n = 2 * t0 + col_off;
                    if (n < cnt) {
                        int pid = pair_idx[n];
                        a.partials[(int64_t)pid * M_total + m_tile + g] =
                            lf_rbf(col_off == 0 ? d[0] : d[1]);
                        a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                            lf_rbf(col_off == 0 ? d[2] : d[3]);
                    }
                }
            }
        } else if (stage64) {
            int tid = (int)threadIdx.x;
            if (tid < 64) {
                s_pid[tid] = (tid < cnt_tot) ? a.dst2src[base_pos + tid] : 0;
            }
            __syncthreads();

            for (int cta_m = (int)blockIdx.y * 64; cta_m < M_total; cta_m += (int)gridDim.y * 64) {
                int m_tile = cta_m + wid * 16;
                bool valid_m = (m_tile < M_total);
                float d[8][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;

                for (int ks0 = 0; ks0 < k32_steps; ks0 += 2) {
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        int idx = tid + u * 128;
                        int r = idx >> 2;
                        int c16 = (idx & 3) * 16;
                        if (r < cnt_tot) {
                            const uint8_t* mr = a.mid_q + (int64_t)s_pid[r] * K + ks0 * 32 + c16;
                            *(uint4*)&s_bq[r][c16] = __ldg((const uint4*)mr);
                        } else {
                            *(uint4*)&s_bq[r][c16] = make_uint4(0, 0, 0, 0);
                        }
                    }
                    if (tid < 64) {
                        if (tid < cnt_tot) {
                            uint16_t sc2 = __ldg((const uint16_t*)(a.mid_scale + (int64_t)s_pid[tid] * k32_steps + ks0));
                            s_bs[tid][0] = (uint8_t)(sc2 & 0xFFu);
                            s_bs[tid][1] = (uint8_t)(sc2 >> 8);
                        } else {
                            s_bs[tid][0] = 0u;
                            s_bs[tid][1] = 0u;
                        }
                    }
                    __syncthreads();

                    if (valid_m) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int ks = ks0 + sub;
                            uint32_t ra[4];
                            uint32_t sfa;
                            ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                            for (int sb = 0; sb < 8; ++sb) {
                                if (sb < n_sb) {
                                    int r = sb * 8 + g;
                                    uint32_t rb[2] = {
                                        *(const uint32_t*)&s_bq[r][sub * 32 + t0 * 4],
                                        *(const uint32_t*)&s_bq[r][sub * 32 + 16 + t0 * 4],
                                    };
                                    uint32_t sfb = (uint32_t)s_bs[r][sub];
                                    ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                if (valid_m) {
                    for (int sb = 0; sb < n_sb; ++sb) {
                        int cnt = min(8, cnt_tot - sb * 8);
                        for (int col_off = 0; col_off < 2; ++col_off) {
                            int n = 2 * t0 + col_off;
                            if (n < cnt) {
                                int pid = s_pid[sb * 8 + n];
                                a.partials[(int64_t)pid * M_total + m_tile + g] =
                                    lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                                a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                    lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                            }
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            int my_pid[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                int idx = sb * 8 + g;
                my_pid[sb] = (idx < cnt_tot) ? a.dst2src[base_pos + idx] : 0;
            }
            for (int m_tile = ((int)blockIdx.y * nwarps + wid) * 16;
                 m_tile < M_total;
                 m_tile += (int)gridDim.y * nwarps * 16) {
                float d[4][4] = {{0.f}};
                int m_sf = ((lane & 1) << 3) | g;
#pragma unroll 2
                for (int ks = 0; ks < k32_steps; ++ks) {
                    uint32_t ra[4];
                    uint32_t sfa;
                    ink2_load_mxfp8_w_mma(ra, sfa, w_exp, ws_exp, m_tile, ks, k32_steps, K, lane, g, t0, m_sf, repacked);
#pragma unroll
                    for (int sb = 0; sb < 4; ++sb) {
                        if (sb < n_sb) {
                            uint32_t rb[2] = {0u, 0u};
                            uint32_t sfb = 0u;
                            if (sb * 8 + g < cnt_tot) {
                                const uint8_t* mr = a.mid_q + (int64_t)my_pid[sb] * K + ks * 32;
                                rb[0] = __ldg((const uint32_t*)(mr + t0 * 4));
                                rb[1] = __ldg((const uint32_t*)(mr + 16 + t0 * 4));
                                sfb = (uint32_t)__ldg(a.mid_scale + (int64_t)my_pid[sb] * k32_steps + ks);
                            }
                            ink2_mma_mxfp8_m16n8k32(d[sb], ra, rb, sfa, sfb);
                        }
                    }
                }
                for (int sb = 0; sb < n_sb; ++sb) {
                    int cnt = min(8, cnt_tot - sb * 8);
                    for (int col_off = 0; col_off < 2; ++col_off) {
                        int n = 2 * t0 + col_off;
                        if (n < cnt) {
                            int pid = a.dst2src[base_pos + sb * 8 + n];
                            a.partials[(int64_t)pid * M_total + m_tile + g] =
                                lf_rbf(col_off == 0 ? d[sb][0] : d[sb][1]);
                            a.partials[(int64_t)pid * M_total + m_tile + g + 8] =
                                lf_rbf(col_off == 0 ? d[sb][2] : d[sb][3]);
                        }
                    }
                }
            }
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_mxfp8_combine_partials, Ink2MoeMxfp8Args) {
    lf_pdl_wait();
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    if ((a.hidden & 3) == 0) {
        int h4 = a.hidden >> 2;
        for (int c4 = threadIdx.x; c4 < h4; c4 += blockDim.x) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int k = 0; k < a.top_k; ++k) {
                float4 p = __ldg(((const float4*)a.partials) + ((int64_t)tok * a.top_k + k) * h4 + c4);
                sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
            }
            uint2 out_u;
            bf16_t* dst = (bf16_t*)&out_u;
            dst[0] = lf_tobf(sum.x); dst[1] = lf_tobf(sum.y); dst[2] = lf_tobf(sum.z); dst[3] = lf_tobf(sum.w);
            ((uint2*)(a.out + (int64_t)tok * a.hidden))[c4] = out_u;
        }
    } else {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            float sum = 0.f;
            for (int k = 0; k < a.top_k; ++k) {
                sum += a.partials[((int64_t)tok * a.top_k + k) * a.hidden + c];
            }
            a.out[(int64_t)tok * a.hidden + c] = lf_tobf(sum);
        }
    }
    lf_pdl_launch();
}

// Fast small-batch router GEMV (`grid = [tokens, ceil(n_experts/4), 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_route_gemv_bf16, Ink2RouteFusedArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;

    int h = a.hidden;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    int e = (int)blockIdx.y * nwarps + wid;
    if (e >= a.n_experts) return;

    const bf16_t* xr = a.x + (int64_t)tok * h;
    const bf16_t* wr = a.gate_w + (int64_t)e * h;
    float acc = 0.f;
    if ((h & 7) == 0) {
        const uint4* x8 = (const uint4*)xr;
        const uint4* w8 = (const uint4*)wr;
        int n8 = h >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 xu = __ldg(x8 + i);
            uint4 wu = __ldg(w8 + i);
            const bf16_t* xb = (const bf16_t*)&xu;
            const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
        }
    } else {
        for (int c = lane; c < h; c += 32) {
            acc = fmaf(lf_bf(xr[c]), lf_bf(wr[c]), acc);
        }
    }
    acc = lf_warp_sum(acc);
    if (lane == 0) {
        a.logits_scratch[(int64_t)tok * a.n_experts + e] = acc;
    }
}

// Fused multi-token `topk8` + `build_offsets` for `tokens <= 8` (`grid = [1, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_route_topk8_offsets, Ink2RouteFusedArgs) {
    __shared__ float s_sel[8][256];
    __shared__ float s_log[8][256];
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    if (a.tokens <= 8 && a.n_experts <= 256 && blockDim.x == 256 && gridDim.x == 1) {
        if (wid < a.tokens) {
            int tok = wid;
            const float* lf = a.logits_scratch + (int64_t)tok * a.n_experts;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            float lps[16];
            float max_lp = -FLT_MAX;

            if (a.n_experts <= 128) {
                // Keep all <=4 expert scores & logits per lane directly in registers!
                float r_sel[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                float r_log[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int e = lane + 32 * q;
                    if (e < a.n_experts) {
                        float l = lf[e];
                        r_log[q] = l;
                        r_sel[q] = 1.f / (1.f + expf(-l)) + (a.bias ? a.bias[e] : 0.f);
                    }
                }
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int e = lane + 32 * q;
                        if (r_sel[q] > best_s || (r_sel[q] == best_s && e < best_e)) {
                            best_s = r_sel[q];
                            best_e = e;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    int win_lane = best_e & 31;
                    int win_q = best_e >> 5;
                    float my_win_log = (win_q == 0) ? r_log[0] : (win_q == 1 ? r_log[1] : (win_q == 2 ? r_log[2] : r_log[3]));
                    float x = __shfl_sync(0xffffffffu, my_win_log, win_lane);
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) out_i[k] = best_e;
                    if (lane == win_lane) {
                        if (win_q == 0) r_sel[0] = -FLT_MAX;
                        else if (win_q == 1) r_sel[1] = -FLT_MAX;
                        else if (win_q == 2) r_sel[2] = -FLT_MAX;
                        else r_sel[3] = -FLT_MAX;
                    }
                }
            } else {
                for (int e = lane; e < a.n_experts; e += 32) {
                    float l = lf[e];
                    float sig = 1.f / (1.f + expf(-l));
                    s_log[tok][e] = l;
                    s_sel[tok][e] = sig + (a.bias ? a.bias[e] : 0.f);
                }
                __syncwarp();
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
                    for (int e = lane; e < a.n_experts; e += 32) {
                        float sv = s_sel[tok][e];
                        if (sv > best_s || (sv == best_s && e < best_e)) {
                            best_s = sv;
                            best_e = e;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    float x = s_log[tok][best_e];
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) {
                        out_i[k] = best_e;
                        s_sel[tok][best_e] = -FLT_MAX;
                    }
                    __syncwarp();
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.top_k; ++k) {
                    lps[k] = expf(lps[k] - max_lp);
                    sum += lps[k];
                }
                float inv = a.route_scale / sum;
                for (int k = 0; k < a.top_k; ++k) {
                    out_w[k] = lps[k] * inv;
                }
            }
        }
        __syncthreads();

        int total_pairs = a.tokens * a.top_k;
        for (int e = threadIdx.x; e < a.n_experts; e += blockDim.x) s_counts[e] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
            int e = a.out_ids[i];
            if (e >= 0 && e < a.n_experts) atomicAdd(&s_counts[e], 1);
        }
        __syncthreads();
        if (wid == 0) {
            int running = 0;
            for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
                int e = base_e + lane;
                int cnt = (e < a.n_experts) ? s_counts[e] : 0;
                int scan = cnt;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int n = __shfl_up_sync(0xffffffffu, scan, off);
                    if (lane >= off) scan += n;
                }
                int excl = running + scan - cnt;
                if (e < a.n_experts) {
                    a.expert_offsets[e] = excl;
                    s_cursor[e] = excl;
                }
                running += __shfl_sync(0xffffffffu, scan, 31);
            }
            if (lane == 0) {
                a.expert_offsets[a.n_experts] = running;
            }
        }
        __syncthreads();
        for (int i = threadIdx.x; i < total_pairs; i += blockDim.x) {
            int e = a.out_ids[i];
            if (e >= 0 && e < a.n_experts) {
                int pos = atomicAdd(&s_cursor[e], 1);
                a.dst2src[pos] = i;
            }
        }
    }
}

// Quantize BF16 weight matrix `a.x [tokens, hidden]` into MXFP8 `a.w13 [tokens, hidden]` E4M3 +
// `a.w13_scale [tokens, hidden / 32]` UE8M0 (`grid = [tokens, 1, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_mxfp8_quant_w, Ink2MoeMxfp8Args) {
    int row = blockIdx.x;
    if (row >= a.tokens) return;
    const bf16_t* src = a.x + (int64_t)row * a.hidden;
    int n_blks = a.hidden / 32;
    uint8_t* dst_q = (uint8_t*)a.w13 + (int64_t)row * a.hidden;
    uint8_t* dst_s = (uint8_t*)a.w13_scale + (int64_t)row * n_blks;

    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float v[32];
        float bmax = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = lf_bf(src[b * 32 + i]);
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        uint8_t ue = 0;
        float inv = 0.f;
        if (bmax > 0.f) {
            float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
            ue = lf_e8m0_from_pow2(p2);
            inv = 1.f / p2;
        }
        dst_s[b] = ue;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            dst_q[b * 32 + i] = lf_e4m3_from_f32(v[i] * inv);
        }
    }
}

// Dense SM120 MXFP8 (`QMMA.SF.16832`) linear `partials[tokens, inter] = x_q[tokens, hidden] @ w13[inter, hidden]^T`
// for `tokens <= 8` (`grid = [ceil(inter / 64), 1, 1], block = [128, 1, 1]`).
LF_KERNEL(ink2_mxfp8_linear_f32, Ink2MoeMxfp8Args) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int m_tile = ((int)blockIdx.x * 4 + wid) * 16;
    int M_total = a.inter;
    int K = a.hidden;
    int k32_steps = K / 32;
    if (m_tile >= M_total || a.tokens <= 0 || a.tokens > 8) return;

    int r0 = m_tile + g;
    int r1 = m_tile + g + 8;
    int m_sf = ((lane & 1) << 3) | g;
    int r_sf = m_tile + m_sf;
    bool v0 = (r0 < M_total);
    bool v1 = (r1 < M_total);
    bool vsf = (r_sf < M_total);

    float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < k32_steps; ++ks) {
        uint32_t ra[4] = {0u, 0u, 0u, 0u};
        if (v0) {
            const uint8_t* wr0 = a.w13 + (int64_t)r0 * K + ks * 32;
            ra[0] = __ldg((const uint32_t*)(wr0 + t0 * 4));
            ra[2] = __ldg((const uint32_t*)(wr0 + 16 + t0 * 4));
        }
        if (v1) {
            const uint8_t* wr1 = a.w13 + (int64_t)r1 * K + ks * 32;
            ra[1] = __ldg((const uint32_t*)(wr1 + t0 * 4));
            ra[3] = __ldg((const uint32_t*)(wr1 + 16 + t0 * 4));
        }
        uint32_t rb[2] = {0u, 0u};
        uint32_t sfb = 0u;
        if (g < a.tokens) {
            const uint8_t* xr = a.x_q + (int64_t)g * K + ks * 32;
            rb[0] = __ldg((const uint32_t*)(xr + t0 * 4));
            rb[1] = __ldg((const uint32_t*)(xr + 16 + t0 * 4));
            sfb = (uint32_t)__ldg(a.x_scale + (int64_t)g * k32_steps + ks);
        }
        uint32_t sfa = vsf ? (uint32_t)__ldg(a.w13_scale + (int64_t)r_sf * k32_steps + ks) : 0u;
        ink2_mma_mxfp8_m16n8k32(d, ra, rb, sfa, sfb);
    }

#pragma unroll
    for (int col_off = 0; col_off < 2; ++col_off) {
        int n = 2 * t0 + col_off;
        if (n < a.tokens) {
            if (v0) a.partials[(int64_t)n * M_total + r0] = (col_off == 0) ? d[0] : d[1];
            if (v1) a.partials[(int64_t)n * M_total + r1] = (col_off == 0) ? d[2] : d[3];
        }
    }
}

// ================================================================ tcgen05 repack & B-pack helpers
// Repack `[n_experts, rows, row_bytes]` code matrix (`rows % 128 == 0`, `row_bytes % 32 == 0`) into
// `[n_experts, rows / 128, row_bytes / 32, 4096]` `TC_SW_NONE` tiles (`g * 256 + c * 128 + j * 16 + x`).
// Grid: `[(rows / 128) * (row_bytes / 32), n_experts, 1]`, Block: `[256, 1, 1]`.
LF_KERNEL(ink2_repack_codes_tc, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 7;
    int n_steps = a.row_bytes >> 5;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    if (eid >= a.n_experts || tile_idx >= m_tiles * n_steps) return;

    int mt = tile_idx / n_steps;
    int ks = tile_idx % n_steps;
    int tid = (int)threadIdx.x; // 0..255 -> 256 × 16B = 4096B!
    if (tid >= 256) return;

    int r_local = tid >> 1;      // 0..127
    int c = tid & 1;             // 0..1
    int g = r_local >> 3;        // 0..15
    int j = r_local & 7;         // 0..7
    int r = (mt << 7) + r_local;

    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + ks * 32 + c * 16;
    uint8_t* dst_p = a.dst + (((int64_t)eid * m_tiles + mt) * n_steps + ks) * 4096 + g * 256 + c * 128 + j * 16;
    *(uint4*)dst_p = *(const uint4*)src_p;
}

// Repack `[n_experts, rows, scale_cols]` scale matrix (`rows % 128 == 0`, `scale_cols % 4 == 0`) into
// `[n_experts, rows / 128, scale_cols / 4, 512]` `SF512` blocks (`(r & 31) * 16 + (r >> 5) * 4 + kb`).
// Grid: `[(rows / 128) * (scale_cols / 4), n_experts, 1]`, Block: `[128, 1, 1]`.
LF_KERNEL(ink2_repack_scales_tc, Ink2MoeRepackArgs) {
    int m_tiles = a.rows >> 7;
    int n_sf = a.row_bytes >> 2;
    int tile_idx = (int)blockIdx.x;
    int eid = (int)blockIdx.y;
    int tid = (int)threadIdx.x;
    if (eid >= a.n_experts || tile_idx >= m_tiles * n_sf || tid >= 128) return;

    int mt = tile_idx / n_sf;
    int st = tile_idx % n_sf;
    int l = tid >> 2;             // 0..31
    int q = tid & 3;              // 0..3
    int r_local = (q << 5) | l;   // inverse of `(r & 31) * 4 + (r >> 5)`!
    int r = (mt << 7) + r_local;

    const uint8_t* src_p = a.src + ((int64_t)eid * a.rows + r) * a.row_bytes + st * 4;
    uint32_t* dst_w = (uint32_t*)(a.dst + (((int64_t)eid * m_tiles + mt) * n_sf + st) * 512);
    dst_w[tid] = *(const uint32_t*)src_p;
}

// Gather & pack routed activation rows into contiguous `[B_codes | B_scales]` per batch (`N ∈ {8, 32, 128}`).
// Grid: `[max_batches, n_outer, 1]` (`n_outer = row_bytes / 32` for NVFP4, `row_bytes / 128` for MXFP8),
// Block: `[256, 1, 1]`.
LF_KERNEL(ink2_moe_pack_b_tc, Ink2MoePackBArgs) {
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_bpref[513];
    __shared__ int32_t s_row[128];

    lf_pdl_wait();
    int tid = (int)threadIdx.x;
    int n_exp = a.n_experts;
    for (int e = tid; e <= n_exp; e += (int)blockDim.x) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int shift = a.chunk_shift; // 3 (N = 8), 5 (N = 32), or 7 (N = 128)
    int n_tile = 1 << shift;
    if (tid < 32) {
        int lane = tid;
        int running = 0;
        for (int base_e = 0; base_e < n_exp; base_e += 32) {
            int e = base_e + lane;
            int nb = (e < n_exp) ? ((s_off[e + 1] - s_off[e] + n_tile - 1) >> shift) : 0;
            int scan = nb;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int v = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) scan += v;
            }
            if (e < n_exp) s_bpref[e] = running + scan - nb;
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) s_bpref[n_exp] = running;
    }
    __syncthreads();

    int batch_idx = (int)blockIdx.x;
    int total_batches = s_bpref[n_exp];
    if (batch_idx >= total_batches) {
        lf_pdl_launch();
        return;
    }

    int lo = 0, hi = n_exp;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (s_bpref[mid] <= batch_idx) lo = mid;
        else hi = mid;
    }
    int eid = lo;
    int rem = batch_idx - s_bpref[eid];
    int base_pos = s_off[eid] + (rem << shift);
    int cnt = min(n_tile, s_off[eid + 1] - base_pos);

    if (tid < n_tile) {
        s_row[tid] = (tid < cnt) ? (a.dst2src[base_pos + tid] / a.top_k_div) : -1;
    }
    __syncthreads();

    if (a.is_mxfp8 == 0) {
        int n_steps = a.row_bytes >> 5;
        int ks = (int)blockIdx.y;
        if (ks < n_steps) {
            int64_t code_tile_bytes = (int64_t)n_tile * 32;
            int64_t batch_bytes = (int64_t)n_steps * (code_tile_bytes + 512);
            uint8_t* batch_base = a.dst_b + (int64_t)batch_idx * batch_bytes;
            uint8_t* dst_codes = batch_base + (int64_t)ks * code_tile_bytes;
            uint32_t* dst_sf = (uint32_t*)(batch_base + (int64_t)n_steps * code_tile_bytes + (int64_t)ks * 512);

            for (int u = tid; u < 2 * n_tile; u += (int)blockDim.x) {
                int n = u >> 1;
                int c = u & 1;
                int g = n >> 3;
                int j = n & 7;
                int r = s_row[n];
                uint4 val = (r >= 0)
                    ? *(const uint4*)(a.src_q + (int64_t)r * a.row_bytes + ks * 32 + c * 16)
                    : make_uint4(0, 0, 0, 0);
                *(uint4*)(dst_codes + g * 256 + c * 128 + j * 16) = val;
            }
            if (tid < 128) {
                int l = tid >> 2;
                int q = tid & 3;
                int n = (q << 5) | l;
                uint32_t sv = 0u;
                if (n < cnt) {
                    int r = s_row[n];
                    sv = *(const uint32_t*)(a.src_scale + (int64_t)r * a.scale_cols + ks * 4);
                }
                dst_sf[tid] = sv;
            }
        }
    } else {
        int n_groups = a.row_bytes >> 7;
        int kg = (int)blockIdx.y;
        if (kg < n_groups) {
            int64_t code_tile_bytes = (int64_t)n_tile * 32;
            int64_t batch_bytes = (int64_t)n_groups * (4 * code_tile_bytes + 512);
            uint8_t* batch_base = a.dst_b + (int64_t)batch_idx * batch_bytes;
            uint8_t* dst_codes = batch_base + (int64_t)(4 * kg) * code_tile_bytes;
            uint32_t* dst_sf = (uint32_t*)(batch_base + (int64_t)(4 * n_groups) * code_tile_bytes + (int64_t)kg * 512);

            for (int u = tid; u < 8 * n_tile; u += (int)blockDim.x) {
                int kb = u / (2 * n_tile);
                int rem_u = u % (2 * n_tile);
                int n = rem_u >> 1;
                int c = rem_u & 1;
                int g = n >> 3;
                int j = n & 7;
                int r = s_row[n];
                uint4 val = (r >= 0)
                    ? *(const uint4*)(a.src_q + (int64_t)r * a.row_bytes + kg * 128 + kb * 32 + c * 16)
                    : make_uint4(0, 0, 0, 0);
                *(uint4*)(dst_codes + kb * code_tile_bytes + g * 256 + c * 128 + j * 16) = val;
            }
            if (tid < 128) {
                int l = tid >> 2;
                int q = tid & 3;
                int n = (q << 5) | l;
                uint32_t sv = 0u;
                if (n < cnt) {
                    int r = s_row[n];
                    sv = *(const uint32_t*)(a.src_scale + (int64_t)r * a.scale_cols + kg * 4);
                }
                dst_sf[tid] = sv;
            }
        }
    }
    lf_pdl_launch();
}

// Single-launch MoE preparation for small-batch decode/verify (`tokens <= 16`, `n_experts <= 256`):
// `grid = [tokens + ceil(n_experts / 8), 1, 1], block = [256, 1, 1]`.
// - CTAs `0 .. tokens - 1` quantize `x[row]` into NVFP4 (`is_mxfp8 == 0`) or MXFP8 (`is_mxfp8 != 0`).
// - CTAs `tokens ..` run 8-expert/CTA BF16 router GEMV reusing `gate_w[e]` across all `tokens` rows;
//   the last retiring router CTA (`atomicAdd` on `expert_offsets[n_experts + 1]`, reset to `0`) runs
//   register-resident `topk8 + build_offsets` in place.
LF_KERNEL(ink2_moe_prep_fused, Ink2MoePrepFusedArgs) {
    lf_pdl_wait();
    const int blk = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    // 1. Activation quantization CTAs (`0 .. tokens - 1`)
    if (blk < a.tokens) {
        const int row = blk;
        const bf16_t* src = a.x + (int64_t)row * a.hidden;
        if (a.is_mxfp8 != 0) {
            const int n_blks = a.hidden >> 5;
            uint8_t* dst_q = a.x_q + (int64_t)row * a.hidden;
            uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
            const int wid_q = tid >> 5;
            const int lane_q = tid & 31;
            const int nwarps_q = (int)blockDim.x >> 5;
            for (int b = wid_q; b < n_blks; b += nwarps_q) {
                float val = lf_bf(__ldg(src + b * 32 + lane_q));
                float bmax = lf_warp_max(fabsf(val));
                uint8_t ue = 0;
                float inv = 0.f;
                if (bmax > 0.f) {
                    float p2 = lf_pow2ceil(fmaxf(bmax / 448.f, FLT_MIN));
                    ue = lf_e8m0_from_pow2(p2);
                    inv = 1.f / p2;
                }
                if (lane_q == 0) dst_s[b] = ue;
                dst_q[b * 32 + lane_q] = lf_e4m3_from_f32(val * inv);
            }
        } else {
            __shared__ float s_red_q[32];
            __shared__ float s_scales_q[3];
            float lmax = 0.f;
            if ((a.hidden & 7) == 0) {
                const uint4* s8 = (const uint4*)src;
                const int n8 = a.hidden >> 3;
                for (int i = tid; i < n8; i += (int)blockDim.x) {
                    uint4 u = s8[i];
                    const bf16_t* b = (const bf16_t*)&u;
#pragma unroll
                    for (int j = 0; j < 8; ++j) lmax = fmaxf(lmax, fabsf(lf_bf(b[j])));
                }
            } else {
                for (int c = tid; c < a.hidden; c += (int)blockDim.x) {
                    lmax = fmaxf(lmax, fabsf(lf_bf(src[c])));
                }
            }
            float amax = ink2_block_max(lmax, s_red_q);
            if (tid == 0) {
                a.x_amax[row] = amax;
                if (amax > 0.f) {
                    float enc = fminf(__fdiv_rn(1536.f, amax), FLT_MAX);
                    s_scales_q[0] = enc;
                    s_scales_q[1] = __fdiv_rn(1.f, enc);
                    s_scales_q[2] = __fmul_rn(amax, 1.f / 1536.f);
                } else {
                    s_scales_q[0] = 0.f;
                    s_scales_q[1] = 0.f;
                    s_scales_q[2] = 0.f;
                }
            }
            __syncthreads();

            float enc = s_scales_q[0], dec = s_scales_q[1], out_s = s_scales_q[2];
            const int n_blks = a.hidden / 16;
            uint64_t* dst_p = (uint64_t*)(a.x_q + (int64_t)row * (a.hidden / 2));
            uint8_t* dst_s = a.x_scale + (int64_t)row * n_blks;
            for (int b = tid; b < n_blks; b += (int)blockDim.x) {
                float v[16];
                const uint4* blk8 = (const uint4*)(src + b * 16);
                uint4 u0 = blk8[0], u1 = blk8[1];
                const bf16_t* b0 = (const bf16_t*)&u0;
                const bf16_t* b1 = (const bf16_t*)&u1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = lf_bf(b0[i]);
                    v[8 + i] = lf_bf(b1[i]);
                }
                uint64_t p64;
                uint8_t sc;
                ink2_quant_nvfp4_blk16_hoisted(v, amax, enc, dec, out_s, p64, sc);
                dst_p[b] = p64;
                dst_s[b] = sc;
            }
        }
        return;
    }

    // 2. Router GEMV CTAs (`blk >= a.tokens`): `tokens * ceil(n_experts / 8)` CTAs across all SMs!
    // Each CTA handles 1 `(tok, e_group_8)` slice (`136` CTAs total at `tokens = 8` -> 1 full wave on 148 SMs).
    const int rtr_blk = blk - a.tokens;
    const int e_groups = (a.n_experts + 7) >> 3;
    const int rtr_ctas = a.tokens * e_groups;
    if (rtr_blk >= rtr_ctas || a.tokens <= 0 || a.tokens > 16) return;

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h = a.hidden;
    const int rtr_tok = rtr_blk / e_groups;
    const int e_grp = rtr_blk % e_groups;
    const int e = e_grp * 8 + wid;
    volatile float* logits_vol = (volatile float*)a.logits_scratch;

    if (e < a.n_experts) {
        const bf16_t* xr = a.x + (int64_t)rtr_tok * h;
        const bf16_t* wr = a.gate_w + (int64_t)e * h;
        float acc = 0.f;
        if ((h & 7) == 0) {
            const uint4* x8 = (const uint4*)xr;
            const uint4* w8 = (const uint4*)wr;
            const int n8 = h >> 3;
#pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                uint4 xu = __ldg(x8 + i);
                uint4 wu = __ldg(w8 + i);
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc);
            }
        } else {
            for (int c = lane; c < h; c += 32) acc = fmaf(lf_bf(xr[c]), lf_bf(wr[c]), acc);
        }
        float s = lf_warp_sum(acc);
        if (lane == 0) logits_vol[(int64_t)rtr_tok * a.n_experts + e] = s;
    }

    __syncthreads();
    __threadfence();

    __shared__ int s_is_last;
    if (tid == 0) {
        int prev = atomicAdd(&a.expert_offsets[a.n_experts + 1], 1);
        if (prev + 1 == rtr_ctas) {
            a.expert_offsets[a.n_experts + 1] = 0;
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;

    // 3. Last retiring router CTA runs `topk8` + warp-scan `build_offsets` in place.
    __shared__ float s_sel[8][256];
    __shared__ float s_log[8][256];
    __shared__ int32_t s_counts[512];
    __shared__ int32_t s_cursor[512];

    for (int tok_base = 0; tok_base < a.tokens; tok_base += 8) {
        int tok = tok_base + wid;
        if (tok < a.tokens) {
            volatile const float* lf = logits_vol + (int64_t)tok * a.n_experts;
            int32_t* out_i = a.out_ids + (int64_t)tok * a.top_k;
            float* out_w = a.out_weights + (int64_t)tok * a.top_k;
            float lps[16];
            float max_lp = -FLT_MAX;

            if (a.n_experts <= 128) {
                float r_sel[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
                float r_log[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    int ex = lane + 32 * q;
                    if (ex < a.n_experts) {
                        float l = lf[ex];
                        r_log[q] = l;
                        r_sel[q] = 1.f / (1.f + expf(-l)) + (a.bias ? a.bias[ex] : 0.f);
                    }
                }
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        int ex = lane + 32 * q;
                        if (r_sel[q] > best_s || (r_sel[q] == best_s && ex < best_e)) {
                            best_s = r_sel[q];
                            best_e = ex;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    int win_lane = best_e & 31;
                    int win_q = best_e >> 5;
                    float my_win_log = (win_q == 0) ? r_log[0] : (win_q == 1 ? r_log[1] : (win_q == 2 ? r_log[2] : r_log[3]));
                    float x = __shfl_sync(0xffffffffu, my_win_log, win_lane);
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) out_i[k] = best_e;
                    if (lane == win_lane) {
                        if (win_q == 0) r_sel[0] = -FLT_MAX;
                        else if (win_q == 1) r_sel[1] = -FLT_MAX;
                        else if (win_q == 2) r_sel[2] = -FLT_MAX;
                        else r_sel[3] = -FLT_MAX;
                    }
                }
            } else {
                for (int ex = lane; ex < a.n_experts; ex += 32) {
                    float l = lf[ex];
                    float sig = 1.f / (1.f + expf(-l));
                    s_log[wid][ex] = l;
                    s_sel[wid][ex] = sig + (a.bias ? a.bias[ex] : 0.f);
                }
                __syncwarp();
                for (int k = 0; k < a.top_k; ++k) {
                    float best_s = -FLT_MAX;
                    int best_e = INT32_MAX;
                    for (int ex = lane; ex < a.n_experts; ex += 32) {
                        float sv = s_sel[wid][ex];
                        if (sv > best_s || (sv == best_s && ex < best_e)) {
                            best_s = sv;
                            best_e = ex;
                        }
                    }
#pragma unroll
                    for (int mask = 16; mask > 0; mask >>= 1) {
                        float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
                        int oe = __shfl_xor_sync(0xffffffffu, best_e, mask);
                        if (os > best_s || (os == best_s && oe < best_e)) {
                            best_s = os;
                            best_e = oe;
                        }
                    }
                    float x = s_log[wid][best_e];
                    float lp = fminf(x, 0.f) - log1pf(expf(-fabsf(x)));
                    lps[k] = lp;
                    max_lp = fmaxf(max_lp, lp);
                    if (lane == 0) {
                        out_i[k] = best_e;
                        s_sel[wid][best_e] = -FLT_MAX;
                    }
                    __syncwarp();
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int k = 0; k < a.top_k; ++k) {
                    lps[k] = expf(lps[k] - max_lp);
                    sum += lps[k];
                }
                float inv = a.route_scale / sum;
                for (int k = 0; k < a.top_k; ++k) {
                    out_w[k] = lps[k] * inv;
                }
            }
        }
        __syncthreads();
    }

    const int total_pairs = a.tokens * a.top_k;
    for (int ex = tid; ex < a.n_experts; ex += (int)blockDim.x) s_counts[ex] = 0;
    __syncthreads();
    for (int i = tid; i < total_pairs; i += (int)blockDim.x) {
        int ex = a.out_ids[i];
        if (ex >= 0 && ex < a.n_experts) atomicAdd(&s_counts[ex], 1);
    }
    __syncthreads();
    if (wid == 0) {
        int running = 0;
        for (int base_e = 0; base_e < a.n_experts; base_e += 32) {
            int ex = base_e + lane;
            int cnt = (ex < a.n_experts) ? s_counts[ex] : 0;
            int scan = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            int excl = running + scan - cnt;
            if (ex < a.n_experts) {
                a.expert_offsets[ex] = excl;
                s_cursor[ex] = excl;
            }
            running += __shfl_sync(0xffffffffu, scan, 31);
        }
        if (lane == 0) {
            a.expert_offsets[a.n_experts] = running;
        }
    }
    __syncthreads();
    for (int i = tid; i < total_pairs; i += (int)blockDim.x) {
        int ex = a.out_ids[i];
        if (ex >= 0 && ex < a.n_experts) {
            int pos = atomicAdd(&s_cursor[ex], 1);
            a.dst2src[pos] = i;
        }
    }
    lf_pdl_launch();
}
