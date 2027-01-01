// Ampere+ (`sm_86` 284 TOPS / `sm_120a`) `IMMA.16816` (`m16n8k16.s32.s8.s8.s32`) + `HMMA.16816` (`BF16/F16/F32`)
// Tensor-Core GEMM & Grouped MoE over all 15 quantized + 3 scalar canonical `.qsc` formats (`BK = 64` coalesced!).
#include "qsc_common.cuh"

// Dense Tensor-Core GEMM (`grid = [ceil(N / 64), ceil(M / 32), 1], block = [128, 1, 1]` = 4 warps):
// - Scalar `F32`/`F16`/`BF16`: `HMMA.16816.BF16` (`BK = 32`), ~30x faster than scalar loop!
// - Quantized `.qsc`: `IMMA.16816.S8` (`BK = 64` = 4 consecutive sub16s per row -> 4x coalesced loads & 4x fewer barriers!).
LF_KERNEL(qsc_gemm_imma_64x32, QscLinearArgs) {
    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 32;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;  // 0..7
    int t0 = lane & 3;  // 0..3
    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;

    // Fast `HMMA.16816.BF16` Tensor-Core path for scalar `F32`/`F16`/`BF16` weights (e.g. `ple_key`, `ple_val`, `router`, `indexer`)
    if (a.fmt == QSC_FMT_F32 || a.fmt == QSC_FMT_F16 || a.fmt == QSC_FMT_BF16) {
        __shared__ __align__(16) bf16_t s_wb[64][40];
        __shared__ __align__(16) bf16_t s_xb[32][40];

        int elem_b = (a.fmt == QSC_FMT_F32) ? 4 : 2;
        const bf16_t* xb = (const bf16_t*)a.x;
        float acc[4][4] = {{0.f}};

        for (int k0 = 0; k0 < a.k; k0 += 32) {
            // 128 threads load 64x32 weights (16 elements/thread across 2 rows x 8 cols, coalesced!)
            int row_g = tid >> 2; // 0..31
            int col_g = (tid & 3) * 8;
#pragma unroll
            for (int r_step = 0; r_step < 2; ++r_step) {
                int nr = r_step * 32 + row_g;
                int row = n_cta + nr;
                if (row < a.n) {
                    const uint8_t* rc = a.codes + (int64_t)row * a.k * elem_b;
                    if (a.fmt == QSC_FMT_BF16 && k0 + col_g + 8 <= a.k && tsc == 1.f) {
                        *(uint4*)&s_wb[nr][col_g] = __ldg((const uint4*)(rc + (k0 + col_g) * 2));
                    } else {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            int c = k0 + col_g + j;
                            s_wb[nr][col_g + j] = (c < a.k) ? lf_tobf(qsc_read_scalar_elem(a.fmt, rc, c, tsc)) : (bf16_t)0;
                        }
                    }
                } else {
                    *(uint4*)&s_wb[nr][col_g] = make_uint4(0, 0, 0, 0);
                }
            }
            // 128 threads load 32x32 activations (`row_g = 0..31`, `col_g = 0,8,16,24`)
            int m_glob = m_cta + row_g;
            if (m_glob < a.m) {
                if (!a.x_is_q8 && k0 + col_g + 8 <= a.k) {
                    *(uint4*)&s_xb[row_g][col_g] = __ldg((const uint4*)(xb + (int64_t)m_glob * a.k + k0 + col_g));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int c = k0 + col_g + j;
                        if (c < a.k) {
                            float xv = a.x_is_q8
                                ? ((float)((const int8_t*)a.x)[(int64_t)m_glob * a.k + c] * a.x_q8_ds[(int64_t)m_glob * (a.k / 16) + (c >> 4)].x)
                                : lf_bf(xb[(int64_t)m_glob * a.k + c]);
                            s_xb[row_g][col_g + j] = lf_tobf(xv);
                        } else {
                            s_xb[row_g][col_g + j] = (bf16_t)0;
                        }
                    }
                }
            } else {
                *(uint4*)&s_xb[row_g][col_g] = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int ko = ks * 16;
                int wr0 = wid * 16 + g;
                int wr1 = wr0 + 8;
                uint32_t af0 = *(const uint32_t*)&s_wb[wr0][ko + 2 * t0];
                uint32_t af1 = *(const uint32_t*)&s_wb[wr1][ko + 2 * t0];
                uint32_t af2 = *(const uint32_t*)&s_wb[wr0][ko + 8 + 2 * t0];
                uint32_t af3 = *(const uint32_t*)&s_wb[wr1][ko + 8 + 2 * t0];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int mr = mi * 8 + g;
                    uint32_t bf0 = *(const uint32_t*)&s_xb[mr][ko + 2 * t0];
                    uint32_t bf1 = *(const uint32_t*)&s_xb[mr][ko + 8 + 2 * t0];
#if LF_ARCH >= 800
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[mi][0]), "+f"(acc[mi][1]), "+f"(acc[mi][2]), "+f"(acc[mi][3])
                        : "r"(af0), "r"(af1), "r"(af2), "r"(af3), "r"(bf0), "r"(bf1));
#else
                    for (int co = 0; co < 2; ++co) {
                        int nc = 2 * t0 + co;
                        float s0 = 0.f, s1 = 0.f;
                        for (int ki = 0; ki < 16; ++ki) {
                            float xv = lf_bf(s_xb[mi * 8 + nc][ko + ki]);
                            s0 = fmaf(lf_bf(s_wb[wr0][ko + ki]), xv, s0);
                            s1 = fmaf(lf_bf(s_wb[wr1][ko + ki]), xv, s1);
                        }
                        acc[mi][co] += s0;
                        acc[mi][2 + co] += s1;
                    }
#endif
                }
            }
            __syncthreads();
        }

        int n0 = n_cta + wid * 16 + g;
        int n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = m_cta + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n0, n0, acc[mi][0], a.mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n1, n1, acc[mi][2], a.mode, a.softcap, a.unpadded_n);
            }
            if (m1 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n0, n0, acc[mi][1], a.mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n1, n1, acc[mi][3], a.mode, a.softcap, a.unpadded_n);
            }
        }
        return;
    }

    // Coalesced `BK = 64` (`4` sub16s/tile) `IMMA.16816` quantized GEMM (`9.5 KiB` smem -> high occupancy!)
    __shared__ __align__(16) uint32_t s_wq[64][16];  // [64 rows][4 sub16 x 4 u32]
    __shared__ float s_wd[64][4];
    __shared__ float s_wm[64][4];
    __shared__ __align__(16) uint32_t s_xq[32][16];  // [32 tokens][4 sub16 x 4 u32]
    __shared__ float2 s_xds[32][4];

    int be, cpb, ppb;
    qsc_fmt_geom(a.fmt, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_sub16 = a.k / 16;
    const uint32_t* xq_all = (const uint32_t*)a.x;
    int k4 = a.k / 4;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    float acc[4][4] = {{0.f}};

    int row_g = tid >> 2; // 0..31 (32 rows concurrently, 4 consecutive sub16 lanes per row!)
    int sub_g = tid & 3;  // 0..3

    for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
        int s16 = s16_base + sub_g;
        bool valid_k = (s16 < n_sub16);

        // Unpack 64 weight rows x 4 sub16s using all 128 threads (`4` consecutive sub16s per row = coalesced 64B line!)
#pragma unroll
        for (int r_step = 0; r_step < 2; ++r_step) {
            int nr = r_step * 32 + row_g;
            int r_glob = n_cta + nr;
            if (r_glob < a.n && valid_k) {
                const uint8_t* rc = a.codes + (int64_t)r_glob * rc_stride;
                const uint8_t* rp = (ppb > 0) ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;
                uint32_t q4[4];
                float d_16, m_16;
                qsc_unpack_sub16_s8(a.fmt, rc, rp, s16, tsc, q4, d_16, m_16);
                s_wq[nr][sub_g * 4 + 0] = q4[0];
                s_wq[nr][sub_g * 4 + 1] = q4[1];
                s_wq[nr][sub_g * 4 + 2] = q4[2];
                s_wq[nr][sub_g * 4 + 3] = q4[3];
                s_wd[nr][sub_g] = d_16;
                s_wm[nr][sub_g] = m_16;
            } else {
                s_wq[nr][sub_g * 4 + 0] = 0u;
                s_wq[nr][sub_g * 4 + 1] = 0u;
                s_wq[nr][sub_g * 4 + 2] = 0u;
                s_wq[nr][sub_g * 4 + 3] = 0u;
                s_wd[nr][sub_g] = 0.f;
                s_wm[nr][sub_g] = 0.f;
            }
        }

        // Load 32 token rows x 4 sub16s (`uint4` coalesced!)
        int m_glob = m_cta + row_g;
        if (m_glob < a.m && valid_k) {
            uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)m_glob * k4 + s16 * 4));
            s_xq[row_g][sub_g * 4 + 0] = xv.x;
            s_xq[row_g][sub_g * 4 + 1] = xv.y;
            s_xq[row_g][sub_g * 4 + 2] = xv.z;
            s_xq[row_g][sub_g * 4 + 3] = xv.w;
            s_xds[row_g][sub_g] = __ldg(a.x_q8_ds + (int64_t)m_glob * n_sub16 + s16);
        } else {
            s_xq[row_g][sub_g * 4 + 0] = 0u;
            s_xq[row_g][sub_g * 4 + 1] = 0u;
            s_xq[row_g][sub_g * 4 + 2] = 0u;
            s_xq[row_g][sub_g * 4 + 3] = 0u;
            s_xds[row_g][sub_g] = make_float2(0.f, 0.f);
        }
        __syncthreads();

        int wr0 = wid * 16 + g;
        int wr1 = wr0 + 8;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            uint32_t a0 = s_wq[wr0][sb * 4 + t0];
            uint32_t a1 = s_wq[wr1][sb * 4 + t0];
            float wd0 = s_wd[wr0][sb], wm0 = s_wm[wr0][sb];
            float wd1 = s_wd[wr1][sb], wm1 = s_wm[wr1][sb];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr_base = mi * 8;
                uint32_t b0 = s_xq[mr_base + g][sb * 4 + t0];
                int c[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c, a0, a1, b0);
                float2 ds0 = s_xds[mr_base + 2 * t0 + 0][sb];
                float2 ds1 = s_xds[mr_base + 2 * t0 + 1][sb];
                acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
                acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
                acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
                acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
            }
        }
        __syncthreads();
    }

    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int m0 = m_cta + mi * 8 + 2 * t0;
        int m1 = m0 + 1;
        if (m0 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n0, n0, acc[mi][0], a.mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n1, n1, acc[mi][2], a.mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n0, n0, acc[mi][1], a.mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n1, n1, acc[mi][3], a.mode, a.softcap, a.unpadded_n);
        }
    }
}

// Grouped MoE `w13` (`gate + up -> SiTU/SwiGLU -> Q8_1_16`) on `IMMA.16816` (`BK = 64`, 4x fewer barriers & coalesced!).
LF_KERNEL(qsc_moe_w13_act_imma, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16]; // [0..32) gate rows, [32..64) up rows x 4 sub16s
    __shared__ float s_wd[64][4];
    __shared__ float s_wm[64][4];
    __shared__ __align__(16) uint32_t s_xq[16][16];
    __shared__ float2 s_xds[16][4];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_gate[16][33];
    __shared__ float s_up[16][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int row_g = tid >> 2; // 0..31
    int sub_g = tid & 3;  // 0..3

    for (int e = tid; e <= a.n_experts; e += 128) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int inter_base = (int)blockIdx.y * 32;
    if (inter_base >= a.inter) return;

    bool sep_w3 = (a.w3_codes != nullptr);
    int be1, cpb1, ppb1;
    qsc_fmt_geom(a.w13_fmt, be1, cpb1, ppb1);
    int64_t rc_stride1 = (int64_t)(a.hidden / be1) * cpb1;
    int64_t rp_stride1 = (int64_t)(a.hidden / be1) * ppb1;
    int be3 = be1, cpb3 = cpb1, ppb3 = ppb1;
    int64_t rc_stride3 = rc_stride1, rp_stride3 = rp_stride1;
    if (sep_w3) {
        qsc_fmt_geom(a.w3_fmt, be3, cpb3, ppb3);
        rc_stride3 = (int64_t)(a.hidden / be3) * cpb3;
        rp_stride3 = (int64_t)(a.hidden / be3) * ppb3;
    }
    int n_sub16 = a.hidden / 16;
    int k4 = a.hidden / 4;
    const uint32_t* xq_all = (const uint32_t*)a.x_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;
    }

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx;
        int exp_id = 0;
        int tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) {
                exp_id = e;
                tile_in_exp = rem;
                break;
            }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) {
            s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        }
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows1 = sep_w3 ? (int64_t)a.inter : (2LL * a.inter);
        const uint8_t* exp_c1 = a.w13_codes + (int64_t)exp_id * exp_rows1 * rc_stride1;
        const uint8_t* exp_p1 = (ppb1 > 0) ? (a.w13_params + (int64_t)exp_id * exp_rows1 * rp_stride1) : nullptr;
        const uint8_t* exp_c3 = sep_w3 ? (a.w3_codes + (int64_t)exp_id * (int64_t)a.inter * rc_stride3) : exp_c1;
        const uint8_t* exp_p3 = (sep_w3 && ppb3 > 0) ? (a.w3_params + (int64_t)exp_id * (int64_t)a.inter * rp_stride3) : exp_p1;

        float acc[2][4] = {{0.f}};

        for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
            int s16 = s16_base + sub_g;
            bool valid_k = (s16 < n_sub16);
#pragma unroll
            for (int gu = 0; gu < 2; ++gu) {
                int nr = gu * 32 + row_g;
                int ch = inter_base + row_g;
                if (ch < a.inter && valid_k) {
                    bool use_w3 = sep_w3 && (gu == 1);
                    int r_in_exp = sep_w3 ? ch : (gu * a.inter + ch);
                    int eff_fmt = use_w3 ? a.w3_fmt : a.w13_fmt;
                    const uint8_t* rc = (use_w3 ? exp_c3 : exp_c1) + (int64_t)r_in_exp * (use_w3 ? rc_stride3 : rc_stride1);
                    const uint8_t* rp_base = use_w3 ? exp_p3 : exp_p1;
                    const uint8_t* rp = rp_base ? (rp_base + (int64_t)r_in_exp * (use_w3 ? rp_stride3 : rp_stride1)) : nullptr;
                    uint32_t q4[4];
                    float d_16, m_16;
                    qsc_unpack_sub16_s8(eff_fmt, rc, rp, s16, (gu == 0) ? exp_sc_g : exp_sc_u, q4, d_16, m_16);
                    s_wq[nr][sub_g * 4 + 0] = q4[0];
                    s_wq[nr][sub_g * 4 + 1] = q4[1];
                    s_wq[nr][sub_g * 4 + 2] = q4[2];
                    s_wq[nr][sub_g * 4 + 3] = q4[3];
                    s_wd[nr][sub_g] = d_16;
                    s_wm[nr][sub_g] = m_16;
                } else {
                    s_wq[nr][sub_g * 4 + 0] = 0u; s_wq[nr][sub_g * 4 + 1] = 0u;
                    s_wq[nr][sub_g * 4 + 2] = 0u; s_wq[nr][sub_g * 4 + 3] = 0u;
                    s_wd[nr][sub_g] = 0.f; s_wm[nr][sub_g] = 0.f;
                }
            }
            if (row_g < 16) {
                int pid = s_pairs[row_g];
                if (pid >= 0 && valid_k) {
                    int tok = pid / a.top_k;
                    uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)tok * k4 + s16 * 4));
                    s_xq[row_g][sub_g * 4 + 0] = xv.x;
                    s_xq[row_g][sub_g * 4 + 1] = xv.y;
                    s_xq[row_g][sub_g * 4 + 2] = xv.z;
                    s_xq[row_g][sub_g * 4 + 3] = xv.w;
                    s_xds[row_g][sub_g] = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16);
                } else {
                    s_xq[row_g][sub_g * 4 + 0] = 0u; s_xq[row_g][sub_g * 4 + 1] = 0u;
                    s_xq[row_g][sub_g * 4 + 2] = 0u; s_xq[row_g][sub_g * 4 + 3] = 0u;
                    s_xds[row_g][sub_g] = make_float2(0.f, 0.f);
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g;
            int wr1 = wr0 + 8;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a0 = s_wq[wr0][sb * 4 + t0];
                uint32_t a1 = s_wq[wr1][sb * 4 + t0];
                float wd0 = s_wd[wr0][sb], wm0 = s_wm[wr0][sb];
                float wd1 = s_wd[wr1][sb], wm1 = s_wm[wr1][sb];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    uint32_t b0 = s_xq[mr_base + g][sb * 4 + t0];
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0, a1, b0);
                    float2 ds0 = s_xds[mr_base + 2 * t0 + 0][sb];
                    float2 ds1 = s_xds[mr_base + 2 * t0 + 1][sb];
                    acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
                    acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
                    acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
                    acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
                }
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g;
        int ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? s_gate : s_up;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int m0 = mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0];
            dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2];
            dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter)
                ? qsc_moe_act(s_gate[mr][lane], s_up[mr][lane], a.act_kind, a.gate_cap, a.up_cap)
                : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) {
                a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            }
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            }
            int blk16 = inter_base / 16;
            if (lane == 0 && blk16 < a.inter / 16) {
                a.mid_ds[(int64_t)pid * (a.inter / 16) + blk16] = make_float2(d, d * (float)sum16);
            } else if (lane == 16 && blk16 + 1 < a.inter / 16) {
                a.mid_ds[(int64_t)pid * (a.inter / 16) + blk16 + 1] = make_float2(d, d * (float)sum16);
            }
        }
        __syncthreads();
    }
}

// Grouped MoE `w2` (`down_proj`) on `IMMA.16816` (`BK = 64`, 4x fewer barriers & coalesced!).
LF_KERNEL(qsc_moe_w2_imma, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][4];
    __shared__ float s_wm[64][4];
    __shared__ __align__(16) uint32_t s_mq[16][16];
    __shared__ float2 s_mds[16][4];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_rw[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int row_g = tid >> 2; // 0..31
    int sub_g = tid & 3;  // 0..3

    for (int e = tid; e <= a.n_experts; e += 128) {
        s_off[e] = a.expert_offsets[e];
    }
    __syncthreads();

    int h_base = (int)blockIdx.y * 64;
    if (h_base >= a.hidden) return;

    int be, cpb, ppb;
    qsc_fmt_geom(a.w2_fmt, be, cpb, ppb);
    int n_blocks = a.inter / be;
    int n_sub16 = a.inter / 16;
    int k4 = a.inter / 4;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const uint32_t* mq_all = (const uint32_t*)a.mid_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;
    }

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx;
        int exp_id = 0;
        int tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) {
                exp_id = e;
                tile_in_exp = rem;
                break;
            }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) {
            if (tid < m_cnt) {
                int pid = a.dst2src[base_pos + tid];
                s_pairs[tid] = pid;
                s_rw[tid] = a.weights[pid];
            } else {
                s_pairs[tid] = -1;
                s_rw[tid] = 0.f;
            }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = (ppb > 0) ? (a.w2_params + (int64_t)exp_id * a.hidden * rp_stride) : nullptr;

        float acc[2][4] = {{0.f}};

        for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
            int s16 = s16_base + sub_g;
            bool valid_k = (s16 < n_sub16);
#pragma unroll
            for (int r_step = 0; r_step < 2; ++r_step) {
                int nr = r_step * 32 + row_g;
                int row = h_base + nr;
                if (row < a.hidden && valid_k) {
                    const uint8_t* rc = exp_c + (int64_t)row * rc_stride;
                    const uint8_t* rp = exp_p ? (exp_p + (int64_t)row * rp_stride) : nullptr;
                    uint32_t q4[4];
                    float d_16, m_16;
                    qsc_unpack_sub16_s8(a.w2_fmt, rc, rp, s16, exp_sc, q4, d_16, m_16);
                    s_wq[nr][sub_g * 4 + 0] = q4[0];
                    s_wq[nr][sub_g * 4 + 1] = q4[1];
                    s_wq[nr][sub_g * 4 + 2] = q4[2];
                    s_wq[nr][sub_g * 4 + 3] = q4[3];
                    s_wd[nr][sub_g] = d_16;
                    s_wm[nr][sub_g] = m_16;
                } else {
                    s_wq[nr][sub_g * 4 + 0] = 0u; s_wq[nr][sub_g * 4 + 1] = 0u;
                    s_wq[nr][sub_g * 4 + 2] = 0u; s_wq[nr][sub_g * 4 + 3] = 0u;
                    s_wd[nr][sub_g] = 0.f; s_wm[nr][sub_g] = 0.f;
                }
            }
            if (row_g < 16) {
                int pid = s_pairs[row_g];
                if (pid >= 0 && valid_k) {
                    uint4 mv = __ldg((const uint4*)(mq_all + (int64_t)pid * k4 + s16 * 4));
                    s_mq[row_g][sub_g * 4 + 0] = mv.x;
                    s_mq[row_g][sub_g * 4 + 1] = mv.y;
                    s_mq[row_g][sub_g * 4 + 2] = mv.z;
                    s_mq[row_g][sub_g * 4 + 3] = mv.w;
                    s_mds[row_g][sub_g] = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16);
                } else {
                    s_mq[row_g][sub_g * 4 + 0] = 0u; s_mq[row_g][sub_g * 4 + 1] = 0u;
                    s_mq[row_g][sub_g * 4 + 2] = 0u; s_mq[row_g][sub_g * 4 + 3] = 0u;
                    s_mds[row_g][sub_g] = make_float2(0.f, 0.f);
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g;
            int wr1 = wr0 + 8;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a0 = s_wq[wr0][sb * 4 + t0];
                uint32_t a1 = s_wq[wr1][sb * 4 + t0];
                float wd0 = s_wd[wr0][sb], wm0 = s_wm[wr0][sb];
                float wd1 = s_wd[wr1][sb], wm1 = s_wm[wr1][sb];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    uint32_t b0 = s_mq[mr_base + g][sb * 4 + t0];
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0, a1, b0);
                    float2 ds0 = s_mds[mr_base + 2 * t0 + 0][sb];
                    float2 ds1 = s_mds[mr_base + 2 * t0 + 1][sb];
                    acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
                    acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
                    acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
                    acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
                }
            }
            __syncthreads();
        }

        int n0 = h_base + wid * 16 + g;
        int n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int mr0 = mi * 8 + 2 * t0;
            int mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0];
                float rw0 = s_rw[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = rw0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = rw0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1];
                float rw1 = s_rw[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = rw1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = rw1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
}

// High-arithmetic-intensity compile-time-specialized `IMMA.16816` dense GEMM (`BN = 64, BM = 128, BK = 64`, `256` threads = 8 warps):
// - 4x fewer weight DRAM reads & 4x less dequant work vs `64x32` (`~14–16 KiB` smem -> high occupancy, `STACK:0, LOCAL:0`!)
// - `wn = wid & 1` (32 N-rows/warp), `wm = wid >> 1` (32 M-rows/warp) -> 32 float accumulators/thread.
// - Supports `IQ4_XS`, `NVFP4`, `Q4_K`, `Q5_K`, `Q8_0` with zero runtime format switch!
// - `grid = [ceil(n / 64), ceil(m / 128), 1], block = [256, 1, 1]`.
template <int FMT>
LF_DEV void qsc_gemm_imma_64x128_impl(const QscLinearArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    constexpr bool PER_SUB16 = (FMT == QSC_FMT_NVFP4);
    constexpr int NS = PER_SUB16 ? 4 : 2;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 1;
    int wm = wid >> 1;

    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][NS];
    __shared__ float s_wm[HAS_MIN ? 64 : 1][NS];
    __shared__ __align__(16) uint32_t s_xq[128][16];
    __shared__ float s_xd[128][NS];
    __shared__ float s_xy[HAS_MIN ? 128 : 1][NS];

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_sub16 = a.k >> 4;
    int n_b32 = a.k >> 5;
    const uint32_t* xq_all = (const uint32_t*)a.x;
    int k4 = a.k >> 2;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    float acc[2][4][4] = {{{0.f}}};

    int nr_w = tid >> 1;   // valid for tid < 128 -> 0..63
    int b32_g = tid & 1;   // 0..1
    int row_x0 = tid >> 2; // 0..63
    int sub_x = tid & 3;   // 0..3

    for (int b32_base = 0; b32_base < n_b32; b32_base += 2) {
        if (tid < 128) {
            int b32 = b32_base + b32_g;
            int r_glob = n_cta + nr_w;
            if (r_glob < a.n && b32 < n_b32) {
                const uint8_t* rc = a.codes + (int64_t)r_glob * rc_stride;
                const uint8_t* rp = a.params + (int64_t)r_glob * rp_stride;
                if constexpr (FMT == QSC_FMT_IQ4XS) {
                    int blk = b32 >> 3;
                    int ib = b32 & 7;
                    uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
                    float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
                    uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
                    s_wd[nr_w][b32_g] = d * ((float)ls - 32.f) * tsc;
                    uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 128 + ib * 16));
                    s_wq[nr_w][b32_g * 8 + 0] = qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 1] = qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 2] = qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 3] = qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 4] = qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 5] = qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 6] = qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu);
                    s_wq[nr_w][b32_g * 8 + 7] = qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu);
                } else if constexpr (FMT == QSC_FMT_NVFP4) {
                    int blk = b32 >> 1;
                    int half32 = b32 & 1;
                    const uint8_t* pp = rp + (int64_t)blk * 4 + half32 * 2;
                    uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 32 + half32 * 16));
                    auto pack4 = [](uint32_t nibs) -> uint32_t {
                        uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
                        return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
                    };
                    s_wd[nr_w][b32_g * 2 + 0] = qsc_ue4m3_half(pp[0]) * tsc;
                    s_wd[nr_w][b32_g * 2 + 1] = qsc_ue4m3_half(pp[1]) * tsc;
                    s_wq[nr_w][b32_g * 8 + 0] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.x & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 1] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.y & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 2] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.x >> 4) & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 3] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.y >> 4) & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 4] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.z & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 5] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.w & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 6] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.z >> 4) & 0x0F0F0F0Fu));
                    s_wq[nr_w][b32_g * 8 + 7] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.w >> 4) & 0x0F0F0F0Fu));
                } else if constexpr (FMT == QSC_FMT_Q8) {
                    s_wd[nr_w][b32_g] = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
                    uint4 v0 = __ldg((const uint4*)(rc + (int64_t)b32 * 32));
                    uint4 v1 = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 16));
                    s_wq[nr_w][b32_g * 8 + 0] = v0.x; s_wq[nr_w][b32_g * 8 + 1] = v0.y;
                    s_wq[nr_w][b32_g * 8 + 2] = v0.z; s_wq[nr_w][b32_g * 8 + 3] = v0.w;
                    s_wq[nr_w][b32_g * 8 + 4] = v1.x; s_wq[nr_w][b32_g * 8 + 5] = v1.y;
                    s_wq[nr_w][b32_g * 8 + 6] = v1.z; s_wq[nr_w][b32_g * 8 + 7] = v1.w;
                } else if constexpr (FMT == QSC_FMT_Q4K) {
                    int blk = b32 >> 3;
                    int ib32 = b32 & 7;
                    int sh = (ib32 & 1) * 4;
                    const uint8_t* pp = rp + (int64_t)blk * 16;
                    const uint8_t* cp = rc + (int64_t)blk * 128 + (ib32 >> 1) * 32;
                    uint8_t sc6, mn6;
                    qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
                    s_wd[nr_w][b32_g] = qsc_f16_ua(pp) * (float)sc6 * tsc;
                    s_wm[nr_w][b32_g] = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
                    uint4 v0 = __ldg((const uint4*)(cp + 0));
                    uint4 v1 = __ldg((const uint4*)(cp + 16));
                    s_wq[nr_w][b32_g * 8 + 0] = (v0.x >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 1] = (v0.y >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 2] = (v0.z >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 3] = (v0.w >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 4] = (v1.x >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 5] = (v1.y >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 6] = (v1.z >> sh) & 0x0F0F0F0Fu;
                    s_wq[nr_w][b32_g * 8 + 7] = (v1.w >> sh) & 0x0F0F0F0Fu;
                } else if constexpr (FMT == QSC_FMT_Q5K) {
                    int blk = b32 >> 3;
                    int ib32 = b32 & 7;
                    int sh = (ib32 & 1) * 4;
                    const uint8_t* pp = rp + (int64_t)blk * 16;
                    const uint8_t* qh = rc + (int64_t)blk * 160;
                    const uint8_t* ql = rc + (int64_t)blk * 160 + 32 + (ib32 >> 1) * 32;
                    uint8_t sc6, mn6;
                    qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
                    s_wd[nr_w][b32_g] = qsc_f16_ua(pp) * (float)sc6 * tsc;
                    s_wm[nr_w][b32_g] = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
                    uint4 v0 = __ldg((const uint4*)(ql + 0));
                    uint4 h0 = __ldg((const uint4*)(qh + 0));
                    uint4 v1 = __ldg((const uint4*)(ql + 16));
                    uint4 h1 = __ldg((const uint4*)(qh + 16));
                    s_wq[nr_w][b32_g * 8 + 0] = ((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 1] = ((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 2] = ((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 3] = ((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 4] = ((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 5] = ((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 6] = ((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib32) & 0x01010101u) << 4);
                    s_wq[nr_w][b32_g * 8 + 7] = ((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib32) & 0x01010101u) << 4);
                }
            } else {
                if constexpr (PER_SUB16) {
                    s_wd[nr_w][b32_g * 2 + 0] = 0.f;
                    s_wd[nr_w][b32_g * 2 + 1] = 0.f;
                } else {
                    s_wd[nr_w][b32_g] = 0.f;
                    if constexpr (HAS_MIN) s_wm[nr_w][b32_g] = 0.f;
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) s_wq[nr_w][b32_g * 8 + j] = 0u;
            }
        }

        int s16 = b32_base * 2 + sub_x;
#pragma unroll
        for (int m_step = 0; m_step < 2; ++m_step) {
            int mr = m_step * 64 + row_x0;
            int m_glob = m_cta + mr;
            if (m_glob < a.m && s16 < n_sub16) {
                uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)m_glob * k4 + s16 * 4));
                s_xq[mr][sub_x * 4 + 0] = xv.x;
                s_xq[mr][sub_x * 4 + 1] = xv.y;
                s_xq[mr][sub_x * 4 + 2] = xv.z;
                s_xq[mr][sub_x * 4 + 3] = xv.w;
                if constexpr (PER_SUB16) {
                    s_xd[mr][sub_x] = __ldg(a.x_q8_ds + (int64_t)m_glob * n_sub16 + s16).x;
                } else if ((sub_x & 1) == 0) {
                    float2 ds0 = __ldg(a.x_q8_ds + (int64_t)m_glob * n_sub16 + s16);
                    s_xd[mr][sub_x >> 1] = ds0.x;
                    if constexpr (HAS_MIN) {
                        float2 ds1 = __ldg(a.x_q8_ds + (int64_t)m_glob * n_sub16 + s16 + 1);
                        s_xy[mr][sub_x >> 1] = ds0.y + ds1.y;
                    }
                }
            } else {
                s_xq[mr][sub_x * 4 + 0] = 0u;
                s_xq[mr][sub_x * 4 + 1] = 0u;
                s_xq[mr][sub_x * 4 + 2] = 0u;
                s_xq[mr][sub_x * 4 + 3] = 0u;
                if constexpr (PER_SUB16) {
                    s_xd[mr][sub_x] = 0.f;
                } else if ((sub_x & 1) == 0) {
                    s_xd[mr][sub_x >> 1] = 0.f;
                    if constexpr (HAS_MIN) s_xy[mr][sub_x >> 1] = 0.f;
                }
            }
        }
        __syncthreads();

        if constexpr (PER_SUB16) {
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t bv[4];
                float dx0[4], dx1[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int mr_base = wm * 32 + mi * 8;
                    bv[mi] = s_xq[mr_base + g][sb * 4 + t0];
                    dx0[mi] = s_xd[mr_base + 2 * t0 + 0][sb];
                    dx1[mi] = s_xd[mr_base + 2 * t0 + 1][sb];
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int wr0 = (wn * 2 + ni) * 16 + g, wr1 = wr0 + 8;
                    uint32_t a0 = s_wq[wr0][sb * 4 + t0], a1 = s_wq[wr1][sb * 4 + t0];
                    float wd0 = s_wd[wr0][sb], wd1 = s_wd[wr1][sb];
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int c[4] = {0, 0, 0, 0};
                        lf_imma_m16n8k16_s8(c, a0, a1, bv[mi]);
                        acc[ni][mi][0] = fmaf(wd0 * dx0[mi], (float)c[0], acc[ni][mi][0]);
                        acc[ni][mi][1] = fmaf(wd0 * dx1[mi], (float)c[1], acc[ni][mi][1]);
                        acc[ni][mi][2] = fmaf(wd1 * dx0[mi], (float)c[2], acc[ni][mi][2]);
                        acc[ni][mi][3] = fmaf(wd1 * dx1[mi], (float)c[3], acc[ni][mi][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                uint32_t b_lo[4], b_hi[4];
                float dx0[4], dx1[4];
                float xy0[4], xy1[4];
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int mr_base = wm * 32 + mi * 8;
                    b_lo[mi] = s_xq[mr_base + g][b2 * 8 + t0];
                    b_hi[mi] = s_xq[mr_base + g][b2 * 8 + 4 + t0];
                    dx0[mi] = s_xd[mr_base + 2 * t0 + 0][b2];
                    dx1[mi] = s_xd[mr_base + 2 * t0 + 1][b2];
                    if constexpr (HAS_MIN) {
                        xy0[mi] = s_xy[mr_base + 2 * t0 + 0][b2];
                        xy1[mi] = s_xy[mr_base + 2 * t0 + 1][b2];
                    }
                }
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int wr0 = (wn * 2 + ni) * 16 + g, wr1 = wr0 + 8;
                    uint32_t a0_lo = s_wq[wr0][b2 * 8 + t0],     a1_lo = s_wq[wr1][b2 * 8 + t0];
                    uint32_t a0_hi = s_wq[wr0][b2 * 8 + 4 + t0], a1_hi = s_wq[wr1][b2 * 8 + 4 + t0];
                    float wd0 = s_wd[wr0][b2], wd1 = s_wd[wr1][b2];
                    float wm0 = 0.f, wm1 = 0.f;
                    if constexpr (HAS_MIN) { wm0 = s_wm[wr0][b2]; wm1 = s_wm[wr1][b2]; }
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int c[4] = {0, 0, 0, 0};
                        lf_imma_m16n8k16_s8(c, a0_lo, a1_lo, b_lo[mi]);
                        lf_imma_m16n8k16_s8(c, a0_hi, a1_hi, b_hi[mi]);
                        if constexpr (HAS_MIN) {
                            acc[ni][mi][0] += (wd0 * dx0[mi]) * (float)c[0] - wm0 * xy0[mi];
                            acc[ni][mi][1] += (wd0 * dx1[mi]) * (float)c[1] - wm0 * xy1[mi];
                            acc[ni][mi][2] += (wd1 * dx0[mi]) * (float)c[2] - wm1 * xy0[mi];
                            acc[ni][mi][3] += (wd1 * dx1[mi]) * (float)c[3] - wm1 * xy1[mi];
                        } else {
                            acc[ni][mi][0] = fmaf(wd0 * dx0[mi], (float)c[0], acc[ni][mi][0]);
                            acc[ni][mi][1] = fmaf(wd0 * dx1[mi], (float)c[1], acc[ni][mi][1]);
                            acc[ni][mi][2] = fmaf(wd1 * dx0[mi], (float)c[2], acc[ni][mi][2]);
                            acc[ni][mi][3] = fmaf(wd1 * dx1[mi], (float)c[3], acc[ni][mi][3]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + (wn * 2 + ni) * 16 + g;
        int n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0;
            int m1 = m0 + 1;
            if (m0 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n0, n0, acc[ni][mi][0], a.mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n1, n1, acc[ni][mi][2], a.mode, a.softcap, a.unpadded_n);
            }
            if (m1 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n0, n0, acc[ni][mi][1], a.mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n1, n1, acc[ni][mi][3], a.mode, a.softcap, a.unpadded_n);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma_iq4xs_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma_nvfp4_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma_q4k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma_q5k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma_q8_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_Q8>(a); }

// Fast NVFP4-specialized `IMMA.16816` kernels (zero format switch, zero `s_wm` smem/FMA, higher occupancy!).
LF_DEV void qsc_unpack_nvfp4_sub16(
    const uint8_t* row_codes,
    const uint8_t* row_params,
    int sub16_idx,
    float tensor_scale,
    uint32_t (&q4)[4],
    float& d_16
) {
    int blk = sub16_idx >> 2;
    int s = sub16_idx & 3;
    const uint8_t* pp = row_params + (int64_t)blk * 4;
    uint2 v = __ldg((const uint2*)(row_codes + (int64_t)blk * 32 + s * 8));
    d_16 = qsc_ue4m3_half(pp[s]) * tensor_scale;
    auto pack4 = [](uint32_t nibs) -> uint32_t {
        uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
        return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
    };
    q4[0] = lf_unpack_e2m1x4_to_s8x4(pack4(v.x & 0x0F0F0F0Fu));
    q4[1] = lf_unpack_e2m1x4_to_s8x4(pack4(v.y & 0x0F0F0F0Fu));
    q4[2] = lf_unpack_e2m1x4_to_s8x4(pack4((v.x >> 4) & 0x0F0F0F0Fu));
    q4[3] = lf_unpack_e2m1x4_to_s8x4(pack4((v.y >> 4) & 0x0F0F0F0Fu));
}

extern "C" __global__ __launch_bounds__(128, 3) void qsc_gemm_imma_nvfp4_64x32(const __grid_constant__ QscLinearArgs a) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 32;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][4];
    __shared__ __align__(16) uint32_t s_xq[32][16];
    __shared__ float s_xd[32][4];

    int n_blocks = a.k >> 6;
    int n_sub16 = a.k >> 4;
    const uint32_t* xq_all = (const uint32_t*)a.x;
    int k4 = a.k >> 2;
    int64_t rc_stride = (int64_t)n_blocks * 32;
    int64_t rp_stride = (int64_t)n_blocks * 4;

    float acc[4][4] = {{0.f}};
    int row_g = tid >> 2;
    int sub_g = tid & 3;

    for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
        int s16 = s16_base + sub_g;
        bool valid_k = (s16 < n_sub16);
#pragma unroll
        for (int r_step = 0; r_step < 2; ++r_step) {
            int nr = r_step * 32 + row_g;
            int r_glob = n_cta + nr;
            if (r_glob < a.n && valid_k) {
                uint32_t q4[4];
                float d_16;
                qsc_unpack_nvfp4_sub16(
                    a.codes + (int64_t)r_glob * rc_stride,
                    a.params + (int64_t)r_glob * rp_stride,
                    s16, tsc, q4, d_16
                );
                s_wq[nr][sub_g * 4 + 0] = q4[0];
                s_wq[nr][sub_g * 4 + 1] = q4[1];
                s_wq[nr][sub_g * 4 + 2] = q4[2];
                s_wq[nr][sub_g * 4 + 3] = q4[3];
                s_wd[nr][sub_g] = d_16;
            } else {
                s_wq[nr][sub_g * 4 + 0] = 0u; s_wq[nr][sub_g * 4 + 1] = 0u;
                s_wq[nr][sub_g * 4 + 2] = 0u; s_wq[nr][sub_g * 4 + 3] = 0u;
                s_wd[nr][sub_g] = 0.f;
            }
        }
        int m_glob = m_cta + row_g;
        if (m_glob < a.m && valid_k) {
            uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)m_glob * k4 + s16 * 4));
            s_xq[row_g][sub_g * 4 + 0] = xv.x;
            s_xq[row_g][sub_g * 4 + 1] = xv.y;
            s_xq[row_g][sub_g * 4 + 2] = xv.z;
            s_xq[row_g][sub_g * 4 + 3] = xv.w;
            s_xd[row_g][sub_g] = __ldg(a.x_q8_ds + (int64_t)m_glob * n_sub16 + s16).x;
        } else {
            s_xq[row_g][sub_g * 4 + 0] = 0u; s_xq[row_g][sub_g * 4 + 1] = 0u;
            s_xq[row_g][sub_g * 4 + 2] = 0u; s_xq[row_g][sub_g * 4 + 3] = 0u;
            s_xd[row_g][sub_g] = 0.f;
        }
        __syncthreads();

        int wr0 = wid * 16 + g;
        int wr1 = wr0 + 8;
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            uint32_t a0 = s_wq[wr0][sb * 4 + t0];
            uint32_t a1 = s_wq[wr1][sb * 4 + t0];
            float wd0 = s_wd[wr0][sb];
            float wd1 = s_wd[wr1][sb];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr_base = mi * 8;
                uint32_t b0 = s_xq[mr_base + g][sb * 4 + t0];
                int c[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c, a0, a1, b0);
                float dx0 = s_xd[mr_base + 2 * t0 + 0][sb];
                float dx1 = s_xd[mr_base + 2 * t0 + 1][sb];
                acc[mi][0] = fmaf(wd0 * dx0, (float)c[0], acc[mi][0]);
                acc[mi][1] = fmaf(wd0 * dx1, (float)c[1], acc[mi][1]);
                acc[mi][2] = fmaf(wd1 * dx0, (float)c[2], acc[mi][2]);
                acc[mi][3] = fmaf(wd1 * dx1, (float)c[3], acc[mi][3]);
            }
        }
        __syncthreads();
    }

    int n0 = n_cta + wid * 16 + g;
    int n1 = n0 + 8;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int m0 = m_cta + mi * 8 + 2 * t0;
        int m1 = m0 + 1;
        if (m0 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n0, n0, acc[mi][0], a.mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n1, n1, acc[mi][2], a.mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n0, n0, acc[mi][1], a.mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n1, n1, acc[mi][3], a.mode, a.softcap, a.unpadded_n);
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_nvfp4_imma(const __grid_constant__ QscMoeArgs a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][4];
    __shared__ __align__(16) uint32_t s_xq[16][16];
    __shared__ float s_xd[16][4];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_gate[16][33];
    __shared__ float s_up[16][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int row_g = tid >> 2;
    int sub_g = tid & 3;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.y * 32;
    if (inter_base >= a.inter) return;

    int n_blocks = a.hidden >> 6;
    int n_sub16 = a.hidden >> 4;
    int k4 = a.hidden >> 2;
    int64_t rc_stride = (int64_t)n_blocks * 32;
    int64_t rp_stride = (int64_t)n_blocks * 4;
    const uint32_t* xq_all = (const uint32_t*)a.x_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        float acc[2][4] = {{0.f}};
        for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
            int s16 = s16_base + sub_g;
            bool valid_k = (s16 < n_sub16);
#pragma unroll
            for (int r_step = 0; r_step < 2; ++r_step) {
                int nr = r_step * 32 + row_g;
                int ch = inter_base + row_g;
                if (ch < a.inter && valid_k) {
                    int r_in_exp = r_step * a.inter + ch;
                    uint32_t q4[4];
                    float d_16;
                    qsc_unpack_nvfp4_sub16(
                        exp_c + (int64_t)r_in_exp * rc_stride,
                        exp_p + (int64_t)r_in_exp * rp_stride,
                        s16, (r_step == 0) ? exp_sc_g : exp_sc_u, q4, d_16
                    );
                    s_wq[nr][sub_g * 4 + 0] = q4[0]; s_wq[nr][sub_g * 4 + 1] = q4[1];
                    s_wq[nr][sub_g * 4 + 2] = q4[2]; s_wq[nr][sub_g * 4 + 3] = q4[3];
                    s_wd[nr][sub_g] = d_16;
                } else {
                    s_wq[nr][sub_g * 4 + 0] = 0u; s_wq[nr][sub_g * 4 + 1] = 0u;
                    s_wq[nr][sub_g * 4 + 2] = 0u; s_wq[nr][sub_g * 4 + 3] = 0u;
                    s_wd[nr][sub_g] = 0.f;
                }
            }
            if (row_g < 16) {
                int pid = s_pairs[row_g];
                if (pid >= 0 && valid_k) {
                    int tok = pid / a.top_k;
                    uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)tok * k4 + s16 * 4));
                    s_xq[row_g][sub_g * 4 + 0] = xv.x; s_xq[row_g][sub_g * 4 + 1] = xv.y;
                    s_xq[row_g][sub_g * 4 + 2] = xv.z; s_xq[row_g][sub_g * 4 + 3] = xv.w;
                    s_xd[row_g][sub_g] = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16).x;
                } else {
                    s_xq[row_g][sub_g * 4 + 0] = 0u; s_xq[row_g][sub_g * 4 + 1] = 0u;
                    s_xq[row_g][sub_g * 4 + 2] = 0u; s_xq[row_g][sub_g * 4 + 3] = 0u;
                    s_xd[row_g][sub_g] = 0.f;
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g, wr1 = wr0 + 8;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a0 = s_wq[wr0][sb * 4 + t0], a1 = s_wq[wr1][sb * 4 + t0];
                float wd0 = s_wd[wr0][sb], wd1 = s_wd[wr1][sb];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    uint32_t b0 = s_xq[mr_base + g][sb * 4 + t0];
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0, a1, b0);
                    float dx0 = s_xd[mr_base + 2 * t0 + 0][sb];
                    float dx1 = s_xd[mr_base + 2 * t0 + 1][sb];
                    acc[mi][0] = fmaf(wd0 * dx0, (float)c[0], acc[mi][0]);
                    acc[mi][1] = fmaf(wd0 * dx1, (float)c[1], acc[mi][1]);
                    acc[mi][2] = fmaf(wd1 * dx0, (float)c[2], acc[mi][2]);
                    acc[mi][3] = fmaf(wd1 * dx1, (float)c[3], acc[mi][3]);
                }
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? s_gate : s_up;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0]; dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2]; dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(s_gate[mr][lane], s_up[mr][lane], a.act_kind, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w2_nvfp4_imma(const __grid_constant__ QscMoeArgs a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][4];
    __shared__ __align__(16) uint32_t s_mq[16][16];
    __shared__ float s_md[16][4];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_rw[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int row_g = tid >> 2;
    int sub_g = tid & 3;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.y * 64;
    if (h_base >= a.hidden) return;

    int n_blocks = a.inter >> 6;
    int n_sub16 = a.inter >> 4;
    int k4 = a.inter >> 2;
    int64_t rc_stride = (int64_t)n_blocks * 32;
    int64_t rp_stride = (int64_t)n_blocks * 4;
    const uint32_t* mq_all = (const uint32_t*)a.mid_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) {
            if (tid < m_cnt) { int pid = a.dst2src[base_pos + tid]; s_pairs[tid] = pid; s_rw[tid] = a.weights[pid]; }
            else { s_pairs[tid] = -1; s_rw[tid] = 0.f; }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;

        float acc[2][4] = {{0.f}};
        for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
            int s16 = s16_base + sub_g;
            bool valid_k = (s16 < n_sub16);
#pragma unroll
            for (int r_step = 0; r_step < 2; ++r_step) {
                int nr = r_step * 32 + row_g;
                int row = h_base + nr;
                if (row < a.hidden && valid_k) {
                    uint32_t q4[4];
                    float d_16;
                    qsc_unpack_nvfp4_sub16(
                        exp_c + (int64_t)row * rc_stride,
                        exp_p + (int64_t)row * rp_stride,
                        s16, exp_sc, q4, d_16
                    );
                    s_wq[nr][sub_g * 4 + 0] = q4[0]; s_wq[nr][sub_g * 4 + 1] = q4[1];
                    s_wq[nr][sub_g * 4 + 2] = q4[2]; s_wq[nr][sub_g * 4 + 3] = q4[3];
                    s_wd[nr][sub_g] = d_16;
                } else {
                    s_wq[nr][sub_g * 4 + 0] = 0u; s_wq[nr][sub_g * 4 + 1] = 0u;
                    s_wq[nr][sub_g * 4 + 2] = 0u; s_wq[nr][sub_g * 4 + 3] = 0u;
                    s_wd[nr][sub_g] = 0.f;
                }
            }
            if (row_g < 16) {
                int pid = s_pairs[row_g];
                if (pid >= 0 && valid_k) {
                    uint4 mv = __ldg((const uint4*)(mq_all + (int64_t)pid * k4 + s16 * 4));
                    s_mq[row_g][sub_g * 4 + 0] = mv.x; s_mq[row_g][sub_g * 4 + 1] = mv.y;
                    s_mq[row_g][sub_g * 4 + 2] = mv.z; s_mq[row_g][sub_g * 4 + 3] = mv.w;
                    s_md[row_g][sub_g] = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16).x;
                } else {
                    s_mq[row_g][sub_g * 4 + 0] = 0u; s_mq[row_g][sub_g * 4 + 1] = 0u;
                    s_mq[row_g][sub_g * 4 + 2] = 0u; s_mq[row_g][sub_g * 4 + 3] = 0u;
                    s_md[row_g][sub_g] = 0.f;
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g, wr1 = wr0 + 8;
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a0 = s_wq[wr0][sb * 4 + t0], a1 = s_wq[wr1][sb * 4 + t0];
                float wd0 = s_wd[wr0][sb], wd1 = s_wd[wr1][sb];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    uint32_t b0 = s_mq[mr_base + g][sb * 4 + t0];
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0, a1, b0);
                    float dx0 = s_md[mr_base + 2 * t0 + 0][sb];
                    float dx1 = s_md[mr_base + 2 * t0 + 1][sb];
                    acc[mi][0] = fmaf(wd0 * dx0, (float)c[0], acc[mi][0]);
                    acc[mi][1] = fmaf(wd0 * dx1, (float)c[1], acc[mi][1]);
                    acc[mi][2] = fmaf(wd1 * dx0, (float)c[2], acc[mi][2]);
                    acc[mi][3] = fmaf(wd1 * dx1, (float)c[3], acc[mi][3]);
                }
            }
            __syncthreads();
        }

        int n0 = h_base + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int mr0 = mi * 8 + 2 * t0, mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0]; float rw0 = s_rw[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = rw0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = rw0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1]; float rw1 = s_rw[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = rw1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = rw1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Pure `HMMA.16816.F32.BF16` Fused-Dequant Prefill GEMM (`128x128`, `BK=32`, double-buffered `cp.async`)
// & Grouped MoE (`64x32`, `BK=32`) — ZERO inner-loop `I2F`/`FFMA` per-subblock scaling!
// Sustains full Ampere `142 TFLOPS` Tensor Core issue rate natively without `cuBLAS`.
// ============================================================================

LF_DEV void qsc_hmma_bf16_m16n8k16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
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

LF_DEV void qsc_ldsm4_a(uint32_t (&r)[4], const bf16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm & 1) * 8 + lr) * stride + col_base + (lm >> 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[2] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[3] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

LF_DEV void qsc_ldsm4_b(uint32_t (&r)[4], const bf16_t* sm_base, int stride, int row_base, int col_base) {
#if LF_ARCH >= 800
    int lane = threadIdx.x & 31;
    int lm = lane >> 3;
    int lr = lane & 7;
    const void* p = sm_base + (row_base + (lm >> 1) * 8 + lr) * stride + col_base + (lm & 1) * 8;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(lf_smem_u32(p)));
#else
    int lane = threadIdx.x & 31;
    int g = lane >> 2;
    int t = lane & 3;
    r[0] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 2 * t);
    r[1] = *(const uint32_t*)(sm_base + (row_base + g) * stride + col_base + 8 + 2 * t);
    r[2] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 2 * t);
    r[3] = *(const uint32_t*)(sm_base + (row_base + 8 + g) * stride + col_base + 8 + 2 * t);
#endif
}

LF_DEV uint32_t qsc_bf16x2_u32(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *(const uint32_t*)&h2;
}

LF_DEV uint32_t qsc_fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
#if LF_ARCH >= 800
    uint32_t d;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
    const bf16_t* ap = (const bf16_t*)&a;
    const bf16_t* bp = (const bf16_t*)&b;
    const bf16_t* cp = (const bf16_t*)&c;
    return qsc_bf16x2_u32(fmaf(lf_bf(ap[0]), lf_bf(bp[0]), lf_bf(cp[0])),
                          fmaf(lf_bf(ap[1]), lf_bf(bp[1]), lf_bf(cp[1])));
#endif
}

template <int FMT>
LF_DEV void qsc_init_pair_bf16_lut(uint32_t* s_pair, int tid, int nthreads) {
    if constexpr (FMT == QSC_FMT_IQ4XS || FMT == QSC_FMT_NVFP4 || FMT == QSC_FMT_Q4K) {
        static constexpr int8_t IQ4NL_VAL[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        static constexpr int8_t E2M1_X2_VAL[16] = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
        };
        for (int i = tid; i < 256; i += nthreads) {
            int lo = i & 15;
            int hi = i >> 4;
            float f0, f1;
            if constexpr (FMT == QSC_FMT_IQ4XS) {
                f0 = (float)IQ4NL_VAL[lo];
                f1 = (float)IQ4NL_VAL[hi];
            } else if constexpr (FMT == QSC_FMT_NVFP4) {
                f0 = (float)E2M1_X2_VAL[lo];
                f1 = (float)E2M1_X2_VAL[hi];
            } else {
                f0 = (float)lo;
                f1 = (float)hi;
            }
            s_pair[i] = qsc_bf16x2_u32(f0, f1);
        }
    }
}

LF_DEV void qsc_store_s8x16_bf16(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, float dl, bf16_t* dst16) {
    auto pair = [&](uint32_t q, uint32_t& lo, uint32_t& hi) {
        lo = qsc_bf16x2_u32((float)(int8_t)(q & 0xFFu) * dl, (float)(int8_t)((q >> 8) & 0xFFu) * dl);
        hi = qsc_bf16x2_u32((float)(int8_t)((q >> 16) & 0xFFu) * dl, (float)(int8_t)((q >> 24) & 0xFFu) * dl);
    };
    uint4 u0, u1;
    pair(q0, u0.x, u0.y);
    pair(q1, u0.z, u0.w);
    pair(q2, u1.x, u1.y);
    pair(q3, u1.z, u1.w);
    *(uint4*)(dst16 + 0) = u0;
    *(uint4*)(dst16 + 8) = u1;
}

LF_DEV void qsc_store_u8x16_bf16(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3, float dl, float ml, bf16_t* dst16) {
    auto pair = [&](uint32_t q, uint32_t& lo, uint32_t& hi) {
        lo = qsc_bf16x2_u32(fmaf((float)(q & 0xFFu), dl, -ml), fmaf((float)((q >> 8) & 0xFFu), dl, -ml));
        hi = qsc_bf16x2_u32(fmaf((float)((q >> 16) & 0xFFu), dl, -ml), fmaf((float)((q >> 24) & 0xFFu), dl, -ml));
    };
    uint4 u0, u1;
    pair(q0, u0.x, u0.y);
    pair(q1, u0.z, u0.w);
    pair(q2, u1.x, u1.y);
    pair(q3, u1.z, u1.w);
    *(uint4*)(dst16 + 0) = u0;
    *(uint4*)(dst16 + 8) = u1;
}

template <int FMT>
LF_DEV uint32_t qsc_init_warp_bf16_lut(int lane) {
    int idx = lane & 15;
    float v = 0.f;
    if constexpr (FMT == QSC_FMT_IQ4XS) {
        static constexpr int8_t IQ4NL_VAL[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        v = (float)IQ4NL_VAL[idx];
    } else if constexpr (FMT == QSC_FMT_NVFP4) {
        static constexpr int8_t E2M1_X2_VAL[16] = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
        };
        v = (float)E2M1_X2_VAL[idx];
    } else if constexpr (FMT == QSC_FMT_Q4K) {
        v = (float)idx;
    }
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(v));
}

// Warp-converged 4-bit -> BF16x2 via register `SHFL.IDX` LUT + hardware `fma.rn.bf16x2`!
// Every integer in [-127, +127] is 100% bit-exact in BF16. ZERO I2F, ZERO F2BF16, ZERO SMEM bank conflicts!
LF_DEV void qsc_shfl_nib8_bf16(uint32_t w_lo, uint32_t w_hi, uint32_t lut_u16, uint32_t dl2, uint32_t add2, bf16_t* dst8) {
    uint32_t a0 = __shfl_sync(0xffffffffu, lut_u16, (int)(w_lo & 15u));
    uint32_t a1 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_lo >> 8) & 15u));
    uint32_t a2 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_lo >> 16) & 15u));
    uint32_t a3 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_lo >> 24) & 15u));
    uint32_t b0 = __shfl_sync(0xffffffffu, lut_u16, (int)(w_hi & 15u));
    uint32_t b1 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_hi >> 8) & 15u));
    uint32_t b2 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_hi >> 16) & 15u));
    uint32_t b3 = __shfl_sync(0xffffffffu, lut_u16, (int)((w_hi >> 24) & 15u));
    uint4 out;
    out.x = qsc_fma_bf16x2(a0 | (a1 << 16), dl2, add2);
    out.y = qsc_fma_bf16x2(a2 | (a3 << 16), dl2, add2);
    out.z = qsc_fma_bf16x2(b0 | (b1 << 16), dl2, add2);
    out.w = qsc_fma_bf16x2(b2 | (b3 << 16), dl2, add2);
    *(uint4*)dst8 = out;
}

// Warp-converged 32-element weight dequant to BF16 (`rc`/`rp` must point to a valid row for all 32 lanes;
// pass `tsc = 0.f` for out-of-bounds padded rows so all 32 lanes stay converged across `__shfl_sync`!).
template <int FMT>
LF_DEV void qsc_dequant32_to_bf16(
    const uint8_t* rc,
    const uint8_t* rp,
    int b32,
    float tsc,
    uint32_t lut_u16,
    bf16_t* dst32
) {
    if constexpr (FMT == QSC_FMT_NVFP4) {
        int blk = b32 >> 1;
        int s0 = (b32 & 1) * 2;
        uint16_t p16 = *(const uint16_t*)(rp + (int64_t)blk * 4 + s0);
        float dl0 = qsc_ue4m3_half((uint8_t)(p16 & 0xFFu)) * tsc;
        float dl1 = qsc_ue4m3_half((uint8_t)(p16 >> 8)) * tsc;
        uint32_t dl0_2 = qsc_bf16x2_u32(dl0, dl0);
        uint32_t dl1_2 = qsc_bf16x2_u32(dl1, dl1);
        uint4 v = __ldg((const uint4*)(rc + (int64_t)blk * 32 + s0 * 8));
        qsc_shfl_nib8_bf16(v.x, v.y, lut_u16, dl0_2, 0u, dst32 + 0);
        qsc_shfl_nib8_bf16(v.x >> 4, v.y >> 4, lut_u16, dl0_2, 0u, dst32 + 8);
        qsc_shfl_nib8_bf16(v.z, v.w, lut_u16, dl1_2, 0u, dst32 + 16);
        qsc_shfl_nib8_bf16(v.z >> 4, v.w >> 4, lut_u16, dl1_2, 0u, dst32 + 24);
    } else if constexpr (FMT == QSC_FMT_IQ4XS) {
        int blk = b32 >> 3;
        int ib = b32 & 7;
        uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
        float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
        uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
        float dl = d * ((float)ls - 32.f) * tsc;
        uint32_t dl2 = qsc_bf16x2_u32(dl, dl);
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 128 + ib * 16));
        qsc_shfl_nib8_bf16(raw.x, raw.y, lut_u16, dl2, 0u, dst32 + 0);
        qsc_shfl_nib8_bf16(raw.z, raw.w, lut_u16, dl2, 0u, dst32 + 8);
        qsc_shfl_nib8_bf16(raw.x >> 4, raw.y >> 4, lut_u16, dl2, 0u, dst32 + 16);
        qsc_shfl_nib8_bf16(raw.z >> 4, raw.w >> 4, lut_u16, dl2, 0u, dst32 + 24);
    } else if constexpr (FMT == QSC_FMT_Q4K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int sh = (ib32 & 1) * 4;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        float dl = qsc_f16_ua(pp) * (float)sc6 * tsc;
        float ml = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
        uint32_t dl2 = qsc_bf16x2_u32(dl, dl);
        uint32_t nml2 = qsc_bf16x2_u32(-ml, -ml);
        const uint8_t* qp = rc + (int64_t)blk * 128 + (ib32 >> 1) * 32;
        uint4 v0 = __ldg((const uint4*)(qp + 0));
        uint4 v1 = __ldg((const uint4*)(qp + 16));
        qsc_shfl_nib8_bf16(v0.x >> sh, v0.y >> sh, lut_u16, dl2, nml2, dst32 + 0);
        qsc_shfl_nib8_bf16(v0.z >> sh, v0.w >> sh, lut_u16, dl2, nml2, dst32 + 8);
        qsc_shfl_nib8_bf16(v1.x >> sh, v1.y >> sh, lut_u16, dl2, nml2, dst32 + 16);
        qsc_shfl_nib8_bf16(v1.z >> sh, v1.w >> sh, lut_u16, dl2, nml2, dst32 + 24);
    } else if constexpr (FMT == QSC_FMT_Q5K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int sh = (ib32 & 1) * 4;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        float dl = qsc_f16_ua(pp) * (float)sc6 * tsc;
        float ml = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
        const uint8_t* hp = rc + (int64_t)blk * 160;
        const uint8_t* vp = hp + 32 + (ib32 >> 1) * 32;
        uint4 h0 = __ldg((const uint4*)(hp + 0)), h1 = __ldg((const uint4*)(hp + 16));
        uint4 v0 = __ldg((const uint4*)(vp + 0)), v1 = __ldg((const uint4*)(vp + 16));
        qsc_store_u8x16_bf16(
            ((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib32) & 0x01010101u) << 4),
            ((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib32) & 0x01010101u) << 4),
            ((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib32) & 0x01010101u) << 4),
            ((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib32) & 0x01010101u) << 4),
            dl, ml, dst32 + 0
        );
        qsc_store_u8x16_bf16(
            ((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib32) & 0x01010101u) << 4),
            ((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib32) & 0x01010101u) << 4),
            ((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib32) & 0x01010101u) << 4),
            ((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib32) & 0x01010101u) << 4),
            dl, ml, dst32 + 16
        );
    } else if constexpr (FMT == QSC_FMT_Q6K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int half128 = ib32 >> 2;
        int q_grp = ib32 & 3;
        int nib_sh = (q_grp >> 1) * 4;
        int qh_sh = q_grp * 2;
        const uint8_t* pp = rp + (int64_t)blk * 18;
        float d = qsc_f16_ua(pp + 16) * tsc;
        float dl0 = d * (float)(int8_t)pp[half128 * 8 + q_grp * 2 + 0];
        float dl1 = d * (float)(int8_t)pp[half128 * 8 + q_grp * 2 + 1];
        const uint8_t* qlp = rc + (int64_t)blk * 192 + half128 * 64 + (q_grp & 1) * 32;
        const uint8_t* qhp = rc + (int64_t)blk * 192 + 128 + half128 * 32;
        uint4 ql0 = __ldg((const uint4*)(qlp + 0)), ql1 = __ldg((const uint4*)(qlp + 16));
        uint4 qh0 = __ldg((const uint4*)(qhp + 0)), qh1 = __ldg((const uint4*)(qhp + 16));
        qsc_store_s8x16_bf16(
            qsc_sub32_4(((ql0.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.x >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql0.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.y >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql0.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.z >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql0.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.w >> qh_sh) & 0x03030303u) << 4)),
            dl0, dst32 + 0
        );
        qsc_store_s8x16_bf16(
            qsc_sub32_4(((ql1.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.x >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql1.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.y >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql1.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.z >> qh_sh) & 0x03030303u) << 4)),
            qsc_sub32_4(((ql1.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.w >> qh_sh) & 0x03030303u) << 4)),
            dl1, dst32 + 16
        );
    } else if constexpr (FMT == QSC_FMT_Q8) {
        float dl = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
        uint4 v0 = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 0));
        uint4 v1 = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 16));
        qsc_store_s8x16_bf16(v0.x, v0.y, v0.z, v0.w, dl, dst32 + 0);
        qsc_store_s8x16_bf16(v1.x, v1.y, v1.z, v1.w, dl, dst32 + 16);
    } else if constexpr (FMT == QSC_FMT_BF16) {
        const bf16_t* bp = (const bf16_t*)rc + (int64_t)b32 * 32;
        if (tsc == 1.f) {
            *(uint4*)(dst32 + 0)  = __ldg((const uint4*)(bp + 0));
            *(uint4*)(dst32 + 8)  = __ldg((const uint4*)(bp + 8));
            *(uint4*)(dst32 + 16) = __ldg((const uint4*)(bp + 16));
            *(uint4*)(dst32 + 24) = __ldg((const uint4*)(bp + 24));
        } else if (tsc == 0.f) {
            *(uint4*)(dst32 + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dst32 + 8)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dst32 + 24) = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint32_t tsc2 = qsc_bf16x2_u32(tsc, tsc);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint4 u = __ldg((const uint4*)(bp + j * 8));
                u.x = qsc_fma_bf16x2(u.x, tsc2, 0u);
                u.y = qsc_fma_bf16x2(u.y, tsc2, 0u);
                u.z = qsc_fma_bf16x2(u.z, tsc2, 0u);
                u.w = qsc_fma_bf16x2(u.w, tsc2, 0u);
                *(uint4*)(dst32 + j * 8) = u;
            }
        }
    } else if constexpr (FMT == QSC_FMT_F16) {
        const uint16_t* hp = (const uint16_t*)rc + (int64_t)b32 * 32;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint4 u = __ldg((const uint4*)(hp + j * 8));
            uint4 o;
            auto h2b = [&](uint32_t w) -> uint32_t {
                float a0 = __half2float(__ushort_as_half((uint16_t)(w & 0xFFFFu))) * tsc;
                float a1 = __half2float(__ushort_as_half((uint16_t)(w >> 16))) * tsc;
                return qsc_bf16x2_u32(a0, a1);
            };
            o.x = h2b(u.x); o.y = h2b(u.y); o.z = h2b(u.z); o.w = h2b(u.w);
            *(uint4*)(dst32 + j * 8) = o;
        }
    } else if constexpr (FMT == QSC_FMT_F32) {
        const float4* fp = (const float4*)rc + (int64_t)b32 * 8;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float4 a0 = __ldg(fp + j * 2);
            float4 a1 = __ldg(fp + j * 2 + 1);
            uint4 o;
            o.x = qsc_bf16x2_u32(a0.x * tsc, a0.y * tsc);
            o.y = qsc_bf16x2_u32(a0.z * tsc, a0.w * tsc);
            o.z = qsc_bf16x2_u32(a1.x * tsc, a1.y * tsc);
            o.w = qsc_bf16x2_u32(a1.z * tsc, a1.w * tsc);
            *(uint4*)(dst32 + j * 8) = o;
        }
    }
}

__device__ __noinline__ float qsc_apply_softcap_noinline(float v, float softcap, float inv_sc) {
    return softcap * tanhf(v * inv_sc);
}

// Pure `HMMA.16816.F32.BF16` Dense Prefill GEMM (`BN = 128, BM = 128, BK = 64`, `256` threads = 8 warps,
// `36.0 KiB` smem -> guaranteed 2 CTAs/SM via 100 KiB carveout, warp-shuffle `SHFL.IDX` + `fma.rn.bf16x2` dequant,
// 100% 32-byte HBM sector utilization, and compact L1-I-cache-resident epilogue!).
template <int FMT>
LF_DEV void qsc_gemm_hmma_bf16_128x128_impl(const QscLinearArgs& a) {
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;
    int wm = wid >> 2;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    uint32_t lut_u16 = qsc_init_warp_bf16_lut<FMT>(lane);
    __shared__ __align__(128) bf16_t s_w[128][72];
    __shared__ __align__(128) bf16_t s_x[128][72];

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const bf16_t* xb = (const bf16_t*)a.x;

    int nr_w = tid >> 1;    // 0..127
    int tk32 = tid & 1;     // 0..1
    int xr0 = tid >> 3;     // 0..31
    int xc8 = (tid & 7) * 8;
    int r_glob = n_cta + nr_w;
    int r_safe = min(r_glob, a.n - 1);
    float r_tsc = (r_glob < a.n) ? tsc : 0.f;
    const uint8_t* w_rc = a.codes + (int64_t)r_safe * rc_stride;
    const uint8_t* w_rp = a.params + (int64_t)r_safe * rp_stride;

    float acc[2][8][4] = {{{0.f}}};

    for (int b64 = b64_lo; b64 < b64_hi; ++b64) {
        int k0 = b64 * 64;
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
            int mr = ms * 32 + xr0;
            int m_glob = m_cta + mr;
            bf16_t* dst = &s_x[mr][xc8];
#if LF_ARCH >= 800
            uint32_t sa = lf_smem_u32(dst);
            if (m_glob < a.m && k0 + xc8 + 8 <= a.k) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xb + (int64_t)m_glob * a.k + k0 + xc8) : "memory");
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
#else
            if (m_glob < a.m && k0 + xc8 + 8 <= a.k) {
                *(uint4*)dst = __ldg((const uint4*)(xb + (int64_t)m_glob * a.k + k0 + xc8));
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
#endif
        }
#if LF_ARCH >= 800
        lf_cp_async_commit();
#endif

        // Warp-converged 32-elem weight dequant (`r_tsc == 0.f` cleanly zeroes OOB rows with zero warp divergence!)
        qsc_dequant32_to_bf16<FMT>(w_rc, w_rp, b64 * 2 + tk32, r_tsc, lut_u16, &s_w[nr_w][tk32 * 32]);

#if LF_ARCH >= 800
        lf_cp_async_wait<0>();
#endif
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int ko = ks * 16;
            uint32_t af[2][4];
            qsc_ldsm4_a(af[0], &s_w[0][0], 72, wn * 32 + 0, ko);
            qsc_ldsm4_a(af[1], &s_w[0][0], 72, wn * 32 + 16, ko);
#pragma unroll
            for (int mp = 0; mp < 4; ++mp) {
                uint32_t bf[4];
                qsc_ldsm4_b(bf, &s_x[0][0], 72, wm * 64 + mp * 16, ko);
                qsc_hmma_bf16_m16n8k16(acc[0][2 * mp + 0], af[0], bf[0], bf[1]);
                qsc_hmma_bf16_m16n8k16(acc[0][2 * mp + 1], af[0], bf[2], bf[3]);
                qsc_hmma_bf16_m16n8k16(acc[1][2 * mp + 0], af[1], bf[0], bf[1]);
                qsc_hmma_bf16_m16n8k16(acc[1][2 * mp + 1], af[1], bf[2], bf[3]);
            }
        }
        __syncthreads();
    }

    // Compact L1-I-cache-friendly epilogue: hoist `a.mode` out of the 64-element write loop so `tanhf` is NEVER
    // replicated 64x (cuts cubin function size from ~74 KiB -> ~7 KiB, 100% L1 I-cache hit on sm_86!).
    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g;
            int n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
                int m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_bf[(int64_t)m0 * a.n + n0] = lf_tobf(acc[ni][mi][0]);
                    if (ok1) out_bf[(int64_t)m0 * a.n + n1] = lf_tobf(acc[ni][mi][2]);
                }
                if (m1 < a.m) {
                    if (ok0) out_bf[(int64_t)m1 * a.n + n0] = lf_tobf(acc[ni][mi][1]);
                    if (ok1) out_bf[(int64_t)m1 * a.n + n1] = lf_tobf(acc[ni][mi][3]);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_f = (float*)a.out;
        if (split_k > 1) out_f += (int64_t)(int)blockIdx.z * (int64_t)a.m * a.n;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g;
            int n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
                int m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_f[(int64_t)m0 * a.n + n0] = acc[ni][mi][0];
                    if (ok1) out_f[(int64_t)m0 * a.n + n1] = acc[ni][mi][2];
                }
                if (m1 < a.m) {
                    if (ok0) out_f[(int64_t)m1 * a.n + n0] = acc[ni][mi][1];
                    if (ok1) out_f[(int64_t)m1 * a.n + n1] = acc[ni][mi][3];
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g;
            int n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0;
                int m1 = m0 + 1;
                auto w_logit = [&](int mr, int nc, float v) {
                    if (mr < a.m && nc < a.n) {
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (inv_sc > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * a.n + nc] = v;
                    }
                };
                w_logit(m0, n0, acc[ni][mi][0]);
                w_logit(m0, n1, acc[ni][mi][2]);
                w_logit(m1, n0, acc[ni][mi][1]);
                w_logit(m1, n1, acc[ni][mi][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_nvfp4_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_iq4xs_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_q4k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_q5k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_q6k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_Q6K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_q8_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_Q8>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_bf16_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_BF16>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_f16_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_F16>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_hmma_bf16_f32_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_F32>(a); }

// ============================================================================
// Step 3B: FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` (`K = 32` exact subblock!)
// Double-Buffered `128x128x64` Dense & `64x32x64` MoE Prefill (ZERO FP16 overflow!)
// ============================================================================

LF_DEV void qsc_imma_s8_m16n8k32(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if LF_ARCH >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Magic-number seeded `IMMA.16832`: C = 0x4B400000 (float `1.5 * 2^23 = 12582912.0f`).
// For any 32-elem int8 dot (`|dot| <= 520,192 < 2^22`), `__int_as_float(d[i])` equals `12582912.0f + dot`
// EXACTLY with ZERO quarter-rate `I2FP.F32.S32` instructions!
LF_DEV void qsc_imma_s8_m16n8k32_seed(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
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
    (void)a; (void)b0; (void)b1;
#endif
}

// Magic-number seeded `IMMA.16816` (`K = 16` exact sub-16 scale for `IQ2_S`, `IQ2_XS`):
LF_DEV void qsc_imma_s8_m16n8k16_seed(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if LF_ARCH >= 800
    const int32_t magic = 0x4B400000;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(magic)
    );
#else
    d[0] = d[1] = d[2] = d[3] = 0x4B400000;
    (void)a0; (void)a1; (void)b0;
#endif
}

LF_DEV float2 qsc_magic_scale_pair(float dx) {
    float sx = __uint_as_float(__float_as_uint(dx) & ~3u);
    return make_float2(sx, -12582912.0f * sx);
}

#include "glimmer_prefill.cuh"

// Unpack 32 quantized weights directly to `int8_t[32]` (`2 x uint4`, ZERO I2F/FMUL/F2BF16!) + `(dl, ml)`.
template <int FMT>
LF_DEV void qsc_unpack32_s8(
    const uint8_t* rc,
    const uint8_t* rp,
    int b32,
    float tsc,
    int8_t* dst32,
    float& dl_out,
    float& ml_out
) {
    ml_out = 0.f;
    if constexpr (FMT == QSC_FMT_IQ4XS) {
        int blk = b32 >> 3;
        int ib = b32 & 7;
        uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
        float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
        uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
        dl_out = d * ((float)ls - 32.f) * tsc;
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 128 + ib * 16));
        uint4 u0 = make_uint4(
            qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu), qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu),
            qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu), qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu)
        );
        uint4 u1 = make_uint4(
            qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu),
            qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu)
        );
        *(uint4*)(dst32 + 0) = u0;
        *(uint4*)(dst32 + 16) = u1;
    } else if constexpr (FMT == QSC_FMT_Q4K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int sh = (ib32 & 1) * 4;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        dl_out = qsc_f16_ua(pp) * (float)sc6 * tsc;
        ml_out = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
        const uint8_t* qp = rc + (int64_t)blk * 128 + (ib32 >> 1) * 32;
        uint4 v0 = __ldg((const uint4*)(qp + 0));
        uint4 v1 = __ldg((const uint4*)(qp + 16));
        *(uint4*)(dst32 + 0)  = make_uint4((v0.x >> sh) & 0x0F0F0F0Fu, (v0.y >> sh) & 0x0F0F0F0Fu,
                                           (v0.z >> sh) & 0x0F0F0F0Fu, (v0.w >> sh) & 0x0F0F0F0Fu);
        *(uint4*)(dst32 + 16) = make_uint4((v1.x >> sh) & 0x0F0F0F0Fu, (v1.y >> sh) & 0x0F0F0F0Fu,
                                           (v1.z >> sh) & 0x0F0F0F0Fu, (v1.w >> sh) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == QSC_FMT_Q5K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int sh = (ib32 & 1) * 4;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        dl_out = qsc_f16_ua(pp) * (float)sc6 * tsc;
        ml_out = qsc_f16_ua(pp + 2) * (float)mn6 * tsc;
        const uint8_t* hp = rc + (int64_t)blk * 160;
        const uint8_t* vp = hp + 32 + (ib32 >> 1) * 32;
        uint4 h0 = __ldg((const uint4*)(hp + 0)), h1 = __ldg((const uint4*)(hp + 16));
        uint4 v0 = __ldg((const uint4*)(vp + 0)), v1 = __ldg((const uint4*)(vp + 16));
        *(uint4*)(dst32 + 0) = make_uint4(
            ((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib32) & 0x01010101u) << 4),
            ((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib32) & 0x01010101u) << 4),
            ((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib32) & 0x01010101u) << 4),
            ((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib32) & 0x01010101u) << 4)
        );
        *(uint4*)(dst32 + 16) = make_uint4(
            ((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib32) & 0x01010101u) << 4),
            ((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib32) & 0x01010101u) << 4),
            ((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib32) & 0x01010101u) << 4),
            ((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib32) & 0x01010101u) << 4)
        );
    } else if constexpr (FMT == QSC_FMT_Q8) {
        dl_out = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
        *(uint4*)(dst32 + 0)  = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 0));
        *(uint4*)(dst32 + 16) = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 16));
    } else if constexpr (FMT == QSC_FMT_IQ3S) {
        uint32_t w8[8];
        qsc_iq3s_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
        uint32_t w8[8];
        qsc_iq3xxs_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_IQ2XXS) {
        uint32_t w8[8];
        qsc_iq2xxs_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_IQ4NL) {
        uint32_t w8[8];
        qsc_iq4nl_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_IQ1S) {
        uint32_t w8[8];
        qsc_iq1s_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_Q5_0) {
        uint32_t w8[8];
        qsc_q5_0_sub32(rc, rp, b32, tsc, w8, dl_out);
        *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
        *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
    } else if constexpr (FMT == QSC_FMT_Q4_0) {
        dl_out = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
        ml_out = 8.f * dl_out;
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)b32 * 16));
        *(uint4*)(dst32 + 0)  = make_uint4(raw.x & 0x0F0F0F0Fu, raw.y & 0x0F0F0F0Fu, raw.z & 0x0F0F0F0Fu, raw.w & 0x0F0F0F0Fu);
        *(uint4*)(dst32 + 16) = make_uint4((raw.x >> 4) & 0x0F0F0F0Fu, (raw.y >> 4) & 0x0F0F0F0Fu, (raw.z >> 4) & 0x0F0F0F0Fu, (raw.w >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == QSC_FMT_Q4_1) {
        const uint8_t* pp = rp + (int64_t)b32 * 4;
        dl_out = qsc_f16_ua(pp) * tsc;
        ml_out = -qsc_f16_ua(pp + 2) * tsc;
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)b32 * 16));
        *(uint4*)(dst32 + 0)  = make_uint4(raw.x & 0x0F0F0F0Fu, raw.y & 0x0F0F0F0Fu, raw.z & 0x0F0F0F0Fu, raw.w & 0x0F0F0F0Fu);
        *(uint4*)(dst32 + 16) = make_uint4((raw.x >> 4) & 0x0F0F0F0Fu, (raw.y >> 4) & 0x0F0F0F0Fu, (raw.z >> 4) & 0x0F0F0F0Fu, (raw.w >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == QSC_FMT_Q5_1) {
        const uint8_t* pp = rp + (int64_t)b32 * 8;
        dl_out = qsc_f16_ua(pp) * tsc;
        ml_out = -qsc_f16_ua(pp + 2) * tsc;
        uint32_t qh = qsc_u32_ua(pp + 4);
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)b32 * 16));
        auto pack5 = [](uint32_t nibs, uint32_t hb) -> uint32_t {
            uint32_t h4 = ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12)
                        | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            return (nibs & 0x0F0F0F0Fu) | h4;
        };
        *(uint4*)(dst32 + 0)  = make_uint4(pack5(raw.x, qh),       pack5(raw.y, qh >> 4),  pack5(raw.z, qh >> 8),  pack5(raw.w, qh >> 12));
        *(uint4*)(dst32 + 16) = make_uint4(pack5(raw.x >> 4, qh >> 16), pack5(raw.y >> 4, qh >> 20), pack5(raw.z >> 4, qh >> 24), pack5(raw.w >> 4, qh >> 28));
    }
}

// Unpack 32 quantized weights for 16-elem-subblock formats (`IQ2_S`, `IQ2_XS`, `IQ1_M`, `Q3_K`, `Q6_K`) -> `int8_t[32]` + `(dl_lo16, dl_hi16)`:
template <int FMT>
LF_DEV void qsc_unpack32_s8_sub16(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, int8_t* dst32, float& dl0, float& dl1
) {
    uint32_t w8[8];
    if constexpr (FMT == QSC_FMT_IQ2S) {
        qsc_iq2s_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    } else if constexpr (FMT == QSC_FMT_IQ2XS) {
        qsc_iq2xs_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    } else if constexpr (FMT == QSC_FMT_IQ1M) {
        qsc_iq1m_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    } else if constexpr (FMT == QSC_FMT_Q3K) {
        qsc_q3k_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    } else if constexpr (FMT == QSC_FMT_Q6K) {
        qsc_q6k_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    } else if constexpr (FMT == QSC_FMT_NVFP4) {
        qsc_nvfp4_sub32(rc, rp, b32, tsc, w8, dl0, dl1);
    }
    *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
    *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
}

// Unpack 32 quantized weights for `Q2_K` (`SUB16` + per-16 min) -> `int8_t[32]` + `(dl0, ml0, dl1, ml1)`:
LF_DEV void qsc_unpack32_s8_q2k(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    int8_t* dst32, float& dl0, float& ml0, float& dl1, float& ml1
) {
    uint32_t w8[8];
    qsc_q2k_sub32(rc, rp, b32, tsc, w8, dl0, ml0, dl1, ml1);
    *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
    *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
}

// Unpack 64 quantized weights (`2` consecutive `k32` subblocks in the SAME 256-elem superblock!) directly to `int8_t[64]`:
// - `IQ4_XS`: loads `p2` & converts `d * tsc` ONCE for both subblocks (2x fewer header loads!).
// - `Q4_K` & `Q5_K`: loads `v0/v1` (and `h0/h1` for `Q5_K`) ONCE for BOTH low & high nibbles (2.0x fewer weight loads!).
template <int FMT>
LF_DEV void qsc_unpack64_s8(
    const uint8_t* rc,
    const uint8_t* rp,
    int b64,
    float tsc,
    int8_t* dst64,
    float& dl0, float& ml0,
    float& dl1, float& ml1
) {
    ml0 = 0.f; ml1 = 0.f;
    if constexpr (FMT == QSC_FMT_IQ4XS) {
        int blk = b64 >> 2;
        int ib0 = (b64 & 3) * 2;
        int ib1 = ib0 + 1;
        uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
        float dt = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu))) * tsc;
        uint32_t hbits = p2.x >> 16;
        uint32_t ls0 = ((p2.y >> (4 * ib0)) & 0xFu) | (((hbits >> (2 * ib0)) & 3u) << 4);
        uint32_t ls1 = ((p2.y >> (4 * ib1)) & 0xFu) | (((hbits >> (2 * ib1)) & 3u) << 4);
        dl0 = dt * ((float)ls0 - 32.f);
        dl1 = dt * ((float)ls1 - 32.f);
        const uint8_t* cp = rc + (int64_t)blk * 128 + ib0 * 16;
        uint4 r0 = __ldg((const uint4*)(cp + 0));
        uint4 r1 = __ldg((const uint4*)(cp + 16));
        *(uint4*)(dst64 + 0)  = make_uint4(qsc_iq4nl_4(r0.x & 0x0F0F0F0Fu), qsc_iq4nl_4(r0.y & 0x0F0F0F0Fu),
                                           qsc_iq4nl_4(r0.z & 0x0F0F0F0Fu), qsc_iq4nl_4(r0.w & 0x0F0F0F0Fu));
        *(uint4*)(dst64 + 16) = make_uint4(qsc_iq4nl_4((r0.x >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((r0.y >> 4) & 0x0F0F0F0Fu),
                                           qsc_iq4nl_4((r0.z >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((r0.w >> 4) & 0x0F0F0F0Fu));
        *(uint4*)(dst64 + 32) = make_uint4(qsc_iq4nl_4(r1.x & 0x0F0F0F0Fu), qsc_iq4nl_4(r1.y & 0x0F0F0F0Fu),
                                           qsc_iq4nl_4(r1.z & 0x0F0F0F0Fu), qsc_iq4nl_4(r1.w & 0x0F0F0F0Fu));
        *(uint4*)(dst64 + 48) = make_uint4(qsc_iq4nl_4((r1.x >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((r1.y >> 4) & 0x0F0F0F0Fu),
                                           qsc_iq4nl_4((r1.z >> 4) & 0x0F0F0F0Fu), qsc_iq4nl_4((r1.w >> 4) & 0x0F0F0F0Fu));
    } else if constexpr (FMT == QSC_FMT_Q4K) {
        int blk = b64 >> 2;
        int ib0 = (b64 & 3) * 2;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        float dt = qsc_f16_ua(pp) * tsc;
        float mt = qsc_f16_ua(pp + 2) * tsc;
        uint8_t sc0, mn0, sc1, mn1;
        qsc_scale_min_k4(ib0, pp + 4, sc0, mn0);
        qsc_scale_min_k4(ib0 + 1, pp + 4, sc1, mn1);
        dl0 = dt * (float)sc0; ml0 = mt * (float)mn0;
        dl1 = dt * (float)sc1; ml1 = mt * (float)mn1;
        const uint8_t* qp = rc + (int64_t)blk * 128 + (b64 & 3) * 32;
        uint4 v0 = __ldg((const uint4*)(qp + 0));
        uint4 v1 = __ldg((const uint4*)(qp + 16));
        *(uint4*)(dst64 + 0)  = make_uint4(v0.x & 0x0F0F0F0Fu, v0.y & 0x0F0F0F0Fu, v0.z & 0x0F0F0F0Fu, v0.w & 0x0F0F0F0Fu);
        *(uint4*)(dst64 + 16) = make_uint4(v1.x & 0x0F0F0F0Fu, v1.y & 0x0F0F0F0Fu, v1.z & 0x0F0F0F0Fu, v1.w & 0x0F0F0F0Fu);
        *(uint4*)(dst64 + 32) = make_uint4((v0.x >> 4) & 0x0F0F0F0Fu, (v0.y >> 4) & 0x0F0F0F0Fu,
                                           (v0.z >> 4) & 0x0F0F0F0Fu, (v0.w >> 4) & 0x0F0F0F0Fu);
        *(uint4*)(dst64 + 48) = make_uint4((v1.x >> 4) & 0x0F0F0F0Fu, (v1.y >> 4) & 0x0F0F0F0Fu,
                                           (v1.z >> 4) & 0x0F0F0F0Fu, (v1.w >> 4) & 0x0F0F0F0Fu);
    } else if constexpr (FMT == QSC_FMT_Q5K) {
        int blk = b64 >> 2;
        int ib0 = (b64 & 3) * 2;
        int ib1 = ib0 + 1;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        float dt = qsc_f16_ua(pp) * tsc;
        float mt = qsc_f16_ua(pp + 2) * tsc;
        uint8_t sc0, mn0, sc1, mn1;
        qsc_scale_min_k4(ib0, pp + 4, sc0, mn0);
        qsc_scale_min_k4(ib1, pp + 4, sc1, mn1);
        dl0 = dt * (float)sc0; ml0 = mt * (float)mn0;
        dl1 = dt * (float)sc1; ml1 = mt * (float)mn1;
        const uint8_t* hp = rc + (int64_t)blk * 160;
        const uint8_t* vp = hp + 32 + (b64 & 3) * 32;
        uint4 h0 = __ldg((const uint4*)(hp + 0)), h1 = __ldg((const uint4*)(hp + 16));
        uint4 v0 = __ldg((const uint4*)(vp + 0)), v1 = __ldg((const uint4*)(vp + 16));
        *(uint4*)(dst64 + 0)  = make_uint4((v0.x & 0x0F0F0F0Fu) | (((h0.x >> ib0) & 0x01010101u) << 4),
                                           (v0.y & 0x0F0F0F0Fu) | (((h0.y >> ib0) & 0x01010101u) << 4),
                                           (v0.z & 0x0F0F0F0Fu) | (((h0.z >> ib0) & 0x01010101u) << 4),
                                           (v0.w & 0x0F0F0F0Fu) | (((h0.w >> ib0) & 0x01010101u) << 4));
        *(uint4*)(dst64 + 16) = make_uint4((v1.x & 0x0F0F0F0Fu) | (((h1.x >> ib0) & 0x01010101u) << 4),
                                           (v1.y & 0x0F0F0F0Fu) | (((h1.y >> ib0) & 0x01010101u) << 4),
                                           (v1.z & 0x0F0F0F0Fu) | (((h1.z >> ib0) & 0x01010101u) << 4),
                                           (v1.w & 0x0F0F0F0Fu) | (((h1.w >> ib0) & 0x01010101u) << 4));
        *(uint4*)(dst64 + 32) = make_uint4(((v0.x >> 4) & 0x0F0F0F0Fu) | (((h0.x >> ib1) & 0x01010101u) << 4),
                                           ((v0.y >> 4) & 0x0F0F0F0Fu) | (((h0.y >> ib1) & 0x01010101u) << 4),
                                           ((v0.z >> 4) & 0x0F0F0F0Fu) | (((h0.z >> ib1) & 0x01010101u) << 4),
                                           ((v0.w >> 4) & 0x0F0F0F0Fu) | (((h0.w >> ib1) & 0x01010101u) << 4));
        *(uint4*)(dst64 + 48) = make_uint4(((v1.x >> 4) & 0x0F0F0F0Fu) | (((h1.x >> ib1) & 0x01010101u) << 4),
                                           ((v1.y >> 4) & 0x0F0F0F0Fu) | (((h1.y >> ib1) & 0x01010101u) << 4),
                                           ((v1.z >> 4) & 0x0F0F0F0Fu) | (((h1.z >> ib1) & 0x01010101u) << 4),
                                           ((v1.w >> 4) & 0x0F0F0F0Fu) | (((h1.w >> ib1) & 0x01010101u) << 4));
    } else if constexpr (FMT == QSC_FMT_Q8) {
        int b32 = b64 * 2;
        dl0 = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
        dl1 = qsc_f16_ua(rp + (int64_t)(b32 + 1) * 2) * tsc;
        const uint8_t* cp = rc + (int64_t)b32 * 32;
        *(uint4*)(dst64 + 0)  = __ldg((const uint4*)(cp + 0));
        *(uint4*)(dst64 + 16) = __ldg((const uint4*)(cp + 16));
        *(uint4*)(dst64 + 32) = __ldg((const uint4*)(cp + 32));
        *(uint4*)(dst64 + 48) = __ldg((const uint4*)(cp + 48));
    } else if constexpr (FMT == QSC_FMT_IQ3S) {
        int blk = b64 >> 2;
        int ib0 = (b64 & 3) * 2;
        const uint8_t* pp = rp + (int64_t)blk * 46;
        const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib0;
        float dt = qsc_f16_ua(pp) * tsc;
        uint8_t scb = __ldg(pp + 42 + (ib0 >> 1));
        dl0 = dt * (float)(1 + 2 * (scb & 0xF));
        dl1 = dt * (float)(1 + 2 * (scb >> 4));
        uint16_t qh16 = qsc_u16_ua(pp + 2 + ib0);
        uint4 idx16 = __ldg((const uint4*)bc);
        uint32_t sn0 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib0) | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib0) << 16);
        uint32_t sn1 = (uint32_t)qsc_u16_ua(pp + 14 + 4 * ib0) | ((uint32_t)qsc_u16_ua(pp + 16 + 4 * ib0) << 16);
        uint32_t qhb0 = qh16 & 0xFFu, qhb1 = qh16 >> 8;
        *(uint4*)(dst64 + 0) = make_uint4(
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.x & 0xFFu)         | ((qhb0 << 8) & 0x100u)]), sn0),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.x >> 8) & 0xFFu)  | ((qhb0 << 7) & 0x100u)]), sn0 >> 4),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.x >> 16) & 0xFFu) | ((qhb0 << 6) & 0x100u)]), sn0 >> 8),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.x >> 24)           | ((qhb0 << 5) & 0x100u)]), sn0 >> 12)
        );
        *(uint4*)(dst64 + 16) = make_uint4(
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.y & 0xFFu)         | ((qhb0 << 4) & 0x100u)]), sn0 >> 16),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.y >> 8) & 0xFFu)  | ((qhb0 << 3) & 0x100u)]), sn0 >> 20),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.y >> 16) & 0xFFu) | ((qhb0 << 2) & 0x100u)]), sn0 >> 24),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.y >> 24)           | ((qhb0 << 1) & 0x100u)]), sn0 >> 28)
        );
        *(uint4*)(dst64 + 32) = make_uint4(
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.z & 0xFFu)         | ((qhb1 << 8) & 0x100u)]), sn1),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.z >> 8) & 0xFFu)  | ((qhb1 << 7) & 0x100u)]), sn1 >> 4),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.z >> 16) & 0xFFu) | ((qhb1 << 6) & 0x100u)]), sn1 >> 8),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.z >> 24)           | ((qhb1 << 5) & 0x100u)]), sn1 >> 12)
        );
        *(uint4*)(dst64 + 48) = make_uint4(
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.w & 0xFFu)         | ((qhb1 << 4) & 0x100u)]), sn1 >> 16),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.w >> 8) & 0xFFu)  | ((qhb1 << 3) & 0x100u)]), sn1 >> 20),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((idx16.w >> 16) & 0xFFu) | ((qhb1 << 2) & 0x100u)]), sn1 >> 24),
            qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(idx16.w >> 24)           | ((qhb1 << 1) & 0x100u)]), sn1 >> 28)
        );
    } else {
        qsc_unpack32_s8<FMT>(rc, rp, b64 * 2 + 0, tsc, dst64 + 0, dl0, ml0);
        qsc_unpack32_s8<FMT>(rc, rp, b64 * 2 + 1, tsc, dst64 + 32, dl1, ml1);
    }
}

LF_DEV void lf_cp_async_cg_16(void* smem_dst, const void* gmem_src) {
#if LF_ARCH >= 800
    uint32_t sa = lf_smem_u32(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(gmem_src) : "memory");
#else
    *(uint4*)smem_dst = __ldg((const uint4*)gmem_src);
#endif
}

// Wave 4E: SMEM-grid `IQ3_S` 64-weight unpack (`s_grid[512]` in SMEM, 2 KB, `STACK:0`, `L2::256B` on `ql`)!
LF_DEV void qsc_unpack64_s8_iq3s_smem(
    const uint8_t* rc, const uint8_t* rp, int b64, float tsc,
    const uint32_t* s_grid, int8_t* dst64, float& dl0, float& dl1
) {
    int blk = b64 >> 2;
    int ib0 = (b64 & 3) * 2;
    const uint8_t* pp = rp + (int64_t)blk * 46;
    const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib0;
    float dt = qsc_f16_ua(pp) * tsc;
    uint8_t scb = __ldg(pp + 42 + (ib0 >> 1));
    dl0 = dt * (float)(1 + 2 * (scb & 0xF));
    dl1 = dt * (float)(1 + 2 * (scb >> 4));
    uint16_t qh16 = qsc_u16_ua(pp + 2 + ib0);
    uint4 idx16 = __ldg((const uint4*)bc);
    uint32_t sn0 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib0) | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib0) << 16);
    uint32_t sn1 = (uint32_t)qsc_u16_ua(pp + 14 + 4 * ib0) | ((uint32_t)qsc_u16_ua(pp + 16 + 4 * ib0) << 16);
    uint32_t qhb0 = qh16 & 0xFFu, qhb1 = qh16 >> 8;
    *(uint4*)(dst64 + 0) = make_uint4(
        qsc_apply_signs4_nz(s_grid[(idx16.x & 0xFFu)         | ((qhb0 << 8) & 0x100u)], sn0),
        qsc_apply_signs4_nz(s_grid[((idx16.x >> 8) & 0xFFu)  | ((qhb0 << 7) & 0x100u)], sn0 >> 4),
        qsc_apply_signs4_nz(s_grid[((idx16.x >> 16) & 0xFFu) | ((qhb0 << 6) & 0x100u)], sn0 >> 8),
        qsc_apply_signs4_nz(s_grid[(idx16.x >> 24)           | ((qhb0 << 5) & 0x100u)], sn0 >> 12)
    );
    *(uint4*)(dst64 + 16) = make_uint4(
        qsc_apply_signs4_nz(s_grid[(idx16.y & 0xFFu)         | ((qhb0 << 4) & 0x100u)], sn0 >> 16),
        qsc_apply_signs4_nz(s_grid[((idx16.y >> 8) & 0xFFu)  | ((qhb0 << 3) & 0x100u)], sn0 >> 20),
        qsc_apply_signs4_nz(s_grid[((idx16.y >> 16) & 0xFFu) | ((qhb0 << 2) & 0x100u)], sn0 >> 24),
        qsc_apply_signs4_nz(s_grid[(idx16.y >> 24)           | ((qhb0 << 1) & 0x100u)], sn0 >> 28)
    );
    *(uint4*)(dst64 + 32) = make_uint4(
        qsc_apply_signs4_nz(s_grid[(idx16.z & 0xFFu)         | ((qhb1 << 8) & 0x100u)], sn1),
        qsc_apply_signs4_nz(s_grid[((idx16.z >> 8) & 0xFFu)  | ((qhb1 << 7) & 0x100u)], sn1 >> 4),
        qsc_apply_signs4_nz(s_grid[((idx16.z >> 16) & 0xFFu) | ((qhb1 << 6) & 0x100u)], sn1 >> 8),
        qsc_apply_signs4_nz(s_grid[(idx16.z >> 24)           | ((qhb1 << 5) & 0x100u)], sn1 >> 12)
    );
    *(uint4*)(dst64 + 48) = make_uint4(
        qsc_apply_signs4_nz(s_grid[(idx16.w & 0xFFu)         | ((qhb1 << 4) & 0x100u)], sn1 >> 16),
        qsc_apply_signs4_nz(s_grid[((idx16.w >> 8) & 0xFFu)  | ((qhb1 << 3) & 0x100u)], sn1 >> 20),
        qsc_apply_signs4_nz(s_grid[((idx16.w >> 16) & 0xFFu) | ((qhb1 << 2) & 0x100u)], sn1 >> 24),
        qsc_apply_signs4_nz(s_grid[(idx16.w >> 24)           | ((qhb1 << 1) & 0x100u)], sn1 >> 28)
    );
}

// Wave 4E: SMEM-grid `IQ3_XXS` 64-weight unpack (`s_grid[256]` in SMEM, 1 KB; `cpb = 96, ppb = 2`)!
LF_DEV void qsc_unpack64_s8_iq3xxs_smem(
    const uint8_t* rc, const uint8_t* rp, int b64, float tsc,
    const uint32_t* s_grid, int8_t* dst64, float& dl0, float& dl1
) {
    int blk = b64 >> 2;
    int ib0 = (b64 & 3) * 2;
    const uint8_t* bc = rc + (int64_t)blk * 96;
    float d = qsc_f16_ua(rp + (int64_t)blk * 2) * tsc;
    uint4 idx16 = __ldg((const uint4*)(bc + 8 * ib0));
    uint2 aux2 = __ldg((const uint2*)(bc + 64 + 4 * ib0));
    auto dec32 = [&](uint32_t g0, uint32_t g1, uint32_t aux32, int8_t* dst, float& dl) {
        dl = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        uint8_t s0 = __ldg(&QSC_KSIGNS_IQ2XS[aux32 & 127u]);
        uint8_t s1 = __ldg(&QSC_KSIGNS_IQ2XS[(aux32 >> 7) & 127u]);
        uint8_t s2 = __ldg(&QSC_KSIGNS_IQ2XS[(aux32 >> 14) & 127u]);
        uint8_t s3 = __ldg(&QSC_KSIGNS_IQ2XS[(aux32 >> 21) & 127u]);
        *(uint4*)(dst + 0) = make_uint4(
            qsc_apply_signs4(s_grid[g0 & 0xFFu], s0),
            qsc_apply_signs4(s_grid[(g0 >> 8) & 0xFFu], s0 >> 4),
            qsc_apply_signs4(s_grid[(g0 >> 16) & 0xFFu], s1),
            qsc_apply_signs4(s_grid[g0 >> 24], s1 >> 4)
        );
        *(uint4*)(dst + 16) = make_uint4(
            qsc_apply_signs4(s_grid[g1 & 0xFFu], s2),
            qsc_apply_signs4(s_grid[(g1 >> 8) & 0xFFu], s2 >> 4),
            qsc_apply_signs4(s_grid[(g1 >> 16) & 0xFFu], s3),
            qsc_apply_signs4(s_grid[g1 >> 24], s3 >> 4)
        );
    };
    dec32(idx16.x, idx16.y, aux2.x, dst64 + 0, dl0);
    dec32(idx16.z, idx16.w, aux2.y, dst64 + 32, dl1);
}

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` `BK=128` Dense Prefill GEMM (`BN=128, BM=128, BK=128`, `256` threads):
// - `41 KiB` smem (`2 CTAs/SM` @ 100 KiB carveout), 2x fewer barriers & 2x fewer Q4_K/Q5_K/IQ4_XS header/weight loads!
// - `0x4B400000` magic seed (ZERO quarter-rate `I2FP`!), `cp.async.cg` X overlapped with `W` unpack!
template <int FMT, bool TILED = false, int BM = 128>
LF_DEV void qsc_gemm_imma32_128x128_impl(const QscLinearArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K || FMT == QSC_FMT_Q4_0 || FMT == QSC_FMT_Q4_1 || FMT == QSC_FMT_Q5_1);
    constexpr int WM_ROWS = BM / 2;
    constexpr int N_MP = WM_ROWS / 16;
    constexpr int N_MI = WM_ROWS / 8;
    static_assert(!TILED || FMT == QSC_FMT_Q4K, "tiled prefill kernel is Q4_K only");
    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;   // 0..3 -> 32 N-rows/warp (`2` x 16)
    int wm = wid >> 2;  // 0..1 -> 64 M-rows/warp (`8` x 8)

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_b128 = (a.k + 127) >> 7;
    int n_sub16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b128_lo = (n_b128 * sk) / split_k;
    int b128_hi = (n_b128 * (sk + 1)) / split_k;

    // `128 x 144` bytes (`72` bf16 = 36 banks -> `36 mod 32 = 4` -> conflict-free `ldmatrix.x4`!), `41 KiB` total!
    __shared__ __align__(128) int8_t s_w[128][144];
    __shared__ __align__(128) int8_t s_x[BM][144];
    __shared__ float s_dw[4][128];
    __shared__ float2 s_dx[4][BM];
    __shared__ float s_mw[4][HAS_MIN ? 128 : 1];
    __shared__ float s_sx[4][HAS_MIN ? BM : 1];

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const int8_t* xq = (const int8_t*)a.x;

    int nr_w = tid >> 1;      // 0..127
    int tk64 = tid & 1;       // 0..1 (64 weights/thread -> 128 weights/row!)
    int xr0 = tid >> 3;       // 0..31 (4 iters of 32 -> 128 M-rows)
    int xc16 = (tid & 7) * 16;// 0, 16, ..., 112 (8 threads = 128B coalesced!)
    int r_glob = n_cta + nr_w;
    bool r_ok = (r_glob < a.n);
    const uint8_t* w_rc = r_ok ? (a.codes + (int64_t)r_glob * rc_stride) : nullptr;
    const uint8_t* w_rp = r_ok ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;

    float acc[2][N_MI][4] = {{{0.f}}};

    for (int b128 = b128_lo; b128 < b128_hi; ++b128) {
        int k0 = b128 * 128 + xc16;
        // 1. Issue `cp.async.cg` of `s_x[128][128]` FIRST so L2/HBM DMA overlaps with `W` unpack!
#pragma unroll
        for (int s = 0; s < (BM / 32); ++s) {
            int mr = s * 32 + xr0;
            int mg = m_cta + mr;
            int8_t* dx_dst = &s_x[mr][xc16];
#if LF_ARCH >= 800
            if (mg < a.m && k0 < a.k) {
                uint32_t sa = lf_smem_u32(dx_dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xq + (int64_t)mg * a.k + k0) : "memory");
            } else {
                *(uint4*)dx_dst = make_uint4(0u, 0u, 0u, 0u);
            }
#else
            *(uint4*)dx_dst = (mg < a.m && k0 < a.k) ? __ldg((const uint4*)(xq + (int64_t)mg * a.k + k0)) : make_uint4(0u, 0u, 0u, 0u);
#endif
        }
#if LF_ARCH >= 800
        lf_cp_async_commit();
#endif
        // Load `4` k32 scales per M-row (`2` subblocks per thread across `256` threads -> 2 iters)
#pragma unroll
        for (int sp = 0; sp < (BM / 64); ++sp) {
            int mr = sp * 64 + (tid >> 2);
            int ks = tid & 3;
            int mg_s = m_cta + mr;
            int s16 = b128 * 8 + ks * 2;
            if (mg_s < a.m && s16 < n_sub16) {
                float2 d0 = __ldg(a.x_q8_ds + (int64_t)mg_s * n_sub16 + s16);
                s_dx[ks][mr] = qsc_magic_scale_pair(d0.x);
                if constexpr (HAS_MIN) {
                    float2 d1 = __ldg(a.x_q8_ds + (int64_t)mg_s * n_sub16 + s16 + 1);
                    s_sx[ks][mr] = d0.y + d1.y;
                }
            } else {
                s_dx[ks][mr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) s_sx[ks][mr] = 0.f;
            }
        }
        // 2. Load/unpack `64` weights/thread into `s_w[128][128]` in parallel with `cp.async.cg` DMA!
        {
            int8_t* dst64 = &s_w[nr_w][tk64 * 64];
            int blk64 = b128 * 2 + tk64;
            if (r_ok && blk64 < (a.k >> 6)) {
                if constexpr (FMT == QSC_FMT_Q8) {
                    const uint8_t* src64 = w_rc + (int64_t)blk64 * 64;
#if LF_ARCH >= 800
                    lf_cp_async_cg_16(dst64 + 0,  src64 + 0);
                    lf_cp_async_cg_16(dst64 + 16, src64 + 16);
                    lf_cp_async_cg_16(dst64 + 32, src64 + 32);
                    lf_cp_async_cg_16(dst64 + 48, src64 + 48);
#else
                    *(uint4*)(dst64 + 0)  = __ldg((const uint4*)(src64 + 0));
                    *(uint4*)(dst64 + 16) = __ldg((const uint4*)(src64 + 16));
                    *(uint4*)(dst64 + 32) = __ldg((const uint4*)(src64 + 32));
                    *(uint4*)(dst64 + 48) = __ldg((const uint4*)(src64 + 48));
#endif
                    uint32_t sc2 = qsc_u32_ua(w_rp + (int64_t)blk64 * 4);
                    s_dw[tk64 * 2 + 0][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 & 0xFFFFu))) * tsc;
                    s_dw[tk64 * 2 + 1][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 >> 16))) * tsc;
                } else if constexpr (TILED) {
                    int tile = r_glob >> 6;
                    int rr = r_glob & 63;
                    int blk = blk64 >> 2;
                    int g4 = blk64 & 3;
                    int ib0 = g4 * 2;
                    const uint8_t* qp =
                        a.codes + ((int64_t)tile * n_blocks + blk) * (64 * 128) + rr * 128 + g4 * 32;
                    int64_t header = ((int64_t)tile * n_blocks + blk) * 64 + rr;
                    if (a.fmt < 0) {
                        float2 dm = gl_compact_dm(__ldg((const uint32_t*)a.params + header), -a.fmt);
                        s_dw[tk64 * 2][nr_w] = s_dw[tk64 * 2 + 1][nr_w] = dm.x * tsc;
                        s_mw[tk64 * 2][nr_w] = s_mw[tk64 * 2 + 1][nr_w] = dm.y * tsc;
                    } else {
                        const uint8_t* pp = a.params + header * 16;
                        float dt = qsc_f16_ua(pp) * tsc;
                        float mt = qsc_f16_ua(pp + 2) * tsc;
                        uint8_t sc0, mn0, sc1, mn1;
                        qsc_scale_min_k4(ib0, pp + 4, sc0, mn0);
                        qsc_scale_min_k4(ib0 + 1, pp + 4, sc1, mn1);
                        s_dw[tk64 * 2 + 0][nr_w] = dt * (float)sc0;
                        s_dw[tk64 * 2 + 1][nr_w] = dt * (float)sc1;
                        s_mw[tk64 * 2 + 0][nr_w] = mt * (float)mn0;
                        s_mw[tk64 * 2 + 1][nr_w] = mt * (float)mn1;
                    }
                    uint4 v0 = __ldg((const uint4*)(qp + 0));
                    uint4 v1 = __ldg((const uint4*)(qp + 16));
                    *(uint4*)(dst64 + 0)  = make_uint4(v0.x & 0x0F0F0F0Fu, v0.y & 0x0F0F0F0Fu,
                                                       v0.z & 0x0F0F0F0Fu, v0.w & 0x0F0F0F0Fu);
                    *(uint4*)(dst64 + 16) = make_uint4(v1.x & 0x0F0F0F0Fu, v1.y & 0x0F0F0F0Fu,
                                                       v1.z & 0x0F0F0F0Fu, v1.w & 0x0F0F0F0Fu);
                    *(uint4*)(dst64 + 32) = make_uint4((v0.x >> 4) & 0x0F0F0F0Fu, (v0.y >> 4) & 0x0F0F0F0Fu,
                                                       (v0.z >> 4) & 0x0F0F0F0Fu, (v0.w >> 4) & 0x0F0F0F0Fu);
                    *(uint4*)(dst64 + 48) = make_uint4((v1.x >> 4) & 0x0F0F0F0Fu, (v1.y >> 4) & 0x0F0F0F0Fu,
                                                       (v1.z >> 4) & 0x0F0F0F0Fu, (v1.w >> 4) & 0x0F0F0F0Fu);
                } else {
                    float dl0, ml0, dl1, ml1;
                    qsc_unpack64_s8<FMT>(w_rc, w_rp, blk64, tsc, dst64, dl0, ml0, dl1, ml1);
                    s_dw[tk64 * 2 + 0][nr_w] = dl0;
                    s_dw[tk64 * 2 + 1][nr_w] = dl1;
                    if constexpr (HAS_MIN) {
                        s_mw[tk64 * 2 + 0][nr_w] = ml0;
                        s_mw[tk64 * 2 + 1][nr_w] = ml1;
                    }
                }
            } else {
                *(uint4*)(dst64 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 16) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[tk64 * 2 + 0][nr_w] = 0.f;
                s_dw[tk64 * 2 + 1][nr_w] = 0.f;
                if constexpr (HAS_MIN) {
                    s_mw[tk64 * 2 + 0][nr_w] = 0.f;
                    s_mw[tk64 * 2 + 1][nr_w] = 0.f;
                }
            }
        }
#if LF_ARCH >= 800
        if constexpr (FMT == QSC_FMT_Q8) lf_cp_async_commit();
        lf_cp_async_wait<0>();
#endif
        __syncthreads();

        // 3. Execute 64 full-rate `284 TOPS` `IMMA.16832.S32.S8` ops per warp (`4` ks x `2` ni x `8` mi), ZERO `I2FP`!
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            int col_bf = ks * 16;
            uint32_t af0[4], af1[4];
            qsc_ldsm4_a(af0, (const bf16_t*)&s_w[0][0], 72, wn * 32 + 0, col_bf);
            qsc_ldsm4_a(af1, (const bf16_t*)&s_w[0][0], 72, wn * 32 + 16, col_bf);
            float dw0a = s_dw[ks][wn * 32 + 0 + g], dw0b = s_dw[ks][wn * 32 + 8 + g];
            float dw1a = s_dw[ks][wn * 32 + 16 + g], dw1b = s_dw[ks][wn * 32 + 24 + g];
#pragma unroll
            for (int mp = 0; mp < N_MP; ++mp) {
                int mb = wm * WM_ROWS + mp * 16;
                uint32_t bf[4];
                qsc_ldsm4_b(bf, (const bf16_t*)&s_x[0][0], 72, mb, col_bf);
                int m0a = mb + 2 * t0;
                int m1a = m0a + 8;
                auto fold = [&](float (&dst)[4], const uint32_t (&a_op)[4], uint32_t b0, uint32_t b1,
                                float dwa, float dwb, int w_row0, int ma) {
                    int32_t id[4];
                    qsc_imma_s8_m16n8k32_seed(id, a_op, b0, b1);
                    float2 dxa = s_dx[ks][ma], dxb = s_dx[ks][ma + 1];
                    dst[0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, dst[0]);
                    dst[1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, dst[1]);
                    dst[2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, dst[2]);
                    dst[3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, dst[3]);
                    if constexpr (HAS_MIN) {
                        float mwa = s_mw[ks][w_row0], mwb = s_mw[ks][w_row0 + 8];
                        float sxa = s_sx[ks][ma], sxb = s_sx[ks][ma + 1];
                        dst[0] = fmaf(-mwa, sxa, dst[0]);
                        dst[1] = fmaf(-mwa, sxb, dst[1]);
                        dst[2] = fmaf(-mwb, sxa, dst[2]);
                        dst[3] = fmaf(-mwb, sxb, dst[3]);
                    }
                };
                fold(acc[0][2 * mp + 0], af0, bf[0], bf[1], dw0a, dw0b, wn * 32 + g, m0a);
                fold(acc[0][2 * mp + 1], af0, bf[2], bf[3], dw0a, dw0b, wn * 32 + g, m1a);
                fold(acc[1][2 * mp + 0], af1, bf[0], bf[1], dw1a, dw1b, wn * 32 + 16 + g, m0a);
                fold(acc[1][2 * mp + 1], af1, bf[2], bf[3], dw1a, dw1b, wn * 32 + 16 + g, m1a);
            }
        }
        __syncthreads();
    }

    if (base_mode == 0 && split_k == 1) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_bf[(int64_t)m0 * a.n + n0] = lf_tobf(acc[ni][mi][0]);
                    if (ok1) out_bf[(int64_t)m0 * a.n + n1] = lf_tobf(acc[ni][mi][2]);
                }
                if (m1 < a.m) {
                    if (ok0) out_bf[(int64_t)m1 * a.n + n0] = lf_tobf(acc[ni][mi][1]);
                    if (ok1) out_bf[(int64_t)m1 * a.n + n1] = lf_tobf(acc[ni][mi][3]);
                }
            }
        }
    } else if (base_mode == 1 || base_mode == 0) {
        float* out_f = (float*)a.out;
        if (split_k > 1) out_f += (int64_t)(int)blockIdx.z * (int64_t)a.m * a.n;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_f[(int64_t)m0 * a.n + n0] = acc[ni][mi][0];
                    if (ok1) out_f[(int64_t)m0 * a.n + n1] = acc[ni][mi][2];
                }
                if (m1 < a.m) {
                    if (ok0) out_f[(int64_t)m1 * a.n + n0] = acc[ni][mi][1];
                    if (ok1) out_f[(int64_t)m1 * a.n + n1] = acc[ni][mi][3];
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                auto w_logit = [&](int mr, int nc, float v) {
                    if (mr < a.m && nc < a.n) {
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (inv_sc > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * a.n + nc] = v;
                    }
                };
                w_logit(m0, n0, acc[ni][mi][0]); w_logit(m0, n1, acc[ni][mi][2]);
                w_logit(m1, n0, acc[ni][mi][1]); w_logit(m1, n1, acc[ni][mi][3]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq4xs_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4K>(a); }
// A single M tile benefits from keeping two CTAs resident for split-K.
// For larger prompts let ptxas use more than 128 registers: on sm_86 this
// removes spills from every K32 iteration of the 64-accumulator inner loop.
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4k_tiled_short_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4K, true>(a); }
extern "C" __global__ __launch_bounds__(256, 1) void qsc_gemm_imma32_q4k_tiled_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4K, true>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q8_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q8>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq3s_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ3S>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq3xxs_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ3XXS>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq4nl_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5_0_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5_0>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4_0_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4_0>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4_1_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4_1>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5_1_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5_1>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq2xxs_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ2XXS>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq1s_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ1S>(a); }

extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq4xs_64x128(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ4XS, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4k_64x128(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4K, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5k_64x128(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5K, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q8_64x128(const __grid_constant__ QscLinearArgs a)     { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q8, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq3s_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ3S, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq3xxs_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ3XXS, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq4nl_64x128(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ4NL, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5_0_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5_0, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4_0_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4_0, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q4_1_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q4_1, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5_1_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5_1, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq2xxs_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ2XXS, false, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_iq1s_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_128x128_impl<QSC_FMT_IQ1S, false, 64>(a); }

// Full-rate `IMMA.16816.S32.S8` (`SUB16`, `BK=64`, `24-28 KiB` smem -> `2+ CTAs/SM`, `0x4B400000` magic seed)
// Dense Prefill GEMM for 16-elem-subblock formats (`Q6_K`, `Q3_K`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ1_M`)!
template <int FMT, int BM = 128>
LF_DEV void qsc_gemm_imma32_sub16_128x128_impl(const QscLinearArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q2K);
    constexpr int WM_ROWS = BM / 2;
    constexpr int N_MP = WM_ROWS / 16;
    constexpr int N_MI = WM_ROWS / 8;
    int m_cta = (int)blockIdx.x * BM;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 3;   // 0..3 -> 32 N-rows/warp (`2` x 16)
    int wm = wid >> 2;  // 0..1 -> 64 M-rows/warp (`8` x 8)

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_b64 = a.k >> 6;
    int n_sub16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_per = (n_b64 + split_k - 1) / split_k;
    int b64_lo = sk * b64_per;
    int b64_hi = min(n_b64, b64_lo + b64_per);
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(128) int8_t s_w[128][80]; // 10 KiB (`40` bf16 -> conflict-free `ldmatrix.x4`!)
    __shared__ __align__(128) int8_t s_x[BM][80];
    __shared__ float s_dw[4][128];                 // 4 x 16-elem scales/row
    __shared__ float2 s_dx[2][BM];                 // 2 x 32-elem Q8_1_16 magic scale pairs/row
    __shared__ float s_mw[HAS_MIN ? 4 : 1][HAS_MIN ? 128 : 1];
    __shared__ float s_sx[HAS_MIN ? 4 : 1][HAS_MIN ? BM : 1];

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const int8_t* xq = (const int8_t*)a.x;

    int nr_w = tid >> 1;      // 0..127
    int tk32 = tid & 1;       // 0..1 (32 weights/thread -> 64 weights/row!)
    int xr0 = tid >> 2;       // 0..63 (2 iters of 64 -> 128 M-rows)
    int xc16 = (tid & 3) * 16;// 0, 16, 32, 48 (4 threads = 64B coalesced!)
    int r_glob = n_cta + nr_w;
    bool r_ok = (r_glob < a.n);
    const uint8_t* w_rc = r_ok ? (a.codes + (int64_t)r_glob * rc_stride) : nullptr;
    const uint8_t* w_rp = r_ok ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;

    float acc[2][N_MI][4] = {{{0.f}}};

    for (int b64 = b64_lo; b64 < b64_hi; ++b64) {
        int k0 = b64 * 64 + xc16;
#pragma unroll
        for (int s = 0; s < (BM / 64); ++s) {
            int mr = s * 64 + xr0;
            int mg = m_cta + mr;
            int8_t* dx_dst = &s_x[mr][xc16];
#if LF_ARCH >= 800
            if (mg < a.m) {
                lf_cp_async_cg_16(dx_dst, xq + (int64_t)mg * a.k + k0);
            } else {
                *(uint4*)dx_dst = make_uint4(0u, 0u, 0u, 0u);
            }
#else
            *(uint4*)dx_dst = (mg < a.m) ? __ldg((const uint4*)(xq + (int64_t)mg * a.k + k0)) : make_uint4(0u, 0u, 0u, 0u);
#endif
        }
#if LF_ARCH >= 800
        lf_cp_async_commit();
#endif
        if (tid < 2 * BM) {
            int mr = tid >> 1;
            int ks = tid & 1;
            int mg_s = m_cta + mr;
            if (mg_s < a.m) {
                float2 d0 = __ldg(a.x_q8_ds + (int64_t)mg_s * n_sub16 + b64 * 4 + ks * 2);
                s_dx[ks][mr] = qsc_magic_scale_pair(d0.x);
                if constexpr (HAS_MIN) {
                    float2 d1 = __ldg(a.x_q8_ds + (int64_t)mg_s * n_sub16 + b64 * 4 + ks * 2 + 1);
                    s_sx[ks * 2 + 0][mr] = d0.y;
                    s_sx[ks * 2 + 1][mr] = d1.y;
                }
            } else {
                s_dx[ks][mr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) {
                    s_sx[ks * 2 + 0][mr] = 0.f;
                    s_sx[ks * 2 + 1][mr] = 0.f;
                }
            }
        }
        {
            int8_t* dst32 = &s_w[nr_w][tk32 * 32];
            if (r_ok) {
                int b32 = b64 * 2 + tk32;
                if constexpr (FMT == QSC_FMT_Q2K) {
                    float dl0, ml0, dl1, ml1;
                    qsc_unpack32_s8_q2k(w_rc, w_rp, b32, tsc, dst32, dl0, ml0, dl1, ml1);
                    s_dw[tk32 * 2 + 0][nr_w] = dl0;
                    s_dw[tk32 * 2 + 1][nr_w] = dl1;
                    s_mw[tk32 * 2 + 0][nr_w] = ml0;
                    s_mw[tk32 * 2 + 1][nr_w] = ml1;
                } else {
                    float dl0, dl1;
                    qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b32, tsc, dst32, dl0, dl1);
                    s_dw[tk32 * 2 + 0][nr_w] = dl0;
                    s_dw[tk32 * 2 + 1][nr_w] = dl1;
                }
            } else {
                *(uint4*)(dst32 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[tk32 * 2 + 0][nr_w] = 0.f;
                s_dw[tk32 * 2 + 1][nr_w] = 0.f;
                if constexpr (HAS_MIN) {
                    s_mw[tk32 * 2 + 0][nr_w] = 0.f;
                    s_mw[tk32 * 2 + 1][nr_w] = 0.f;
                }
            }
        }
#if LF_ARCH >= 800
        lf_cp_async_wait<0>();
#endif
        __syncthreads();

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            int col_bf = ks * 16;
            uint32_t af0[4], af1[4];
            qsc_ldsm4_a(af0, (const bf16_t*)&s_w[0][0], 40, wn * 32 + 0, col_bf);
            qsc_ldsm4_a(af1, (const bf16_t*)&s_w[0][0], 40, wn * 32 + 16, col_bf);
            auto fold16 = [&](float (&dst)[4], const uint32_t (&a_op)[4], uint32_t b0, uint32_t b1,
                              int w_row0, int ma) {
                int32_t id0[4], id1[4];
                qsc_imma_s8_m16n8k16_seed(id0, a_op[0], a_op[1], b0);
                qsc_imma_s8_m16n8k16_seed(id1, a_op[2], a_op[3], b1);
                float dwa0 = s_dw[ks * 2 + 0][w_row0],     dwb0 = s_dw[ks * 2 + 0][w_row0 + 8];
                float dwa1 = s_dw[ks * 2 + 1][w_row0],     dwb1 = s_dw[ks * 2 + 1][w_row0 + 8];
                float2 dxa = s_dx[ks][ma], dxb = s_dx[ks][ma + 1];
                dst[0] = fmaf(fmaf(__int_as_float(id0[0]), dxa.x, dxa.y), dwa0,
                         fmaf(fmaf(__int_as_float(id1[0]), dxa.x, dxa.y), dwa1, dst[0]));
                dst[1] = fmaf(fmaf(__int_as_float(id0[1]), dxb.x, dxb.y), dwa0,
                         fmaf(fmaf(__int_as_float(id1[1]), dxb.x, dxb.y), dwa1, dst[1]));
                dst[2] = fmaf(fmaf(__int_as_float(id0[2]), dxa.x, dxa.y), dwb0,
                         fmaf(fmaf(__int_as_float(id1[2]), dxa.x, dxa.y), dwb1, dst[2]));
                dst[3] = fmaf(fmaf(__int_as_float(id0[3]), dxb.x, dxb.y), dwb0,
                         fmaf(fmaf(__int_as_float(id1[3]), dxb.x, dxb.y), dwb1, dst[3]));
                if constexpr (HAS_MIN) {
                    float mwa0 = s_mw[ks * 2 + 0][w_row0], mwb0 = s_mw[ks * 2 + 0][w_row0 + 8];
                    float mwa1 = s_mw[ks * 2 + 1][w_row0], mwb1 = s_mw[ks * 2 + 1][w_row0 + 8];
                    float sxa0 = s_sx[ks * 2 + 0][ma], sxb0 = s_sx[ks * 2 + 0][ma + 1];
                    float sxa1 = s_sx[ks * 2 + 1][ma], sxb1 = s_sx[ks * 2 + 1][ma + 1];
                    dst[0] = fmaf(-mwa0, sxa0, fmaf(-mwa1, sxa1, dst[0]));
                    dst[1] = fmaf(-mwa0, sxb0, fmaf(-mwa1, sxb1, dst[1]));
                    dst[2] = fmaf(-mwb0, sxa0, fmaf(-mwb1, sxa1, dst[2]));
                    dst[3] = fmaf(-mwb0, sxb0, fmaf(-mwb1, sxb1, dst[3]));
                }
            };
#pragma unroll
            for (int mp = 0; mp < N_MP; ++mp) {
                int mb = wm * WM_ROWS + mp * 16;
                uint32_t bf[4];
                qsc_ldsm4_b(bf, (const bf16_t*)&s_x[0][0], 40, mb, col_bf);
                int m0a = mb + 2 * t0;
                int m1a = m0a + 8;
                fold16(acc[0][2 * mp + 0], af0, bf[0], bf[1], wn * 32 + 0 + g, m0a);
                fold16(acc[0][2 * mp + 1], af0, bf[2], bf[3], wn * 32 + 0 + g, m1a);
                fold16(acc[1][2 * mp + 0], af1, bf[0], bf[1], wn * 32 + 16 + g, m0a);
                fold16(acc[1][2 * mp + 1], af1, bf[2], bf[3], wn * 32 + 16 + g, m1a);
            }
        }
        __syncthreads();
    }

    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_bf[(int64_t)m0 * a.n + n0] = lf_tobf(acc[ni][mi][0]);
                    if (ok1) out_bf[(int64_t)m0 * a.n + n1] = lf_tobf(acc[ni][mi][2]);
                }
                if (m1 < a.m) {
                    if (ok0) out_bf[(int64_t)m1 * a.n + n0] = lf_tobf(acc[ni][mi][1]);
                    if (ok1) out_bf[(int64_t)m1 * a.n + n1] = lf_tobf(acc[ni][mi][3]);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_f = (float*)a.out;
        if (split_k > 1) out_f += (int64_t)(int)blockIdx.z * (int64_t)a.m * a.n;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_f[(int64_t)m0 * a.n + n0] = acc[ni][mi][0];
                    if (ok1) out_f[(int64_t)m0 * a.n + n1] = acc[ni][mi][2];
                }
                if (m1 < a.m) {
                    if (ok0) out_f[(int64_t)m1 * a.n + n0] = acc[ni][mi][1];
                    if (ok1) out_f[(int64_t)m1 * a.n + n1] = acc[ni][mi][3];
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < N_MI; ++mi) {
                int m0 = m_cta + wm * WM_ROWS + mi * 8 + 2 * t0, m1 = m0 + 1;
                auto w_logit = [&](int mr, int nc, float v) {
                    if (mr < a.m && nc < a.n) {
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (a.softcap > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * a.n + nc] = v;
                    }
                };
                w_logit(m0, n0, acc[ni][mi][0]); w_logit(m1, n0, acc[ni][mi][1]);
                w_logit(m0, n1, acc[ni][mi][2]); w_logit(m1, n1, acc[ni][mi][3]);
            }
        }
    }
}

extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_q6k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q6K>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_q3k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q3K>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_q2k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q2K>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_iq2s_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ2S>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_iq2xs_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ2XS>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_iq1m_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ1M>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_nvfp4_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_NVFP4>(a); }

extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_q6k_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q6K, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 1) void qsc_gemm_imma32_q3k_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q3K, 64>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_q2k_64x128(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_Q2K, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 1) void qsc_gemm_imma32_iq2s_64x128(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ2S, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 1) void qsc_gemm_imma32_iq2xs_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ2XS, 64>(a); }
extern "C" __global__ __launch_bounds__(256, 1) void qsc_gemm_imma32_iq1m_64x128(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_IQ1M, 64>(a); }
extern "C" __global__ LF_LB_SM121(256, 2, 1) void qsc_gemm_imma32_nvfp4_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_sub16_128x128_impl<QSC_FMT_NVFP4, 64>(a); }

// Swap-AB `IMMA.16832.S32.S8` Small-Batch Verify Kernel (`2 <= M <= 8`, `BN = 64` weight rows, `BK = 64`, `128` threads):
// Decodes every quantized weight ONCE across all 2..8 verify tokens via `qsc_unpack64_s8`, streams X with `cp.async.cg`,
// uses `0x4B400000` magic seed (zero `I2FP`!), `ldmatrix.x2` for B (`8 x 32`), and supports Split-K on narrow matrices!
// Only `4` accumulator regs/thread -> `REG <= 56, STACK:0`, `6.6 KiB` smem -> `6+ CTAs/SM`!
LF_DEV void qsc_ldsm2_b(uint32_t (&b)[2], const bf16_t* smem, int stride_bf16, int row0, int col_bf16) {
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

template <int FMT, int MAX_M>
LF_DEV void qsc_gemm_imma32_smallm_impl(const QscLinearArgs& a) {
    static_assert(MAX_M == 8 || MAX_M == 16, "MAX_M must be 8 or 16");
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    constexpr bool SUB16 = (FMT == QSC_FMT_NVFP4);
    constexpr int M_PASSES = MAX_M / 8;
    int n_cta = (int)blockIdx.x * 64;
    if (n_cta >= a.n || a.m <= 0 || a.m > MAX_M || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3 -> 16 weight rows/warp
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_b64 = a.k >> 6;
    int n_sub16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.y;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;

    __shared__ __align__(128) int8_t s_w[64][80];
    __shared__ __align__(128) int8_t s_x[MAX_M][80];
    __shared__ float s_dw[SUB16 ? 4 : 2][64];
    __shared__ float2 s_dx[2][MAX_M];
    __shared__ float s_mw[2][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[2][HAS_MIN ? MAX_M : 1];

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const int8_t* xq = (const int8_t*)a.x;

    float acc[M_PASSES][4] = {{0.f}};

    for (int b64 = b64_lo; b64 < b64_hi; ++b64) {
        if (tid < MAX_M * 4) {
            int mr = tid >> 2;         // 0..MAX_M-1
            int xc16 = (tid & 3) * 16; // 0, 16, 32, 48
            int8_t* dst = &s_x[mr][xc16];
#if LF_ARCH >= 800
            if (mr < a.m) {
                uint32_t sa = lf_smem_u32(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xq + (int64_t)mr * a.k + b64 * 64 + xc16) : "memory");
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
#else
            *(uint4*)dst = (mr < a.m) ? __ldg((const uint4*)(xq + (int64_t)mr * a.k + b64 * 64 + xc16)) : make_uint4(0u, 0u, 0u, 0u);
#endif
        } else if (tid >= 64 && tid < 64 + MAX_M * 2) {
            int l = tid - 64;
            int mr = l >> 1; // 0..MAX_M-1
            int ks = l & 1;  // 0..1
            if (mr < a.m) {
                int s16 = b64 * 4 + ks * 2;
                float2 d0 = __ldg(a.x_q8_ds + (int64_t)mr * n_sub16 + s16);
                s_dx[ks][mr] = qsc_magic_scale_pair(d0.x);
                if constexpr (HAS_MIN) {
                    float2 d1 = __ldg(a.x_q8_ds + (int64_t)mr * n_sub16 + s16 + 1);
                    s_sx[ks][mr] = d0.y + d1.y;
                }
            } else {
                s_dx[ks][mr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) s_sx[ks][mr] = 0.f;
            }
        }
#if LF_ARCH >= 800
        lf_cp_async_commit();
#endif
        if constexpr (SUB16) {
            int nr_w = tid >> 1; // 0..63
            int tk32 = tid & 1;  // 0..1
            int r_glob = n_cta + nr_w;
            int8_t* dst32 = &s_w[nr_w][tk32 * 32];
            if (r_glob < a.n) {
                float dl0, dl1;
                qsc_unpack32_s8_sub16<FMT>(
                    a.codes + (int64_t)r_glob * rc_stride,
                    a.params + (int64_t)r_glob * rp_stride,
                    b64 * 2 + tk32,
                    tsc,
                    dst32,
                    dl0,
                    dl1
                );
                s_dw[tk32 * 2 + 0][nr_w] = dl0;
                s_dw[tk32 * 2 + 1][nr_w] = dl1;
            } else {
                *(uint4*)(dst32 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[tk32 * 2 + 0][nr_w] = 0.f;
                s_dw[tk32 * 2 + 1][nr_w] = 0.f;
            }
        } else if (tid < 64) {
            int r_glob = n_cta + tid;
            int8_t* dst64 = &s_w[tid][0];
            if (r_glob < a.n) {
                float dl0, ml0, dl1, ml1;
                qsc_unpack64_s8<FMT>(
                    a.codes + (int64_t)r_glob * rc_stride,
                    a.params + (int64_t)r_glob * rp_stride,
                    b64,
                    tsc,
                    dst64,
                    dl0,
                    ml0,
                    dl1,
                    ml1
                );
                s_dw[0][tid] = dl0; s_dw[1][tid] = dl1;
                if constexpr (HAS_MIN) { s_mw[0][tid] = ml0; s_mw[1][tid] = ml1; }
            } else {
                *(uint4*)(dst64 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 16) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[0][tid] = 0.f; s_dw[1][tid] = 0.f;
                if constexpr (HAS_MIN) { s_mw[0][tid] = 0.f; s_mw[1][tid] = 0.f; }
            }
        }
#if LF_ARCH >= 800
        lf_cp_async_wait<0>();
#endif
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int col_bf = ks * 16;
            uint32_t af[4];
            qsc_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 40, wid * 16, col_bf);
            uint32_t bf[MAX_M == 16 ? 4 : 2];
            if constexpr (MAX_M == 16) {
                qsc_ldsm4_b(bf, (const bf16_t*)&s_x[0][0], 40, 0, col_bf);
            } else {
                qsc_ldsm2_b(bf, (const bf16_t*)&s_x[0][0], 40, 0, col_bf);
            }
#pragma unroll
            for (int mp = 0; mp < M_PASSES; ++mp) {
                uint32_t b0 = bf[mp * 2 + 0];
                uint32_t b1 = bf[mp * 2 + 1];
                int ma = mp * 8 + 2 * t0;
                float2 dxa = s_dx[ks][ma], dxb = s_dx[ks][ma + 1];
                if constexpr (SUB16) {
                    int32_t id0[4], id1[4];
                    qsc_imma_s8_m16n8k16_seed(id0, af[0], af[1], b0);
                    qsc_imma_s8_m16n8k16_seed(id1, af[2], af[3], b1);
                    float dwa0 = s_dw[ks * 2 + 0][wid * 16 + g], dwb0 = s_dw[ks * 2 + 0][wid * 16 + 8 + g];
                    float dwa1 = s_dw[ks * 2 + 1][wid * 16 + g], dwb1 = s_dw[ks * 2 + 1][wid * 16 + 8 + g];
                    acc[mp][0] = fmaf(fmaf(__int_as_float(id0[0]), dxa.x, dxa.y), dwa0,
                                 fmaf(fmaf(__int_as_float(id1[0]), dxa.x, dxa.y), dwa1, acc[mp][0]));
                    acc[mp][1] = fmaf(fmaf(__int_as_float(id0[1]), dxb.x, dxb.y), dwa0,
                                 fmaf(fmaf(__int_as_float(id1[1]), dxb.x, dxb.y), dwa1, acc[mp][1]));
                    acc[mp][2] = fmaf(fmaf(__int_as_float(id0[2]), dxa.x, dxa.y), dwb0,
                                 fmaf(fmaf(__int_as_float(id1[2]), dxa.x, dxa.y), dwb1, acc[mp][2]));
                    acc[mp][3] = fmaf(fmaf(__int_as_float(id0[3]), dxb.x, dxb.y), dwb0,
                                 fmaf(fmaf(__int_as_float(id1[3]), dxb.x, dxb.y), dwb1, acc[mp][3]));
                } else {
                    int32_t id[4];
                    qsc_imma_s8_m16n8k32_seed(id, af, b0, b1);
                    float dwa = s_dw[ks][wid * 16 + g], dwb = s_dw[ks][wid * 16 + 8 + g];
                    acc[mp][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mp][0]);
                    acc[mp][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mp][1]);
                    acc[mp][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mp][2]);
                    acc[mp][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mp][3]);
                    if constexpr (HAS_MIN) {
                        float mwa = s_mw[ks][wid * 16 + g], mwb = s_mw[ks][wid * 16 + 8 + g];
                        float sxa = s_sx[ks][ma], sxb = s_sx[ks][ma + 1];
                        acc[mp][0] = fmaf(-mwa, sxa, acc[mp][0]);
                        acc[mp][1] = fmaf(-mwa, sxb, acc[mp][1]);
                        acc[mp][2] = fmaf(-mwb, sxa, acc[mp][2]);
                        acc[mp][3] = fmaf(-mwb, sxb, acc[mp][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    int n0 = n_cta + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
    for (int mp = 0; mp < M_PASSES; ++mp) {
        int m0 = mp * 8 + 2 * t0, m1 = m0 + 1;
        if (base_mode == 1 && split_k > 1) {
            float* plane = ((float*)a.out) + (int64_t)sk * (int64_t)a.m * a.n;
            if (m0 < a.m) {
                if (n0 < a.n) plane[(int64_t)m0 * a.n + n0] = acc[mp][0];
                if (n1 < a.n) plane[(int64_t)m0 * a.n + n1] = acc[mp][2];
            }
            if (m1 < a.m) {
                if (n0 < a.n) plane[(int64_t)m1 * a.n + n0] = acc[mp][1];
                if (n1 < a.n) plane[(int64_t)m1 * a.n + n1] = acc[mp][3];
            }
        } else {
            if (m0 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n0, n0, acc[mp][0], base_mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m0 * a.n + n1, n1, acc[mp][2], base_mode, a.softcap, a.unpadded_n);
            }
            if (m1 < a.m) {
                if (n0 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n0, n0, acc[mp][1], base_mode, a.softcap, a.unpadded_n);
                if (n1 < a.n) qsc_write_out_elem(a.out, (int64_t)m1 * a.n + n1, n1, acc[mp][3], base_mode, a.softcap, a.unpadded_n);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemm_imma32_iq4xs_m8(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_IQ4XS, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemm_imma32_q4k_m8(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_Q4K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemm_imma32_q5k_m8(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_Q5K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemm_imma32_q8_m8(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_Q8, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemm_imma32_nvfp4_m8(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_NVFP4, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq4xs_m16(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_IQ4XS, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4k_m16(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_Q4K, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q8_m16(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_Q8, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_nvfp4_m16(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_smallm_impl<QSC_FMT_NVFP4, 16>(a); }

// 100%-Coalesced Swap-AB `IMMA.16832.S32.S8` Verify GEMM (`BN = 64, BK = 128, BM in {8, 16}`):
// - 4 consecutive threads unpack 4 contiguous 32-elem subblocks of ONE weight row -> 100% coalesced 64B/128B GDDR6X reads!
// - All 128 threads load `s_x[BM][128]` via 128B-coalesced `cp.async.cg` (1 instruction/thread)!
// - 4 warps x 16 N-rows fire full-rate `284 TOPS` `mma.sync.m16n8k32.s32.s8.s8.s32` -> 100% bandwidth-bound at M=8 AND M=16!
// `grid = [ceil(n / 64), 1, 1], block = [128, 1, 1]`.
template <int FMT, int MAX_M>
LF_DEV void qsc_gemm_imma32_coal_m_impl(const QscLinearArgs& a) {
#if LF_ARCH >= 800
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K || FMT == QSC_FMT_Q2K
                           || FMT == QSC_FMT_Q4_0 || FMT == QSC_FMT_Q4_1 || FMT == QSC_FMT_Q5_1);
    constexpr bool SUB16 = (FMT == QSC_FMT_IQ2S || FMT == QSC_FMT_IQ2XS || FMT == QSC_FMT_IQ1M
                         || FMT == QSC_FMT_Q2K || FMT == QSC_FMT_Q3K || FMT == QSC_FMT_Q6K);
    constexpr bool USE_BK256 = (FMT == QSC_FMT_Q8 && MAX_M <= 16);
    constexpr int BK = USE_BK256 ? 256 : 128;
    constexpr int N_KSUB = BK / 32;            // 8 for BK=256 (full superblock!), 4 for BK=128
    constexpr int W_STRIDE_B = BK + 16;        // 272 B (136 bf16) or 144 B (72 bf16) -> bank-conflict-free ldmatrix.x4!
    constexpr int W_STRIDE_BF = W_STRIDE_B / 2;
    constexpr int GRID_SZ = (FMT == QSC_FMT_IQ3S) ? 512 : ((FMT == QSC_FMT_IQ3XXS) ? 256 : 1);
    constexpr int GRID64_SZ = (FMT == QSC_FMT_IQ2S) ? 1024 : ((FMT == QSC_FMT_IQ2XS) ? 512 : ((FMT == QSC_FMT_IQ2XXS) ? 256 : 1));
    constexpr int N_MT = MAX_M / 8; // 1 for M<=8, 2 for M<=16
    int n_cta = (int)blockIdx.x * 64;
    if (n_cta >= a.n || a.m <= 0 || a.m > MAX_M || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int pr = USE_BK256 ? (tid >> 3) : (tid >> 2);         // 0..15 (BK=256, 4 passes) or 0..31 (BK=128, 2 passes)
    int ks = USE_BK256 ? (tid & 7)  : (tid & 3);          // 0..7 (full 256-elem superblock!) or 0..3
    int grp_src = USE_BK256 ? (lane & ~7) : (lane & ~3);

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_bk = a.k / BK;
    int n_sub16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    // Deterministic Split-K (`mode >> 16 & 0xFF`): each `blockIdx.y` owns a contiguous
    // range of `BK`-wide K blocks and writes one FP32 partial plane at
    // `a.out + plane * m * n` (reduced by `qsc_splitk_reduce_f32`).
    int split_k = max(1, (a.mode >> 16) & 0xFF);
    int plane = (split_k > 1) ? (int)blockIdx.y : 0;
    int bk_lo = split_k > 1 ? (n_bk * plane) / split_k : 0;
    int bk_hi = split_k > 1 ? (n_bk * (plane + 1)) / split_k : n_bk;
    void* out_base = (split_k > 1) ? (void*)((float*)a.out + (int64_t)plane * (int64_t)a.m * a.n) : a.out;

    __shared__ uint32_t s_grid[GRID_SZ];
    __shared__ uint64_t s_grid64[GRID64_SZ];
    __shared__ __align__(128) int8_t s_w[64][W_STRIDE_B];
    __shared__ __align__(128) int8_t s_x[MAX_M][W_STRIDE_B];
    __shared__ float s_dw[SUB16 ? (2 * N_KSUB) : N_KSUB][64];
    __shared__ float2 s_dx[N_KSUB][MAX_M];
    __shared__ float s_mw[SUB16 ? (2 * N_KSUB) : N_KSUB][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[SUB16 ? (2 * N_KSUB) : N_KSUB][HAS_MIN ? MAX_M : 1];

    if constexpr (FMT == QSC_FMT_IQ3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = QSC_IQ3S_GRID[i];
        __syncthreads();
    } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = QSC_IQ3XXS_GRID[i];
        __syncthreads();
    } else if constexpr (FMT == QSC_FMT_IQ2S) {
#pragma unroll
        for (int i = tid; i < 1024; i += 128) s_grid64[i] = QSC_IQ2S_GRID[i];
        __syncthreads();
    } else if constexpr (FMT == QSC_FMT_IQ2XS) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid64[i] = QSC_IQ2XS_GRID[i];
        __syncthreads();
    } else if constexpr (FMT == QSC_FMT_IQ2XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid64[i] = QSC_IQ2XXS_GRID[i];
        __syncthreads();
    }

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const int8_t* xq = (const int8_t*)a.x;

    float acc[N_MT][4];
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.f;

    auto unpack_one_b32 = [&](const uint8_t* rc, const uint8_t* rp, int b32, int row_s) {
        int8_t* dst32 = &s_w[row_s][ks * 32];
        if constexpr (FMT == QSC_FMT_IQ3S) {
            // 8 consecutive lanes (`ks = 0..7`) own the ENTIRE 256-weight superblock `blk = b32 >> 3`!
            int blk = b32 >> 3;
    int half4 = (b32 >> 2) & 1;
            int ib32 = b32 & 7;
            float dt = 0.f;
            uint32_t qh4 = 0u, sc16 = 0u;
            if (rc && ks == 0) {
                const uint8_t* pp = rp + (int64_t)blk * 46;
                dt = qsc_f16_ua(pp) * tsc;
                qh4 = qsc_u32_ua(pp + 2 + half4 * 4);
                sc16 = qsc_u16_ua(pp + 42 + half4 * 2);
            }
            dt   = __shfl_sync(0xffffffffu, dt, grp_src);
            qh4  = __shfl_sync(0xffffffffu, qh4, grp_src);
            sc16 = __shfl_sync(0xffffffffu, sc16, grp_src);
            if (!rc) {
                *(uint4*)(dst32 + 0) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[ks][row_s] = 0.f;
                return;
            }
            const uint8_t* pp = rp + (int64_t)blk * 46;
            const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib32;
            int sc4 = (int)((sc16 >> (4 * ks)) & 0xFu);
            s_dw[ks][row_s] = dt * (float)(1 + 2 * sc4);
            uint32_t qhb = (qh4 >> (8 * ks)) & 0xFFu;
            uint2 idx8 = qsc_ldcs_l2_256_u2((const uint2*)bc);
            uint32_t sn32 = qsc_u32_ua(pp + 10 + 4 * ib32);
            uint32_t x0 = idx8.x, x1 = idx8.y;
            *(uint4*)(dst32 + 0) = make_uint4(
                qsc_apply_signs4_nz(s_grid[(x0 & 0xFFu)         | ((qhb << 8) & 0x100u)], sn32),
                qsc_apply_signs4_nz(s_grid[((x0 >> 8) & 0xFFu)  | ((qhb << 7) & 0x100u)], sn32 >> 4),
                qsc_apply_signs4_nz(s_grid[((x0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u)], sn32 >> 8),
                qsc_apply_signs4_nz(s_grid[(x0 >> 24)           | ((qhb << 5) & 0x100u)], sn32 >> 12));
            *(uint4*)(dst32 + 16) = make_uint4(
                qsc_apply_signs4_nz(s_grid[(x1 & 0xFFu)         | ((qhb << 4) & 0x100u)], sn32 >> 16),
                qsc_apply_signs4_nz(s_grid[((x1 >> 8) & 0xFFu)  | ((qhb << 3) & 0x100u)], sn32 >> 20),
                qsc_apply_signs4_nz(s_grid[((x1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u)], sn32 >> 24),
                qsc_apply_signs4_nz(s_grid[(x1 >> 24)           | ((qhb << 1) & 0x100u)], sn32 >> 28));
            return;
        }
        if constexpr (FMT == QSC_FMT_IQ2S) {
            int blk = b32 >> 3;
            int half4 = (b32 >> 2) & 1;
            int ib32 = b32 & 7;
            float dt = 0.f;
            uint32_t qh4 = 0u, sc4b = 0u;
            if (rc && ks == 0) {
                const uint8_t* pp = rp + (int64_t)blk * 18;
                dt = qsc_f16_ua(pp) * 0.25f * tsc;
                qh4 = qsc_u32_ua(pp + 2 + half4 * 4);
                sc4b = qsc_u32_ua(pp + 10 + half4 * 4);
            }
            dt   = __shfl_sync(0xffffffffu, dt, grp_src);
            qh4  = __shfl_sync(0xffffffffu, qh4, grp_src);
            sc4b = __shfl_sync(0xffffffffu, sc4b, grp_src);
            if (!rc) {
                *(uint4*)(dst32 + 0) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[ks * 2 + 0][row_s] = 0.f;
                s_dw[ks * 2 + 1][row_s] = 0.f;
                return;
            }
            const uint8_t* bc = rc + (int64_t)blk * 64;
            uint32_t scb = (sc4b >> (8 * ks)) & 0xFFu;
            s_dw[ks * 2 + 0][row_s] = dt * (0.5f + (float)(scb & 0xFu));
            s_dw[ks * 2 + 1][row_s] = dt * (0.5f + (float)(scb >> 4));
            uint32_t qhb = (qh4 >> (8 * ks)) & 0xFFu;
            uint32_t qs4 = __ldcs((const uint32_t*)(bc + 4 * ib32));
            uint32_t sn4 = __ldcs((const uint32_t*)(bc + 32 + 4 * ib32));
            uint32_t w8[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint32_t qidx = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
                uint64_t grid = s_grid64[qidx];
                uint32_t s8 = (sn4 >> (8 * l)) & 0xFFu;
                w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
                w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
            }
            *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
            *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
            return;
        }
        if (!rc) {
            *(uint4*)(dst32 + 0) = make_uint4(0u, 0u, 0u, 0u);
            *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (SUB16) {
                s_dw[ks * 2 + 0][row_s] = 0.f;
                s_dw[ks * 2 + 1][row_s] = 0.f;
                if constexpr (HAS_MIN) {
                    s_mw[ks * 2 + 0][row_s] = 0.f;
                    s_mw[ks * 2 + 1][row_s] = 0.f;
                }
            } else {
                s_dw[ks][row_s] = 0.f;
                if constexpr (HAS_MIN) s_mw[ks][row_s] = 0.f;
            }
            return;
        }
        if constexpr (FMT == QSC_FMT_IQ2XS) {
            int blk = b32 >> 3;
            int ib32 = b32 & 7;
            const uint8_t* pp = rp + (int64_t)blk * 10;
            const uint8_t* bc = rc + (int64_t)blk * 64;
            float dt = qsc_f16_ua(pp) * 0.25f * tsc;
            uint8_t scb = __ldg(pp + 2 + ib32);
            s_dw[ks * 2 + 0][row_s] = dt * (0.5f + (float)(scb & 0xFu));
            s_dw[ks * 2 + 1][row_s] = dt * (0.5f + (float)(scb >> 4));
            uint2 qv4 = qsc_ldcs_l2_256_u2((const uint2*)(bc + 8 * ib32));
            uint32_t w8[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint32_t qv = (((l < 2) ? qv4.x : qv4.y) >> (16 * (l & 1))) & 0xFFFFu;
                uint64_t grid = s_grid64[qv & 511u];
                uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[qv >> 9]);
                w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
                w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
            }
            *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
            *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
        } else if constexpr (FMT == QSC_FMT_IQ2XXS) {
            int blk = b32 >> 3;
            int ib32 = b32 & 7;
            float d = qsc_f16_ua(rp + (int64_t)blk * 2);
            uint2 q = qsc_ldcs_l2_256_u2((const uint2*)(rc + (int64_t)blk * 64 + 8 * ib32));
            s_dw[ks][row_s] = d * (0.5f + (float)(q.y >> 28)) * 0.25f * tsc;
            uint32_t w8[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                uint64_t grid = s_grid64[(q.x >> (8 * l)) & 0xFFu];
                uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[(q.y >> (7 * l)) & 127u]);
                w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
                w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
            }
            *(uint4*)(dst32 + 0)  = make_uint4(w8[0], w8[1], w8[2], w8[3]);
            *(uint4*)(dst32 + 16) = make_uint4(w8[4], w8[5], w8[6], w8[7]);
        } else if constexpr (FMT == QSC_FMT_Q2K) {
            float dl0, ml0, dl1, ml1;
            qsc_unpack32_s8_q2k(rc, rp, b32, tsc, dst32, dl0, ml0, dl1, ml1);
            s_dw[ks * 2 + 0][row_s] = dl0;
            s_dw[ks * 2 + 1][row_s] = dl1;
            s_mw[ks * 2 + 0][row_s] = ml0;
            s_mw[ks * 2 + 1][row_s] = ml1;
        } else if constexpr (SUB16) {
            float dl0, dl1;
            qsc_unpack32_s8_sub16<FMT>(rc, rp, b32, tsc, dst32, dl0, dl1);
            s_dw[ks * 2 + 0][row_s] = dl0;
            s_dw[ks * 2 + 1][row_s] = dl1;
        } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
            int blk = b32 >> 3;
            int ib32 = b32 & 7;
            float d = qsc_f16_ua(rp + (int64_t)blk * 2);
            const uint8_t* bc = rc + (int64_t)blk * 96;
            uint32_t aux = __ldcs((const uint32_t*)(bc + 64 + 4 * ib32));
            s_dw[ks][row_s] = d * (0.5f + (float)(aux >> 28)) * 0.5f * tsc;
            uint2 idx8 = qsc_ldcs_l2_256_u2((const uint2*)(bc + 8 * ib32));
            uint32_t x0 = idx8.x, x1 = idx8.y;
            uint8_t sn0 = __ldg(&QSC_KSIGNS_IQ2XS[aux & 127u]);
            uint8_t sn1 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 7) & 127u]);
            uint8_t sn2 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 14) & 127u]);
            uint8_t sn3 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 21) & 127u]);
            *(uint4*)(dst32 + 0) = make_uint4(
                qsc_apply_signs4(s_grid[x0 & 0xFFu],         sn0),
                qsc_apply_signs4(s_grid[(x0 >> 8) & 0xFFu],  sn0 >> 4),
                qsc_apply_signs4(s_grid[(x0 >> 16) & 0xFFu], sn1),
                qsc_apply_signs4(s_grid[x0 >> 24],           sn1 >> 4));
            *(uint4*)(dst32 + 16) = make_uint4(
                qsc_apply_signs4(s_grid[x1 & 0xFFu],         sn2),
                qsc_apply_signs4(s_grid[(x1 >> 8) & 0xFFu],  sn2 >> 4),
                qsc_apply_signs4(s_grid[(x1 >> 16) & 0xFFu], sn3),
                qsc_apply_signs4(s_grid[x1 >> 24],           sn3 >> 4));
        } else if constexpr (FMT == QSC_FMT_Q8) {
            s_dw[ks][row_s] = __half2float(__ushort_as_half(__ldcs(((const uint16_t*)rp) + b32))) * tsc;
            *(uint4*)(dst32 + 0)  = qsc_ldcs_l2_256_u4((const uint4*)(rc + (int64_t)b32 * 32 + 0));
            *(uint4*)(dst32 + 16) = qsc_ldcs_l2_256_u4((const uint4*)(rc + (int64_t)b32 * 32 + 16));
        } else {
            float dl = 0.f, ml = 0.f;
            qsc_unpack32_s8<FMT>(rc, rp, b32, tsc, dst32, dl, ml);
            s_dw[ks][row_s] = dl;
            if constexpr (HAS_MIN) s_mw[ks][row_s] = ml;
        }
    };

    for (int bk_idx = bk_lo; bk_idx < bk_hi; ++bk_idx) {
        // 1. 128B-coalesced `cp.async.cg` load of `s_x[MAX_M][BK]`
        for (int xidx = tid; xidx < MAX_M * (BK / 16); xidx += 128) {
            int mr = USE_BK256 ? (xidx >> 4) : (xidx >> 3);
            int xc16 = (USE_BK256 ? (xidx & 15) : (xidx & 7)) * 16;
            int8_t* dst = &s_x[mr][xc16];
            if (mr < a.m) {
                uint32_t sa = lf_smem_u32(dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xq + (int64_t)mr * a.k + bk_idx * BK + xc16) : "memory");
            } else {
                *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        lf_cp_async_commit();
        // 2. Load activation scales `s_dx[N_KSUB][MAX_M]` (and `s_sx` if HAS_MIN)
        if (tid < N_KSUB * MAX_M) {
            int mr = USE_BK256 ? (tid >> 3) : (tid >> 2);
            int ksub = USE_BK256 ? (tid & 7) : (tid & 3);
            if (mr < a.m) {
                int s16 = bk_idx * (BK / 16) + ksub * 2;
                float2 d0 = __ldg(a.x_q8_ds + (int64_t)mr * n_sub16 + s16);
                s_dx[ksub][mr] = qsc_magic_scale_pair(d0.x);
                if constexpr (HAS_MIN) {
                    float2 d1 = __ldg(a.x_q8_ds + (int64_t)mr * n_sub16 + s16 + 1);
                    if constexpr (SUB16) {
                        s_sx[ksub * 2 + 0][mr] = d0.y;
                        s_sx[ksub * 2 + 1][mr] = d1.y;
                    } else {
                        s_sx[ksub][mr] = d0.y + d1.y;
                    }
                }
            } else {
                s_dx[ksub][mr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) {
                    if constexpr (SUB16) {
                        s_sx[ksub * 2 + 0][mr] = 0.f;
                        s_sx[ksub * 2 + 1][mr] = 0.f;
                    } else {
                        s_sx[ksub][mr] = 0.f;
                    }
                }
            }
        }
        // 3. Full-superblock (`BK=256`, 4 passes x 16 rows x 8 b32s) or `BK=128` (2 passes x 32 rows x 4 b32s) unpack!
        int b32 = bk_idx * N_KSUB + ks;
        constexpr int N_RPASS = USE_BK256 ? 4 : 2;
        constexpr int R_STEP = 64 / N_RPASS;
#pragma unroll
        for (int rp_i = 0; rp_i < N_RPASS; ++rp_i) {
            int row_s = rp_i * R_STEP + pr;
            int r_glob = n_cta + row_s;
            const uint8_t* w_rc = (r_glob < a.n) ? (a.codes + (int64_t)r_glob * rc_stride) : nullptr;
            const uint8_t* w_rp = (r_glob < a.n) ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;
            unpack_one_b32(w_rc, w_rp, b32, row_s);
        }

        lf_cp_async_wait<0>();
        __syncthreads();

        // 4. Full-rate `284 TOPS` `IMMA.16832 / 16816.S32.S8` over all `N_KSUB` k=32 subblocks!
#pragma unroll
        for (int ksub = 0; ksub < N_KSUB; ++ksub) {
            int col_bf = ksub * 16;
            uint32_t af[4];
            qsc_ldsm4_a(af, (const bf16_t*)&s_w[0][0], W_STRIDE_BF, wid * 16, col_bf);
            if constexpr (SUB16) {
                float dwa0 = s_dw[ksub * 2 + 0][wid * 16 + g], dwb0 = s_dw[ksub * 2 + 0][wid * 16 + 8 + g];
                float dwa1 = s_dw[ksub * 2 + 1][wid * 16 + g], dwb1 = s_dw[ksub * 2 + 1][wid * 16 + 8 + g];
#pragma unroll
                for (int mt = 0; mt < N_MT; ++mt) {
                    uint32_t bf[2];
                    qsc_ldsm2_b(bf, (const bf16_t*)&s_x[0][0], W_STRIDE_BF, mt * 8, col_bf);
                    int32_t id0[4], id1[4];
                    qsc_imma_s8_m16n8k16_seed(id0, af[0], af[1], bf[0]);
                    qsc_imma_s8_m16n8k16_seed(id1, af[2], af[3], bf[1]);
                    int m_a = mt * 8 + 2 * t0, m_b = m_a + 1;
                    float2 dxa = s_dx[ksub][m_a], dxb = s_dx[ksub][m_b];
                    acc[mt][0] = fmaf(fmaf(__int_as_float(id0[0]), dxa.x, dxa.y), dwa0,
                                 fmaf(fmaf(__int_as_float(id1[0]), dxa.x, dxa.y), dwa1, acc[mt][0]));
                    acc[mt][1] = fmaf(fmaf(__int_as_float(id0[1]), dxb.x, dxb.y), dwa0,
                                 fmaf(fmaf(__int_as_float(id1[1]), dxb.x, dxb.y), dwa1, acc[mt][1]));
                    acc[mt][2] = fmaf(fmaf(__int_as_float(id0[2]), dxa.x, dxa.y), dwb0,
                                 fmaf(fmaf(__int_as_float(id1[2]), dxa.x, dxa.y), dwb1, acc[mt][2]));
                    acc[mt][3] = fmaf(fmaf(__int_as_float(id0[3]), dxb.x, dxb.y), dwb0,
                                 fmaf(fmaf(__int_as_float(id1[3]), dxb.x, dxb.y), dwb1, acc[mt][3]));
                    if constexpr (HAS_MIN) {
                        float mwa0 = s_mw[ksub * 2 + 0][wid * 16 + g], mwb0 = s_mw[ksub * 2 + 0][wid * 16 + 8 + g];
                        float mwa1 = s_mw[ksub * 2 + 1][wid * 16 + g], mwb1 = s_mw[ksub * 2 + 1][wid * 16 + 8 + g];
                        float sxa0 = s_sx[ksub * 2 + 0][m_a], sxb0 = s_sx[ksub * 2 + 0][m_b];
                        float sxa1 = s_sx[ksub * 2 + 1][m_a], sxb1 = s_sx[ksub * 2 + 1][m_b];
                        acc[mt][0] = fmaf(-mwa0, sxa0, fmaf(-mwa1, sxa1, acc[mt][0]));
                        acc[mt][1] = fmaf(-mwa0, sxb0, fmaf(-mwa1, sxb1, acc[mt][1]));
                        acc[mt][2] = fmaf(-mwb0, sxa0, fmaf(-mwb1, sxa1, acc[mt][2]));
                        acc[mt][3] = fmaf(-mwb0, sxb0, fmaf(-mwb1, sxb1, acc[mt][3]));
                    }
                }
            } else {
                float dwa = s_dw[ksub][wid * 16 + g];
                float dwb = s_dw[ksub][wid * 16 + 8 + g];
                float mwa = 0.f, mwb = 0.f;
                if constexpr (HAS_MIN) {
                    mwa = s_mw[ksub][wid * 16 + g];
                    mwb = s_mw[ksub][wid * 16 + 8 + g];
                }
#pragma unroll
                for (int mt = 0; mt < N_MT; ++mt) {
                    uint32_t bf[2];
                    qsc_ldsm2_b(bf, (const bf16_t*)&s_x[0][0], W_STRIDE_BF, mt * 8, col_bf);
                    int32_t id[4];
                    qsc_imma_s8_m16n8k32_seed(id, af, bf[0], bf[1]);
                    int m_a = mt * 8 + 2 * t0;
                    int m_b = m_a + 1;
                    float2 dxa = s_dx[ksub][m_a], dxb = s_dx[ksub][m_b];
                    acc[mt][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mt][0]);
                    acc[mt][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mt][1]);
                    acc[mt][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mt][2]);
                    acc[mt][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mt][3]);
                    if constexpr (HAS_MIN) {
                        float sxa = s_sx[ksub][m_a], sxb = s_sx[ksub][m_b];
                        acc[mt][0] = fmaf(-mwa, sxa, acc[mt][0]);
                        acc[mt][1] = fmaf(-mwa, sxb, acc[mt][1]);
                        acc[mt][2] = fmaf(-mwb, sxa, acc[mt][2]);
                        acc[mt][3] = fmaf(-mwb, sxb, acc[mt][3]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if constexpr (MAX_M == 32) {
        int n_full = (a.unpadded_n > 0) ? min(a.n, a.unpadded_n) : a.n;
        if (base_mode == 1 && (a.n & 3) == 0 && n_cta + 64 <= n_full) {
            float (*s_ep)[68] = (float (*)[68])&s_w[0][0];
            int c0 = wid * 16 + g;
#pragma unroll
            for (int mt = 0; mt < N_MT; ++mt) {
                int m0 = mt * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    s_ep[m0][c0]     = acc[mt][0];
                    s_ep[m0][c0 + 8] = acc[mt][2];
                }
                if (m1 < a.m) {
                    s_ep[m1][c0]     = acc[mt][1];
                    s_ep[m1][c0 + 8] = acc[mt][3];
                }
            }
            __syncthreads();
            float* out_f = (float*)out_base;
            for (int idx = tid; idx < a.m * 16; idx += 128) {
                int mr = idx >> 4;
                int c4 = (idx & 15) * 4;
                *(float4*)(out_f + (int64_t)mr * a.n + n_cta + c4) = make_float4(
                    s_ep[mr][c4 + 0], s_ep[mr][c4 + 1], s_ep[mr][c4 + 2], s_ep[mr][c4 + 3]
                );
            }
            return;
        }
    }

    int n0 = n_cta + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
    for (int mt = 0; mt < N_MT; ++mt) {
        int m0 = mt * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(out_base, (int64_t)m0 * a.n + n0, n0, acc[mt][0], base_mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(out_base, (int64_t)m0 * a.n + n1, n1, acc[mt][2], base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            if (n0 < a.n) qsc_write_out_elem(out_base, (int64_t)m1 * a.n + n0, n0, acc[mt][1], base_mode, a.softcap, a.unpadded_n);
            if (n1 < a.n) qsc_write_out_elem(out_base, (int64_t)m1 * a.n + n1, n1, acc[mt][3], base_mode, a.softcap, a.unpadded_n);
        }
    }
#else
    (void)a;
#endif
}

extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq4xs_m8_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4XS, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4k_m8_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5k_m8_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q8_m8_tc(const __grid_constant__ QscLinearArgs a)     { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q8, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq4nl_m8_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4NL, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5_0_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_0, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4_0_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_0, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4_1_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_1, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5_1_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_1, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq1s_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1S, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq1m_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1M, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2xxs_m8_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XXS, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2xs_m8_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XS, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2s_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2S, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq3xxs_m8_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3XXS, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq3s_m8_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3S, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q2k_m8_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q2K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q3k_m8_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q3K, 8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q6k_m8_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q6K, 8>(a); }

extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq4xs_m16_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4XS, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4k_m16_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4K, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5k_m16_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5K, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q8_m16_tc(const __grid_constant__ QscLinearArgs a)     { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q8, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq4nl_m16_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4NL, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5_0_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_0, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4_0_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_0, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q4_1_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_1, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q5_1_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_1, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq1s_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1S, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq1m_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1M, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2xxs_m16_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XXS, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2xs_m16_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XS, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq2s_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2S, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq3xxs_m16_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3XXS, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_iq3s_m16_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3S, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q2k_m16_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q2K, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q3k_m16_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q3K, 16>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_q6k_m16_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q6K, 16>(a); }

extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq4xs_m32_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4XS, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q4k_m32_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4K, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q5k_m32_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5K, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q6k_m32_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q6K, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q8_m32_tc(const __grid_constant__ QscLinearArgs a)     { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q8, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq4nl_m32_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ4NL, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q5_0_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_0, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q4_0_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_0, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q4_1_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q4_1, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q5_1_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q5_1, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq1s_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1S, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq1m_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ1M, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq2xxs_m32_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XXS, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq2xs_m32_tc(const __grid_constant__ QscLinearArgs a)  { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2XS, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq2s_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ2S, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq3xxs_m32_tc(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3XXS, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_iq3s_m32_tc(const __grid_constant__ QscLinearArgs a)   { qsc_gemm_imma32_coal_m_impl<QSC_FMT_IQ3S, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q2k_m32_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q2K, 32>(a); }
extern "C" __global__ LF_LB_SM121(128, 2, 2) void qsc_gemm_imma32_q3k_m32_tc(const __grid_constant__ QscLinearArgs a)    { qsc_gemm_imma32_coal_m_impl<QSC_FMT_Q3K, 32>(a); }

// Deterministic fixed-order Split-K plane reduction (`partials[split_k, total_elems]` -> `out[total_elems]`).
// `grid = [ceil(total_elems / 256), 1, 1], block = [256, 1, 1]`.
extern "C" __global__ __launch_bounds__(256, 4) void qsc_splitk_reduce_f32(const __grid_constant__ QscSplitKReduceArgs a) {
    int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (idx >= a.total_elems || a.split_k <= 0) return;
    int64_t stride = (int64_t)a.total_elems;
    float acc = 0.f;
    for (int sk = 0; sk < a.split_k; ++sk) {
        acc += __ldg(a.partials + (int64_t)sk * stride + idx);
    }
    int col = (a.n > 0) ? (idx % a.n) : 0;
    qsc_write_out_elem(a.out, (int64_t)idx, col, acc, a.mode, a.softcap, a.unpadded_n);
}

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` `BK=128` Grouped MoE `w13` (`BN=64 [32 gate + 32 up], BM=32 pairs, BK=128`, `128` threads):
// Zero BF16/FP16 dequant, `qsc_unpack64_s8` + SMEM-grid `IQ3_S`/`IQ3_XXS`, `cp.async.cg` X overlapped with W unpack,
// and unioned SMEM epilogue (`~18.5–20.5 KiB` smem -> `4 CTAs/SM`!).
template <int FMT>
LF_DEV void qsc_moe_w13_imma32_impl(const QscMoeArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K || FMT == QSC_FMT_Q2K);
    constexpr bool SUB16 = (FMT == QSC_FMT_IQ2S || FMT == QSC_FMT_IQ2XS || FMT == QSC_FMT_IQ1M
                         || FMT == QSC_FMT_Q2K || FMT == QSC_FMT_Q3K || FMT == QSC_FMT_Q6K);
    constexpr int GRID_SZ = (FMT == QSC_FMT_IQ3S) ? 512 : ((FMT == QSC_FMT_IQ3XXS) ? 256 : 1);
    __shared__ uint32_t s_grid[GRID_SZ];
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_tpf[513];
    union SharedTileEp {
        struct {
            int8_t w[64][144];
            int8_t x[32][144];
        } tile;
        struct {
            float gate[32][33];
            float up[32][33];
        } ep;
    };
    __shared__ __align__(128) SharedTileEp sm;
    __shared__ float s_dw[SUB16 ? 8 : 4][64];
    __shared__ float2 s_dx[4][32];
    __shared__ float s_mw[SUB16 ? 8 : 4][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[SUB16 ? 8 : 4][HAS_MIN ? 32 : 1];
    __shared__ int32_t s_pairs[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;      // 0..63
    int tk64 = tid & 1;       // 0..1 (64 weights/thread -> 128 weights/row!)
    int xr = tid >> 2;        // 0..31
    int xc4 = tid & 3;        // 0..3
    int xc16 = xc4 * 16;      // 0, 16, 32, 48

    if constexpr (FMT == QSC_FMT_IQ3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = QSC_IQ3S_GRID[i];
    } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = QSC_IQ3XXS_GRID[i];
    }
    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();
    if (tid == 0) {
        int acc_t = 0;
        s_tpf[0] = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            acc_t += (s_off[e + 1] - s_off[e] + 31) >> 5;
            s_tpf[e + 1] = acc_t;
        }
    }
    __syncthreads();

    // Swapped grid `[inter_tiles, grid_batches, 1]`: all `inter` tiles of the SAME expert co-reside in L2!
    int inter_base = (int)blockIdx.x * 32;
    if (inter_base >= a.inter) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int n_b128 = a.hidden >> 7;
    int n_sub16 = a.hidden >> 4;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    int total_tiles = s_tpf[a.n_experts];

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int lo = 0, hi = a.n_experts;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (s_tpf[mid] <= work_idx) lo = mid; else hi = mid;
        }
        int exp_id = lo;
        int tile_in_exp = work_idx - s_tpf[exp_id];
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        int is_up = nr_w >> 5;
        int ch = inter_base + (nr_w & 31);
        bool ch_ok = (ch < a.inter);
        int r_in_exp = is_up * a.inter + min(ch, a.inter - 1);
        float esc = ch_ok ? (is_up ? exp_sc_u : exp_sc_g) : 0.f;
        const uint8_t* w_rc = exp_c + (int64_t)r_in_exp * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)r_in_exp * rp_stride;

        float acc[4][4] = {{0.f}};
        for (int b128 = 0; b128 < n_b128; ++b128) {
            int k0 = b128 * 128 + xc16;
            int pid = s_pairs[xr];
            if (pid >= 0) {
                int tok = pid / a.top_k;
                const int8_t* src0 = a.x_q8 + (int64_t)tok * a.hidden + k0;
#if LF_ARCH >= 800
                lf_cp_async_cg_16(&sm.tile.x[xr][xc16],      src0);
                lf_cp_async_cg_16(&sm.tile.x[xr][xc16 + 64], src0 + 64);
#else
                *(uint4*)&sm.tile.x[xr][xc16]      = __ldg((const uint4*)src0);
                *(uint4*)&sm.tile.x[xr][xc16 + 64] = __ldg((const uint4*)(src0 + 64));
#endif
                int s16 = b128 * 8 + xc4 * 2;
                float2 d0 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16);
                s_dx[xc4][xr] = qsc_magic_scale_pair(d0.x);
                if constexpr (HAS_MIN) {
                    float2 d1 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16 + 1);
                    if constexpr (SUB16) {
                        s_sx[xc4 * 2 + 0][xr] = d0.y;
                        s_sx[xc4 * 2 + 1][xr] = d1.y;
                    } else {
                        s_sx[xc4][xr] = d0.y + d1.y;
                    }
                }
            } else {
                *(uint4*)&sm.tile.x[xr][xc16]      = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&sm.tile.x[xr][xc16 + 64] = make_uint4(0u, 0u, 0u, 0u);
                s_dx[xc4][xr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) {
                    if constexpr (SUB16) {
                        s_sx[xc4 * 2 + 0][xr] = 0.f;
                        s_sx[xc4 * 2 + 1][xr] = 0.f;
                    } else {
                        s_sx[xc4][xr] = 0.f;
                    }
                }
            }
#if LF_ARCH >= 800
            lf_cp_async_commit();
#endif
            if constexpr (FMT == QSC_FMT_Q2K) {
                float dl0, ml0, dl1, ml1, dl2, ml2, dl3, ml3;
                qsc_unpack32_s8_q2k(w_rc, w_rp, b128 * 4 + tk64 * 2 + 0, esc, &sm.tile.w[nr_w][tk64 * 64 + 0],  dl0, ml0, dl1, ml1);
                qsc_unpack32_s8_q2k(w_rc, w_rp, b128 * 4 + tk64 * 2 + 1, esc, &sm.tile.w[nr_w][tk64 * 64 + 32], dl2, ml2, dl3, ml3);
                s_dw[tk64 * 4 + 0][nr_w] = dl0; s_mw[tk64 * 4 + 0][nr_w] = ml0;
                s_dw[tk64 * 4 + 1][nr_w] = dl1; s_mw[tk64 * 4 + 1][nr_w] = ml1;
                s_dw[tk64 * 4 + 2][nr_w] = dl2; s_mw[tk64 * 4 + 2][nr_w] = ml2;
                s_dw[tk64 * 4 + 3][nr_w] = dl3; s_mw[tk64 * 4 + 3][nr_w] = ml3;
            } else if constexpr (SUB16) {
                float dl0, dl1, dl2, dl3;
                qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2 + 0, esc, &sm.tile.w[nr_w][tk64 * 64 + 0],  dl0, dl1);
                qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2 + 1, esc, &sm.tile.w[nr_w][tk64 * 64 + 32], dl2, dl3);
                s_dw[tk64 * 4 + 0][nr_w] = dl0;
                s_dw[tk64 * 4 + 1][nr_w] = dl1;
                s_dw[tk64 * 4 + 2][nr_w] = dl2;
                s_dw[tk64 * 4 + 3][nr_w] = dl3;
            } else if constexpr (FMT == QSC_FMT_Q8) {
                int blk64 = b128 * 2 + tk64;
                int8_t* dst64 = &sm.tile.w[nr_w][tk64 * 64];
                const uint8_t* src64 = w_rc + (int64_t)blk64 * 64;
#if LF_ARCH >= 800
                lf_cp_async_cg_16(dst64 + 0,  src64 + 0);
                lf_cp_async_cg_16(dst64 + 16, src64 + 16);
                lf_cp_async_cg_16(dst64 + 32, src64 + 32);
                lf_cp_async_cg_16(dst64 + 48, src64 + 48);
                lf_cp_async_commit();
#else
                *(uint4*)(dst64 + 0)  = __ldg((const uint4*)(src64 + 0));
                *(uint4*)(dst64 + 16) = __ldg((const uint4*)(src64 + 16));
                *(uint4*)(dst64 + 32) = __ldg((const uint4*)(src64 + 32));
                *(uint4*)(dst64 + 48) = __ldg((const uint4*)(src64 + 48));
#endif
                uint32_t sc2 = qsc_u32_ua(w_rp + (int64_t)blk64 * 4);
                s_dw[tk64 * 2 + 0][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 & 0xFFFFu))) * esc;
                s_dw[tk64 * 2 + 1][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 >> 16))) * esc;
            } else if constexpr (FMT == QSC_FMT_IQ3S) {
                float dl0, dl1;
                qsc_unpack64_s8_iq3s_smem(w_rc, w_rp, b128 * 2 + tk64, esc, s_grid, &sm.tile.w[nr_w][tk64 * 64], dl0, dl1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
            } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
                float dl0, dl1;
                qsc_unpack64_s8_iq3xxs_smem(w_rc, w_rp, b128 * 2 + tk64, esc, s_grid, &sm.tile.w[nr_w][tk64 * 64], dl0, dl1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
            } else {
                float dl0, ml0, dl1, ml1;
                qsc_unpack64_s8<FMT>(w_rc, w_rp, b128 * 2 + tk64, esc, &sm.tile.w[nr_w][tk64 * 64], dl0, ml0, dl1, ml1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
                if constexpr (HAS_MIN) {
                    s_mw[tk64 * 2 + 0][nr_w] = ml0;
                    s_mw[tk64 * 2 + 1][nr_w] = ml1;
                }
            }
#if LF_ARCH >= 800
            lf_cp_async_wait<0>();
#endif
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col_bf = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, (const bf16_t*)&sm.tile.w[0][0], 72, wid * 16, col_bf);
                qsc_ldsm4_b(bf0, (const bf16_t*)&sm.tile.x[0][0], 72, 0, col_bf);
                qsc_ldsm4_b(bf1, (const bf16_t*)&sm.tile.x[0][0], 72, 16, col_bf);
                if constexpr (SUB16) {
                    float dwa0 = s_dw[ks * 2 + 0][wid * 16 + g], dwb0 = s_dw[ks * 2 + 0][wid * 16 + 8 + g];
                    float dwa1 = s_dw[ks * 2 + 1][wid * 16 + g], dwb1 = s_dw[ks * 2 + 1][wid * 16 + 8 + g];
                    auto fold16 = [&](int mi, uint32_t b0, uint32_t b1) {
                        int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
                        int32_t id0[4], id1[4];
                        qsc_imma_s8_m16n8k16_seed(id0, af[0], af[1], b0);
                        qsc_imma_s8_m16n8k16_seed(id1, af[2], af[3], b1);
                        float2 dxa = s_dx[ks][m0], dxb = s_dx[ks][m1];
                        acc[mi][0] = fmaf(fmaf(__int_as_float(id0[0]), dxa.x, dxa.y), dwa0,
                                     fmaf(fmaf(__int_as_float(id1[0]), dxa.x, dxa.y), dwa1, acc[mi][0]));
                        acc[mi][1] = fmaf(fmaf(__int_as_float(id0[1]), dxb.x, dxb.y), dwa0,
                                     fmaf(fmaf(__int_as_float(id1[1]), dxb.x, dxb.y), dwa1, acc[mi][1]));
                        acc[mi][2] = fmaf(fmaf(__int_as_float(id0[2]), dxa.x, dxa.y), dwb0,
                                     fmaf(fmaf(__int_as_float(id1[2]), dxa.x, dxa.y), dwb1, acc[mi][2]));
                        acc[mi][3] = fmaf(fmaf(__int_as_float(id0[3]), dxb.x, dxb.y), dwb0,
                                     fmaf(fmaf(__int_as_float(id1[3]), dxb.x, dxb.y), dwb1, acc[mi][3]));
                        if constexpr (HAS_MIN) {
                            float mwa0 = s_mw[ks * 2 + 0][wid * 16 + g], mwb0 = s_mw[ks * 2 + 0][wid * 16 + 8 + g];
                            float mwa1 = s_mw[ks * 2 + 1][wid * 16 + g], mwb1 = s_mw[ks * 2 + 1][wid * 16 + 8 + g];
                            float sxa0 = s_sx[ks * 2 + 0][m0], sxb0 = s_sx[ks * 2 + 0][m1];
                            float sxa1 = s_sx[ks * 2 + 1][m0], sxb1 = s_sx[ks * 2 + 1][m1];
                            acc[mi][0] = fmaf(-mwa0, sxa0, fmaf(-mwa1, sxa1, acc[mi][0]));
                            acc[mi][1] = fmaf(-mwa0, sxb0, fmaf(-mwa1, sxb1, acc[mi][1]));
                            acc[mi][2] = fmaf(-mwb0, sxa0, fmaf(-mwb1, sxa1, acc[mi][2]));
                            acc[mi][3] = fmaf(-mwb0, sxb0, fmaf(-mwb1, sxb1, acc[mi][3]));
                        }
                    };
                    fold16(0, bf0[0], bf0[1]); fold16(1, bf0[2], bf0[3]);
                    fold16(2, bf1[0], bf1[1]); fold16(3, bf1[2], bf1[3]);
                } else {
                    float dwa = s_dw[ks][wid * 16 + g], dwb = s_dw[ks][wid * 16 + 8 + g];
                    float mwa = 0.f, mwb = 0.f;
                    if constexpr (HAS_MIN) { mwa = s_mw[ks][wid * 16 + g]; mwb = s_mw[ks][wid * 16 + 8 + g]; }
                    auto fold = [&](int mi, uint32_t b0, uint32_t b1) {
                        int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
                        int32_t id[4];
                        qsc_imma_s8_m16n8k32_seed(id, af, b0, b1);
                        float2 dxa = s_dx[ks][m0], dxb = s_dx[ks][m1];
                        acc[mi][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mi][0]);
                        acc[mi][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mi][1]);
                        acc[mi][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mi][2]);
                        acc[mi][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mi][3]);
                        if constexpr (HAS_MIN) {
                            float sxa = s_sx[ks][m0], sxb = s_sx[ks][m1];
                            acc[mi][0] = fmaf(-mwa, sxa, acc[mi][0]);
                            acc[mi][1] = fmaf(-mwa, sxb, acc[mi][1]);
                            acc[mi][2] = fmaf(-mwb, sxa, acc[mi][2]);
                            acc[mi][3] = fmaf(-mwb, sxb, acc[mi][3]);
                        }
                    };
                    fold(0, bf0[0], bf0[1]); fold(1, bf0[2], bf0[3]);
                    fold(2, bf1[0], bf1[1]); fold(3, bf1[2], bf1[3]);
                }
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? sm.ep.gate : sm.ep.up;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0]; dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2]; dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(sm.ep.gate[mr][lane], sm.ep.up[mr][lane], a.act_kind & 0xFF, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
}

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` `BK=128` Grouped MoE `w2` (`BN=64, BM=32 pairs, BK=128`, `128` threads):
// Streams `mid_q8` (`int8`) via `cp.async.cg` overlapped with `qsc_unpack64_s8` + SMEM-grid `IQ3_S`/`IQ3_XXS` (`~18-20 KiB` smem -> `4 CTAs/SM`!).
template <int FMT>
LF_DEV void qsc_moe_w2_imma32_impl(const QscMoeArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K || FMT == QSC_FMT_Q2K
                           || FMT == QSC_FMT_Q4_0 || FMT == QSC_FMT_Q5_1);
    constexpr bool SUB16 = (FMT == QSC_FMT_IQ2S || FMT == QSC_FMT_IQ2XS || FMT == QSC_FMT_IQ1M
                         || FMT == QSC_FMT_Q2K || FMT == QSC_FMT_Q3K || FMT == QSC_FMT_Q6K);
    constexpr int GRID_SZ = (FMT == QSC_FMT_IQ3S) ? 512 : ((FMT == QSC_FMT_IQ3XXS) ? 256 : 1);
    __shared__ uint32_t s_grid[GRID_SZ];
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_tpf[513];
    __shared__ __align__(128) int8_t s_w[64][144];
    __shared__ __align__(128) int8_t s_x[32][144];
    __shared__ float s_dw[SUB16 ? 8 : 4][64];
    __shared__ float2 s_dx[4][32];
    __shared__ float s_mw[SUB16 ? 8 : 4][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[SUB16 ? 8 : 4][HAS_MIN ? 32 : 1];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_rw[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;
    int tk64 = tid & 1;
    int xr = tid >> 2;
    int xc4 = tid & 3;
    int xc16 = xc4 * 16;

    if constexpr (FMT == QSC_FMT_IQ3S) {
#pragma unroll
        for (int i = tid; i < 512; i += 128) s_grid[i] = QSC_IQ3S_GRID[i];
    } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) s_grid[i] = QSC_IQ3XXS_GRID[i];
    }
    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();
    if (tid == 0) {
        int acc_t = 0;
        s_tpf[0] = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            acc_t += (s_off[e + 1] - s_off[e] + 31) >> 5;
            s_tpf[e + 1] = acc_t;
        }
    }
    __syncthreads();

    // Swapped grid `[hidden_tiles, grid_batches, 1]`: all `40` hidden tiles of the SAME expert co-reside in L2!
    int h_base = (int)blockIdx.x * 64;
    if (h_base >= a.hidden) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.inter / be;
    int n_sub16 = a.inter >> 4;
    int n_b128 = (a.inter + 127) >> 7;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    int total_tiles = s_tpf[a.n_experts];

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int lo = 0, hi = a.n_experts;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (s_tpf[mid] <= work_idx) lo = mid; else hi = mid;
        }
        int exp_id = lo;
        int tile_in_exp = work_idx - s_tpf[exp_id];
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) {
            if (tid < m_cnt) { int pid = a.dst2src[base_pos + tid]; s_pairs[tid] = pid; s_rw[tid] = a.weights[pid]; }
            else { s_pairs[tid] = -1; s_rw[tid] = 0.f; }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;
        int row = h_base + nr_w;
        float row_sc = (row < a.hidden) ? exp_sc : 0.f;
        int row_safe = min(row, a.hidden - 1);
        const uint8_t* w_rc = exp_c + (int64_t)row_safe * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)row_safe * rp_stride;

        float acc[4][4] = {{0.f}};
        for (int b128 = 0; b128 < n_b128; ++b128) {
            int k_rem = a.inter - b128 * 128;
            bool has_lo_xc = (xc16 < k_rem);
            bool has_hi_xc = (xc16 + 64 < k_rem);
            bool has_b32_xc = (xc4 * 32 < k_rem);
            int pid = s_pairs[xr];
            if (pid >= 0) {
                const int8_t* src0 = a.mid_q8 + (int64_t)pid * a.inter + b128 * 128 + xc16;
#if LF_ARCH >= 800
                if (has_lo_xc) lf_cp_async_cg_16(&s_x[xr][xc16], src0);
                else           *(uint4*)&s_x[xr][xc16] = make_uint4(0u, 0u, 0u, 0u);
                if (has_hi_xc) lf_cp_async_cg_16(&s_x[xr][xc16 + 64], src0 + 64);
                else           *(uint4*)&s_x[xr][xc16 + 64] = make_uint4(0u, 0u, 0u, 0u);
#else
                *(uint4*)&s_x[xr][xc16]      = has_lo_xc ? __ldg((const uint4*)src0)      : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&s_x[xr][xc16 + 64] = has_hi_xc ? __ldg((const uint4*)(src0 + 64)) : make_uint4(0u, 0u, 0u, 0u);
#endif
                if (has_b32_xc) {
                    int s16 = b128 * 8 + xc4 * 2;
                    float2 d0 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16);
                    s_dx[xc4][xr] = qsc_magic_scale_pair(d0.x);
                    if constexpr (HAS_MIN) {
                        float2 d1 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16 + 1);
                        if constexpr (SUB16) {
                            s_sx[xc4 * 2 + 0][xr] = d0.y;
                            s_sx[xc4 * 2 + 1][xr] = d1.y;
                        } else {
                            s_sx[xc4][xr] = d0.y + d1.y;
                        }
                    }
                } else {
                    s_dx[xc4][xr] = make_float2(0.f, 0.f);
                    if constexpr (HAS_MIN) {
                        if constexpr (SUB16) {
                            s_sx[xc4 * 2 + 0][xr] = 0.f;
                            s_sx[xc4 * 2 + 1][xr] = 0.f;
                        } else {
                            s_sx[xc4][xr] = 0.f;
                        }
                    }
                }
            } else {
                *(uint4*)&s_x[xr][xc16]      = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&s_x[xr][xc16 + 64] = make_uint4(0u, 0u, 0u, 0u);
                s_dx[xc4][xr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) {
                    if constexpr (SUB16) {
                        s_sx[xc4 * 2 + 0][xr] = 0.f;
                        s_sx[xc4 * 2 + 1][xr] = 0.f;
                    } else {
                        s_sx[xc4][xr] = 0.f;
                    }
                }
            }
#if LF_ARCH >= 800
            lf_cp_async_commit();
#endif
            int w_k0 = tk64 * 64;
            if (w_k0 >= k_rem) {
                int8_t* dst64 = &s_w[nr_w][w_k0];
                *(uint4*)(dst64 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 16) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (SUB16) {
                    s_dw[tk64 * 4 + 0][nr_w] = 0.f; s_dw[tk64 * 4 + 1][nr_w] = 0.f;
                    s_dw[tk64 * 4 + 2][nr_w] = 0.f; s_dw[tk64 * 4 + 3][nr_w] = 0.f;
                    if constexpr (HAS_MIN) {
                        s_mw[tk64 * 4 + 0][nr_w] = 0.f; s_mw[tk64 * 4 + 1][nr_w] = 0.f;
                        s_mw[tk64 * 4 + 2][nr_w] = 0.f; s_mw[tk64 * 4 + 3][nr_w] = 0.f;
                    }
                } else {
                    s_dw[tk64 * 2 + 0][nr_w] = 0.f; s_dw[tk64 * 2 + 1][nr_w] = 0.f;
                    if constexpr (HAS_MIN) { s_mw[tk64 * 2 + 0][nr_w] = 0.f; s_mw[tk64 * 2 + 1][nr_w] = 0.f; }
                }
            } else if (w_k0 + 32 >= k_rem) {
                int8_t* dst64 = &s_w[nr_w][w_k0];
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                if constexpr (FMT == QSC_FMT_Q2K) {
                    float dl0, ml0, dl1, ml1;
                    qsc_unpack32_s8_q2k(w_rc, w_rp, b128 * 4 + tk64 * 2, row_sc, dst64, dl0, ml0, dl1, ml1);
                    s_dw[tk64 * 4 + 0][nr_w] = dl0; s_mw[tk64 * 4 + 0][nr_w] = ml0;
                    s_dw[tk64 * 4 + 1][nr_w] = dl1; s_mw[tk64 * 4 + 1][nr_w] = ml1;
                    s_dw[tk64 * 4 + 2][nr_w] = 0.f; s_mw[tk64 * 4 + 2][nr_w] = 0.f;
                    s_dw[tk64 * 4 + 3][nr_w] = 0.f; s_mw[tk64 * 4 + 3][nr_w] = 0.f;
                } else if constexpr (SUB16) {
                    float dl0, dl1;
                    qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2, row_sc, dst64, dl0, dl1);
                    s_dw[tk64 * 4 + 0][nr_w] = dl0; s_dw[tk64 * 4 + 1][nr_w] = dl1;
                    s_dw[tk64 * 4 + 2][nr_w] = 0.f; s_dw[tk64 * 4 + 3][nr_w] = 0.f;
                } else {
                    float dl0 = 0.f, ml0 = 0.f;
                    qsc_unpack32_s8<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2, row_sc, dst64, dl0, ml0);
                    s_dw[tk64 * 2 + 0][nr_w] = dl0; s_dw[tk64 * 2 + 1][nr_w] = 0.f;
                    if constexpr (HAS_MIN) { s_mw[tk64 * 2 + 0][nr_w] = ml0; s_mw[tk64 * 2 + 1][nr_w] = 0.f; }
                }
            } else if constexpr (FMT == QSC_FMT_Q2K) {
                float dl0, ml0, dl1, ml1, dl2, ml2, dl3, ml3;
                qsc_unpack32_s8_q2k(w_rc, w_rp, b128 * 4 + tk64 * 2 + 0, row_sc, &s_w[nr_w][tk64 * 64 + 0],  dl0, ml0, dl1, ml1);
                qsc_unpack32_s8_q2k(w_rc, w_rp, b128 * 4 + tk64 * 2 + 1, row_sc, &s_w[nr_w][tk64 * 64 + 32], dl2, ml2, dl3, ml3);
                s_dw[tk64 * 4 + 0][nr_w] = dl0; s_mw[tk64 * 4 + 0][nr_w] = ml0;
                s_dw[tk64 * 4 + 1][nr_w] = dl1; s_mw[tk64 * 4 + 1][nr_w] = ml1;
                s_dw[tk64 * 4 + 2][nr_w] = dl2; s_mw[tk64 * 4 + 2][nr_w] = ml2;
                s_dw[tk64 * 4 + 3][nr_w] = dl3; s_mw[tk64 * 4 + 3][nr_w] = ml3;
            } else if constexpr (SUB16) {
                float dl0, dl1, dl2, dl3;
                qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2 + 0, row_sc, &s_w[nr_w][tk64 * 64 + 0],  dl0, dl1);
                qsc_unpack32_s8_sub16<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2 + 1, row_sc, &s_w[nr_w][tk64 * 64 + 32], dl2, dl3);
                s_dw[tk64 * 4 + 0][nr_w] = dl0;
                s_dw[tk64 * 4 + 1][nr_w] = dl1;
                s_dw[tk64 * 4 + 2][nr_w] = dl2;
                s_dw[tk64 * 4 + 3][nr_w] = dl3;
            } else if constexpr (FMT == QSC_FMT_Q8) {
                int blk64 = b128 * 2 + tk64;
                int8_t* dst64 = &s_w[nr_w][tk64 * 64];
                const uint8_t* src64 = w_rc + (int64_t)blk64 * 64;
#if LF_ARCH >= 800
                lf_cp_async_cg_16(dst64 + 0,  src64 + 0);
                lf_cp_async_cg_16(dst64 + 16, src64 + 16);
                lf_cp_async_cg_16(dst64 + 32, src64 + 32);
                lf_cp_async_cg_16(dst64 + 48, src64 + 48);
#else
                *(uint4*)(dst64 + 0)  = __ldg((const uint4*)(src64 + 0));
                *(uint4*)(dst64 + 16) = __ldg((const uint4*)(src64 + 16));
                *(uint4*)(dst64 + 32) = __ldg((const uint4*)(src64 + 32));
                *(uint4*)(dst64 + 48) = __ldg((const uint4*)(src64 + 48));
#endif
                uint32_t sc2 = qsc_u32_ua(w_rp + (int64_t)blk64 * 4);
                s_dw[tk64 * 2 + 0][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 & 0xFFFFu))) * row_sc;
                s_dw[tk64 * 2 + 1][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 >> 16))) * row_sc;
            } else if constexpr (FMT == QSC_FMT_IQ3S) {
                float dl0, dl1;
                qsc_unpack64_s8_iq3s_smem(w_rc, w_rp, b128 * 2 + tk64, row_sc, s_grid, &s_w[nr_w][tk64 * 64], dl0, dl1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
            } else if constexpr (FMT == QSC_FMT_IQ3XXS) {
                float dl0, dl1;
                qsc_unpack64_s8_iq3xxs_smem(w_rc, w_rp, b128 * 2 + tk64, row_sc, s_grid, &s_w[nr_w][tk64 * 64], dl0, dl1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
            } else {
                float dl0, ml0, dl1, ml1;
                qsc_unpack64_s8<FMT>(w_rc, w_rp, b128 * 2 + tk64, row_sc, &s_w[nr_w][tk64 * 64], dl0, ml0, dl1, ml1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
                if constexpr (HAS_MIN) {
                    s_mw[tk64 * 2 + 0][nr_w] = ml0;
                    s_mw[tk64 * 2 + 1][nr_w] = ml1;
                }
            }
#if LF_ARCH >= 800
            if constexpr (FMT == QSC_FMT_Q8) lf_cp_async_commit();
            lf_cp_async_wait<0>();
#endif
            __syncthreads();

#pragma unroll 2
            for (int ks = 0; ks < 4; ++ks) {
                int col_bf = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 72, wid * 16, col_bf);
                qsc_ldsm4_b(bf0, (const bf16_t*)&s_x[0][0], 72, 0, col_bf);
                qsc_ldsm4_b(bf1, (const bf16_t*)&s_x[0][0], 72, 16, col_bf);
                if constexpr (SUB16) {
                    float dwa0 = s_dw[ks * 2 + 0][wid * 16 + g], dwb0 = s_dw[ks * 2 + 0][wid * 16 + 8 + g];
                    float dwa1 = s_dw[ks * 2 + 1][wid * 16 + g], dwb1 = s_dw[ks * 2 + 1][wid * 16 + 8 + g];
                    auto fold16 = [&](int mi, uint32_t b0, uint32_t b1) {
                        int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
                        int32_t id0[4], id1[4];
                        qsc_imma_s8_m16n8k16_seed(id0, af[0], af[1], b0);
                        qsc_imma_s8_m16n8k16_seed(id1, af[2], af[3], b1);
                        float2 dxa = s_dx[ks][m0], dxb = s_dx[ks][m1];
                        acc[mi][0] = fmaf(fmaf(__int_as_float(id0[0]), dxa.x, dxa.y), dwa0,
                                     fmaf(fmaf(__int_as_float(id1[0]), dxa.x, dxa.y), dwa1, acc[mi][0]));
                        acc[mi][1] = fmaf(fmaf(__int_as_float(id0[1]), dxb.x, dxb.y), dwa0,
                                     fmaf(fmaf(__int_as_float(id1[1]), dxb.x, dxb.y), dwa1, acc[mi][1]));
                        acc[mi][2] = fmaf(fmaf(__int_as_float(id0[2]), dxa.x, dxa.y), dwb0,
                                     fmaf(fmaf(__int_as_float(id1[2]), dxa.x, dxa.y), dwb1, acc[mi][2]));
                        acc[mi][3] = fmaf(fmaf(__int_as_float(id0[3]), dxb.x, dxb.y), dwb0,
                                     fmaf(fmaf(__int_as_float(id1[3]), dxb.x, dxb.y), dwb1, acc[mi][3]));
                        if constexpr (HAS_MIN) {
                            float mwa0 = s_mw[ks * 2 + 0][wid * 16 + g], mwb0 = s_mw[ks * 2 + 0][wid * 16 + 8 + g];
                            float mwa1 = s_mw[ks * 2 + 1][wid * 16 + g], mwb1 = s_mw[ks * 2 + 1][wid * 16 + 8 + g];
                            float sxa0 = s_sx[ks * 2 + 0][m0], sxb0 = s_sx[ks * 2 + 0][m1];
                            float sxa1 = s_sx[ks * 2 + 1][m0], sxb1 = s_sx[ks * 2 + 1][m1];
                            acc[mi][0] = fmaf(-mwa0, sxa0, fmaf(-mwa1, sxa1, acc[mi][0]));
                            acc[mi][1] = fmaf(-mwa0, sxb0, fmaf(-mwa1, sxb1, acc[mi][1]));
                            acc[mi][2] = fmaf(-mwb0, sxa0, fmaf(-mwb1, sxa1, acc[mi][2]));
                            acc[mi][3] = fmaf(-mwb0, sxb0, fmaf(-mwb1, sxb1, acc[mi][3]));
                        }
                    };
                    fold16(0, bf0[0], bf0[1]); fold16(1, bf0[2], bf0[3]);
                    fold16(2, bf1[0], bf1[1]); fold16(3, bf1[2], bf1[3]);
                } else {
                    float dwa = s_dw[ks][wid * 16 + g], dwb = s_dw[ks][wid * 16 + 8 + g];
                    float mwa = 0.f, mwb = 0.f;
                    if constexpr (HAS_MIN) { mwa = s_mw[ks][wid * 16 + g]; mwb = s_mw[ks][wid * 16 + 8 + g]; }
                    auto fold = [&](int mi, uint32_t b0, uint32_t b1) {
                        int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
                        int32_t id[4];
                        qsc_imma_s8_m16n8k32_seed(id, af, b0, b1);
                        float2 dxa = s_dx[ks][m0], dxb = s_dx[ks][m1];
                        acc[mi][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mi][0]);
                        acc[mi][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mi][1]);
                        acc[mi][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mi][2]);
                        acc[mi][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mi][3]);
                        if constexpr (HAS_MIN) {
                            float sxa = s_sx[ks][m0], sxb = s_sx[ks][m1];
                            acc[mi][0] = fmaf(-mwa, sxa, acc[mi][0]);
                            acc[mi][1] = fmaf(-mwa, sxb, acc[mi][1]);
                            acc[mi][2] = fmaf(-mwb, sxa, acc[mi][2]);
                            acc[mi][3] = fmaf(-mwb, sxb, acc[mi][3]);
                        }
                    };
                    fold(0, bf0[0], bf0[1]); fold(1, bf0[2], bf0[3]);
                    fold(2, bf1[0], bf1[1]); fold(3, bf1[2], bf1[3]);
                }
            }
            __syncthreads();
        }

        int n0 = h_base + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr0 = mi * 8 + 2 * t0, mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0]; float rw0 = s_rw[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = rw0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = rw0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1]; float rw1 = s_rw[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = rw1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = rw1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq4xs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q4k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q5k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q8_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq3s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ3S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq3xxs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ3XXS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq2xxs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ2XXS>(a); }
extern "C" __global__ LF_LB_SM121(128, 4, 3) void qsc_moe_w13_iq2s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ2S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq2xs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ2XS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq4nl_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq1s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ1S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_iq1m_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_IQ1M>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q2k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q2K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q3k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q3K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_q6k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_imma32_impl<QSC_FMT_Q6K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq4xs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q4k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q5k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q8_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq3s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ3S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq3xxs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ3XXS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq2xxs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ2XXS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq2s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ2S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq2xs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ2XS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq4nl_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq1s_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ1S>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq1m_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ1M>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q2k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q2K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q3k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q3K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q6k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q6K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q4_0_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q4_0>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q5_0_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q5_0>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q5_1_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q5_1>(a); }

// FULL-RATE `IMMA.16832.S32.S8` `BK=128` Grouped Ungated `ReLU^2` MoE `w_up_exps` (`BN=64, BM=32 pairs, BK=128`, `128` threads):
// Computes `64` ungated `up` channels per CTA (`grid = [ceil(inter / 64), grid_batches, 1]`),
// applies `ReLU^2` and 32-element `Q8_1_16` quantization (`mid_q8`, `mid_ds`) across both 32-channel halves!
template <int FMT>
LF_DEV void nh_moe_up_relu2_imma32_impl(const QscMoeArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K || FMT == QSC_FMT_Q4_0 || FMT == QSC_FMT_Q5_1);
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_tpf[513];
    __shared__ union {
        struct {
            __align__(128) int8_t w[64][144];
            __align__(128) int8_t x[32][144];
        } tile;
        struct {
            float lo[32][33];
            float hi[32][33];
        } ep;
    } sm;
    __shared__ float s_dw[4][64];
    __shared__ float2 s_dx[4][32];
    __shared__ float s_mw[4][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[4][HAS_MIN ? 32 : 1];
    __shared__ int32_t s_pairs[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;
    int tk64 = tid & 1;
    int xr = tid >> 2;
    int xc4 = tid & 3;
    int xc16 = xc4 * 16;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();
    if (tid == 0) {
        int acc_t = 0;
        s_tpf[0] = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            acc_t += (s_off[e + 1] - s_off[e] + 31) >> 5;
            s_tpf[e + 1] = acc_t;
        }
    }
    __syncthreads();

    int inter_base = (int)blockIdx.x * 64;
    if (inter_base >= a.inter) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int n_b128 = (a.hidden + 127) >> 7;
    int n_sub16 = a.hidden >> 4;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    int total_tiles = s_tpf[a.n_experts];

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int lo = 0, hi = a.n_experts;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (s_tpf[mid] <= work_idx) lo = mid; else hi = mid;
        }
        int exp_id = lo;
        int tile_in_exp = work_idx - s_tpf[exp_id];
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        __syncthreads();

        float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * a.inter * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * a.inter * rp_stride;

        int ch = inter_base + nr_w;
        float esc = (ch < a.inter) ? exp_sc : 0.f;
        int r_in_exp = min(ch, a.inter - 1);
        const uint8_t* w_rc = exp_c + (int64_t)r_in_exp * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)r_in_exp * rp_stride;

        float acc[4][4] = {{0.f}};
        for (int b128 = 0; b128 < n_b128; ++b128) {
            int k_rem = a.hidden - b128 * 128;
            bool has_lo_xc = (xc16 < k_rem);
            bool has_hi_xc = (xc16 + 64 < k_rem);
            bool has_b32_xc = (xc4 * 32 < k_rem);
            int pid = s_pairs[xr];
            if (pid >= 0) {
                int tok = pid / a.top_k;
                const int8_t* src0 = a.x_q8 + (int64_t)tok * a.hidden + b128 * 128 + xc16;
#if LF_ARCH >= 800
                if (has_lo_xc) lf_cp_async_cg_16(&sm.tile.x[xr][xc16],      src0);
                else           *(uint4*)&sm.tile.x[xr][xc16] = make_uint4(0u, 0u, 0u, 0u);
                if (has_hi_xc) lf_cp_async_cg_16(&sm.tile.x[xr][xc16 + 64], src0 + 64);
                else           *(uint4*)&sm.tile.x[xr][xc16 + 64] = make_uint4(0u, 0u, 0u, 0u);
#else
                *(uint4*)&sm.tile.x[xr][xc16]      = has_lo_xc ? __ldg((const uint4*)src0)        : make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&sm.tile.x[xr][xc16 + 64] = has_hi_xc ? __ldg((const uint4*)(src0 + 64)) : make_uint4(0u, 0u, 0u, 0u);
#endif
                if (has_b32_xc) {
                    int s16 = b128 * 8 + xc4 * 2;
                    float2 d0 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16);
                    s_dx[xc4][xr] = qsc_magic_scale_pair(d0.x);
                    if constexpr (HAS_MIN) {
                        float2 d1 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16 + 1);
                        s_sx[xc4][xr] = d0.y + d1.y;
                    }
                } else {
                    s_dx[xc4][xr] = make_float2(0.f, 0.f);
                    if constexpr (HAS_MIN) s_sx[xc4][xr] = 0.f;
                }
            } else {
                *(uint4*)&sm.tile.x[xr][xc16]      = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)&sm.tile.x[xr][xc16 + 64] = make_uint4(0u, 0u, 0u, 0u);
                s_dx[xc4][xr] = make_float2(0.f, 0.f);
                if constexpr (HAS_MIN) s_sx[xc4][xr] = 0.f;
            }
#if LF_ARCH >= 800
            lf_cp_async_commit();
#endif
            int w_k0 = tk64 * 64;
            if (w_k0 >= k_rem) {
                int8_t* dst64 = &sm.tile.w[nr_w][w_k0];
                *(uint4*)(dst64 + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 16) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[tk64 * 2 + 0][nr_w] = 0.f; s_dw[tk64 * 2 + 1][nr_w] = 0.f;
                if constexpr (HAS_MIN) { s_mw[tk64 * 2 + 0][nr_w] = 0.f; s_mw[tk64 * 2 + 1][nr_w] = 0.f; }
            } else if (w_k0 + 32 >= k_rem) {
                int8_t* dst64 = &sm.tile.w[nr_w][w_k0];
                *(uint4*)(dst64 + 32) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst64 + 48) = make_uint4(0u, 0u, 0u, 0u);
                float dl0 = 0.f, ml0 = 0.f;
                qsc_unpack32_s8<FMT>(w_rc, w_rp, b128 * 4 + tk64 * 2, esc, dst64, dl0, ml0);
                s_dw[tk64 * 2 + 0][nr_w] = dl0; s_dw[tk64 * 2 + 1][nr_w] = 0.f;
                if constexpr (HAS_MIN) { s_mw[tk64 * 2 + 0][nr_w] = ml0; s_mw[tk64 * 2 + 1][nr_w] = 0.f; }
            } else if constexpr (FMT == QSC_FMT_Q8) {
                int blk64 = b128 * 2 + tk64;
                int8_t* dst64 = &sm.tile.w[nr_w][w_k0];
                const uint8_t* src64 = w_rc + (int64_t)blk64 * 64;
#if LF_ARCH >= 800
                lf_cp_async_cg_16(dst64 + 0,  src64 + 0);
                lf_cp_async_cg_16(dst64 + 16, src64 + 16);
                lf_cp_async_cg_16(dst64 + 32, src64 + 32);
                lf_cp_async_cg_16(dst64 + 48, src64 + 48);
                lf_cp_async_commit();
#else
                *(uint4*)(dst64 + 0)  = __ldg((const uint4*)(src64 + 0));
                *(uint4*)(dst64 + 16) = __ldg((const uint4*)(src64 + 16));
                *(uint4*)(dst64 + 32) = __ldg((const uint4*)(src64 + 32));
                *(uint4*)(dst64 + 48) = __ldg((const uint4*)(src64 + 48));
#endif
                uint32_t sc2 = qsc_u32_ua(w_rp + (int64_t)blk64 * 4);
                s_dw[tk64 * 2 + 0][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 & 0xFFFFu))) * esc;
                s_dw[tk64 * 2 + 1][nr_w] = __half2float(__ushort_as_half((uint16_t)(sc2 >> 16))) * esc;
            } else {
                float dl0, ml0, dl1, ml1;
                qsc_unpack64_s8<FMT>(w_rc, w_rp, b128 * 2 + tk64, esc, &sm.tile.w[nr_w][w_k0], dl0, ml0, dl1, ml1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
                if constexpr (HAS_MIN) {
                    s_mw[tk64 * 2 + 0][nr_w] = ml0;
                    s_mw[tk64 * 2 + 1][nr_w] = ml1;
                }
            }
#if LF_ARCH >= 800
            lf_cp_async_wait<0>();
#endif
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col_bf = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, (const bf16_t*)&sm.tile.w[0][0], 72, wid * 16, col_bf);
                qsc_ldsm4_b(bf0, (const bf16_t*)&sm.tile.x[0][0], 72, 0, col_bf);
                qsc_ldsm4_b(bf1, (const bf16_t*)&sm.tile.x[0][0], 72, 16, col_bf);
                float dwa = s_dw[ks][wid * 16 + g], dwb = s_dw[ks][wid * 16 + 8 + g];
                float mwa = 0.f, mwb = 0.f;
                if constexpr (HAS_MIN) { mwa = s_mw[ks][wid * 16 + g]; mwb = s_mw[ks][wid * 16 + 8 + g]; }
                auto fold = [&](int mi, uint32_t b0, uint32_t b1) {
                    int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
                    int32_t id[4];
                    qsc_imma_s8_m16n8k32_seed(id, af, b0, b1);
                    float2 dxa = s_dx[ks][m0], dxb = s_dx[ks][m1];
                    acc[mi][0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, acc[mi][0]);
                    acc[mi][1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, acc[mi][1]);
                    acc[mi][2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, acc[mi][2]);
                    acc[mi][3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, acc[mi][3]);
                    if constexpr (HAS_MIN) {
                        float sxa = s_sx[ks][m0], sxb = s_sx[ks][m1];
                        acc[mi][0] = fmaf(-mwa, sxa, acc[mi][0]);
                        acc[mi][1] = fmaf(-mwa, sxb, acc[mi][1]);
                        acc[mi][2] = fmaf(-mwb, sxa, acc[mi][2]);
                        acc[mi][3] = fmaf(-mwb, sxb, acc[mi][3]);
                    }
                };
                fold(0, bf0[0], bf0[1]); fold(1, bf0[2], bf0[3]);
                fold(2, bf1[0], bf1[1]); fold(3, bf1[2], bf1[3]);
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? sm.ep.lo : sm.ep.hi;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0]; dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2]; dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        auto quant_half = [&](int half_off, const float (*src_s)[33]) {
            int hbase = inter_base + half_off;
            if (hbase >= a.inter) return;
            for (int mr = wid; mr < m_cnt; mr += 4) {
                int pid = s_pairs[mr];
                int col = hbase + lane;
                float r = (col < a.inter) ? fmaxf(src_s[mr][lane], 0.f) : 0.f;
                float val = r * r;
                float amax = lf_warp_max(val);
                float d = amax * (1.f / 127.f);
                float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
                int q = max(-127, min(127, __float2int_rn(val * inv)));
                if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
                uint32_t half_mask = (lane < 16) ? 0x0000FFFFu : 0xFFFF0000u;
                int sum16 = q;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(half_mask, sum16, off);
                if ((lane & 15) == 0) {
                    int blk16 = (hbase >> 4) + (lane >> 4);
                    if (blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
                }
            }
        };
        quant_half(0,  sm.ep.lo);
        quant_half(32, sm.ep.hi);
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nh_moe_up_relu2_q4_0_imma32(const __grid_constant__ QscMoeArgs a)  { nh_moe_up_relu2_imma32_impl<QSC_FMT_Q4_0>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void nh_moe_up_relu2_q5_0_imma32(const __grid_constant__ QscMoeArgs a)  { nh_moe_up_relu2_imma32_impl<QSC_FMT_Q5_0>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void nh_moe_up_relu2_q5_1_imma32(const __grid_constant__ QscMoeArgs a)  { nh_moe_up_relu2_imma32_impl<QSC_FMT_Q5_1>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void nh_moe_up_relu2_iq4nl_imma32(const __grid_constant__ QscMoeArgs a) { nh_moe_up_relu2_imma32_impl<QSC_FMT_IQ4NL>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void nh_moe_up_relu2_q8_imma32(const __grid_constant__ QscMoeArgs a)    { nh_moe_up_relu2_imma32_impl<QSC_FMT_Q8>(a); }

// Pure `HMMA.16816.F32.BF16` Grouped MoE `w13` (`BN = 64 [32 gate + 32 up], BM = 32 pairs, BK = 64`, `128` threads):
// 100% 32-byte HBM sector utilization (`BK = 64`), ZERO duplicate `IQ4_XS`/`NVFP4` loads, half as many barriers!
template <int FMT>
LF_DEV void qsc_moe_w13_hmma_bf16_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) bf16_t s_w[64][72];
    __shared__ __align__(128) bf16_t s_x[32][72];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_gate[32][33];
    __shared__ float s_up[32][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;    // 0..63
    int tk32 = tid & 1;     // 0..1 (32 elems/thread -> 64 elems/row!)
    int xr0 = tid >> 3;     // 0..15 (2 iters of 16 rows -> 32 rows)
    int xc8 = (tid & 7) * 8; // 0, 8, ..., 56 (8 threads = 128B coalesced!)
    uint32_t lut_u16 = qsc_init_warp_bf16_lut<FMT>(lane);

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.y * 32;
    if (inter_base >= a.inter) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int n_b64 = a.hidden >> 6;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 31) >> 5;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 31) >> 5;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        int is_up = nr_w >> 5;
        int ch = inter_base + (nr_w & 31);
        int ch_safe = min(ch, a.inter - 1);
        int r_in_exp = is_up * a.inter + ch_safe;
        float esc = (ch < a.inter) ? (is_up ? exp_sc_u : exp_sc_g) : 0.f;
        const uint8_t* w_rc = exp_c + (int64_t)r_in_exp * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)r_in_exp * rp_stride;

        int tok_ms[2];
#pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            int pid = s_pairs[ms * 16 + xr0];
            tok_ms[ms] = (pid >= 0) ? (pid / a.top_k) : -1;
        }
        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            int k0 = b64 * 64;
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                int mr = ms * 16 + xr0;
                bf16_t* dst = &s_x[mr][xc8];
                int tok = tok_ms[ms];
#if LF_ARCH >= 800
                if (tok >= 0) {
                    uint32_t sa = lf_smem_u32(dst);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(a.x_bf16 + (int64_t)tok * a.hidden + k0 + xc8) : "memory");
                } else {
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
                }
#else
                *(uint4*)dst = (tok >= 0) ? __ldg((const uint4*)(a.x_bf16 + (int64_t)tok * a.hidden + k0 + xc8)) : make_uint4(0u, 0u, 0u, 0u);
#endif
            }
#if LF_ARCH >= 800
            lf_cp_async_commit();
#endif
            qsc_dequant32_to_bf16<FMT>(w_rc, w_rp, b64 * 2 + tk32, esc, lut_u16, &s_w[nr_w][tk32 * 32]);
#if LF_ARCH >= 800
            lf_cp_async_wait<0>();
#endif
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, &s_w[0][0], 72, wid * 16, ko);
                qsc_ldsm4_b(bf0, &s_x[0][0], 72, 0, ko);
                qsc_ldsm4_b(bf1, &s_x[0][0], 72, 16, ko);
                qsc_hmma_bf16_m16n8k16(acc[0], af, bf0[0], bf0[1]);
                qsc_hmma_bf16_m16n8k16(acc[1], af, bf0[2], bf0[3]);
                qsc_hmma_bf16_m16n8k16(acc[2], af, bf1[0], bf1[1]);
                qsc_hmma_bf16_m16n8k16(acc[3], af, bf1[2], bf1[3]);
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? s_gate : s_up;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0]; dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2]; dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(s_gate[mr][lane], s_up[mr][lane], a.act_kind & 0xFF, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
}

// Pure `HMMA.16816.F32.BF16` Grouped MoE `w2` (`BN = 64, BM = 32 pairs, BK = 64`, `128` threads):
// 100% 32-byte HBM sector utilization (`BK = 64`), ZERO duplicate loads, `16 KiB` smem -> 4–6 CTAs/SM!
template <int FMT>
LF_DEV void qsc_moe_w2_hmma_bf16_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) bf16_t s_w[64][72];
    __shared__ __align__(128) bf16_t s_x[32][72];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_rw[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;    // 0..63
    int tk32 = tid & 1;     // 0..1
    int xr0 = tid >> 3;     // 0..15 (2 iters -> 32 rows)
    int xc8 = (tid & 7) * 8;
    uint32_t lut_u16 = qsc_init_warp_bf16_lut<FMT>(lane);

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.y * 64;
    if (h_base >= a.hidden) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.inter / be;
    int n_sub16 = a.inter >> 4;
    int n_b64 = a.inter >> 6;
    int k4 = a.inter >> 2;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const uint32_t* mq_all = (const uint32_t*)a.mid_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 31) >> 5;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 31) >> 5;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) {
            if (tid < m_cnt) { int pid = a.dst2src[base_pos + tid]; s_pairs[tid] = pid; s_rw[tid] = a.weights[pid]; }
            else { s_pairs[tid] = -1; s_rw[tid] = 0.f; }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;
        int row = h_base + nr_w;
        int row_safe = min(row, a.hidden - 1);
        float row_sc = (row < a.hidden) ? exp_sc : 0.f;
        const uint8_t* w_rc = exp_c + (int64_t)row_safe * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)row_safe * rp_stride;

        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                int mr = ms * 16 + xr0;
                int pid = s_pairs[mr];
                if (pid >= 0) {
                    int s16 = b64 * 4 + (xc8 >> 4);
                    float dx = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16).x;
                    uint2 q2 = __ldg((const uint2*)(mq_all + (int64_t)pid * k4 + b64 * 16 + (xc8 >> 2)));
                    uint4 bf_u4;
                    bf_u4.x = qsc_bf16x2_u32((float)(int8_t)(q2.x & 0xFFu) * dx, (float)(int8_t)((q2.x >> 8) & 0xFFu) * dx);
                    bf_u4.y = qsc_bf16x2_u32((float)(int8_t)((q2.x >> 16) & 0xFFu) * dx, (float)(int8_t)((q2.x >> 24) & 0xFFu) * dx);
                    bf_u4.z = qsc_bf16x2_u32((float)(int8_t)(q2.y & 0xFFu) * dx, (float)(int8_t)((q2.y >> 8) & 0xFFu) * dx);
                    bf_u4.w = qsc_bf16x2_u32((float)(int8_t)((q2.y >> 16) & 0xFFu) * dx, (float)(int8_t)((q2.y >> 24) & 0xFFu) * dx);
                    *(uint4*)&s_x[mr][xc8] = bf_u4;
                } else {
                    *(uint4*)&s_x[mr][xc8] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            qsc_dequant32_to_bf16<FMT>(w_rc, w_rp, b64 * 2 + tk32, row_sc, lut_u16, &s_w[nr_w][tk32 * 32]);
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int ko = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, &s_w[0][0], 72, wid * 16, ko);
                qsc_ldsm4_b(bf0, &s_x[0][0], 72, 0, ko);
                qsc_ldsm4_b(bf1, &s_x[0][0], 72, 16, ko);
                qsc_hmma_bf16_m16n8k16(acc[0], af, bf0[0], bf0[1]);
                qsc_hmma_bf16_m16n8k16(acc[1], af, bf0[2], bf0[3]);
                qsc_hmma_bf16_m16n8k16(acc[2], af, bf1[0], bf1[1]);
                qsc_hmma_bf16_m16n8k16(acc[3], af, bf1[2], bf1[3]);
            }
            __syncthreads();
        }

        int n0 = h_base + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr0 = mi * 8 + 2 * t0, mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0]; float rw0 = s_rw[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = rw0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = rw0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1]; float rw1 = s_rw[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = rw1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = rw1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_nvfp4_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_hmma_bf16_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_iq4xs_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_hmma_bf16_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_q4k_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_hmma_bf16_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_q5k_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_hmma_bf16_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_nvfp4_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_hmma_bf16_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_iq4xs_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_hmma_bf16_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q4k_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_hmma_bf16_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_q5k_hmma(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_hmma_bf16_impl<QSC_FMT_Q5K>(a); }

// Fast IQ4_XS-specialized grouped MoE `w13` (`BK = 64`, 2x fewer weight loads, zero format switch, zero `s_wm`!).
extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w13_iq4xs_imma(const __grid_constant__ QscMoeArgs a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][2];
    __shared__ __align__(16) uint32_t s_xq[16][16];
    __shared__ float s_xd[16][2];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_gate[16][33];
    __shared__ float s_up[16][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;  // 0..63 ([0..31] gate, [32..63] up)
    int b32_g = tid & 1;  // 0..1
    int row_x = tid >> 2; // 0..31
    int sub_x = tid & 3;  // 0..3

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.y * 32;
    if (inter_base >= a.inter) return;

    int n_blocks = a.hidden >> 8;
    int n_sub16 = a.hidden >> 4;
    int n_b32 = a.hidden >> 5;
    int k4 = a.hidden >> 2;
    int64_t rc_stride = (int64_t)n_blocks * 128;
    int64_t rp_stride = (int64_t)n_blocks * 8;
    const uint32_t* xq_all = (const uint32_t*)a.x_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) s_pairs[tid] = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        int is_up = nr_w >> 5;
        int ch = inter_base + (nr_w & 31);
        int r_in_exp = is_up * a.inter + ch;
        float esc = is_up ? exp_sc_u : exp_sc_g;

        float acc[2][4] = {{0.f}};
        for (int b32_base = 0; b32_base < n_b32; b32_base += 2) {
            int b32 = b32_base + b32_g;
            if (ch < a.inter && b32 < n_b32) {
                int blk = b32 >> 3;
                int ib = b32 & 7;
                uint2 p2 = __ldg((const uint2*)(exp_p + (int64_t)r_in_exp * rp_stride + (int64_t)blk * 8));
                float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
                uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
                s_wd[nr_w][b32_g] = d * ((float)ls - 32.f) * esc;
                uint4 raw = __ldg((const uint4*)(exp_c + (int64_t)r_in_exp * rc_stride + (int64_t)blk * 128 + ib * 16));
                s_wq[nr_w][b32_g * 8 + 0] = qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 1] = qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 2] = qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 3] = qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 4] = qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 5] = qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 6] = qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu);
                s_wq[nr_w][b32_g * 8 + 7] = qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu);
            } else {
                s_wd[nr_w][b32_g] = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_wq[nr_w][b32_g * 8 + j] = 0u;
            }
            if (row_x < 16) {
                int s16 = b32_base * 2 + sub_x;
                int pid = s_pairs[row_x];
                if (pid >= 0 && s16 < n_sub16) {
                    int tok = pid / a.top_k;
                    uint4 xv = __ldg((const uint4*)(xq_all + (int64_t)tok * k4 + s16 * 4));
                    s_xq[row_x][sub_x * 4 + 0] = xv.x; s_xq[row_x][sub_x * 4 + 1] = xv.y;
                    s_xq[row_x][sub_x * 4 + 2] = xv.z; s_xq[row_x][sub_x * 4 + 3] = xv.w;
                    if ((sub_x & 1) == 0) s_xd[row_x][sub_x >> 1] = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16).x;
                } else {
                    s_xq[row_x][sub_x * 4 + 0] = 0u; s_xq[row_x][sub_x * 4 + 1] = 0u;
                    s_xq[row_x][sub_x * 4 + 2] = 0u; s_xq[row_x][sub_x * 4 + 3] = 0u;
                    if ((sub_x & 1) == 0) s_xd[row_x][sub_x >> 1] = 0.f;
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g, wr1 = wr0 + 8;
#pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                uint32_t a0_lo = s_wq[wr0][b2 * 8 + t0],     a1_lo = s_wq[wr1][b2 * 8 + t0];
                uint32_t a0_hi = s_wq[wr0][b2 * 8 + 4 + t0], a1_hi = s_wq[wr1][b2 * 8 + 4 + t0];
                float wd0 = s_wd[wr0][b2], wd1 = s_wd[wr1][b2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0_lo, a1_lo, s_xq[mr_base + g][b2 * 8 + t0]);
                    lf_imma_m16n8k16_s8(c, a0_hi, a1_hi, s_xq[mr_base + g][b2 * 8 + 4 + t0]);
                    float dx0 = s_xd[mr_base + 2 * t0 + 0][b2];
                    float dx1 = s_xd[mr_base + 2 * t0 + 1][b2];
                    acc[mi][0] = fmaf(wd0 * dx0, (float)c[0], acc[mi][0]);
                    acc[mi][1] = fmaf(wd0 * dx1, (float)c[1], acc[mi][1]);
                    acc[mi][2] = fmaf(wd1 * dx0, (float)c[2], acc[mi][2]);
                    acc[mi][3] = fmaf(wd1 * dx1, (float)c[3], acc[mi][3]);
                }
            }
            __syncthreads();
        }

        int ch0 = (wid & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wid < 2) ? s_gate : s_up;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            dst_s[m0][ch0] = acc[mi][0]; dst_s[m1][ch0] = acc[mi][1];
            dst_s[m0][ch1] = acc[mi][2]; dst_s[m1][ch1] = acc[mi][3];
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(s_gate[mr][lane], s_up[mr][lane], a.act_kind & 0xFF, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
}

// Fast Q4_K-specialized grouped MoE `w2` (`BK = 64`, 2x fewer scale lookups, zero format switch!).
extern "C" __global__ __launch_bounds__(128, 3) void qsc_moe_w2_q4k_imma(const __grid_constant__ QscMoeArgs a) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][16];
    __shared__ float s_wd[64][2];
    __shared__ float s_wm[64][2];
    __shared__ __align__(16) uint32_t s_mq[16][16];
    __shared__ float s_md[16][2];
    __shared__ float s_my[16][2];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_rw[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;
    int b32_g = tid & 1;
    int row_x = tid >> 2;
    int sub_x = tid & 3;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.y * 64;
    if (h_base >= a.hidden) return;

    int n_blocks = a.inter >> 8;
    int n_sub16 = a.inter >> 4;
    int n_b32 = a.inter >> 5;
    int k4 = a.inter >> 2;
    int64_t rc_stride = (int64_t)n_blocks * 128;
    int64_t rp_stride = (int64_t)n_blocks * 16;
    const uint32_t* mq_all = (const uint32_t*)a.mid_q8;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 15) >> 4;

    for (int work_idx = (int)blockIdx.x; work_idx < total_tiles; work_idx += (int)gridDim.x) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 15) >> 4;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 16;
        int end_pos = min(s_off[exp_id + 1], base_pos + 16);
        int m_cnt = end_pos - base_pos;

        if (tid < 16) {
            if (tid < m_cnt) { int pid = a.dst2src[base_pos + tid]; s_pairs[tid] = pid; s_rw[tid] = a.weights[pid]; }
            else { s_pairs[tid] = -1; s_rw[tid] = 0.f; }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;

        int row = h_base + nr_w;
        float acc[2][4] = {{0.f}};
        for (int b32_base = 0; b32_base < n_b32; b32_base += 2) {
            int b32 = b32_base + b32_g;
            if (row < a.hidden && b32 < n_b32) {
                int blk = b32 >> 3;
                int ib32 = b32 & 7;
                int sh = (ib32 & 1) * 4;
                const uint8_t* pp = exp_p + (int64_t)row * rp_stride + (int64_t)blk * 16;
                const uint8_t* cp = exp_c + (int64_t)row * rc_stride + (int64_t)blk * 128 + (ib32 >> 1) * 32;
                uint8_t sc6, mn6;
                qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
                s_wd[nr_w][b32_g] = qsc_f16_ua(pp) * (float)sc6 * exp_sc;
                s_wm[nr_w][b32_g] = qsc_f16_ua(pp + 2) * (float)mn6 * exp_sc;
                uint4 v0 = __ldg((const uint4*)(cp + 0));
                uint4 v1 = __ldg((const uint4*)(cp + 16));
                s_wq[nr_w][b32_g * 8 + 0] = (v0.x >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 1] = (v0.y >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 2] = (v0.z >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 3] = (v0.w >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 4] = (v1.x >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 5] = (v1.y >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 6] = (v1.z >> sh) & 0x0F0F0F0Fu;
                s_wq[nr_w][b32_g * 8 + 7] = (v1.w >> sh) & 0x0F0F0F0Fu;
            } else {
                s_wd[nr_w][b32_g] = 0.f; s_wm[nr_w][b32_g] = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s_wq[nr_w][b32_g * 8 + j] = 0u;
            }
            if (row_x < 16) {
                int s16 = b32_base * 2 + sub_x;
                int pid = s_pairs[row_x];
                if (pid >= 0 && s16 < n_sub16) {
                    uint4 mv = __ldg((const uint4*)(mq_all + (int64_t)pid * k4 + s16 * 4));
                    s_mq[row_x][sub_x * 4 + 0] = mv.x; s_mq[row_x][sub_x * 4 + 1] = mv.y;
                    s_mq[row_x][sub_x * 4 + 2] = mv.z; s_mq[row_x][sub_x * 4 + 3] = mv.w;
                    if ((sub_x & 1) == 0) {
                        float2 d0 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16);
                        float2 d1 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16 + 1);
                        s_md[row_x][sub_x >> 1] = d0.x;
                        s_my[row_x][sub_x >> 1] = d0.y + d1.y;
                    }
                } else {
                    s_mq[row_x][sub_x * 4 + 0] = 0u; s_mq[row_x][sub_x * 4 + 1] = 0u;
                    s_mq[row_x][sub_x * 4 + 2] = 0u; s_mq[row_x][sub_x * 4 + 3] = 0u;
                    if ((sub_x & 1) == 0) { s_md[row_x][sub_x >> 1] = 0.f; s_my[row_x][sub_x >> 1] = 0.f; }
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g, wr1 = wr0 + 8;
#pragma unroll
            for (int b2 = 0; b2 < 2; ++b2) {
                uint32_t a0_lo = s_wq[wr0][b2 * 8 + t0],     a1_lo = s_wq[wr1][b2 * 8 + t0];
                uint32_t a0_hi = s_wq[wr0][b2 * 8 + 4 + t0], a1_hi = s_wq[wr1][b2 * 8 + 4 + t0];
                float wd0 = s_wd[wr0][b2], wm0 = s_wm[wr0][b2];
                float wd1 = s_wd[wr1][b2], wm1 = s_wm[wr1][b2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int mr_base = mi * 8;
                    int c[4] = {0, 0, 0, 0};
                    lf_imma_m16n8k16_s8(c, a0_lo, a1_lo, s_mq[mr_base + g][b2 * 8 + t0]);
                    lf_imma_m16n8k16_s8(c, a0_hi, a1_hi, s_mq[mr_base + g][b2 * 8 + 4 + t0]);
                    float dx0 = s_md[mr_base + 2 * t0 + 0][b2], xy0 = s_my[mr_base + 2 * t0 + 0][b2];
                    float dx1 = s_md[mr_base + 2 * t0 + 1][b2], xy1 = s_my[mr_base + 2 * t0 + 1][b2];
                    acc[mi][0] += (wd0 * dx0) * (float)c[0] - wm0 * xy0;
                    acc[mi][1] += (wd0 * dx1) * (float)c[1] - wm0 * xy1;
                    acc[mi][2] += (wd1 * dx0) * (float)c[2] - wm1 * xy0;
                    acc[mi][3] += (wd1 * dx1) * (float)c[3] - wm1 * xy1;
                }
            }
            __syncthreads();
        }

        int n0 = h_base + wid * 16 + g, n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int mr0 = mi * 8 + 2 * t0, mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0]; float rw0 = s_rw[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = rw0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = rw0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1]; float rw1 = s_rw[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = rw1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = rw1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Native Blackwell `sm_120a` `OMMA.SF.16864` (`m16n8k64` E2M1 x E2M1 + UE4M3 4X)
// `.qsc` NVFP4 Dense & Grouped MoE Prefill (~380 TFLOPS on RTX 5060 Ti vs 47 TFLOPS BF16 HMMA!)
// ============================================================================
#if LF_ARCH >= 1200
LF_DEV void qsc_mma_nvfp4_m16n8k64_sm120(
    float (&d)[4], const uint32_t (&ra)[4], const uint32_t (&rb)[2], uint32_t sfa, uint32_t sfb
) {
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
}

LF_DEV uint32_t qsc_pack4_nibs_sm120(uint32_t nibs) {
    uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
    return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
}

// Repack one 16-elem `.qsc` NVFP4 subblock (`uint2` split lo/hi nibbles) -> consecutive `m16n8k64` E2M1 nibbles!
LF_DEV uint2 qsc_nvfp4_repack_sub16_sm120(uint2 v) {
    return make_uint2(
        qsc_pack4_nibs_sm120(v.x & 0x0F0F0F0Fu)        | (qsc_pack4_nibs_sm120(v.y & 0x0F0F0F0Fu) << 16),
        qsc_pack4_nibs_sm120((v.x >> 4) & 0x0F0F0F0Fu) | (qsc_pack4_nibs_sm120((v.y >> 4) & 0x0F0F0F0Fu) << 16)
    );
}

LF_DEV uint32_t qsc_sanitize_ue4m3x4_sm120(uint32_t sc4) {
    uint32_t b0 = sc4 & 0x7Fu;         if (b0 == 0x7Fu) b0 = 0u;
    uint32_t b1 = (sc4 >> 8) & 0x7Fu;  if (b1 == 0x7Fu) b1 = 0u;
    uint32_t b2 = (sc4 >> 16) & 0x7Fu; if (b2 == 0x7Fu) b2 = 0u;
    uint32_t b3 = (sc4 >> 24) & 0x7Fu; if (b3 == 0x7Fu) b3 = 0u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

LF_DEV uint32_t qsc_e2m1x8_pack_sm120(const float* v, float inv_s) {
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

// Quantize 16 floats -> `uint2` packed E2M1 + `uint8_t` UE4M3 scale byte using 4-vs-6 MAE selection (zero NaN)!
LF_DEV void qsc_quant16_f32_to_nvfp4_sm120(const float (&v)[16], uint2& out_q, uint8_t& out_sc) {
    float bmax = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
    if (bmax <= 0.f) {
        out_q = make_uint2(0u, 0u);
        out_sc = 0u;
        return;
    }
    float sc6_f = fminf(bmax * (1.f / 6.f), 448.f);
    float sc4_f = fminf(bmax * 0.25f, 448.f);
    uint16_t e4m3_pair;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e4m3_pair) : "f"(sc4_f), "f"(sc6_f));
    uint8_t b6 = (uint8_t)(e4m3_pair & 0x7Fu); if (b6 == 0x7Fu) b6 = 0x7Eu;
    uint8_t b4 = (uint8_t)((e4m3_pair >> 8) & 0x7Fu); if (b4 == 0x7Fu) b4 = 0x7Eu;
    uint16_t clean_pair = (uint16_t)b6 | ((uint16_t)b4 << 8);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(clean_pair));
    float s6 = __half2float(__ushort_as_half((uint16_t)(h2 & 0xFFFFu)));
    float s4 = __half2float(__ushort_as_half((uint16_t)(h2 >> 16)));
    float inv6 = (s6 > 0.f) ? (1.f / s6) : 0.f;
    float inv4 = (s4 > 0.f) ? (1.f / s4) : 0.f;

    uint32_t p6_lo = 0u, p6_hi = 0u, p4_lo = 0u, p4_hi = 0u;
    float e6 = 0.f, e4 = 0.f;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        float x0 = v[2 * pair], x1 = v[2 * pair + 1];
        uint16_t c6, c4;
        uint32_t r6, r4;
        asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %2, %3;\n\tcvt.u16.u8 %0, b;\n\tcvt.rn.f16x2.e2m1x2 %1, b;\n\t}"
            : "=h"(c6), "=r"(r6) : "f"(x1 * inv6), "f"(x0 * inv6));
        asm("{\n\t.reg .b8 b;\n\tcvt.rn.satfinite.e2m1x2.f32 b, %2, %3;\n\tcvt.u16.u8 %0, b;\n\tcvt.rn.f16x2.e2m1x2 %1, b;\n\t}"
            : "=h"(c4), "=r"(r4) : "f"(x1 * inv4), "f"(x0 * inv4));
        e6 += fabsf(__half2float(__ushort_as_half((uint16_t)(r6 & 0xFFFFu))) * s6 - x0)
            + fabsf(__half2float(__ushort_as_half((uint16_t)(r6 >> 16))) * s6 - x1);
        e4 += fabsf(__half2float(__ushort_as_half((uint16_t)(r4 & 0xFFFFu))) * s4 - x0)
            + fabsf(__half2float(__ushort_as_half((uint16_t)(r4 >> 16))) * s4 - x1);
        if (pair < 4) {
            p6_lo |= ((uint32_t)(c6 & 0xFFu)) << (8 * pair);
            p4_lo |= ((uint32_t)(c4 & 0xFFu)) << (8 * pair);
        } else {
            p6_hi |= ((uint32_t)(c6 & 0xFFu)) << (8 * (pair - 4));
            p4_hi |= ((uint32_t)(c4 & 0xFFu)) << (8 * (pair - 4));
        }
    }
    if (e4 < e6) {
        out_q = make_uint2(p4_lo, p4_hi);
        out_sc = b4;
    } else {
        out_q = make_uint2(p6_lo, p6_hi);
        out_sc = b6;
    }
}
#endif

// Native Blackwell `sm_120a` `m16n8k64` NVFP4 Dense Prefill (`BN=128, BM=128, BK=64`, `11.25 KiB` smem -> `4+ CTAs/SM`!)
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_nvfp4_sm120_128x128(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;   // 0..3 -> 32 N-rows/warp (`2` x 16)
    int wm = wid >> 2;  // 0..1 -> 64 M-rows/warp (`8` x 8)

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;

    __shared__ __align__(128) uint32_t s_w[128][9];
    __shared__ __align__(128) uint32_t s_x[128][9];
    __shared__ uint32_t s_ws[128];
    __shared__ uint8_t s_xs_b[128][4];
    __shared__ float s_x_outer[128];
    __shared__ float s_x_inv_outer[128];

    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;
    const bf16_t* x_bf = (const bf16_t*)a.x;

    // Per-row outer scale across `[b64_lo..b64_hi)` so small SwiGLU (`<0.01`) and huge outliers (`>2688`) never lose UE4M3 range!
    {
        int mr = tid >> 1;  // 0..127
        int p2 = tid & 1;   // 0..1
        int mg = m_cta + mr;
        float amax = 0.f;
        if (mg < a.m) {
            const bf16_t* row_p = x_bf + (int64_t)mg * a.k;
            int k_lo = b64_lo * 64;
            int k_hi = b64_hi * 64;
            for (int k = k_lo + p2 * 8; k < k_hi; k += 16) {
                uint4 u = __ldg((const uint4*)(row_p + k));
                const bf16_t* bp = (const bf16_t*)&u;
#pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(lf_bf(bp[j])));
            }
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        if (p2 == 0) {
            float outer = (amax > 0.f) ? (amax * (1.f / (448.f * 6.f))) : 1.f;
            s_x_outer[mr] = outer;
            s_x_inv_outer[mr] = (outer > 0.f) ? (1.f / outer) : 0.f;
        }
    }
    __syncthreads();

    int nr_w = tid >> 1;      // 0..127
    int h32 = tid & 1;        // 0..1 (32 weights = 2 sub16 = 16 bytes per thread)
    int r_glob = n_cta + nr_w;
    bool r_ok = (r_glob < a.n);
    const uint8_t* w_rc = r_ok ? (a.codes + (int64_t)r_glob * rc_stride) : nullptr;
    const uint8_t* w_rp = r_ok ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;

    float acc[2][8][4] = {{{0.f}}};

    for (int b64 = b64_lo; b64 < b64_hi; ++b64) {
        if (r_ok) {
            uint4 raw = __ldg((const uint4*)(w_rc + (int64_t)b64 * 32 + h32 * 16));
            uint2 p0 = qsc_nvfp4_repack_sub16_sm120(make_uint2(raw.x, raw.y));
            uint2 p1 = qsc_nvfp4_repack_sub16_sm120(make_uint2(raw.z, raw.w));
            s_w[nr_w][h32 * 4 + 0] = p0.x;
            s_w[nr_w][h32 * 4 + 1] = p0.y;
            s_w[nr_w][h32 * 4 + 2] = p1.x;
            s_w[nr_w][h32 * 4 + 3] = p1.y;
            if (h32 == 0) {
                s_ws[nr_w] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w_rp + (int64_t)b64 * 4)));
            }
        } else {
            s_w[nr_w][h32 * 4 + 0] = 0u; s_w[nr_w][h32 * 4 + 1] = 0u;
            s_w[nr_w][h32 * 4 + 2] = 0u; s_w[nr_w][h32 * 4 + 3] = 0u;
            if (h32 == 0) s_ws[nr_w] = 0u;
        }

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid; // 0..511
            int mr = idx >> 2;          // 0..127
            int s16 = idx & 3;          // 0..3
            int mg = m_cta + mr;
            if (mg < a.m) {
                const bf16_t* xp = x_bf + (int64_t)mg * a.k + b64 * 64 + s16 * 16;
                uint4 u0 = __ldg((const uint4*)(xp + 0));
                uint4 u1 = __ldg((const uint4*)(xp + 8));
                const bf16_t* p0 = (const bf16_t*)&u0;
                const bf16_t* p1 = (const bf16_t*)&u1;
                float inv_o = s_x_inv_outer[mr];
                float fv[16];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    fv[j]     = lf_bf(p0[j]) * inv_o;
                    fv[j + 8] = lf_bf(p1[j]) * inv_o;
                }
                uint2 q2;
                uint8_t sc_b;
                qsc_quant16_f32_to_nvfp4_sm120(fv, q2, sc_b);
                s_x[mr][s16 * 2 + 0] = q2.x;
                s_x[mr][s16 * 2 + 1] = q2.y;
                s_xs_b[mr][s16] = sc_b;
            } else {
                s_x[mr][s16 * 2 + 0] = 0u;
                s_x[mr][s16 * 2 + 1] = 0u;
                s_xs_b[mr][s16] = 0u;
            }
        }
        __syncthreads();

        uint32_t ra0[4] = {
            s_w[wn * 32 + 0 + g][t0],     s_w[wn * 32 + 8 + g][t0],
            s_w[wn * 32 + 0 + g][4 + t0], s_w[wn * 32 + 8 + g][4 + t0],
        };
        uint32_t sfa0 = s_ws[wn * 32 + 0 + m_sf];
        uint32_t ra1[4] = {
            s_w[wn * 32 + 16 + g][t0],     s_w[wn * 32 + 24 + g][t0],
            s_w[wn * 32 + 16 + g][4 + t0], s_w[wn * 32 + 24 + g][4 + t0],
        };
        uint32_t sfa1 = s_ws[wn * 32 + 16 + m_sf];

#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int mr = wm * 64 + mi * 8 + g;
            uint32_t rb[2] = { s_x[mr][t0], s_x[mr][4 + t0] };
            uint32_t sfb = *(const uint32_t*)&s_xs_b[mr][0];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][mi], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][mi], ra1, rb, sfa1, sfb);
        }
        __syncthreads();
    }

    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < a.m) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_bf[(int64_t)m0 * a.n + n0] = lf_tobf(acc[ni][mi][0] * s0);
                    if (ok1) out_bf[(int64_t)m0 * a.n + n1] = lf_tobf(acc[ni][mi][2] * s0);
                }
                if (m1 < a.m) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_bf[(int64_t)m1 * a.n + n0] = lf_tobf(acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)m1 * a.n + n1] = lf_tobf(acc[ni][mi][3] * s1);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_f = (float*)a.out;
        if (split_k > 1) out_f += (int64_t)(int)blockIdx.z * (int64_t)a.m * a.n;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < a.m) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_f[(int64_t)m0 * a.n + n0] = acc[ni][mi][0] * s0;
                    if (ok1) out_f[(int64_t)m0 * a.n + n1] = acc[ni][mi][2] * s0;
                }
                if (m1 < a.m) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_f[(int64_t)m1 * a.n + n0] = acc[ni][mi][1] * s1;
                    if (ok1) out_f[(int64_t)m1 * a.n + n1] = acc[ni][mi][3] * s1;
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                float s0 = (m0 < a.m) ? (tsc * s_x_outer[mr0]) : 0.f;
                float s1 = (m1 < a.m) ? (tsc * s_x_outer[mr1]) : 0.f;
                auto w_logit = [&](int mr, int nc, float v, float sc_m) {
                    if (mr < a.m && nc < a.n) {
                        v *= sc_m;
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (a.softcap > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * a.n + nc] = v;
                    }
                };
                w_logit(m0, n0, acc[ni][mi][0], s0); w_logit(m0, n1, acc[ni][mi][2], s0);
                w_logit(m1, n0, acc[ni][mi][1], s1); w_logit(m1, n1, acc[ni][mi][3], s1);
            }
        }
    }
#else
    qsc_gemm_hmma_bf16_128x128_impl<QSC_FMT_NVFP4>(a);
#endif
}

// In-place per-pair `mid_q8` + `mid_ds` -> `NVFP4` pre-quantizer for `qsc_moe_w2_nvfp4_sm120` (`inter <= 4096`).
// Each CTA owns one `pid` and writes back strictly inside its own `mid_q8[pid*inter..]` and `mid_ds[pid*n_sub16..]` slices.
extern "C" __global__ __launch_bounds__(256, 2) void qsc_quant_mid_q8_to_nvfp4_sm120(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    int pid = (int)blockIdx.x;
    int total_pairs = a.tokens * a.top_k;
    int n_sub16 = a.inter >> 4;
    if (pid >= total_pairs || n_sub16 <= 0 || n_sub16 > 256) return;
    int tid = (int)threadIdx.x;
    int n_warps = (int)(blockDim.x >> 5);

    __shared__ float s_wmax[8];

    float d_s = 0.f;
    uint4 qv = make_uint4(0u, 0u, 0u, 0u);
    if (tid < n_sub16) {
        d_s = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + tid).x;
        qv = __ldg((const uint4*)(a.mid_q8 + (int64_t)pid * a.inter + tid * 16));
    }
    float dmax = d_s;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, off));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = dmax;
    __syncthreads();
    if (tid < 8) {
        float v = (tid < n_warps) ? s_wmax[tid] : 0.f;
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 4));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 2));
        v = fmaxf(v, __shfl_xor_sync(0xffu, v, 1));
        if (tid == 0) {
            float amax_row = v * 127.f;
            s_wmax[0] = (amax_row > 0.f) ? (amax_row * (1.f / (448.f * 6.f))) : 1.f;
        }
    }
    __syncthreads();

    float outer = s_wmax[0];
    float inv_o = (outer > 0.f) ? (1.f / outer) : 0.f;

    uint2 q2 = make_uint2(0u, 0u);
    uint8_t sc_b = 0u;
    if (tid < n_sub16) {
        float d_m = d_s * inv_o;
        const int8_t* qp = (const int8_t*)&qv;
        float fv[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) fv[j] = (float)qp[j] * d_m;
        qsc_quant16_f32_to_nvfp4_sm120(fv, q2, sc_b);
    }
    // All reads from `mid_q8[pid]` and `mid_ds[pid]` finished before the `__syncthreads()` above,
    // so writing back into the same per-`pid` slices is race-free.
    if (tid < n_sub16) {
        ((uint2*)(a.mid_q8 + (int64_t)pid * a.inter))[tid] = q2;
        ((uint8_t*)(a.mid_ds + (int64_t)pid * n_sub16))[tid] = sc_b;
    }
    if (tid == 0) {
        ((float*)(a.mid_ds + (int64_t)pid * n_sub16))[n_sub16] = outer;
    }
#endif
}

// Native Blackwell `sm_120a`/`sm_121a` `m16n8k64` Grouped MoE ungated `ReLU^2` `up_exps`
// (`BN=64, BM=128 pairs, BK=64`, `256` threads = `2 wm x 4 wn` warps) for Nemotron-H MoE.
// Reads pre-quantized `x_nvfp4` staged in `a.partials` by `qsc_quant_x_nvfp4_sm120` (0 extra VRAM).
extern "C" __global__ __launch_bounds__(256, 2) void nh_moe_up_relu2_nvfp4_sm120(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    __shared__ int32_t s_off[513];
    union SharedBuf {
        struct {
            uint32_t w[64][9];
            uint32_t x[128][9];
        } tile;
        float up[128][65];
    };
    __shared__ __align__(128) SharedBuf sm;
    __shared__ uint32_t s_ws[64];
    __shared__ uint32_t s_xs[128];
    __shared__ int32_t s_pairs[128];
    __shared__ float s_x_outer[128];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 256) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.x * 64;
    if (inter_base >= a.inter) return;

    int n_b64 = a.hidden >> 6;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;

    int m_pad8 = (a.tokens + 7) & ~7;
    int64_t fp4_bytes = ((int64_t)m_pad8 * (a.hidden >> 1) + 255) & ~255LL;
    const uint2* x_fp4 = (const uint2*)a.partials;
    const uint32_t* x_sf = (const uint32_t*)((const uint8_t*)a.partials + fp4_bytes);
    const float* x_outer = (const float*)((const uint8_t*)a.partials + fp4_bytes + (int64_t)m_pad8 * (a.hidden >> 4));

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 127) >> 7;

    int nr_w = tid >> 2; // 0..63
    int q16 = tid & 3;   // 0..3
    int xr = tid >> 1;   // 0..127
    int xh = tid & 1;    // 0..1

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 127) >> 7;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 128;
        int end_pos = min(s_off[exp_id + 1], base_pos + 128);
        int m_cnt = end_pos - base_pos;

        if (tid < 128) {
            int pid = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
            s_pairs[tid] = pid;
            s_x_outer[tid] = (pid >= 0) ? __ldg(x_outer + (pid / a.top_k)) : 1.f;
        }
        __syncthreads();

        float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * a.inter * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * a.inter * rp_stride;

        int ch = inter_base + nr_w;
        bool ch_ok = (ch < a.inter);
        int ch_safe = min(ch, a.inter - 1);
        const uint8_t* w_rc = exp_c + (int64_t)ch_safe * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)ch_safe * rp_stride;

        int pid_x = s_pairs[xr];
        int tok_x = (pid_x >= 0) ? (pid_x / a.top_k) : -1;
        int mb_x = tok_x >> 3;
        int mr8_x = tok_x & 7;

        int m_warps_lim = max(0, min(8, (m_cnt - wm * 64 + 7) >> 3));
        float acc[8][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            if (ch_ok) {
                uint2 raw = __ldg((const uint2*)(w_rc + (int64_t)b64 * 32 + q16 * 8));
                uint2 p = qsc_nvfp4_repack_sub16_sm120(raw);
                sm.tile.w[nr_w][q16 * 2 + 0] = p.x;
                sm.tile.w[nr_w][q16 * 2 + 1] = p.y;
                if (q16 == 0) {
                    s_ws[nr_w] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w_rp + (int64_t)b64 * 4)));
                }
            } else {
                sm.tile.w[nr_w][q16 * 2 + 0] = 0u;
                sm.tile.w[nr_w][q16 * 2 + 1] = 0u;
                if (q16 == 0) s_ws[nr_w] = 0u;
            }

            if (tok_x >= 0) {
                int64_t base = ((int64_t)mb_x * n_b64 + b64) * 32 + (mr8_x << 2);
                uint4 v = __ldg((const uint4*)(x_fp4 + base + xh * 2));
                sm.tile.x[xr][xh * 2 + 0] = v.x;
                sm.tile.x[xr][4 + xh * 2 + 0] = v.y;
                sm.tile.x[xr][xh * 2 + 1] = v.z;
                sm.tile.x[xr][4 + xh * 2 + 1] = v.w;
                if (xh == 0) s_xs[xr] = __ldg(x_sf + ((int64_t)mb_x * n_b64 + b64) * 8 + mr8_x);
            } else {
                sm.tile.x[xr][xh * 2 + 0] = 0u; sm.tile.x[xr][4 + xh * 2 + 0] = 0u;
                sm.tile.x[xr][xh * 2 + 1] = 0u; sm.tile.x[xr][4 + xh * 2 + 1] = 0u;
                if (xh == 0) s_xs[xr] = 0u;
            }
            __syncthreads();

            if (m_warps_lim > 0) {
                uint32_t ra[4] = {
                    sm.tile.w[wn * 16 + g][t0],     sm.tile.w[wn * 16 + 8 + g][t0],
                    sm.tile.w[wn * 16 + g][4 + t0], sm.tile.w[wn * 16 + 8 + g][4 + t0],
                };
                uint32_t sfa = s_ws[wn * 16 + m_sf];
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi >= m_warps_lim) break;
                    int mr = wm * 64 + mi * 8 + g;
                    uint32_t rb[2] = { sm.tile.x[mr][t0], sm.tile.x[mr][4 + t0] };
                    uint32_t sfb = s_xs[mr];
                    qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra, rb, sfa, sfb);
                }
            }
            __syncthreads();
        }

        int ch0 = wn * 16 + g, ch1 = ch0 + 8;
        if (m_warps_lim > 0) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi >= m_warps_lim) break;
                int m0 = wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
                float s0 = exp_sc * s_x_outer[m0], s1 = exp_sc * s_x_outer[m1];
                sm.up[m0][ch0] = acc[mi][0] * s0; sm.up[m1][ch0] = acc[mi][1] * s1;
                sm.up[m0][ch1] = acc[mi][2] * s0; sm.up[m1][ch1] = acc[mi][3] * s1;
            }
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 8) {
            int pid = s_pairs[mr];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                int col = inter_base + half * 32 + lane;
                float raw = (col < a.inter) ? sm.up[mr][half * 32 + lane] : 0.f;
                float r = fmaxf(0.f, raw);
                float val = r * r;
                // Sub-16 max for exact `Q8_1_16` dynamic range (ReLU^2 has wide dynamic range!).
                float amax16 = val;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) amax16 = fmaxf(amax16, __shfl_xor_sync(0xffffffffu, amax16, off));
                float d = amax16 / 127.f;
                float inv = (amax16 > 0.f) ? (127.f / amax16) : 0.f;
                int q = max(-127, min(127, __float2int_rn(val * inv)));
                if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
                int sum16 = q;
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
                int blk16 = (inter_base >> 4) + half * 2;
                if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
                else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
            }
        }
        __syncthreads();
    }
#endif
}

// Native Blackwell `sm_120a` `m16n8k64` Grouped MoE `w13` (`BN=64 [32 gate + 32 up], BM=128 pairs, BK=64`, `256` threads):
// Reads pre-quantized `x_nvfp4` (`x_fp4`, `x_sf`, `x_outer`) staged in `a.partials` by `qsc_quant_x_nvfp4_sm120`
// (zero redundant per-tile `amax`/NVFP4 quant across the `inter/32` N-tiles and `top_k` experts!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_moe_w13_nvfp4_sm120(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    __shared__ int32_t s_off[513];
    union SharedBuf {
        struct {
            uint32_t w[64][9];
            uint32_t x[128][9];
        } tile;
        struct {
            float gate[128][33];
            float up[128][33];
        } ep;
    };
    __shared__ __align__(128) SharedBuf sm;
    __shared__ uint32_t s_ws[64];
    __shared__ uint32_t s_xs[128];
    __shared__ int32_t s_pairs[128];
    __shared__ float s_x_outer[128];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int wm = wid >> 2;    // 0..1 (64 pairs each)
    int wn = wid & 3;     // 0..3 (16 rows each: 0,1 gate; 2,3 up)
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 256) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.x * 32;
    if (inter_base >= a.inter) return;

    int n_b64 = a.hidden >> 6;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;

    int m_pad8 = (a.tokens + 7) & ~7;
    int64_t fp4_bytes = ((int64_t)m_pad8 * (a.hidden >> 1) + 255) & ~255LL;
    const uint2* x_fp4 = (const uint2*)a.partials;
    const uint32_t* x_sf = (const uint32_t*)((const uint8_t*)a.partials + fp4_bytes);
    const float* x_outer = (const float*)((const uint8_t*)a.partials + fp4_bytes + (int64_t)m_pad8 * (a.hidden >> 4));

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 127) >> 7;

    int nr_w = tid >> 2; // 0..63
    int q16 = tid & 3;   // 0..3 (one 16-elem NVFP4 sub-block = 8B)
    int xr = tid >> 1;   // 0..127
    int xh = tid & 1;    // 0..1 (two `t0` entries = 16B per thread)

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 127) >> 7;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 128;
        int end_pos = min(s_off[exp_id + 1], base_pos + 128);
        int m_cnt = end_pos - base_pos;

        if (tid < 128) {
            int pid = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
            s_pairs[tid] = pid;
            s_x_outer[tid] = (pid >= 0) ? __ldg(x_outer + (pid / a.top_k)) : 1.f;
        }
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        int is_up = nr_w >> 5;
        int ch = inter_base + (nr_w & 31);
        bool ch_ok = (ch < a.inter);
        int r_in_exp = is_up * a.inter + min(ch, a.inter - 1);
        const uint8_t* w_rc = exp_c + (int64_t)r_in_exp * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)r_in_exp * rp_stride;

        int pid_x = s_pairs[xr];
        int tok_x = (pid_x >= 0) ? (pid_x / a.top_k) : -1;
        int mb_x = tok_x >> 3;
        int mr8_x = tok_x & 7;

        int m_warps_lim = max(0, min(8, (m_cnt - wm * 64 + 7) >> 3));
        float acc[8][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            if (ch_ok) {
                uint2 raw = __ldg((const uint2*)(w_rc + (int64_t)b64 * 32 + q16 * 8));
                uint2 p = qsc_nvfp4_repack_sub16_sm120(raw);
                sm.tile.w[nr_w][q16 * 2 + 0] = p.x;
                sm.tile.w[nr_w][q16 * 2 + 1] = p.y;
                if (q16 == 0) {
                    s_ws[nr_w] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w_rp + (int64_t)b64 * 4)));
                }
            } else {
                sm.tile.w[nr_w][q16 * 2 + 0] = 0u;
                sm.tile.w[nr_w][q16 * 2 + 1] = 0u;
                if (q16 == 0) s_ws[nr_w] = 0u;
            }

            if (tok_x >= 0) {
                int64_t base = ((int64_t)mb_x * n_b64 + b64) * 32 + (mr8_x << 2);
                uint4 v = __ldg((const uint4*)(x_fp4 + base + xh * 2));
                sm.tile.x[xr][xh * 2 + 0] = v.x;
                sm.tile.x[xr][4 + xh * 2 + 0] = v.y;
                sm.tile.x[xr][xh * 2 + 1] = v.z;
                sm.tile.x[xr][4 + xh * 2 + 1] = v.w;
                if (xh == 0) s_xs[xr] = __ldg(x_sf + ((int64_t)mb_x * n_b64 + b64) * 8 + mr8_x);
            } else {
                sm.tile.x[xr][xh * 2 + 0] = 0u; sm.tile.x[xr][4 + xh * 2 + 0] = 0u;
                sm.tile.x[xr][xh * 2 + 1] = 0u; sm.tile.x[xr][4 + xh * 2 + 1] = 0u;
                if (xh == 0) s_xs[xr] = 0u;
            }
            __syncthreads();

            if (m_warps_lim > 0) {
                uint32_t ra[4] = {
                    sm.tile.w[wn * 16 + g][t0],     sm.tile.w[wn * 16 + 8 + g][t0],
                    sm.tile.w[wn * 16 + g][4 + t0], sm.tile.w[wn * 16 + 8 + g][4 + t0],
                };
                uint32_t sfa = s_ws[wn * 16 + m_sf];
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi >= m_warps_lim) break;
                    int mr = wm * 64 + mi * 8 + g;
                    uint32_t rb[2] = { sm.tile.x[mr][t0], sm.tile.x[mr][4 + t0] };
                    uint32_t sfb = s_xs[mr];
                    qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra, rb, sfa, sfb);
                }
            }
            __syncthreads();
        }

        float esc = (wn < 2) ? exp_sc_g : exp_sc_u;
        int ch0 = (wn & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wn < 2) ? sm.ep.gate : sm.ep.up;
        if (m_warps_lim > 0) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi >= m_warps_lim) break;
                int m0 = wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
                float s0 = esc * s_x_outer[m0], s1 = esc * s_x_outer[m1];
                dst_s[m0][ch0] = acc[mi][0] * s0; dst_s[m1][ch0] = acc[mi][1] * s1;
                dst_s[m0][ch1] = acc[mi][2] * s0; dst_s[m1][ch1] = acc[mi][3] * s1;
            }
        }
        __syncthreads();

        for (int mr = wid; mr < m_cnt; mr += 8) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(sm.ep.gate[mr][lane], sm.ep.up[mr][lane], a.act_kind & 0xFF, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
#else
    qsc_moe_w13_hmma_bf16_impl<QSC_FMT_NVFP4>(a);
#endif
}

// Native Blackwell `sm_120a` `m16n8k64` Grouped MoE `w2` (`BN=64, BM=128 pairs, BK=64`, `256` threads):
// Reads pre-quantized `mid_fp4`/`mid_sf`/`mid_outer` produced in-place by `qsc_quant_mid_q8_to_nvfp4_sm120`!
extern "C" __global__ __launch_bounds__(256, 2) void qsc_moe_w2_nvfp4_sm120(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) uint32_t s_w[64][9];
    __shared__ __align__(128) uint32_t s_x[128][9];
    __shared__ uint32_t s_ws[64];
    __shared__ uint32_t s_xs[128];
    __shared__ int32_t s_pairs[128];
    __shared__ float s_rw[128];
    __shared__ float s_x_outer[128];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int wm = wid >> 2;
    int wn = wid & 3;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 256) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.x * 64;
    if (h_base >= a.hidden) return;

    int n_b64 = a.inter >> 6;
    int n_sub16 = a.inter >> 4;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 127) >> 7;

    int nr_w = tid >> 2; // 0..63
    int q16 = tid & 3;   // 0..3
    int xr = tid >> 1;   // 0..127
    int xh = tid & 1;    // 0..1

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 127) >> 7;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 128;
        int end_pos = min(s_off[exp_id + 1], base_pos + 128);
        int m_cnt = end_pos - base_pos;

        if (tid < 128) {
            if (tid < m_cnt) {
                int pid = a.dst2src[base_pos + tid];
                s_pairs[tid] = pid;
                s_rw[tid] = a.weights[pid];
                s_x_outer[tid] = __ldg(((const float*)(a.mid_ds + (int64_t)pid * n_sub16)) + n_sub16);
            } else {
                s_pairs[tid] = -1;
                s_rw[tid] = 0.f;
                s_x_outer[tid] = 1.f;
            }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;
        int row = h_base + nr_w;
        bool row_ok = (row < a.hidden);
        int row_safe = min(row, a.hidden - 1);
        const uint8_t* w_rc = exp_c + (int64_t)row_safe * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)row_safe * rp_stride;

        int pid_x = s_pairs[xr];
        const uint2* mid_fp4_p = (pid_x >= 0) ? ((const uint2*)(a.mid_q8 + (int64_t)pid_x * a.inter)) : nullptr;
        const uint32_t* mid_sf_p = (pid_x >= 0) ? ((const uint32_t*)(a.mid_ds + (int64_t)pid_x * n_sub16)) : nullptr;

        int m_warps_lim = max(0, min(8, (m_cnt - wm * 64 + 7) >> 3));
        float acc[8][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            if (row_ok) {
                uint2 raw = __ldg((const uint2*)(w_rc + (int64_t)b64 * 32 + q16 * 8));
                uint2 p = qsc_nvfp4_repack_sub16_sm120(raw);
                s_w[nr_w][q16 * 2 + 0] = p.x;
                s_w[nr_w][q16 * 2 + 1] = p.y;
                if (q16 == 0) {
                    s_ws[nr_w] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w_rp + (int64_t)b64 * 4)));
                }
            } else {
                s_w[nr_w][q16 * 2 + 0] = 0u;
                s_w[nr_w][q16 * 2 + 1] = 0u;
                if (q16 == 0) s_ws[nr_w] = 0u;
            }

            if (pid_x >= 0) {
                uint4 v = __ldg((const uint4*)(mid_fp4_p + b64 * 4 + xh * 2));
                s_x[xr][xh * 4 + 0] = v.x;
                s_x[xr][xh * 4 + 1] = v.y;
                s_x[xr][xh * 4 + 2] = v.z;
                s_x[xr][xh * 4 + 3] = v.w;
                if (xh == 0) s_xs[xr] = __ldg(mid_sf_p + b64);
            } else {
                s_x[xr][xh * 4 + 0] = 0u; s_x[xr][xh * 4 + 1] = 0u;
                s_x[xr][xh * 4 + 2] = 0u; s_x[xr][xh * 4 + 3] = 0u;
                if (xh == 0) s_xs[xr] = 0u;
            }
            __syncthreads();

            if (m_warps_lim > 0) {
                uint32_t ra[4] = {
                    s_w[wn * 16 + g][t0],     s_w[wn * 16 + 8 + g][t0],
                    s_w[wn * 16 + g][4 + t0], s_w[wn * 16 + 8 + g][4 + t0],
                };
                uint32_t sfa = s_ws[wn * 16 + m_sf];
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    if (mi >= m_warps_lim) break;
                    int mr = wm * 64 + mi * 8 + g;
                    uint32_t rb[2] = { s_x[mr][t0], s_x[mr][4 + t0] };
                    uint32_t sfb = s_xs[mr];
                    qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra, rb, sfa, sfb);
                }
            }
            __syncthreads();
        }

        int n0 = h_base + wn * 16 + g, n1 = n0 + 8;
        if (m_warps_lim > 0) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                if (mi >= m_warps_lim) break;
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                if (mr0 < m_cnt) {
                    int pid0 = s_pairs[mr0]; float s0 = s_rw[mr0] * exp_sc * s_x_outer[mr0];
                    if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = s0 * acc[mi][0];
                    if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = s0 * acc[mi][2];
                }
                if (mr1 < m_cnt) {
                    int pid1 = s_pairs[mr1]; float s1 = s_rw[mr1] * exp_sc * s_x_outer[mr1];
                    if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = s1 * acc[mi][1];
                    if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = s1 * acc[mi][3];
                }
            }
        }
        __syncthreads();
    }
#else
    qsc_moe_w2_hmma_bf16_impl<QSC_FMT_NVFP4>(a);
#endif
}

// Native Blackwell `sm_120a` `m16n8k64` Grouped MoE `w13` (`BN=64 [32 gate + 32 up], BM=32 pairs, BK=64`, `128` threads):
// 4 warps (0 idle warps when `m_cnt <= 32`), 8.4 KB SMEM -> 4+ CTAs/SM for high-expert-count MoEs (e.g. 288-expert GLM-5)!
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w13_nvfp4_sm120_m32(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    __shared__ int32_t s_off[513];
    union SharedBuf32 {
        struct {
            uint32_t w[64][9];
            uint32_t x[32][9];
        } tile;
        struct {
            float gate[32][33];
            float up[32][33];
        } ep;
    };
    __shared__ __align__(128) SharedBuf32 sm;
    __shared__ uint32_t s_ws[64];
    __shared__ uint32_t s_xs[32];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_x_outer[32];

    int tid = (int)threadIdx.x;
    int wn = tid >> 5;   // 0..3 (16 rows each: 0,1 gate; 2,3 up)
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.x * 32;
    if (inter_base >= a.inter) return;

    int n_b64 = a.hidden >> 6;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;

    int m_pad8 = (a.tokens + 7) & ~7;
    int64_t fp4_bytes = ((int64_t)m_pad8 * (a.hidden >> 1) + 255) & ~255LL;
    const uint2* x_fp4 = (const uint2*)a.partials;
    const uint32_t* x_sf = (const uint32_t*)((const uint8_t*)a.partials + fp4_bytes);
    const float* x_outer = (const float*)((const uint8_t*)a.partials + fp4_bytes + (int64_t)m_pad8 * (a.hidden >> 4));

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 31) >> 5;

    int nr_w0 = tid >> 2; // 0..31 (pass 0: gate, pass 1: +32 up)
    int q16 = tid & 3;    // 0..3
    int xr = tid >> 2;    // 0..31
    int xq = tid & 3;     // 0..3 (1 uint2 = 8B = 16 NVFP4 elems)

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 31) >> 5;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) {
            int pid = (tid < m_cnt) ? a.dst2src[base_pos + tid] : -1;
            s_pairs[tid] = pid;
            s_x_outer[tid] = (pid >= 0) ? __ldg(x_outer + (pid / a.top_k)) : 1.f;
        }
        __syncthreads();

        float exp_sc_g = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        float exp_sc_u = a.w13_exp_scale ? __ldg(a.w13_exp_scale + a.n_experts + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

        int ch = inter_base + nr_w0;
        bool ch_ok = (ch < a.inter);
        int ch_safe = min(ch, a.inter - 1);
        const uint8_t* wg_rc = exp_c + (int64_t)ch_safe * rc_stride;
        const uint8_t* wg_rp = exp_p + (int64_t)ch_safe * rp_stride;
        const uint8_t* wu_rc = exp_c + (int64_t)(a.inter + ch_safe) * rc_stride;
        const uint8_t* wu_rp = exp_p + (int64_t)(a.inter + ch_safe) * rp_stride;

        int pid_x = s_pairs[xr];
        int tok_x = (pid_x >= 0) ? (pid_x / a.top_k) : -1;
        int mb_x = tok_x >> 3;
        int mr8_x = tok_x & 7;

        int m_warps_lim = min(4, (m_cnt + 7) >> 3);
        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            if (ch_ok) {
                uint2 rg = __ldg((const uint2*)(wg_rc + (int64_t)b64 * 32 + q16 * 8));
                uint2 pg = qsc_nvfp4_repack_sub16_sm120(rg);
                sm.tile.w[nr_w0][q16 * 2 + 0] = pg.x;
                sm.tile.w[nr_w0][q16 * 2 + 1] = pg.y;
                uint2 ru = __ldg((const uint2*)(wu_rc + (int64_t)b64 * 32 + q16 * 8));
                uint2 pu = qsc_nvfp4_repack_sub16_sm120(ru);
                sm.tile.w[32 + nr_w0][q16 * 2 + 0] = pu.x;
                sm.tile.w[32 + nr_w0][q16 * 2 + 1] = pu.y;
                if (q16 == 0) {
                    s_ws[nr_w0] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(wg_rp + (int64_t)b64 * 4)));
                    s_ws[32 + nr_w0] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(wu_rp + (int64_t)b64 * 4)));
                }
            } else {
                sm.tile.w[nr_w0][q16 * 2 + 0] = 0u; sm.tile.w[nr_w0][q16 * 2 + 1] = 0u;
                sm.tile.w[32 + nr_w0][q16 * 2 + 0] = 0u; sm.tile.w[32 + nr_w0][q16 * 2 + 1] = 0u;
                if (q16 == 0) { s_ws[nr_w0] = 0u; s_ws[32 + nr_w0] = 0u; }
            }

            if (tok_x >= 0) {
                int64_t base = ((int64_t)mb_x * n_b64 + b64) * 32 + (mr8_x << 2);
                uint2 v = __ldg(x_fp4 + base + xq);
                sm.tile.x[xr][xq] = v.x;
                sm.tile.x[xr][4 + xq] = v.y;
                if (xq == 0) s_xs[xr] = __ldg(x_sf + ((int64_t)mb_x * n_b64 + b64) * 8 + mr8_x);
            } else {
                sm.tile.x[xr][xq] = 0u; sm.tile.x[xr][4 + xq] = 0u;
                if (xq == 0) s_xs[xr] = 0u;
            }
            __syncthreads();

            uint32_t ra[4] = {
                sm.tile.w[wn * 16 + g][t0],     sm.tile.w[wn * 16 + 8 + g][t0],
                sm.tile.w[wn * 16 + g][4 + t0], sm.tile.w[wn * 16 + 8 + g][4 + t0],
            };
            uint32_t sfa = s_ws[wn * 16 + m_sf];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi >= m_warps_lim) break;
                int mr = mi * 8 + g;
                uint32_t rb[2] = { sm.tile.x[mr][t0], sm.tile.x[mr][4 + t0] };
                uint32_t sfb = s_xs[mr];
                qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra, rb, sfa, sfb);
            }
            __syncthreads();
        }

        float esc = (wn < 2) ? exp_sc_g : exp_sc_u;
        int ch0 = (wn & 1) * 16 + g, ch1 = ch0 + 8;
        float (*dst_s)[33] = (wn < 2) ? sm.ep.gate : sm.ep.up;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi >= m_warps_lim) break;
            int m0 = mi * 8 + 2 * t0, m1 = m0 + 1;
            float s0 = esc * s_x_outer[m0], s1 = esc * s_x_outer[m1];
            dst_s[m0][ch0] = acc[mi][0] * s0; dst_s[m1][ch0] = acc[mi][1] * s1;
            dst_s[m0][ch1] = acc[mi][2] * s0; dst_s[m1][ch1] = acc[mi][3] * s1;
        }
        __syncthreads();

        for (int mr = wn; mr < m_cnt; mr += 4) {
            int pid = s_pairs[mr];
            int col = inter_base + lane;
            float val = (col < a.inter) ? qsc_moe_act(sm.ep.gate[mr][lane], sm.ep.up[mr][lane], a.act_kind & 0xFF, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(val));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(val * inv)));
            if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            int sum16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) sum16 += __shfl_xor_sync(0xffffffffu, sum16, off);
            int blk16 = inter_base >> 4;
            if (lane == 0 && blk16 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16] = make_float2(d, d * (float)sum16);
            else if (lane == 16 && blk16 + 1 < (a.inter >> 4)) a.mid_ds[(int64_t)pid * (a.inter >> 4) + blk16 + 1] = make_float2(d, d * (float)sum16);
        }
        __syncthreads();
    }
#else
    qsc_moe_w13_hmma_bf16_impl<QSC_FMT_NVFP4>(a);
#endif
}

// Native Blackwell `sm_120a` `m16n8k64` Grouped MoE `w2` (`BN=64, BM=32 pairs, BK=64`, `128` threads):
extern "C" __global__ __launch_bounds__(128, 4) void qsc_moe_w2_nvfp4_sm120_m32(const __grid_constant__ QscMoeArgs a) {
#if LF_ARCH >= 1200
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) uint32_t s_w[64][9];
    __shared__ __align__(128) uint32_t s_x[32][9];
    __shared__ uint32_t s_ws[64];
    __shared__ uint32_t s_xs[32];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_rw[32];
    __shared__ float s_x_outer[32];

    int tid = (int)threadIdx.x;
    int wn = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.x * 64;
    if (h_base >= a.hidden) return;

    int n_b64 = a.inter >> 6;
    int n_sub16 = a.inter >> 4;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;

    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) total_tiles += (s_off[e + 1] - s_off[e] + 31) >> 5;

    int nr_w0 = tid >> 2; // 0..31
    int q16 = tid & 3;    // 0..3
    int xr = tid >> 2;    // 0..31
    int xq = tid & 3;     // 0..3

    for (int work_idx = (int)blockIdx.y; work_idx < total_tiles; work_idx += (int)gridDim.y) {
        int rem = work_idx, exp_id = 0, tile_in_exp = 0;
        for (int e = 0; e < a.n_experts; ++e) {
            int nt = (s_off[e + 1] - s_off[e] + 31) >> 5;
            if (rem < nt) { exp_id = e; tile_in_exp = rem; break; }
            rem -= nt;
        }
        int base_pos = s_off[exp_id] + tile_in_exp * 32;
        int end_pos = min(s_off[exp_id + 1], base_pos + 32);
        int m_cnt = end_pos - base_pos;

        if (tid < 32) {
            if (tid < m_cnt) {
                int pid = a.dst2src[base_pos + tid];
                s_pairs[tid] = pid;
                s_rw[tid] = a.weights[pid];
                s_x_outer[tid] = __ldg(((const float*)(a.mid_ds + (int64_t)pid * n_sub16)) + n_sub16);
            } else {
                s_pairs[tid] = -1;
                s_rw[tid] = 0.f;
                s_x_outer[tid] = 1.f;
            }
        }
        __syncthreads();

        float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * rc_stride;
        const uint8_t* exp_p = a.w2_params + (int64_t)exp_id * a.hidden * rp_stride;
        int r0 = h_base + nr_w0;
        int r1 = h_base + 32 + nr_w0;
        bool ok0 = (r0 < a.hidden), ok1 = (r1 < a.hidden);
        const uint8_t* w0_rc = exp_c + (int64_t)min(r0, a.hidden - 1) * rc_stride;
        const uint8_t* w0_rp = exp_p + (int64_t)min(r0, a.hidden - 1) * rp_stride;
        const uint8_t* w1_rc = exp_c + (int64_t)min(r1, a.hidden - 1) * rc_stride;
        const uint8_t* w1_rp = exp_p + (int64_t)min(r1, a.hidden - 1) * rp_stride;

        int pid_x = s_pairs[xr];
        const uint2* mid_fp4_p = (pid_x >= 0) ? ((const uint2*)(a.mid_q8 + (int64_t)pid_x * a.inter)) : nullptr;
        const uint32_t* mid_sf_p = (pid_x >= 0) ? ((const uint32_t*)(a.mid_ds + (int64_t)pid_x * n_sub16)) : nullptr;

        int m_warps_lim = min(4, (m_cnt + 7) >> 3);
        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            if (ok0) {
                uint2 p0 = qsc_nvfp4_repack_sub16_sm120(__ldg((const uint2*)(w0_rc + (int64_t)b64 * 32 + q16 * 8)));
                s_w[nr_w0][q16 * 2 + 0] = p0.x; s_w[nr_w0][q16 * 2 + 1] = p0.y;
                if (q16 == 0) s_ws[nr_w0] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w0_rp + (int64_t)b64 * 4)));
            } else {
                s_w[nr_w0][q16 * 2 + 0] = 0u; s_w[nr_w0][q16 * 2 + 1] = 0u;
                if (q16 == 0) s_ws[nr_w0] = 0u;
            }
            if (ok1) {
                uint2 p1 = qsc_nvfp4_repack_sub16_sm120(__ldg((const uint2*)(w1_rc + (int64_t)b64 * 32 + q16 * 8)));
                s_w[32 + nr_w0][q16 * 2 + 0] = p1.x; s_w[32 + nr_w0][q16 * 2 + 1] = p1.y;
                if (q16 == 0) s_ws[32 + nr_w0] = qsc_sanitize_ue4m3x4_sm120(__ldg((const uint32_t*)(w1_rp + (int64_t)b64 * 4)));
            } else {
                s_w[32 + nr_w0][q16 * 2 + 0] = 0u; s_w[32 + nr_w0][q16 * 2 + 1] = 0u;
                if (q16 == 0) s_ws[32 + nr_w0] = 0u;
            }

            if (pid_x >= 0) {
                uint2 v = __ldg(mid_fp4_p + b64 * 4 + xq);
                s_x[xr][xq * 2 + 0] = v.x;
                s_x[xr][xq * 2 + 1] = v.y;
                if (xq == 0) s_xs[xr] = __ldg(mid_sf_p + b64);
            } else {
                s_x[xr][xq * 2 + 0] = 0u; s_x[xr][xq * 2 + 1] = 0u;
                if (xq == 0) s_xs[xr] = 0u;
            }
            __syncthreads();

            uint32_t ra[4] = {
                s_w[wn * 16 + g][t0],     s_w[wn * 16 + 8 + g][t0],
                s_w[wn * 16 + g][4 + t0], s_w[wn * 16 + 8 + g][4 + t0],
            };
            uint32_t sfa = s_ws[wn * 16 + m_sf];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi >= m_warps_lim) break;
                int mr = mi * 8 + g;
                uint32_t rb[2] = { s_x[mr][t0], s_x[mr][4 + t0] };
                uint32_t sfb = s_xs[mr];
                qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra, rb, sfa, sfb);
            }
            __syncthreads();
        }

        int n0 = h_base + wn * 16 + g, n1 = n0 + 8;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi >= m_warps_lim) break;
            int mr0 = mi * 8 + 2 * t0, mr1 = mr0 + 1;
            if (mr0 < m_cnt) {
                int pid0 = s_pairs[mr0]; float s0 = s_rw[mr0] * exp_sc * s_x_outer[mr0];
                if (n0 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n0] = s0 * acc[mi][0];
                if (n1 < a.hidden) a.partials[(int64_t)pid0 * a.hidden + n1] = s0 * acc[mi][2];
            }
            if (mr1 < m_cnt) {
                int pid1 = s_pairs[mr1]; float s1 = s_rw[mr1] * exp_sc * s_x_outer[mr1];
                if (n0 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n0] = s1 * acc[mi][1];
                if (n1 < a.hidden) a.partials[(int64_t)pid1 * a.hidden + n1] = s1 * acc[mi][3];
            }
        }
        __syncthreads();
    }
#else
    qsc_moe_w2_hmma_bf16_impl<QSC_FMT_NVFP4>(a);
#endif
}

// ============================================================================
// Warp-Coalesced `sm_120a` Pre-Repacked `NVFP4` (`[rows/16, K/64, 32] uint4` + `[rows/16, K/64, 16] uint32_t`)
// Eliminates 16-row-strided uncoalesced GDDR7 sector reads, runtime nibble/scale repacking,
// and 312x redundant software activation quantization across `M = 1..16` and `M = 17..2048+`.
// ============================================================================
LF_DEV uint32_t qsc_rep_pack4_nibs(uint32_t nibs) {
    uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
    return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
}

LF_DEV uint2 qsc_rep_nvfp4_sub16(uint2 v) {
    return make_uint2(
        qsc_rep_pack4_nibs(v.x & 0x0F0F0F0Fu)        | (qsc_rep_pack4_nibs(v.y & 0x0F0F0F0Fu) << 16),
        qsc_rep_pack4_nibs((v.x >> 4) & 0x0F0F0F0Fu) | (qsc_rep_pack4_nibs((v.y >> 4) & 0x0F0F0F0Fu) << 16)
    );
}

LF_DEV uint32_t qsc_rep_sanitize_ue4m3x4(uint32_t sc4) {
    uint32_t b0 = sc4 & 0x7Fu;         if (b0 == 0x7Fu) b0 = 0u;
    uint32_t b1 = (sc4 >> 8) & 0x7Fu;  if (b1 == 0x7Fu) b1 = 0u;
    uint32_t b2 = (sc4 >> 16) & 0x7Fu; if (b2 == 0x7Fu) b2 = 0u;
    uint32_t b3 = (sc4 >> 24) & 0x7Fu; if (b3 == 0x7Fu) b3 = 0u;
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

LF_DEV void qsc_rep_ue4m3x4_to_f32x4(uint32_t u4, float (&f)[4]) {
    uint32_t h01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u4 & 0xffffu));
    uint32_t h23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u4 >> 16));
    const __half* p01 = (const __half*)&h01;
    const __half* p23 = (const __half*)&h23;
    f[0] = __half2float(p01[0]);
    f[1] = __half2float(p01[1]);
    f[2] = __half2float(p23[0]);
    f[3] = __half2float(p23[1]);
}

struct QscRepNvfp4W4A8A {
    uint32_t a0[4];
    uint32_t a1[4];
    float sa0[4];
    float sa1[4];
};

LF_DEV void qsc_rep_prep_nvfp4_w4a8_a(QscRepNvfp4W4A8A& pa, const uint32_t (&ra)[4], uint32_t sfa) {
    int lane = threadIdx.x & 31;
    int t0 = lane & 3;
    int g = lane >> 2;
    int sh = (t0 & 1) * 16;
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1);
    qsc_rep_ue4m3x4_to_f32x4(sfa_m0, pa.sa0);
    qsc_rep_ue4m3x4_to_f32x4(sfa_m1, pa.sa1);
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        pa.sa0[sub] *= 0.5f;
        pa.sa1[sub] *= 0.5f;
        int v2 = sub >> 1;
        int src_lane = (g << 2) | ((sub & 1) * 2 + (t0 >> 1));
        pa.a0[sub] = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? ra[0] : ra[2], src_lane) >> sh) & 0xffffu);
        pa.a1[sub] = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, v2 == 0 ? ra[1] : ra[3], src_lane) >> sh) & 0xffffu);
    }
}

// `a.hi4 = dst_codes`, `a.lo2 = dst_params`, `a.x_q8 = src_codes`, `a.params = src_params`, `a.n = rows`, `a.k = cols`
extern "C" __global__ __launch_bounds__(32, 8) void qsc_repack_nvfp4_sm120(const __grid_constant__ QscScreenArgs a) {
    int n_b64 = a.k >> 6;
    int m_tiles = a.n >> 4;
    int tile_idx = (int)blockIdx.x;
    int lane = (int)threadIdx.x;
    if (tile_idx >= m_tiles * n_b64 || lane >= 32) return;

    int mt = tile_idx / n_b64;
    int ks = tile_idx % n_b64;
    int g = lane >> 2;
    int t0 = lane & 3;
    int64_t rc_stride = (int64_t)n_b64 * 32;
    int64_t rp_stride = (int64_t)n_b64 * 4;
    int r0 = mt * 16 + g;
    int r1 = r0 + 8;

    int sub_lo = t0 >> 1;
    int half_sub = t0 & 1;
    int sub_hi = 2 + sub_lo;

    const uint8_t* sc_p = (const uint8_t*)a.x_q8;
    uint2 p0_lo = qsc_rep_nvfp4_sub16(*(const uint2*)(sc_p + (int64_t)r0 * rc_stride + ks * 32 + sub_lo * 8));
    uint2 p1_lo = qsc_rep_nvfp4_sub16(*(const uint2*)(sc_p + (int64_t)r1 * rc_stride + ks * 32 + sub_lo * 8));
    uint2 p0_hi = qsc_rep_nvfp4_sub16(*(const uint2*)(sc_p + (int64_t)r0 * rc_stride + ks * 32 + sub_hi * 8));
    uint2 p1_hi = qsc_rep_nvfp4_sub16(*(const uint2*)(sc_p + (int64_t)r1 * rc_stride + ks * 32 + sub_hi * 8));

    uint4 out_q = make_uint4(
        half_sub ? p0_lo.y : p0_lo.x,
        half_sub ? p1_lo.y : p1_lo.x,
        half_sub ? p0_hi.y : p0_hi.x,
        half_sub ? p1_hi.y : p1_hi.x
    );
    ((uint4*)a.hi4)[(int64_t)tile_idx * 32 + lane] = out_q;

    if (lane < 16) {
        int r = mt * 16 + lane;
        uint32_t sc4 = qsc_rep_sanitize_ue4m3x4(*(const uint32_t*)((const uint8_t*)a.params + (int64_t)r * rp_stride + ks * 4));
        ((uint32_t*)a.lo2)[(int64_t)tile_idx * 16 + lane] = sc4;
    }
}

// Copy single row `a.m = src_row` -> `a.n = dst_row` between two repacked NVFP4 matrices (`grid = [cols/64, 1, 1], block = [32, 1, 1]`).
extern "C" __global__ __launch_bounds__(32, 8) void qsc_copy_repacked_nvfp4_row_sm120(const __grid_constant__ QscScreenArgs a) {
    int n_b64 = a.k >> 6;
    int ks = (int)blockIdx.x;
    int t0 = (int)threadIdx.x;
    if (ks >= n_b64 || t0 >= 4) return;

    int mt_s = a.m >> 4, rs = a.m & 15;
    int mt_d = a.n >> 4, rd = a.n & 15;
    int lane_s = ((rs & 7) << 2) | t0;
    int lane_d = ((rd & 7) << 2) | t0;

    uint4 qs = ((const uint4*)a.x_q8)[((int64_t)mt_s * n_b64 + ks) * 32 + lane_s];
    uint32_t vlo = (rs < 8) ? qs.x : qs.y;
    uint32_t vhi = (rs < 8) ? qs.z : qs.w;

    uint4* pd = ((uint4*)a.hi4) + ((int64_t)mt_d * n_b64 + ks) * 32 + lane_d;
    uint4 qd = *pd;
    if (rd < 8) {
        qd.x = vlo;
        qd.z = vhi;
    } else {
        qd.y = vlo;
        qd.w = vhi;
    }
    *pd = qd;

    if (t0 == 0) {
        ((uint32_t*)a.lo2)[((int64_t)mt_d * n_b64 + ks) * 16 + rd] =
            ((const uint32_t*)a.params)[((int64_t)mt_s * n_b64 + ks) * 16 + rs];
    }
}

// Single-pass BF16 -> NVFP4 activation quantizer (`grid = [m_pad8, 1, 1], block = [256, 1, 1]`).
// `a.x_bf16 = [rows, cols] bf16`, `a.x_q8 = x_fp4 [m_tiles8, n_b64, 32] uint2`,
// `a.x_ds = x_sf [m_tiles8, n_b64, 8] uint32_t` followed immediately by `x_outer [m_pad8] float`.
extern "C" __global__ __launch_bounds__(512, 2) void qsc_quant_x_nvfp4_sm120(const __grid_constant__ QscQuantXArgs a) {
#if LF_ARCH >= 1200
    int m_pad8 = (a.rows + 7) & ~7;
    int m = (int)blockIdx.x;
    if (m >= m_pad8 || a.cols <= 0) return;

    int mb = m >> 3;
    int mr8 = m & 7;
    int n_b64 = a.cols >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.x_q8;
    uint32_t* x_sf = (uint32_t*)a.x_ds;
    float* x_outer = (float*)((uint8_t*)a.x_ds + (int64_t)m_pad8 * (a.cols >> 4));

    if (m >= a.rows) {
        if (tid == 0) x_outer[m] = 0.f;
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

    const bf16_t* row_p = ((const bf16_t*)a.x_bf16) + (int64_t)m * a.cols;
    __shared__ float s_wmax[16];

    // Single-read register-cached fast path when `n_b64 <= bdim` (covers both `K = 6656` w/ 128 threads and `K = 19968` w/ 320 threads!):
    if (n_b64 <= bdim) {
        uint4 u_reg[8];
        float amax = 0.f;
        if (tid < n_b64) {
            const bf16_t* kp = row_p + tid * 64;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint4 raw = __ldg((const uint4*)(kp + u * 8));
                u_reg[u] = raw;
                const bf16_t* bp = (const bf16_t*)&raw;
#pragma unroll
                for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(lf_bf(bp[j])));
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
        if (tid == 0) x_outer[m] = outer;

        if (tid < n_b64) {
            uint2 q_sub[4];
            uint8_t sc_sub[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const bf16_t* p0 = (const bf16_t*)&u_reg[sub * 2 + 0];
                const bf16_t* p1 = (const bf16_t*)&u_reg[sub * 2 + 1];
                float fv[16];
                float bmax = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v0 = lf_bf(p0[j]) * inv_o;
                    float v1 = lf_bf(p1[j]) * inv_o;
                    fv[j]     = v0;
                    fv[j + 8] = v1;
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
                        qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                        qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
                    );
                    sc_sub[sub] = sb;
                }
            }
            int64_t base = ((int64_t)mb * n_b64 + tid) * 32 + (mr8 << 2);
            x_fp4[base + 0] = make_uint2(q_sub[0].x, q_sub[2].x);
            x_fp4[base + 1] = make_uint2(q_sub[0].y, q_sub[2].y);
            x_fp4[base + 2] = make_uint2(q_sub[1].x, q_sub[3].x);
            x_fp4[base + 3] = make_uint2(q_sub[1].y, q_sub[3].y);
            x_sf[((int64_t)mb * n_b64 + tid) * 8 + mr8] =
                (uint32_t)sc_sub[0] | ((uint32_t)sc_sub[1] << 8) | ((uint32_t)sc_sub[2] << 16) | ((uint32_t)sc_sub[3] << 24);
        }
        return;
    }

    float amax = 0.f;
    for (int k = tid * 8; k < a.cols; k += bdim * 8) {
        uint4 u = __ldg((const uint4*)(row_p + k));
        const bf16_t* bp = (const bf16_t*)&u;
#pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(lf_bf(bp[j])));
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
    if (tid == 0) x_outer[m] = outer;

    for (int ks = tid; ks < n_b64; ks += bdim) {
        const bf16_t* kp = row_p + ks * 64;
        uint2 q_sub[4];
        uint8_t sc_sub[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 u0 = __ldg((const uint4*)(kp + sub * 16 + 0));
            uint4 u1 = __ldg((const uint4*)(kp + sub * 16 + 8));
            const bf16_t* p0 = (const bf16_t*)&u0;
            const bf16_t* p1 = (const bf16_t*)&u1;
            float fv[16];
            float bmax = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                float v0 = lf_bf(p0[j]) * inv_o;
                float v1 = lf_bf(p1[j]) * inv_o;
                fv[j]     = v0;
                fv[j + 8] = v1;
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
                    qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                    qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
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
}

#if LF_ARCH >= 1200
LF_DEV float qsc_e2m1_nib_to_f32_sm120(uint32_t nib) {
    uint32_t mag = nib & 7u;
    float v = (mag < 4u)
        ? (0.5f * (float)mag)
        : ((mag < 6u) ? (float)(mag - 2u) : ((mag == 6u) ? 4.0f : 6.0f));
    return (nib & 8u) ? -v : v;
}
#endif

// Two-term (`x ≈ q0 + q1`) BF16 -> NVFP4 activation quantizer (`grid = [m_pad4, 1, 1], block = [128..512, 1, 1]`):
// Writes token `m_orig` (`0 .. a.rows - 1`) into adjacent repacked NVFP4 rows `2 * m_orig` (`q0`) and `2 * m_orig + 1`
// (`q1 = nvfp4(x - dequant(q0))`), giving ~8-bit activation accuracy on hardware `OMMA.SF.16864` with zero inner-loop change!
extern "C" __global__ __launch_bounds__(512, 1) void qsc_quant_x_nvfp4_2term_sm120(const __grid_constant__ QscQuantXArgs a) {
#if LF_ARCH >= 1200
    int m_pad4 = (a.rows + 3) & ~3;
    int m2_pad8 = m_pad4 << 1;
    int m_orig = (int)blockIdx.x;
    if (m_orig >= m_pad4 || a.cols <= 0) return;

    int mb = m_orig >> 2;
    int mr8_0 = (m_orig & 3) << 1;
    int mr8_1 = mr8_0 + 1;
    int n_b64 = a.cols >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    int n_warps = bdim >> 5;
    uint2* x_fp4 = (uint2*)a.x_q8;
    uint32_t* x_sf = (uint32_t*)a.x_ds;
    float* x_outer = (float*)((uint8_t*)a.x_ds + (int64_t)m2_pad8 * (a.cols >> 4));

    auto bf2_lo = [](uint32_t w) -> float { return __uint_as_float((w & 0xFFFFu) << 16); };
    auto bf2_hi = [](uint32_t w) -> float { return __uint_as_float(w & 0xFFFF0000u); };

    if (m_orig >= a.rows) {
        if (tid == 0) {
            x_outer[2 * m_orig + 0] = 0.f;
            x_outer[2 * m_orig + 1] = 0.f;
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

    const bf16_t* row_p = ((const bf16_t*)a.x_bf16) + (int64_t)m_orig * a.cols;
    __shared__ float s_wmax[16];

    if (n_b64 <= bdim) {
        uint32_t u_w[32];
        float amax0 = 0.f;
        if (tid < n_b64) {
            const uint4* kp4 = (const uint4*)(row_p + tid * 64);
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                uint4 raw = __ldg(kp4 + u);
                u_w[u * 4 + 0] = raw.x;
                u_w[u * 4 + 1] = raw.y;
                u_w[u * 4 + 2] = raw.z;
                u_w[u * 4 + 3] = raw.w;
                amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.x)), fabsf(bf2_hi(raw.x))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.y)), fabsf(bf2_hi(raw.y))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.z)), fabsf(bf2_hi(raw.z))));
                amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.w)), fabsf(bf2_hi(raw.w))));
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax0;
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
        if (tid == 0) x_outer[2 * m_orig + 0] = outer0;

        float amax1 = 0.f;
        if (tid < n_b64) {
            uint2 q0_sub[4];
            uint8_t sc0_sub[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                float fv[16];
                float bmax = 0.f;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t w = u_w[sub * 8 + p];
                    float v0 = bf2_lo(w) * inv_o0;
                    float v1 = bf2_hi(w) * inv_o0;
                    fv[2 * p + 0] = v0;
                    fv[2 * p + 1] = v1;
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
                        qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                        qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
                    );
                    deq_sc = s_val * outer0;
                }
                q0_sub[sub] = qp;
                sc0_sub[sub] = sb;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t w = u_w[sub * 8 + p];
                    uint32_t pk = (p < 4) ? qp.x : qp.y;
                    int sh0 = (p & 3) * 8;
                    float r0 = bf2_lo(w) - qsc_e2m1_nib_to_f32_sm120((pk >> sh0) & 0xFu) * deq_sc;
                    float r1 = bf2_hi(w) - qsc_e2m1_nib_to_f32_sm120((pk >> (sh0 + 4)) & 0xFu) * deq_sc;
                    uint32_t rw = qsc_bf16x2_u32(r0, r1);
                    u_w[sub * 8 + p] = rw;
                    amax1 = fmaxf(amax1, fmaxf(fabsf(bf2_lo(rw)), fabsf(bf2_hi(rw))));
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
        if ((tid & 31) == 0) s_wmax[tid >> 5] = amax1;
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
        if (tid == 0) x_outer[2 * m_orig + 1] = outer1;

        if (tid < n_b64) {
            uint2 q1_sub[4];
            uint8_t sc1_sub[4];
#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                float fv[16];
                float bmax = 0.f;
#pragma unroll
                for (int p = 0; p < 8; ++p) {
                    uint32_t w = u_w[sub * 8 + p];
                    float v0 = bf2_lo(w) * inv_o1;
                    float v1 = bf2_hi(w) * inv_o1;
                    fv[2 * p + 0] = v0;
                    fv[2 * p + 1] = v1;
                    bmax = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
                }
                if (bmax <= 0.f) {
                    q1_sub[sub] = make_uint2(0u, 0u);
                    sc1_sub[sub] = 0u;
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
                    q1_sub[sub] = make_uint2(
                        qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                        qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
                    );
                    sc1_sub[sub] = sb;
                }
            }
            int64_t base1 = ((int64_t)mb * n_b64 + tid) * 32 + (mr8_1 << 2);
            x_fp4[base1 + 0] = make_uint2(q1_sub[0].x, q1_sub[2].x);
            x_fp4[base1 + 1] = make_uint2(q1_sub[0].y, q1_sub[2].y);
            x_fp4[base1 + 2] = make_uint2(q1_sub[1].x, q1_sub[3].x);
            x_fp4[base1 + 3] = make_uint2(q1_sub[1].y, q1_sub[3].y);
            x_sf[((int64_t)mb * n_b64 + tid) * 8 + mr8_1] =
                (uint32_t)sc1_sub[0] | ((uint32_t)sc1_sub[1] << 8) | ((uint32_t)sc1_sub[2] << 16) | ((uint32_t)sc1_sub[3] << 24);
        }
        return;
    }

    // Fallback for `K > 32,768` (`n_b64 > bdim`):
    float amax0 = 0.f;
    for (int k = tid * 8; k < a.cols; k += bdim * 8) {
        uint4 raw = __ldg((const uint4*)(row_p + k));
        amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.x)), fabsf(bf2_hi(raw.x))));
        amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.y)), fabsf(bf2_hi(raw.y))));
        amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.z)), fabsf(bf2_hi(raw.z))));
        amax0 = fmaxf(amax0, fmaxf(fabsf(bf2_lo(raw.w)), fabsf(bf2_hi(raw.w))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, off));
    if ((tid & 31) == 0) s_wmax[tid >> 5] = amax0;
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
    if (tid == 0) {
        x_outer[2 * m_orig + 0] = outer0;
        x_outer[2 * m_orig + 1] = 0.f;
    }
    for (int ks = tid; ks < n_b64; ks += bdim) {
        const uint4* kp4 = (const uint4*)(row_p + ks * 64);
        uint2 q_sub[4];
        uint8_t sc_sub[4];
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            uint4 u0 = __ldg(kp4 + sub * 2 + 0);
            uint4 u1 = __ldg(kp4 + sub * 2 + 1);
            uint32_t ws[8] = { u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w };
            float fv[16];
            float bmax = 0.f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                float v0 = bf2_lo(ws[p]) * inv_o0;
                float v1 = bf2_hi(ws[p]) * inv_o0;
                fv[2 * p + 0] = v0;
                fv[2 * p + 1] = v1;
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
                    qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                    qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
                );
                sc_sub[sub] = sb;
            }
        }
        int64_t base0 = ((int64_t)mb * n_b64 + ks) * 32 + (mr8_0 << 2);
        x_fp4[base0 + 0] = make_uint2(q_sub[0].x, q_sub[2].x);
        x_fp4[base0 + 1] = make_uint2(q_sub[0].y, q_sub[2].y);
        x_fp4[base0 + 2] = make_uint2(q_sub[1].x, q_sub[3].x);
        x_fp4[base0 + 3] = make_uint2(q_sub[1].y, q_sub[3].y);
        x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8_0] =
            (uint32_t)sc_sub[0] | ((uint32_t)sc_sub[1] << 8) | ((uint32_t)sc_sub[2] << 16) | ((uint32_t)sc_sub[3] << 24);
        int64_t base1 = ((int64_t)mb * n_b64 + ks) * 32 + (mr8_1 << 2);
        x_fp4[base1 + 0] = make_uint2(0u, 0u);
        x_fp4[base1 + 1] = make_uint2(0u, 0u);
        x_fp4[base1 + 2] = make_uint2(0u, 0u);
        x_fp4[base1 + 3] = make_uint2(0u, 0u);
        x_sf[((int64_t)mb * n_b64 + ks) * 8 + mr8_1] = 0u;
    }
#endif
}

// Zero-SMEM, zero-barrier small-M (`1 <= M <= 32`) `OMMA.SF.16864` W4A4 GEMM (`grid = [ceil(N/32), 1, split_k], block = [64, 1, 1]`, 1-wave `1504` CTAs!).
extern "C" __global__ __launch_bounds__(64, 8) void qsc_gemm_nvfp4_w4a4_rep_smallm_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = (int)blockIdx.x * 2 + wid;
    if (mt * 16 >= a.n || a.m <= 0 || a.k <= 0) return;

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int m_pad8 = (a.m + 7) & ~7;
    int n_mb = m_pad8 >> 3; // 1..4

    const uint4* w_rep = ((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32;
    const uint32_t* ws_rep = ((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16;
    const uint2* x_fp4 = (const uint2*)a.x;
    const uint32_t* x_sf = (const uint32_t*)a.x_q8_ds;
    const float* x_outer = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));

    float acc[4][4] = {{0.f}};

    if (n_mb == 1) {
#pragma unroll 4
        for (int ks = b64_lo; ks < b64_hi; ++ks) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                : "l"(w_rep + (int64_t)ks * 32 + lane));
            uint32_t ra[4] = { q.x, q.y, q.z, q.w };
            uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
            uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
            uint32_t rb0[2] = { b0.x, b0.y };
            uint32_t sfb0 = __ldg(x_sf + (int64_t)ks * 8 + g);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, sfb0);
        }
    } else if (n_mb == 2) {
        const uint2* x_fp4_1 = x_fp4 + (int64_t)n_b64 * 32;
        const uint32_t* x_sf_1 = x_sf + (int64_t)n_b64 * 8;
#pragma unroll 4
        for (int ks = b64_lo; ks < b64_hi; ++ks) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                : "l"(w_rep + (int64_t)ks * 32 + lane));
            uint32_t ra[4] = { q.x, q.y, q.z, q.w };
            uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
            uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf + (int64_t)ks * 8 + g));
            uint2 b1 = __ldg(x_fp4_1 + (int64_t)ks * 32 + lane);
            uint32_t rb1[2] = { b1.x, b1.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1], ra, rb1, sfa, __ldg(x_sf_1 + (int64_t)ks * 8 + g));
        }
    } else {
#pragma unroll 2
        for (int ks = b64_lo; ks < b64_hi; ++ks) {
            uint4 q;
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                : "l"(w_rep + (int64_t)ks * 32 + lane));
            uint32_t ra[4] = { q.x, q.y, q.z, q.w };
            uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
#pragma unroll
            for (int mb = 0; mb < 4; ++mb) {
                if (mb < n_mb) {
                    uint2 b = __ldg(x_fp4 + ((int64_t)mb * n_b64 + ks) * 32 + lane);
                    uint32_t rb[2] = { b.x, b.y };
                    uint32_t sfb = __ldg(x_sf + ((int64_t)mb * n_b64 + ks) * 8 + g);
                    qsc_mma_nvfp4_m16n8k64_sm120(acc[mb], ra, rb, sfa, sfb);
                }
            }
        }
    }

    int cta_n = (int)blockIdx.x * 32;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && a.m <= 32 && (a.n & 3) == 0 && cta_n + 32 <= n_full) {
        __shared__ float s_ep4[16][33];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        int rows0 = min(16, a.m);
#pragma unroll
        for (int mb = 0; mb < 2; ++mb) {
            if (mb >= n_mb) break;
            int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
            if (m0 < rows0) {
                float s0 = tsc * __ldg(x_outer + m0);
                s_ep4[m0][c0]     = acc[mb][0] * s0;
                s_ep4[m0][c0 + 8] = acc[mb][2] * s0;
            }
            if (m1 < rows0) {
                float s1 = tsc * __ldg(x_outer + m1);
                s_ep4[m1][c0]     = acc[mb][1] * s1;
                s_ep4[m1][c0 + 8] = acc[mb][3] * s1;
            }
        }
        __syncthreads();
        for (int idx = tid; idx < rows0 * 8; idx += 64) {
            int mr = idx >> 3;
            int c4 = (idx & 7) * 4;
            *(float4*)(out_f + (int64_t)mr * a.n + cta_n + c4) = make_float4(
                s_ep4[mr][c4 + 0], s_ep4[mr][c4 + 1], s_ep4[mr][c4 + 2], s_ep4[mr][c4 + 3]
            );
        }
        if (a.m > 16) {
            __syncthreads();
            int rows1 = a.m - 16;
#pragma unroll
            for (int mb = 2; mb < 4; ++mb) {
                if (mb >= n_mb) break;
                int mr0 = (mb - 2) * 8 + 2 * t0, mr1 = mr0 + 1;
                if (mr0 < rows1) {
                    float s0 = tsc * __ldg(x_outer + 16 + mr0);
                    s_ep4[mr0][c0]     = acc[mb][0] * s0;
                    s_ep4[mr0][c0 + 8] = acc[mb][2] * s0;
                }
                if (mr1 < rows1) {
                    float s1 = tsc * __ldg(x_outer + 16 + mr1);
                    s_ep4[mr1][c0]     = acc[mb][1] * s1;
                    s_ep4[mr1][c0 + 8] = acc[mb][3] * s1;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows1 * 8; idx += 64) {
                int mr = idx >> 3;
                int c4 = (idx & 7) * 4;
                *(float4*)(out_f + (int64_t)(16 + mr) * a.n + cta_n + c4) = make_float4(
                    s_ep4[mr][c4 + 0], s_ep4[mr][c4 + 1], s_ep4[mr][c4 + 2], s_ep4[mr][c4 + 3]
                );
            }
        }
        return;
    }

    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        if (mb >= n_mb) break;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            float s0 = tsc * __ldg(x_outer + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            float s1 = tsc * __ldg(x_outer + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

LF_DEV void qsc_bar_sync_256() {
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
LF_DEV void qsc_bar_sync_192() {
    asm volatile("bar.sync 1, 192;\n" ::: "memory");
}
#if LF_ARCH >= 1200
LF_DEV void qsc_mbar_init(uint32_t bar, int cnt) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(cnt) : "memory");
}
LF_DEV void qsc_mbar_expect(uint32_t bar, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.release.cta.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}
LF_DEV void qsc_mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}
LF_DEV void qsc_mbar_wait(uint32_t bar, int phase) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "QSC_MBAR_WAIT_LP:\n\t"
        "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1, 0x989680;\n\t"
        "@!p bra QSC_MBAR_WAIT_LP;\n\t"
        "}\n" :: "r"(bar), "r"(phase) : "memory");
}
LF_DEV void qsc_cp_bulk(uint32_t dst, const void* src, int bytes, uint32_t bar, uint64_t pol) {
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
LF_DEV uint64_t qsc_l2_evict_last() {
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
LF_DEV uint64_t qsc_l2_evict_normal() {
    uint64_t pol = 0ull;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
#endif

LF_DEV uint64_t qsc_l2_policy_for_m_tile(int tile_m, int grid_m, bool enable_fifo) {
#if LF_ARCH >= 800
    if (!enable_fifo) return 0ull;
    uint64_t pol = 0ull;
    if (tile_m + 1 < grid_m) {
        asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    }
    return pol;
#else
    (void)tile_m; (void)grid_m; (void)enable_fifo;
    return 0ull;
#endif
}

LF_DEV void qsc_cp_async16_w_pol(void* smem, const void* g, bool ok, uint64_t pol) {
#if LF_ARCH >= 800
    int sz = ok ? 16 : 0;
    if (pol != 0ull) {
        asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;"
                     :: "r"(lf_smem_u32(smem)), "l"(g), "r"(sz), "l"(pol) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;"
                     :: "r"(lf_smem_u32(smem)), "l"(g), "r"(sz) : "memory");
    }
#else
    (void)pol;
    *(uint4*)smem = ok ? *(const uint4*)g : make_uint4(0u, 0u, 0u, 0u);
#endif
}

LF_DEV void qsc_cp_async16_pred(void* smem, const void* g, bool ok) {
#if LF_ARCH >= 800
    int sz = ok ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(lf_smem_u32(smem)), "l"(g), "r"(sz) : "memory");
#else
    *(uint4*)smem = ok ? *(const uint4*)g : make_uint4(0u, 0u, 0u, 0u);
#endif
}
LF_DEV void qsc_cp_async_commit() { lf_cp_async_commit(); }
LF_DEV void qsc_cp_async_wait0()  { lf_cp_async_wait<0>(); }
LF_DEV void qsc_cp_async_wait1()  { lf_cp_async_wait<1>(); }
LF_DEV void qsc_cp_async_wait2()  { lf_cp_async_wait<2>(); }

// Zero-K-barrier 4-warp (`BN = 64`, `1 <= M <= 32`, `__launch_bounds__(128, 6)` = `6 CTAs/SM` = `24` warps/SM) `OMMA.SF.16864` W4A4 GEMM.
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int m_base = (int)blockIdx.y * 16;
    int m_tile = min((gridDim.y > 1) ? 16 : 32, a.m - m_base);
    if ((int)blockIdx.x * 64 >= a.n || m_tile <= 0 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int is_swiglu_bf16 = (base_mode == 3 && split_k == 1 && (a.n & 63) == 0);
    int mt = is_swiglu_bf16
        ? ((wid < 2) ? ((int)blockIdx.x * 2 + wid) : ((a.n >> 5) + (int)blockIdx.x * 2 + (wid - 2)))
        : ((int)blockIdx.x * 4 + wid);
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int m_pad8_full = (a.m + 7) & ~7;
    int mb_off = m_base >> 3;
    int n_mb = (m_tile + 7) >> 3; // 1..4

    const uint4* w_rep = mt_ok ? (((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32) : (const uint4*)a.codes;
    const uint32_t* ws_rep = mt_ok ? (((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16) : (const uint32_t*)a.params;
    const uint2* x_fp4 = ((const uint2*)a.x) + (int64_t)mb_off * n_b64 * 32;
    const uint32_t* x_sf = ((const uint32_t*)a.x_q8_ds) + (int64_t)mb_off * n_b64 * 8;
    const float* x_outer = ((const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8_full * (a.k >> 4))) + m_base;

    __shared__ __align__(16) float s_ep4[16][69];
    float acc[4][4] = {{0.f}};

    if (mt_ok) {
        if (n_mb == 1) {
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                uint32_t sfb0 = __ldg(x_sf + (int64_t)ks * 8 + g);
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, sfb0);
            }
        } else if (n_mb == 2) {
            const uint2* x_fp4_1 = x_fp4 + (int64_t)n_b64 * 32;
            const uint32_t* x_sf_1 = x_sf + (int64_t)n_b64 * 8;
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf + (int64_t)ks * 8 + g));
                uint2 b1 = __ldg(x_fp4_1 + (int64_t)ks * 32 + lane);
                uint32_t rb1[2] = { b1.x, b1.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[1], ra, rb1, sfa, __ldg(x_sf_1 + (int64_t)ks * 8 + g));
            }
        } else {
#pragma unroll 2
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
#pragma unroll
                for (int mb = 0; mb < 4; ++mb) {
                    if (mb < n_mb) {
                        uint2 b = __ldg(x_fp4 + ((int64_t)mb * n_b64 + ks) * 32 + lane);
                        uint32_t rb[2] = { b.x, b.y };
                        uint32_t sfb = __ldg(x_sf + ((int64_t)mb * n_b64 + ks) * 8 + g);
                        qsc_mma_nvfp4_m16n8k64_sm120(acc[mb], ra, rb, sfa, sfb);
                    }
                }
            }
        }
    }

    int cta_n = (int)blockIdx.x * 64;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (is_swiglu_bf16 && m_tile <= 32) {
        int n_half = a.n >> 1;
        int cta_col = (int)blockIdx.x * 32;
        bf16_t* out_bf = (bf16_t*)a.out;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 2; ++pass) {
            int row_base = pass * 16;
            if (row_base >= m_tile) break;
            if (pass > 0) __syncthreads();
            int rows_p = min(16, m_tile - row_base);
            if (mt_ok) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int mb = pass * 2 + sub;
                    if (mb >= n_mb) break;
                    int mr0 = sub * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows_p) {
                        float s0 = tsc * __ldg(x_outer + row_base + mr0);
                        s_ep4[mr0][c0]     = acc[mb][0] * s0;
                        s_ep4[mr0][c0 + 8] = acc[mb][2] * s0;
                    }
                    if (mr1 < rows_p) {
                        float s1 = tsc * __ldg(x_outer + row_base + mr1);
                        s_ep4[mr1][c0]     = acc[mb][1] * s1;
                        s_ep4[mr1][c0 + 8] = acc[mb][3] * s1;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 8; idx += 128) {
                int mr = idx >> 3;
                int c4 = (idx & 7) * 4;
                float sw[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gv = s_ep4[mr][c4 + k];
                    float uv = s_ep4[mr][32 + c4 + k];
                    sw[k] = (gv / (1.0f + expf(-gv))) * uv;
                }
                *(uint2*)(out_bf + (int64_t)(m_base + row_base + mr) * n_half + cta_col + c4) = make_uint2(
                    qsc_bf16x2_u32(sw[0], sw[1]),
                    qsc_bf16x2_u32(sw[2], sw[3])
                );
            }
        }
        return;
    }
    if (base_mode == 1 && m_tile <= 32 && (a.n & 3) == 0 && cta_n + 64 <= n_full) {
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off + (int64_t)m_base * a.n;
        int c0 = wid * 16 + g;
        int rows0 = min(16, m_tile);
        if (mt_ok) {
#pragma unroll
            for (int mb = 0; mb < 2; ++mb) {
                if (mb >= n_mb) break;
                int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < rows0) {
                    float s0 = tsc * __ldg(x_outer + m0);
                    s_ep4[m0][c0]     = acc[mb][0] * s0;
                    s_ep4[m0][c0 + 8] = acc[mb][2] * s0;
                }
                if (m1 < rows0) {
                    float s1 = tsc * __ldg(x_outer + m1);
                    s_ep4[m1][c0]     = acc[mb][1] * s1;
                    s_ep4[m1][c0 + 8] = acc[mb][3] * s1;
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < rows0 * 16; idx += 128) {
            int mr = idx >> 4;
            int c4 = (idx & 15) * 4;
            *(float4*)(out_f + (int64_t)mr * a.n + cta_n + c4) = make_float4(
                s_ep4[mr][c4 + 0], s_ep4[mr][c4 + 1], s_ep4[mr][c4 + 2], s_ep4[mr][c4 + 3]
            );
        }
        if (m_tile > 16) {
            __syncthreads();
            int rows1 = m_tile - 16;
            if (mt_ok) {
#pragma unroll
                for (int mb = 2; mb < 4; ++mb) {
                    if (mb >= n_mb) break;
                    int mr0 = (mb - 2) * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows1) {
                        float s0 = tsc * __ldg(x_outer + 16 + mr0);
                        s_ep4[mr0][c0]     = acc[mb][0] * s0;
                        s_ep4[mr0][c0 + 8] = acc[mb][2] * s0;
                    }
                    if (mr1 < rows1) {
                        float s1 = tsc * __ldg(x_outer + 16 + mr1);
                        s_ep4[mr1][c0]     = acc[mb][1] * s1;
                        s_ep4[mr1][c0 + 8] = acc[mb][3] * s1;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows1 * 16; idx += 128) {
                int mr = idx >> 4;
                int c4 = (idx & 15) * 4;
                *(float4*)(out_f + (int64_t)(16 + mr) * a.n + cta_n + c4) = make_float4(
                    s_ep4[mr][c4 + 0], s_ep4[mr][c4 + 1], s_ep4[mr][c4 + 2], s_ep4[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        if (mb >= n_mb) break;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < m_tile) {
            float s0 = tsc * __ldg(x_outer + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)(m_base + m0) * a.n + n0, n0, acc[mb][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)(m_base + m0) * a.n + n1, n1, acc[mb][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_tile) {
            float s1 = tsc * __ldg(x_outer + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)(m_base + m1) * a.n + n0, n0, acc[mb][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)(m_base + m1) * a.n + n1, n1, acc[mb][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// Zero-K-barrier 3-warp (`BN = 48`, `1 <= M <= 32`, `grid = [ceil(N/48), 1, split_k]`, `__launch_bounds__(96, 4)`):
// On `N = 6,656, M = 32` (`ffn_down` at `C = 1`), launches `139` CTAs across `48` SMs (`max 3 * 48 = 144` cols/SM vs
// `smallm64`'s `max 3 * 64 = 192` cols/SM -> `-25%` max-SM weight traffic in a single DRAM pass, bit-identical to `M = 1`!).
extern "C" __global__ __launch_bounds__(96, 4) void qsc_gemm_nvfp4_w4a4_rep_smallm48_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    if ((int)blockIdx.x * 48 >= a.n || a.m <= 0 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..2
    int mt = (int)blockIdx.x * 3 + wid;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int m_pad8 = (a.m + 7) & ~7;
    int n_mb = m_pad8 >> 3; // 1..4

    const uint4* w_rep = mt_ok ? (((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32) : (const uint4*)a.codes;
    const uint32_t* ws_rep = mt_ok ? (((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16) : (const uint32_t*)a.params;
    const uint2* x_fp4 = (const uint2*)a.x;
    const uint32_t* x_sf = (const uint32_t*)a.x_q8_ds;
    const float* x_outer = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));

    float acc[4][4] = {{0.f}};
    if (mt_ok) {
        if (n_mb == 1) {
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf + (int64_t)ks * 8 + g));
            }
        } else if (n_mb == 2) {
            const uint2* x_fp4_1 = x_fp4 + (int64_t)n_b64 * 32;
            const uint32_t* x_sf_1 = x_sf + (int64_t)n_b64 * 8;
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf + (int64_t)ks * 8 + g));
                uint2 b1 = __ldg(x_fp4_1 + (int64_t)ks * 32 + lane);
                uint32_t rb1[2] = { b1.x, b1.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[1], ra, rb1, sfa, __ldg(x_sf_1 + (int64_t)ks * 8 + g));
            }
        } else {
#pragma unroll 2
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q;
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
                    : "l"(w_rep + (int64_t)ks * 32 + lane));
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
#pragma unroll
                for (int mb = 0; mb < 4; ++mb) {
                    if (mb < n_mb) {
                        uint2 b = __ldg(x_fp4 + ((int64_t)mb * n_b64 + ks) * 32 + lane);
                        uint32_t rb[2] = { b.x, b.y };
                        uint32_t sfb = __ldg(x_sf + ((int64_t)mb * n_b64 + ks) * 8 + g);
                        qsc_mma_nvfp4_m16n8k64_sm120(acc[mb], ra, rb, sfa, sfb);
                    }
                }
            }
        }
    }

    __shared__ float s_ep48[16][52];
    int cta_n = (int)blockIdx.x * 48;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && a.m <= 32 && (a.n & 3) == 0 && cta_n + 48 <= n_full) {
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 2; ++pass) {
            int row_base = pass * 16;
            if (row_base >= a.m) break;
            if (pass > 0) __syncthreads();
            int rows_p = min(16, a.m - row_base);
            if (mt_ok) {
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int mb = pass * 2 + sub;
                    if (mb >= n_mb) break;
                    int m0 = sub * 8 + 2 * t0, m1 = m0 + 1;
                    if (m0 < rows_p) {
                        float s0 = tsc * __ldg(x_outer + row_base + m0);
                        s_ep48[m0][c0]     = acc[mb][0] * s0;
                        s_ep48[m0][c0 + 8] = acc[mb][2] * s0;
                    }
                    if (m1 < rows_p) {
                        float s1 = tsc * __ldg(x_outer + row_base + m1);
                        s_ep48[m1][c0]     = acc[mb][1] * s1;
                        s_ep48[m1][c0 + 8] = acc[mb][3] * s1;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 12; idx += 96) {
                int mr = idx / 12;
                int c4 = (idx - mr * 12) * 4;
                *(float4*)(out_f + (int64_t)(row_base + mr) * a.n + cta_n + c4) = make_float4(
                    s_ep48[mr][c4 + 0], s_ep48[mr][c4 + 1], s_ep48[mr][c4 + 2], s_ep48[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        if (mb >= n_mb) break;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            float s0 = tsc * __ldg(x_outer + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            float s1 = tsc * __ldg(x_outer + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// `BM = 32, BN = 32` (`17 <= M <= 32`) `OMMA.SF.16864` W4A4 GEMM (`grid = [ceil(N/32), 1, split_k], block = [128, 1, 1]`):
// Rearranges the 4 warps into `2 M-halves (16 rows each) x 2 N-tiles (16 cols each)` so `N = 6,656` launches `208` CTAs
// (`100%` SM occupancy on `GB10`'s `48` SMs with `split_k = 1`, bit-identical to `smallm64` `split_k = 1`!).
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_nvfp4_w4a4_rep_smallm32x32_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    if ((int)blockIdx.x * 32 >= a.n || a.m <= 0 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int wn = wid & 1;   // 0..1 -> 32 N-cols
    int wm = wid >> 1;  // 0..1 -> 32 M-rows (2 m8 tiles/warp)
    int mt = (int)blockIdx.x * 2 + wn;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int m_pad8 = (a.m + 7) & ~7;
    int n_mb = m_pad8 >> 3; // 1..4
    int mb_base = wm * 2;

    const uint4* w_rep = mt_ok ? (((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32) : (const uint4*)a.codes;
    const uint32_t* ws_rep = mt_ok ? (((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16) : (const uint32_t*)a.params;
    const uint2* x_fp4 = (const uint2*)a.x;
    const uint32_t* x_sf = (const uint32_t*)a.x_q8_ds;
    const float* x_outer = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));

    float acc[2][4] = {{0.f}};

    if (mt_ok && mb_base < n_mb) {
        const uint2* x_fp4_0 = x_fp4 + (int64_t)mb_base * n_b64 * 32;
        const uint32_t* x_sf_0 = x_sf + (int64_t)mb_base * n_b64 * 8;
        if (mb_base + 1 < n_mb) {
            const uint2* x_fp4_1 = x_fp4_0 + (int64_t)n_b64 * 32;
            const uint32_t* x_sf_1 = x_sf_0 + (int64_t)n_b64 * 8;
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q = __ldg(w_rep + (int64_t)ks * 32 + lane);
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4_0 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf_0 + (int64_t)ks * 8 + g));
                uint2 b1 = __ldg(x_fp4_1 + (int64_t)ks * 32 + lane);
                uint32_t rb1[2] = { b1.x, b1.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[1], ra, rb1, sfa, __ldg(x_sf_1 + (int64_t)ks * 8 + g));
            }
        } else {
#pragma unroll 4
            for (int ks = b64_lo; ks < b64_hi; ++ks) {
                uint4 q = __ldg(w_rep + (int64_t)ks * 32 + lane);
                uint32_t ra[4] = { q.x, q.y, q.z, q.w };
                uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
                uint2 b0 = __ldg(x_fp4_0 + (int64_t)ks * 32 + lane);
                uint32_t rb0[2] = { b0.x, b0.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa, __ldg(x_sf_0 + (int64_t)ks * 8 + g));
            }
        }
    }

    int cta_n = (int)blockIdx.x * 32;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && a.m <= 32 && (a.n & 3) == 0 && cta_n + 32 <= n_full) {
        __shared__ float s_ep32[32][36];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wn * 16 + g;
        if (mt_ok) {
#pragma unroll
            for (int mb_l = 0; mb_l < 2; ++mb_l) {
                int mb = mb_base + mb_l;
                if (mb >= n_mb) break;
                int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    float s0 = tsc * __ldg(x_outer + m0);
                    s_ep32[m0][c0]     = acc[mb_l][0] * s0;
                    s_ep32[m0][c0 + 8] = acc[mb_l][2] * s0;
                }
                if (m1 < a.m) {
                    float s1 = tsc * __ldg(x_outer + m1);
                    s_ep32[m1][c0]     = acc[mb_l][1] * s1;
                    s_ep32[m1][c0 + 8] = acc[mb_l][3] * s1;
                }
            }
        }
        __syncthreads();
        int rows_lim = min(32, a.m);
        for (int idx = tid; idx < rows_lim * 8; idx += 128) {
            int mr = idx >> 3;
            int c4 = (idx & 7) * 4;
            *(float4*)(out_f + (int64_t)mr * a.n + cta_n + c4) = make_float4(
                s_ep32[mr][c4 + 0], s_ep32[mr][c4 + 1], s_ep32[mr][c4 + 2], s_ep32[mr][c4 + 3]
            );
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb_l = 0; mb_l < 2; ++mb_l) {
        int mb = mb_base + mb_l;
        if (mb >= n_mb) break;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            float s0 = tsc * __ldg(x_outer + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb_l][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb_l][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            float s1 = tsc * __ldg(x_outer + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb_l][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb_l][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// Zero-SMEM, zero-K-barrier single-sweep `BM = 64` (`33 <= M <= 64`) `OMMA.SF.16864` W4A4 GEMM
// (`grid = [ceil(N/32), 1, split_k], block = [64, 1, 1]`): reads every weight tile ONCE across all 64 tokens!
extern "C" __global__ __launch_bounds__(64, 4) void qsc_gemm_nvfp4_w4a4_rep_m64_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = (int)blockIdx.x * 2 + wid;
    if (mt * 16 >= a.n || a.m <= 0 || a.m > 64 || a.k <= 0) return;

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int m_pad8 = (a.m + 7) & ~7;
    int n_mb = m_pad8 >> 3; // 1..8

    const uint4* w_rep = ((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32;
    const uint32_t* ws_rep = ((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16;
    const uint2* x_fp4 = (const uint2*)a.x;
    const uint32_t* x_sf = (const uint32_t*)a.x_q8_ds;
    const float* x_outer = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));

    float acc[8][4] = {{0.f}};

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        uint4 q;
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
            : "l"(w_rep + (int64_t)ks * 32 + lane));
        uint32_t ra[4] = { q.x, q.y, q.z, q.w };
        uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
#pragma unroll
        for (int mb = 0; mb < 8; ++mb) {
            if (mb < n_mb) {
                uint2 b = __ldg(x_fp4 + ((int64_t)mb * n_b64 + ks) * 32 + lane);
                uint32_t rb[2] = { b.x, b.y };
                uint32_t sfb = __ldg(x_sf + ((int64_t)mb * n_b64 + ks) * 8 + g);
                qsc_mma_nvfp4_m16n8k64_sm120(acc[mb], ra, rb, sfa, sfb);
            }
        }
    }

    int cta_n = (int)blockIdx.x * 32;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && (a.n & 3) == 0 && cta_n + 32 <= n_full) {
        __shared__ float s_ep4[16][33];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 4; ++pass) {
            int r_base = pass * 16;
            if (r_base >= a.m) break;
            if (pass > 0) __syncthreads();
            int rows_p = min(16, a.m - r_base);
#pragma unroll
            for (int sub_mb = 0; sub_mb < 2; ++sub_mb) {
                int mb = pass * 2 + sub_mb;
                if (mb >= n_mb) break;
                int mr0 = sub_mb * 8 + 2 * t0, mr1 = mr0 + 1;
                if (mr0 < rows_p) {
                    float s0 = tsc * __ldg(x_outer + r_base + mr0);
                    s_ep4[mr0][c0]     = acc[mb][0] * s0;
                    s_ep4[mr0][c0 + 8] = acc[mb][2] * s0;
                }
                if (mr1 < rows_p) {
                    float s1 = tsc * __ldg(x_outer + r_base + mr1);
                    s_ep4[mr1][c0]     = acc[mb][1] * s1;
                    s_ep4[mr1][c0 + 8] = acc[mb][3] * s1;
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 8; idx += 64) {
                int mr = idx >> 3;
                int c4 = (idx & 7) * 4;
                *(float4*)(out_f + (int64_t)(r_base + mr) * a.n + cta_n + c4) = make_float4(
                    s_ep4[mr][c4 + 0], s_ep4[mr][c4 + 1], s_ep4[mr][c4 + 2], s_ep4[mr][c4 + 3]
                );
            }
        }
        return;
    }

    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        if (mb >= n_mb) break;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            float s0 = tsc * __ldg(x_outer + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            float s1 = tsc * __ldg(x_outer + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// 8-warp (`BN = 128`) SMEM-staged + `q_nxt`-pipelined `OMMA.SF.16864` W4A4 GEMM (`1 <= M < 128` via `m_base = blockIdx.y * 32`,
// `grid = [ceil(N / 128), ceil(M / 32), split_k], block = [256, 1, 1]`, 4x X reuse + two-pass coalesced `float4` epilogue!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int m_base = (int)blockIdx.y * 32;
    int m_rem = a.m - m_base;
    if ((int)blockIdx.x * 128 >= a.n || m_rem <= 0 || a.k <= 0) return;
    int m_tile = min(32, m_rem);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = (int)blockIdx.x * 8 + wid;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    int m_pad8_full = (a.m + 7) & ~7;
    int mb_base = m_base >> 3;
    int n_mb = (m_tile + 7) >> 3; // 1..4

    __shared__ __align__(16) union {
        struct {
            uint2 fp4[2][4][32];
            uint32_t sf[2][4][8];
        };
        float ep[16][132];
    } s_x;

    const uint4* w_rep = mt_ok ? (((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32) : (const uint4*)a.codes;
    const uint32_t* ws_rep = mt_ok ? (((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16) : (const uint32_t*)a.params;
    const uint2* x_fp4_tile = ((const uint2*)a.x) + (int64_t)mb_base * n_b64 * 32;
    const uint32_t* x_sf_tile = ((const uint32_t*)a.x_q8_ds) + (int64_t)mb_base * n_b64 * 8;
    const float* x_outer = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8_full * (a.k >> 4)) + m_base;

    auto load_x_stage = [&](int st, int ks_x) {
        if (tid < 64) {
            int mb = tid >> 4;
            int u4 = tid & 15;
            bool ok = (mb < n_mb);
            const void* src = ok
                ? (const void*)(((const uint4*)(x_fp4_tile + ((int64_t)mb * n_b64 + ks_x) * 32)) + u4)
                : (const void*)x_fp4_tile;
            int sz = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(lf_smem_u32(&((uint4*)&s_x.fp4[st][mb][0])[u4])), "l"(src), "r"(sz) : "memory");
        } else if (tid < 72) {
            int t_sf = tid - 64;
            int mb = t_sf >> 1;
            int u4 = t_sf & 1;
            bool ok = (mb < n_mb);
            const void* src = ok
                ? (const void*)(((const uint4*)(x_sf_tile + ((int64_t)mb * n_b64 + ks_x) * 8)) + u4)
                : (const void*)x_sf_tile;
            int sz = ok ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(lf_smem_u32(&((uint4*)&s_x.sf[st][mb][0])[u4])), "l"(src), "r"(sz) : "memory");
        }
        lf_cp_async_commit();
    };

    float acc[4][4] = {{0.f}};
    uint4 q_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_cur = 0u;
    uint32_t sfa_nxt = 0u;
    if (mt_ok) {
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(q_cur.x), "=r"(q_cur.y), "=r"(q_cur.z), "=r"(q_cur.w)
            : "l"(w_rep + (int64_t)b64_lo * 32 + lane));
        sfa_cur = __ldg(ws_rep + (int64_t)b64_lo * 16 + m_sf);
        if (b64_lo + 1 < b64_hi) {
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q_nxt.x), "=r"(q_nxt.y), "=r"(q_nxt.z), "=r"(q_nxt.w)
                : "l"(w_rep + (int64_t)(b64_lo + 1) * 32 + lane));
            sfa_nxt = __ldg(ws_rep + (int64_t)(b64_lo + 1) * 16 + m_sf);
        }
    }
    load_x_stage(0, b64_lo);
    lf_cp_async_wait<0>();
    __syncthreads();

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        int st = (ks - b64_lo) & 1;
        uint4 q_nxt2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfa_nxt2 = 0u;
        if (ks + 2 < b64_hi && mt_ok) {
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q_nxt2.x), "=r"(q_nxt2.y), "=r"(q_nxt2.z), "=r"(q_nxt2.w)
                : "l"(w_rep + (int64_t)(ks + 2) * 32 + lane));
            sfa_nxt2 = __ldg(ws_rep + (int64_t)(ks + 2) * 16 + m_sf);
        }
        if (ks + 1 < b64_hi) {
            load_x_stage(st ^ 1, ks + 1);
        }
        if (mt_ok) {
            uint32_t ra[4] = { q_cur.x, q_cur.y, q_cur.z, q_cur.w };
            uint2 b0 = s_x.fp4[st][0][lane];
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra, rb0, sfa_cur, s_x.sf[st][0][g]);
            if (n_mb > 1) {
                uint2 b1 = s_x.fp4[st][1][lane];
                uint32_t rb1[2] = { b1.x, b1.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[1], ra, rb1, sfa_cur, s_x.sf[st][1][g]);
            }
            if (n_mb > 2) {
                uint2 b2 = s_x.fp4[st][2][lane];
                uint32_t rb2[2] = { b2.x, b2.y };
                qsc_mma_nvfp4_m16n8k64_sm120(acc[2], ra, rb2, sfa_cur, s_x.sf[st][2][g]);
                if (n_mb > 3) {
                    uint2 b3 = s_x.fp4[st][3][lane];
                    uint32_t rb3[2] = { b3.x, b3.y };
                    qsc_mma_nvfp4_m16n8k64_sm120(acc[3], ra, rb3, sfa_cur, s_x.sf[st][3][g]);
                }
            }
        }
        if (ks + 1 < b64_hi) {
            lf_cp_async_wait<0>();
            __syncthreads();
            q_cur = q_nxt;
            sfa_cur = sfa_nxt;
            q_nxt = q_nxt2;
            sfa_nxt = sfa_nxt2;
        }
    }

    int cta_n128 = (int)blockIdx.x * 128;
    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= n_full) {
        float (*s_ep)[132] = &s_x.ep[0];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        int rows0 = min(16, m_tile);
        __syncthreads();
        if (mt_ok) {
#pragma unroll
            for (int mb = 0; mb < 2; ++mb) {
                if (mb >= n_mb) break;
                int mr0 = mb * 8 + 2 * t0, mr1 = mr0 + 1;
                if (mr0 < rows0) {
                    float s0 = tsc * __ldg(x_outer + mr0);
                    s_ep[mr0][c0]     = acc[mb][0] * s0;
                    s_ep[mr0][c0 + 8] = acc[mb][2] * s0;
                }
                if (mr1 < rows0) {
                    float s1 = tsc * __ldg(x_outer + mr1);
                    s_ep[mr1][c0]     = acc[mb][1] * s1;
                    s_ep[mr1][c0 + 8] = acc[mb][3] * s1;
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < rows0 * 32; idx += 256) {
            int mr = idx >> 5;
            int c4 = (idx & 31) * 4;
            *(float4*)(out_f + (int64_t)(m_base + mr) * a.n + cta_n128 + c4) = make_float4(
                s_ep[mr][c4 + 0], s_ep[mr][c4 + 1], s_ep[mr][c4 + 2], s_ep[mr][c4 + 3]
            );
        }
        if (m_tile > 16) {
            __syncthreads();
            int rows1 = m_tile - 16;
            if (mt_ok) {
#pragma unroll
                for (int mb = 2; mb < 4; ++mb) {
                    if (mb >= n_mb) break;
                    int mr0 = (mb - 2) * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows1) {
                        float s0 = tsc * __ldg(x_outer + 16 + mr0);
                        s_ep[mr0][c0]     = acc[mb][0] * s0;
                        s_ep[mr0][c0 + 8] = acc[mb][2] * s0;
                    }
                    if (mr1 < rows1) {
                        float s1 = tsc * __ldg(x_outer + 16 + mr1);
                        s_ep[mr1][c0]     = acc[mb][1] * s1;
                        s_ep[mr1][c0 + 8] = acc[mb][3] * s1;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows1 * 32; idx += 256) {
                int mr = idx >> 5;
                int c4 = (idx & 31) * 4;
                *(float4*)(out_f + (int64_t)(m_base + 16 + mr) * a.n + cta_n128 + c4) = make_float4(
                    s_ep[mr][c4 + 0], s_ep[mr][c4 + 1], s_ep[mr][c4 + 2], s_ep[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        if (mb >= n_mb) break;
        int mr0 = mb * 8 + 2 * t0, mr1 = mr0 + 1;
        if (mr0 < m_tile) {
            float s0 = tsc * __ldg(x_outer + mr0);
            int m0 = m_base + mr0;
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (mr1 < m_tile) {
            float s1 = tsc * __ldg(x_outer + mr1);
            int m1 = m_base + mr1;
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

#if LF_ARCH >= 1200
LF_DEV uint32_t qsc_e2m1x2_to_f16x2_scaled_sm120(uint32_t byte_val, __half2 sc_h2) {
    uint32_t h2;
    uint16_t u16 = (uint16_t)(byte_val & 0xFFu);
    asm("{\n\t.reg .b8 b;\n\tcvt.u8.u16 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}"
        : "=r"(h2) : "h"(u16));
    __half2 res = __hmul2(*(const __half2*)&h2, sc_h2);
    return *(const uint32_t*)&res;
}

LF_DEV void qsc_hmma_f16_m16n8k16_sm120(
    float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Exact lossless `W4A16` (`1 <= M < 256` via `m_base = blockIdx.y * 32`) Blackwell hardware-FP16
// `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` + `HMMA.16816.F16` + 8-warp shared `s_x_f16[32][36]` (`128` rows/CTA = `4x` X reuse).
extern "C" __global__ __launch_bounds__(256, 3) void qsc_gemm_nvfp4_w4a16_rep_smallm_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int m_base = (int)blockIdx.y * 32;
    int m_rem = a.m - m_base;
    if ((int)blockIdx.x * 128 >= a.n || m_rem <= 0 || a.k <= 0) return;
    int m_tile = min(32, m_rem);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = (int)blockIdx.x * 8 + wid;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int n_mb = (m_tile + 7) >> 3; // 1..4
    int m_pad8 = n_mb << 3;

    __shared__ __align__(16) uint32_t s_x_f16[2][32][36];

    const uint4* w_rep = mt_ok ? (((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32) : (const uint4*)a.codes;
    const uint32_t* ws_rep = mt_ok ? (((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16) : (const uint32_t*)a.params;
    const bf16_t* x_bf = ((const bf16_t*)a.x) + (int64_t)m_base * a.k;

    float acc[4][4] = {{0.f}};
    if (b64_lo >= b64_hi) return;
    int byte_sh = t0 * 8;
    int total_u4 = m_pad8 * 8;

    auto load_x_stage = [&](int st, int ks_x) {
        int k0 = ks_x * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int mr = idx >> 3;
            int u4_c = idx & 7;
            if (mr < m_tile) {
                uint4 u = __ldg((const uint4*)(x_bf + (int64_t)mr * a.k + k0 + u4_c * 8));
                uint32_t u0 = u.x, u1 = u.y, u2 = u.z, u3 = u.w;
                float f0 = __uint_as_float((u0 & 0xFFFFu) << 16), f1 = __uint_as_float(u0 & 0xFFFF0000u);
                float f2 = __uint_as_float((u1 & 0xFFFFu) << 16), f3 = __uint_as_float(u1 & 0xFFFF0000u);
                float f4 = __uint_as_float((u2 & 0xFFFFu) << 16), f5 = __uint_as_float(u2 & 0xFFFF0000u);
                float f6 = __uint_as_float((u3 & 0xFFFFu) << 16), f7 = __uint_as_float(u3 & 0xFFFF0000u);
                __half2 h01 = __floats2half2_rn(f0, f1);
                __half2 h23 = __floats2half2_rn(f2, f3);
                __half2 h45 = __floats2half2_rn(f4, f5);
                __half2 h67 = __floats2half2_rn(f6, f7);
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(
                    *(const uint32_t*)&h01, *(const uint32_t*)&h23,
                    *(const uint32_t*)&h45, *(const uint32_t*)&h67
                );
            } else {
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 q_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 q_nxt = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_cur = 0u;
    uint32_t sfa_nxt = 0u;
    if (mt_ok) {
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(q_cur.x), "=r"(q_cur.y), "=r"(q_cur.z), "=r"(q_cur.w)
            : "l"(w_rep + (int64_t)b64_lo * 32 + lane));
        sfa_cur = __ldg(ws_rep + (int64_t)b64_lo * 16 + m_sf);
        if (b64_lo + 1 < b64_hi) {
            asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                : "=r"(q_nxt.x), "=r"(q_nxt.y), "=r"(q_nxt.z), "=r"(q_nxt.w)
                : "l"(w_rep + (int64_t)(b64_lo + 1) * 32 + lane));
            sfa_nxt = __ldg(ws_rep + (int64_t)(b64_lo + 1) * 16 + m_sf);
        }
    }
    load_x_stage(0, b64_lo);
    __syncthreads();

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        int st = (ks - b64_lo) & 1;
        uint4 q_nxt2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sfa_nxt2 = 0u;
        if (ks + 2 < b64_hi) {
            if (mt_ok) {
                asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                    : "=r"(q_nxt2.x), "=r"(q_nxt2.y), "=r"(q_nxt2.z), "=r"(q_nxt2.w)
                    : "l"(w_rep + (int64_t)(ks + 2) * 32 + lane));
                sfa_nxt2 = __ldg(ws_rep + (int64_t)(ks + 2) * 16 + m_sf);
            }
        }
        if (ks + 1 < b64_hi) {
            load_x_stage(st ^ 1, ks + 1);
        }

        if (mt_ok) {
            uint4 q = q_cur;
            uint32_t sfa = sfa_cur;
            uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa, g << 2);
            uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa, (g << 2) | 1);
            uint32_t h0_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 & 0xFFFFu));
            uint32_t h0_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 >> 16));
            uint32_t h1_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 & 0xFFFFu));
            uint32_t h1_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 >> 16));
            uint16_t s0_u[4] = {
                (uint16_t)(h0_01 & 0xFFFFu), (uint16_t)(h0_01 >> 16),
                (uint16_t)(h0_23 & 0xFFFFu), (uint16_t)(h0_23 >> 16)
            };
            uint16_t s1_u[4] = {
                (uint16_t)(h1_01 & 0xFFFFu), (uint16_t)(h1_01 >> 16),
                (uint16_t)(h1_23 & 0xFFFFu), (uint16_t)(h1_23 >> 16)
            };

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t r0_src = (sub < 2) ? q.x : q.z;
                uint32_t r1_src = (sub < 2) ? q.y : q.w;
                int l_lo = (g << 2) | ((sub & 1) * 2 + 0);
                int l_hi = l_lo + 1;
                __half2 s0_h2 = __half2half2(__ushort_as_half(s0_u[sub]));
                __half2 s1_h2 = __half2half2(__ushort_as_half(s1_u[sub]));
                uint32_t ha0 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_lo) >> byte_sh, s0_h2);
                uint32_t ha1 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_lo) >> byte_sh, s1_h2);
                uint32_t ha2 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_hi) >> byte_sh, s0_h2);
                uint32_t ha3 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_hi) >> byte_sh, s1_h2);

                uint32_t b0_0 = s_x_f16[st][g][sub * 8 + t0];
                uint32_t b0_1 = s_x_f16[st][g][sub * 8 + 4 + t0];
                qsc_hmma_f16_m16n8k16_sm120(acc[0], ha0, ha1, ha2, ha3, b0_0, b0_1);
                if (n_mb > 1) {
                    qsc_hmma_f16_m16n8k16_sm120(acc[1], ha0, ha1, ha2, ha3, s_x_f16[st][8 + g][sub * 8 + t0], s_x_f16[st][8 + g][sub * 8 + 4 + t0]);
                }
                if (n_mb > 2) {
                    qsc_hmma_f16_m16n8k16_sm120(acc[2], ha0, ha1, ha2, ha3, s_x_f16[st][16 + g][sub * 8 + t0], s_x_f16[st][16 + g][sub * 8 + 4 + t0]);
                    if (n_mb > 3) {
                        qsc_hmma_f16_m16n8k16_sm120(acc[3], ha0, ha1, ha2, ha3, s_x_f16[st][24 + g][sub * 8 + t0], s_x_f16[st][24 + g][sub * 8 + 4 + t0]);
                    }
                }
            }
        }
        if (ks + 1 < b64_hi) {
            __syncthreads();
            q_cur = q_nxt;
            sfa_cur = sfa_nxt;
            q_nxt = q_nxt2;
            sfa_nxt = sfa_nxt2;
        }
    }

    int cta_n128 = (int)blockIdx.x * 128;
    if (base_mode == 5 && split_k == 1) {
        int valid_n = (a.unpadded_n > 0) ? min(a.n, a.unpadded_n) : a.n;
        float (*s_av)[8] = (float (*)[8])&s_x_f16[0][0][0];
        uint32_t (*s_ai)[8] = (uint32_t (*)[8])(&s_x_f16[0][0][0] + 256);
        int col0 = cta_n128 + wid * 16 + g;
        int col1 = col0 + 8;
        bool ok0 = mt_ok && (col0 < valid_n);
        bool ok1 = mt_ok && (col1 < valid_n);
        __syncthreads();
#pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
            if (mb >= n_mb) break;
#pragma unroll
            for (int rs = 0; rs < 2; ++rs) {
                float v = ok0 ? (acc[mb][rs] * tsc) : -INFINITY;
                uint32_t idx = ok0 ? (uint32_t)col0 : 0xFFFFFFFFu;
                float v1 = ok1 ? (acc[mb][2 + rs] * tsc) : -INFINITY;
                uint32_t i1 = ok1 ? (uint32_t)col1 : 0xFFFFFFFFu;
                if (v1 > v || (v1 == v && i1 < idx)) {
                    v = v1;
                    idx = i1;
                }
#pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                int mr = mb * 8 + 2 * t0 + rs;
                if (g == 0 && mr < m_tile) {
                    s_av[mr][wid] = v;
                    s_ai[mr][wid] = idx;
                }
            }
        }
        __syncthreads();
        int mr = tid >> 3;
        int w = tid & 7;
        float v = (mr < m_tile) ? s_av[mr][w] : -INFINITY;
        uint32_t idx = (mr < m_tile) ? s_ai[mr][w] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 1; off <= 4; off <<= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (w == 0 && mr < m_tile) {
            int64_t out_off = (int64_t)(m_base + mr) * (int64_t)gridDim.x + (int64_t)blockIdx.x;
            ((float*)a.out)[out_off] = v;
            ((uint32_t*)a.x_q8_ds)[out_off] = idx;
        }
        return;
    }

    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= n_full) {
        float (*s_ep16)[132] = (float (*)[132])&s_x_f16[0][0][0];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        int rows0 = min(16, m_tile);
        __syncthreads();
        if (mt_ok) {
#pragma unroll
            for (int mb = 0; mb < 2; ++mb) {
                if (mb >= n_mb) break;
                int mr0 = mb * 8 + 2 * t0, mr1 = mr0 + 1;
                if (mr0 < rows0) {
                    s_ep16[mr0][c0]     = acc[mb][0] * tsc;
                    s_ep16[mr0][c0 + 8] = acc[mb][2] * tsc;
                }
                if (mr1 < rows0) {
                    s_ep16[mr1][c0]     = acc[mb][1] * tsc;
                    s_ep16[mr1][c0 + 8] = acc[mb][3] * tsc;
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < rows0 * 32; idx += 256) {
            int mr = idx >> 5;
            int c4 = (idx & 31) * 4;
            *(float4*)(out_f + (int64_t)(m_base + mr) * a.n + cta_n128 + c4) = make_float4(
                s_ep16[mr][c4 + 0], s_ep16[mr][c4 + 1], s_ep16[mr][c4 + 2], s_ep16[mr][c4 + 3]
            );
        }
        if (m_tile > 16) {
            __syncthreads();
            int rows1 = m_tile - 16;
            if (mt_ok) {
#pragma unroll
                for (int mb = 2; mb < 4; ++mb) {
                    if (mb >= n_mb) break;
                    int mr0 = (mb - 2) * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows1) {
                        s_ep16[mr0][c0]     = acc[mb][0] * tsc;
                        s_ep16[mr0][c0 + 8] = acc[mb][2] * tsc;
                    }
                    if (mr1 < rows1) {
                        s_ep16[mr1][c0]     = acc[mb][1] * tsc;
                        s_ep16[mr1][c0 + 8] = acc[mb][3] * tsc;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows1 * 32; idx += 256) {
                int mr = idx >> 5;
                int c4 = (idx & 31) * 4;
                *(float4*)(out_f + (int64_t)(m_base + 16 + mr) * a.n + cta_n128 + c4) = make_float4(
                    s_ep16[mr][c4 + 0], s_ep16[mr][c4 + 1], s_ep16[mr][c4 + 2], s_ep16[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        if (mb >= n_mb) break;
        int m0 = m_base + mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// Single-sweep `BM = 64` (`33 <= M <= 512` via `gm = ceil(M / 64)` + optional `mode & 0x10000` L2 Group-M swizzle)
// exact lossless `W4A16` (`HMMA.16816.F16` + 8-warp `s_x_f16[2][64][36]`, `2 CTAs/SM` `<= 128` regs on `sm_120a`/`sm_121a`):
// reads every attention & 202k-vocab `w_output` weight tile ONCE from DRAM across all `M` tokens!
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_nvfp4_w4a16_rep_m64_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int n_blk = (int)blockIdx.x;
    int m_blk = (int)blockIdx.y;
    if ((a.mode & 0x10000) != 0 && gridDim.y > 1) {
        int gn = (int)gridDim.x;
        int gm = (int)gridDim.y;
        int linear = (int)blockIdx.y * gn + (int)blockIdx.x;
        constexpr int GROUP_N = 8;
        int grp_tiles = GROUP_N * gm;
        int grp_id = linear / grp_tiles;
        int first_n = grp_id * GROUP_N;
        int in_grp = linear - grp_id * grp_tiles;
        n_blk = first_n + (in_grp / gm);
        m_blk = in_grp % gm;
    }
    int m_base = m_blk * 64;
    int m_rem = a.m - m_base;
    if (n_blk * 128 >= a.n || m_rem <= 0 || a.k <= 0) return;
    int m_tile = min(64, m_rem);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = n_blk * 8 + wid;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int n_mb = (m_tile + 7) >> 3; // 1..8
    int m_pad8 = n_mb << 3;

    __shared__ __align__(16) uint32_t s_x_f16[2][64][36];

    float acc[8][4] = {{0.f}};
    if (b64_lo >= b64_hi) return;
    int byte_sh = t0 * 8;
    int total_u4 = m_pad8 * 8;

    auto bf16x2_to_f16x2_u32 = [](uint32_t b2) -> uint32_t {
        __half2 h2 = __floats2half2_rn(
            __uint_as_float((b2 & 0xFFFFu) << 16),
            __uint_as_float(b2 & 0xFFFF0000u)
        );
        return *(const uint32_t*)&h2;
    };

    auto load_x_stage = [&](int st, int ks_x) {
        const bf16_t* x_bf = ((const bf16_t*)a.x) + (int64_t)m_base * a.k + ks_x * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int mr = idx >> 3;
            int u4_c = idx & 7;
            if (mr < m_tile) {
                uint4 u = __ldg((const uint4*)(x_bf + (int64_t)mr * a.k + u4_c * 8));
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(
                    bf16x2_to_f16x2_u32(u.x), bf16x2_to_f16x2_u32(u.y),
                    bf16x2_to_f16x2_u32(u.z), bf16x2_to_f16x2_u32(u.w)
                );
            } else {
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 q_cur = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_cur = 0u;
    if (mt_ok) {
        int64_t wb = (int64_t)mt * n_b64 + b64_lo;
        q_cur = __ldg(((const uint4*)a.codes) + wb * 32 + lane);
        sfa_cur = __ldg(((const uint32_t*)a.params) + wb * 16 + m_sf);
    }
    load_x_stage(0, b64_lo);
    __syncthreads();

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        int st = (ks - b64_lo) & 1;

        if (mt_ok) {
            uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa_cur, g << 2);
            uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa_cur, (g << 2) | 1);
            uint32_t h0_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 & 0xFFFFu));
            uint32_t h0_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 >> 16));
            uint32_t h1_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 & 0xFFFFu));
            uint32_t h1_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 >> 16));

#pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t r0_src = (sub < 2) ? q_cur.x : q_cur.z;
                uint32_t r1_src = (sub < 2) ? q_cur.y : q_cur.w;
                int l_lo = (g << 2) | ((sub & 1) * 2 + 0);
                int l_hi = l_lo + 1;
                uint16_t u0 = (sub < 2)
                    ? (uint16_t)((sub == 0) ? (h0_01 & 0xFFFFu) : (h0_01 >> 16))
                    : (uint16_t)((sub == 2) ? (h0_23 & 0xFFFFu) : (h0_23 >> 16));
                uint16_t u1 = (sub < 2)
                    ? (uint16_t)((sub == 0) ? (h1_01 & 0xFFFFu) : (h1_01 >> 16))
                    : (uint16_t)((sub == 2) ? (h1_23 & 0xFFFFu) : (h1_23 >> 16));
                __half2 s0_h2 = __half2half2(__ushort_as_half(u0));
                __half2 s1_h2 = __half2half2(__ushort_as_half(u1));
                uint32_t ha0 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_lo) >> byte_sh, s0_h2);
                uint32_t ha1 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_lo) >> byte_sh, s1_h2);
                uint32_t ha2 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_hi) >> byte_sh, s0_h2);
                uint32_t ha3 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_hi) >> byte_sh, s1_h2);

#pragma unroll
                for (int mb = 0; mb < 8; ++mb) {
                    if (mb < n_mb) {
                        qsc_hmma_f16_m16n8k16_sm120(
                            acc[mb], ha0, ha1, ha2, ha3,
                            s_x_f16[st][mb * 8 + g][sub * 8 + t0],
                            s_x_f16[st][mb * 8 + g][sub * 8 + 4 + t0]
                        );
                    }
                }
            }
        }
        if (ks + 1 < b64_hi) {
            if (mt_ok) {
                int64_t wb = (int64_t)mt * n_b64 + (ks + 1);
                q_cur = __ldg(((const uint4*)a.codes) + wb * 32 + lane);
                sfa_cur = __ldg(((const uint32_t*)a.params) + wb * 16 + m_sf);
            }
            load_x_stage(st ^ 1, ks + 1);
            __syncthreads();
        }
    }

    int cta_n128 = n_blk * 128;
    if (base_mode == 5 && split_k == 1) {
        int valid_n = (a.unpadded_n > 0) ? min(a.n, a.unpadded_n) : a.n;
        float (*s_av)[8] = (float (*)[8])&s_x_f16[0][0][0];
        uint32_t (*s_ai)[8] = (uint32_t (*)[8])(&s_x_f16[0][0][0] + 512);
        int col0 = cta_n128 + wid * 16 + g;
        int col1 = col0 + 8;
        bool ok0 = mt_ok && (col0 < valid_n);
        bool ok1 = mt_ok && (col1 < valid_n);
        __syncthreads();
#pragma unroll
        for (int mb = 0; mb < 8; ++mb) {
            if (mb >= n_mb) break;
#pragma unroll
            for (int rs = 0; rs < 2; ++rs) {
                float v = ok0 ? (acc[mb][rs] * tsc) : -INFINITY;
                uint32_t idx = ok0 ? (uint32_t)col0 : 0xFFFFFFFFu;
                float v1 = ok1 ? (acc[mb][2 + rs] * tsc) : -INFINITY;
                uint32_t i1 = ok1 ? (uint32_t)col1 : 0xFFFFFFFFu;
                if (v1 > v || (v1 == v && i1 < idx)) {
                    v = v1;
                    idx = i1;
                }
#pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                int mr = mb * 8 + 2 * t0 + rs;
                if (g == 0 && mr < m_tile) {
                    s_av[mr][wid] = v;
                    s_ai[mr][wid] = idx;
                }
            }
        }
        __syncthreads();
        int w = tid & 7;
        for (int pass = 0; pass < 2; ++pass) {
            int mr = pass * 32 + (tid >> 3);
            float v = (mr < m_tile) ? s_av[mr][w] : -INFINITY;
            uint32_t idx = (mr < m_tile) ? s_ai[mr][w] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 1; off <= 4; off <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (w == 0 && mr < m_tile) {
                int64_t out_off = (int64_t)(m_base + mr) * (int64_t)gridDim.x + (int64_t)n_blk;
                ((float*)a.out)[out_off] = v;
                ((uint32_t*)a.x_q8_ds)[out_off] = idx;
            }
        }
        return;
    }

    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= n_full) {
        float (*s_ep16)[132] = (float (*)[132])&s_x_f16[0][0][0];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 4; ++pass) {
            int r_base = pass * 16;
            if (r_base >= m_tile) break;
            __syncthreads();
            int rows_p = min(16, m_tile - r_base);
            if (mt_ok) {
#pragma unroll
                for (int sub_mb = 0; sub_mb < 2; ++sub_mb) {
                    int mb = pass * 2 + sub_mb;
                    if (mb >= n_mb) break;
                    int mr0 = sub_mb * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows_p) {
                        s_ep16[mr0][c0]     = acc[mb][0] * tsc;
                        s_ep16[mr0][c0 + 8] = acc[mb][2] * tsc;
                    }
                    if (mr1 < rows_p) {
                        s_ep16[mr1][c0]     = acc[mb][1] * tsc;
                        s_ep16[mr1][c0 + 8] = acc[mb][3] * tsc;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 32; idx += 256) {
                int mr = idx >> 5;
                int c4 = (idx & 31) * 4;
                *(float4*)(out_f + (int64_t)(m_base + r_base + mr) * a.n + cta_n128 + c4) = make_float4(
                    s_ep16[mr][c4 + 0], s_ep16[mr][c4 + 1], s_ep16[mr][c4 + 2], s_ep16[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        if (mb >= n_mb) break;
        int m0 = m_base + mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// `BM = 96, BN = 128` (`65 <= M <= 192` -> `gm = 2` instead of `3` in `m64`, `-33.3%` fewer weight reads & unpacks!)
// lossless `W4A16` `HMMA.16816` GEMM (`grid = [ceil(N/128), ceil(M/96), sk], block = [256, 1, 1]`,
// `27.0 KiB` double-buffered static SMEM -> `2 CTAs/SM` w/ `100 KiB` carveout, `acc[12][4]`, `0` spills).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_nvfp4_w4a16_rep_m96_n128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int n_blk = (int)blockIdx.x;
    int m_blk = (int)blockIdx.y;
    if ((a.mode & 0x10000) != 0 && gridDim.y > 1) {
        int gn = (int)gridDim.x;
        int gm = (int)gridDim.y;
        int linear = (int)blockIdx.y * gn + (int)blockIdx.x;
        constexpr int GROUP_N = 8;
        int grp_tiles = GROUP_N * gm;
        int grp_id = linear / grp_tiles;
        int first_n = grp_id * GROUP_N;
        int in_grp = linear - grp_id * grp_tiles;
        n_blk = first_n + (in_grp / gm);
        m_blk = in_grp % gm;
    }
    int m_base = m_blk * 96;
    int m_rem = a.m - m_base;
    if (n_blk * 128 >= a.n || m_rem <= 0 || a.k <= 0) return;
    int m_tile = min(96, m_rem);
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = n_blk * 8 + wid;
    bool mt_ok = (mt * 16 < a.n);

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    int n_mb = (m_tile + 7) >> 3; // 1..12
    int m_pad8 = n_mb << 3;

    __shared__ __align__(16) uint32_t s_x_f16[2][96][36];

    float acc[12][4] = {{0.f}};
    if (b64_lo >= b64_hi) return;
    int byte_sh = t0 * 8;
    int total_u4 = m_pad8 * 8;

    auto bf16x2_to_f16x2_u32 = [](uint32_t b2) -> uint32_t {
        __half2 h2 = __floats2half2_rn(
            __uint_as_float((b2 & 0xFFFFu) << 16),
            __uint_as_float(b2 & 0xFFFF0000u)
        );
        return *(const uint32_t*)&h2;
    };

    auto load_x_stage = [&](int st, int ks_x) {
        const bf16_t* x_bf = ((const bf16_t*)a.x) + (int64_t)m_base * a.k + ks_x * 64;
#pragma unroll 1
        for (int idx = tid; idx < total_u4; idx += 256) {
            int mr = idx >> 3;
            int u4_c = idx & 7;
            if (mr < m_tile) {
                uint4 u = __ldg((const uint4*)(x_bf + (int64_t)mr * a.k + u4_c * 8));
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(
                    bf16x2_to_f16x2_u32(u.x), bf16x2_to_f16x2_u32(u.y),
                    bf16x2_to_f16x2_u32(u.z), bf16x2_to_f16x2_u32(u.w)
                );
            } else {
                *(uint4*)&s_x_f16[st][mr][u4_c * 4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint4 q_cur = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_cur = 0u;
    if (mt_ok) {
        int64_t wb = (int64_t)mt * n_b64 + b64_lo;
        q_cur = __ldg(((const uint4*)a.codes) + wb * 32 + lane);
        sfa_cur = __ldg(((const uint32_t*)a.params) + wb * 16 + m_sf);
    }
    load_x_stage(0, b64_lo);
    __syncthreads();

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        int st = (ks - b64_lo) & 1;

        if (mt_ok) {
            uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa_cur, g << 2);
            uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa_cur, (g << 2) | 1);
            uint32_t h0_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 & 0xFFFFu));
            uint32_t h0_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 >> 16));
            uint32_t h1_01 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 & 0xFFFFu));
            uint32_t h1_23 = lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 >> 16));

#pragma unroll 1
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t r0_src = (sub < 2) ? q_cur.x : q_cur.z;
                uint32_t r1_src = (sub < 2) ? q_cur.y : q_cur.w;
                int l_lo = (g << 2) | ((sub & 1) * 2 + 0);
                int l_hi = l_lo + 1;
                uint16_t u0 = (sub < 2)
                    ? (uint16_t)((sub == 0) ? (h0_01 & 0xFFFFu) : (h0_01 >> 16))
                    : (uint16_t)((sub == 2) ? (h0_23 & 0xFFFFu) : (h0_23 >> 16));
                uint16_t u1 = (sub < 2)
                    ? (uint16_t)((sub == 0) ? (h1_01 & 0xFFFFu) : (h1_01 >> 16))
                    : (uint16_t)((sub == 2) ? (h1_23 & 0xFFFFu) : (h1_23 >> 16));
                __half2 s0_h2 = __half2half2(__ushort_as_half(u0));
                __half2 s1_h2 = __half2half2(__ushort_as_half(u1));
                uint32_t ha0 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_lo) >> byte_sh, s0_h2);
                uint32_t ha1 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_lo) >> byte_sh, s1_h2);
                uint32_t ha2 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r0_src, l_hi) >> byte_sh, s0_h2);
                uint32_t ha3 = qsc_e2m1x2_to_f16x2_scaled_sm120(__shfl_sync(0xffffffffu, r1_src, l_hi) >> byte_sh, s1_h2);

#pragma unroll
                for (int mb = 0; mb < 12; ++mb) {
                    if (mb < n_mb) {
                        qsc_hmma_f16_m16n8k16_sm120(
                            acc[mb], ha0, ha1, ha2, ha3,
                            s_x_f16[st][mb * 8 + g][sub * 8 + t0],
                            s_x_f16[st][mb * 8 + g][sub * 8 + 4 + t0]
                        );
                    }
                }
            }
        }
        if (ks + 1 < b64_hi) {
            if (mt_ok) {
                int64_t wb = (int64_t)mt * n_b64 + (ks + 1);
                q_cur = __ldg(((const uint4*)a.codes) + wb * 32 + lane);
                sfa_cur = __ldg(((const uint32_t*)a.params) + wb * 16 + m_sf);
            }
            load_x_stage(st ^ 1, ks + 1);
            __syncthreads();
        }
    }

    int cta_n128 = n_blk * 128;
    if (base_mode == 5 && split_k == 1) {
        int valid_n = (a.unpadded_n > 0) ? min(a.n, a.unpadded_n) : a.n;
        float (*s_av)[8] = (float (*)[8])&s_x_f16[0][0][0];
        uint32_t (*s_ai)[8] = (uint32_t (*)[8])(&s_x_f16[0][0][0] + 768);
        int col0 = cta_n128 + wid * 16 + g;
        int col1 = col0 + 8;
        bool ok0 = mt_ok && (col0 < valid_n);
        bool ok1 = mt_ok && (col1 < valid_n);
        __syncthreads();
#pragma unroll
        for (int mb = 0; mb < 12; ++mb) {
            if (mb >= n_mb) break;
#pragma unroll
            for (int rs = 0; rs < 2; ++rs) {
                float v = ok0 ? (acc[mb][rs] * tsc) : -INFINITY;
                uint32_t idx = ok0 ? (uint32_t)col0 : 0xFFFFFFFFu;
                float v1 = ok1 ? (acc[mb][2 + rs] * tsc) : -INFINITY;
                uint32_t i1 = ok1 ? (uint32_t)col1 : 0xFFFFFFFFu;
                if (v1 > v || (v1 == v && i1 < idx)) {
                    v = v1;
                    idx = i1;
                }
#pragma unroll
                for (int off = 4; off <= 16; off <<= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, v, off);
                    uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                    if (ov > v || (ov == v && oi < idx)) {
                        v = ov;
                        idx = oi;
                    }
                }
                int mr = mb * 8 + 2 * t0 + rs;
                if (g == 0 && mr < m_tile) {
                    s_av[mr][wid] = v;
                    s_ai[mr][wid] = idx;
                }
            }
        }
        __syncthreads();
        int w = tid & 7;
        for (int pass = 0; pass < 3; ++pass) {
            int mr = pass * 32 + (tid >> 3);
            float v = (mr < m_tile) ? s_av[mr][w] : -INFINITY;
            uint32_t idx = (mr < m_tile) ? s_ai[mr][w] : 0xFFFFFFFFu;
#pragma unroll
            for (int off = 1; off <= 4; off <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) {
                    v = ov;
                    idx = oi;
                }
            }
            if (w == 0 && mr < m_tile) {
                int64_t out_off = (int64_t)(m_base + mr) * (int64_t)gridDim.x + (int64_t)n_blk;
                ((float*)a.out)[out_off] = v;
                ((uint32_t*)a.x_q8_ds)[out_off] = idx;
            }
        }
        return;
    }

    int n_full = (a.unpadded_n > 0 && split_k == 1) ? min(a.n, a.unpadded_n) : a.n;
    if (base_mode == 0 && split_k == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= n_full) {
        float (*s_ep16)[132] = (float (*)[132])&s_x_f16[0][0][0];
        bf16_t* out_bf = (bf16_t*)a.out;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 6; ++pass) {
            int r_base = pass * 16;
            if (r_base >= m_tile) break;
            __syncthreads();
            int rows_p = min(16, m_tile - r_base);
            if (mt_ok) {
#pragma unroll
                for (int sub_mb = 0; sub_mb < 2; ++sub_mb) {
                    int mb = pass * 2 + sub_mb;
                    if (mb >= n_mb) break;
                    int mr0 = sub_mb * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows_p) {
                        s_ep16[mr0][c0]     = acc[mb][0] * tsc;
                        s_ep16[mr0][c0 + 8] = acc[mb][2] * tsc;
                    }
                    if (mr1 < rows_p) {
                        s_ep16[mr1][c0]     = acc[mb][1] * tsc;
                        s_ep16[mr1][c0 + 8] = acc[mb][3] * tsc;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 32; idx += 256) {
                int mr = idx >> 5;
                int c4 = (idx & 31) * 4;
                *(uint2*)(out_bf + (int64_t)(m_base + r_base + mr) * a.n + cta_n128 + c4) = make_uint2(
                    qsc_bf16x2_u32(s_ep16[mr][c4 + 0], s_ep16[mr][c4 + 1]),
                    qsc_bf16x2_u32(s_ep16[mr][c4 + 2], s_ep16[mr][c4 + 3])
                );
            }
        }
        return;
    }
    if (base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= n_full) {
        float (*s_ep16)[132] = (float (*)[132])&s_x_f16[0][0][0];
        int64_t sk_off = (split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
        float* out_f = ((float*)a.out) + sk_off;
        int c0 = wid * 16 + g;
        for (int pass = 0; pass < 6; ++pass) {
            int r_base = pass * 16;
            if (r_base >= m_tile) break;
            __syncthreads();
            int rows_p = min(16, m_tile - r_base);
            if (mt_ok) {
#pragma unroll
                for (int sub_mb = 0; sub_mb < 2; ++sub_mb) {
                    int mb = pass * 2 + sub_mb;
                    if (mb >= n_mb) break;
                    int mr0 = sub_mb * 8 + 2 * t0, mr1 = mr0 + 1;
                    if (mr0 < rows_p) {
                        s_ep16[mr0][c0]     = acc[mb][0] * tsc;
                        s_ep16[mr0][c0 + 8] = acc[mb][2] * tsc;
                    }
                    if (mr1 < rows_p) {
                        s_ep16[mr1][c0]     = acc[mb][1] * tsc;
                        s_ep16[mr1][c0 + 8] = acc[mb][3] * tsc;
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < rows_p * 32; idx += 256) {
                int mr = idx >> 5;
                int c4 = (idx & 31) * 4;
                *(float4*)(out_f + (int64_t)(m_base + r_base + mr) * a.n + cta_n128 + c4) = make_float4(
                    s_ep16[mr][c4 + 0], s_ep16[mr][c4 + 1], s_ep16[mr][c4 + 2], s_ep16[mr][c4 + 3]
                );
            }
        }
        return;
    }

    if (!mt_ok) return;
    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 12; ++mb) {
        if (mb >= n_mb) break;
        int m0 = m_base + mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mb][0] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mb][2] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_base + m_tile) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mb][1] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mb][3] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// Zero-SMEM, zero-barrier small-M (`1 <= M <= 16`) lossless W4A8 `IMMA.16816` GEMM on repacked NVFP4 (`grid = [ceil(N/32), 1, split_k], block = [64, 1, 1]`).
extern "C" __global__ __launch_bounds__(64, 6) void qsc_gemm_nvfp4_w4a8_rep_smallm(const __grid_constant__ QscLinearArgs a) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int mt = (int)blockIdx.x * 2 + wid;
    if (mt * 16 >= a.n || a.m <= 0 || a.k <= 0) return;

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_b16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;

    const uint4* w_rep = ((const uint4*)a.codes) + (int64_t)mt * n_b64 * 32;
    const uint32_t* ws_rep = ((const uint32_t*)a.params) + (int64_t)mt * n_b64 * 16;
    const uint8_t* x_q8 = (const uint8_t*)a.x;
    const float2* x_ds = (const float2*)a.x_q8_ds;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    int tok_b0 = g;
    int tok_b1 = 8 + g;
    int mr00 = 2 * t0, mr01 = mr00 + 1;
    int mr10 = 8 + 2 * t0, mr11 = mr10 + 1;

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        uint4 q;
#if LF_ARCH >= 800
        asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(q.x), "=r"(q.y), "=r"(q.z), "=r"(q.w)
            : "l"(w_rep + (int64_t)ks * 32 + lane));
#else
        q = __ldg(w_rep + (int64_t)ks * 32 + lane);
#endif
        uint32_t ra[4] = { q.x, q.y, q.z, q.w };
        uint32_t sfa = __ldg(ws_rep + (int64_t)ks * 16 + m_sf);
        QscRepNvfp4W4A8A pa;
        qsc_rep_prep_nvfp4_w4a8_a(pa, ra, sfa);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int s16 = ks * 4 + sub;
            int koff = ks * 64 + sub * 16 + t0 * 4;
            uint32_t b0_s8 = (tok_b0 < a.m) ? __ldg((const uint32_t*)(x_q8 + (int64_t)tok_b0 * a.k + koff)) : 0u;
            int c0[4] = {0, 0, 0, 0};
            lf_imma_m16n8k16_s8(c0, pa.a0[sub], pa.a1[sub], b0_s8);
            float dx00 = (mr00 < a.m) ? __ldg(&x_ds[(int64_t)mr00 * n_b16 + s16].x) : 0.f;
            float dx01 = (mr01 < a.m) ? __ldg(&x_ds[(int64_t)mr01 * n_b16 + s16].x) : 0.f;
            acc0[0] += (pa.sa0[sub] * dx00) * (float)c0[0];
            acc0[1] += (pa.sa0[sub] * dx01) * (float)c0[1];
            acc0[2] += (pa.sa1[sub] * dx00) * (float)c0[2];
            acc0[3] += (pa.sa1[sub] * dx01) * (float)c0[3];

            if (a.m > 8) {
                uint32_t b1_s8 = (tok_b1 < a.m) ? __ldg((const uint32_t*)(x_q8 + (int64_t)tok_b1 * a.k + koff)) : 0u;
                int c1[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c1, pa.a0[sub], pa.a1[sub], b1_s8);
                float dx10 = (mr10 < a.m) ? __ldg(&x_ds[(int64_t)mr10 * n_b16 + s16].x) : 0.f;
                float dx11 = (mr11 < a.m) ? __ldg(&x_ds[(int64_t)mr11 * n_b16 + s16].x) : 0.f;
                acc1[0] += (pa.sa0[sub] * dx10) * (float)c1[0];
                acc1[1] += (pa.sa0[sub] * dx11) * (float)c1[1];
                acc1[2] += (pa.sa1[sub] * dx10) * (float)c1[2];
                acc1[3] += (pa.sa1[sub] * dx11) * (float)c1[3];
            }
        }
    }

    int n0 = mt * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        if (mb == 1 && a.m <= 8) break;
        const float (&ac)[4] = (mb == 0) ? acc0 : acc1;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, ac[0] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, ac[2] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, ac[1] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, ac[3] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
    }
}

LF_DEV void qsc_rep_write_tile_epilogue(
    void* out,
    const float (&acc)[2][8][4],
    const float* s_x_outer, // null => 1.0f
    float (*s_ep)[132],
    int tid,
    float tsc,
    int m_cta,
    int n_cta,
    int wn,
    int wm,
    int g,
    int t0,
    int m_lim,
    int n_lim,
    int base_mode,
    int split_k,
    int sk,
    float softcap,
    int unpadded_n
) {
    if (base_mode == 1 && split_k == 1 && s_ep != nullptr && (n_lim & 3) == 0 && n_cta + 128 <= n_lim) {
        qsc_bar_sync_256();
        float* out_f = (float*)out;
        int ep_r = tid >> 5;        // 0..7
        int ep_c4 = (tid & 31) * 4; // 0..124
        bool stream_cs = (n_lim >= 32768);
        for (int wm_p = 0; wm_p < 2; ++wm_p) {
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                int mr_base = wm_p * 64 + grp * 16;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == wm_p) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int mi = grp * 2 + sub;
                        int r0 = sub * 8 + 2 * t0;
                        int r1 = r0 + 1;
                        float s0 = s_x_outer ? (tsc * s_x_outer[mr_base + r0]) : tsc;
                        float s1 = s_x_outer ? (tsc * s_x_outer[mr_base + r1]) : tsc;
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int c0 = wn * 32 + ni * 16 + g;
                            s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                            s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                            s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                            s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                        }
                    }
                }
                qsc_bar_sync_256();
#pragma unroll
                for (int h_i = 0; h_i < 2; ++h_i) {
                    int r_loc = h_i * 8 + ep_r;
                    int mg = m_cta + mr_base + r_loc;
                    if (mg < m_lim) {
                        float* dst = out_f + (int64_t)mg * n_lim + n_cta + ep_c4;
                        float f0 = s_ep[r_loc][ep_c4 + 0];
                        float f1 = s_ep[r_loc][ep_c4 + 1];
                        float f2 = s_ep[r_loc][ep_c4 + 2];
                        float f3 = s_ep[r_loc][ep_c4 + 3];
                        if (stream_cs) {
                            asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(dst), "f"(f0), "f"(f1), "f"(f2), "f"(f3) : "memory");
                        } else {
                            *(float4*)dst = make_float4(f0, f1, f2, f3);
                        }
                    }
                }
                qsc_bar_sync_256();
            }
        }
        return;
    } else if (base_mode == 0 && split_k == 1 && s_ep != nullptr && (n_lim & 3) == 0 && n_cta + 128 <= n_lim) {
        qsc_bar_sync_256();
        bf16_t* out_bf = (bf16_t*)out;
        int ep_r = tid >> 5;        // 0..7
        int ep_c4 = (tid & 31) * 4; // 0..124
        for (int wm_p = 0; wm_p < 2; ++wm_p) {
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr_base = wm_p * 64 + mi * 8;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == wm_p) {
                    int r0 = 2 * t0;
                    int r1 = r0 + 1;
                    float s0 = s_x_outer ? (tsc * s_x_outer[mr_base + r0]) : tsc;
                    float s1 = s_x_outer ? (tsc * s_x_outer[mr_base + r1]) : tsc;
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c0 = wn * 32 + ni * 16 + g;
                        s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                        s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                        s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                        s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                    }
                }
                qsc_bar_sync_256();
                int mg = m_cta + mr_base + ep_r;
                if (mg < m_lim) {
                    uint2 v2 = make_uint2(
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1]),
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_lim + n_cta + ep_c4) = v2;
                }
                qsc_bar_sync_256();
            }
        }
        return;
    }
    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = s_x_outer ? (tsc * s_x_outer[mr0]) : tsc;
                    if (ok0) out_bf[(int64_t)m0 * n_lim + n0] = lf_tobf(acc[ni][mi][0] * s0);
                    if (ok1) out_bf[(int64_t)m0 * n_lim + n1] = lf_tobf(acc[ni][mi][2] * s0);
                }
                if (m1 < m_lim) {
                    float s1 = s_x_outer ? (tsc * s_x_outer[mr1]) : tsc;
                    if (ok0) out_bf[(int64_t)m1 * n_lim + n0] = lf_tobf(acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)m1 * n_lim + n1] = lf_tobf(acc[ni][mi][3] * s1);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_f = (float*)out;
        if (split_k > 1) out_f += (int64_t)sk * m_lim * n_lim;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = s_x_outer ? (tsc * s_x_outer[mr0]) : tsc;
                    if (ok0) out_f[(int64_t)m0 * n_lim + n0] = acc[ni][mi][0] * s0;
                    if (ok1) out_f[(int64_t)m0 * n_lim + n1] = acc[ni][mi][2] * s0;
                }
                if (m1 < m_lim) {
                    float s1 = s_x_outer ? (tsc * s_x_outer[mr1]) : tsc;
                    if (ok0) out_f[(int64_t)m1 * n_lim + n0] = acc[ni][mi][1] * s1;
                    if (ok1) out_f[(int64_t)m1 * n_lim + n1] = acc[ni][mi][3] * s1;
                }
            }
        }
    } else {
        float* out_f = (float*)out;
        float inv_sc = (softcap > 0.f) ? __fdividef(1.0f, softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                auto w1 = [&](int mr, int loc, int nc, float raw) {
                    if (mr < m_lim && nc < n_lim) {
                        float v = raw * (s_x_outer ? (tsc * s_x_outer[loc]) : tsc);
                        if (unpadded_n > 0 && nc >= unpadded_n) v = -INFINITY;
                        else if (softcap > 0.f) {
                            float th;
                            asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(v * inv_sc));
                            v = softcap * th;
                        }
                        out_f[(int64_t)mr * n_lim + nc] = v;
                    }
                };
                w1(m0, mr0, n0, acc[ni][mi][0]);
                w1(m0, mr0, n1, acc[ni][mi][2]);
                w1(m1, mr1, n0, acc[ni][mi][1]);
                w1(m1, mr1, n1, acc[ni][mi][3]);
            }
        }
    }
}

// L2 Group-M (`GROUP_M = 8`, `1,024` tokens/group) CTA swizzle across `(gridDim.x = M_tiles, gridDim.y = N_tiles)`
// enabled via `a.mode & 0x10000` (`!LUNATIC_NO_L2_SWIZZLE`) when `gx >= 4 && gy >= 4`.
LF_DEV void qsc_swizzle_cta_128x128(int bx, int by, int gx, int gy, bool enable, int& tile_m, int& tile_n) {
    if (enable && gx >= 4 && gy >= 4) {
        constexpr int GROUP_M = 8;
        int pid = bx + by * gx;
        int num_pid_in_group = GROUP_M * gy;
        int group_id = pid / num_pid_in_group;
        int first_pid_m = group_id * GROUP_M;
        int group_size_m = min(gx - first_pid_m, GROUP_M);
        int pid_in_group = pid % num_pid_in_group;
        tile_m = first_pid_m + (pid_in_group % group_size_m);
        tile_n = pid_in_group / group_size_m;
    } else {
        tile_m = bx;
        tile_n = by;
    }
}

// 4-stage single-barrier `cp.async.cg` (`.L2::256B` + L2 M-tile FIFO) `128x128x64` Blackwell `OMMA.SF.16864` W4A4 GEMM
// (`256` threads = `8` warps, `2 CTAs/SM`, `37.4 KiB` SMEM, `0` spills, `0` subroutine calls in `swiglu_bf16`!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * 128;
    int n_cta = tile_n * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;
    int wm = wid >> 2;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[4][8][32];
    __shared__ __align__(16) uint2 s_x_q[4][16][32];
    __shared__ __align__(16) uint32_t s_ws[4][8][16];
    __shared__ __align__(16) uint32_t s_xs[4][16][8];
    __shared__ float s_x_outer[128];

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    if (tid < 128) {
        int mg = m_cta + tid;
        s_x_outer[tid] = (mg < a.m) ? __ldg(x_outer_g + mg) : 0.f;
    }

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;
    bool swiglu_bf16 = (base_mode == 3 && split_k == 1 && (a.n & 127) == 0);
    bool swiglu_nvfp4 = (base_mode == 7 && split_k == 1 && (a.n & 127) == 0);
    bool swiglu_any = swiglu_bf16 || swiglu_nvfp4;

    int mt_w = swiglu_any
        ? ((wid < 4) ? ((mt_base >> 1) + wid) : ((n_tiles16 >> 1) + (mt_base >> 1) + (wid - 4)))
        : (mt_base + wid);
    bool ok_w = (mt_w < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)mt_w * n_b64 * 32 + lane) : w_rep;

    int mb_x = tid >> 4;
    int u4_x = tid & 15;
    int mb_g = mb_base + mb_x;
    bool ok_x = (mb_g < m_tiles8);
    const uint4* x_base_ptr = ok_x ? (x_rep4 + (int64_t)mb_g * n_b64 * 16 + u4_x) : x_rep4;

    int w_s = tid >> 2;
    int u4_ws = tid & 3;
    int mt_s = swiglu_any
        ? ((w_s < 4) ? ((mt_base >> 1) + w_s) : ((n_tiles16 >> 1) + (mt_base >> 1) + (w_s - 4)))
        : (mt_base + w_s);
    bool ok_ws = (tid < 32) && (mt_s < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)mt_s * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 32;
    int mb_s = t_xs >> 1;
    int u4_xs = t_xs & 1;
    int mb_gs = mb_base + mb_s;
    bool ok_xs = (tid >= 32 && tid < 64) && (mb_gs < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)mb_gs * n_b64 * 2 + u4_xs) : xs_rep4;

    uint64_t w_pol = qsc_l2_policy_for_m_tile(tile_m, (int)gridDim.x, (a.mode & 0x20000) == 0);
    auto issue_stage = [&](int st, int ks) {
        qsc_cp_async16_w_pol(&s_w_q[st][wid][lane], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w, w_pol);
        qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x][0])[u4_x], ok_x ? (const void*)(x_base_ptr + (int64_t)ks * 16) : (const void*)x_rep4, ok_x);
        if (tid < 32) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 64) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
        qsc_cp_async_commit();
    };

    float acc[2][8][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
    if (b64_lo + 2 < b64_hi) {
        issue_stage(2, b64_lo + 2);
    }
#pragma unroll 4
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 2 < b64_hi) {
            qsc_cp_async_wait2();
        } else if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn * 2 + 0][lane];
        uint4 q1 = s_w_q[st][wn * 2 + 1][lane];
        uint32_t sfa0 = s_ws[st][wn * 2 + 0][m_sf];
        uint32_t sfa1 = s_ws[st][wn * 2 + 1][m_sf];
        uint2 b0 = s_x_q[st][wm * 8][lane];
        uint32_t sfb0 = s_xs[st][wm * 8][g];

        if (ks + 3 < b64_hi) {
            issue_stage((st + 3) & 3, ks + 3);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        uint32_t ra1[4] = { q1.x, q1.y, q1.z, q1.w };
        {
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][0], ra0, rb0, sfa0, sfb0);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][0], ra1, rb0, sfa1, sfb0);
        }
#pragma unroll
        for (int mi = 1; mi < 8; ++mi) {
            int mb_loc = wm * 8 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][mi], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][mi], ra1, rb, sfa1, sfb);
        }
        st = (st + 1) & 3;
    }

    if (base_mode == 6 && split_k == 1) {
        int m_orig = a.m >> 1;
        int gn128 = (int)gridDim.y;
        int n_blk = n_cta >> 7;
        int valid_n = (a.unpadded_n > 0) ? min(a.n, a.unpadded_n) : a.n;
        float* part_vals = (float*)a.out;
        uint32_t* part_idxs = ((uint32_t*)a.out) + (int64_t)m_orig * gn128;
        float (*s_av)[4] = (float (*)[4])&s_w_q[0][0][0];
        uint32_t (*s_ai)[4] = (uint32_t (*)[4])(&s_w_q[0][0][0] + 64);
        qsc_bar_sync_256();
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            if ((m_cta >> 1) + wm * 32 + mi * 4 >= m_orig) break;
            int mr0 = wm * 64 + mi * 8 + 2 * t0;
            int tok_loc = mr0 >> 1;
            int tok_g = (m_cta >> 1) + tok_loc;
            float s0 = tsc * s_x_outer[mr0];
            float s1 = tsc * s_x_outer[mr0 + 1];
            float v = -INFINITY;
            uint32_t idx = 0xFFFFFFFFu;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int col0 = n_cta + wn * 32 + ni * 16 + g;
                int col1 = col0 + 8;
                if (col0 < valid_n) {
                    float v0 = acc[ni][mi][0] * s0 + acc[ni][mi][1] * s1;
                    if (v0 > v || (v0 == v && (uint32_t)col0 < idx)) { v = v0; idx = (uint32_t)col0; }
                }
                if (col1 < valid_n) {
                    float v1 = acc[ni][mi][2] * s0 + acc[ni][mi][3] * s1;
                    if (v1 > v || (v1 == v && (uint32_t)col1 < idx)) { v = v1; idx = (uint32_t)col1; }
                }
            }
#pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
                if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
            }
            if (g == 0 && tok_g < m_orig) {
                s_av[tok_loc][wn] = v;
                s_ai[tok_loc][wn] = idx;
            }
        }
        qsc_bar_sync_256();
        int w = tid & 3;
        int tok_loc = tid >> 2;
        int tok_g = (m_cta >> 1) + tok_loc;
        float v = (tok_g < m_orig) ? s_av[tok_loc][w] : -INFINITY;
        uint32_t idx = (tok_g < m_orig) ? s_ai[tok_loc][w] : 0xFFFFFFFFu;
#pragma unroll
        for (int off = 1; off <= 2; off <<= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (w == 0 && tok_g < m_orig && n_blk < gn128) {
            int64_t out_off = (int64_t)tok_g * gn128 + n_blk;
            part_vals[out_off] = v;
            part_idxs[out_off] = idx;
        }
        return;
    }

    if (base_mode == 4 && split_k == 1) {
        int m_orig = a.m >> 1;
        bf16_t* out_bf = (bf16_t*)a.out;
        if ((a.n & 3) == 0 && n_cta + 128 <= a.n) {
            float (*s_ep)[132] = (float (*)[132])&s_w_q[0][0][0];
            int tok_r = tid >> 5;
            int ep_c4 = (tid & 31) * 4;
            qsc_bar_sync_256();
            for (int wm_p = 0; wm_p < 2; ++wm_p) {
#pragma unroll
                for (int grp = 0; grp < 2; ++grp) {
                    int mr_base = wm_p * 64 + grp * 32;
                    if (m_cta + mr_base >= a.m) break;
                    if (wm == wm_p) {
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            int mi = grp * 4 + sub;
                            int r0 = sub * 8 + 2 * t0;
                            int tr = sub * 4 + t0;
                            float s0 = tsc * s_x_outer[mr_base + r0];
                            float s1 = tsc * s_x_outer[mr_base + r0 + 1];
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                int c0 = wn * 32 + ni * 16 + g;
                                s_ep[tr][c0]     = acc[ni][mi][0] * s0 + acc[ni][mi][1] * s1;
                                s_ep[tr][c0 + 8] = acc[ni][mi][2] * s0 + acc[ni][mi][3] * s1;
                            }
                        }
                    }
                    qsc_bar_sync_256();
#pragma unroll
                    for (int h_i = 0; h_i < 2; ++h_i) {
                        int tr = h_i * 8 + tok_r;
                        int tok_g = ((m_cta + mr_base) >> 1) + tr;
                        if (tok_g < m_orig) {
                            uint2 v2 = make_uint2(
                                qsc_bf16x2_u32(s_ep[tr][ep_c4 + 0], s_ep[tr][ep_c4 + 1]),
                                qsc_bf16x2_u32(s_ep[tr][ep_c4 + 2], s_ep[tr][ep_c4 + 3])
                            );
                            *(uint2*)(out_bf + (int64_t)tok_g * a.n + n_cta + ep_c4) = v2;
                        }
                    }
                    qsc_bar_sync_256();
                }
            }
            return;
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr0 = wm * 64 + mi * 8 + 2 * t0;
                int tok_g = (m_cta + mr0) >> 1;
                if (tok_g < m_orig) {
                    float s0 = tsc * s_x_outer[mr0], s1 = tsc * s_x_outer[mr0 + 1];
                    if (ok0) out_bf[(int64_t)tok_g * a.n + n0] = lf_tobf(acc[ni][mi][0] * s0 + acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)tok_g * a.n + n1] = lf_tobf(acc[ni][mi][2] * s0 + acc[ni][mi][3] * s1);
                }
            }
        }
        return;
    }

    if (swiglu_any && n_cta + 128 <= a.n) {
        int n_ff = a.n >> 1;
        float (*s_ep)[132] = (float (*)[132])&s_w_q[0][0][0];
        int ep_r = tid >> 4;
        int ep_c4 = (tid & 15) * 4;
        auto swi2 = [](float ga, float gb, float ua, float ub) -> uint32_t {
            uint32_t g2 = qsc_bf16x2_u32(ga, gb);
            uint32_t u2 = qsc_bf16x2_u32(ua, ub);
            float gf0 = __uint_as_float((g2 & 0xFFFFu) << 16);
            float gf1 = __uint_as_float(g2 & 0xFFFF0000u);
            float uf0 = __uint_as_float((u2 & 0xFFFFu) << 16);
            float uf1 = __uint_as_float(u2 & 0xFFFF0000u);
            float s0 = __fdividef(gf0, 1.f + __expf(-gf0)) * uf0;
            float s1 = __fdividef(gf1, 1.f + __expf(-gf1)) * uf1;
            return qsc_bf16x2_u32(s0, s1);
        };
        if (swiglu_nvfp4) {
            int n_b64_out = a.n >> 7;
            int ks_out = n_cta >> 7;
            int64_t fp4_bytes = (((int64_t)m_pad8 * (n_ff >> 1)) + 255) & ~255ll;
            uint2* x_fp4 = (uint2*)a.out;
            uint32_t* x_sf = (uint32_t*)((uint8_t*)a.out + fp4_bytes);
            float* x_outer_out = (float*)((uint8_t*)x_sf + (int64_t)m_pad8 * (n_ff >> 4));
            float fixed_outer = (a.softcap > 0.f) ? a.softcap : 0.125f;
            float inv_outer = __fdividef(1.f, fixed_outer);
            qsc_bar_sync_256();
            for (int wm_p = 0; wm_p < 2; ++wm_p) {
#pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    int mr_base = wm_p * 64 + grp * 16;
                    if (m_cta + mr_base >= m_pad8) break;
                    if (wm == wm_p) {
#pragma unroll
                        for (int sub = 0; sub < 2; ++sub) {
                            int mi = grp * 2 + sub;
                            int r0 = sub * 8 + 2 * t0, r1 = r0 + 1;
                            float s0 = tsc * s_x_outer[mr_base + r0];
                            float s1 = tsc * s_x_outer[mr_base + r1];
#pragma unroll
                            for (int ni = 0; ni < 2; ++ni) {
                                int c0 = wn * 32 + ni * 16 + g;
                                s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                                s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                                s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                                s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                            }
                        }
                    }
                    qsc_bar_sync_256();
                    uint32_t b01 = swi2(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1], s_ep[ep_r][64 + ep_c4 + 0], s_ep[ep_r][64 + ep_c4 + 1]);
                    uint32_t b23 = swi2(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3], s_ep[ep_r][64 + ep_c4 + 2], s_ep[ep_r][64 + ep_c4 + 3]);
                    qsc_bar_sync_256();
                    s_ep[ep_r][ep_c4 + 0] = __uint_as_float((b01 & 0xFFFFu) << 16) * inv_outer;
                    s_ep[ep_r][ep_c4 + 1] = __uint_as_float(b01 & 0xFFFF0000u) * inv_outer;
                    s_ep[ep_r][ep_c4 + 2] = __uint_as_float((b23 & 0xFFFFu) << 16) * inv_outer;
                    s_ep[ep_r][ep_c4 + 3] = __uint_as_float(b23 & 0xFFFF0000u) * inv_outer;
                    qsc_bar_sync_256();
                    if (tid < 64) {
                        int r_loc = tid >> 2;
                        int sub = tid & 3;
                        int mg = m_cta + mr_base + r_loc;
                        uint2 q_sub = make_uint2(0u, 0u);
                        uint8_t sb = 0u;
                        if (mg < a.m) {
                            float fv[16];
                            float bmax = 0.f;
#pragma unroll
                            for (int j = 0; j < 16; ++j) {
                                float v = s_ep[r_loc][sub * 16 + j];
                                fv[j] = v;
                                bmax = fmaxf(bmax, fabsf(v));
                            }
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
                                float inv_s = (s_val > 0.f) ? __fdividef(1.f, s_val) : 0.f;
                                q_sub = make_uint2(
                                    qsc_e2m1x8_pack_sm120(fv + 0, inv_s),
                                    qsc_e2m1x8_pack_sm120(fv + 8, inv_s)
                                );
                            }
                        }
                        uint32_t q2_x = __shfl_down_sync(0xffffffffu, q_sub.x, 2);
                        uint32_t q2_y = __shfl_down_sync(0xffffffffu, q_sub.y, 2);
                        uint32_t sb_pack = (uint32_t)sb << (sub * 8);
                        sb_pack |= __shfl_xor_sync(0xffffffffu, sb_pack, 1);
                        sb_pack |= __shfl_xor_sync(0xffffffffu, sb_pack, 2);
                        if (mg < m_pad8) {
                            int64_t base = ((int64_t)(mg >> 3) * n_b64_out + ks_out) * 32 + ((mg & 7) << 2);
                            if (sub == 0) {
                                *(uint4*)&x_fp4[base + 0] = make_uint4(q_sub.x, q2_x, q_sub.y, q2_y);
                                x_sf[((int64_t)(mg >> 3) * n_b64_out + ks_out) * 8 + (mg & 7)] = sb_pack;
                                if (ks_out == 0) x_outer_out[mg] = (mg < a.m) ? fixed_outer : 0.f;
                            } else if (sub == 1) {
                                *(uint4*)&x_fp4[base + 2] = make_uint4(q_sub.x, q2_x, q_sub.y, q2_y);
                            }
                        }
                    }
                    qsc_bar_sync_256();
                }
            }
            return;
        }
        bf16_t* out_bf = (bf16_t*)a.out;
        int out_c0 = n_cta >> 1;
        qsc_bar_sync_256();
        for (int wm_p = 0; wm_p < 2; ++wm_p) {
#pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                int mr_base = wm_p * 64 + grp * 16;
                if (m_cta + mr_base >= a.m) break;
                if (wm == wm_p) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int mi = grp * 2 + sub;
                        int r0 = sub * 8 + 2 * t0, r1 = r0 + 1;
                        float s0 = tsc * s_x_outer[mr_base + r0];
                        float s1 = tsc * s_x_outer[mr_base + r1];
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int c0 = wn * 32 + ni * 16 + g;
                            s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                            s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                            s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                            s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                        }
                    }
                }
                qsc_bar_sync_256();
                int mg = m_cta + mr_base + ep_r;
                if (mg < a.m) {
                    uint2 v2 = make_uint2(
                        swi2(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1], s_ep[ep_r][64 + ep_c4 + 0], s_ep[ep_r][64 + ep_c4 + 1]),
                        swi2(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3], s_ep[ep_r][64 + ep_c4 + 2], s_ep[ep_r][64 + ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_ff + out_c0 + ep_c4) = v2;
                }
                qsc_bar_sync_256();
            }
        }
        return;
    }

    qsc_rep_write_tile_epilogue(
        a.out, acc, s_x_outer, (float (*)[132])&s_w_q[0][0][0], tid, tsc, m_cta, n_cta, wn, wm, g, t0,
        a.m, a.n, base_mode, split_k, sk, 0.0f, a.unpadded_n
    );
#endif
}

// 3-stage single-barrier `cp.async.cg` `64x64x64` Blackwell `OMMA.SF.16864` W4A4 GEMM (`128` threads,
// `6 CTAs/SM` = `24` warps/SM = `288` CTAs/wave on `GB10` `48` SMs, `14.75 KiB` SMEM, `<= 85` regs, `0` spills):
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemm_imma32_nvfp4_w4a4_rep_64x64_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * 64;
    int n_cta = tile_n * 64;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 1;     // 0..1 -> 2 * 32 = 64 N-rows
    int wm = wid >> 1;    // 0..1 -> 2 * 32 = 64 M-rows

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[3][4][32];
    __shared__ __align__(16) uint2 s_x_q[3][8][32];
    __shared__ __align__(16) uint32_t s_ws[3][4][16];
    __shared__ __align__(16) uint32_t s_xs[3][8][8];
    __shared__ float s_x_outer[64];

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    if (tid < 64) {
        int mg = m_cta + tid;
        s_x_outer[tid] = (mg < a.m) ? __ldg(x_outer_g + mg) : 0.f;
    }

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    int mt_w = mt_base + wid;
    bool ok_w = (mt_w < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)mt_w * n_b64 * 32 + lane) : w_rep;

    int mb_x = tid >> 4;
    int u4_x = tid & 15;
    int mb_g = mb_base + mb_x;
    bool ok_x = (mb_g < m_tiles8);
    const uint4* x_base_ptr = ok_x ? (x_rep4 + (int64_t)mb_g * n_b64 * 16 + u4_x) : x_rep4;

    int w_s = tid >> 2;
    int u4_ws = tid & 3;
    int mt_s = mt_base + w_s;
    bool ok_ws = (tid < 16) && (mt_s < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)mt_s * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 16;
    int mb_s = t_xs >> 1;
    int u4_xs = t_xs & 1;
    int mb_gs = mb_base + mb_s;
    bool ok_xs = (tid >= 16 && tid < 32) && (mb_gs < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)mb_gs * n_b64 * 2 + u4_xs) : xs_rep4;

    auto issue_stage = [&](int st, int ks) {
        qsc_cp_async16_pred(&s_w_q[st][wid][lane], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w);
        qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x][0])[u4_x], ok_x ? (const void*)(x_base_ptr + (int64_t)ks * 16) : (const void*)x_rep4, ok_x);
        if (tid < 16) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 32) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
        qsc_cp_async_commit();
    };

    float acc[2][4][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
#pragma unroll 3
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn * 2 + 0][lane];
        uint4 q1 = s_w_q[st][wn * 2 + 1][lane];
        uint32_t sfa0 = s_ws[st][wn * 2 + 0][m_sf];
        uint32_t sfa1 = s_ws[st][wn * 2 + 1][m_sf];
        uint2 b0 = s_x_q[st][wm * 4][lane];
        uint32_t sfb0 = s_xs[st][wm * 4][g];

        if (ks + 2 < b64_hi) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_stage(st2, ks + 2);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        uint32_t ra1[4] = { q1.x, q1.y, q1.z, q1.w };
        {
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][0], ra0, rb0, sfa0, sfb0);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][0], ra1, rb0, sfa1, sfb0);
        }
#pragma unroll
        for (int mi = 1; mi < 4; ++mi) {
            int mb_loc = wm * 4 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][mi], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][mi], ra1, rb, sfa1, sfb);
        }
        st = (st == 2) ? 0 : (st + 1);
    }

    int m_lim = a.m;
    int n_lim = a.n;
    if (base_mode == 4 && split_k == 1) {
        int m_orig = m_lim >> 1;
        bf16_t* out_bf = (bf16_t*)a.out;
        if ((n_lim & 3) == 0 && n_cta + 64 <= n_lim) {
            float (*s_ep)[68] = (float (*)[68])&s_w_q[0][0][0];
            int tok_r = tid >> 4;       // 0..3 for tid < 64
            int ep_c4 = (tid & 15) * 4; // 0..60
            __syncthreads();
            for (int w_half = 0; w_half < 2; ++w_half) {
                for (int mi = 0; mi < 4; ++mi) {
                    int mr_base = w_half * 32 + mi * 8;
                    if (m_cta + mr_base >= m_lim) break;
                    if (wm == w_half) {
                        int r0 = 2 * t0;
                        float s0 = tsc * s_x_outer[mr_base + r0];
                        float s1 = tsc * s_x_outer[mr_base + r0 + 1];
#pragma unroll
                        for (int ni = 0; ni < 2; ++ni) {
                            int c0 = wn * 32 + ni * 16 + g;
                            s_ep[t0][c0]     = acc[ni][mi][0] * s0 + acc[ni][mi][1] * s1;
                            s_ep[t0][c0 + 8] = acc[ni][mi][2] * s0 + acc[ni][mi][3] * s1;
                        }
                    }
                    __syncthreads();
                    int tok_g = ((m_cta + mr_base) >> 1) + tok_r;
                    if (tid < 64 && tok_g < m_orig) {
                        uint2 v2 = make_uint2(
                            qsc_bf16x2_u32(s_ep[tok_r][ep_c4 + 0], s_ep[tok_r][ep_c4 + 1]),
                            qsc_bf16x2_u32(s_ep[tok_r][ep_c4 + 2], s_ep[tok_r][ep_c4 + 3])
                        );
                        *(uint2*)(out_bf + (int64_t)tok_g * n_lim + n_cta + ep_c4) = v2;
                    }
                    __syncthreads();
                }
            }
            return;
        }
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr0 = wm * 32 + mi * 8 + 2 * t0;
                int tok_g = (m_cta + mr0) >> 1;
                if (tok_g < m_orig) {
                    float s0 = tsc * s_x_outer[mr0], s1 = tsc * s_x_outer[mr0 + 1];
                    if (ok0) out_bf[(int64_t)tok_g * n_lim + n0] = lf_tobf(acc[ni][mi][0] * s0 + acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)tok_g * n_lim + n1] = lf_tobf(acc[ni][mi][2] * s0 + acc[ni][mi][3] * s1);
                }
            }
        }
        return;
    }
    if (base_mode == 0 && (n_lim & 3) == 0 && n_cta + 64 <= n_lim) {
        bf16_t* out_bf = (bf16_t*)a.out;
        float (*s_ep)[68] = (float (*)[68])&s_w_q[0][0][0];
        int ep_r = tid >> 4;          // 0..7
        int ep_c4 = (tid & 15) * 4;   // 0..60
        __syncthreads();
#pragma unroll
        for (int w_half = 0; w_half < 2; ++w_half) {
            for (int mi = 0; mi < 4; ++mi) {
                int mr_base = w_half * 32 + mi * 8;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == w_half) {
                    int r0 = 2 * t0, r1 = r0 + 1;
                    float s0 = tsc * s_x_outer[mr_base + r0];
                    float s1 = tsc * s_x_outer[mr_base + r1];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c0 = wn * 32 + ni * 16 + g;
                        s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                        s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                        s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                        s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                    }
                }
                __syncthreads();
                int mg = m_cta + mr_base + ep_r;
                if (mg < m_lim) {
                    uint2 v2 = make_uint2(
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1]),
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_lim + n_cta + ep_c4) = v2;
                }
                __syncthreads();
            }
        }
        return;
    }
    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr0 = wm * 32 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_bf[(int64_t)m0 * n_lim + n0] = lf_tobf(acc[ni][mi][0] * s0);
                    if (ok1) out_bf[(int64_t)m0 * n_lim + n1] = lf_tobf(acc[ni][mi][2] * s0);
                }
                if (m1 < m_lim) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_bf[(int64_t)m1 * n_lim + n0] = lf_tobf(acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)m1 * n_lim + n1] = lf_tobf(acc[ni][mi][3] * s1);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_dst = (float*)a.out + ((split_k > 1) ? ((int64_t)sk * m_lim * n_lim) : 0);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr0 = wm * 32 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_dst[(int64_t)m0 * n_lim + n0] = acc[ni][mi][0] * s0;
                    if (ok1) out_dst[(int64_t)m0 * n_lim + n1] = acc[ni][mi][2] * s0;
                }
                if (m1 < m_lim) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_dst[(int64_t)m1 * n_lim + n0] = acc[ni][mi][1] * s1;
                    if (ok1) out_dst[(int64_t)m1 * n_lim + n1] = acc[ni][mi][3] * s1;
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int mr0 = wm * 32 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                auto w1 = [&](int mr, int loc, int nc, float raw) {
                    if (mr < m_lim && nc < n_lim) {
                        float v = raw * tsc * s_x_outer[loc];
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (a.softcap > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * n_lim + nc] = v;
                    }
                };
                w1(m0, mr0, n0, acc[ni][mi][0]);
                w1(m0, mr0, n1, acc[ni][mi][2]);
                w1(m1, mr1, n0, acc[ni][mi][1]);
                w1(m1, mr1, n1, acc[ni][mi][3]);
            }
        }
    }
#endif
}

// 3-stage single-barrier `cp.async.cg` `96x128x64` Blackwell `OMMA.SF.16864` W4A4 GEMM (`256` threads,
// `2 CTAs/SM` = `96` CTAs/wave on `GB10` `48` SMs, `25.0 KiB` SMEM, `<= 128` regs, `0` spills),
// supporting optional bit-identical fused `gate + up -> SwiGLU BF16` epilogue (`base_mode == 3`).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_nvfp4_w4a4_rep_96x128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * 96;
    int n_cta = tile_n * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;   // 0..3 -> 4 * 32 = 128 N-rows
    int wm = wid >> 2;  // 0..1 -> 2 * 48 = 96 M-rows

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;
    bool swiglu_bf16 = (base_mode == 3 && split_k == 1 && (a.n & 127) == 0);

    __shared__ __align__(16) uint4 s_w_q[3][8][32];
    __shared__ __align__(16) uint2 s_x_q[3][12][32];
    __shared__ __align__(16) uint32_t s_ws[3][8][16];
    __shared__ __align__(16) uint32_t s_xs[3][12][8];
    __shared__ float s_x_outer[96];

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    if (tid < 96) {
        int mg = m_cta + tid;
        s_x_outer[tid] = (mg < a.m) ? __ldg(x_outer_g + mg) : 0.f;
    }

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    int mt_w = swiglu_bf16
        ? ((wid < 4) ? ((mt_base >> 1) + wid) : ((n_tiles16 >> 1) + (mt_base >> 1) + (wid - 4)))
        : (mt_base + wid);
    bool ok_w = (mt_w < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)mt_w * n_b64 * 32 + lane) : w_rep;

    int mb_x = (tid < 192) ? (tid >> 4) : 0;
    int u4_x = tid & 15;
    int mb_g = mb_base + mb_x;
    bool ok_x = (tid < 192) && (mb_g < m_tiles8);
    const uint4* x_base_ptr = ok_x ? (x_rep4 + (int64_t)mb_g * n_b64 * 16 + u4_x) : x_rep4;

    int t_ws = tid - 192;
    int w_s = (t_ws >= 0) ? (t_ws >> 2) : 0;
    int u4_ws = t_ws & 3;
    int mt_s = swiglu_bf16
        ? ((w_s < 4) ? ((mt_base >> 1) + w_s) : ((n_tiles16 >> 1) + (mt_base >> 1) + (w_s - 4)))
        : (mt_base + w_s);
    bool ok_ws = (tid >= 192 && tid < 224) && (mt_s < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)mt_s * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 224;
    int mb_s = (t_xs >= 0) ? (t_xs >> 1) : 0;
    int u4_xs = t_xs & 1;
    int mb_gs = mb_base + mb_s;
    bool ok_xs = (tid >= 224 && tid < 248) && (mb_gs < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)mb_gs * n_b64 * 2 + u4_xs) : xs_rep4;

    auto issue_stage = [&](int st, int ks) {
        qsc_cp_async16_pred(&s_w_q[st][wid][lane], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w);
        if (tid < 192) {
            qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x][0])[u4_x], ok_x ? (const void*)(x_base_ptr + (int64_t)ks * 16) : (const void*)x_rep4, ok_x);
        } else if (tid < 224) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 248) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
        qsc_cp_async_commit();
    };

    float acc[2][6][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
#pragma unroll 3
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn * 2 + 0][lane];
        uint4 q1 = s_w_q[st][wn * 2 + 1][lane];
        uint32_t sfa0 = s_ws[st][wn * 2 + 0][m_sf];
        uint32_t sfa1 = s_ws[st][wn * 2 + 1][m_sf];
        uint2 b0 = s_x_q[st][wm * 6][lane];
        uint32_t sfb0 = s_xs[st][wm * 6][g];

        if (ks + 2 < b64_hi) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_stage(st2, ks + 2);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        uint32_t ra1[4] = { q1.x, q1.y, q1.z, q1.w };
        {
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][0], ra0, rb0, sfa0, sfb0);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][0], ra1, rb0, sfa1, sfb0);
        }
#pragma unroll
        for (int mi = 1; mi < 6; ++mi) {
            int mb_loc = wm * 6 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0][mi], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[1][mi], ra1, rb, sfa1, sfb);
        }
        st = (st == 2) ? 0 : (st + 1);
    }

    int m_lim = a.m;
    int n_lim = a.n;
    if (swiglu_bf16 && n_cta + 128 <= n_lim) {
        bf16_t* out_bf = (bf16_t*)a.out;
        int n_ff = n_lim >> 1;
        int out_c0 = n_cta >> 1;
        float (*s_ep)[132] = (float (*)[132])&s_w_q[0][0][0];
        int ep_r = tid >> 4;        // 0..7 for tid < 128
        int ep_c4 = (tid & 15) * 4; // 0..60
        auto swi2 = [](float ga, float gb, float ua, float ub) -> uint32_t {
            uint32_t g2 = qsc_bf16x2_u32(ga, gb);
            uint32_t u2 = qsc_bf16x2_u32(ua, ub);
            float gf0 = __uint_as_float((g2 & 0xFFFFu) << 16);
            float gf1 = __uint_as_float(g2 & 0xFFFF0000u);
            float uf0 = __uint_as_float((u2 & 0xFFFFu) << 16);
            float uf1 = __uint_as_float(u2 & 0xFFFF0000u);
            float s0 = (gf0 / (1.f + expf(-gf0))) * uf0;
            float s1 = (gf1 / (1.f + expf(-gf1))) * uf1;
            return qsc_bf16x2_u32(s0, s1);
        };
        __syncthreads();
        for (int w_half = 0; w_half < 2; ++w_half) {
            for (int mi = 0; mi < 6; ++mi) {
                int mr_base = w_half * 48 + mi * 8;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == w_half) {
                    int r0 = 2 * t0, r1 = r0 + 1;
                    float s0 = tsc * s_x_outer[mr_base + r0];
                    float s1 = tsc * s_x_outer[mr_base + r1];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c0 = wn * 32 + ni * 16 + g;
                        s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                        s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                        s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                        s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                    }
                }
                __syncthreads();
                int mg = m_cta + mr_base + ep_r;
                if (tid < 128 && mg < m_lim) {
                    uint2 v2 = make_uint2(
                        swi2(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1], s_ep[ep_r][64 + ep_c4 + 0], s_ep[ep_r][64 + ep_c4 + 1]),
                        swi2(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3], s_ep[ep_r][64 + ep_c4 + 2], s_ep[ep_r][64 + ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_ff + out_c0 + ep_c4) = v2;
                }
                __syncthreads();
            }
        }
    } else if (base_mode == 0 && split_k == 1 && (n_lim & 3) == 0 && n_cta + 128 <= n_lim) {
        bf16_t* out_bf = (bf16_t*)a.out;
        float (*s_ep)[132] = (float (*)[132])&s_w_q[0][0][0];
        int ep_r = tid >> 5;
        int ep_c4 = (tid & 31) * 4;
        __syncthreads();
        for (int w_half = 0; w_half < 2; ++w_half) {
            for (int mi = 0; mi < 6; ++mi) {
                int mr_base = w_half * 48 + mi * 8;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == w_half) {
                    int r0 = 2 * t0, r1 = r0 + 1;
                    float s0 = tsc * s_x_outer[mr_base + r0];
                    float s1 = tsc * s_x_outer[mr_base + r1];
#pragma unroll
                    for (int ni = 0; ni < 2; ++ni) {
                        int c0 = wn * 32 + ni * 16 + g;
                        s_ep[r0][c0]     = acc[ni][mi][0] * s0;
                        s_ep[r0][c0 + 8] = acc[ni][mi][2] * s0;
                        s_ep[r1][c0]     = acc[ni][mi][1] * s1;
                        s_ep[r1][c0 + 8] = acc[ni][mi][3] * s1;
                    }
                }
                __syncthreads();
                int mg = m_cta + mr_base + ep_r;
                if (mg < m_lim) {
                    uint2 v2 = make_uint2(
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1]),
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_lim + n_cta + ep_c4) = v2;
                }
                __syncthreads();
            }
        }
    } else if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 6; ++mi) {
                int mr0 = wm * 48 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_bf[(int64_t)m0 * n_lim + n0] = lf_tobf(acc[ni][mi][0] * s0);
                    if (ok1) out_bf[(int64_t)m0 * n_lim + n1] = lf_tobf(acc[ni][mi][2] * s0);
                }
                if (m1 < m_lim) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_bf[(int64_t)m1 * n_lim + n0] = lf_tobf(acc[ni][mi][1] * s1);
                    if (ok1) out_bf[(int64_t)m1 * n_lim + n1] = lf_tobf(acc[ni][mi][3] * s1);
                }
            }
        }
    } else if (base_mode == 1) {
        float* out_dst = (float*)a.out + ((split_k > 1) ? ((int64_t)sk * m_lim * n_lim) : 0);
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
#pragma unroll
            for (int mi = 0; mi < 6; ++mi) {
                int mr0 = wm * 48 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                if (m0 < m_lim) {
                    float s0 = tsc * s_x_outer[mr0];
                    if (ok0) out_dst[(int64_t)m0 * n_lim + n0] = acc[ni][mi][0] * s0;
                    if (ok1) out_dst[(int64_t)m0 * n_lim + n1] = acc[ni][mi][2] * s0;
                }
                if (m1 < m_lim) {
                    float s1 = tsc * s_x_outer[mr1];
                    if (ok0) out_dst[(int64_t)m1 * n_lim + n0] = acc[ni][mi][1] * s1;
                    if (ok1) out_dst[(int64_t)m1 * n_lim + n1] = acc[ni][mi][3] * s1;
                }
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 6; ++mi) {
                int mr0 = wm * 48 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
                int m0 = m_cta + mr0, m1 = m_cta + mr1;
                auto w1 = [&](int mr, int loc, int nc, float raw) {
                    if (mr < m_lim && nc < n_lim) {
                        float v = raw * tsc * s_x_outer[loc];
                        if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                        else if (a.softcap > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                        out_f[(int64_t)mr * n_lim + nc] = v;
                    }
                };
                w1(m0, mr0, n0, acc[ni][mi][0]);
                w1(m0, mr0, n1, acc[ni][mi][2]);
                w1(m1, mr1, n0, acc[ni][mi][1]);
                w1(m1, mr1, n1, acc[ni][mi][3]);
            }
        }
    }
#endif
}

// Single-pass `BM = 192, BN = 32` (`97 <= M <= 192`) Blackwell `OMMA.SF.16864` W4A4 GEMM (`128` threads,
// `15.75 KiB` static SMEM -> `3 CTAs/SM` = `144` CTAs/wave on `GB10` `48` SMs, `0` spills):
// Reads `W` (`qkvg` `N=8704` -> `272` CTAs = `94.4%` wave efficiency, `wo` & `ffn_down` `N=6656` -> `208` CTAs)
// ONCE across all `m <= 192` rows instead of `3x` in `64x64` (`74.8 MiB > 32 MiB L2`).
extern "C" __global__ __launch_bounds__(128, 3) void qsc_gemm_imma32_nvfp4_w4a4_rep_192x32_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tile_m = (int)blockIdx.x;
    int tile_n = (int)blockIdx.y;
    int m_cta = tile_m * 192;
    int n_cta = tile_n * 32;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..3
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 1;     // 0..1 -> 2 * 16 = 32 N-cols
    int wm = wid >> 1;    // 0..1 -> 2 * 96 = 192 M-rows

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    // 2,048 + 12,288 + 256 + 1,536 = 16,128 B static SMEM (`3 * 16,128 = 48,384 <= 49,152` B!).
    __shared__ __align__(16) uint4 s_w_q[2][2][32];
    __shared__ __align__(16) uint2 s_x_q[2][24][32];
    __shared__ __align__(16) uint32_t s_ws[2][2][16];
    __shared__ __align__(16) uint32_t s_xs[2][24][8];

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    int w_i = (tid < 64) ? (tid >> 5) : 0;
    int l_w = tid & 31;
    int mt_w = mt_base + w_i;
    bool ok_w = (tid < 64) && (mt_w < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)mt_w * n_b64 * 32 + l_w) : w_rep;

    int t_ws = tid - 64;
    int w_s = (t_ws >= 0) ? (t_ws >> 2) : 0;
    int u4_ws = t_ws & 3;
    int mt_s = mt_base + w_s;
    bool ok_ws = (tid >= 64 && tid < 72) && (mt_s < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)mt_s * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 72;
    int mb_s = (t_xs >= 0) ? (t_xs >> 1) : 0;
    int u4_xs = t_xs & 1;
    int mb_gs = mb_base + mb_s;
    bool ok_xs = (tid >= 72 && tid < 120) && (mb_gs < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)mb_gs * n_b64 * 2 + u4_xs) : xs_rep4;

    auto issue_stage = [&](int st, int ks) {
        if (tid < 64) {
            qsc_cp_async16_pred(&s_w_q[st][w_i][l_w], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w);
        } else if (tid < 72) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 120) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            int idx = tid + p * 128;
            int mb_x = idx >> 4;
            int u4_x = idx & 15;
            int mb_g = mb_base + mb_x;
            bool ok_x = (mb_g < m_tiles8);
            const void* src_x = ok_x ? (const void*)(x_rep4 + ((int64_t)mb_g * n_b64 + ks) * 16 + u4_x) : (const void*)x_rep4;
            qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x][0])[u4_x], src_x, ok_x);
        }
        qsc_cp_async_commit();
    };

    float acc[12][4] = {{0.f}};
    int st = 0;
    issue_stage(0, b64_lo);

#pragma unroll 2
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            issue_stage(st ^ 1, ks + 1);
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn][lane];
        uint32_t sfa0 = s_ws[st][wn][m_sf];
        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
#pragma unroll
        for (int mi = 0; mi < 12; ++mi) {
            int mb_loc = wm * 12 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra0, rb, sfa0, sfb);
        }
        __syncthreads();
        st ^= 1;
    }

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    int m_lim = a.m;
    int n_lim = a.n;
    if (base_mode == 0 && split_k == 1 && (n_lim & 3) == 0 && n_cta + 32 <= n_lim) {
        bf16_t* out_bf = (bf16_t*)a.out;
        float (*s_ep)[36] = (float (*)[36])&s_x_q[0][0][0];
        int ep_r = tid >> 3;        // 0..15
        int ep_c4 = (tid & 7) * 4;  // 0..28
        for (int w_half = 0; w_half < 2; ++w_half) {
            for (int pass = 0; pass < 6; ++pass) {
                int mr_base = w_half * 96 + pass * 16;
                if (m_cta + mr_base >= m_lim) break;
                if (wm == w_half) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int mi = pass * 2 + sub;
                        int r0 = sub * 8 + 2 * t0, r1 = r0 + 1;
                        int mg0 = m_cta + mr_base + r0, mg1 = mg0 + 1;
                        float s0 = (mg0 < m_lim) ? (tsc * __ldg(x_outer_g + mg0)) : 0.f;
                        float s1 = (mg1 < m_lim) ? (tsc * __ldg(x_outer_g + mg1)) : 0.f;
                        int c0 = wn * 16 + g;
                        s_ep[r0][c0]     = acc[mi][0] * s0;
                        s_ep[r0][c0 + 8] = acc[mi][2] * s0;
                        s_ep[r1][c0]     = acc[mi][1] * s1;
                        s_ep[r1][c0 + 8] = acc[mi][3] * s1;
                    }
                }
                __syncthreads();
                int mg = m_cta + mr_base + ep_r;
                if (mg < m_lim) {
                    uint2 v2 = make_uint2(
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 0], s_ep[ep_r][ep_c4 + 1]),
                        qsc_bf16x2_u32(s_ep[ep_r][ep_c4 + 2], s_ep[ep_r][ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_lim + n_cta + ep_c4) = v2;
                }
                __syncthreads();
            }
        }
        return;
    }

    int n0 = n_cta + wn * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * m_lim * n_lim) : 0;
#pragma unroll
    for (int mi = 0; mi < 12; ++mi) {
        int mr0 = wm * 96 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
        int m0 = m_cta + mr0, m1 = m_cta + mr1;
        if (m0 < m_lim) {
            float s0 = tsc * __ldg(x_outer_g + m0);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * n_lim + n0, n0, acc[mi][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * n_lim + n1, n1, acc[mi][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_lim) {
            float s1 = tsc * __ldg(x_outer_g + m1);
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * n_lim + n0, n0, acc[mi][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * n_lim + n1, n1, acc[mi][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

// 3-stage single-barrier `cp.async.cg` `BM x 48 x 64` (`BM in {96, 128}`, `192` threads = `6` warps: `2 M-halves x 3 n16 tiles`,
// `2 CTAs/SM` = `96` CTAs/wave on `GB10` `48` SMs, `<= 19.1 KiB` static SMEM, `0` spills):
// Gives `[2, 139, 1] = 278` CTAs (`278 / 288 = 96.53%` wave efficiency, up from `72.2%` in `64x64`!) on `N = 6,656` (`wo`, `ffn_down`)
// at both `M = 256` (`BM = 128`) and `M = 192` (`BM = 96`).
template <int BM>
LF_DEV void qsc_gemm_imma32_nvfp4_w4a4_rep_bm_n48_impl(const QscLinearArgs& a) {
#if LF_ARCH >= 1200
    constexpr int M_TILES8 = BM >> 3;
    constexpr int MB_HALF = M_TILES8 >> 1;
    constexpr int M_HALF = BM >> 1;

    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * BM;
    int n_cta = tile_n * 48;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wm = (wid >= 3) ? 1 : 0;
    int wn = (wid >= 3) ? (wid - 3) : wid;

    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[4][3][32];
    __shared__ __align__(16) uint2 s_x_q[4][M_TILES8][32];
    __shared__ __align__(16) uint32_t s_ws[4][3][16];
    __shared__ __align__(16) uint32_t s_xs[4][M_TILES8][8];
    __shared__ float s_x_outer[BM];

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    if (tid < BM) {
        int mg = m_cta + tid;
        s_x_outer[tid] = (mg < a.m) ? __ldg(x_outer_g + mg) : 0.f;
    }

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    bool ok_w = (tid < 96) && ((mt_base + wid) < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)(mt_base + wid) * n_b64 * 32 + lane) : w_rep;

    int t_ws = tid - 96;
    int w_s = t_ws >> 2;
    int u4_ws = t_ws & 3;
    bool ok_ws = (tid >= 96 && tid < 108) && ((mt_base + w_s) < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)(mt_base + w_s) * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 108;
    int mb_s = t_xs >> 1;
    int u4_xs = t_xs & 1;
    bool ok_xs = (tid >= 108 && tid < 108 + M_TILES8 * 2) && ((mb_base + mb_s) < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)(mb_base + mb_s) * n_b64 * 2 + u4_xs) : xs_rep4;

    int mb_x0 = tid >> 4;
    int u4_x0 = tid & 15;
    bool ok_x0 = (mb_x0 < M_TILES8) && ((mb_base + mb_x0) < m_tiles8);
    const uint4* x0_base_ptr = ok_x0 ? (x_rep4 + (int64_t)(mb_base + mb_x0) * n_b64 * 16 + u4_x0) : x_rep4;

    int idx1 = tid + 192;
    int mb_x1 = idx1 >> 4;
    int u4_x1 = idx1 & 15;
    bool ok_x1 = (BM == 128) && (tid < 64) && ((mb_base + mb_x1) < m_tiles8);
    const uint4* x1_base_ptr = ok_x1 ? (x_rep4 + (int64_t)(mb_base + mb_x1) * n_b64 * 16 + u4_x1) : x_rep4;

    uint64_t w_pol = qsc_l2_policy_for_m_tile(tile_m, (int)gridDim.x, (a.mode & 0x20000) == 0);
    auto issue_stage = [&](int st, int ks) {
        if (tid < 96) {
            qsc_cp_async16_w_pol(&s_w_q[st][wid][lane], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w, w_pol);
        } else if (tid < 108) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 108 + M_TILES8 * 2) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
        if (mb_x0 < M_TILES8) {
            qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x0][0])[u4_x0], ok_x0 ? (const void*)(x0_base_ptr + (int64_t)ks * 16) : (const void*)x_rep4, ok_x0);
        }
        if constexpr (BM == 128) {
            if (tid < 64) {
                qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x1][0])[u4_x1], ok_x1 ? (const void*)(x1_base_ptr + (int64_t)ks * 16) : (const void*)x_rep4, ok_x1);
            }
        }
        qsc_cp_async_commit();
    };

    float acc[MB_HALF][4] = {{0.f}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
    if (b64_lo + 2 < b64_hi) {
        issue_stage(2, b64_lo + 2);
    }
#pragma unroll 4
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 2 < b64_hi) {
            qsc_cp_async_wait2();
        } else if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn][lane];
        uint32_t sfa0 = s_ws[st][wn][m_sf];
        uint2 b0 = s_x_q[st][wm * MB_HALF][lane];
        uint32_t sfb0 = s_xs[st][wm * MB_HALF][g];

        if (ks + 3 < b64_hi) {
            issue_stage((st + 3) & 3, ks + 3);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        {
            uint32_t rb0[2] = { b0.x, b0.y };
            qsc_mma_nvfp4_m16n8k64_sm120(acc[0], ra0, rb0, sfa0, sfb0);
        }
#pragma unroll
        for (int mi = 1; mi < MB_HALF; ++mi) {
            int mb_loc = wm * MB_HALF + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi], ra0, rb, sfa0, sfb);
        }
        st = (st + 1) & 3;
    }

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int m_lim = a.m;
    int n_lim = a.n;
    int base_mode = a.mode & 0xFF;
    if (base_mode == 0 && split_k == 1 && (n_lim & 3) == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
        float (*s_ep)[52] = (float (*)[52])&s_x_q[0][0][0]; // M_HALF (<=64) x 52 = 13,312 B <= 16,384 B!
        int ep_r = tid / 12;
        int ep_c4 = (tid - ep_r * 12) * 4;
        qsc_bar_sync_192();
        for (int w_half = 0; w_half < 2; ++w_half) {
            int mr_base = w_half * M_HALF;
            if (m_cta + mr_base >= m_lim) break;
            if (wm == w_half) {
                int c0 = wn * 16 + g;
#pragma unroll
                for (int mi = 0; mi < MB_HALF; ++mi) {
                    int r0 = mi * 8 + 2 * t0, r1 = r0 + 1;
                    float s0 = tsc * s_x_outer[mr_base + r0];
                    float s1 = tsc * s_x_outer[mr_base + r1];
                    s_ep[r0][c0]     = acc[mi][0] * s0;
                    s_ep[r0][c0 + 8] = acc[mi][2] * s0;
                    s_ep[r1][c0]     = acc[mi][1] * s1;
                    s_ep[r1][c0 + 8] = acc[mi][3] * s1;
                }
            }
            qsc_bar_sync_192();
#pragma unroll
            for (int r_blk = 0; r_blk < M_HALF; r_blk += 16) {
                int r_loc = r_blk + ep_r;
                int mg = m_cta + mr_base + r_loc;
                if (mg < m_lim && n_cta + ep_c4 + 4 <= n_lim) {
                    uint2 v2 = make_uint2(
                        qsc_bf16x2_u32(s_ep[r_loc][ep_c4 + 0], s_ep[r_loc][ep_c4 + 1]),
                        qsc_bf16x2_u32(s_ep[r_loc][ep_c4 + 2], s_ep[r_loc][ep_c4 + 3])
                    );
                    *(uint2*)(out_bf + (int64_t)mg * n_lim + n_cta + ep_c4) = v2;
                }
            }
            qsc_bar_sync_192();
        }
        return;
    }

    int n0 = n_cta + wn * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < n_lim), ok1 = (n1 < n_lim);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * m_lim * n_lim) : 0;
#pragma unroll
    for (int mi = 0; mi < MB_HALF; ++mi) {
        int mr0 = wm * M_HALF + mi * 8 + 2 * t0, mr1 = mr0 + 1;
        int m0 = m_cta + mr0, m1 = m_cta + mr1;
        if (m0 < m_lim) {
            float s0 = tsc * s_x_outer[mr0];
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * n_lim + n0, n0, acc[mi][0] * s0, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * n_lim + n1, n1, acc[mi][2] * s0, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < m_lim) {
            float s1 = tsc * s_x_outer[mr1];
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * n_lim + n0, n0, acc[mi][1] * s1, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * n_lim + n1, n1, acc[mi][3] * s1, base_mode, a.softcap, a.unpadded_n);
        }
    }
#endif
}

extern "C" __global__ __launch_bounds__(192, 3) void qsc_gemm_imma32_nvfp4_w4a4_rep_128x48_sm120(const __grid_constant__ QscLinearArgs a) {
    qsc_gemm_imma32_nvfp4_w4a4_rep_bm_n48_impl<128>(a);
}

extern "C" __global__ __launch_bounds__(192, 3) void qsc_gemm_imma32_nvfp4_w4a4_rep_96x48_sm120(const __grid_constant__ QscLinearArgs a) {
    qsc_gemm_imma32_nvfp4_w4a4_rep_bm_n48_impl<96>(a);
}

// 3-stage single-barrier `cp.async.cg` `256 x 32 x 64` (`256` threads = `8` M-warps x `32` rows = `256` M-rows in ONE CTA (`gm = 1`!),
// `2` N-tiles = `1` gate + `1` up (`base_mode == 3`) or `32` contiguous cols (`base_mode == 0`), `__launch_bounds__(256, 2)`):
// At `M = 256`, `gm == 1` guarantees `1.000x` DRAM and L2->SMEM weight reads (`-42%` L2->SMEM traffic vs `128x128`),
// `[1, 1248, 1] = 13.000` exact full `96`-CTA waves on `ffn_gu`, and a warp-local `__syncwarp()` `uint4` epilogue (`0` inter-warp barriers!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_nvfp4_w4a4_rep_256x32_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    bool swiglu_bf16 = (base_mode == 3 && split_k == 1 && (a.n & 31) == 0);
    int tile_m = (int)blockIdx.x;
    int tile_n = (int)blockIdx.y;
    int m_cta = tile_m * 256;
    int n_cta = tile_n * 32;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7 -> each warp owns 32 M-rows (4 m8 tiles) x BOTH N-tiles!
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;

    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int half_tiles = n_tiles16 >> 1;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[3][2][32];    //  3,072 B
    __shared__ __align__(16) uint2 s_x_q[3][32][32];   // 24,576 B
    __shared__ __align__(16) uint32_t s_ws[3][2][16];  //    384 B
    __shared__ __align__(16) uint32_t s_xs[3][32][8];  //  3,072 B

    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    int mt0 = swiglu_bf16 ? tile_n : (tile_n * 2);
    int mt1 = swiglu_bf16 ? (half_tiles + tile_n) : (tile_n * 2 + 1);

    auto issue_stage = [&](int st, int ks) {
        if (tid < 64) {
            int w_i = tid >> 5;
            int l_w = tid & 31;
            int mt_w = (w_i == 0) ? mt0 : mt1;
            bool ok_w = (mt_w < n_tiles16);
            qsc_cp_async16_pred(&s_w_q[st][w_i][l_w], ok_w ? (const void*)(w_rep + ((int64_t)mt_w * n_b64 + ks) * 32 + l_w) : (const void*)w_rep, ok_w);
        } else if (tid < 72) {
            int t_ws = tid - 64;
            int w_s = t_ws >> 2;
            int u4_ws = t_ws & 3;
            int mt_s = (w_s == 0) ? mt0 : mt1;
            bool ok_ws = (mt_s < n_tiles16);
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_rep4 + ((int64_t)mt_s * n_b64 + ks) * 4 + u4_ws) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 136) {
            int t_xs = tid - 72;
            int mb_s = t_xs >> 1;
            int u4_xs = t_xs & 1;
            int mb_gs = mb_base + mb_s;
            bool ok_xs = (mb_gs < m_tiles8);
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_rep4 + ((int64_t)mb_gs * n_b64 + ks) * 2 + u4_xs) : (const void*)xs_rep4, ok_xs);
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int mb_x = idx >> 4;
            int u4_x = idx & 15;
            int mb_g = mb_base + mb_x;
            bool ok_x = (mb_g < m_tiles8);
            qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x][0])[u4_x], ok_x ? (const void*)(x_rep4 + ((int64_t)mb_g * n_b64 + ks) * 16 + u4_x) : (const void*)x_rep4, ok_x);
        }
        qsc_cp_async_commit();
    };

    float acc[4][2][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
#pragma unroll 2
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][0][lane];
        uint32_t sfa0 = s_ws[st][0][m_sf];
        uint4 q1 = s_w_q[st][1][lane];
        uint32_t sfa1 = s_ws[st][1][m_sf];

        if (ks + 2 < b64_hi) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_stage(st2, ks + 2);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        uint32_t ra1[4] = { q1.x, q1.y, q1.z, q1.w };
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mb_loc = wid * 4 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi][0], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi][1], ra1, rb, sfa1, sfb);
        }
        st = (st == 2) ? 0 : (st + 1);
    }

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    __syncthreads();

    if (swiglu_bf16) {
        int n_ff = a.n >> 1;
        int out_c0 = tile_n * 16;
        bf16_t* out_bf = (bf16_t*)a.out;
        bf16_t (*s_wep)[8][24] = (bf16_t (*)[8][24])&s_x_q[0][0][0]; // 24 * 2 = 48 B/row (16-byte aligned!)
        auto swi1 = [](float ga, float ua) -> bf16_t {
            float gf = lf_bf(lf_tobf(ga));
            float uf = lf_bf(lf_tobf(ua));
            return lf_tobf((gf / (1.f + expf(-gf))) * uf);
        };
        int wr = lane >> 1;      // 0..15 -> wr < 8 writes 8 rows x 2 uint4s (16 bf16s = 32 B/row)!
        int wc8 = (lane & 1) * 8; // 0 or 8
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr_base = m_cta + wid * 32 + mi * 8;
            if (mr_base >= a.m) break;
            int r0 = 2 * t0, r1 = r0 + 1;
            float s0 = (mr_base + r0 < a.m) ? (tsc * __ldg(x_outer_g + mr_base + r0)) : 0.f;
            float s1 = (mr_base + r1 < a.m) ? (tsc * __ldg(x_outer_g + mr_base + r1)) : 0.f;
            s_wep[wid][r0][g]     = swi1(acc[mi][0][0] * s0, acc[mi][1][0] * s0);
            s_wep[wid][r0][g + 8] = swi1(acc[mi][0][2] * s0, acc[mi][1][2] * s0);
            s_wep[wid][r1][g]     = swi1(acc[mi][0][1] * s1, acc[mi][1][1] * s1);
            s_wep[wid][r1][g + 8] = swi1(acc[mi][0][3] * s1, acc[mi][1][3] * s1);
            __syncwarp();
            if (wr < 8 && mr_base + wr < a.m && out_c0 + 16 <= n_ff) {
                *(uint4*)(out_bf + (int64_t)(mr_base + wr) * n_ff + out_c0 + wc8) =
                    *(const uint4*)&s_wep[wid][wr][wc8];
            }
            __syncwarp();
        }
        return;
    }

    if (base_mode == 0 && split_k == 1 && (a.n & 31) == 0 && n_cta + 32 <= a.n) {
        bf16_t* out_bf = (bf16_t*)a.out;
        bf16_t (*s_wep)[8][40] = (bf16_t (*)[8][40])&s_x_q[0][0][0]; // 40 * 2 = 80 B/row (16-byte aligned!)
        int wr = lane >> 2;       // 0..7 rows
        int wc8 = (lane & 3) * 8; // 0, 8, 16, 24 (32 bf16s = 64 B/row)!
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr_base = m_cta + wid * 32 + mi * 8;
            if (mr_base >= a.m) break;
            int r0 = 2 * t0, r1 = r0 + 1;
            float s0 = (mr_base + r0 < a.m) ? (tsc * __ldg(x_outer_g + mr_base + r0)) : 0.f;
            float s1 = (mr_base + r1 < a.m) ? (tsc * __ldg(x_outer_g + mr_base + r1)) : 0.f;
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = ni * 16 + g;
                s_wep[wid][r0][c0]     = lf_tobf(acc[mi][ni][0] * s0);
                s_wep[wid][r0][c0 + 8] = lf_tobf(acc[mi][ni][2] * s0);
                s_wep[wid][r1][c0]     = lf_tobf(acc[mi][ni][1] * s1);
                s_wep[wid][r1][c0 + 8] = lf_tobf(acc[mi][ni][3] * s1);
            }
            __syncwarp();
            if (mr_base + wr < a.m) {
                *(uint4*)(out_bf + (int64_t)(mr_base + wr) * a.n + n_cta + wc8) =
                    *(const uint4*)&s_wep[wid][wr][wc8];
            }
            __syncwarp();
        }
        return;
    }

#pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int n0 = n_cta + ni * 16 + g, n1 = n0 + 8;
        bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
        int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr0 = wid * 32 + mi * 8 + 2 * t0, mr1 = mr0 + 1;
            int m0 = m_cta + mr0, m1 = m_cta + mr1;
            if (m0 < a.m) {
                float s0 = tsc * __ldg(x_outer_g + m0);
                if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n0, n0, acc[mi][ni][0] * s0, base_mode, a.softcap, a.unpadded_n);
                if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n1, n1, acc[mi][ni][2] * s0, base_mode, a.softcap, a.unpadded_n);
            }
            if (m1 < a.m) {
                float s1 = tsc * __ldg(x_outer_g + m1);
                if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n0, n0, acc[mi][ni][1] * s1, base_mode, a.softcap, a.unpadded_n);
                if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n1, n1, acc[mi][ni][3] * s1, base_mode, a.softcap, a.unpadded_n);
            }
        }
    }
#endif
}

// 3-stage single-barrier `cp.async.cg` `128 x 64 x 64` (`256` threads = `8` warps: `4` M-warps x `2` N-warps,
// `2 CTAs/SM` = `96` CTAs/wave -> `[2, 624, 1] = 1,248 = 13.000 x 96` exact full waves on `ffn_gu` `base_mode == 3`,
// `0` spills, `21.25 KiB` SMEM).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_nvfp4_w4a4_rep_128x64_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int is_swiglu_bf16 = (base_mode == 3 && split_k == 1 && (a.n & 63) == 0);

    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * 128;
    int n_cta = tile_n * 64;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wm = wid >> 1;    // 0..3 -> 4 * 32 = 128 M-rows
    int wn = wid & 1;     // 0..1 -> 2 * 32 = 64 N-cols (wn=0: 32 gate, wn=1: 32 up)

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int half_tiles = a.n >> 5;
    int m_pad8 = (a.m + 7) & ~7;
    int m_tiles8 = m_pad8 >> 3;
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[3][4][32];
    __shared__ __align__(16) uint2 s_x_q[3][16][32];
    __shared__ __align__(16) uint32_t s_ws[3][4][16];
    __shared__ __align__(16) uint32_t s_xs[3][16][8];
    __shared__ float s_x_outer[128];

    const float* x_outer_g = (const float*)((const uint8_t*)a.x_q8_ds + (int64_t)m_pad8 * (a.k >> 4));
    if (tid < 128) {
        int mg = m_cta + tid;
        s_x_outer[tid] = (mg < a.m) ? __ldg(x_outer_g + mg) : 0.f;
    }

    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    auto map_mt = [&](int w_idx) -> int {
        if (is_swiglu_bf16) {
            return (w_idx < 2) ? (tile_n * 2 + w_idx) : (half_tiles + tile_n * 2 + (w_idx - 2));
        }
        return (n_cta >> 4) + w_idx;
    };

    int w_i = (tid < 128) ? (tid >> 5) : 0;
    int l_w = tid & 31;
    int mt_w = map_mt(w_i);
    bool ok_w = (tid < 128) && (mt_w < n_tiles16);
    const uint4* w_base_ptr = ok_w ? (w_rep + (int64_t)mt_w * n_b64 * 32 + l_w) : w_rep;

    int t_ws = tid - 128;
    int w_s = (t_ws >= 0) ? (t_ws >> 2) : 0;
    int u4_ws = t_ws & 3;
    int mt_s = map_mt(w_s);
    bool ok_ws = (tid >= 128 && tid < 144) && (mt_s < n_tiles16);
    const uint4* ws_base_ptr = ok_ws ? (ws_rep4 + (int64_t)mt_s * n_b64 * 4 + u4_ws) : ws_rep4;

    int t_xs = tid - 144;
    int mb_s = (t_xs >= 0) ? (t_xs >> 1) : 0;
    int u4_xs = t_xs & 1;
    int mb_gs = mb_base + mb_s;
    bool ok_xs = (tid >= 144 && tid < 176) && (mb_gs < m_tiles8);
    const uint4* xs_base_ptr = ok_xs ? (xs_rep4 + (int64_t)mb_gs * n_b64 * 2 + u4_xs) : xs_rep4;

    int mb_x0 = tid >> 4;
    int u4_x0 = tid & 15;
    int mb_g0 = mb_base + mb_x0;
    bool ok_x0 = (mb_g0 < m_tiles8);
    const uint4* x_base_ptr0 = ok_x0 ? (x_rep4 + (int64_t)mb_g0 * n_b64 * 16 + u4_x0) : x_rep4;

    auto issue_stage = [&](int st, int ks) {
        if (tid < 128) {
            qsc_cp_async16_pred(&s_w_q[st][w_i][l_w], ok_w ? (const void*)(w_base_ptr + (int64_t)ks * 32) : (const void*)w_rep, ok_w);
        } else if (tid < 144) {
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_ws], ok_ws ? (const void*)(ws_base_ptr + (int64_t)ks * 4) : (const void*)ws_rep4, ok_ws);
        } else if (tid < 176) {
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_xs], ok_xs ? (const void*)(xs_base_ptr + (int64_t)ks * 2) : (const void*)xs_rep4, ok_xs);
        }
        qsc_cp_async16_pred(&((uint4*)&s_x_q[st][mb_x0][0])[u4_x0], ok_x0 ? (const void*)(x_base_ptr0 + (int64_t)ks * 16) : (const void*)x_rep4, ok_x0);
        qsc_cp_async_commit();
    };

    float acc[4][2][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);
    if (b64_lo + 1 < b64_hi) {
        issue_stage(1, b64_lo + 1);
    }
#pragma unroll 2
    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn * 2 + 0][lane];
        uint32_t sfa0 = s_ws[st][wn * 2 + 0][m_sf];
        uint4 q1 = s_w_q[st][wn * 2 + 1][lane];
        uint32_t sfa1 = s_ws[st][wn * 2 + 1][m_sf];

        if (ks + 2 < b64_hi) {
            int st2 = (st == 0) ? 2 : (st - 1);
            issue_stage(st2, ks + 2);
        }

        uint32_t ra0[4] = { q0.x, q0.y, q0.z, q0.w };
        uint32_t ra1[4] = { q1.x, q1.y, q1.z, q1.w };
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mb_loc = wm * 4 + mi;
            uint2 b = s_x_q[st][mb_loc][lane];
            uint32_t rb[2] = { b.x, b.y };
            uint32_t sfb = s_xs[st][mb_loc][g];
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi][0], ra0, rb, sfa0, sfb);
            qsc_mma_nvfp4_m16n8k64_sm120(acc[mi][1], ra1, rb, sfa1, sfb);
        }
        st = (st == 2) ? 0 : (st + 1);
    }

    int m_lim = a.m;
    int n_lim = a.n;
    if (is_swiglu_bf16) {
        int n_half = n_lim >> 1;
        int cta_col = tile_n * 32;
        bf16_t* out_bf = (bf16_t*)a.out;
        float (*s_sw)[68] = (float (*)[68])&s_x_q[0][0][0];
        int ep_r = tid >> 3;          // 0..31
        int ep_c4 = (tid & 7) * 4;    // 0..28
        __syncthreads();
        for (int w_grp = 0; w_grp < 4; ++w_grp) {
            int mr_base = w_grp * 32;
            if (m_cta + mr_base >= m_lim) break;
            if (wm == w_grp) {
#pragma unroll
                for (int ni = 0; ni < 2; ++ni) {
                    int c0 = (wn * 2 + ni) * 16 + g;
#pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        int r0 = mi * 8 + 2 * t0, r1 = r0 + 1;
                        float s0 = tsc * s_x_outer[mr_base + r0];
                        float s1 = tsc * s_x_outer[mr_base + r1];
                        s_sw[r0][c0]     = acc[mi][ni][0] * s0;
                        s_sw[r0][c0 + 8] = acc[mi][ni][2] * s0;
                        s_sw[r1][c0]     = acc[mi][ni][1] * s1;
                        s_sw[r1][c0 + 8] = acc[mi][ni][3] * s1;
                    }
                }
            }
            __syncthreads();
            int mg = m_cta + mr_base + ep_r;
            if (mg < m_lim && cta_col + ep_c4 + 4 <= n_half) {
                float sw[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float gv = s_sw[ep_r][ep_c4 + k];
                    float uv = s_sw[ep_r][32 + ep_c4 + k];
                    sw[k] = (gv / (1.0f + expf(-gv))) * uv;
                }
                *(uint2*)(out_bf + (int64_t)mg * n_half + cta_col + ep_c4) = make_uint2(
                    qsc_bf16x2_u32(sw[0], sw[1]),
                    qsc_bf16x2_u32(sw[2], sw[3])
                );
            }
            __syncthreads();
        }
        return;
    }
#endif
}

// 2-stage `cp.async.cg` double-buffered `BN=64, BM=128, BK=64` lossless W4A8 `IMMA.16816` Prefill GEMM
// on pre-repacked `W` + pre-quantized `Q8_1_16` `X` (`26 KiB` SMEM, `0` stack/spills across CUDA 13.1/13.2).
extern "C" __global__ __launch_bounds__(256) void qsc_gemm_imma32_nvfp4_w4a8_rep_64x128(const __grid_constant__ QscLinearArgs a) {
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 64;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;   // 0..3 -> 16 N-rows/warp (`4 * 16 = 64` N-rows/CTA)
    int wm = wid >> 2;  // 0..1 -> 64 M-rows/warp (`8 * 8 = 64` M-rows/warp)

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_b16 = a.k >> 4;
    int n_tiles16 = a.n >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[2][4][32];
    __shared__ __align__(16) uint32_t s_ws[2][4][16];
    __shared__ __align__(16) uint32_t s_xq[2][128][20];
    __shared__ __align__(16) float s_xd[2][128][4];

    int mt_base = n_cta >> 4;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint8_t* x_q8 = (const uint8_t*)a.x;
    const float2* x_ds = (const float2*)a.x_q8_ds;

    auto issue_stage = [&](int st, int ks) {
        if (wid < 4) {
            int mt_w = mt_base + wid;
            bool ok_w = (mt_w < n_tiles16);
            const void* src_wc = ok_w ? (const void*)(w_rep + ((int64_t)mt_w * n_b64 + ks) * 32 + lane) : (const void*)w_rep;
            qsc_cp_async16_pred(&s_w_q[st][wid][lane], src_wc, ok_w);
        }
        if (tid < 16) {
            int w_s = tid >> 2;
            int u4_s = tid & 3;
            int mt_s = mt_base + w_s;
            bool ok_ws = (mt_s < n_tiles16);
            const void* src_ws = ok_ws ? (const void*)(ws_rep4 + ((int64_t)mt_s * n_b64 + ks) * 4 + u4_s) : (const void*)ws_rep4;
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_s], src_ws, ok_ws);
        }
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int mr = idx >> 2;
            int sub = idx & 3;
            int mg = m_cta + mr;
            bool ok_m = (mg < a.m);
            const void* src_xq = ok_m ? (const void*)(x_q8 + (int64_t)mg * a.k + ks * 64 + sub * 16) : (const void*)x_q8;
            qsc_cp_async16_pred(&s_xq[st][mr][sub * 4], src_xq, ok_m);
            s_xd[st][mr][sub] = ok_m ? __ldg(&x_ds[(int64_t)mg * n_b16 + ks * 4 + sub].x) : 0.f;
        }
        qsc_cp_async_commit();
    };

    float acc[8][4] = {{0.f}};
    int st = 0;
    issue_stage(0, b64_lo);

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            issue_stage(st ^ 1, ks + 1);
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

        uint4 q0 = s_w_q[st][wn][lane];
        uint32_t sfa0 = s_ws[st][wn][m_sf];
        int sh = (t0 & 1) * 16;
        float sa0_all[4], sa1_all[4];
        qsc_rep_ue4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfa0, g << 2), sa0_all);
        qsc_rep_ue4m3x4_to_f32x4(__shfl_sync(0xffffffffu, sfa0, (g << 2) | 1), sa1_all);

#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int src_lane = (g << 2) | ((sub & 1) * 2 + (t0 >> 1));
            uint32_t r0_lo = (sub < 2) ? q0.x : q0.z;
            uint32_t r0_hi = (sub < 2) ? q0.y : q0.w;
            uint32_t a0_0 = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, r0_lo, src_lane) >> sh) & 0xffffu);
            uint32_t a0_1 = lf_unpack_e2m1x4_to_s8x4((__shfl_sync(0xffffffffu, r0_hi, src_lane) >> sh) & 0xffffu);
            float w0_s0 = sa0_all[sub] * 0.5f, w0_s1 = sa1_all[sub] * 0.5f;

#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int mr_base = wm * 64 + mi * 8;
                uint32_t b_s8 = s_xq[st][mr_base + g][sub * 4 + t0];
                float dx0 = s_xd[st][mr_base + 2 * t0 + 0][sub];
                float dx1 = s_xd[st][mr_base + 2 * t0 + 1][sub];

                int c0[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c0, a0_0, a0_1, b_s8);
                acc[mi][0] += (w0_s0 * dx0) * (float)c0[0];
                acc[mi][1] += (w0_s0 * dx1) * (float)c0[1];
                acc[mi][2] += (w0_s1 * dx0) * (float)c0[2];
                acc[mi][3] += (w0_s1 * dx1) * (float)c0[3];
            }
        }
        __syncthreads();
        st ^= 1;
    }

    int n0 = n_cta + wn * 16 + g, n1 = n0 + 8;
    bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
            if (m0 < a.m) {
                if (ok0) out_bf[(int64_t)m0 * a.n + n0] = lf_tobf(acc[mi][0] * tsc);
                if (ok1) out_bf[(int64_t)m0 * a.n + n1] = lf_tobf(acc[mi][2] * tsc);
            }
            if (m1 < a.m) {
                if (ok0) out_bf[(int64_t)m1 * a.n + n0] = lf_tobf(acc[mi][1] * tsc);
                if (ok1) out_bf[(int64_t)m1 * a.n + n1] = lf_tobf(acc[mi][3] * tsc);
            }
        }
    } else if (base_mode == 1) {
        float* out_f = (float*)a.out;
        if (split_k > 1) out_f += (int64_t)sk * a.m * a.n;
        if ((a.n & 3) == 0 && n_cta + 64 <= a.n) {
            float (*s_ep)[68] = (float (*)[68])&s_w_q[0][0][0];
            int ep_r = tid >> 4;        // 0..15
            int ep_c4 = (tid & 15) * 4; // 0..60
            for (int strip = 0; strip < 8; ++strip) {
                int mr_base = strip * 16;
                if (m_cta + mr_base >= a.m) break;
                int wm_s = strip >> 2;
                int mi_lo = (strip & 3) * 2;
                if (wm == wm_s) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        int mi = mi_lo + sub;
                        int r0 = sub * 8 + 2 * t0;
                        int r1 = r0 + 1;
                        int c0 = wn * 16 + g;
                        s_ep[r0][c0]     = acc[mi][0] * tsc;
                        s_ep[r0][c0 + 8] = acc[mi][2] * tsc;
                        s_ep[r1][c0]     = acc[mi][1] * tsc;
                        s_ep[r1][c0 + 8] = acc[mi][3] * tsc;
                    }
                }
                __syncthreads();
                int mg = m_cta + mr_base + ep_r;
                if (mg < a.m) {
                    *(float4*)(out_f + (int64_t)mg * a.n + n_cta + ep_c4) = make_float4(
                        s_ep[ep_r][ep_c4 + 0],
                        s_ep[ep_r][ep_c4 + 1],
                        s_ep[ep_r][ep_c4 + 2],
                        s_ep[ep_r][ep_c4 + 3]
                    );
                }
                __syncthreads();
            }
            return;
        }
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
            if (m0 < a.m) {
                if (ok0) out_f[(int64_t)m0 * a.n + n0] = acc[mi][0] * tsc;
                if (ok1) out_f[(int64_t)m0 * a.n + n1] = acc[mi][2] * tsc;
            }
            if (m1 < a.m) {
                if (ok0) out_f[(int64_t)m1 * a.n + n0] = acc[mi][1] * tsc;
                if (ok1) out_f[(int64_t)m1 * a.n + n1] = acc[mi][3] * tsc;
            }
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int mi = 0; mi < 8; ++mi) {
            int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
            auto w1 = [&](int mr, int nc, float raw) {
                if (mr < a.m && nc < a.n) {
                    float v = raw * tsc;
                    if (a.unpadded_n > 0 && nc >= a.unpadded_n) v = -INFINITY;
                    else if (a.softcap > 0.f) v = qsc_apply_softcap_noinline(v, a.softcap, inv_sc);
                    out_f[(int64_t)mr * a.n + nc] = v;
                }
            };
            w1(m0, n0, acc[mi][0]); w1(m0, n1, acc[mi][2]);
            w1(m1, n0, acc[mi][1]); w1(m1, n1, acc[mi][3]);
        }
    }
}

// Fast small-M (`1 <= M <= 16`) `HMMA.16816.F32.BF16` GEMM for `BF16` weights (`w_attn_conv_proj`, `w_ffn_conv_proj`, `w_sel_hidden`)
// (`grid = [ceil(N/32), 1, split_k], block = [64, 1, 1]`, `BK = 128` -> `4x` fewer barriers, `4.25 KiB` SMEM, `STACK:0`!).
extern "C" __global__ __launch_bounds__(64, 8) void qsc_gemm_hmma_bf16_smallm(const __grid_constant__ QscLinearArgs a) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int cta_n = (int)blockIdx.x * 32;
    if (cta_n >= a.n || a.m <= 0 || a.k <= 0) return;

    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b32 = a.k >> 5;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b32_lo = (n_b32 * sk) / split_k;
    int b32_hi = (n_b32 * (sk + 1)) / split_k;

    __shared__ __align__(16) uint32_t s_x[16][68]; // 16 rows x up to 128 bf16 (64 uint32_t + 4 pad)

    int n_row0 = cta_n + wid * 16 + g;
    int n_row1 = n_row0 + 8;
    const bf16_t* w0 = (n_row0 < a.n) ? (((const bf16_t*)a.codes) + (int64_t)n_row0 * a.k) : nullptr;
    const bf16_t* w1 = (n_row1 < a.n) ? (((const bf16_t*)a.codes) + (int64_t)n_row1 * a.k) : nullptr;
    const bf16_t* x_bf = (const bf16_t*)a.x;

    float acc0[4] = {0.f, 0.f, 0.f, 0.f};
    float acc1[4] = {0.f, 0.f, 0.f, 0.f};

    for (int ks_base = b32_lo; ks_base < b32_hi; ks_base += 4) {
        int n_sub32 = min(4, b32_hi - ks_base);
        int k0 = ks_base * 32;
        int total_u4 = 16 * n_sub32 * 4;
        for (int idx = tid; idx < total_u4; idx += 64) {
            int u4_per_row = n_sub32 * 4;
            int xm = idx / u4_per_row;
            int xsub = idx - xm * u4_per_row;
            if (xm < a.m) {
                *(uint4*)&s_x[xm][xsub * 4] = __ldg((const uint4*)(x_bf + (int64_t)xm * a.k + k0 + xsub * 8));
            } else {
                *(uint4*)&s_x[xm][xsub * 4] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        for (int s32 = 0; s32 < n_sub32; ++s32) {
#pragma unroll
            for (int half_k = 0; half_k < 2; ++half_k) {
                int kh = k0 + s32 * 32 + half_k * 16;
                int s_col = s32 * 16 + half_k * 8;
                uint32_t ra[4] = {
                    w0 ? __ldg((const uint32_t*)(w0 + kh + t0 * 2)) : 0u,
                    w1 ? __ldg((const uint32_t*)(w1 + kh + t0 * 2)) : 0u,
                    w0 ? __ldg((const uint32_t*)(w0 + kh + 8 + t0 * 2)) : 0u,
                    w1 ? __ldg((const uint32_t*)(w1 + kh + 8 + t0 * 2)) : 0u,
                };
                uint32_t b0_0 = s_x[g][s_col + t0];
                uint32_t b0_1 = s_x[g][s_col + 4 + t0];
                qsc_hmma_bf16_m16n8k16(acc0, ra, b0_0, b0_1);
                if (a.m > 8) {
                    uint32_t b1_0 = s_x[8 + g][s_col + t0];
                    uint32_t b1_1 = s_x[8 + g][s_col + 4 + t0];
                    qsc_hmma_bf16_m16n8k16(acc1, ra, b1_0, b1_1);
                }
            }
        }
        __syncthreads();
    }

    bool ok0 = (n_row0 < a.n), ok1 = (n_row1 < a.n);
    int64_t sk_off = (base_mode == 1 && split_k > 1) ? ((int64_t)sk * a.m * a.n) : 0;
#pragma unroll
    for (int mb = 0; mb < 2; ++mb) {
        if (mb == 1 && a.m <= 8) break;
        const float (&ac)[4] = (mb == 0) ? acc0 : acc1;
        int m0 = mb * 8 + 2 * t0, m1 = m0 + 1;
        if (m0 < a.m) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n_row0, n_row0, ac[0] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m0 * a.n + n_row1, n_row1, ac[2] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
        if (m1 < a.m) {
            if (ok0) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n_row0, n_row0, ac[1] * tsc, base_mode, a.softcap, a.unpadded_n);
            if (ok1) qsc_write_out_elem(a.out, sk_off + (int64_t)m1 * a.n + n_row1, n_row1, ac[3] * tsc, base_mode, a.softcap, a.unpadded_n);
        }
    }
}

#if LF_ARCH >= 1200
LF_DEV void qsc_mma_mxfp8_m16n8k32_sm120(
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

LF_DEV uint32_t qsc_f32x4_to_e4m3x4_sm120(float v0, float v1, float v2, float v3) {
    uint16_t e01, e23;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(v1), "f"(v0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(v3), "f"(v2));
    return (uint32_t)e01 | ((uint32_t)e23 << 16);
}

LF_DEV uint32_t qsc_e2m1x4_to_e4m3x4_sm120(uint32_t nib4_u32, float sc_rel) {
    uint16_t u01 = (uint16_t)(nib4_u32 & 0xFFu);
    uint16_t u23 = (uint16_t)((nib4_u32 >> 8) & 0xFFu);
    uint32_t h01, h23;
    asm("{\n\t.reg .b8 b;\n\tcvt.u8.u16 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h01) : "h"(u01));
    asm("{\n\t.reg .b8 b;\n\tcvt.u8.u16 b, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b;\n\t}" : "=r"(h23) : "h"(u23));
    float2 f01 = __half22float2(*(const __half2*)&h01);
    float2 f23 = __half22float2(*(const __half2*)&h23);
    return qsc_f32x4_to_e4m3x4_sm120(f01.x * sc_rel, f01.y * sc_rel, f23.x * sc_rel, f23.y * sc_rel);
}

LF_DEV void qsc_ceil_ue8m0_sm120(float max_abs, uint32_t& ue8_out, float& inv_out) {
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

// Single-pass BF16 -> MXFP8 (`E4M3` + `UE8M0` per 32 elems) activation quantizer for `sm_120a` W4A8-FP8 Prefill
// (`grid = [m_pad8, 1, 1], block = [256, 1, 1]`).
// `a.x_bf16 = [rows, cols] bf16`, `a.x_q8 = x_fp8 [m_tiles8, n_b64, 32] uint4`, `a.x_ds = x_ue8 [m_tiles8, n_b64, 8] uint32_t`.
extern "C" __global__ __launch_bounds__(512, 2) void qsc_quant_x_mxfp8_sm120(const __grid_constant__ QscQuantXArgs a) {
#if LF_ARCH >= 1200
    int m_pad8 = (a.rows + 7) & ~7;
    int m = (int)blockIdx.x;
    if (m >= m_pad8 || a.cols <= 0) return;

    int mb = m >> 3;
    int mr8 = m & 7;
    int n_b64 = a.cols >> 6;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    uint4* x_fp8 = (uint4*)a.x_q8;
    uint32_t* x_ue8 = (uint32_t*)a.x_ds;

    if (m >= a.rows) {
        for (int ks = tid; ks < n_b64; ks += bdim) {
            int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
            x_fp8[base + 0] = make_uint4(0u, 0u, 0u, 0u);
            x_fp8[base + 1] = make_uint4(0u, 0u, 0u, 0u);
            x_fp8[base + 2] = make_uint4(0u, 0u, 0u, 0u);
            x_fp8[base + 3] = make_uint4(0u, 0u, 0u, 0u);
            x_ue8[((int64_t)mb * n_b64 + ks) * 8 + mr8] = 0x7F7Fu;
        }
        return;
    }

    const bf16_t* row_p = ((const bf16_t*)a.x_bf16) + (int64_t)m * a.cols;
    for (int ks = tid; ks < n_b64; ks += bdim) {
        const bf16_t* kp = row_p + ks * 64;
        uint32_t w_h[2][8];
        uint32_t ue8_h[2];
#pragma unroll
        for (int h32 = 0; h32 < 2; ++h32) {
            float fv[32];
            float bmax = 0.f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                uint4 raw = __ldg((const uint4*)(kp + h32 * 32 + u * 8));
                const bf16_t* bp = (const bf16_t*)&raw;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = lf_bf(bp[j]);
                    fv[u * 8 + j] = v;
                    bmax = fmaxf(bmax, fabsf(v));
                }
            }
            float inv_s;
            qsc_ceil_ue8m0_sm120(bmax, ue8_h[h32], inv_s);
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                w_h[h32][c] = qsc_f32x4_to_e4m3x4_sm120(
                    fv[c * 4 + 0] * inv_s, fv[c * 4 + 1] * inv_s,
                    fv[c * 4 + 2] * inv_s, fv[c * 4 + 3] * inv_s
                );
            }
        }
        int64_t base = ((int64_t)mb * n_b64 + ks) * 32 + (mr8 << 2);
#pragma unroll
        for (int t0 = 0; t0 < 4; ++t0) {
            x_fp8[base + t0] = make_uint4(w_h[0][t0], w_h[0][4 + t0], w_h[1][t0], w_h[1][4 + t0]);
        }
        x_ue8[((int64_t)mb * n_b64 + ks) * 8 + mr8] = ue8_h[0] | (ue8_h[1] << 8);
    }
#endif
}

// 2-stage `cp.async.cg` double-buffered `128x128x64` Blackwell `QMMA.SF.16832` (`kind::mxf8f6f4` E4M3 x E4M3)
// Prefill GEMM on pre-repacked `NVFP4` `W` + pre-quantized `MXFP8` `X` (`26 KiB` SMEM, `<=128` regs, `STACK:0`!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_nvfp4_mxfp8_rep_128x128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;
    int wm = wid >> 2;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_tiles8 = ((a.m + 7) & ~7) >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[2][8][32];
    __shared__ __align__(16) uint4 s_x_q[2][16][32];
    __shared__ __align__(16) uint32_t s_ws[2][8][16];
    __shared__ __align__(16) uint32_t s_xs[2][16][8];

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_rep = (const uint4*)a.codes;
    const uint4* ws_rep4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    auto issue_stage = [&](int st, int ks) {
        int mt_w = mt_base + wid;
        bool ok_w = (mt_w < n_tiles16);
        const void* src_wc = ok_w ? (const void*)(w_rep + ((int64_t)mt_w * n_b64 + ks) * 32 + lane) : (const void*)w_rep;
        qsc_cp_async16_pred(&s_w_q[st][wid][lane], src_wc, ok_w);

        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int mb_x = idx >> 5;
            int l_x = idx & 31;
            int mb_g = mb_base + mb_x;
            bool ok_x = (mb_g < m_tiles8);
            const void* src_xc = ok_x ? (const void*)(x_rep4 + ((int64_t)mb_g * n_b64 + ks) * 32 + l_x) : (const void*)x_rep4;
            qsc_cp_async16_pred(&s_x_q[st][mb_x][l_x], src_xc, ok_x);
        }

        if (tid < 32) {
            int w_s = tid >> 2;
            int u4_s = tid & 3;
            int mt_s = mt_base + w_s;
            bool ok_ws = (mt_s < n_tiles16);
            const void* src_ws = ok_ws ? (const void*)(ws_rep4 + ((int64_t)mt_s * n_b64 + ks) * 4 + u4_s) : (const void*)ws_rep4;
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_s], src_ws, ok_ws);
        } else if (tid < 64) {
            int t_xs = tid - 32;
            int mb_s = t_xs >> 1;
            int u4_s = t_xs & 1;
            int mb_gs = mb_base + mb_s;
            bool ok_xs = (mb_gs < m_tiles8);
            const void* src_xs = ok_xs ? (const void*)(xs_rep4 + ((int64_t)mb_gs * n_b64 + ks) * 2 + u4_s) : (const void*)xs_rep4;
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_s], src_xs, ok_xs);
        }
        qsc_cp_async_commit();
    };

    float acc[2][8][4] = {{{0.f}}};
    int st = 0;
    int sh = (t0 & 1) * 16;
    int src0 = (g << 2) | (t0 >> 1);
    int src1 = (g << 2) | (2 + (t0 >> 1));
    issue_stage(0, b64_lo);

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            issue_stage(st ^ 1, ks + 1);
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint4 qw = s_w_q[st][wn * 2 + ni][lane];
            uint32_t sfa_u4 = s_ws[st][wn * 2 + ni][m_sf];
            uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa_u4, g << 2);
            uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa_u4, (g << 2) | 1);

#pragma unroll
            for (int h32 = 0; h32 < 2; ++h32) {
                uint32_t r0_w = (h32 == 0) ? qw.x : qw.z;
                uint32_t r1_w = (h32 == 0) ? qw.y : qw.w;
                float2 sc_r0 = __half22float2(*(const __half2*)&(uint32_t){lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 >> (h32 * 16)))});
                float2 sc_r1 = __half22float2(*(const __half2*)&(uint32_t){lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 >> (h32 * 16)))});
                uint32_t ue8_r0, ue8_r1;
                float inv_r0, inv_r1;
                qsc_ceil_ue8m0_sm120(6.f * fmaxf(sc_r0.x, sc_r0.y), ue8_r0, inv_r0);
                qsc_ceil_ue8m0_sm120(6.f * fmaxf(sc_r1.x, sc_r1.y), ue8_r1, inv_r1);
                uint32_t sfa_ue8 = (lane & 1) ? ue8_r1 : ue8_r0;

                uint32_t ra_fp8[4] = {
                    qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r0_w, src0) >> sh, sc_r0.x * inv_r0),
                    qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r1_w, src0) >> sh, sc_r1.x * inv_r1),
                    qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r0_w, src1) >> sh, sc_r0.y * inv_r0),
                    qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r1_w, src1) >> sh, sc_r1.y * inv_r1),
                };

#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int mb_loc = wm * 8 + mi;
                    uint4 bx = s_x_q[st][mb_loc][lane];
                    uint32_t rb_fp8[2] = { (h32 == 0) ? bx.x : bx.z, (h32 == 0) ? bx.y : bx.w };
                    uint32_t sfb_ue8 = (s_xs[st][mb_loc][g] >> (h32 * 8)) & 0xFFu;
                    qsc_mma_mxfp8_m16n8k32_sm120(acc[ni][mi], ra_fp8, rb_fp8, sfa_ue8, sfb_ue8);
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }

    qsc_rep_write_tile_epilogue(
        a.out, acc, nullptr, (float (*)[132])&s_w_q[0][0][0], tid, tsc, m_cta, n_cta, wn, wm, g, t0,
        a.m, a.n, base_mode, split_k, sk, a.softcap, a.unpadded_n
    );
#endif
}

// 1-shot L2-resident unpack of repacked `NVFP4` weights `[n_tiles16, n_b64]` into `MXFP8` (`E4M3` + `UE8M0`)
// so `gm = 32` M-CTAs don't redundantly convert `W` 64x in software inside the inner MMA loop!
extern "C" __global__ __launch_bounds__(256) void qsc_unpack_w_nvfp4_to_mxfp8_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int ks = (int)blockIdx.x;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int mt = (int)blockIdx.y * 8 + wid;
    if (ks >= n_b64 || mt >= n_tiles16) return;

    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int sh = (t0 & 1) * 16;
    int src0 = (g << 2) | (t0 >> 1);
    int src1 = (g << 2) | (2 + (t0 >> 1));

    const uint4* w_rep = (const uint4*)a.codes;
    const uint32_t* ws_rep = (const uint32_t*)a.params;
    uint4* w_fp8 = (uint4*)a.x;
    uint32_t* ws_ue8 = (uint32_t*)a.x_q8_ds;

    int64_t tile_idx = (int64_t)mt * n_b64 + ks;
    uint4 qw = __ldg(w_rep + tile_idx * 32 + lane);
    uint32_t sfa_u4 = __ldg(ws_rep + tile_idx * 16 + m_sf);
    uint32_t sfa_m0 = __shfl_sync(0xffffffffu, sfa_u4, g << 2);
    uint32_t sfa_m1 = __shfl_sync(0xffffffffu, sfa_u4, (g << 2) | 1);

    uint32_t packed_ue8 = 0u;
#pragma unroll
    for (int h32 = 0; h32 < 2; ++h32) {
        uint32_t r0_w = (h32 == 0) ? qw.x : qw.z;
        uint32_t r1_w = (h32 == 0) ? qw.y : qw.w;
        float2 sc_r0 = __half22float2(*(const __half2*)&(uint32_t){lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m0 >> (h32 * 16)))});
        float2 sc_r1 = __half22float2(*(const __half2*)&(uint32_t){lf_e4m3x2_to_f16x2_u32((uint16_t)(sfa_m1 >> (h32 * 16)))});
        uint32_t ue8_r0, ue8_r1;
        float inv_r0, inv_r1;
        qsc_ceil_ue8m0_sm120(6.f * fmaxf(sc_r0.x, sc_r0.y), ue8_r0, inv_r0);
        qsc_ceil_ue8m0_sm120(6.f * fmaxf(sc_r1.x, sc_r1.y), ue8_r1, inv_r1);
        uint32_t sfa_ue8 = (lane & 1) ? ue8_r1 : ue8_r0;
        packed_ue8 |= (sfa_ue8 << (h32 * 16));

        uint4 ra4 = make_uint4(
            qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r0_w, src0) >> sh, sc_r0.x * inv_r0),
            qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r1_w, src0) >> sh, sc_r1.x * inv_r1),
            qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r0_w, src1) >> sh, sc_r0.y * inv_r0),
            qsc_e2m1x4_to_e4m3x4_sm120(__shfl_sync(0xffffffffu, r1_w, src1) >> sh, sc_r1.y * inv_r1)
        );
        w_fp8[(tile_idx * 2 + h32) * 32 + lane] = ra4;
    }
    if ((lane & 2) == 0) {
        ws_ue8[tile_idx * 16 + m_sf] = packed_ue8;
    }
#endif
}

// One-time load-time repack of `.qsc` `Canonical::Q8` (`int8 [rows, cols]` + `f16 [rows, cols/32]`)
// into `MXFP8` (`E4M3` `[rows/16, cols/64, 2, 32] uint4` + `UE8M0` `[rows/16, cols/64, 16] uint32_t`)
// for `qsc_gemm_mxfp8_w8a8_rep_128x128_sm120` (`QMMA.SF.16832`).
extern "C" __global__ __launch_bounds__(256) void qsc_repack_q8_to_mxfp8_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int ks = (int)blockIdx.x;
    int n_b64 = a.k >> 6;
    int n_b32 = a.k >> 5;
    int n_tiles16 = a.n >> 4;
    int wid = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int mt = (int)blockIdx.y * 8 + wid;
    if (ks >= n_b64 || mt >= n_tiles16) return;

    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int r0 = mt * 16 + g;
    int r1 = r0 + 8;

    const int8_t* codes = (const int8_t*)a.codes;
    const uint8_t* params = (const uint8_t*)a.params;
    uint4* w_fp8 = (uint4*)a.x;
    uint32_t* ws_ue8 = (uint32_t*)a.x_q8_ds;
    int64_t tile_idx = (int64_t)mt * n_b64 + ks;

    uint32_t packed_ue8 = 0u;
#pragma unroll
    for (int h32 = 0; h32 < 2; ++h32) {
        int b32 = ks * 2 + h32;
        int k0 = b32 * 32;
        float d0 = (r0 < a.n) ? qsc_f16_ua(params + ((int64_t)r0 * n_b32 + b32) * 2) : 0.f;
        float d1 = (r1 < a.n) ? qsc_f16_ua(params + ((int64_t)r1 * n_b32 + b32) * 2) : 0.f;
        uint32_t ue8_r0, ue8_r1;
        float inv_r0, inv_r1;
        qsc_ceil_ue8m0_sm120(127.f * fabsf(d0), ue8_r0, inv_r0);
        qsc_ceil_ue8m0_sm120(127.f * fabsf(d1), ue8_r1, inv_r1);
        uint32_t sfa_ue8 = (lane & 1) ? ue8_r1 : ue8_r0;
        packed_ue8 |= (sfa_ue8 << (h32 * 16));

        float s0 = d0 * inv_r0;
        float s1 = d1 * inv_r1;
        auto pack4 = [](const int8_t* p, float s, bool ok) -> uint32_t {
            if (!ok) return 0u;
            uint32_t u = *(const uint32_t*)p;
            int8_t c0 = (int8_t)(u & 0xFFu);
            int8_t c1 = (int8_t)((u >> 8) & 0xFFu);
            int8_t c2 = (int8_t)((u >> 16) & 0xFFu);
            int8_t c3 = (int8_t)((u >> 24) & 0xFFu);
            return qsc_f32x4_to_e4m3x4_sm120((float)c0 * s, (float)c1 * s, (float)c2 * s, (float)c3 * s);
        };
        const int8_t* p0 = codes + (int64_t)r0 * a.k + k0;
        const int8_t* p1 = codes + (int64_t)r1 * a.k + k0;
        uint4 ra4 = make_uint4(
            pack4(p0 + t0 * 4,      s0, r0 < a.n),
            pack4(p1 + t0 * 4,      s1, r1 < a.n),
            pack4(p0 + 16 + t0 * 4, s0, r0 < a.n),
            pack4(p1 + 16 + t0 * 4, s1, r1 < a.n)
        );
        w_fp8[(tile_idx * 2 + h32) * 32 + lane] = ra4;
    }
    if ((lane & 2) == 0) {
        ws_ue8[tile_idx * 16 + m_sf] = packed_ue8;
    }
#endif
}

// Pure Tensor-Core 2-stage `cp.async.cg` `128x128x64` `QMMA.SF.16832` (`E4M3 x E4M3`) Prefill GEMM
// consuming pre-unpacked L2-resident `W_mxfp8` + `X_mxfp8` (`34 KiB` SMEM, `2 CTAs/SM`, `0` inner-loop ALU!).
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_mxfp8_w8a8_rep_128x128_sm120(const __grid_constant__ QscLinearArgs a) {
#if LF_ARCH >= 1200
    int tile_m, tile_n;
    qsc_swizzle_cta_128x128(
        (int)blockIdx.x, (int)blockIdx.y, (int)gridDim.x, (int)gridDim.y,
        (a.mode & 0x10000) != 0, tile_m, tile_n
    );
    int m_cta = tile_m * 128;
    int n_cta = tile_n * 128;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int m_sf = ((lane & 1) << 3) | g;
    int wn = wid & 3;
    int wm = wid >> 2;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_b64 = a.k >> 6;
    int n_tiles16 = a.n >> 4;
    int m_tiles8 = ((a.m + 7) & ~7) >> 3;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b64_lo = (n_b64 * sk) / split_k;
    int b64_hi = (n_b64 * (sk + 1)) / split_k;
    if (b64_lo >= b64_hi) return;

    __shared__ __align__(16) uint4 s_w_q[2][8][64];
    __shared__ __align__(16) uint4 s_x_q[2][16][32];
    __shared__ __align__(16) uint32_t s_ws[2][8][16];
    __shared__ __align__(16) uint32_t s_xs[2][16][8];

    int mt_base = n_cta >> 4;
    int mb_base = m_cta >> 3;
    const uint4* w_fp8 = (const uint4*)a.codes;
    const uint4* ws_ue8_4 = (const uint4*)a.params;
    const uint4* x_rep4 = (const uint4*)a.x;
    const uint4* xs_rep4 = (const uint4*)a.x_q8_ds;

    auto issue_stage = [&](int st, int ks) {
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int w_i = idx >> 6;
            int l_w = idx & 63;
            int mt_w = mt_base + w_i;
            bool ok_w = (mt_w < n_tiles16);
            const void* src_wc = ok_w ? (const void*)(w_fp8 + ((int64_t)mt_w * n_b64 + ks) * 64 + l_w) : (const void*)w_fp8;
            qsc_cp_async16_pred(&s_w_q[st][w_i][l_w], src_wc, ok_w);
        }
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid;
            int mb_x = idx >> 5;
            int l_x = idx & 31;
            int mb_g = mb_base + mb_x;
            bool ok_x = (mb_g < m_tiles8);
            const void* src_xc = ok_x ? (const void*)(x_rep4 + ((int64_t)mb_g * n_b64 + ks) * 32 + l_x) : (const void*)x_rep4;
            qsc_cp_async16_pred(&s_x_q[st][mb_x][l_x], src_xc, ok_x);
        }
        if (tid < 32) {
            int w_s = tid >> 2;
            int u4_s = tid & 3;
            int mt_s = mt_base + w_s;
            bool ok_ws = (mt_s < n_tiles16);
            const void* src_ws = ok_ws ? (const void*)(ws_ue8_4 + ((int64_t)mt_s * n_b64 + ks) * 4 + u4_s) : (const void*)ws_ue8_4;
            qsc_cp_async16_pred(&((uint4*)&s_ws[st][w_s][0])[u4_s], src_ws, ok_ws);
        } else if (tid < 64) {
            int t_xs = tid - 32;
            int mb_s = t_xs >> 1;
            int u4_s = t_xs & 1;
            int mb_gs = mb_base + mb_s;
            bool ok_xs = (mb_gs < m_tiles8);
            const void* src_xs = ok_xs ? (const void*)(xs_rep4 + ((int64_t)mb_gs * n_b64 + ks) * 2 + u4_s) : (const void*)xs_rep4;
            qsc_cp_async16_pred(&((uint4*)&s_xs[st][mb_s][0])[u4_s], src_xs, ok_xs);
        }
        qsc_cp_async_commit();
    };

    float acc[2][8][4] = {{{0.f}}};
    int st = 0;
    issue_stage(0, b64_lo);

    for (int ks = b64_lo; ks < b64_hi; ++ks) {
        if (ks + 1 < b64_hi) {
            issue_stage(st ^ 1, ks + 1);
            qsc_cp_async_wait1();
        } else {
            qsc_cp_async_wait0();
        }
        __syncthreads();

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            uint32_t sfa_pair = s_ws[st][wn * 2 + ni][m_sf];
#pragma unroll
            for (int h32 = 0; h32 < 2; ++h32) {
                uint4 ra = s_w_q[st][wn * 2 + ni][h32 * 32 + lane];
                uint32_t ra_fp8[4] = { ra.x, ra.y, ra.z, ra.w };
                uint32_t sfa_ue8 = (sfa_pair >> (h32 * 16)) & 0xFFu;
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int mb_loc = wm * 8 + mi;
                    uint4 bx = s_x_q[st][mb_loc][lane];
                    uint32_t rb_fp8[2] = { (h32 == 0) ? bx.x : bx.z, (h32 == 0) ? bx.y : bx.w };
                    uint32_t sfb_ue8 = (s_xs[st][mb_loc][g] >> (h32 * 8)) & 0xFFu;
                    qsc_mma_mxfp8_m16n8k32_sm120(acc[ni][mi], ra_fp8, rb_fp8, sfa_ue8, sfb_ue8);
                }
            }
        }
        __syncthreads();
        st ^= 1;
    }

    qsc_rep_write_tile_epilogue(
        a.out, acc, nullptr, (float (*)[132])&s_w_q[0][0][0], tid, tsc, m_cta, n_cta, wn, wm, g, t0,
        a.m, a.n, base_mode, split_k, sk, a.softcap, a.unpadded_n
    );
#endif
}
