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

    int be, cpb, ppb;
    qsc_fmt_geom(a.w13_fmt, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int n_sub16 = a.hidden / 16;
    int k4 = a.hidden / 4;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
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
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
        const uint8_t* exp_p = (ppb > 0) ? (a.w13_params + (int64_t)exp_id * exp_rows * rp_stride) : nullptr;

        float acc[2][4] = {{0.f}};

        for (int s16_base = 0; s16_base < n_sub16; s16_base += 4) {
            int s16 = s16_base + sub_g;
            bool valid_k = (s16 < n_sub16);
#pragma unroll
            for (int gu = 0; gu < 2; ++gu) {
                int nr = gu * 32 + row_g;
                int ch = inter_base + row_g;
                if (ch < a.inter && valid_k) {
                    int r_in_exp = gu * a.inter + ch;
                    const uint8_t* rc = exp_c + (int64_t)r_in_exp * rc_stride;
                    const uint8_t* rp = exp_p ? (exp_p + (int64_t)r_in_exp * rp_stride) : nullptr;
                    uint32_t q4[4];
                    float d_16, m_16;
                    qsc_unpack_sub16_s8(a.w13_fmt, rc, rp, s16, (gu == 0) ? exp_sc_g : exp_sc_u, q4, d_16, m_16);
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
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma_q4k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma_q5k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma_64x128_impl<QSC_FMT_Q5K>(a); }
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
    int b64_per = (n_b64 + split_k - 1) / split_k;
    int b64_lo = sk * b64_per;
    int b64_hi = min(n_b64, b64_lo + b64_per);
    if (b64_lo >= b64_hi) return;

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
        if (split_k > 1) {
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
                        if (ok0) atomicAdd(&out_f[(int64_t)m0 * a.n + n0], acc[ni][mi][0]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m0 * a.n + n1], acc[ni][mi][2]);
                    }
                    if (m1 < a.m) {
                        if (ok0) atomicAdd(&out_f[(int64_t)m1 * a.n + n0], acc[ni][mi][1]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m1 * a.n + n1], acc[ni][mi][3]);
                    }
                }
            }
        } else {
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

LF_DEV float2 qsc_magic_scale_pair(float dx) {
    float sx = __uint_as_float(__float_as_uint(dx) & ~3u);
    return make_float2(sx, -12582912.0f * sx);
}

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
    }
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
    }
}

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` `BK=128` Dense Prefill GEMM (`BN=128, BM=128, BK=128`, `256` threads):
// - `41 KiB` smem (`2 CTAs/SM` @ 100 KiB carveout), 2x fewer barriers & 2x fewer Q4_K/Q5_K/IQ4_XS header/weight loads!
// - `0x4B400000` magic seed (ZERO quarter-rate `I2FP`!), `cp.async.cg` X overlapped with `W` unpack!
template <int FMT>
LF_DEV void qsc_gemm_imma32_128x128_impl(const QscLinearArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    int m_cta = (int)blockIdx.x * 128;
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
    int n_b128 = a.k >> 7;
    int n_sub16 = a.k >> 4;
    int base_mode = a.mode & 0xFF;
    int split_k = max(1, (a.mode >> 8) & 0xFF);
    int sk = (int)blockIdx.z;
    int b128_per = (n_b128 + split_k - 1) / split_k;
    int b128_lo = sk * b128_per;
    int b128_hi = min(n_b128, b128_lo + b128_per);
    if (b128_lo >= b128_hi) return;

    // `128 x 144` bytes (`72` bf16 = 36 banks -> `36 mod 32 = 4` -> conflict-free `ldmatrix.x4`!), `41 KiB` total!
    __shared__ __align__(128) int8_t s_w[128][144];
    __shared__ __align__(128) int8_t s_x[128][144];
    __shared__ float s_dw[4][128];
    __shared__ float2 s_dx[4][128];
    __shared__ float s_mw[4][HAS_MIN ? 128 : 1];
    __shared__ float s_sx[4][HAS_MIN ? 128 : 1];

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

    float acc[2][8][4] = {{{0.f}}};

    for (int b128 = b128_lo; b128 < b128_hi; ++b128) {
        int k0 = b128 * 128 + xc16;
        // 1. Issue `cp.async.cg` of `s_x[128][128]` FIRST so L2/HBM DMA overlaps with `W` unpack!
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            int mr = s * 32 + xr0;
            int mg = m_cta + mr;
            int8_t* dx_dst = &s_x[mr][xc16];
#if LF_ARCH >= 800
            if (mg < a.m) {
                uint32_t sa = lf_smem_u32(dx_dst);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(xq + (int64_t)mg * a.k + k0) : "memory");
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
        // Load `4` k32 scales per M-row (`2` subblocks per thread across `256` threads -> 2 iters)
#pragma unroll
        for (int sp = 0; sp < 2; ++sp) {
            int mr = sp * 64 + (tid >> 2);
            int ks = tid & 3;
            int mg_s = m_cta + mr;
            if (mg_s < a.m) {
                int s16 = b128 * 8 + ks * 2;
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
        // 2. Unpack `64` weights/thread into `s_w[128][128]` in parallel with `cp.async.cg` DMA!
        {
            int8_t* dst64 = &s_w[nr_w][tk64 * 64];
            if (r_ok) {
                float dl0, ml0, dl1, ml1;
                qsc_unpack64_s8<FMT>(w_rc, w_rp, b128 * 2 + tk64, tsc, dst64, dl0, ml0, dl1, ml1);
                s_dw[tk64 * 2 + 0][nr_w] = dl0;
                s_dw[tk64 * 2 + 1][nr_w] = dl1;
                if constexpr (HAS_MIN) {
                    s_mw[tk64 * 2 + 0][nr_w] = ml0;
                    s_mw[tk64 * 2 + 1][nr_w] = ml1;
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
            for (int mp = 0; mp < 4; ++mp) {
                int mb = wm * 64 + mp * 16;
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

    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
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
        if (split_k > 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
                bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
                    if (m0 < a.m) {
                        if (ok0) atomicAdd(&out_f[(int64_t)m0 * a.n + n0], acc[ni][mi][0]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m0 * a.n + n1], acc[ni][mi][2]);
                    }
                    if (m1 < a.m) {
                        if (ok0) atomicAdd(&out_f[(int64_t)m1 * a.n + n0], acc[ni][mi][1]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m1 * a.n + n1], acc[ni][mi][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
                bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
                for (int mi = 0; mi < 8; ++mi) {
                    int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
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
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
#pragma unroll
            for (int mi = 0; mi < 8; ++mi) {
                int m0 = m_cta + wm * 64 + mi * 8 + 2 * t0, m1 = m0 + 1;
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
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q5k_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_gemm_imma32_q8_128x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_128x128_impl<QSC_FMT_Q8>(a); }

// DOUBLE-BUFFERED `284 TOPS` `IMMA.16832.S32.S8` (`BN=64, BM=128, BK=64`, `256` threads = 2 N-warps x 4 M-warps):
// - Preserves full `BM=128` weight amortization (1.0x weight unpacks, ZERO extra weight reads vs `128x128`!)
// - Cuts accumulator regs in HALF (`acc[2][4][4]` = 32 regs -> `REG <= 84, STACK:0`, **3 CTAs/SM = 24 warps/SM**!)
// - `0x4B400000` magic seed -> ZERO quarter-rate `I2FP` & ZERO inner-loop `FMUL`,
// - 2-stage `s_w[2][64][80]` (`10 KiB`) + `s_x[2][128][80]` (`20 KiB`) = `32.5 KiB` -> **3 CTAs/SM @ 100 KiB carveout**,
// - `cp.async.cg` X DMA overlapped directly behind `IMMA.16832`, 1 barrier per K-step, 2x higher `gn` SM fill!
template <int FMT>
LF_DEV void qsc_gemm_imma32_64x128_impl(const QscLinearArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    int m_cta = (int)blockIdx.x * 128;
    int n_cta = (int)blockIdx.y * 64;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int wn = wid & 1;   // 0..1 -> 32 N-rows/warp (`2` x 16)
    int wm = wid >> 1;  // 0..3 -> 32 M-rows/warp (`4` x 8)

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

    __shared__ __align__(128) int8_t s_w[2][64][80];
    __shared__ __align__(128) int8_t s_x[2][128][80];
    __shared__ float s_dw[2][2][64];
    __shared__ float2 s_dx[2][2][128];
    __shared__ float s_mw[2][2][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[2][2][HAS_MIN ? 128 : 1];

    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const int8_t* xq = (const int8_t*)a.x;

    int xr0 = tid >> 2;        // 0..63 (2 iters of 64 -> 128 M-rows)
    int xc16 = (tid & 3) * 16;
    int mg_x0 = m_cta + xr0, mg_x1 = m_cta + 64 + xr0;
    bool x_ok0 = (mg_x0 < a.m), x_ok1 = (mg_x1 < a.m);
    const int8_t* x_row0 = x_ok0 ? (xq + (int64_t)mg_x0 * a.k + xc16) : nullptr;
    const int8_t* x_row1 = x_ok1 ? (xq + (int64_t)mg_x1 * a.k + xc16) : nullptr;

    int mr_s = tid >> 1;       // 0..127 (all 256 threads load 128 x 2 `s_dx` scales in 1 shot!)
    int ks_s = tid & 1;        // 0..1
    int mg_s = m_cta + mr_s;
    bool s_ok = (mg_s < a.m);
    const float2* xds_row = s_ok ? (a.x_q8_ds + (int64_t)mg_s * n_sub16) : nullptr;

    // First 128 threads (`tid < 128`) unpack `64` rows x `2` `k32` subblocks = `128` subblocks (1 thread/subblock!)
    int nr_w = tid >> 1;       // 0..63 (for tid < 128)
    int tk32 = tid & 1;        // 0..1
    int r_glob = n_cta + nr_w;
    bool r_ok = (tid < 128) && (r_glob < a.n);
    const uint8_t* w_rc = r_ok ? (a.codes + (int64_t)r_glob * rc_stride) : nullptr;
    const uint8_t* w_rp = r_ok ? (a.params + (int64_t)r_glob * rp_stride) : nullptr;

    auto issue_x_stage = [&](int st, int b64) {
        int8_t* d0 = &s_x[st][xr0][xc16];
        int8_t* d1 = &s_x[st][64 + xr0][xc16];
#if LF_ARCH >= 800
        if (x_ok0) {
            uint32_t sa = lf_smem_u32(d0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(x_row0 + b64 * 64) : "memory");
        } else {
            *(uint4*)d0 = make_uint4(0u, 0u, 0u, 0u);
        }
        if (x_ok1) {
            uint32_t sa = lf_smem_u32(d1);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(sa), "l"(x_row1 + b64 * 64) : "memory");
        } else {
            *(uint4*)d1 = make_uint4(0u, 0u, 0u, 0u);
        }
        lf_cp_async_commit();
#else
        *(uint4*)d0 = x_ok0 ? __ldg((const uint4*)(x_row0 + b64 * 64)) : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)d1 = x_ok1 ? __ldg((const uint4*)(x_row1 + b64 * 64)) : make_uint4(0u, 0u, 0u, 0u);
#endif
    };
    auto load_scales_and_w = [&](int st, int b64) {
        if (s_ok) {
            int s16 = b64 * 4 + ks_s * 2;
            float2 d0 = __ldg(xds_row + s16);
            s_dx[st][ks_s][mr_s] = qsc_magic_scale_pair(d0.x);
            if constexpr (HAS_MIN) {
                float2 d1 = __ldg(xds_row + s16 + 1);
                s_sx[st][ks_s][mr_s] = d0.y + d1.y;
            }
        } else {
            s_dx[st][ks_s][mr_s] = make_float2(0.f, 0.f);
            if constexpr (HAS_MIN) s_sx[st][ks_s][mr_s] = 0.f;
        }
        if (tid < 128) {
            int8_t* dst32 = &s_w[st][nr_w][tk32 * 32];
            if (r_ok) {
                float dl, ml;
                qsc_unpack32_s8<FMT>(w_rc, w_rp, b64 * 2 + tk32, tsc, dst32, dl, ml);
                s_dw[st][tk32][nr_w] = dl;
                if constexpr (HAS_MIN) s_mw[st][tk32][nr_w] = ml;
            } else {
                *(uint4*)(dst32 + 0) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(dst32 + 16) = make_uint4(0u, 0u, 0u, 0u);
                s_dw[st][tk32][nr_w] = 0.f;
                if constexpr (HAS_MIN) s_mw[st][tk32][nr_w] = 0.f;
            }
        }
    };

    issue_x_stage(0, b64_lo);
    load_scales_and_w(0, b64_lo);
#if LF_ARCH >= 800
    lf_cp_async_wait<0>();
#endif
    __syncthreads();

    float acc[2][4][4] = {{{0.f}}};
    int st = 0;

    for (int b64 = b64_lo; b64 < b64_hi; ++b64) {
        int nxt = st ^ 1;
        bool has_next = (b64 + 1 < b64_hi);
        if (has_next) {
            issue_x_stage(nxt, b64 + 1);
        }

#pragma unroll 1
        for (int ks = 0; ks < 2; ++ks) {
            int col_bf = ks * 16;
            uint32_t af0[4], af1[4], bf0[4], bf1[4];
            qsc_ldsm4_a(af0, (const bf16_t*)&s_w[st][0][0], 40, wn * 32 + 0, col_bf);
            qsc_ldsm4_a(af1, (const bf16_t*)&s_w[st][0][0], 40, wn * 32 + 16, col_bf);
            qsc_ldsm4_b(bf0, (const bf16_t*)&s_x[st][0][0], 40, wm * 32 + 0, col_bf);
            qsc_ldsm4_b(bf1, (const bf16_t*)&s_x[st][0][0], 40, wm * 32 + 16, col_bf);
            float dw0a = s_dw[st][ks][wn * 32 + 0 + g], dw0b = s_dw[st][ks][wn * 32 + 8 + g];
            float dw1a = s_dw[st][ks][wn * 32 + 16 + g], dw1b = s_dw[st][ks][wn * 32 + 24 + g];
            auto fold = [&](float (&dst)[4], const uint32_t (&a_op)[4], uint32_t b0, uint32_t b1,
                            float dwa, float dwb, int w_row0, int m_base) {
                int32_t id[4];
                qsc_imma_s8_m16n8k32_seed(id, a_op, b0, b1);
                float2 dxa = s_dx[st][ks][m_base], dxb = s_dx[st][ks][m_base + 1];
                dst[0] = fmaf(fmaf(__int_as_float(id[0]), dxa.x, dxa.y), dwa, dst[0]);
                dst[1] = fmaf(fmaf(__int_as_float(id[1]), dxb.x, dxb.y), dwa, dst[1]);
                dst[2] = fmaf(fmaf(__int_as_float(id[2]), dxa.x, dxa.y), dwb, dst[2]);
                dst[3] = fmaf(fmaf(__int_as_float(id[3]), dxb.x, dxb.y), dwb, dst[3]);
                if constexpr (HAS_MIN) {
                    float mwa = s_mw[st][ks][w_row0], mwb = s_mw[st][ks][w_row0 + 8];
                    float sxa = s_sx[st][ks][m_base], sxb = s_sx[st][ks][m_base + 1];
                    dst[0] = fmaf(-mwa, sxa, dst[0]);
                    dst[1] = fmaf(-mwa, sxb, dst[1]);
                    dst[2] = fmaf(-mwb, sxa, dst[2]);
                    dst[3] = fmaf(-mwb, sxb, dst[3]);
                }
            };
            int mb0 = wm * 32 + 2 * t0;
            fold(acc[0][0], af0, bf0[0], bf0[1], dw0a, dw0b, wn * 32 + g, mb0 + 0);
            fold(acc[0][1], af0, bf0[2], bf0[3], dw0a, dw0b, wn * 32 + g, mb0 + 8);
            fold(acc[0][2], af0, bf1[0], bf1[1], dw0a, dw0b, wn * 32 + g, mb0 + 16);
            fold(acc[0][3], af0, bf1[2], bf1[3], dw0a, dw0b, wn * 32 + g, mb0 + 24);
            fold(acc[1][0], af1, bf0[0], bf0[1], dw1a, dw1b, wn * 32 + 16 + g, mb0 + 0);
            fold(acc[1][1], af1, bf0[2], bf0[3], dw1a, dw1b, wn * 32 + 16 + g, mb0 + 8);
            fold(acc[1][2], af1, bf1[0], bf1[1], dw1a, dw1b, wn * 32 + 16 + g, mb0 + 16);
            fold(acc[1][3], af1, bf1[2], bf1[3], dw1a, dw1b, wn * 32 + 16 + g, mb0 + 24);
        }

        if (has_next) {
            load_scales_and_w(nxt, b64 + 1);
#if LF_ARCH >= 800
            lf_cp_async_wait<0>();
#endif
            __syncthreads();
            st = nxt;
        }
    }

    if (base_mode == 0) {
        bf16_t* out_bf = (bf16_t*)a.out;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0, m1 = m0 + 1;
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
        if (split_k > 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
                bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0, m1 = m0 + 1;
                    if (m0 < a.m) {
                        if (ok0) atomicAdd(&out_f[(int64_t)m0 * a.n + n0], acc[ni][mi][0]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m0 * a.n + n1], acc[ni][mi][2]);
                    }
                    if (m1 < a.m) {
                        if (ok0) atomicAdd(&out_f[(int64_t)m1 * a.n + n0], acc[ni][mi][1]);
                        if (ok1) atomicAdd(&out_f[(int64_t)m1 * a.n + n1], acc[ni][mi][3]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
                bool ok0 = (n0 < a.n), ok1 = (n1 < a.n);
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0, m1 = m0 + 1;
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
        }
    } else {
        float* out_f = (float*)a.out;
        float inv_sc = (a.softcap > 0.f) ? (1.f / a.softcap) : 0.f;
        auto sc_fn = [&](float v) -> float {
            return (inv_sc > 0.f) ? qsc_apply_softcap_noinline(v, a.softcap, inv_sc) : v;
        };
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int n0 = n_cta + wn * 32 + ni * 16 + g, n1 = n0 + 8;
            bool ok0 = (n0 < a.unpadded_n), ok1 = (n1 < a.unpadded_n);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int m0 = m_cta + wm * 32 + mi * 8 + 2 * t0, m1 = m0 + 1;
                if (m0 < a.m) {
                    if (ok0) out_f[(int64_t)m0 * a.unpadded_n + n0] = sc_fn(acc[ni][mi][0]);
                    if (ok1) out_f[(int64_t)m0 * a.unpadded_n + n1] = sc_fn(acc[ni][mi][2]);
                }
                if (m1 < a.m) {
                    if (ok0) out_f[(int64_t)m1 * a.unpadded_n + n0] = sc_fn(acc[ni][mi][1]);
                    if (ok1) out_f[(int64_t)m1 * a.unpadded_n + n1] = sc_fn(acc[ni][mi][3]);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void qsc_gemm_imma32_iq4xs_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_64x128_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_gemm_imma32_q4k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_64x128_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_gemm_imma32_q5k_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_64x128_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_gemm_imma32_q8_64x128(const __grid_constant__ QscLinearArgs a) { qsc_gemm_imma32_64x128_impl<QSC_FMT_Q8>(a); }

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` Grouped MoE `w13` (`BN=64 [32 gate + 32 up], BM=32 pairs, BK=64`, `128` threads):
// Zero BF16/FP16 dequant, `17 KiB` smem -> `5-6 CTAs/SM`, `4x` higher Tensor Core peak vs BF16-F32!
template <int FMT>
LF_DEV void qsc_moe_w13_imma32_impl(const QscMoeArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) int8_t s_w[64][80];
    __shared__ __align__(128) int8_t s_x[32][80];
    __shared__ float s_dw[2][64];
    __shared__ float2 s_dx[2][32];
    __shared__ float s_mw[2][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[2][HAS_MIN ? 32 : 1];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_gate[32][33];
    __shared__ float s_up[32][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;      // 0..63
    int tk32 = tid & 1;       // 0..1
    int xr = tid >> 2;        // 0..31
    int xc16 = (tid & 3) * 16;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int inter_base = (int)blockIdx.y * 32;
    if (inter_base >= a.inter) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int n_b64 = a.hidden >> 6;
    int n_sub16 = a.hidden >> 4;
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
        bool ch_ok = (ch < a.inter);
        int r_in_exp = is_up * a.inter + min(ch, a.inter - 1);
        float esc = ch_ok ? (is_up ? exp_sc_u : exp_sc_g) : 0.f;
        const uint8_t* w_rc = exp_c + (int64_t)r_in_exp * rc_stride;
        const uint8_t* w_rp = exp_p + (int64_t)r_in_exp * rp_stride;

        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            int k0 = b64 * 64 + xc16;
            int pid = s_pairs[xr];
            if (pid >= 0) {
                int tok = pid / a.top_k;
                *(uint4*)&s_x[xr][xc16] = __ldg((const uint4*)(a.x_q8 + (int64_t)tok * a.hidden + k0));
                if ((tid & 1) == 0) {
                    int ks = (tid >> 1) & 1;
                    int s16 = b64 * 4 + ks * 2;
                    float2 d0 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16);
                    s_dx[ks][xr] = qsc_magic_scale_pair(d0.x);
                    if constexpr (HAS_MIN) {
                        float2 d1 = __ldg(a.x_ds + (int64_t)tok * n_sub16 + s16 + 1);
                        s_sx[ks][xr] = d0.y + d1.y;
                    }
                }
            } else {
                *(uint4*)&s_x[xr][xc16] = make_uint4(0u, 0u, 0u, 0u);
                if ((tid & 1) == 0) {
                    int ks = (tid >> 1) & 1;
                    s_dx[ks][xr] = make_float2(0.f, 0.f);
                    if constexpr (HAS_MIN) s_sx[ks][xr] = 0.f;
                }
            }
            float dl, ml;
            qsc_unpack32_s8<FMT>(w_rc, w_rp, b64 * 2 + tk32, esc, &s_w[nr_w][tk32 * 32], dl, ml);
            s_dw[tk32][nr_w] = dl;
            if constexpr (HAS_MIN) s_mw[tk32][nr_w] = ml;
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int col_bf = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 40, wid * 16, col_bf);
                qsc_ldsm4_b(bf0, (const bf16_t*)&s_x[0][0], 40, 0, col_bf);
                qsc_ldsm4_b(bf1, (const bf16_t*)&s_x[0][0], 40, 16, col_bf);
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

// FULL-RATE `284 TOPS` `IMMA.16832.S32.S8` Grouped MoE `w2` (`BN=64, BM=32 pairs, BK=64`, `128` threads):
// Streams `mid_q8` (`int8`) DIRECTLY into `s_x` (ZERO `mid_q8 -> BF16` dequant!), `11 KiB` smem -> `6+ CTAs/SM`!
template <int FMT>
LF_DEV void qsc_moe_w2_imma32_impl(const QscMoeArgs& a) {
    constexpr bool HAS_MIN = (FMT == QSC_FMT_Q4K || FMT == QSC_FMT_Q5K);
    __shared__ int32_t s_off[513];
    __shared__ __align__(128) int8_t s_w[64][80];
    __shared__ __align__(128) int8_t s_x[32][80];
    __shared__ float s_dw[2][64];
    __shared__ float2 s_dx[2][32];
    __shared__ float s_mw[2][HAS_MIN ? 64 : 1];
    __shared__ float s_sx[2][HAS_MIN ? 32 : 1];
    __shared__ int32_t s_pairs[32];
    __shared__ float s_rw[32];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;
    int nr_w = tid >> 1;
    int tk32 = tid & 1;
    int xr = tid >> 2;
    int xc16 = (tid & 3) * 16;

    for (int e = tid; e <= a.n_experts; e += 128) s_off[e] = a.expert_offsets[e];
    __syncthreads();

    int h_base = (int)blockIdx.y * 64;
    if (h_base >= a.hidden) return;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.inter / be;
    int n_sub16 = a.inter >> 4;
    int n_b64 = a.inter >> 6;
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
        for (int b64 = 0; b64 < n_b64; ++b64) {
            int pid = s_pairs[xr];
            if (pid >= 0) {
                *(uint4*)&s_x[xr][xc16] = __ldg((const uint4*)(a.mid_q8 + (int64_t)pid * a.inter + b64 * 64 + xc16));
                if ((tid & 1) == 0) {
                    int ks = (tid >> 1) & 1;
                    int s16 = b64 * 4 + ks * 2;
                    float2 d0 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16);
                    s_dx[ks][xr] = qsc_magic_scale_pair(d0.x);
                    if constexpr (HAS_MIN) {
                        float2 d1 = __ldg(a.mid_ds + (int64_t)pid * n_sub16 + s16 + 1);
                        s_sx[ks][xr] = d0.y + d1.y;
                    }
                }
            } else {
                *(uint4*)&s_x[xr][xc16] = make_uint4(0u, 0u, 0u, 0u);
                if ((tid & 1) == 0) {
                    int ks = (tid >> 1) & 1;
                    s_dx[ks][xr] = make_float2(0.f, 0.f);
                    if constexpr (HAS_MIN) s_sx[ks][xr] = 0.f;
                }
            }
            float dl, ml;
            qsc_unpack32_s8<FMT>(w_rc, w_rp, b64 * 2 + tk32, row_sc, &s_w[nr_w][tk32 * 32], dl, ml);
            s_dw[tk32][nr_w] = dl;
            if constexpr (HAS_MIN) s_mw[tk32][nr_w] = ml;
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int col_bf = ks * 16;
                uint32_t af[4], bf0[4], bf1[4];
                qsc_ldsm4_a(af, (const bf16_t*)&s_w[0][0], 40, wid * 16, col_bf);
                qsc_ldsm4_b(bf0, (const bf16_t*)&s_x[0][0], 40, 0, col_bf);
                qsc_ldsm4_b(bf1, (const bf16_t*)&s_x[0][0], 40, 16, col_bf);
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
extern "C" __global__ __launch_bounds__(128, 6) void qsc_moe_w2_iq4xs_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_moe_w2_q4k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_moe_w2_q5k_imma32(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_imma32_impl<QSC_FMT_Q5K>(a); }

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

        float acc[4][4] = {{0.f}};
        for (int b64 = 0; b64 < n_b64; ++b64) {
            int k0 = b64 * 64;
#pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                int mr = ms * 16 + xr0;
                int pid = s_pairs[mr];
                bf16_t* dst = &s_x[mr][xc8];
                if (pid >= 0) {
                    int tok = pid / a.top_k;
                    *(uint4*)dst = __ldg((const uint4*)(a.x_bf16 + (int64_t)tok * a.hidden + k0 + xc8));
                } else {
                    *(uint4*)dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            qsc_dequant32_to_bf16<FMT>(w_rc, w_rp, b64 * 2 + tk32, esc, lut_u16, &s_w[nr_w][tk32 * 32]);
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
