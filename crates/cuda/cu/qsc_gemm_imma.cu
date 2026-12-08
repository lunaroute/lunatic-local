// Ampere+ (`sm_86` 284 TOPS / `sm_120a`) `IMMA.16816` (`m16n8k16.s32.s8.s8.s32`) Tensor-Core GEMM & Grouped MoE
// over all 15 quantized canonical `.qsc` formats (`IQ4_XS`, `NVFP4`, `Q8_0`, `Q5_0`, `K-quants`, `IQ2/3/4`).
#include "qsc_common.cuh"

// Dense `IMMA.16816` Tensor-Core GEMM (`grid = [ceil(N / 64), ceil(M / 32), 1], block = [128, 1, 1]` = 4 warps):
// - CTA tile: `BN = 64` weight rows (`1` warp = `16` weight rows) × `BM = 32` token rows (`4` `n=8` IMMA tiles/warp), `BK = 16`.
// - Each weight block is unpacked ONCE into registers/smem and reused across all `32` token rows via `4 x IMMA.16816` (`284 TOPS`)!
LF_KERNEL(qsc_gemm_imma_64x32, QscLinearArgs) {
    __shared__ __align__(16) uint32_t s_wq[64][4];   // [64 rows][16 s8 = 4 u32]
    __shared__ float s_wd[64];
    __shared__ float s_wm[64];
    __shared__ __align__(16) uint32_t s_xq[32][4];   // [32 tokens][16 s8 = 4 u32]
    __shared__ float2 s_xds[32];

    int n_cta = (int)blockIdx.x * 64;
    int m_cta = (int)blockIdx.y * 32;
    if (n_cta >= a.n || m_cta >= a.m || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;  // 0..7
    int t0 = lane & 3;  // 0..3
    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;

    // Scalar fallback (`F32`/`F16`/`BF16`) for small auxiliary matrices
    if (a.fmt == QSC_FMT_F32 || a.fmt == QSC_FMT_F16 || a.fmt == QSC_FMT_BF16) {
        int elem_b = (a.fmt == QSC_FMT_F32) ? 4 : 2;
        const bf16_t* xb = (const bf16_t*)a.x;
        for (int nr = wid * 16; nr < wid * 16 + 16; ++nr) {
            int row = n_cta + nr;
            if (row >= a.n) break;
            const uint8_t* rc = a.codes + (int64_t)row * a.k * elem_b;
            for (int mr = 0; mr < 32 && m_cta + mr < a.m; ++mr) {
                int m = m_cta + mr;
                float acc = 0.f;
                for (int col = lane; col < a.k; col += 32) {
                    float wv = qsc_read_scalar_elem(a.fmt, rc, col, tsc);
                    float xv = a.x_is_q8
                        ? ((float)((const int8_t*)a.x)[(int64_t)m * a.k + col] * a.x_q8_ds[(int64_t)m * (a.k / 16) + (col >> 4)].x)
                        : lf_bf(xb[(int64_t)m * a.k + col]);
                    acc = fmaf(wv, xv, acc);
                }
                float sum = lf_warp_sum(acc);
                if (lane == 0) {
                    qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
                }
            }
        }
        return;
    }

    int be, cpb, ppb;
    qsc_fmt_geom(a.fmt, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_sub16 = a.k / 16;
    const uint32_t* xq_all = (const uint32_t*)a.x;
    int k4 = a.k / 4;

    float acc[4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[mi][j] = 0.f;
    }

    for (int s16 = 0; s16 < n_sub16; ++s16) {
        // 128 threads unpack 64 weight rows (threads 0..63) and stage 32 activation rows (threads 64..95) concurrently!
        if (tid < 64) {
            int r_glob = n_cta + tid;
            if (r_glob < a.n) {
                const uint8_t* rc = a.codes + (int64_t)r_glob * n_blocks * cpb;
                const uint8_t* rp = (ppb > 0) ? (a.params + (int64_t)r_glob * n_blocks * ppb) : nullptr;
                uint32_t q4[4];
                float d_16, m_16;
                qsc_unpack_sub16_s8(a.fmt, rc, rp, s16, tsc, q4, d_16, m_16);
                s_wq[tid][0] = q4[0];
                s_wq[tid][1] = q4[1];
                s_wq[tid][2] = q4[2];
                s_wq[tid][3] = q4[3];
                s_wd[tid] = d_16;
                s_wm[tid] = m_16;
            } else {
                s_wq[tid][0] = 0u; s_wq[tid][1] = 0u; s_wq[tid][2] = 0u; s_wq[tid][3] = 0u;
                s_wd[tid] = 0.f; s_wm[tid] = 0.f;
            }
        } else if (tid < 96) {
            int mr = tid - 64;
            int m_glob = m_cta + mr;
            if (m_glob < a.m) {
                const uint32_t* xp = xq_all + (int64_t)m_glob * k4 + s16 * 4;
                s_xq[mr][0] = xp[0];
                s_xq[mr][1] = xp[1];
                s_xq[mr][2] = xp[2];
                s_xq[mr][3] = xp[3];
                s_xds[mr] = a.x_q8_ds[(int64_t)m_glob * n_sub16 + s16];
            } else {
                s_xq[mr][0] = 0u; s_xq[mr][1] = 0u; s_xq[mr][2] = 0u; s_xq[mr][3] = 0u;
                s_xds[mr] = make_float2(0.f, 0.f);
            }
        }
        __syncthreads();

        int wr0 = wid * 16 + g;
        int wr1 = wr0 + 8;
        uint32_t a0 = s_wq[wr0][t0];
        uint32_t a1 = s_wq[wr1][t0];
        float wd0 = s_wd[wr0], wm0 = s_wm[wr0];
        float wd1 = s_wd[wr1], wm1 = s_wm[wr1];

#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            int mr_base = mi * 8;
            uint32_t b0 = s_xq[mr_base + g][t0];
            int c[4] = {0, 0, 0, 0};
            lf_imma_m16n8k16_s8(c, a0, a1, b0);

            float2 ds0 = s_xds[mr_base + 2 * t0 + 0];
            float2 ds1 = s_xds[mr_base + 2 * t0 + 1];
            acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
            acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
            acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
            acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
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

// Grouped MoE `w13` (`gate + up -> SiTU/SwiGLU -> Q8_1_16`) on `IMMA.16816` Tensor Cores (`284 TOPS`):
// `grid = [grid_batches, ceil(inter / 32), 1], block = [128, 1, 1]` (4 warps: warps 0..1 = `32` gate rows, warps 2..3 = `32` up rows,
// `BM = 16` routed tokens per tile, fused inline `Q8_1_16` quantization into `mid_q8` + `mid_ds`!).
LF_KERNEL(qsc_moe_w13_act_imma, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][4]; // [0..32) gate rows, [32..64) up rows
    __shared__ float s_wd[64];
    __shared__ float s_wm[64];
    __shared__ __align__(16) uint32_t s_xq[16][4];
    __shared__ float2 s_xds[16];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_gate[16][33];
    __shared__ float s_up[16][33];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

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
    const uint32_t* xq_all = (const uint32_t*)a.x_q8;

    // Count total 16-token tiles across all experts dynamically from device `expert_offsets` (CUDA Graph safe!)
    int total_tiles = 0;
    for (int e = 0; e < a.n_experts; ++e) {
        int cnt = s_off[e + 1] - s_off[e];
        total_tiles += (cnt + 15) >> 4;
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

        float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + exp_id) : 1.f;
        int64_t exp_rows = 2LL * a.inter;
        const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * n_blocks * cpb;
        const uint8_t* exp_p = (ppb > 0) ? (a.w13_params + (int64_t)exp_id * exp_rows * n_blocks * ppb) : nullptr;

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int s16 = 0; s16 < n_sub16; ++s16) {
            if (tid < 64) {
                int ch = inter_base + (tid & 31);
                int r_in_exp = (tid < 32) ? ch : (a.inter + ch);
                if (ch < a.inter) {
                    const uint8_t* rc = exp_c + (int64_t)r_in_exp * n_blocks * cpb;
                    const uint8_t* rp = exp_p ? (exp_p + (int64_t)r_in_exp * n_blocks * ppb) : nullptr;
                    uint32_t q4[4];
                    float d_16, m_16;
                    qsc_unpack_sub16_s8(a.w13_fmt, rc, rp, s16, exp_sc, q4, d_16, m_16);
                    s_wq[tid][0] = q4[0]; s_wq[tid][1] = q4[1]; s_wq[tid][2] = q4[2]; s_wq[tid][3] = q4[3];
                    s_wd[tid] = d_16; s_wm[tid] = m_16;
                } else {
                    s_wq[tid][0] = 0u; s_wq[tid][1] = 0u; s_wq[tid][2] = 0u; s_wq[tid][3] = 0u;
                    s_wd[tid] = 0.f; s_wm[tid] = 0.f;
                }
            } else if (tid < 80) {
                int mr = tid - 64;
                int pid = s_pairs[mr];
                if (pid >= 0) {
                    int tok = pid / a.top_k;
                    const uint32_t* xp = xq_all + (int64_t)tok * k4 + s16 * 4;
                    s_xq[mr][0] = xp[0]; s_xq[mr][1] = xp[1]; s_xq[mr][2] = xp[2]; s_xq[mr][3] = xp[3];
                    s_xds[mr] = a.x_ds[(int64_t)tok * n_sub16 + s16];
                } else {
                    s_xq[mr][0] = 0u; s_xq[mr][1] = 0u; s_xq[mr][2] = 0u; s_xq[mr][3] = 0u;
                    s_xds[mr] = make_float2(0.f, 0.f);
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g;
            int wr1 = wr0 + 8;
            uint32_t a0 = s_wq[wr0][t0];
            uint32_t a1 = s_wq[wr1][t0];
            float wd0 = s_wd[wr0], wm0 = s_wm[wr0];
            float wd1 = s_wd[wr1], wm1 = s_wm[wr1];

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr_base = mi * 8;
                uint32_t b0 = s_xq[mr_base + g][t0];
                int c[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c, a0, a1, b0);
                float2 ds0 = s_xds[mr_base + 2 * t0 + 0];
                float2 ds1 = s_xds[mr_base + 2 * t0 + 1];
                acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
                acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
                acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
                acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
            }
            __syncthreads();
        }

        // Write `gate` (warps 0..1) and `up` (warps 2..3) into `s_gate` / `s_up`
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

        // 4 warps quantize `m_cnt` (`<= 16`) rows of `32` intermediate channels directly to `Q8_1_16`!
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

// Grouped MoE `w2` (`down_proj`) on `IMMA.16816` Tensor Cores (`284 TOPS`):
// `grid = [grid_batches, ceil(hidden / 64), 1], block = [128, 1, 1]` (`BN = 64` output rows × `BM = 16` routed pairs per tile).
LF_KERNEL(qsc_moe_w2_imma, QscMoeArgs) {
    __shared__ int32_t s_off[513];
    __shared__ __align__(16) uint32_t s_wq[64][4];
    __shared__ float s_wd[64];
    __shared__ float s_wm[64];
    __shared__ __align__(16) uint32_t s_mq[16][4];
    __shared__ float2 s_mds[16];
    __shared__ int32_t s_pairs[16];
    __shared__ float s_rw[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int t0 = lane & 3;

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
        const uint8_t* exp_c = a.w2_codes + (int64_t)exp_id * a.hidden * n_blocks * cpb;
        const uint8_t* exp_p = (ppb > 0) ? (a.w2_params + (int64_t)exp_id * a.hidden * n_blocks * ppb) : nullptr;

        float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

        for (int s16 = 0; s16 < n_sub16; ++s16) {
            if (tid < 64) {
                int row = h_base + tid;
                if (row < a.hidden) {
                    const uint8_t* rc = exp_c + (int64_t)row * n_blocks * cpb;
                    const uint8_t* rp = exp_p ? (exp_p + (int64_t)row * n_blocks * ppb) : nullptr;
                    uint32_t q4[4];
                    float d_16, m_16;
                    qsc_unpack_sub16_s8(a.w2_fmt, rc, rp, s16, exp_sc, q4, d_16, m_16);
                    s_wq[tid][0] = q4[0]; s_wq[tid][1] = q4[1]; s_wq[tid][2] = q4[2]; s_wq[tid][3] = q4[3];
                    s_wd[tid] = d_16; s_wm[tid] = m_16;
                } else {
                    s_wq[tid][0] = 0u; s_wq[tid][1] = 0u; s_wq[tid][2] = 0u; s_wq[tid][3] = 0u;
                    s_wd[tid] = 0.f; s_wm[tid] = 0.f;
                }
            } else if (tid < 80) {
                int mr = tid - 64;
                int pid = s_pairs[mr];
                if (pid >= 0) {
                    const uint32_t* mp = mq_all + (int64_t)pid * k4 + s16 * 4;
                    s_mq[mr][0] = mp[0]; s_mq[mr][1] = mp[1]; s_mq[mr][2] = mp[2]; s_mq[mr][3] = mp[3];
                    s_mds[mr] = a.mid_ds[(int64_t)pid * n_sub16 + s16];
                } else {
                    s_mq[mr][0] = 0u; s_mq[mr][1] = 0u; s_mq[mr][2] = 0u; s_mq[mr][3] = 0u;
                    s_mds[mr] = make_float2(0.f, 0.f);
                }
            }
            __syncthreads();

            int wr0 = wid * 16 + g;
            int wr1 = wr0 + 8;
            uint32_t a0 = s_wq[wr0][t0];
            uint32_t a1 = s_wq[wr1][t0];
            float wd0 = s_wd[wr0], wm0 = s_wm[wr0];
            float wd1 = s_wd[wr1], wm1 = s_wm[wr1];

#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int mr_base = mi * 8;
                uint32_t b0 = s_mq[mr_base + g][t0];
                int c[4] = {0, 0, 0, 0};
                lf_imma_m16n8k16_s8(c, a0, a1, b0);
                float2 ds0 = s_mds[mr_base + 2 * t0 + 0];
                float2 ds1 = s_mds[mr_base + 2 * t0 + 1];
                acc[mi][0] += (wd0 * ds0.x) * (float)c[0] - wm0 * ds0.y;
                acc[mi][1] += (wd0 * ds1.x) * (float)c[1] - wm0 * ds1.y;
                acc[mi][2] += (wd1 * ds0.x) * (float)c[2] - wm1 * ds0.y;
                acc[mi][3] += (wd1 * ds1.x) * (float)c[3] - wm1 * ds1.y;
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
