// Inkling 2 embeddings, RMSNorm, Q/K/Rel L2 clipping, AttnRes, MessageControllers, and softcap.
#include "inkling2_common.cuh"

LF_KERNEL(ink2_embed_lookup, Ink2EmbedArgs) {
    int row = blockIdx.x;
    lf_pdl_wait();
    if (row >= a.num_tokens) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    int tok = a.tokens[row];
    const bf16_t* src = a.embed_w + (int64_t)tok * a.hidden;
    bf16_t* dst = a.out + (int64_t)row * a.hidden;

    if (!a.norm_w) {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            dst[c] = src[c];
        }
        lf_pdl_launch();
        return;
    }
    float sq = 0.f;
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        float v = lf_bf(src[c]);
        sq += v * v;
    }
    sq = ink2_block_sum(sq, s_red);
    float rstd = rsqrtf(sq / (float)a.hidden + a.eps);
    for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
        dst[c] = lf_tobf(lf_bf(src[c]) * rstd * lf_bf(a.norm_w[c]));
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_rms_norm_bf16, Ink2RmsNormArgs) {
    int row = blockIdx.x;
    lf_pdl_wait();
    if (row >= a.rows) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    const float* xf = (const float*)a.x + (int64_t)row * a.dim;
    const bf16_t* xb = (const bf16_t*)a.x + (int64_t)row * a.dim;
    bf16_t* dst = a.out + (int64_t)row * a.dim;

    float sq = 0.f;
    for (int c = threadIdx.x; c < a.dim; c += blockDim.x) {
        float v = a.input_is_f32 ? xf[c] : lf_bf(xb[c]);
        sq += v * v;
    }
    sq = ink2_block_sum(sq, s_red);
    float rstd = rsqrtf(sq / (float)a.dim + a.eps);
    for (int c = threadIdx.x; c < a.dim; c += blockDim.x) {
        float v = (a.input_is_f32 ? xf[c] : lf_bf(xb[c])) * rstd;
        if (a.weight) v *= lf_bf(a.weight[c]);
        dst[c] = lf_tobf(v);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_qk_l2_clip, Ink2QkClipArgs) {
    int idx = blockIdx.x;
    int total = a.tokens * a.n_heads;
    lf_pdl_wait();
    if (idx >= total) {
        lf_pdl_launch();
        return;
    }
    int tok = idx / a.n_heads;
    int head = idx % a.n_heads;
    __shared__ float s_red[32];

    const bf16_t* src = a.x + (int64_t)idx * a.dim;
    bf16_t* dst = a.out + (int64_t)idx * a.dim;

    float tau = 1.f;
    if (a.log_floor > 0) {
        int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;
        float ratio = fmaxf((float)(base_pos + tok + 1) / (float)a.log_floor, 1.f);
        tau = 1.f + a.log_alpha * logf(ratio);
    }
    const bf16_t* sc = a.scale ? a.scale + (int64_t)head * a.dim : nullptr;
    ink2_clip_head<false>(src, sc, dst, a.dim, a.threshold, a.eps, tau, s_red);
    lf_pdl_launch();
}

LF_KERNEL(ink2_attn_res_fwd, Ink2AttnResArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }
    int m = a.num_sources;
    int h = a.hidden;

    // Zero-spill 64/128-bit vectorized shared-memory path (`src_is_f32 == 0, m <= 10, (h & 3) == 0, h <= 2304`).
    if (a.src_is_f32 == 0 && m >= 1 && m <= 10 && a.n_q >= 1 && a.n_q <= 3 && blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
        __shared__ uint2 s_v2[10 * 576];
        __shared__ float s_wsq[8][10];
        __shared__ float s_wd[3][8][10];
        __shared__ float s_probs[3][10];

        int h4 = h >> 2;
        const float4* qf0 = (const float4*)a.queries;
        const float4* qf1 = (const float4*)(a.queries + h);
        const float4* qf2 = (const float4*)(a.queries + 2 * h);
        float4 q0_reg[3], q1_reg[3], q2_reg[3];
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + (int)threadIdx.x;
            q0_reg[ch] = (i4 < h4) ? __ldg(qf0 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q1_reg[ch] = (a.n_q > 1 && i4 < h4) ? __ldg(qf1 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q2_reg[ch] = (a.n_q > 2 && i4 < h4) ? __ldg(qf2 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        int wid = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int wait_si = max(0, m - 2);
        for (int si = 0; si < m; ++si) {
            if (si == wait_si) lf_pdl_wait();
            bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
            const uint2* sb2 = (const uint2*)((const bf16_t*)a.sources[si] + (int64_t)tok * h);
            const uint2* ab2 = add_last ? (const uint2*)(a.partial_addend + (int64_t)tok * h) : nullptr;
            uint2* sv_row = s_v2 + si * 576;
            float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int i4 = ch * 256 + (int)threadIdx.x;
                if (i4 < h4) {
                    uint2 su = __ldg(sb2 + i4);
                    if (add_last) {
                        uint2 au = __ldg(ab2 + i4);
                        const bf16_t* sp = (const bf16_t*)&su;
                        const bf16_t* ap = (const bf16_t*)&au;
                        bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                        for (int j = 0; j < 4; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                    }
                    sv_row[i4] = su;
                    const bf16_t* vp = (const bf16_t*)&su;
                    float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                    if (a.normalize_values) {
                        sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
                    }
                    d0 = fmaf(q0_reg[ch].x, v0, fmaf(q0_reg[ch].y, v1, fmaf(q0_reg[ch].z, v2, fmaf(q0_reg[ch].w, v3, d0))));
                    if (a.n_q > 1) {
                        d1 = fmaf(q1_reg[ch].x, v0, fmaf(q1_reg[ch].y, v1, fmaf(q1_reg[ch].z, v2, fmaf(q1_reg[ch].w, v3, d1))));
                    }
                    if (a.n_q > 2) {
                        d2 = fmaf(q2_reg[ch].x, v0, fmaf(q2_reg[ch].y, v1, fmaf(q2_reg[ch].z, v2, fmaf(q2_reg[ch].w, v3, d2))));
                    }
                }
            }
            sq = lf_warp_sum(sq);
            d0 = lf_warp_sum(d0);
            if (a.n_q > 1) d1 = lf_warp_sum(d1);
            if (a.n_q > 2) d2 = lf_warp_sum(d2);
            if (lane == 0) {
                s_wsq[wid][si] = sq;
                s_wd[0][wid][si] = d0;
                if (a.n_q > 1) s_wd[1][wid][si] = d1;
                if (a.n_q > 2) s_wd[2][wid][si] = d2;
            }
        }
        __syncthreads();

        if (wid == 0) {
            float rstd = 1.f;
            float dot_q[3] = {0.f, 0.f, 0.f};
            if (lane < m) {
                float sq = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sq += s_wsq[w][lane];
                    dot_q[0] += s_wd[0][w][lane];
                    if (a.n_q > 1) dot_q[1] += s_wd[1][w][lane];
                    if (a.n_q > 2) dot_q[2] += s_wd[2][w][lane];
                }
                rstd = a.normalize_values ? rsqrtf(sq / (float)h + a.eps) : 1.f;
                dot_q[0] *= rstd;
                dot_q[1] *= rstd;
                dot_q[2] *= rstd;
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < a.n_q) {
                    float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                    float mx = lf_warp_max(sc);
                    float ex = (lane < m) ? expf(sc - mx) : 0.f;
                    float denom = lf_warp_sum(ex);
                    if (lane < m) {
                        s_probs[qi][lane] = (ex / denom) * rstd;
                    }
                }
            }
        }
        __syncthreads();

        float4* out0 = (float4*)(a.out + (int64_t)tok * h);
        float4* out1 = (float4*)(a.out + ((int64_t)a.tokens + tok) * h);
        float4* out2 = (float4*)(a.out + ((int64_t)2 * a.tokens + tok) * h);
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + (int)threadIdx.x;
            if (i4 < h4) {
                float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int si = 0; si < m; ++si) {
                    uint2 su = s_v2[si * 576 + i4];
                    const bf16_t* vp = (const bf16_t*)&su;
                    float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                    float p0 = s_probs[0][si];
                    a0.x = fmaf(p0, v0, a0.x); a0.y = fmaf(p0, v1, a0.y);
                    a0.z = fmaf(p0, v2, a0.z); a0.w = fmaf(p0, v3, a0.w);
                    if (a.n_q > 1) {
                        float p1 = s_probs[1][si];
                        a1.x = fmaf(p1, v0, a1.x); a1.y = fmaf(p1, v1, a1.y);
                        a1.z = fmaf(p1, v2, a1.z); a1.w = fmaf(p1, v3, a1.w);
                    }
                    if (a.n_q > 2) {
                        float p2 = s_probs[2][si];
                        a2.x = fmaf(p2, v0, a2.x); a2.y = fmaf(p2, v1, a2.y);
                        a2.z = fmaf(p2, v2, a2.z); a2.w = fmaf(p2, v3, a2.w);
                    }
                }
                out0[i4] = a0;
                if (a.n_q > 1) out1[i4] = a1;
                if (a.n_q > 2) out2[i4] = a2;
            }
        }
        lf_pdl_launch();
        return;
    }

    lf_pdl_wait();
    __shared__ float s_red[32];
    __shared__ float s_rstd[10];
    __shared__ float s_dots[3][10];
    __shared__ float s_probs[3][10];

    for (int si = 0; si < m; ++si) {
        float sq = 0.f;
        float dots[3] = {0.f, 0.f, 0.f};
        bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
        const float* sf = (const float*)a.sources[si] + (int64_t)tok * h;
        const bf16_t* sb = (const bf16_t*)a.sources[si] + (int64_t)tok * h;
        const bf16_t* ab = add_last ? (a.partial_addend + (int64_t)tok * h) : nullptr;

        if (a.normalize_values) {
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                float v = a.src_is_f32 ? sf[c] : lf_bf(sb[c]);
                if (add_last) v = lf_rbf(v + lf_bf(ab[c]));
                sq += v * v;
            }
            sq = ink2_block_sum(sq, s_red);
            if (threadIdx.x == 0) s_rstd[si] = rsqrtf(sq / (float)h + a.eps);
            __syncthreads();
        } else {
            if (threadIdx.x == 0) s_rstd[si] = 1.f;
            __syncthreads();
        }

        float rstd = s_rstd[si];
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float v = a.src_is_f32 ? sf[c] : lf_bf(sb[c]);
            if (add_last) v = lf_rbf(v + lf_bf(ab[c]));
            float vn = v * rstd;
            for (int qi = 0; qi < a.n_q; ++qi) {
                dots[qi] += a.queries[qi * h + c] * vn;
            }
        }
        for (int qi = 0; qi < a.n_q; ++qi) {
            float d = ink2_block_sum(dots[qi], s_red);
            if (threadIdx.x == 0) s_dots[qi][si] = d;
            __syncthreads();
        }
    }

    if (threadIdx.x == 0) {
        for (int qi = 0; qi < a.n_q; ++qi) {
            float mx = -FLT_MAX;
            for (int si = 0; si < m; ++si) mx = fmaxf(mx, s_dots[qi][si]);
            float sum = 0.f;
            for (int si = 0; si < m; ++si) {
                float e = expf(s_dots[qi][si] - mx);
                s_probs[qi][si] = e;
                sum += e;
            }
            float inv = 1.f / sum;
            for (int si = 0; si < m; ++si) {
                // AttnResFwdKernel: when normalize_values is true, prob *= rstd[si].
                s_probs[qi][si] = (s_probs[qi][si] * inv) * s_rstd[si];
            }
        }
    }
    __syncthreads();

    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float acc[3] = {0.f, 0.f, 0.f};
        for (int si = 0; si < m; ++si) {
            bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
            const float* sf = (const float*)a.sources[si] + (int64_t)tok * h;
            const bf16_t* sb = (const bf16_t*)a.sources[si] + (int64_t)tok * h;
            float v = a.src_is_f32 ? sf[c] : lf_bf(sb[c]);
            if (add_last) v = lf_rbf(v + lf_bf(a.partial_addend[(int64_t)tok * h + c]));
            for (int qi = 0; qi < a.n_q; ++qi) {
                acc[qi] = fmaf(s_probs[qi][si], v, acc[qi]);
            }
        }
        for (int qi = 0; qi < a.n_q; ++qi) {
            a.out[((int64_t)qi * a.tokens + tok) * h + c] = acc[qi];
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_message_controllers, Ink2ControllerArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_red[32];
    __shared__ float s_lat[128]; // gate_rank <= 128 (Mini uses 64)

    int h = a.hidden;
    int r = a.rank;
    const float* d_row = a.dest + (int64_t)tok * h;
    const float* m_row = a.msg + (int64_t)tok * h;

    float sq_d = 0.f, sq_m = 0.f;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        sq_d += d_row[c] * d_row[c];
        sq_m += m_row[c] * m_row[c];
    }
    sq_d = ink2_block_sum(sq_d, s_red);
    __syncthreads();
    sq_m = ink2_block_sum(sq_m, s_red);
    float rstd_d = rsqrtf(sq_d / (float)h + a.eps);
    float rstd_m = rsqrtf(sq_m / (float)h + a.eps);

    for (int ri = 0; ri < r; ++ri) {
        const bf16_t* dw = a.down_w + (int64_t)ri * (2 * h);
        float part = 0.f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float nd = lf_rbf(d_row[c] * rstd_d);
            float nm = lf_rbf(m_row[c] * rstd_m);
            part += nd * lf_bf(dw[c]) + nm * lf_bf(dw[h + c]);
        }
        part = ink2_block_sum(part, s_red);
        if (threadIdx.x == 0) s_lat[ri] = lf_rbf(part);
        __syncthreads();
    }

    float* out_row = a.out + (int64_t)tok * h;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        const bf16_t* gw = a.gain_w + (int64_t)c * r;
        const bf16_t* fw = a.forget_w + (int64_t)c * r;
        float g_acc = 0.f, f_acc = 0.f;
        for (int ri = 0; ri < r; ++ri) {
            float hv = s_lat[ri];
            g_acc += hv * lf_bf(gw[ri]);
            f_acc += hv * lf_bf(fw[ri]);
        }
        out_row[c] = (1.f - tanhf(f_acc)) * d_row[c] + tanhf(g_acc) * m_row[c];
    }
}

// Multi-CTA stage 1 (`grid = [tokens, ceil(rank/4), 1], block = [128, 1, 1]`):
// Computes `scratch_h[tok, ri] = bf16(cat(norm_d, norm_m) @ down_w[ri])` with 1 warp per `ri` row.
LF_KERNEL(ink2_ctrl_down, Ink2ControllerArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_red[32];

    int h = a.hidden;
    int r = a.rank;
    const float* d_row = a.dest + (int64_t)tok * h;
    const float* m_row = a.msg + (int64_t)tok * h;

    float sq_d = 0.f, sq_m = 0.f;
    if ((h & 3) == 0) {
        const float4* d4 = (const float4*)d_row;
        const float4* m4 = (const float4*)m_row;
        int h4 = h >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            sq_d += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
            sq_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
        }
    } else {
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float dv = d_row[c], mv = m_row[c];
            sq_d += dv * dv;
            sq_m += mv * mv;
        }
    }
    sq_d = ink2_block_sum(sq_d, s_red);
    sq_m = ink2_block_sum(sq_m, s_red);
    float rstd_d = rsqrtf(sq_d / (float)h + a.eps);
    float rstd_m = rsqrtf(sq_m / (float)h + a.eps);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    for (int ri = (int)blockIdx.y * nwarps + wid; ri < r; ri += (int)gridDim.y * nwarps) {
        const bf16_t* dw = a.down_w + (int64_t)ri * (2 * h);
        float part = 0.f;
        if ((h & 3) == 0) {
            const float4* d4 = (const float4*)d_row;
            const float4* m4 = (const float4*)m_row;
            const uint2* wd4 = (const uint2*)dw;
            const uint2* wm4 = (const uint2*)(dw + h);
            int h4 = h >> 2;
            for (int i = lane; i < h4; i += 32) {
                float4 dv = d4[i];
                float4 mv = m4[i];
                uint2 wdu = __ldg(wd4 + i);
                uint2 wmu = __ldg(wm4 + i);
                const bf16_t* wdb = (const bf16_t*)&wdu;
                const bf16_t* wmb = (const bf16_t*)&wmu;
                part += lf_rbf(dv.x * rstd_d) * lf_bf(wdb[0]) + lf_rbf(mv.x * rstd_m) * lf_bf(wmb[0]);
                part += lf_rbf(dv.y * rstd_d) * lf_bf(wdb[1]) + lf_rbf(mv.y * rstd_m) * lf_bf(wmb[1]);
                part += lf_rbf(dv.z * rstd_d) * lf_bf(wdb[2]) + lf_rbf(mv.z * rstd_m) * lf_bf(wmb[2]);
                part += lf_rbf(dv.w * rstd_d) * lf_bf(wdb[3]) + lf_rbf(mv.w * rstd_m) * lf_bf(wmb[3]);
            }
        } else {
            for (int c = lane; c < h; c += 32) {
                float nd = lf_rbf(d_row[c] * rstd_d);
                float nm = lf_rbf(m_row[c] * rstd_m);
                part += nd * lf_bf(dw[c]) + nm * lf_bf(dw[h + c]);
            }
        }
        part = lf_warp_sum(part);
        if (lane == 0) {
            a.scratch_h[(int64_t)tok * r + ri] = lf_tobf(part);
        }
    }
}

// Multi-CTA stage 2 (`grid = [tokens, ceil(hidden/8), 1], block = [128, 1, 1]`):
// Half-warp (16 threads) coalesced dot over `rank` (`64` BF16 = 128B cache line) per `c` row.
LF_KERNEL(ink2_ctrl_up, Ink2ControllerArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_lat[128];

    int h = a.hidden;
    int r = a.rank;
    const bf16_t* h_in = a.scratch_h + (int64_t)tok * r;
    for (int ri = threadIdx.x; ri < r; ri += blockDim.x) {
        s_lat[ri] = lf_bf(h_in[ri]);
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int sub = threadIdx.x & 15;
    int nhw = blockDim.x >> 4;
    const float* d_row = a.dest + (int64_t)tok * h;
    const float* m_row = a.msg + (int64_t)tok * h;
    float* out_row = a.out + (int64_t)tok * h;

    for (int c = (int)blockIdx.y * nhw + hw; c < h; c += (int)gridDim.y * nhw) {
        const bf16_t* gw = a.gain_w + (int64_t)c * r;
        const bf16_t* fw = a.forget_w + (int64_t)c * r;
        float g_acc = 0.f, f_acc = 0.f;
        for (int ri = sub; ri < r; ri += 16) {
            float hv = s_lat[ri];
            g_acc += hv * lf_bf(gw[ri]);
            f_acc += hv * lf_bf(fw[ri]);
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
            f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
        }
        if (sub == 0) {
            out_row[c] = (1.f - tanhf(f_acc)) * d_row[c] + tanhf(g_acc) * m_row[c];
        }
    }
}

LF_KERNEL(ink2_unpack_qpack, Ink2UnpackQkvArgs) {
    int tok = blockIdx.x;
    lf_pdl_wait();
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    int q = a.q_dim;
    int r = a.r_dim;
    int nh = a.n_heads;
    int kv = a.kv_dim;
    int q_only = q + r + q + nh;
    int total_cols = a.has_kv ? (q_only + 2 * kv) : q_only;
    const bf16_t* src = a.packed + (int64_t)tok * total_cols;

    for (int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
         c < total_cols;
         c += (int)gridDim.y * (int)blockDim.x) {
        bf16_t v = src[c];
        if (c < q) {
            a.q_out[(int64_t)tok * q + c] = v;
        } else if (c < q + r) {
            a.r_out[(int64_t)tok * r + (c - q)] = v;
        } else if (c < q + r + q) {
            a.gate_out[(int64_t)tok * q + (c - q - r)] = v;
        } else if (c < q_only) {
            a.sink_out[(int64_t)tok * nh + (c - 2 * q - r)] = v;
        } else if (c < q_only + kv) {
            a.k_out[(int64_t)tok * kv + (c - q_only)] = v;
        } else {
            a.v_out[(int64_t)tok * kv + (c - q_only - kv)] = v;
        }
    }
    lf_pdl_launch();
}

// Per-row greedy argmax (`grid = [tokens, 1, 1], block = [256..1024, 1, 1]`).
// Reads `const float* a.raw_logits [tokens, vocab_size]` over `[0..unpadded_vocab)` and writes `int32_t* a.out_logits [tokens]`.
LF_KERNEL(ink2_argmax_rows, Ink2SoftcapLogitsArgs) {
    int row = blockIdx.x;
    lf_pdl_wait();
    if (row >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    const float* lrow = (const float*)a.raw_logits + (int64_t)row * a.vocab_size;
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int v = threadIdx.x; v < a.unpadded_vocab; v += blockDim.x) {
        float val = lrow[v];
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }
    for (int mask = 16; mask > 0; mask >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, mask);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < nwarps) ? s_val[lane] : -INFINITY;
        int32_t wi = (lane < nwarps) ? s_idx[lane] : INT32_MAX;
        for (int mask = 16; mask > 0; mask >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
            int32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0) {
            ((int32_t*)a.out_logits)[row] = wi;
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_residual_add_bf16, Ink2ResidualAddArgs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    lf_pdl_wait();
    if (i >= a.n_elems) {
        lf_pdl_launch();
        return;
    }
    if (!a.attn_out && !a.mlp_out) {
        a.partial_out[i] = a.partial_in ? a.partial_in[i] : (bf16_t)0;
        lf_pdl_launch();
        return;
    }
    float attn = a.attn_out ? lf_bf(a.attn_out[i]) : 0.f;
    float mlp = a.mlp_out ? lf_bf(a.mlp_out[i]) : 0.f;
    if (a.partial_in) {
        float p = lf_bf(a.partial_in[i]);
        a.partial_out[i] = a.mlp_out ? lf_tobf(lf_rbf(p + attn) + mlp) : lf_tobf(p + attn);
    } else {
        a.partial_out[i] = lf_tobf(attn + mlp);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_softcap_logits, Ink2SoftcapLogitsArgs) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)a.tokens * a.vocab_size;
    lf_pdl_wait();
    if (idx >= total) {
        lf_pdl_launch();
        return;
    }
    int v = (int)(idx % a.vocab_size);
    if (v >= a.unpadded_vocab) {
        a.out_logits[idx] = -INFINITY;
        lf_pdl_launch();
        return;
    }
    float x = a.input_is_bf16
        ? lf_bf(((const bf16_t*)a.raw_logits)[idx])
        : ((const float*)a.raw_logits)[idx];
    a.out_logits[idx] = a.softcap > 0.f ? a.softcap * tanhf(x / a.softcap) : x;
    lf_pdl_launch();
}

__device__ __forceinline__ uint2 ink2_inline_sconv4_u2(
    const bf16_t* x_base,
    const bf16_t* w_base,
    bf16_t* cache_base,
    int tok,
    int h,
    int i4,
    int k_plus_1,
    bool commit_m1) {
    const int c0 = i4 * 4;
    const float scale = rsqrtf((float)k_plus_1);
    uint2 cur_u = ((const uint2*)(x_base + (int64_t)tok * h))[i4];
    uint2 t0_u = (tok >= 3)
        ? ((const uint2*)(x_base + (int64_t)(tok - 3) * h))[i4]
        : ((const uint2*)(cache_base + (int64_t)tok * h))[i4];
    uint2 t1_u = (tok >= 2)
        ? ((const uint2*)(x_base + (int64_t)(tok - 2) * h))[i4]
        : ((const uint2*)(cache_base + (int64_t)(1 + tok) * h))[i4];
    uint2 t2_u = (tok >= 1)
        ? ((const uint2*)(x_base + (int64_t)(tok - 1) * h))[i4]
        : ((const uint2*)(cache_base + (int64_t)(2 + tok) * h))[i4];

    const uint4* w4 = (const uint4*)(w_base + (int64_t)c0 * 4);
    uint4 wu0 = __ldg(w4);
    uint4 wu1 = __ldg(w4 + 1);

    if (commit_m1) {
        ((uint2*)cache_base)[i4] = t1_u;
        ((uint2*)(cache_base + h))[i4] = t2_u;
        ((uint2*)(cache_base + 2 * h))[i4] = cur_u;
    }

    const bf16_t* p0 = (const bf16_t*)&t0_u;
    const bf16_t* p1 = (const bf16_t*)&t1_u;
    const bf16_t* p2 = (const bf16_t*)&t2_u;
    const bf16_t* p3 = (const bf16_t*)&cur_u;
    const bf16_t* wp0 = (const bf16_t*)&wu0;
    const bf16_t* wp1 = (const bf16_t*)&wu1;
    uint2 out_u;
    bf16_t* yp = (bf16_t*)&out_u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bf16_t* wj = (j < 2) ? (wp0 + j * 4) : (wp1 + (j - 2) * 4);
        float acc = 0.f;
        acc = fmaf(lf_bf(p0[j]), lf_bf(wj[0]), acc);
        acc = fmaf(lf_bf(p1[j]), lf_bf(wj[1]), acc);
        acc = fmaf(lf_bf(p2[j]), lf_bf(wj[2]), acc);
        acc = fmaf(lf_bf(p3[j]), lf_bf(wj[3]), acc);
        yp[j] = lf_tobf((acc + lf_bf(p3[j])) * scale);
    }
    return out_u;
}

__device__ __forceinline__ uint4 ink2_inline_sconv4_u4(
    const bf16_t* x_base,
    const bf16_t* w_base,
    bf16_t* cache_base,
    int tok,
    int h,
    int i8,
    int k_plus_1,
    bool commit_m1) {
    const int c0 = i8 * 8;
    const float scale = rsqrtf((float)k_plus_1);
    uint4 cur_u = ((const uint4*)(x_base + (int64_t)tok * h))[i8];
    uint4 t0_u = (tok >= 3)
        ? ((const uint4*)(x_base + (int64_t)(tok - 3) * h))[i8]
        : ((const uint4*)(cache_base + (int64_t)tok * h))[i8];
    uint4 t1_u = (tok >= 2)
        ? ((const uint4*)(x_base + (int64_t)(tok - 2) * h))[i8]
        : ((const uint4*)(cache_base + (int64_t)(1 + tok) * h))[i8];
    uint4 t2_u = (tok >= 1)
        ? ((const uint4*)(x_base + (int64_t)(tok - 1) * h))[i8]
        : ((const uint4*)(cache_base + (int64_t)(2 + tok) * h))[i8];

    const uint4* w4 = (const uint4*)(w_base + (int64_t)c0 * 4);
    uint4 wu0 = __ldg(w4 + 0);
    uint4 wu1 = __ldg(w4 + 1);
    uint4 wu2 = __ldg(w4 + 2);
    uint4 wu3 = __ldg(w4 + 3);

    if (commit_m1) {
        ((uint4*)cache_base)[i8] = t1_u;
        ((uint4*)(cache_base + h))[i8] = t2_u;
        ((uint4*)(cache_base + 2 * h))[i8] = cur_u;
    }

    const bf16_t* p0 = (const bf16_t*)&t0_u;
    const bf16_t* p1 = (const bf16_t*)&t1_u;
    const bf16_t* p2 = (const bf16_t*)&t2_u;
    const bf16_t* p3 = (const bf16_t*)&cur_u;
    const bf16_t* wp[4] = {
        (const bf16_t*)&wu0,
        (const bf16_t*)&wu1,
        (const bf16_t*)&wu2,
        (const bf16_t*)&wu3,
    };
    uint4 out_u;
    bf16_t* yp = (bf16_t*)&out_u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const bf16_t* wj = wp[j >> 1] + (j & 1) * 4;
        float acc = 0.f;
        acc = fmaf(lf_bf(p0[j]), lf_bf(wj[0]), acc);
        acc = fmaf(lf_bf(p1[j]), lf_bf(wj[1]), acc);
        acc = fmaf(lf_bf(p2[j]), lf_bf(wj[2]), acc);
        acc = fmaf(lf_bf(p3[j]), lf_bf(wj[3]), acc);
        yp[j] = lf_tobf((acc + lf_bf(p3[j])) * scale);
    }
    return out_u;
}

// Fused in-place BF16 residual add (`partial_in += attn_out`) + BF16 RMSNorm (`partial_out = rms_norm(partial_in, weight)`),
// `grid = [rows, 1, 1], block = [256, 1, 1]`. Eliminates 6 kernel launches & 6 global memory passes per MTP round!
LF_KERNEL(ink2_res_rmsnorm_bf16, Ink2ResidualAddArgs) {
    const int row = (int)blockIdx.x;
    const int dim = a.n_elems;
    const float eps = __int_as_float(a._pad);
    lf_pdl_wait();
    if (dim <= 0) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];
    bf16_t* x_row = (bf16_t*)a.partial_in + (int64_t)row * dim;
    const bf16_t* add_row = a.attn_out + (int64_t)row * dim;
    const bf16_t* w_row = a.mlp_out;
    bf16_t* out_row = a.partial_out + (int64_t)row * dim;

    float sq = 0.f;
    if ((dim & 7) == 0) {
        const int n8 = dim >> 3;
        uint4* x8 = (uint4*)x_row;
        const uint4* a8 = (const uint4*)add_row;
        for (int i = (int)threadIdx.x; i < n8; i += (int)blockDim.x) {
            uint4 xu = x8[i];
            uint4 au = a8[i];
            bf16_t* xp = (bf16_t*)&xu;
            const bf16_t* ap = (const bf16_t*)&au;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                bf16_t s = lf_tobf(lf_bf(xp[j]) + lf_bf(ap[j]));
                xp[j] = s;
                float fv = lf_bf(s);
                sq = fmaf(fv, fv, sq);
            }
            x8[i] = xu;
        }
    } else {
        for (int c = (int)threadIdx.x; c < dim; c += (int)blockDim.x) {
            bf16_t s = lf_tobf(lf_bf(x_row[c]) + lf_bf(add_row[c]));
            x_row[c] = s;
            float fv = lf_bf(s);
            sq = fmaf(fv, fv, sq);
        }
    }
    float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)dim + eps);
    if ((dim & 7) == 0) {
        const int n8 = dim >> 3;
        const uint4* x8 = (const uint4*)x_row;
        const uint4* w8 = (const uint4*)w_row;
        uint4* o8 = (uint4*)out_row;
        for (int i = (int)threadIdx.x; i < n8; i += (int)blockDim.x) {
            uint4 xu = x8[i];
            uint4 wu = __ldg(w8 + i);
            const bf16_t* xp = (const bf16_t*)&xu;
            const bf16_t* wp = (const bf16_t*)&wu;
            uint4 ou;
            bf16_t* op = (bf16_t*)&ou;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                op[j] = lf_tobf(lf_bf(xp[j]) * rstd * lf_bf(wp[j]));
            }
            o8[i] = ou;
        }
    } else {
        for (int c = (int)threadIdx.x; c < dim; c += (int)blockDim.x) {
            out_row[c] = lf_tobf(lf_bf(x_row[c]) * rstd * lf_bf(w_row[c]));
        }
    }
    lf_pdl_launch();
}

// Dedicated 9-warp (`288` threads * `8` BF16 = `2304` exact, `2` CTAs/SM via `__launch_bounds__(288, 2)`)
// `DepthAttn + RMSNorm` entrypoint so `nvcc` caps registers at <= 112 (`STACK:0`) instead of merging with the 256-thread generic branch!
extern "C" __global__ __launch_bounds__(288, 2) void ink2_attn_res_rmsnorm_2304(const __grid_constant__ Ink2AttnResNormArgs a) {
    int tok = blockIdx.x;
    int m = a.num_sources;
    if (tok >= a.tokens || m < 1 || m > 10 || a.n_q < 1 || a.n_q > 3) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }
    __shared__ float s_wsq[9][10];
    __shared__ float s_wd[3][9][10];
    __shared__ float s_probs[3][10];

        const int tid = (int)threadIdx.x;
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const float4* qf0 = (const float4*)a.queries;
        const float4* qf1 = (const float4*)(a.queries + 2304);
        const float4* qf2 = (const float4*)(a.queries + 4608);
        float4 q0_lo = __ldg(qf0 + 2 * tid), q0_hi = __ldg(qf0 + 2 * tid + 1);
        float4 q1_lo = (a.n_q > 1) ? __ldg(qf1 + 2 * tid) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 q1_hi = (a.n_q > 1) ? __ldg(qf1 + 2 * tid + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 q2_lo = (a.n_q > 2) ? __ldg(qf2 + 2 * tid) : make_float4(0.f, 0.f, 0.f, 0.f);
        float4 q2_hi = (a.n_q > 2) ? __ldg(qf2 + 2 * tid + 1) : make_float4(0.f, 0.f, 0.f, 0.f);

        int wait_si = max(0, m - 2);
        uint4 v_reg[7];
#pragma unroll
        for (int si = 0; si < 7; ++si) v_reg[si] = make_uint4(0u, 0u, 0u, 0u);

        const bool inline_sc = ((a._pad & 2) != 0) && (m <= 7);
        const bool commit_m1 = (a.tokens == 1) && ((a._pad & 4) != 0);
        auto load_src_u4 = [&](int si) -> uint4 {
            bool is_last = (si == m - 1);
            bool add_last = is_last && (a.partial_addend != nullptr);
            if (inline_sc && is_last) {
                uint4 sc_u = ink2_inline_sconv4_u4(
                    (const bf16_t*)a.sources[7],
                    (const bf16_t*)a.sources[8],
                    (bf16_t*)a.sources[9],
                    tok,
                    2304,
                    tid,
                    5,
                    commit_m1);
                if (add_last) {
                    ((uint4*)((bf16_t*)a.partial_addend + (int64_t)tok * 2304))[tid] = sc_u;
                    uint4 su = ((const uint4*)((const bf16_t*)a.sources[si] + (int64_t)tok * 2304))[tid];
                    const bf16_t* sp = (const bf16_t*)&su;
                    const bf16_t* ap = (const bf16_t*)&sc_u;
                    bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                    return su;
                } else {
                    ((uint4*)((bf16_t*)a.sources[si] + (int64_t)tok * 2304))[tid] = sc_u;
                    return sc_u;
                }
            }
            uint4 su = ((const uint4*)((const bf16_t*)a.sources[si] + (int64_t)tok * 2304))[tid];
            if (add_last) {
                uint4 au = ((const uint4*)(a.partial_addend + (int64_t)tok * 2304))[tid];
                const bf16_t* sp = (const bf16_t*)&su;
                const bf16_t* ap = (const bf16_t*)&au;
                bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
            }
            return su;
        };

#pragma unroll
        for (int si = 0; si < 10; ++si) {
            if (si < m) {
                if (si == wait_si && a.tokens > 0) lf_pdl_wait();
                uint4 su = load_src_u4(si);
                if (si < 7) v_reg[si] = su;
                const bf16_t* vp = (const bf16_t*)&su;
                float v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = lf_bf(vp[j]);
                float sq = 0.f;
                if (a.normalize_values) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
                }
                float d0 = fmaf(q0_lo.x, v[0], fmaf(q0_lo.y, v[1], fmaf(q0_lo.z, v[2], fmaf(q0_lo.w, v[3],
                           fmaf(q0_hi.x, v[4], fmaf(q0_hi.y, v[5], fmaf(q0_hi.z, v[6], q0_hi.w * v[7])))))));
                float d1 = 0.f, d2 = 0.f;
                if (a.n_q > 1) {
                    d1 = fmaf(q1_lo.x, v[0], fmaf(q1_lo.y, v[1], fmaf(q1_lo.z, v[2], fmaf(q1_lo.w, v[3],
                         fmaf(q1_hi.x, v[4], fmaf(q1_hi.y, v[5], fmaf(q1_hi.z, v[6], q1_hi.w * v[7])))))));
                }
                if (a.n_q > 2) {
                    d2 = fmaf(q2_lo.x, v[0], fmaf(q2_lo.y, v[1], fmaf(q2_lo.z, v[2], fmaf(q2_lo.w, v[3],
                         fmaf(q2_hi.x, v[4], fmaf(q2_hi.y, v[5], fmaf(q2_hi.z, v[6], q2_hi.w * v[7])))))));
                }
                sq = lf_warp_sum(sq);
                d0 = lf_warp_sum(d0);
                if (a.n_q > 1) d1 = lf_warp_sum(d1);
                if (a.n_q > 2) d2 = lf_warp_sum(d2);
                if (lane == 0) {
                    s_wsq[wid][si] = sq;
                    s_wd[0][wid][si] = d0;
                    if (a.n_q > 1) s_wd[1][wid][si] = d1;
                    if (a.n_q > 2) s_wd[2][wid][si] = d2;
                }
            }
        }
        __syncthreads();

        if (wid == 0) {
            float rstd = 1.f;
            float dot_q[3] = {0.f, 0.f, 0.f};
            if (lane < m) {
                float sq = 0.f;
#pragma unroll
                for (int w = 0; w < 9; ++w) {
                    sq += s_wsq[w][lane];
                    dot_q[0] += s_wd[0][w][lane];
                    if (a.n_q > 1) dot_q[1] += s_wd[1][w][lane];
                    if (a.n_q > 2) dot_q[2] += s_wd[2][w][lane];
                }
                rstd = a.normalize_values ? rsqrtf(sq * (1.f / 2304.f) + a.ares_eps) : 1.f;
                dot_q[0] *= rstd;
                dot_q[1] *= rstd;
                dot_q[2] *= rstd;
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < a.n_q) {
                    float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                    float mx = lf_warp_max(sc);
                    float ex = (lane < m) ? expf(sc - mx) : 0.f;
                    float denom = lf_warp_sum(ex);
                    if (lane < m) s_probs[qi][lane] = (ex / denom) * rstd;
                }
            }
        }
        __syncthreads();

        float a0[8] = {0.f}, a1[8] = {0.f}, a2[8] = {0.f};
#pragma unroll
        for (int si = 0; si < 10; ++si) {
            if (si < m) {
                uint4 su = (si < 7) ? v_reg[si] : load_src_u4(si);
                const bf16_t* vp = (const bf16_t*)&su;
                float p0 = s_probs[0][si];
                float p1 = (a.n_q > 1) ? s_probs[1][si] : 0.f;
                float p2 = (a.n_q > 2) ? s_probs[2][si] : 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float vj = lf_bf(vp[j]);
                    a0[j] = fmaf(p0, vj, a0[j]);
                    if (a.n_q > 1) a1[j] = fmaf(p1, vj, a1[j]);
                    if (a.n_q > 2) a2[j] = fmaf(p2, vj, a2[j]);
                }
            }
        }
        float nsq0 = 0.f, nsq1 = 0.f, nsq2 = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            nsq0 = fmaf(a0[j], a0[j], nsq0);
            if (a.n_q > 1) nsq1 = fmaf(a1[j], a1[j], nsq1);
            if (a.n_q > 2) nsq2 = fmaf(a2[j], a2[j], nsq2);
        }
        nsq0 = lf_warp_sum(nsq0);
        if (a.n_q > 1) nsq1 = lf_warp_sum(nsq1);
        if (a.n_q > 2) nsq2 = lf_warp_sum(nsq2);
        if (lane == 0) {
            s_wsq[wid][0] = nsq0;
            if (a.n_q > 1) s_wsq[wid][1] = nsq1;
            if (a.n_q > 2) s_wsq[wid][2] = nsq2;
        }
        __syncthreads();

        if (wid == 0 && lane < a.n_q) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 9; ++w) tot += s_wsq[w][lane];
            s_probs[0][lane] = rsqrtf(tot * (1.f / 2304.f) + a.norm_eps);
        }
        __syncthreads();

        auto store_norm_u4 = [&](const float (&av)[8], float nr, const bf16_t* wptr, bf16_t* optr) {
            uint4 out_u;
            bf16_t* dp = (bf16_t*)&out_u;
            if (wptr) {
                uint4 wu = __ldg(((const uint4*)wptr) + tid);
                const bf16_t* wp = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(av[j] * nr * lf_bf(wp[j]));
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(av[j] * nr);
            }
            ((uint4*)(optr + (int64_t)tok * 2304))[tid] = out_u;
        };
        if (a.norm_outs[0]) store_norm_u4(a0, s_probs[0][0], a.norm_weights[0], a.norm_outs[0]);
        if (a.n_q > 1 && a.norm_outs[1]) store_norm_u4(a1, s_probs[0][1], a.norm_weights[1], a.norm_outs[1]);
        if (a.n_q > 2 && a.norm_outs[2]) store_norm_u4(a2, s_probs[0][2], a.norm_weights[2], a.norm_outs[2]);
        lf_pdl_launch();
}

LF_KERNEL(ink2_attn_res_rmsnorm_fwd, Ink2AttnResNormArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }
    int m = a.num_sources;
    int h = a.hidden;

    if (m >= 1 && m <= 10 && a.n_q >= 1 && a.n_q <= 3 && blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
        __shared__ float s_wsq[8][10];
        __shared__ float s_wd[3][8][10];
        __shared__ float s_probs[3][10];

        int h4 = h >> 2;
        const float4* qf0 = (const float4*)a.queries;
        const float4* qf1 = (const float4*)(a.queries + h);
        const float4* qf2 = (const float4*)(a.queries + 2 * h);
        float4 q0_reg[3], q1_reg[3], q2_reg[3];
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + (int)threadIdx.x;
            q0_reg[ch] = (i4 < h4) ? __ldg(qf0 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q1_reg[ch] = (a.n_q > 1 && i4 < h4) ? __ldg(qf1 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q2_reg[ch] = (a.n_q > 2 && i4 < h4) ? __ldg(qf2 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        int wid = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int wait_si = max(0, m - 2);
        uint2 v_reg[7][3];
#pragma unroll
        for (int si = 0; si < 7; ++si) {
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) v_reg[si][ch] = make_uint2(0u, 0u);
        }

        const bool inline_sc = ((a._pad & 2) != 0) && (m <= 7);
        const bool commit_m1 = (a.tokens == 1) && ((a._pad & 4) != 0);
        auto load_src_u2 = [&](int si, int i4) -> uint2 {
            bool is_last = (si == m - 1);
            bool add_last = is_last && (a.partial_addend != nullptr);
            if (inline_sc && is_last) {
                uint2 sc_u = ink2_inline_sconv4_u2(
                    (const bf16_t*)a.sources[7],
                    (const bf16_t*)a.sources[8],
                    (bf16_t*)a.sources[9],
                    tok,
                    h,
                    i4,
                    (h > 0 ? 5 : 4),
                    commit_m1);
                if (add_last) {
                    ((uint2*)((bf16_t*)a.partial_addend + (int64_t)tok * h))[i4] = sc_u;
                    uint2 su = ((const uint2*)((const bf16_t*)a.sources[si] + (int64_t)tok * h))[i4];
                    const bf16_t* sp = (const bf16_t*)&su;
                    const bf16_t* ap = (const bf16_t*)&sc_u;
                    bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                    return su;
                } else {
                    ((uint2*)((bf16_t*)a.sources[si] + (int64_t)tok * h))[i4] = sc_u;
                    return sc_u;
                }
            }
            const uint2* sb2 = (const uint2*)((const bf16_t*)a.sources[si] + (int64_t)tok * h);
            uint2 su = sb2[i4];
            if (add_last) {
                uint2 au = ((const uint2*)(a.partial_addend + (int64_t)tok * h))[i4];
                const bf16_t* sp = (const bf16_t*)&su;
                const bf16_t* ap = (const bf16_t*)&au;
                bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                for (int j = 0; j < 4; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
            }
            return su;
        };

#pragma unroll
        for (int si = 0; si < 10; ++si) {
            if (si < m) {
                if (si == wait_si && a.tokens > 0) lf_pdl_wait();
                float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    int i4 = ch * 256 + (int)threadIdx.x;
                    if (i4 < h4) {
                        uint2 su = load_src_u2(si, i4);
                        if (si < 7) v_reg[si][ch] = su;
                        const bf16_t* vp = (const bf16_t*)&su;
                        float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                        if (a.normalize_values) {
                            sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
                        }
                        d0 = fmaf(q0_reg[ch].x, v0, fmaf(q0_reg[ch].y, v1, fmaf(q0_reg[ch].z, v2, fmaf(q0_reg[ch].w, v3, d0))));
                        if (a.n_q > 1) {
                            d1 = fmaf(q1_reg[ch].x, v0, fmaf(q1_reg[ch].y, v1, fmaf(q1_reg[ch].z, v2, fmaf(q1_reg[ch].w, v3, d1))));
                        }
                        if (a.n_q > 2) {
                            d2 = fmaf(q2_reg[ch].x, v0, fmaf(q2_reg[ch].y, v1, fmaf(q2_reg[ch].z, v2, fmaf(q2_reg[ch].w, v3, d2))));
                        }
                    }
                }
                sq = lf_warp_sum(sq);
                d0 = lf_warp_sum(d0);
                if (a.n_q > 1) d1 = lf_warp_sum(d1);
                if (a.n_q > 2) d2 = lf_warp_sum(d2);
                if (lane == 0) {
                    s_wsq[wid][si] = sq;
                    s_wd[0][wid][si] = d0;
                    if (a.n_q > 1) s_wd[1][wid][si] = d1;
                    if (a.n_q > 2) s_wd[2][wid][si] = d2;
                }
            }
        }
        __syncthreads();

        if (wid == 0) {
            float rstd = 1.f;
            float dot_q[3] = {0.f, 0.f, 0.f};
            if (lane < m) {
                float sq = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sq += s_wsq[w][lane];
                    dot_q[0] += s_wd[0][w][lane];
                    if (a.n_q > 1) dot_q[1] += s_wd[1][w][lane];
                    if (a.n_q > 2) dot_q[2] += s_wd[2][w][lane];
                }
                rstd = a.normalize_values ? rsqrtf(sq / (float)h + a.ares_eps) : 1.f;
                dot_q[0] *= rstd;
                dot_q[1] *= rstd;
                dot_q[2] *= rstd;
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < a.n_q) {
                    float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                    float mx = lf_warp_max(sc);
                    float ex = (lane < m) ? expf(sc - mx) : 0.f;
                    float denom = lf_warp_sum(ex);
                    if (lane < m) {
                        s_probs[qi][lane] = (ex / denom) * rstd;
                    }
                }
            }
        }
        __syncthreads();

        float4 acc0[3], acc1[3], acc2[3];
        float nsq0 = 0.f, nsq1 = 0.f, nsq2 = 0.f;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + (int)threadIdx.x;
            float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i4 < h4) {
#pragma unroll
                for (int si = 0; si < 10; ++si) {
                    if (si < m) {
                        uint2 su = (si < 7) ? v_reg[si][ch] : load_src_u2(si, i4);
                        const bf16_t* vp = (const bf16_t*)&su;
                        float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                        float p0 = s_probs[0][si];
                        a0.x = fmaf(p0, v0, a0.x); a0.y = fmaf(p0, v1, a0.y);
                        a0.z = fmaf(p0, v2, a0.z); a0.w = fmaf(p0, v3, a0.w);
                        if (a.n_q > 1) {
                            float p1 = s_probs[1][si];
                            a1.x = fmaf(p1, v0, a1.x); a1.y = fmaf(p1, v1, a1.y);
                            a1.z = fmaf(p1, v2, a1.z); a1.w = fmaf(p1, v3, a1.w);
                        }
                        if (a.n_q > 2) {
                            float p2 = s_probs[2][si];
                            a2.x = fmaf(p2, v0, a2.x); a2.y = fmaf(p2, v1, a2.y);
                            a2.z = fmaf(p2, v2, a2.z); a2.w = fmaf(p2, v3, a2.w);
                        }
                    }
                }
                nsq0 = fmaf(a0.x, a0.x, fmaf(a0.y, a0.y, fmaf(a0.z, a0.z, fmaf(a0.w, a0.w, nsq0))));
                if (a.n_q > 1) {
                    nsq1 = fmaf(a1.x, a1.x, fmaf(a1.y, a1.y, fmaf(a1.z, a1.z, fmaf(a1.w, a1.w, nsq1))));
                }
                if (a.n_q > 2) {
                    nsq2 = fmaf(a2.x, a2.x, fmaf(a2.y, a2.y, fmaf(a2.z, a2.z, fmaf(a2.w, a2.w, nsq2))));
                }
            }
            acc0[ch] = a0;
            acc1[ch] = a1;
            acc2[ch] = a2;
        }
        nsq0 = lf_warp_sum(nsq0);
        if (a.n_q > 1) nsq1 = lf_warp_sum(nsq1);
        if (a.n_q > 2) nsq2 = lf_warp_sum(nsq2);
        if (lane == 0) {
            s_wsq[wid][0] = nsq0;
            if (a.n_q > 1) s_wsq[wid][1] = nsq1;
            if (a.n_q > 2) s_wsq[wid][2] = nsq2;
        }
        __syncthreads();

        if (wid == 0 && lane < a.n_q) {
            float tot = 0.f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_wsq[w][lane];
            s_probs[0][lane] = rsqrtf(tot / (float)h + a.norm_eps);
        }
        __syncthreads();

        float nr0 = s_probs[0][0];
        float nr1 = a.n_q > 1 ? s_probs[0][1] : 0.f;
        float nr2 = a.n_q > 2 ? s_probs[0][2] : 0.f;
        auto pack_norm = [&](float4 fv, float nr, const bf16_t* wptr, int i4) -> uint2 {
            uint2 out_u = {0u, 0u};
            bf16_t* dp = (bf16_t*)&out_u;
            if (wptr) {
                uint2 wu = __ldg(((const uint2*)wptr) + i4);
                const bf16_t* wp = (const bf16_t*)&wu;
                dp[0] = lf_tobf(fv.x * nr * lf_bf(wp[0]));
                dp[1] = lf_tobf(fv.y * nr * lf_bf(wp[1]));
                dp[2] = lf_tobf(fv.z * nr * lf_bf(wp[2]));
                dp[3] = lf_tobf(fv.w * nr * lf_bf(wp[3]));
            } else {
                dp[0] = lf_tobf(fv.x * nr);
                dp[1] = lf_tobf(fv.y * nr);
                dp[2] = lf_tobf(fv.z * nr);
                dp[3] = lf_tobf(fv.w * nr);
            }
            return out_u;
        };
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + (int)threadIdx.x;
            if (i4 < h4) {
                if (a.norm_outs[0]) {
                    ((uint2*)(a.norm_outs[0] + (int64_t)tok * h))[i4] =
                        pack_norm(acc0[ch], nr0, a.norm_weights[0], i4);
                }
                if (a.n_q > 1 && a.norm_outs[1]) {
                    ((uint2*)(a.norm_outs[1] + (int64_t)tok * h))[i4] =
                        pack_norm(acc1[ch], nr1, a.norm_weights[1], i4);
                }
                if (a.n_q > 2 && a.norm_outs[2]) {
                    ((uint2*)(a.norm_outs[2] + (int64_t)tok * h))[i4] =
                        pack_norm(acc2[ch], nr2, a.norm_weights[2], i4);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    lf_pdl_wait();
    __shared__ float s_red[32];
    __shared__ float s_rstd[10];
    __shared__ float s_dots[3][10];
    __shared__ float s_probs[3][10];
    for (int si = 0; si < m; ++si) {
        bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
        const bf16_t* sb = (const bf16_t*)a.sources[si] + (int64_t)tok * h;
        const bf16_t* ab = add_last ? (a.partial_addend + (int64_t)tok * h) : nullptr;
        float sq = 0.f;
        if (a.normalize_values) {
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                float v = lf_bf(sb[c]);
                if (add_last) v = lf_rbf(v + lf_bf(ab[c]));
                sq += v * v;
            }
            sq = ink2_block_sum(sq, s_red);
            if (threadIdx.x == 0) s_rstd[si] = rsqrtf(sq / (float)h + a.ares_eps);
            __syncthreads();
        } else {
            if (threadIdx.x == 0) s_rstd[si] = 1.f;
            __syncthreads();
        }
        float rstd = s_rstd[si];
        float dots0 = 0.f, dots1 = 0.f, dots2 = 0.f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float v = lf_bf(sb[c]);
            if (add_last) v = lf_rbf(v + lf_bf(ab[c]));
            float vn = v * rstd;
            if (a.n_q > 0) dots0 += a.queries[c] * vn;
            if (a.n_q > 1) dots1 += a.queries[h + c] * vn;
            if (a.n_q > 2) dots2 += a.queries[2 * h + c] * vn;
        }
        if (a.n_q > 0) {
            float d = ink2_block_sum(dots0, s_red);
            if (threadIdx.x == 0) s_dots[0][si] = d;
            __syncthreads();
        }
        if (a.n_q > 1) {
            float d = ink2_block_sum(dots1, s_red);
            if (threadIdx.x == 0) s_dots[1][si] = d;
            __syncthreads();
        }
        if (a.n_q > 2) {
            float d = ink2_block_sum(dots2, s_red);
            if (threadIdx.x == 0) s_dots[2][si] = d;
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        for (int qi = 0; qi < a.n_q; ++qi) {
            float mx = -FLT_MAX;
            for (int si = 0; si < m; ++si) mx = fmaxf(mx, s_dots[qi][si]);
            float sum = 0.f;
            for (int si = 0; si < m; ++si) {
                float e = expf(s_dots[qi][si] - mx);
                s_probs[qi][si] = e;
                sum += e;
            }
            float inv = 1.f / sum;
            for (int si = 0; si < m; ++si) s_probs[qi][si] = (s_probs[qi][si] * inv) * s_rstd[si];
        }
    }
    __syncthreads();
    for (int qi = 0; qi < a.n_q; ++qi) {
        if (!a.norm_outs[qi]) continue;
        float lsq = 0.f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float acc = 0.f;
            for (int si = 0; si < m; ++si) {
                bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
                float v = lf_bf(((const bf16_t*)a.sources[si])[(int64_t)tok * h + c]);
                if (add_last) v = lf_rbf(v + lf_bf(a.partial_addend[(int64_t)tok * h + c]));
                acc = fmaf(s_probs[qi][si], v, acc);
            }
            lsq += acc * acc;
        }
        float rstd_n = rsqrtf(ink2_block_sum(lsq, s_red) / (float)h + a.norm_eps);
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float acc = 0.f;
            for (int si = 0; si < m; ++si) {
                bool add_last = (si == m - 1) && (a.partial_addend != nullptr);
                float v = lf_bf(((const bf16_t*)a.sources[si])[(int64_t)tok * h + c]);
                if (add_last) v = lf_rbf(v + lf_bf(a.partial_addend[(int64_t)tok * h + c]));
                acc = fmaf(s_probs[qi][si], v, acc);
            }
            float y = acc * rstd_n;
            if (a.norm_weights[qi]) y *= lf_bf(a.norm_weights[qi][c]);
            a.norm_outs[qi][(int64_t)tok * h + c] = lf_tobf(y);
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_ctrl_norm_cat, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    lf_pdl_wait();
    if (tok >= a.tokens || mi >= a.n_mods) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];

    int h = a.hidden;
    const float* d_row = a.dests[mi] + (int64_t)tok * h;
    const float* m_row = a.msgs[mi] + (int64_t)tok * h;
    bf16_t* dst = a.norm_cats + ((int64_t)mi * a.tokens + tok) * (2 * h);

    float sq_d = 0.f, sq_m = 0.f;
    if ((h & 3) == 0) {
        const float4* d4 = (const float4*)d_row;
        const float4* m4 = (const float4*)m_row;
        int h4 = h >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            sq_d += dv.x * dv.x + dv.y * dv.y + dv.z * dv.z + dv.w * dv.w;
            sq_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
        }
    } else {
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            sq_d += d_row[c] * d_row[c];
            sq_m += m_row[c] * m_row[c];
        }
    }
    sq_d = ink2_block_sum(sq_d, s_red);
    sq_m = ink2_block_sum(sq_m, s_red);
    float rstd_d = rsqrtf(sq_d / (float)h + a.ctrl_eps);
    float rstd_m = rsqrtf(sq_m / (float)h + a.ctrl_eps);

    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        dst[c] = lf_tobf(d_row[c] * rstd_d);
        dst[h + c] = lf_tobf(m_row[c] * rstd_m);
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_ctrl_down_batched, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    if (tok >= a.tokens || mi >= a.n_mods) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    int h = a.hidden;
    int h2 = 2 * h;
    int r = a.rank;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    const bf16_t* dw_base = a.down_ws[mi];
    bf16_t* out_h = a.scratch_hs + ((int64_t)mi * a.tokens + tok) * r;

    if (a.gain_ws[mi] != nullptr && a.forget_ws[mi] != nullptr) {
        int ri0 = (int)blockIdx.y * nwarps + wid;
        if (h == 2304 && (int)gridDim.y * nwarps >= r) {
            float part = 0.f;
            uint4 wd_reg[9];
            if (ri0 < r) {
                const uint4* wd8 = (const uint4*)(dw_base + (int64_t)ri0 * 4608);
                const uint4* wm8 = (const uint4*)(dw_base + (int64_t)ri0 * 4608 + 2304);
                const uint4* xm8 = (const uint4*)(a.gain_ws[mi] + (int64_t)tok * 2304);
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    int idx = u * 32 + lane;
                    wd_reg[u] = __ldg(wd8 + idx);
                    uint4 wm = __ldg(wm8 + idx);
                    uint4 xm = __ldg(xm8 + idx);
                    const bf16_t* xb = (const bf16_t*)&xm;
                    const bf16_t* wb = (const bf16_t*)&wm;
#pragma unroll
                    for (int j = 0; j < 8; ++j) part = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), part);
                }
            }
            if (a.tokens > 0) {
                lf_pdl_wait();
            }
            if (ri0 < r) {
                const uint4* xd8 = (const uint4*)(a.forget_ws[mi] + (int64_t)tok * 2304);
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    uint4 xd = __ldg(xd8 + u * 32 + lane);
                    const bf16_t* xb = (const bf16_t*)&xd;
                    const bf16_t* wb = (const bf16_t*)&wd_reg[u];
#pragma unroll
                    for (int j = 0; j < 8; ++j) part = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), part);
                }
                part = lf_warp_sum(part);
                if (lane == 0) out_h[ri0] = lf_tobf(part);
            }
            lf_pdl_launch();
            return;
        }

        lf_pdl_wait();
        const bf16_t* xd_row = a.forget_ws[mi] + (int64_t)tok * h;
        const bf16_t* xm_row = a.gain_ws[mi] + (int64_t)tok * h;
        for (int ri = ri0; ri < r; ri += (int)gridDim.y * nwarps) {
            const bf16_t* dw_d = dw_base + (int64_t)ri * h2;
            const bf16_t* dw_m = dw_d + h;
            float part = 0.f;
            for (int c = lane; c < h; c += 32) {
                part = fmaf(lf_bf(xd_row[c]), lf_bf(dw_d[c]), part);
                part = fmaf(lf_bf(xm_row[c]), lf_bf(dw_m[c]), part);
            }
            part = lf_warp_sum(part);
            if (lane == 0) out_h[ri] = lf_tobf(part);
        }
        lf_pdl_launch();
        return;
    }

    lf_pdl_wait();
    const bf16_t* nc = a.norm_cats + ((int64_t)mi * a.tokens + tok) * h2;
    for (int ri = (int)blockIdx.y * nwarps + wid; ri < r; ri += (int)gridDim.y * nwarps) {
        const bf16_t* dw = dw_base + (int64_t)ri * h2;
        float part = 0.f;
        if ((h2 & 7) == 0) {
            const uint4* x8 = (const uint4*)nc;
            const uint4* w8 = (const uint4*)dw;
            int n8 = h2 >> 3;
#pragma unroll 4
            for (int i = lane; i < n8; i += 32) {
                uint4 xu = __ldg(x8 + i);
                uint4 wu = __ldg(w8 + i);
                const bf16_t* xb = (const bf16_t*)&xu;
                const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    part = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), part);
                }
            }
        } else {
            for (int c = lane; c < h2; c += 32) {
                part = fmaf(lf_bf(nc[c]), lf_bf(dw[c]), part);
            }
        }
        part = lf_warp_sum(part);
        if (lane == 0) {
            out_h[ri] = lf_tobf(part);
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_ctrl_up_batched, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    int h = a.hidden;
    int r = a.rank;
    int hw = threadIdx.x >> 4;
    int sub = threadIdx.x & 15;
    int nhw = blockDim.x >> 4;

    if (tok >= a.tokens || mi >= a.n_mods) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    // Preload `gain_w` & `forget_w` into 2 `uint2` registers BEFORE `lf_pdl_wait()` when `1` channel/half-warp!
    const bool pre_wf = (r == 64) && ((int)gridDim.y * nhw >= h);
    const int c_pre = (int)blockIdx.y * nhw + hw;
    uint2 gu_pre = make_uint2(0u, 0u);
    uint2 fu_pre = make_uint2(0u, 0u);
    if (pre_wf && c_pre < h) {
        gu_pre = __ldg(((const uint2*)(a.gain_ws[mi] + (int64_t)c_pre * 64)) + sub);
        fu_pre = __ldg(((const uint2*)(a.forget_ws[mi] + (int64_t)c_pre * 64)) + sub);
    }

    if (a.tokens > 0) {
        lf_pdl_wait();
    }

    __shared__ float s_lat[128];
    const bf16_t* h_in = a.scratch_hs + ((int64_t)mi * a.tokens + tok) * r;
    for (int ri = threadIdx.x; ri < r; ri += blockDim.x) {
        s_lat[ri] = lf_bf(h_in[ri]);
    }
    __syncthreads();
    const float* d_row = a.dests[mi] + (int64_t)tok * h;
    const float* m_row = a.msgs[mi] + (int64_t)tok * h;
    const bf16_t* gw_base = a.gain_ws[mi];
    const bf16_t* fw_base = a.forget_ws[mi];
    float* out_row = a.ctrl_outs + ((int64_t)mi * a.tokens + tok) * h;

    float local_sq = 0.f;
    for (int c = (int)blockIdx.y * nhw + hw; c < h; c += (int)gridDim.y * nhw) {
        const bf16_t* gw = gw_base + (int64_t)c * r;
        const bf16_t* fw = fw_base + (int64_t)c * r;
        float g_acc = 0.f, f_acc = 0.f;
        if (r == 64) {
            uint2 gu = pre_wf ? gu_pre : __ldg(((const uint2*)gw) + sub);
            uint2 fu = pre_wf ? fu_pre : __ldg(((const uint2*)fw) + sub);
            const bf16_t* gp = (const bf16_t*)&gu;
            const bf16_t* fp = (const bf16_t*)&fu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float hv = s_lat[sub * 4 + j];
                g_acc = fmaf(hv, lf_bf(gp[j]), g_acc);
                f_acc = fmaf(hv, lf_bf(fp[j]), f_acc);
            }
        } else {
            for (int ri = sub; ri < r; ri += 16) {
                float hv = s_lat[ri];
                g_acc = fmaf(hv, lf_bf(gw[ri]), g_acc);
                f_acc = fmaf(hv, lf_bf(fw[ri]), f_acc);
            }
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
            f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
        }
        if (sub == 0) {
            float mix = (1.f - tanhf(f_acc)) * d_row[c] + tanhf(g_acc) * m_row[c];
            out_row[c] = mix;
            local_sq = fmaf(mix, mix, local_sq);
        }
    }

    // Optional inline `rms_norm_batched3` fusion when `a.down_ws[0] != nullptr` (`uint32_t ctrs[64]` + `float part_sq[64 * 256]`):
    if (a.down_ws[0] != nullptr) {
        __shared__ int s_is_last;
        __syncthreads();
        float cta_sq = ink2_block_sum(local_sq, s_lat);
        int slot_i = mi * a.tokens + tok;
        int num_by = (int)gridDim.y;
        uint32_t* ctrs = (uint32_t*)a.down_ws[0];
        float* part_sq = (float*)(ctrs + 64);
        if (threadIdx.x == 0) {
            part_sq[slot_i * 256 + (int)blockIdx.y] = cta_sq;
            __threadfence();
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(ctrs + slot_i) : "memory");
#else
            prev = atomicAdd(ctrs + slot_i, 1u);
#endif
            if (prev + 1u == (uint32_t)num_by) {
                atomicExch(ctrs + slot_i, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            const volatile float* psq_v = (const volatile float*)(part_sq + slot_i * 256);
            float p_val = ((int)threadIdx.x < num_by) ? psq_v[(int)threadIdx.x] : 0.f;
            float tot_sq = ink2_block_sum(p_val, s_lat);
            float rstd = rsqrtf(tot_sq / (float)h + a.norm_eps);
            const bf16_t* nw = a.norm_ws[mi];
            bf16_t* dst = a.norm_outs[mi] + (int64_t)tok * h;
            lf_pdl_launch();
            if ((h & 3) == 0) {
                int h4 = h >> 2;
                for (int i4 = (int)threadIdx.x; i4 < h4; i4 += (int)blockDim.x) {
                    float4 ov;
#if LF_ARCH >= 800
                    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                                 : "=f"(ov.x), "=f"(ov.y), "=f"(ov.z), "=f"(ov.w)
                                 : "l"(((const float4*)out_row) + i4));
#else
                    const volatile float* op = (const volatile float*)(out_row + i4 * 4);
                    ov = make_float4(op[0], op[1], op[2], op[3]);
#endif
                    uint2 out_u;
                    bf16_t* dp = (bf16_t*)&out_u;
                    if (nw) {
                        uint2 wu = __ldg(((const uint2*)nw) + i4);
                        const bf16_t* wp = (const bf16_t*)&wu;
                        dp[0] = lf_tobf(ov.x * rstd * lf_bf(wp[0]));
                        dp[1] = lf_tobf(ov.y * rstd * lf_bf(wp[1]));
                        dp[2] = lf_tobf(ov.z * rstd * lf_bf(wp[2]));
                        dp[3] = lf_tobf(ov.w * rstd * lf_bf(wp[3]));
                    } else {
                        dp[0] = lf_tobf(ov.x * rstd);
                        dp[1] = lf_tobf(ov.y * rstd);
                        dp[2] = lf_tobf(ov.z * rstd);
                        dp[3] = lf_tobf(ov.w * rstd);
                    }
                    ((uint2*)dst)[i4] = out_u;
                }
            } else {
                const volatile float* out_v = (const volatile float*)out_row;
                for (int c = (int)threadIdx.x; c < h; c += (int)blockDim.x) {
                    float y = out_v[c] * rstd;
                    if (nw) y *= lf_bf(__ldg(nw + c));
                    dst[c] = lf_tobf(y);
                }
            }
            return;
        }
    }
    lf_pdl_launch();
}

LF_KERNEL(ink2_rms_norm_batched3, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    lf_pdl_wait();
    if (tok >= a.tokens || mi >= a.n_mods) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];

    int h = a.hidden;
    const bf16_t* w = a.norm_ws[mi];
    bf16_t* dst = a.norm_outs[mi] + (int64_t)tok * h;

    if (a.ctrl_outs == nullptr) {
        const bf16_t* xb = a.norm_cats + (int64_t)tok * h;
        float sq = 0.f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float v = lf_bf(xb[c]);
            sq += v * v;
        }
        float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)h + a.norm_eps);
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float y = lf_bf(xb[c]) * rstd;
            if (w) y *= lf_bf(w[c]);
            dst[c] = lf_tobf(y);
        }
        lf_pdl_launch();
        return;
    }

    const float* xf = a.ctrl_outs + ((int64_t)mi * a.tokens + tok) * h;
    float sq = 0.f;
    if ((h & 3) == 0) {
        const float4* x4 = (const float4*)xf;
        int h4 = h >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 v = x4[i];
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            sq += xf[c] * xf[c];
        }
    }
    float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)h + a.norm_eps);
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float y = xf[c] * rstd;
        if (w) y *= lf_bf(w[c]);
        dst[c] = lf_tobf(y);
    }
    lf_pdl_launch();
}

// Portable 8-CTA DSMEM cluster fused controller (`grid = [8, 1, n_mods], block = [256, 1, 1], cluster = [8, 1, 1]`):
// Fuses `ctrl_down_batched` + `ctrl_up_batched` + `rms_norm_batched3` for `1 <= tokens <= 8, rank == 64, hidden <= 4096`:
// - Streams `down_w [64, 2 * hidden]`, `gain_w [hidden, 64]`, and `forget_w [hidden, 64]` ONCE across all `tokens` (`8x` less weight traffic at `M = 8`!).
// - Broadcasts `s_lat[tokens][64]` and `s_rstd[tokens]` across cluster peers via DSMEM (`lf_dsmem_map`), eliminating `scratch_hs` & `ctrl_outs` global traffic and cutting `108` launches/round to `36`!
// - 100% row-invariant across `tokens = 1..8`!
LF_KERNEL(ink2_ctrl_fused_cluster8, Ink2CtrlBatchArgs) {
    __shared__ float s_lat[8][64];
    __shared__ float s_mix[8][512];
    __shared__ float s_sq[8][8];
    __shared__ float s_rstd[8];
    __shared__ float s_red[32];

    int mi = (int)blockIdx.z;
    int T = a.tokens;
    int h = a.hidden;
    int r = a.rank;
    if (mi >= a.n_mods || T <= 0 || T > 8 || r != 64 || h <= 0 || h > 4096) return;

    int crank = lf_cluster_rank();
    int csize = lf_cluster_size();
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    lf_cluster_sync();
    lf_pdl_wait();

    // Stage 1: CTA `crank` (`0..7`), warp `wid` (`0..7`) computes row `ri = crank * 8 + wid` of `down_w [64, 2 * h]`
    // simultaneously across all `t = 0..T`, reading `dw` ONCE!
    int h2 = 2 * h;
    int ri = crank * 8 + wid;
    if (ri < 64) {
        const bf16_t* dw = a.down_ws[mi] + (int64_t)ri * h2;
        float acc_t[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if ((h2 & 7) == 0) {
            const uint4* w8 = (const uint4*)dw;
            int n8 = h2 >> 3;
            for (int i = lane; i < n8; i += 32) {
                uint4 wu = __ldg(w8 + i);
                const bf16_t* wb = (const bf16_t*)&wu;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < T) {
                        const uint4* x8 = (const uint4*)(a.norm_cats + ((int64_t)mi * T + t) * h2);
                        uint4 xu = __ldg(x8 + i);
                        const bf16_t* xb = (const bf16_t*)&xu;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc_t[t] = fmaf(lf_bf(xb[j]), lf_bf(wb[j]), acc_t[t]);
                        }
                    }
                }
            }
        } else {
            for (int c = lane; c < h2; c += 32) {
                float wv = lf_bf(__ldg(dw + c));
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < T) {
                        const bf16_t* nc = a.norm_cats + ((int64_t)mi * T + t) * h2;
                        acc_t[t] = fmaf(lf_bf(__ldg(nc + c)), wv, acc_t[t]);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float v_lat = lf_rbf(lf_warp_sum(acc_t[t]));
                if (lane < csize) {
                    lf_dsmem_map(&s_lat[0][0], lane)[t * 64 + ri] = v_lat;
                }
            }
        }
    }
    lf_cluster_sync();

    // Stage 2: CTA `crank` computes columns `[c_start .. c_end)` (`<= 512` cols) of `gain_w` & `forget_w`,
    // reading weights ONCE across all `t = 0..T`!
    int cols_per_cta = (h + csize - 1) / csize;
    int c_start = crank * cols_per_cta;
    int c_end = min(h, c_start + cols_per_cta);
    int hw = tid >> 4;
    int sub = tid & 15;
    const bf16_t* gw_base = a.gain_ws[mi];
    const bf16_t* fw_base = a.forget_ws[mi];
    float local_sq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int c = c_start + hw; c < c_end; c += 16) {
        uint2 gu = __ldg(((const uint2*)(gw_base + (int64_t)c * 64)) + sub);
        uint2 fu = __ldg(((const uint2*)(fw_base + (int64_t)c * 64)) + sub);
        const bf16_t* gp = (const bf16_t*)&gu;
        const bf16_t* fp = (const bf16_t*)&fu;
        float gp0 = lf_bf(gp[0]), gp1 = lf_bf(gp[1]), gp2 = lf_bf(gp[2]), gp3 = lf_bf(gp[3]);
        float fp0 = lf_bf(fp[0]), fp1 = lf_bf(fp[1]), fp2 = lf_bf(fp[2]), fp3 = lf_bf(fp[3]);

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float l0 = s_lat[t][sub * 4 + 0];
                float l1 = s_lat[t][sub * 4 + 1];
                float l2 = s_lat[t][sub * 4 + 2];
                float l3 = s_lat[t][sub * 4 + 3];
                float g_acc = fmaf(l3, gp3, fmaf(l2, gp2, fmaf(l1, gp1, l0 * gp0)));
                float f_acc = fmaf(l3, fp3, fmaf(l2, fp2, fmaf(l1, fp1, l0 * fp0)));
#pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
                }
                if (sub == 0) {
                    float d_val = a.dests[mi][(int64_t)t * h + c];
                    float m_val = a.msgs[mi][(int64_t)t * h + c];
                    float mix = (1.f - tanhf(f_acc)) * d_val + tanhf(g_acc) * m_val;
                    s_mix[t][c - c_start] = mix;
                    local_sq[t] = fmaf(mix, mix, local_sq[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float csq = ink2_block_sum(local_sq[t], s_red);
            if (tid == 0) {
                lf_dsmem_map(&s_sq[0][0], 0)[t * 8 + crank] = csq;
            }
        }
    }
    lf_cluster_sync();

    if (crank == 0 && wid == 0) {
        for (int t = 0; t < T; ++t) {
            float tot = (lane < csize) ? s_sq[t][lane] : 0.f;
#pragma unroll
            for (int mask = 4; mask > 0; mask >>= 1) {
                tot += __shfl_xor_sync(0xffffffffu, tot, mask);
            }
            float rstd = rsqrtf(tot / (float)h + a.norm_eps);
            if (lane < csize) {
                lf_dsmem_map(&s_rstd[0], lane)[t] = rstd;
            }
        }
    }
    lf_cluster_sync();

    const bf16_t* nw = a.norm_ws[mi];
    int span = c_end - c_start;
    lf_pdl_launch();
    for (int i = tid; i < span; i += 256) {
        int c = c_start + i;
        float wv = nw ? lf_bf(__ldg(nw + c)) : 1.f;
        for (int t = 0; t < T; ++t) {
            a.norm_outs[mi][(int64_t)t * h + c] = lf_tobf(s_mix[t][i] * s_rstd[t] * wv);
        }
    }
    lf_cluster_sync();
}

// Prefill controller epilogue (`grid = [tokens, 1, 1], block = [256, 1, 1]`):
// Reads `gain_f32 = a.ctrl_outs [tokens, hidden]`, `forget_f32 = a.ctrl_outs + tokens * hidden`,
// `dest = a.dests[0]`, `msg = a.msgs[0]`, computes `mixed = (1 - tanh(forget)) * dest + tanh(gain) * msg`,
// RMS-norms `mixed` by `a.norm_ws[0]`, and writes BF16 `a.norm_outs[0]`.
LF_KERNEL(ink2_ctrl_apply_gates_rmsnorm, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    lf_pdl_wait();
    if (tok >= a.tokens) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_red[32];

    int h = a.hidden;
    const float* d_row = a.dests[0] + (int64_t)tok * h;
    const float* m_row = a.msgs[0] + (int64_t)tok * h;
    const bf16_t* nw = a.norm_ws[0];
    bf16_t* dst = a.norm_outs[0] + (int64_t)tok * h;

    float sq = 0.f;
    if (a.rank < 0) {
        // Packed BF16 `[tokens, 2 * hidden]` (`[gain (h), forget (h)]` per row) from single `gain_forget_w` GEMM!
        const bf16_t* gf_row = ((const bf16_t*)a.ctrl_outs) + (int64_t)tok * (2 * h);
        const bf16_t* g_bf = gf_row;
        const bf16_t* f_bf = gf_row + h;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float mix = (1.f - tanhf(lf_bf(f_bf[c]))) * d_row[c] + tanhf(lf_bf(g_bf[c])) * m_row[c];
            sq = fmaf(mix, mix, sq);
        }
        float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)h + a.norm_eps);
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float mix = (1.f - tanhf(lf_bf(f_bf[c]))) * d_row[c] + tanhf(lf_bf(g_bf[c])) * m_row[c];
            float y = mix * rstd;
            if (nw) y *= lf_bf(nw[c]);
            dst[c] = lf_tobf(y);
        }
    } else {
        const float* g_row = a.ctrl_outs + (int64_t)tok * h;
        const float* f_row = a.ctrl_outs + ((int64_t)a.tokens + tok) * h;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float mix = (1.f - tanhf(f_row[c])) * d_row[c] + tanhf(g_row[c]) * m_row[c];
            sq = fmaf(mix, mix, sq);
        }
        float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)h + a.norm_eps);
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float mix = (1.f - tanhf(f_row[c])) * d_row[c] + tanhf(g_row[c]) * m_row[c];
            float y = mix * rstd;
            if (nw) y *= lf_bf(nw[c]);
            dst[c] = lf_tobf(y);
        }
    }
    lf_pdl_launch();
}

// Single-launch Dual BlockAttnRes (`dest` + optional `msg`) + `ctrl_norm_cat` (`grid = [tokens, 1, 1], block = [256, 1, 1]`):
// - Overlaps `dest_sources[0 .. m - 2]` BEFORE `lf_pdl_wait()` (`up to 90%` of work hidden behind prior MoE/Wo!).
// - When `a.num_bank_sources == 0`, skips bank `AttnRes` completely (using pass-precomputed `ink2_loop_bank_msgs_pass`!);
//   and when `a._pad == 1`, packs `dest_norms` at stride `h` instead of `2 * h`!
// sm_86 can host 2 CTAs/SM here too (288 thr x2 = 576 thr/SM, <=113 regs/thread cap; smem ~24.2 KiB x2 < 100 KiB).
#define INK2_DUAL2304_LB __launch_bounds__(288, 2)
extern "C" __global__ INK2_DUAL2304_LB void ink2_attn_res_dual_2304(const __grid_constant__ Ink2AttnResDualNormCatArgs a) {
    const int tok = (int)blockIdx.x;
    if (tok >= a.tokens ||
        a.num_dest_sources < 1 || a.num_dest_sources > 10 ||
        a.num_bank_sources < 0 || a.num_bank_sources > 4 ||
        a.n_dest_q < 1 || a.n_dest_q > 3 ||
        a.n_mods < 1 || a.n_mods > 3) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wsq2[9][10];
    __shared__ float s_wd2[3][9][10];
    __shared__ float s_probs[3][10];
    __shared__ float s_red[32];
    {
        bool waited_pdl = false;

        auto run_ares_288 = [&](const void* const* srcs, const bf16_t* addend, int m, int n_q,
                                const float* queries, float* out_f32, float (&acc_reg)[3][8], float (&rstd_out)[3],
                                bool wait_on_last) {
            const float4* qf0 = (const float4*)queries;
            const float4* qf1 = (const float4*)(queries + 2304);
            const float4* qf2 = (const float4*)(queries + 4608);
            float4 q0_lo = __ldg(qf0 + 2 * tid), q0_hi = __ldg(qf0 + 2 * tid + 1);
            float4 q1_lo = (n_q > 1) ? __ldg(qf1 + 2 * tid) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 q1_hi = (n_q > 1) ? __ldg(qf1 + 2 * tid + 1) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 q2_lo = (n_q > 2) ? __ldg(qf2 + 2 * tid) : make_float4(0.f, 0.f, 0.f, 0.f);
            float4 q2_hi = (n_q > 2) ? __ldg(qf2 + 2 * tid + 1) : make_float4(0.f, 0.f, 0.f, 0.f);

            uint4 v_reg[7];
#pragma unroll
            for (int si = 0; si < 7; ++si) v_reg[si] = make_uint4(0u, 0u, 0u, 0u);
            const bool inline_sc = wait_on_last && ((a._pad & 2) != 0) && (m <= 7);
            const bool commit_m1 = (a.tokens == 1) && ((a._pad & 4) != 0);
            int wait_si = max(0, m - 2);
            auto load_src_u4 = [&](int si) -> uint4 {
                bool is_last = (si == m - 1);
                bool add_last = is_last && (addend != nullptr);
                if (inline_sc && is_last) {
                    uint4 sc_u = ink2_inline_sconv4_u4(
                        (const bf16_t*)a.dest_sources[7],
                        (const bf16_t*)a.dest_sources[8],
                        (bf16_t*)a.dest_sources[9],
                        tok,
                        2304,
                        tid,
                        5,
                        commit_m1);
                    if (add_last) {
                        ((uint4*)((bf16_t*)addend + (int64_t)tok * 2304))[tid] = sc_u;
                        uint4 su = ((const uint4*)((const bf16_t*)srcs[si] + (int64_t)tok * 2304))[tid];
                        const bf16_t* sp = (const bf16_t*)&su;
                        const bf16_t* ap = (const bf16_t*)&sc_u;
                        bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                        for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                        return su;
                    } else {
                        ((uint4*)((bf16_t*)srcs[si] + (int64_t)tok * 2304))[tid] = sc_u;
                        return sc_u;
                    }
                }
                uint4 su = ((const uint4*)((const bf16_t*)srcs[si] + (int64_t)tok * 2304))[tid];
                if (add_last) {
                    uint4 au = ((const uint4*)(addend + (int64_t)tok * 2304))[tid];
                    const bf16_t* sp = (const bf16_t*)&su;
                    const bf16_t* ap = (const bf16_t*)&au;
                    bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                }
                return su;
            };

#pragma unroll
            for (int si = 0; si < 10; ++si) {
                if (si < m) {
                    if (wait_on_last && si == wait_si && !waited_pdl) {
                        if (a.tokens > 0) lf_pdl_wait();
                        waited_pdl = true;
                    }
                    uint4 su = load_src_u4(si);
                    if (si < 7) v_reg[si] = su;
                    const bf16_t* vp = (const bf16_t*)&su;
                    float v[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = lf_bf(vp[j]);
                    float sq = 0.f;
                    if (a.normalize_values) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) sq = fmaf(v[j], v[j], sq);
                    }
                    float d0 = fmaf(q0_lo.x, v[0], fmaf(q0_lo.y, v[1], fmaf(q0_lo.z, v[2], fmaf(q0_lo.w, v[3],
                               fmaf(q0_hi.x, v[4], fmaf(q0_hi.y, v[5], fmaf(q0_hi.z, v[6], q0_hi.w * v[7])))))));
                    float d1 = 0.f, d2 = 0.f;
                    if (n_q > 1) {
                        d1 = fmaf(q1_lo.x, v[0], fmaf(q1_lo.y, v[1], fmaf(q1_lo.z, v[2], fmaf(q1_lo.w, v[3],
                             fmaf(q1_hi.x, v[4], fmaf(q1_hi.y, v[5], fmaf(q1_hi.z, v[6], q1_hi.w * v[7])))))));
                    }
                    if (n_q > 2) {
                        d2 = fmaf(q2_lo.x, v[0], fmaf(q2_lo.y, v[1], fmaf(q2_lo.z, v[2], fmaf(q2_lo.w, v[3],
                             fmaf(q2_hi.x, v[4], fmaf(q2_hi.y, v[5], fmaf(q2_hi.z, v[6], q2_hi.w * v[7])))))));
                    }
                    sq = lf_warp_sum(sq);
                    d0 = lf_warp_sum(d0);
                    if (n_q > 1) d1 = lf_warp_sum(d1);
                    if (n_q > 2) d2 = lf_warp_sum(d2);
                    if (lane == 0) {
                        s_wsq2[wid][si] = sq;
                        s_wd2[0][wid][si] = d0;
                        if (n_q > 1) s_wd2[1][wid][si] = d1;
                        if (n_q > 2) s_wd2[2][wid][si] = d2;
                    }
                }
            }
            __syncthreads();

            if (wid == 0) {
                float rstd = 1.f;
                float dot_q[3] = {0.f, 0.f, 0.f};
                if (lane < m) {
                    float sq = 0.f;
#pragma unroll
                    for (int w = 0; w < 9; ++w) {
                        sq += s_wsq2[w][lane];
                        dot_q[0] += s_wd2[0][w][lane];
                        if (n_q > 1) dot_q[1] += s_wd2[1][w][lane];
                        if (n_q > 2) dot_q[2] += s_wd2[2][w][lane];
                    }
                    rstd = a.normalize_values ? rsqrtf(sq * (1.f / 2304.f) + a.ares_eps) : 1.f;
                    dot_q[0] *= rstd;
                    dot_q[1] *= rstd;
                    dot_q[2] *= rstd;
                }
#pragma unroll
                for (int qi = 0; qi < 3; ++qi) {
                    if (qi < n_q) {
                        float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                        float mx = lf_warp_max(sc);
                        float ex = (lane < m) ? expf(sc - mx) : 0.f;
                        float denom = lf_warp_sum(ex);
                        if (lane < m) s_probs[qi][lane] = (ex / denom) * rstd;
                    }
                }
            }
            __syncthreads();

            float a0[8] = {0.f}, a1[8] = {0.f}, a2[8] = {0.f};
#pragma unroll
            for (int si = 0; si < 10; ++si) {
                if (si < m) {
                    uint4 su = (si < 7) ? v_reg[si] : load_src_u4(si);
                    const bf16_t* vp = (const bf16_t*)&su;
                    float p0 = s_probs[0][si];
                    float p1 = (n_q > 1) ? s_probs[1][si] : 0.f;
                    float p2 = (n_q > 2) ? s_probs[2][si] : 0.f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float vj = lf_bf(vp[j]);
                        a0[j] = fmaf(p0, vj, a0[j]);
                        if (n_q > 1) a1[j] = fmaf(p1, vj, a1[j]);
                        if (n_q > 2) a2[j] = fmaf(p2, vj, a2[j]);
                    }
                }
            }
            float4* o0 = (float4*)(out_f32 + (int64_t)tok * 2304);
            float4* o1 = (float4*)(out_f32 + ((int64_t)a.tokens + tok) * 2304);
            float4* o2 = (float4*)(out_f32 + ((int64_t)2 * a.tokens + tok) * 2304);
            o0[2 * tid + 0] = make_float4(a0[0], a0[1], a0[2], a0[3]);
            o0[2 * tid + 1] = make_float4(a0[4], a0[5], a0[6], a0[7]);
            if (n_q > 1) {
                o1[2 * tid + 0] = make_float4(a1[0], a1[1], a1[2], a1[3]);
                o1[2 * tid + 1] = make_float4(a1[4], a1[5], a1[6], a1[7]);
            }
            if (n_q > 2) {
                o2[2 * tid + 0] = make_float4(a2[0], a2[1], a2[2], a2[3]);
                o2[2 * tid + 1] = make_float4(a2[4], a2[5], a2[6], a2[7]);
            }
            float sq_out[3] = {0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sq_out[0] = fmaf(a0[j], a0[j], sq_out[0]);
                if (n_q > 1) sq_out[1] = fmaf(a1[j], a1[j], sq_out[1]);
                if (n_q > 2) sq_out[2] = fmaf(a2[j], a2[j], sq_out[2]);
                acc_reg[0][j] = a0[j];
                acc_reg[1][j] = a1[j];
                acc_reg[2][j] = a2[j];
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < n_q) {
                    rstd_out[qi] = rsqrtf(ink2_block_sum(sq_out[qi], s_red) * (1.f / 2304.f) + a.ctrl_eps);
                }
            }
            __syncthreads();
        };

        auto pack_f8_to_u4 = [](const float (&v)[8], float s) -> uint4 {
            uint4 u;
            bf16_t* p = (bf16_t*)&u;
#pragma unroll
            for (int j = 0; j < 8; ++j) p[j] = lf_tobf(v[j] * s);
            return u;
        };

        const bool do_dest = (gridDim.y < 2) || (blockIdx.y == 0);
        const bool do_msg  = (a.num_bank_sources > 0) && ((gridDim.y < 2) || (blockIdx.y == 1));
        float d_acc8[3][8], m_acc8[3][8];
        float rstd_d[3] = {1.f, 1.f, 1.f};
        float rstd_m[3] = {1.f, 1.f, 1.f};
        if (do_dest) {
            run_ares_288(a.dest_sources, a.dest_addend, a.num_dest_sources, a.n_dest_q, a.dest_queries, a.dest_out, d_acc8, rstd_d, true);
        }
        if (!waited_pdl) {
            lf_pdl_wait();
            waited_pdl = true;
        }
        if (do_msg) {
            run_ares_288(a.bank_sources, nullptr, a.num_bank_sources, a.n_mods, a.msg_queries, a.msg_out, m_acc8, rstd_m, false);
        }

        const bool compact_dest = (a._pad & 1) != 0;
        auto pack_dest_mi = [&](int mi_c) -> uint4 {
            if (a.n_dest_q == 1 || mi_c == 0) return pack_f8_to_u4(d_acc8[0], rstd_d[0]);
            if (mi_c == 1) return pack_f8_to_u4(d_acc8[1], rstd_d[1]);
            return pack_f8_to_u4(d_acc8[2], rstd_d[2]);
        };
#pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            if (mi < a.n_mods) {
                if (compact_dest) {
                    if (do_dest && (a.n_dest_q > 1 || mi == 0)) {
                        uint4* dst_d4 = (uint4*)(a.norm_cats_out + ((int64_t)mi * a.tokens + tok) * 2304);
                        dst_d4[tid] = pack_dest_mi(mi);
                    }
                } else {
                    uint4* dst_d4 = (uint4*)(a.norm_cats_out + ((int64_t)mi * a.tokens + tok) * 4608);
                    uint4* dst_m4 = dst_d4 + 288;
                    if (do_dest) {
                        dst_d4[tid] = pack_dest_mi(mi);
                    }
                    if (do_msg) {
                        dst_m4[tid] = pack_f8_to_u4(m_acc8[mi], rstd_m[mi]);
                    }
                }
            }
        }
        lf_pdl_launch();
    }
}

LF_KERNEL(ink2_attn_res_dual_norm_cat, Ink2AttnResDualNormCatArgs) {
    const int tok = (int)blockIdx.x;
    if (tok >= a.tokens) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }
    const int h = a.hidden;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_wsq[8][10];
    __shared__ float s_wd[3][8][10];
    __shared__ float s_probs[3][10];
    __shared__ float s_red[32];

    if (a.num_dest_sources >= 1 && a.num_dest_sources <= 10 &&
        a.num_bank_sources >= 0 && a.num_bank_sources <= 4 &&
        a.n_dest_q >= 1 && a.n_dest_q <= 3 &&
        a.n_mods >= 1 && a.n_mods <= 3 &&
        blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
        const int h4 = h >> 2;
        bool waited_pdl = false;

        auto run_ares = [&](const void* const* srcs, const bf16_t* addend, int m, int n_q,
                            const float* queries, float* out_f32, float4 (&acc_reg)[3][3], float (&rstd_out)[3],
                            bool wait_on_last) {
            const float4* qf0 = (const float4*)queries;
            const float4* qf1 = (const float4*)(queries + h);
            const float4* qf2 = (const float4*)(queries + 2 * h);
            float4 q0_r[3], q1_r[3], q2_r[3];
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int i4 = ch * 256 + tid;
                q0_r[ch] = (i4 < h4) ? __ldg(qf0 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
                q1_r[ch] = (n_q > 1 && i4 < h4) ? __ldg(qf1 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
                q2_r[ch] = (n_q > 2 && i4 < h4) ? __ldg(qf2 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            }

            uint2 v_reg[7][3];
#pragma unroll
            for (int si = 0; si < 7; ++si) {
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) v_reg[si][ch] = make_uint2(0u, 0u);
            }
            const bool inline_sc = wait_on_last && ((a._pad & 2) != 0) && (m <= 7);
            const bool commit_m1 = (a.tokens == 1) && ((a._pad & 4) != 0);
            int wait_si = max(0, m - 2);
            auto load_src_u2 = [&](int si, int i4) -> uint2 {
                bool is_last = (si == m - 1);
                bool add_last = is_last && (addend != nullptr);
                if (inline_sc && is_last) {
                    uint2 sc_u = ink2_inline_sconv4_u2(
                        (const bf16_t*)a.dest_sources[7],
                        (const bf16_t*)a.dest_sources[8],
                        (bf16_t*)a.dest_sources[9],
                        tok,
                        h,
                        i4,
                        (h > 0 ? 5 : 4),
                        commit_m1);
                    if (add_last) {
                        ((uint2*)((bf16_t*)addend + (int64_t)tok * h))[i4] = sc_u;
                        uint2 su = ((const uint2*)((const bf16_t*)srcs[si] + (int64_t)tok * h))[i4];
                        const bf16_t* sp = (const bf16_t*)&su;
                        const bf16_t* ap = (const bf16_t*)&sc_u;
                        bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                        for (int j = 0; j < 4; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                        return su;
                    } else {
                        ((uint2*)((bf16_t*)srcs[si] + (int64_t)tok * h))[i4] = sc_u;
                        return sc_u;
                    }
                }
                const uint2* sb2 = (const uint2*)((const bf16_t*)srcs[si] + (int64_t)tok * h);
                uint2 su = sb2[i4];
                if (add_last) {
                    uint2 au = ((const uint2*)(addend + (int64_t)tok * h))[i4];
                    const bf16_t* sp = (const bf16_t*)&su;
                    const bf16_t* ap = (const bf16_t*)&au;
                    bf16_t* dp = (bf16_t*)&su;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dp[j] = lf_tobf(lf_bf(sp[j]) + lf_bf(ap[j]));
                }
                return su;
            };

#pragma unroll
            for (int si = 0; si < 10; ++si) {
                if (si < m) {
                    if (wait_on_last && si == wait_si && !waited_pdl) {
                        if (a.tokens > 0) lf_pdl_wait();
                        waited_pdl = true;
                    }
                    float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        int i4 = ch * 256 + tid;
                        if (i4 < h4) {
                            uint2 su = load_src_u2(si, i4);
                            if (si < 7) v_reg[si][ch] = su;
                            const bf16_t* vp = (const bf16_t*)&su;
                            float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                            if (a.normalize_values) {
                                sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
                            }
                            d0 = fmaf(q0_r[ch].x, v0, fmaf(q0_r[ch].y, v1, fmaf(q0_r[ch].z, v2, fmaf(q0_r[ch].w, v3, d0))));
                            if (n_q > 1) d1 = fmaf(q1_r[ch].x, v0, fmaf(q1_r[ch].y, v1, fmaf(q1_r[ch].z, v2, fmaf(q1_r[ch].w, v3, d1))));
                            if (n_q > 2) d2 = fmaf(q2_r[ch].x, v0, fmaf(q2_r[ch].y, v1, fmaf(q2_r[ch].z, v2, fmaf(q2_r[ch].w, v3, d2))));
                        }
                    }
                    sq = lf_warp_sum(sq);
                    d0 = lf_warp_sum(d0);
                    if (n_q > 1) d1 = lf_warp_sum(d1);
                    if (n_q > 2) d2 = lf_warp_sum(d2);
                    if (lane == 0) {
                        s_wsq[wid][si] = sq;
                        s_wd[0][wid][si] = d0;
                        if (n_q > 1) s_wd[1][wid][si] = d1;
                        if (n_q > 2) s_wd[2][wid][si] = d2;
                    }
                }
            }
            __syncthreads();

            if (wid == 0) {
                float rstd = 1.f;
                float dot_q[3] = {0.f, 0.f, 0.f};
                if (lane < m) {
                    float sq = 0.f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) {
                        sq += s_wsq[w][lane];
                        dot_q[0] += s_wd[0][w][lane];
                        if (n_q > 1) dot_q[1] += s_wd[1][w][lane];
                        if (n_q > 2) dot_q[2] += s_wd[2][w][lane];
                    }
                    rstd = a.normalize_values ? rsqrtf(sq / (float)h + a.ares_eps) : 1.f;
                    dot_q[0] *= rstd;
                    dot_q[1] *= rstd;
                    dot_q[2] *= rstd;
                }
#pragma unroll
                for (int qi = 0; qi < 3; ++qi) {
                    if (qi < n_q) {
                        float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                        float mx = lf_warp_max(sc);
                        float ex = (lane < m) ? expf(sc - mx) : 0.f;
                        float denom = lf_warp_sum(ex);
                        if (lane < m) s_probs[qi][lane] = (ex / denom) * rstd;
                    }
                }
            }
            __syncthreads();

            float sq_out[3] = {0.f, 0.f, 0.f};
            float4* o0 = (float4*)(out_f32 + (int64_t)tok * h);
            float4* o1 = (float4*)(out_f32 + ((int64_t)a.tokens + tok) * h);
            float4* o2 = (float4*)(out_f32 + ((int64_t)2 * a.tokens + tok) * h);
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int i4 = ch * 256 + tid;
                float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (i4 < h4) {
#pragma unroll
                    for (int si = 0; si < 10; ++si) {
                        if (si < m) {
                            uint2 su = (si < 7) ? v_reg[si][ch] : load_src_u2(si, i4);
                            const bf16_t* vp = (const bf16_t*)&su;
                            float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                            float p0 = s_probs[0][si];
                            a0.x = fmaf(p0, v0, a0.x); a0.y = fmaf(p0, v1, a0.y);
                            a0.z = fmaf(p0, v2, a0.z); a0.w = fmaf(p0, v3, a0.w);
                            if (n_q > 1) {
                                float p1 = s_probs[1][si];
                                a1.x = fmaf(p1, v0, a1.x); a1.y = fmaf(p1, v1, a1.y);
                                a1.z = fmaf(p1, v2, a1.z); a1.w = fmaf(p1, v3, a1.w);
                            }
                            if (n_q > 2) {
                                float p2 = s_probs[2][si];
                                a2.x = fmaf(p2, v0, a2.x); a2.y = fmaf(p2, v1, a2.y);
                                a2.z = fmaf(p2, v2, a2.z); a2.w = fmaf(p2, v3, a2.w);
                            }
                        }
                    }
                    o0[i4] = a0;
                    sq_out[0] += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
                    if (n_q > 1) {
                        o1[i4] = a1;
                        sq_out[1] += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
                    }
                    if (n_q > 2) {
                        o2[i4] = a2;
                        sq_out[2] += a2.x * a2.x + a2.y * a2.y + a2.z * a2.z + a2.w * a2.w;
                    }
                }
                acc_reg[0][ch] = a0;
                acc_reg[1][ch] = a1;
                acc_reg[2][ch] = a2;
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < n_q) {
                    rstd_out[qi] = rsqrtf(ink2_block_sum(sq_out[qi], s_red) / (float)h + a.ctrl_eps);
                }
            }
            __syncthreads();
        };

        auto pack_f4_to_u2 = [](float4 v, float s) -> uint2 {
            uint2 u;
            bf16_t* p = (bf16_t*)&u;
            p[0] = lf_tobf(v.x * s);
            p[1] = lf_tobf(v.y * s);
            p[2] = lf_tobf(v.z * s);
            p[3] = lf_tobf(v.w * s);
            return u;
        };

        const bool do_dest = (gridDim.y < 2) || (blockIdx.y == 0);
        const bool do_msg  = (a.num_bank_sources > 0) && ((gridDim.y < 2) || (blockIdx.y == 1));
        float4 d_acc[3][3], m_acc[3][3];
        float rstd_d[3] = {1.f, 1.f, 1.f};
        float rstd_m[3] = {1.f, 1.f, 1.f};
        if (do_dest) {
            run_ares(a.dest_sources, a.dest_addend, a.num_dest_sources, a.n_dest_q, a.dest_queries, a.dest_out, d_acc, rstd_d, true);
        }
        if (!waited_pdl) {
            lf_pdl_wait();
            waited_pdl = true;
        }
        if (do_msg) {
            run_ares(a.bank_sources, nullptr, a.num_bank_sources, a.n_mods, a.msg_queries, a.msg_out, m_acc, rstd_m, false);
        }

        const bool compact_dest = (a._pad & 1) != 0;
#pragma unroll
        for (int mi = 0; mi < 3; ++mi) {
            if (mi < a.n_mods) {
                if (compact_dest) {
                    if (do_dest && (a.n_dest_q > 1 || mi == 0)) {
                        uint2* dst_d2 = (uint2*)(a.norm_cats_out + ((int64_t)mi * a.tokens + tok) * h);
#pragma unroll
                        for (int ch = 0; ch < 3; ++ch) {
                            int i4 = ch * 256 + tid;
                            if (i4 < h4) {
                                float4 dv = (a.n_dest_q == 1) ? d_acc[0][ch] : d_acc[mi][ch];
                                float dr = (a.n_dest_q == 1) ? rstd_d[0] : rstd_d[mi];
                                dst_d2[i4] = pack_f4_to_u2(dv, dr);
                            }
                        }
                    }
                } else {
                    uint2* dst_d2 = (uint2*)(a.norm_cats_out + ((int64_t)mi * a.tokens + tok) * (2 * h));
                    uint2* dst_m2 = dst_d2 + h4;
#pragma unroll
                    for (int ch = 0; ch < 3; ++ch) {
                        int i4 = ch * 256 + tid;
                        if (i4 < h4) {
                            if (do_dest) {
                                float4 dv = (a.n_dest_q == 1) ? d_acc[0][ch] : d_acc[mi][ch];
                                float dr = (a.n_dest_q == 1) ? rstd_d[0] : rstd_d[mi];
                                dst_d2[i4] = pack_f4_to_u2(dv, dr);
                            }
                            if (do_msg) {
                                dst_m2[i4] = pack_f4_to_u2(m_acc[mi][ch], rstd_m[mi]);
                            }
                        }
                    }
                }
            }
        }
        lf_pdl_launch();
        return;
    }
    lf_pdl_wait();
    lf_pdl_launch();
}

// Batched per-pass Loop Bank depth-attention + RMSNorm (`grid = [tokens, ceil(num_msgs / 3), 1], block = [256, 1, 1]`).
// Computes all 48 bank messages (`12` core layers * `4` slots `[attn_q, attn_k, attn_v, mlp]`) ONCE at the start
// of Pass 1 (`3` bank sources) and ONCE at the start of Pass 2 (`4` bank sources), instead of 48 separate times!
LF_KERNEL(ink2_loop_bank_msgs_pass, Ink2LoopBankPassArgs) {
    const int tok = (int)blockIdx.x;
    const int grp = (int)blockIdx.y;
    const int m0 = grp * 3;
    const int n_q = min(3, a.num_msgs - m0);
    const int m = a.num_bank_sources;
    const int h = a.hidden;

    if (tok >= a.tokens || n_q <= 0 || m < 1 || m > 4) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    if (blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
        __shared__ uint2 s_v2[4 * 576];
        __shared__ float s_wsq[8][4];
        __shared__ float s_wd[3][8][4];
        __shared__ float s_probs[3][4];
        __shared__ float s_red[32];

        const int h4 = h >> 2;
        const float* qbase = a.all_queries + (int64_t)m0 * h;
        const float4* qf0 = (const float4*)qbase;
        const float4* qf1 = (const float4*)(qbase + h);
        const float4* qf2 = (const float4*)(qbase + 2 * h);
        float4 q0_r[3], q1_r[3], q2_r[3];
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + tid;
            q0_r[ch] = (i4 < h4) ? __ldg(qf0 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q1_r[ch] = (n_q > 1 && i4 < h4) ? __ldg(qf1 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
            q2_r[ch] = (n_q > 2 && i4 < h4) ? __ldg(qf2 + i4) : make_float4(0.f, 0.f, 0.f, 0.f);
        }

        if (a.tokens > 0) {
            lf_pdl_wait();
        }
        for (int si = 0; si < m; ++si) {
            const uint2* sb2 = (const uint2*)((const bf16_t*)a.bank_sources[si] + (int64_t)tok * h);
            uint2* sv_row = s_v2 + si * 576;
            float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int i4 = ch * 256 + tid;
                if (i4 < h4) {
                    uint2 su = __ldg(sb2 + i4);
                    sv_row[i4] = su;
                    const bf16_t* vp = (const bf16_t*)&su;
                    float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                    sq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, sq))));
                    d0 = fmaf(q0_r[ch].x, v0, fmaf(q0_r[ch].y, v1, fmaf(q0_r[ch].z, v2, fmaf(q0_r[ch].w, v3, d0))));
                    if (n_q > 1) d1 = fmaf(q1_r[ch].x, v0, fmaf(q1_r[ch].y, v1, fmaf(q1_r[ch].z, v2, fmaf(q1_r[ch].w, v3, d1))));
                    if (n_q > 2) d2 = fmaf(q2_r[ch].x, v0, fmaf(q2_r[ch].y, v1, fmaf(q2_r[ch].z, v2, fmaf(q2_r[ch].w, v3, d2))));
                }
            }
            sq = lf_warp_sum(sq);
            d0 = lf_warp_sum(d0);
            if (n_q > 1) d1 = lf_warp_sum(d1);
            if (n_q > 2) d2 = lf_warp_sum(d2);
            if (lane == 0) {
                s_wsq[wid][si] = sq;
                s_wd[0][wid][si] = d0;
                if (n_q > 1) s_wd[1][wid][si] = d1;
                if (n_q > 2) s_wd[2][wid][si] = d2;
            }
        }
        __syncthreads();

        if (wid == 0) {
            float rstd = 1.f;
            float dot_q[3] = {0.f, 0.f, 0.f};
            if (lane < m) {
                float sq = 0.f;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    sq += s_wsq[w][lane];
                    dot_q[0] += s_wd[0][w][lane];
                    if (n_q > 1) dot_q[1] += s_wd[1][w][lane];
                    if (n_q > 2) dot_q[2] += s_wd[2][w][lane];
                }
                rstd = rsqrtf(sq / (float)h + a.ares_eps);
                dot_q[0] *= rstd;
                dot_q[1] *= rstd;
                dot_q[2] *= rstd;
            }
#pragma unroll
            for (int qi = 0; qi < 3; ++qi) {
                if (qi < n_q) {
                    float sc = (lane < m) ? dot_q[qi] : -FLT_MAX;
                    float mx = lf_warp_max(sc);
                    float ex = (lane < m) ? expf(sc - mx) : 0.f;
                    float denom = lf_warp_sum(ex);
                    if (lane < m) s_probs[qi][lane] = (ex / denom) * rstd;
                }
            }
        }
        __syncthreads();

        lf_pdl_launch();

        float4 m_acc[3][3];
        float sq_out[3] = {0.f, 0.f, 0.f};
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
            int i4 = ch * 256 + tid;
            float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a1 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 a2 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (i4 < h4) {
                for (int si = 0; si < m; ++si) {
                    uint2 su = s_v2[si * 576 + i4];
                    const bf16_t* vp = (const bf16_t*)&su;
                    float v0 = lf_bf(vp[0]), v1 = lf_bf(vp[1]), v2 = lf_bf(vp[2]), v3 = lf_bf(vp[3]);
                    float p0 = s_probs[0][si];
                    a0.x = fmaf(p0, v0, a0.x); a0.y = fmaf(p0, v1, a0.y);
                    a0.z = fmaf(p0, v2, a0.z); a0.w = fmaf(p0, v3, a0.w);
                    if (n_q > 1) {
                        float p1 = s_probs[1][si];
                        a1.x = fmaf(p1, v0, a1.x); a1.y = fmaf(p1, v1, a1.y);
                        a1.z = fmaf(p1, v2, a1.z); a1.w = fmaf(p1, v3, a1.w);
                    }
                    if (n_q > 2) {
                        float p2 = s_probs[2][si];
                        a2.x = fmaf(p2, v0, a2.x); a2.y = fmaf(p2, v1, a2.y);
                        a2.z = fmaf(p2, v2, a2.z); a2.w = fmaf(p2, v3, a2.w);
                    }
                }
                ((float4*)(a.msg_f32_out + ((int64_t)(m0 + 0) * a.tokens + tok) * h))[i4] = a0;
                sq_out[0] += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
                if (n_q > 1) {
                    ((float4*)(a.msg_f32_out + ((int64_t)(m0 + 1) * a.tokens + tok) * h))[i4] = a1;
                    sq_out[1] += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
                }
                if (n_q > 2) {
                    ((float4*)(a.msg_f32_out + ((int64_t)(m0 + 2) * a.tokens + tok) * h))[i4] = a2;
                    sq_out[2] += a2.x * a2.x + a2.y * a2.y + a2.z * a2.z + a2.w * a2.w;
                }
            }
            m_acc[0][ch] = a0;
            m_acc[1][ch] = a1;
            m_acc[2][ch] = a2;
        }
#pragma unroll
        for (int qi = 0; qi < 3; ++qi) {
            if (qi < n_q) {
                float rstd = rsqrtf(ink2_block_sum(sq_out[qi], s_red) / (float)h + a.ctrl_eps);
                uint2* dst2 = (uint2*)(a.msg_norm_out + ((int64_t)(m0 + qi) * a.tokens + tok) * h);
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    int i4 = ch * 256 + tid;
                    if (i4 < h4) {
                        float4 mv = m_acc[qi][ch];
                        uint2 u;
                        bf16_t* p = (bf16_t*)&u;
                        p[0] = lf_tobf(mv.x * rstd);
                        p[1] = lf_tobf(mv.y * rstd);
                        p[2] = lf_tobf(mv.z * rstd);
                        p[3] = lf_tobf(mv.w * rstd);
                        dst2[i4] = u;
                    }
                }
            }
        }
        return;
    }

    __shared__ float s_red_g[32];
    __shared__ float s_rstd_g[4];
    __shared__ float s_dots_g[3][4];
    __shared__ float s_probs_g[3][4];
    lf_pdl_wait();
    for (int si = 0; si < m; ++si) {
        const bf16_t* sb = (const bf16_t*)a.bank_sources[si] + (int64_t)tok * h;
        float sq = 0.f;
        for (int c = tid; c < h; c += (int)blockDim.x) {
            float v = lf_bf(sb[c]);
            sq += v * v;
        }
        sq = ink2_block_sum(sq, s_red_g);
        if (tid == 0) s_rstd_g[si] = rsqrtf(sq / (float)h + a.ares_eps);
        __syncthreads();
        float rstd = s_rstd_g[si];
        for (int qi = 0; qi < n_q; ++qi) {
            const float* qr = a.all_queries + (int64_t)(m0 + qi) * h;
            float d = 0.f;
            for (int c = tid; c < h; c += (int)blockDim.x) d += qr[c] * (lf_bf(sb[c]) * rstd);
            d = ink2_block_sum(d, s_red_g);
            if (tid == 0) s_dots_g[qi][si] = d;
            __syncthreads();
        }
    }
    if (tid == 0) {
        for (int qi = 0; qi < n_q; ++qi) {
            float mx = -FLT_MAX;
            for (int si = 0; si < m; ++si) mx = fmaxf(mx, s_dots_g[qi][si]);
            float sum = 0.f;
            for (int si = 0; si < m; ++si) {
                float e = expf(s_dots_g[qi][si] - mx);
                s_probs_g[qi][si] = e;
                sum += e;
            }
            for (int si = 0; si < m; ++si) s_probs_g[qi][si] = (s_probs_g[qi][si] / sum) * s_rstd_g[si];
        }
    }
    __syncthreads();
    for (int qi = 0; qi < n_q; ++qi) {
        float* fout = a.msg_f32_out + ((int64_t)(m0 + qi) * a.tokens + tok) * h;
        bf16_t* bout = a.msg_norm_out + ((int64_t)(m0 + qi) * a.tokens + tok) * h;
        float sq = 0.f;
        for (int c = tid; c < h; c += (int)blockDim.x) {
            float acc = 0.f;
            for (int si = 0; si < m; ++si) acc += s_probs_g[qi][si] * lf_bf(((const bf16_t*)a.bank_sources[si])[(int64_t)tok * h + c]);
            fout[c] = acc;
            sq += acc * acc;
        }
        float rstd = rsqrtf(ink2_block_sum(sq, s_red_g) / (float)h + a.ctrl_eps);
        for (int c = tid; c < h; c += (int)blockDim.x) bout[c] = lf_tobf(fout[c] * rstd);
    }
    lf_pdl_launch();
}

LF_DEV float ink2_dot8_e4m3_bf16(uint2 w8_e4m3, uint4 x8_bf16) {
    const uint16_t* wp = (const uint16_t*)&w8_e4m3;
    const bf16_t* xb = (const bf16_t*)&x8_bf16;
    float acc = 0.f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t h2 = lf_e4m3x2_to_f16x2_u32(wp[p]);
        const __half* hp = (const __half*)&h2;
        acc = fmaf(__half2float(hp[0]), lf_bf(xb[2 * p]), acc);
        acc = fmaf(__half2float(hp[1]), lf_bf(xb[2 * p + 1]), acc);
    }
    return acc;
}

// Portable 8-CTA DSMEM cluster fused FP8 MessageGate (`grid = [8, 1, n_mods], block = [256, 1, 1], cluster = [8, 1, 1]`):
// - Computes the ENTIRE `msg_norm` half of `down_w @ [dest_norm, msg_norm]` AND preloads `dw_dest` into registers
//   BEFORE `lf_pdl_wait()`, hiding >60% of controller runtime behind `ink2_attn_res_dual_norm_cat`!
// - Broadcasts `s_lat` & `s_rstd` via DSMEM and triggers `lf_pdl_launch()` before writing `norm_outs`!
LF_KERNEL(ink2_ctrl_cluster8_fp8, Ink2CtrlClusterFp8Args) {
    __shared__ float s_lat[8][64];
    __shared__ float s_mix[8][512];
    __shared__ float s_sq[8][16];
    __shared__ float s_rstd[8];
    __shared__ float s_red[32];

    const int mi = (int)blockIdx.z;
    const int T = a.tokens;
    const int h = a.hidden;
    const int r = a.rank;
    if (mi >= a.n_mods || T <= 0 || T > 8 || r != 64 || h <= 0 || h > 4096) {
        lf_pdl_wait();
        lf_pdl_launch();
        return;
    }

    const int crank = lf_cluster_rank();
    const int csize = lf_cluster_size();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    lf_cluster_sync();

    const int h2 = 2 * h;
    const int rows_per_cta = 64 / csize;
    const int ri = (wid < rows_per_cta) ? (crank * rows_per_cta + wid) : 64;
    float acc_t[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    if (ri < 64 && h == 2304) {
        const uint2* dw_d8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri * 4608);
        const uint2* dw_m8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri * 4608 + 2304);
        uint2 dw_d_reg[9];
        uint2 dw_m_reg[9];
#pragma unroll
        for (int u = 0; u < 9; ++u) {
            int idx8 = u * 32 + lane;
            dw_d_reg[u] = __ldg(dw_d8 + idx8);
            dw_m_reg[u] = __ldg(dw_m8 + idx8);
            if (a.msg_norm_stride == 2304) {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < T) {
                        const uint4* xm = (const uint4*)(a.msg_norms[mi] + (int64_t)t * 2304);
                        acc_t[t] += ink2_dot8_e4m3_bf16(dw_m_reg[u], __ldg(xm + idx8));
                    }
                }
            }
        }

        if (T > 0) {
            lf_pdl_wait();
        }

#pragma unroll
        for (int u = 0; u < 9; ++u) {
            int idx8 = u * 32 + lane;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < T) {
                    const uint4* xd = (const uint4*)(a.dest_norms[mi] + (int64_t)t * a.dest_norm_stride);
                    uint4 xdv;
#if LF_ARCH >= 800
                    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(xdv.x), "=r"(xdv.y), "=r"(xdv.z), "=r"(xdv.w) : "l"(xd + idx8));
#else
                    xdv = __ldg(xd + idx8);
#endif
                    acc_t[t] += ink2_dot8_e4m3_bf16(dw_d_reg[u], xdv);
                    if (a.msg_norm_stride != 2304) {
                        const uint4* xm = (const uint4*)(a.msg_norms[mi] + (int64_t)t * a.msg_norm_stride);
                        acc_t[t] += ink2_dot8_e4m3_bf16(dw_m_reg[u], __ldg(xm + idx8));
                    }
                }
            }
        }
    } else {
        lf_pdl_wait();
        if (ri < 64) {
            const uint8_t* dw_d = a.down_codes[mi] + (int64_t)ri * h2;
            const uint8_t* dw_m = dw_d + h;
            for (int c = lane; c < h; c += 32) {
                float wd = lf_e4m3_to_f32(__ldg(dw_d + c));
                float wm = lf_e4m3_to_f32(__ldg(dw_m + c));
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    if (t < T) {
                        float xd = lf_bf(__ldg(a.dest_norms[mi] + (int64_t)t * a.dest_norm_stride + c));
                        float xm = lf_bf(__ldg(a.msg_norms[mi] + (int64_t)t * a.msg_norm_stride + c));
                        acc_t[t] = fmaf(xd, wd, fmaf(xm, wm, acc_t[t]));
                    }
                }
            }
        }
    }

    if (ri < 64) {
        float d_sc = __ldg(a.down_scales[mi] + ri);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float v_lat = lf_rbf(lf_warp_sum(acc_t[t]) * d_sc);
                if (lane < csize) {
                    lf_dsmem_map(&s_lat[0][0], lane)[t * 64 + ri] = v_lat;
                }
            }
        }
    }
    lf_cluster_sync();

    const int cols_per_cta = (h + csize - 1) / csize;
    const int c_start = crank * cols_per_cta;
    const int c_end = min(h, c_start + cols_per_cta);
    const int hw = tid >> 4;
    const int sub = tid & 15;
    const uint8_t* gw_base = a.gf_codes[mi];
    const uint8_t* fw_base = gw_base + (int64_t)h * 64;
    const float* gs_base = a.gf_scales[mi];
    const float* fs_base = gs_base + h;
    float local_sq[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int c = c_start + hw; c < c_end; c += 16) {
        uint32_t gu = __ldg(((const uint32_t*)(gw_base + (int64_t)c * 64)) + sub);
        uint32_t fu = __ldg(((const uint32_t*)(fw_base + (int64_t)c * 64)) + sub);
        float gp0, gp1, gp2, gp3, fp0, fp1, fp2, fp3;
        {
            uint32_t gh0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(gu & 0xffffu));
            uint32_t gh1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(gu >> 16));
            uint32_t fh0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(fu & 0xffffu));
            uint32_t fh1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(fu >> 16));
            const __half* g0p = (const __half*)&gh0;
            const __half* g1p = (const __half*)&gh1;
            const __half* f0p = (const __half*)&fh0;
            const __half* f1p = (const __half*)&fh1;
            gp0 = __half2float(g0p[0]); gp1 = __half2float(g0p[1]);
            gp2 = __half2float(g1p[0]); gp3 = __half2float(g1p[1]);
            fp0 = __half2float(f0p[0]); fp1 = __half2float(f0p[1]);
            fp2 = __half2float(f1p[0]); fp3 = __half2float(f1p[1]);
        }
        float g_sc = (sub == 0) ? __ldg(gs_base + c) : 0.f;
        float f_sc = (sub == 0) ? __ldg(fs_base + c) : 0.f;

#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                float l0 = s_lat[t][sub * 4 + 0];
                float l1 = s_lat[t][sub * 4 + 1];
                float l2 = s_lat[t][sub * 4 + 2];
                float l3 = s_lat[t][sub * 4 + 3];
                float g_acc = fmaf(l3, gp3, fmaf(l2, gp2, fmaf(l1, gp1, l0 * gp0)));
                float f_acc = fmaf(l3, fp3, fmaf(l2, fp2, fmaf(l1, fp1, l0 * fp0)));
#pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
                }
                if (sub == 0) {
                    float d_val = ((const volatile float*)a.dests[mi])[(int64_t)t * h + c];
                    float m_val = __ldg(a.msgs[mi] + (int64_t)t * h + c);
                    float mix = (1.f - tanhf(f_acc * f_sc)) * d_val + tanhf(g_acc * g_sc) * m_val;
                    s_mix[t][c - c_start] = mix;
                    local_sq[t] = fmaf(mix, mix, local_sq[t]);
                }
            }
        }
    }

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t < T) {
            float csq = ink2_block_sum(local_sq[t], s_red);
            if (tid == 0) {
                lf_dsmem_map(&s_sq[0][0], 0)[t * 16 + crank] = csq;
            }
            __syncthreads();
        }
    }
    lf_cluster_sync();

    if (crank == 0 && wid == 0) {
        for (int t = 0; t < T; ++t) {
            float tot = (lane < csize) ? s_sq[t][lane] : 0.f;
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                tot += __shfl_xor_sync(0xffffffffu, tot, mask);
            }
            float rstd = rsqrtf(tot / (float)h + a.norm_eps);
            if (lane < csize) {
                lf_dsmem_map(&s_rstd[0], lane)[t] = rstd;
            }
        }
    }
    lf_cluster_sync();

    lf_pdl_launch();

    const bf16_t* nw = a.norm_ws[mi];
    const int span = c_end - c_start;
    for (int i = tid; i < span; i += 256) {
        int c = c_start + i;
        float wv = nw ? lf_bf(__ldg(nw + c)) : 1.f;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < T) {
                a.norm_outs[mi][(int64_t)t * h + c] = lf_tobf(s_mix[t][i] * s_rstd[t] * wv);
            }
        }
    }
    lf_cluster_sync();
}

// Non-cluster SM75-compatible single-launch FP8 MessageGate (`grid = [tokens, 1, n_mods], block = [256, 1, 1]`).
LF_KERNEL(ink2_ctrl_fused_fp8_nocluster, Ink2CtrlClusterFp8Args) {
    const int tok = (int)blockIdx.x;
    const int mi = (int)blockIdx.z;
    const int h = a.hidden;
    const int r = a.rank;
    lf_pdl_wait();
    if (tok >= a.tokens || mi >= a.n_mods || r <= 0 || r > 128 || h <= 0 || h > 4096) {
        lf_pdl_launch();
        return;
    }
    __shared__ float s_lat[128];
    __shared__ float s_mix[4096];
    __shared__ float s_red[32];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int h2 = 2 * h;
    const bf16_t* xd = a.dest_norms[mi] + (int64_t)tok * a.dest_norm_stride;
    const bf16_t* xm = a.msg_norms[mi] + (int64_t)tok * a.msg_norm_stride;

    for (int ri = wid; ri < r; ri += 8) {
        const uint8_t* dw_d = a.down_codes[mi] + (int64_t)ri * h2;
        const uint8_t* dw_m = dw_d + h;
        float acc = 0.f;
        for (int c = lane; c < h; c += 32) {
            acc = fmaf(lf_bf(xd[c]), lf_e4m3_to_f32(dw_d[c]), acc);
            acc = fmaf(lf_bf(xm[c]), lf_e4m3_to_f32(dw_m[c]), acc);
        }
        acc = lf_warp_sum(acc) * a.down_scales[mi][ri];
        if (lane == 0) s_lat[ri] = lf_rbf(acc);
    }
    __syncthreads();

    const int hw = tid >> 4;
    const int sub = tid & 15;
    const uint8_t* gw_base = a.gf_codes[mi];
    const uint8_t* fw_base = gw_base + (int64_t)h * r;
    const float* gs_base = a.gf_scales[mi];
    const float* fs_base = gs_base + h;
    float local_sq = 0.f;

    for (int c = hw; c < h; c += 16) {
        float g_acc = 0.f, f_acc = 0.f;
        for (int ri = sub; ri < r; ri += 16) {
            float lv = s_lat[ri];
            g_acc = fmaf(lv, lf_e4m3_to_f32(gw_base[(int64_t)c * r + ri]), g_acc);
            f_acc = fmaf(lv, lf_e4m3_to_f32(fw_base[(int64_t)c * r + ri]), f_acc);
        }
#pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
            f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
        }
        if (sub == 0) {
            float d_val = a.dests[mi][(int64_t)tok * h + c];
            float m_val = a.msgs[mi][(int64_t)tok * h + c];
            float mix = (1.f - tanhf(f_acc * fs_base[c])) * d_val + tanhf(g_acc * gs_base[c]) * m_val;
            s_mix[c] = mix;
            local_sq = fmaf(mix, mix, local_sq);
        }
    }
    float rstd = rsqrtf(ink2_block_sum(local_sq, s_red) / (float)h + a.norm_eps);
    lf_pdl_launch();
    const bf16_t* nw = a.norm_ws[mi];
    for (int c = tid; c < h; c += 256) {
        float wv = nw ? lf_bf(nw[c]) : 1.f;
        a.norm_outs[mi][(int64_t)tok * h + c] = lf_tobf(s_mix[c] * rstd * wv);
    }
}

// Paced side-stream L2 bulk prefetcher (`grid = [8, 1, 1], block = [32, 1, 1]`) for SM90+:
__device__ __forceinline__ void ink2_unpack_e4m3x4(uint32_t u, float& f0, float& f1, float& f2, float& f3) {
    uint32_t h0 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u & 0xffffu));
    uint32_t h1 = lf_e4m3x2_to_f16x2_u32((uint16_t)(u >> 16));
    const __half* p0 = (const __half*)&h0;
    const __half* p1 = (const __half*)&h1;
    f0 = __half2float(p0[0]);
    f1 = __half2float(p0[1]);
    f2 = __half2float(p1[0]);
    f3 = __half2float(p1[1]);
}

// Cluster-free parallel-token FP8 MessageGate down-projection (`grid = [tokens, ceil(rank/nwarps), n_mods], block = [128|256, 1, 1]`).
LF_KERNEL(ink2_ctrl_down_rows8_fp8, Ink2CtrlClusterFp8Args) {
    const int tok = (int)blockIdx.x;
    const int mi = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    const int T = a.tokens;
    const int h = a.hidden;
    const int r = a.rank;
    const int ri0 = (int)blockIdx.y * nwarps + wid;

    if (h == 2304 && r == 64 && gridDim.x == 1 && (int)gridDim.y * nwarps == 64 && T >= 1 && T <= 16) {
        // Preload FP8 down_codes (9 x uint2 per half = 36 regs/thread at h=2304) BEFORE
        // lf_pdl_wait(), saturating all SMs across (tok, row, mod) while reading half the
        // bytes of BF16 from L2.
        uint2 wd_reg[9];
        uint2 wm_reg[9];
        float d_sc = 0.f;
        if (mi < a.n_mods && ri0 < 64) {
            const uint2* wd8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608);
            const uint2* wm8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608 + 2304);
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                int idx = u * 32 + lane;
                wd_reg[u] = __ldg(wd8 + idx);
                wm_reg[u] = __ldg(wm8 + idx);
            }
            if (lane == 0) {
                d_sc = __ldg(a.down_scales[mi] + ri0);
            }
        }
        lf_pdl_wait();
        if (mi < a.n_mods && ri0 < 64) {
            for (int t = 0; t < T; ++t) {
                const uint4* xd8 = (const uint4*)(a.dest_norms[mi] + (int64_t)t * a.dest_norm_stride);
                const uint4* xm8 = (const uint4*)(a.msg_norms[mi] + (int64_t)t * a.msg_norm_stride);
                float part = 0.f;
#pragma unroll
                for (int u = 0; u < 9; ++u) {
                    int idx = u * 32 + lane;
                    uint4 xdu = xd8[idx];
                    uint4 xmu = xm8[idx];
                    float wd_f[8], wm_f[8];
                    ink2_unpack_e4m3x4(wd_reg[u].x, wd_f[0], wd_f[1], wd_f[2], wd_f[3]);
                    ink2_unpack_e4m3x4(wd_reg[u].y, wd_f[4], wd_f[5], wd_f[6], wd_f[7]);
                    ink2_unpack_e4m3x4(wm_reg[u].x, wm_f[0], wm_f[1], wm_f[2], wm_f[3]);
                    ink2_unpack_e4m3x4(wm_reg[u].y, wm_f[4], wm_f[5], wm_f[6], wm_f[7]);
                    const bf16_t* xdp = (const bf16_t*)&xdu;
                    const bf16_t* xmp = (const bf16_t*)&xmu;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        part = fmaf(lf_bf(xdp[j]), wd_f[j], part);
                        part = fmaf(lf_bf(xmp[j]), wm_f[j], part);
                    }
                }
                part = lf_warp_sum(part);
                if (lane == 0) {
                    a.scratch_hs[((int64_t)mi * T + t) * 64 + ri0] = lf_tobf(part * d_sc);
                }
            }
        }
        lf_pdl_launch();
        return;
    }

    if (h == 2304 && (int)gridDim.y * nwarps >= r) {
#if LF_ARCH >= 900
        uint2 wd_reg[9];
        uint2 wm_reg[9];
        float d_sc = 0.f;
        if (tok < T && mi < a.n_mods && ri0 < r) {
            const uint2* wd8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608);
            const uint2* wm8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608 + 2304);
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                int idx = u * 32 + lane;
                wd_reg[u] = __ldg(wd8 + idx);
                wm_reg[u] = __ldg(wm8 + idx);
            }
            if (lane == 0) {
                d_sc = __ldg(a.down_scales[mi] + ri0);
            }
        }
        if (T > 0) {
            lf_pdl_wait();
        }
        if (tok < T && mi < a.n_mods && ri0 < r) {
            const uint4* xd8 = (const uint4*)(a.dest_norms[mi] + (int64_t)tok * a.dest_norm_stride);
            const uint4* xm8 = (const uint4*)(a.msg_norms[mi] + (int64_t)tok * a.msg_norm_stride);
            float part = 0.f;
#pragma unroll
            for (int u = 0; u < 9; ++u) {
                int idx = u * 32 + lane;
                uint4 xdu = xd8[idx];
                uint4 xmu = xm8[idx];
                float wd_f[8], wm_f[8];
                ink2_unpack_e4m3x4(wd_reg[u].x, wd_f[0], wd_f[1], wd_f[2], wd_f[3]);
                ink2_unpack_e4m3x4(wd_reg[u].y, wd_f[4], wd_f[5], wd_f[6], wd_f[7]);
                ink2_unpack_e4m3x4(wm_reg[u].x, wm_f[0], wm_f[1], wm_f[2], wm_f[3]);
                ink2_unpack_e4m3x4(wm_reg[u].y, wm_f[4], wm_f[5], wm_f[6], wm_f[7]);
                const bf16_t* xdp = (const bf16_t*)&xdu;
                const bf16_t* xmp = (const bf16_t*)&xmu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    part = fmaf(lf_bf(xdp[j]), wd_f[j], part);
                    part = fmaf(lf_bf(xmp[j]), wm_f[j], part);
                }
            }
            part = lf_warp_sum(part);
            if (lane == 0) {
                a.scratch_hs[((int64_t)mi * T + tok) * r + ri0] = lf_tobf(part * d_sc);
            }
        }
#else
        if (tok < T && mi < a.n_mods && ri0 < r) {
            const uint2* wd8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608);
            const uint2* wm8 = (const uint2*)(a.down_codes[mi] + (int64_t)ri0 * 4608 + 2304);
            const uint4* xd8 = (const uint4*)(a.dest_norms[mi] + (int64_t)tok * a.dest_norm_stride);
            const uint4* xm8 = (const uint4*)(a.msg_norms[mi] + (int64_t)tok * a.msg_norm_stride);
            const float d_sc = (lane == 0) ? __ldg(a.down_scales[mi] + ri0) : 0.f;
            float part = 0.f;
#pragma unroll 3
            for (int u = 0; u < 9; ++u) {
                int idx = u * 32 + lane;
                uint2 wdu = __ldg(wd8 + idx);
                uint2 wmu = __ldg(wm8 + idx);
                uint4 xdu = __ldg(xd8 + idx);
                uint4 xmu = __ldg(xm8 + idx);
                float wd_f[8], wm_f[8];
                ink2_unpack_e4m3x4(wdu.x, wd_f[0], wd_f[1], wd_f[2], wd_f[3]);
                ink2_unpack_e4m3x4(wdu.y, wd_f[4], wd_f[5], wd_f[6], wd_f[7]);
                ink2_unpack_e4m3x4(wmu.x, wm_f[0], wm_f[1], wm_f[2], wm_f[3]);
                ink2_unpack_e4m3x4(wmu.y, wm_f[4], wm_f[5], wm_f[6], wm_f[7]);
                const bf16_t* xdp = (const bf16_t*)&xdu;
                const bf16_t* xmp = (const bf16_t*)&xmu;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    part = fmaf(lf_bf(xdp[j]), wd_f[j], part);
                    part = fmaf(lf_bf(xmp[j]), wm_f[j], part);
                }
            }
            part = lf_warp_sum(part);
            if (lane == 0) {
                a.scratch_hs[((int64_t)mi * T + tok) * r + ri0] = lf_tobf(part * d_sc);
            }
        }
#endif
        lf_pdl_launch();
        return;
    }

    if (T > 0) {
        lf_pdl_wait();
    }
    if (tok < T && mi < a.n_mods) {
        const int h2 = 2 * h;
        const bf16_t* xd = a.dest_norms[mi] + (int64_t)tok * a.dest_norm_stride;
        const bf16_t* xm = a.msg_norms[mi] + (int64_t)tok * a.msg_norm_stride;
        for (int ri = ri0; ri < r; ri += (int)gridDim.y * nwarps) {
            const uint8_t* dw_d = a.down_codes[mi] + (int64_t)ri * h2;
            const uint8_t* dw_m = dw_d + h;
            float part = 0.f;
            for (int c = lane; c < h; c += 32) {
                part = fmaf(lf_bf(xd[c]), lf_e4m3_to_f32(dw_d[c]), part);
                part = fmaf(lf_bf(xm[c]), lf_e4m3_to_f32(dw_m[c]), part);
            }
            part = lf_warp_sum(part);
            if (lane == 0) {
                a.scratch_hs[((int64_t)mi * T + tok) * r + ri] = lf_tobf(part * a.down_scales[mi][ri]);
            }
        }
    }
    lf_pdl_launch();
}

// Cluster-free parallel-token FP8 MessageGate up-projection + gate + last-CTA RMSNorm
// (`grid = [tokens, ceil(h/16), n_mods], block = [256, 1, 1]`).
// Preloads FP8 `gain` & `forget` (`2 x uint32_t` = 4 regs!) BEFORE `lf_pdl_wait()`,
// with zero static smem bloat (`< 1 KiB` smem) and parallel per-token last-CTA RMSNorm!
extern "C" __global__ __launch_bounds__(256, 4) void ink2_ctrl_up_rows8_fp8(const __grid_constant__ Ink2CtrlClusterFp8Args a) {
    const int tok = (int)blockIdx.x;
    const int mi = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int hw = tid >> 4;
    const int sub = tid & 15;
    const int T = a.tokens;
    const int h = a.hidden;
    const int r = a.rank;
    const int c_pre = (int)blockIdx.y * 16 + hw;
    const int slot_i = mi * T + tok;
    const bool weight_once_36 = (h == 2304) && (r == 64) && (gridDim.x == 1) && (gridDim.y == 36)
        && (T >= 1) && (T <= 16) && (a.n_mods * T <= 64) && (a.ctrs != nullptr);

    if (weight_once_36) {
        uint32_t gu_w[4], fu_w[4];
        float g_sc_w[4], f_sc_w[4];
        if (mi < a.n_mods) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int ck = (int)blockIdx.y * 64 + k * 16 + hw;
                gu_w[k] = __ldg(((const uint32_t*)(a.gf_codes[mi] + (int64_t)ck * 64)) + sub);
                fu_w[k] = __ldg(((const uint32_t*)(a.gf_codes[mi] + (int64_t)(2304 + ck) * 64)) + sub);
                if (sub == 0) {
                    g_sc_w[k] = __ldg(a.gf_scales[mi] + ck);
                    f_sc_w[k] = __ldg(a.gf_scales[mi] + 2304 + ck);
                } else {
                    g_sc_w[k] = 0.f;
                    f_sc_w[k] = 0.f;
                }
            }
        }
        lf_pdl_wait();
        if (mi >= a.n_mods) {
            lf_pdl_launch();
            return;
        }

        __shared__ float s_lat16[16][64];
        __shared__ float s_red36[32];
        __shared__ int s_last36;

        const bf16_t* h_base = a.scratch_hs + (int64_t)(mi * T) * 64;
        const int tot_lat = T * 64;
        for (int idx = tid; idx < tot_lat; idx += 256) {
            s_lat16[idx >> 6][idx & 63] = lf_bf(h_base[idx]);
        }
        __syncthreads();

        float gp[4][4], fp[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            ink2_unpack_e4m3x4(gu_w[k], gp[k][0], gp[k][1], gp[k][2], gp[k][3]);
            ink2_unpack_e4m3x4(fu_w[k], fp[k][0], fp[k][1], fp[k][2], fp[k][3]);
        }

        float* part_sq = (float*)(a.ctrs + 64);
        for (int t = 0; t < T; ++t) {
            const int s_i = mi * T + t;
            float* out_row = a.ctrl_outs + (int64_t)s_i * 2304;
            float l0 = s_lat16[t][sub * 4 + 0];
            float l1 = s_lat16[t][sub * 4 + 1];
            float l2 = s_lat16[t][sub * 4 + 2];
            float l3 = s_lat16[t][sub * 4 + 3];
            float local_sq = 0.f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int ck = (int)blockIdx.y * 64 + k * 16 + hw;
                float g_acc = fmaf(l3, gp[k][3], fmaf(l2, gp[k][2], fmaf(l1, gp[k][1], l0 * gp[k][0])));
                float f_acc = fmaf(l3, fp[k][3], fmaf(l2, fp[k][2], fmaf(l1, fp[k][1], l0 * fp[k][0])));
#pragma unroll
                for (int mask = 8; mask > 0; mask >>= 1) {
                    g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                    f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
                }
                if (sub == 0) {
                    float d_val = a.dests[mi][(int64_t)t * 2304 + ck];
                    float m_val = a.msgs[mi][(int64_t)t * 2304 + ck];
                    float mix = (1.f - tanhf(f_acc * f_sc_w[k])) * d_val + tanhf(g_acc * g_sc_w[k]) * m_val;
                    out_row[ck] = mix;
                    local_sq = fmaf(mix, mix, local_sq);
                }
            }
            float cta_sq = ink2_block_sum(local_sq, s_red36);
            if (tid == 0) {
                part_sq[s_i * 64 + (int)blockIdx.y] = cta_sq;
            }
            __syncthreads();
        }

        if (tid == 0) {
            __threadfence();
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(a.ctrs + mi) : "memory");
#else
            prev = atomicAdd(a.ctrs + mi, 1u);
#endif
            if (prev + 1u == 36u) {
                atomicExch(a.ctrs + mi, 0u);
                s_last36 = 1;
            } else {
                s_last36 = 0;
            }
        }
        __syncthreads();
        if (s_last36) {
            __threadfence();
            const bf16_t* nw = a.norm_ws[mi];
            for (int t = 0; t < T; ++t) {
                const int s_i = mi * T + t;
                const volatile float* psq_v = (const volatile float*)(part_sq + s_i * 64);
                float p_val = (tid < 36) ? psq_v[tid] : 0.f;
                float tot_sq = ink2_block_sum(p_val, s_red36);
                float rstd = rsqrtf(tot_sq * (1.f / 2304.f) + a.norm_eps);
                __syncthreads();
                const float* out_row = a.ctrl_outs + (int64_t)s_i * 2304;
                bf16_t* dst = a.norm_outs[mi] + (int64_t)t * 2304;
                for (int i4 = tid; i4 < 576; i4 += 256) {
                    float4 ov;
#if LF_ARCH >= 800
                    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                                 : "=f"(ov.x), "=f"(ov.y), "=f"(ov.z), "=f"(ov.w)
                                 : "l"(((const float4*)out_row) + i4));
#else
                    const volatile float* op = (const volatile float*)(out_row + i4 * 4);
                    ov = make_float4(op[0], op[1], op[2], op[3]);
#endif
                    uint2 out_u;
                    bf16_t* dp = (bf16_t*)&out_u;
                    if (nw) {
                        uint2 wu = __ldg(((const uint2*)nw) + i4);
                        const bf16_t* wp = (const bf16_t*)&wu;
                        dp[0] = lf_tobf(ov.x * rstd * lf_bf(wp[0]));
                        dp[1] = lf_tobf(ov.y * rstd * lf_bf(wp[1]));
                        dp[2] = lf_tobf(ov.z * rstd * lf_bf(wp[2]));
                        dp[3] = lf_tobf(ov.w * rstd * lf_bf(wp[3]));
                    } else {
                        dp[0] = lf_tobf(ov.x * rstd);
                        dp[1] = lf_tobf(ov.y * rstd);
                        dp[2] = lf_tobf(ov.z * rstd);
                        dp[3] = lf_tobf(ov.w * rstd);
                    }
                    ((uint2*)dst)[i4] = out_u;
                }
            }
            __threadfence();
            lf_pdl_launch();
            return;
        }
        return;
    }

    const bool fast64_g9 = (h == 2304) && (r == 64) && (gridDim.y == 9) && (blockDim.x == 256)
        && (T >= 1) && (a.n_mods * T <= 256) && (a.ctrs != nullptr);
    const bool fast64 = (r == 64) && (T >= 1) && (a.n_mods * T <= 256) && ((int)gridDim.y * 16 >= h) && (a.ctrs != nullptr);

    uint32_t gu_pre = 0u;
    uint32_t fu_pre = 0u;
    float g_sc = 0.f;
    float f_sc = 0.f;
    if (fast64 && tok < T && mi < a.n_mods && c_pre < h) {
        gu_pre = __ldg(((const uint32_t*)(a.gf_codes[mi] + (int64_t)c_pre * 64)) + sub);
        fu_pre = __ldg(((const uint32_t*)(a.gf_codes[mi] + (int64_t)(h + c_pre) * 64)) + sub);
        if (sub == 0) {
            g_sc = __ldg(a.gf_scales[mi] + c_pre);
            f_sc = __ldg(a.gf_scales[mi] + h + c_pre);
        }
    }

    if (T > 0) {
        lf_pdl_wait();
    }
    if (tok >= T || mi >= a.n_mods) {
        lf_pdl_launch();
        return;
    }

    __shared__ float s_lat[128];
    __shared__ float s_red[32];
    __shared__ float s_e4m3_lut[256];
    __shared__ int s_is_last;

    const bool use_ctrl_lut = fast64_g9 && ((a._pad & 1) != 0);
    if (use_ctrl_lut) {
        uint32_t h0 = lf_e4m3x2_to_f16x2_u32((uint16_t)tid);
        const __half* p0 = (const __half*)&h0;
        s_e4m3_lut[tid] = __half2float(p0[0]);
    }
    const bf16_t* h_in = a.scratch_hs + (int64_t)slot_i * r;
    for (int ri = tid; ri < r; ri += 256) {
        s_lat[ri] = lf_bf(h_in[ri]);
    }
    __syncthreads();

    float* out_row = a.ctrl_outs + (int64_t)slot_i * h;
    if (fast64_g9) {
        const float l0 = s_lat[sub * 4 + 0];
        const float l1 = s_lat[sub * 4 + 1];
        const float l2 = s_lat[sub * 4 + 2];
        const float l3 = s_lat[sub * 4 + 3];

        const int old_by = (int)blockIdx.y * 16 + hw;
        const int c_base = old_by * 16;
        const uint8_t* gw_ptr = a.gf_codes[mi] + (int64_t)c_base * 64;
        const uint8_t* fw_ptr = a.gf_codes[mi] + (int64_t)(2304 + c_base) * 64;

        float my_g = 0.f;
        float my_f = 0.f;
#pragma unroll 4
        for (int k = 0; k < 16; ++k) {
            uint32_t gu = __ldg(((const uint32_t*)(gw_ptr + k * 64)) + sub);
            uint32_t fu = __ldg(((const uint32_t*)(fw_ptr + k * 64)) + sub);
            float gp0, gp1, gp2, gp3, fp0, fp1, fp2, fp3;
            if (use_ctrl_lut) {
                gp0 = s_e4m3_lut[gu & 0xffu];
                gp1 = s_e4m3_lut[(gu >> 8) & 0xffu];
                gp2 = s_e4m3_lut[(gu >> 16) & 0xffu];
                gp3 = s_e4m3_lut[gu >> 24];
                fp0 = s_e4m3_lut[fu & 0xffu];
                fp1 = s_e4m3_lut[(fu >> 8) & 0xffu];
                fp2 = s_e4m3_lut[(fu >> 16) & 0xffu];
                fp3 = s_e4m3_lut[fu >> 24];
            } else {
                ink2_unpack_e4m3x4(gu, gp0, gp1, gp2, gp3);
                ink2_unpack_e4m3x4(fu, fp0, fp1, fp2, fp3);
            }
            float g_acc = fmaf(l3, gp3, fmaf(l2, gp2, fmaf(l1, gp1, l0 * gp0)));
            float f_acc = fmaf(l3, fp3, fmaf(l2, fp2, fmaf(l1, fp1, l0 * fp0)));
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
            }
            if (sub == k) {
                my_g = g_acc;
                my_f = f_acc;
            }
        }

        const int c = c_base + sub;
        const float g_sc9 = __ldg(a.gf_scales[mi] + c);
        const float f_sc9 = __ldg(a.gf_scales[mi] + 2304 + c);
        const float d_val = a.dests[mi][(int64_t)tok * 2304 + c];
        const float m_val = a.msgs[mi][(int64_t)tok * 2304 + c];
        const float mix = (1.f - tanhf(my_f * f_sc9)) * d_val + tanhf(my_g * g_sc9) * m_val;
        out_row[c] = mix;

        // Sum the 16 channel squares owned by this sub-group (shuffle order 1,8,4,2). This is a
        // different FP32 association order from the old per-block `ink2_block_sum` tree, so rstd
        // can differ by ~1 ulp before BF16 rounding on write.
        float sq = mix * mix;
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);

        float* part_sq = (float*)(a.ctrs + 256);
        if (sub == 0) {
            part_sq[slot_i * 256 + old_by] = sq;
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence();
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(a.ctrs + slot_i) : "memory");
#else
            prev = atomicAdd(a.ctrs + slot_i, 1u);
#endif
            if (prev + 1u == 9u) {
                atomicExch(a.ctrs + slot_i, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            const volatile float* psq_v = (const volatile float*)(part_sq + slot_i * 256);
            float p_val = (tid < 144) ? psq_v[tid] : 0.f;
            float tot_sq = ink2_block_sum(p_val, s_red);
            float rstd = rsqrtf(tot_sq / (float)h + a.norm_eps);
            lf_pdl_launch();
            const bf16_t* nw = a.norm_ws[mi];
            bf16_t* dst = a.norm_outs[mi] + (int64_t)tok * h;
            for (int i4 = tid; i4 < 576; i4 += 256) {
                float4 ov;
#if LF_ARCH >= 800
                asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                             : "=f"(ov.x), "=f"(ov.y), "=f"(ov.z), "=f"(ov.w)
                             : "l"(((const float4*)out_row) + i4));
#else
                const volatile float* op = (const volatile float*)(out_row + i4 * 4);
                ov = make_float4(op[0], op[1], op[2], op[3]);
#endif
                uint2 out_u;
                bf16_t* dp = (bf16_t*)&out_u;
                if (nw) {
                    uint2 wu = __ldg(((const uint2*)nw) + i4);
                    const bf16_t* wp = (const bf16_t*)&wu;
                    dp[0] = lf_tobf(ov.x * rstd * lf_bf(wp[0]));
                    dp[1] = lf_tobf(ov.y * rstd * lf_bf(wp[1]));
                    dp[2] = lf_tobf(ov.z * rstd * lf_bf(wp[2]));
                    dp[3] = lf_tobf(ov.w * rstd * lf_bf(wp[3]));
                } else {
                    dp[0] = lf_tobf(ov.x * rstd);
                    dp[1] = lf_tobf(ov.y * rstd);
                    dp[2] = lf_tobf(ov.z * rstd);
                    dp[3] = lf_tobf(ov.w * rstd);
                }
                ((uint2*)dst)[i4] = out_u;
            }
            return;
        }
        lf_pdl_launch();
        return;
    }

    if (fast64) {
        float local_sq = 0.f;
        if (c_pre < h) {
            float gp0, gp1, gp2, gp3, fp0, fp1, fp2, fp3;
            ink2_unpack_e4m3x4(gu_pre, gp0, gp1, gp2, gp3);
            ink2_unpack_e4m3x4(fu_pre, fp0, fp1, fp2, fp3);
            float l0 = s_lat[sub * 4 + 0];
            float l1 = s_lat[sub * 4 + 1];
            float l2 = s_lat[sub * 4 + 2];
            float l3 = s_lat[sub * 4 + 3];
            float g_acc = fmaf(l3, gp3, fmaf(l2, gp2, fmaf(l1, gp1, l0 * gp0)));
            float f_acc = fmaf(l3, fp3, fmaf(l2, fp2, fmaf(l1, fp1, l0 * fp0)));
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
            }
            if (sub == 0) {
                float d_val = a.dests[mi][(int64_t)tok * h + c_pre];
                float m_val = a.msgs[mi][(int64_t)tok * h + c_pre];
                float mix = (1.f - tanhf(f_acc * f_sc)) * d_val + tanhf(g_acc * g_sc) * m_val;
                out_row[c_pre] = mix;
                local_sq = mix * mix;
            }
        }

        const int num_by = (int)gridDim.y;
        float* part_sq = (float*)(a.ctrs + 256);
        float cta_sq = ink2_block_sum(local_sq, s_red);
        if (tid == 0) {
            part_sq[slot_i * 256 + (int)blockIdx.y] = cta_sq;
            __threadfence();
            uint32_t prev;
#if LF_ARCH >= 700
            asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;\n" : "=r"(prev) : "l"(a.ctrs + slot_i) : "memory");
#else
            prev = atomicAdd(a.ctrs + slot_i, 1u);
#endif
            if (prev + 1u == (uint32_t)num_by) {
                atomicExch(a.ctrs + slot_i, 0u);
                s_is_last = 1;
            } else {
                s_is_last = 0;
            }
        }
        __syncthreads();
        if (s_is_last) {
            __threadfence();
            const volatile float* psq_v = (const volatile float*)(part_sq + slot_i * 256);
            float p_val = (tid < num_by) ? psq_v[tid] : 0.f;
            float tot_sq = ink2_block_sum(p_val, s_red);
            float rstd = rsqrtf(tot_sq / (float)h + a.norm_eps);
            lf_pdl_launch();
            const bf16_t* nw = a.norm_ws[mi];
            bf16_t* dst = a.norm_outs[mi] + (int64_t)tok * h;
            if ((h & 3) == 0) {
                const int h4 = h >> 2;
                for (int i4 = tid; i4 < h4; i4 += 256) {
                    float4 ov;
#if LF_ARCH >= 800
                    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                                 : "=f"(ov.x), "=f"(ov.y), "=f"(ov.z), "=f"(ov.w)
                                 : "l"(((const float4*)out_row) + i4));
#else
                    const volatile float* op = (const volatile float*)(out_row + i4 * 4);
                    ov = make_float4(op[0], op[1], op[2], op[3]);
#endif
                    uint2 out_u;
                    bf16_t* dp = (bf16_t*)&out_u;
                    if (nw) {
                        uint2 wu = __ldg(((const uint2*)nw) + i4);
                        const bf16_t* wp = (const bf16_t*)&wu;
                        dp[0] = lf_tobf(ov.x * rstd * lf_bf(wp[0]));
                        dp[1] = lf_tobf(ov.y * rstd * lf_bf(wp[1]));
                        dp[2] = lf_tobf(ov.z * rstd * lf_bf(wp[2]));
                        dp[3] = lf_tobf(ov.w * rstd * lf_bf(wp[3]));
                    } else {
                        dp[0] = lf_tobf(ov.x * rstd);
                        dp[1] = lf_tobf(ov.y * rstd);
                        dp[2] = lf_tobf(ov.z * rstd);
                        dp[3] = lf_tobf(ov.w * rstd);
                    }
                    ((uint2*)dst)[i4] = out_u;
                }
            } else {
                const volatile float* out_v = (const volatile float*)out_row;
                for (int c = tid; c < h; c += 256) {
                    float y = out_v[c] * rstd;
                    if (nw) y *= lf_bf(__ldg(nw + c));
                    dst[c] = lf_tobf(y);
                }
            }
            return;
        }
        lf_pdl_launch();
        return;
    }

    // Generic fallback for toy dimensions (`r != 64` or `gridDim.y == 1` single-CTA per `(tok, mod)`)
    if (blockIdx.y == 0 && r > 0 && r <= 128 && h > 0 && h <= 4096) {
        const uint8_t* gw_base = a.gf_codes[mi];
        const uint8_t* fw_base = gw_base + (int64_t)h * r;
        const float* gs_base = a.gf_scales[mi];
        const float* fs_base = gs_base + h;
        const bf16_t* nw = a.norm_ws[mi];
        float local_sq = 0.f;
        for (int c = hw; c < h; c += 16) {
            float g_acc = 0.f, f_acc = 0.f;
            for (int ri = sub; ri < r; ri += 16) {
                float lv = s_lat[ri];
                g_acc = fmaf(lv, lf_e4m3_to_f32(gw_base[(int64_t)c * r + ri]), g_acc);
                f_acc = fmaf(lv, lf_e4m3_to_f32(fw_base[(int64_t)c * r + ri]), f_acc);
            }
#pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                g_acc += __shfl_xor_sync(0xffffffffu, g_acc, mask);
                f_acc += __shfl_xor_sync(0xffffffffu, f_acc, mask);
            }
            if (sub == 0) {
                float mix = (1.f - tanhf(f_acc * fs_base[c])) * a.dests[mi][(int64_t)tok * h + c]
                          + tanhf(g_acc * gs_base[c]) * a.msgs[mi][(int64_t)tok * h + c];
                out_row[c] = mix;
                local_sq = fmaf(mix, mix, local_sq);
            }
        }
        __syncthreads();
        float rstd = rsqrtf(ink2_block_sum(local_sq, s_red) / (float)h + a.norm_eps);
        lf_pdl_launch();
        for (int c = tid; c < h; c += 256) {
            float wv = nw ? lf_bf(nw[c]) : 1.f;
            a.norm_outs[mi][(int64_t)tok * h + c] = lf_tobf(out_row[c] * rstd * wv);
        }
        return;
    }
    lf_pdl_launch();
}

// Paced side-stream L2 bulk prefetcher (`grid = [8, 1, 1], block = [32, 1, 1]` on SM90+;
// warp-coalesced 128B-cacheline `grid = [24, 1, 1], block = [128, 1, 1]` on SM80/SM86):
LF_KERNEL(ink2_l2_prefetch_paced, Ink2PrefetchL2Args) {
#if LF_ARCH >= 900
    const uint32_t stride = (uint32_t)(gridDim.x * blockDim.x) * 4096u;
    const uint32_t base_off = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x) * 4096u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = (const uint8_t*)a.ptrs[i];
        const uint32_t sz = a.sizes[i];
        if (p != nullptr && sz > 0u) {
            const uintptr_t addr = (uintptr_t)p;
            const uintptr_t aligned = addr & ~(uintptr_t)127u;
            const uint32_t total = sz + (uint32_t)(addr - aligned);
            for (uint32_t off = base_off; off < total; off += stride) {
                uint32_t chunk = min(4096u, total - off) & ~127u;
                if (chunk > 0u) {
                    ink2_prefetch_l2_bulk((const uint8_t*)aligned + off, chunk);
                }
            }
        }
    }
#elif LF_ARCH >= 800
    const uint32_t stride = (uint32_t)(gridDim.x * blockDim.x) * 128u;
    const uint32_t base_off = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x) * 128u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t* p = (const uint8_t*)a.ptrs[i];
        const uint32_t sz = a.sizes[i];
        if (p != nullptr && sz > 0u) {
            const uintptr_t addr = (uintptr_t)p;
            const uintptr_t aligned = addr & ~(uintptr_t)127u;
            const uint32_t total = sz + (uint32_t)(addr - aligned);
            for (uint32_t off = base_off; off < total; off += stride) {
                asm volatile("prefetch.global.L2 [%0];" :: "l"((const uint8_t*)aligned + off));
            }
        }
    }
#else
    (void)a;
#endif
}

// Multi-slot pointer-table binder (`grid = [num_visits, 1, 1], block = [64, 1, 1]`):
// `a.x`     = `uint64_t* visit_ptrs_out [num_visits, 6, 64]`
// `a.y`     = `const uint64_t* base_and_stride [num_visits, 6, 2]` (`(slot0_ptr, slot_byte_stride)`)
// `a.z`     = `const int32_t* slot_ids [rows]`
// `a.rows`  = active/bucketed batch rows (`<= 64`)
// `a.width` = `total_slots` (including trailing dummy sink slot `total_slots - 1`)
LF_KERNEL(ink2_mslot_bind_step, Ink2VisElemArgs) {
    const int visit = (int)blockIdx.x;
    const int b = (int)threadIdx.x;
    lf_pdl_wait();
    if (b < a.rows) {
        const int32_t* slot_ids = (const int32_t*)a.z;
        int sid = slot_ids[b];
        if (sid < 0 || sid >= a.width) {
            sid = a.width - 1;
        }
        const uint64_t* bs = ((const uint64_t*)a.y) + (int64_t)visit * 12;
        uint64_t* dst = ((uint64_t*)a.x) + (int64_t)visit * (6 * 64) + b;
#pragma unroll
        for (int k = 0; k < 6; ++k) {
            dst[k * 64] = bs[k * 2 + 0] + (uint64_t)sid * bs[k * 2 + 1];
        }
    }
    lf_pdl_launch();
}

// Gather `rows` specific BF16 rows (`seg_bounds[r * 2 + 1] - 1`) from `a.y` (`[total_toks, width]`) into `a.out` (`[rows, width]`),
// `grid = [rows, ceil(width / 256), 1], block = [256, 1, 1]`.
LF_KERNEL(ink2_gather_rows_bf16, Ink2VisElemArgs) {
    const int r = (int)blockIdx.x;
    const int c = (int)blockIdx.y * (int)blockDim.x + (int)threadIdx.x;
    lf_pdl_wait();
    if (r < a.rows && c < a.width) {
        const int32_t* seg_bounds = (const int32_t*)a.z;
        int src_row = seg_bounds[r * 2 + 1] - 1;
        a.out[(int64_t)r * a.width + c] = a.y[(int64_t)src_row * a.width + c];
    }
    lf_pdl_launch();
}
