// Inkling 2 embeddings, RMSNorm, Q/K/Rel L2 clipping, AttnRes, MessageControllers, and softcap.
#include "inkling2_common.cuh"

LF_KERNEL(ink2_embed_lookup, Ink2EmbedArgs) {
    int row = blockIdx.x;
    if (row >= a.num_tokens) return;
    __shared__ float s_red[32];
    int tok = a.tokens[row];
    const bf16_t* src = a.embed_w + (int64_t)tok * a.hidden;
    bf16_t* dst = a.out + (int64_t)row * a.hidden;

    if (!a.norm_w) {
        for (int c = threadIdx.x; c < a.hidden; c += blockDim.x) {
            dst[c] = src[c];
        }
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
}

LF_KERNEL(ink2_rms_norm_bf16, Ink2RmsNormArgs) {
    int row = blockIdx.x;
    if (row >= a.rows) return;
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
}

LF_KERNEL(ink2_qk_l2_clip, Ink2QkClipArgs) {
    int idx = blockIdx.x;
    int total = a.tokens * a.n_heads;
    if (idx >= total) return;
    int tok = idx / a.n_heads;
    int head = idx % a.n_heads;
    __shared__ float s_red[32];

    const bf16_t* src = a.x + (int64_t)idx * a.dim;
    bf16_t* dst = a.out + (int64_t)idx * a.dim;

    float sq = 0.f;
    for (int d = threadIdx.x; d < a.dim; d += blockDim.x) {
        float v = lf_bf(src[d]);
        sq += v * v;
    }
    sq = ink2_block_sum(sq, s_red);
    float norm = sq > 0.f ? sqrtf(sq) : 0.f;
    float tau = 1.f;
    if (a.log_floor > 0) {
        int base_pos = a.pos_ptr ? a.pos_ptr[0] : a.start_pos;
        float ratio = fmaxf((float)(base_pos + tok + 1) / (float)a.log_floor, 1.f);
        tau = 1.f + a.log_alpha * logf(ratio);
    }
    float factor = fminf(1.f, a.threshold / (norm + a.eps)) * tau;
    const bf16_t* sc = a.scale ? (a.scale + (int64_t)head * a.dim) : nullptr;
    for (int d = threadIdx.x; d < a.dim; d += blockDim.x) {
        float y = lf_bf(src[d]) * factor;
        if (sc) y *= lf_bf(sc[d]);
        dst[d] = lf_tobf(y);
    }
}

LF_KERNEL(ink2_attn_res_fwd, Ink2AttnResArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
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
        for (int si = 0; si < m; ++si) {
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
        return;
    }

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
    if (tok >= a.tokens) return;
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
}

// Per-row greedy argmax (`grid = [tokens, 1, 1], block = [256..1024, 1, 1]`).
// Reads `const float* a.raw_logits [tokens, vocab_size]` over `[0..unpadded_vocab)` and writes `int32_t* a.out_logits [tokens]`.
LF_KERNEL(ink2_argmax_rows, Ink2SoftcapLogitsArgs) {
    int row = blockIdx.x;
    if (row >= a.tokens) return;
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
}

LF_KERNEL(ink2_residual_add_bf16, Ink2ResidualAddArgs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.n_elems) return;
    if (!a.attn_out && !a.mlp_out) {
        a.partial_out[i] = a.partial_in ? a.partial_in[i] : (bf16_t)0;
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
}

LF_KERNEL(ink2_softcap_logits, Ink2SoftcapLogitsArgs) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)a.tokens * a.vocab_size;
    if (idx >= total) return;
    int v = (int)(idx % a.vocab_size);
    if (v >= a.unpadded_vocab) {
        a.out_logits[idx] = -INFINITY;
        return;
    }
    float x = a.input_is_bf16
        ? lf_bf(((const bf16_t*)a.raw_logits)[idx])
        : ((const float*)a.raw_logits)[idx];
    a.out_logits[idx] = a.softcap > 0.f ? a.softcap * tanhf(x / a.softcap) : x;
}

// Fused Depth-Attention Residual + downstream BF16 RMSNorm (`grid = [tokens, 1, 1], block = [256, 1, 1]`).
LF_KERNEL(ink2_attn_res_rmsnorm_fwd, Ink2AttnResNormArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    int m = a.num_sources;
    int h = a.hidden;

    if (m >= 1 && m <= 10 && a.n_q >= 1 && a.n_q <= 3 && blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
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
        for (int si = 0; si < m; ++si) {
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
        return;
    }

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
        float dots[3] = {0.f, 0.f, 0.f};
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float v = lf_bf(sb[c]);
            if (add_last) v = lf_rbf(v + lf_bf(ab[c]));
            float vn = v * rstd;
            for (int qi = 0; qi < a.n_q; ++qi) dots[qi] += a.queries[qi * h + c] * vn;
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
}

LF_KERNEL(ink2_ctrl_norm_cat, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    if (tok >= a.tokens || mi >= a.n_mods) return;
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
}

LF_KERNEL(ink2_ctrl_down_batched, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    if (tok >= a.tokens || mi >= a.n_mods) return;

    int h2 = 2 * a.hidden;
    int r = a.rank;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nwarps = blockDim.x >> 5;
    const bf16_t* nc = a.norm_cats + ((int64_t)mi * a.tokens + tok) * h2;
    const bf16_t* dw_base = a.down_ws[mi];
    bf16_t* out_h = a.scratch_hs + ((int64_t)mi * a.tokens + tok) * r;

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
}

LF_KERNEL(ink2_ctrl_up_batched, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    if (tok >= a.tokens || mi >= a.n_mods) return;
    __shared__ float s_lat[128];

    int h = a.hidden;
    int r = a.rank;
    const bf16_t* h_in = a.scratch_hs + ((int64_t)mi * a.tokens + tok) * r;
    for (int ri = threadIdx.x; ri < r; ri += blockDim.x) {
        s_lat[ri] = lf_bf(h_in[ri]);
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int sub = threadIdx.x & 15;
    int nhw = blockDim.x >> 4;
    const float* d_row = a.dests[mi] + (int64_t)tok * h;
    const float* m_row = a.msgs[mi] + (int64_t)tok * h;
    const bf16_t* gw_base = a.gain_ws[mi];
    const bf16_t* fw_base = a.forget_ws[mi];
    float* out_row = a.ctrl_outs + ((int64_t)mi * a.tokens + tok) * h;

    for (int c = (int)blockIdx.y * nhw + hw; c < h; c += (int)gridDim.y * nhw) {
        const bf16_t* gw = gw_base + (int64_t)c * r;
        const bf16_t* fw = fw_base + (int64_t)c * r;
        float g_acc = 0.f, f_acc = 0.f;
        if (r == 64) {
            uint2 gu = __ldg(((const uint2*)gw) + sub);
            uint2 fu = __ldg(((const uint2*)fw) + sub);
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
            out_row[c] = (1.f - tanhf(f_acc)) * d_row[c] + tanhf(g_acc) * m_row[c];
        }
    }
}

LF_KERNEL(ink2_rms_norm_batched3, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    if (tok >= a.tokens || mi >= a.n_mods) return;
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
}

// Fused `ctrl_up_batched` + `rms_norm_batched3` (`grid = [tokens, 1, n_mods], block = [256, 1, 1]`, `hidden <= 4096`):
// Loads `s_lat[0..rank]` ONCE per `(tok, mi)`, computes mixed controller output into shared `s_mix`, and writes BF16 RMSNorm directly.
LF_KERNEL(ink2_ctrl_up_rmsnorm_batched, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    int mi = blockIdx.z;
    int h = a.hidden;
    if (tok >= a.tokens || mi >= a.n_mods || h <= 0 || h > 4096) return;

    __shared__ float s_lat[128];
    __shared__ __align__(16) float s_mix[4096];
    __shared__ float s_red[32];

    int r = a.rank;
    const bf16_t* h_in = a.scratch_hs + ((int64_t)mi * a.tokens + tok) * r;
    for (int ri = threadIdx.x; ri < r; ri += blockDim.x) {
        s_lat[ri] = lf_bf(__ldg(h_in + ri));
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int sub = threadIdx.x & 15;
    int nhw = blockDim.x >> 4;
    const float* d_row = a.dests[mi] + (int64_t)tok * h;
    const float* m_row = a.msgs[mi] + (int64_t)tok * h;
    const bf16_t* gw_base = a.gain_ws[mi];
    const bf16_t* fw_base = a.forget_ws[mi];

    for (int c = hw; c < h; c += nhw) {
        const bf16_t* gw = gw_base + (int64_t)c * r;
        const bf16_t* fw = fw_base + (int64_t)c * r;
        float g_acc = 0.f, f_acc = 0.f;
        if (r == 64) {
            uint2 gu = __ldg(((const uint2*)gw) + sub);
            uint2 fu = __ldg(((const uint2*)fw) + sub);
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
            s_mix[c] = (1.f - tanhf(f_acc)) * d_row[c] + tanhf(g_acc) * m_row[c];
        }
    }
    __syncthreads();

    float sq = 0.f;
    if ((h & 3) == 0) {
        const float4* x4 = (const float4*)s_mix;
        int h4 = h >> 2;
        for (int i = threadIdx.x; i < h4; i += blockDim.x) {
            float4 v = x4[i];
            sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            sq += s_mix[c] * s_mix[c];
        }
    }
    float rstd = rsqrtf(ink2_block_sum(sq, s_red) / (float)h + a.norm_eps);
    const bf16_t* w = a.norm_ws[mi];
    bf16_t* dst = a.norm_outs[mi] + (int64_t)tok * h;
    for (int c = threadIdx.x; c < h; c += blockDim.x) {
        float y = s_mix[c] * rstd;
        if (w) y *= lf_bf(__ldg(w + c));
        dst[c] = lf_tobf(y);
    }
}

// Prefill controller epilogue (`grid = [tokens, 1, 1], block = [256, 1, 1]`):
// Reads `gain_f32 = a.ctrl_outs [tokens, hidden]`, `forget_f32 = a.ctrl_outs + tokens * hidden`,
// `dest = a.dests[0]`, `msg = a.msgs[0]`, computes `mixed = (1 - tanh(forget)) * dest + tanh(gain) * msg`,
// RMS-norms `mixed` by `a.norm_ws[0]`, and writes BF16 `a.norm_outs[0]`.
LF_KERNEL(ink2_ctrl_apply_gates_rmsnorm, Ink2CtrlBatchArgs) {
    int tok = blockIdx.x;
    if (tok >= a.tokens) return;
    __shared__ float s_red[32];

    int h = a.hidden;
    const float* g_row = a.ctrl_outs + (int64_t)tok * h;
    const float* f_row = a.ctrl_outs + ((int64_t)a.tokens + tok) * h;
    const float* d_row = a.dests[0] + (int64_t)tok * h;
    const float* m_row = a.msgs[0] + (int64_t)tok * h;
    const bf16_t* nw = a.norm_ws[0];
    bf16_t* dst = a.norm_outs[0] + (int64_t)tok * h;

    float sq = 0.f;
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

// Single-launch Dual BlockAttnRes (`dest` + `msg`) + `ctrl_norm_cat` (`grid = [tokens, 1, 1], block = [256, 1, 1]`):
// Computes `dest_out [n_dest_q, tokens, hidden]` and `msg_out [n_mods, tokens, hidden]` AND writes
// `norm_cats_out [n_mods, tokens, 2 * hidden]` directly from registers without re-reading global memory.
LF_KERNEL(ink2_attn_res_dual_norm_cat, Ink2AttnResDualNormCatArgs) {
    const int tok = (int)blockIdx.x;
    if (tok >= a.tokens) return;
    const int h = a.hidden;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint2 s_v2[10 * 576];
    __shared__ float s_wsq[8][10];
    __shared__ float s_wd[3][8][10];
    __shared__ float s_probs[3][10];
    __shared__ float s_red[32];

    if (a.num_dest_sources >= 1 && a.num_dest_sources <= 10 &&
        a.num_bank_sources >= 1 && a.num_bank_sources <= 4 &&
        a.n_dest_q >= 1 && a.n_dest_q <= 3 &&
        a.n_mods >= 1 && a.n_mods <= 3 &&
        blockDim.x == 256 && (h & 3) == 0 && h <= 2304) {
        const int h4 = h >> 2;

        // Helper lambda for 1..3-query AttnRes into `acc_reg[3][3]` (`[qi][ch]`).
        auto run_ares = [&](const void* const* srcs, const bf16_t* addend, int m, int n_q,
                            const float* queries, float* out_f32, float4 (&acc_reg)[3][3], float (&rstd_out)[3]) {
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

            for (int si = 0; si < m; ++si) {
                bool add_last = (si == m - 1) && (addend != nullptr);
                const uint2* sb2 = (const uint2*)((const bf16_t*)srcs[si] + (int64_t)tok * h);
                const uint2* ab2 = add_last ? (const uint2*)(addend + (int64_t)tok * h) : nullptr;
                uint2* sv_row = s_v2 + si * 576;
                float sq = 0.f, d0 = 0.f, d1 = 0.f, d2 = 0.f;
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    int i4 = ch * 256 + tid;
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
            for (int qi = 0; qi < n_q; ++qi) {
                rstd_out[qi] = rsqrtf(ink2_block_sum(sq_out[qi], s_red) / (float)h + a.ctrl_eps);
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
        const bool do_msg  = (gridDim.y < 2) || (blockIdx.y == 1);
        float4 d_acc[3][3], m_acc[3][3];
        float rstd_d[3] = {1.f, 1.f, 1.f};
        float rstd_m[3] = {1.f, 1.f, 1.f};
        if (do_dest) {
            run_ares(a.dest_sources, a.dest_addend, a.num_dest_sources, a.n_dest_q, a.dest_queries, a.dest_out, d_acc, rstd_d);
        }
        if (do_msg) {
            run_ares(a.bank_sources, nullptr, a.num_bank_sources, a.n_mods, a.msg_queries, a.msg_out, m_acc, rstd_m);
        }

        for (int mi = 0; mi < a.n_mods; ++mi) {
            const int di = (a.n_dest_q == 1) ? 0 : mi;
            uint2* dst_d2 = (uint2*)(a.norm_cats_out + ((int64_t)mi * a.tokens + tok) * (2 * h));
            uint2* dst_m2 = dst_d2 + h4;
#pragma unroll
            for (int ch = 0; ch < 3; ++ch) {
                int i4 = ch * 256 + tid;
                if (i4 < h4) {
                    if (do_dest) dst_d2[i4] = pack_f4_to_u2(d_acc[di][ch], rstd_d[di]);
                    if (do_msg)  dst_m2[i4] = pack_f4_to_u2(m_acc[mi][ch], rstd_m[mi]);
                }
            }
        }
    }
}
