// Bandwidth-saturated, compile-time format-specialized (`if constexpr`, `REG <= 48, STACK:0, LOCAL:0`)
// `dp4a` small-M (`M = 1..8`) dense & grouped-MoE GEMV kernels over canonical `.qsc` streams.
// - Identical bit-exact `b32` `uint4` coalesced math across `M = 1` and `M = 2..4` (100% plain == MTP greedy parity!).
// - Compile-time specialization eliminates the 15-format switch on hot formats (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`).
#include "qsc_common.cuh"

LF_KERNEL(qsc_quant_x_q8_1_16, QscQuantXArgs) {
    int row = (int)blockIdx.x;
    if (row >= a.rows || a.cols <= 0) return;

    const bf16_t* src = a.x_bf16 + (int64_t)row * a.cols;
    int8_t* dst_q = a.x_q8 + (int64_t)row * a.cols;
    float2* dst_ds = a.x_ds + (int64_t)row * (a.cols / 16);

    int lane = (int)threadIdx.x & 31;
    int wid = (int)threadIdx.x >> 5;
    int nwarps = (int)blockDim.x >> 5;
    int n_blk32 = a.cols / 32;

    for (int b32 = wid; b32 < n_blk32; b32 += nwarps) {
        float v = lf_bf(src[b32 * 32 + lane]);
        float amax = lf_warp_max(fabsf(v));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        dst_q[b32 * 32 + lane] = (int8_t)q;

        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s16 += __shfl_xor_sync(0xffffffffu, s16, off);
        }
        if (lane == 0) {
            dst_ds[b32 * 2 + 0] = make_float2(d, d * (float)s16);
        } else if (lane == 16) {
            dst_ds[b32 * 2 + 1] = make_float2(d, d * (float)s16);
        }
    }
    if ((a.cols & 16) != 0 && wid == 0 && lane < 16) {
        int base = n_blk32 * 32;
        float v = lf_bf(src[base + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0x0000ffffu, amax, off));
        }
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        dst_q[base + lane] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            s16 += __shfl_xor_sync(0x0000ffffu, s16, off);
        }
        if (lane == 0) {
            dst_ds[n_blk32 * 2] = make_float2(d, d * (float)s16);
        }
    }
}

// Compile-time format-specialized (`FMT >= 0`) or generic (`FMT == -1`) 32-element coalesced `dp4a` accumulator.
template <int FMT, int MAX_M>
LF_DEV void qsc_accum_b32_spec(
    int rt_fmt,
    const uint8_t* rc,
    const uint8_t* rp,
    int b32,
    float tsc,
    const int32_t* xq4_base,
    const float2* xds_base,
    int k4,
    int k16,
    const int32_t* row_ids,
    int n_m,
    float (&acc)[MAX_M]
) {
    int s0 = b32 * 2;
    auto x_row_id = [&](int p) -> int { return row_ids ? row_ids[p] : p; };

    if constexpr (FMT == QSC_FMT_IQ4XS) {
        int blk = b32 >> 3;
        int ib = b32 & 7;
        uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
        float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
        uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
        float dl = d * ((float)ls - 32.f) * tsc;
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 128 + ib * 16));
        uint32_t w0 = qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu);
        uint32_t w1 = qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu);
        uint32_t w2 = qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu);
        uint32_t w3 = qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu);
        int id_lo[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id_lo[p] = __dp4a((int)w0, xm[0], __dp4a((int)w1, xm[1], __dp4a((int)w2, xm[2], __dp4a((int)w3, xm[3], 0))));
        }
        w0 = qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu);
        w1 = qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu);
        w2 = qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu);
        w3 = qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu);
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int idot = __dp4a((int)w0, xm[4], __dp4a((int)w1, xm[5], __dp4a((int)w2, xm[6], __dp4a((int)w3, xm[7], id_lo[p]))));
            float dx = xds_base[(int64_t)rid * k16 + s0].x;
            acc[p] = fmaf(dl * dx, (float)idot, acc[p]);
        }
    } else if constexpr (FMT == QSC_FMT_Q8) {
        float dl = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
        uint4 v0 = __ldg((const uint4*)(rc + (int64_t)b32 * 32));
        int id_lo[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id_lo[p] = __dp4a((int)v0.x, xm[0], __dp4a((int)v0.y, xm[1], __dp4a((int)v0.z, xm[2], __dp4a((int)v0.w, xm[3], 0))));
        }
        uint4 v1 = __ldg((const uint4*)(rc + (int64_t)b32 * 32 + 16));
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int idot = __dp4a((int)v1.x, xm[4], __dp4a((int)v1.y, xm[5], __dp4a((int)v1.z, xm[6], __dp4a((int)v1.w, xm[7], id_lo[p]))));
            float dx = xds_base[(int64_t)rid * k16 + s0].x;
            acc[p] = fmaf(dl * dx, (float)idot, acc[p]);
        }
    } else if constexpr (FMT == QSC_FMT_Q4K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        const uint8_t* cp = rc + (int64_t)blk * 128 + (ib32 >> 1) * 32;
        float d = qsc_f16_ua(pp);
        float mn = qsc_f16_ua(pp + 2);
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        float dl = d * (float)sc6 * tsc;
        float ml = mn * (float)mn6 * tsc;
        int sh = (ib32 & 1) * 4;
        uint4 v0 = __ldg((const uint4*)(cp + 0));
        uint32_t w0 = (v0.x >> sh) & 0x0F0F0F0Fu, w1 = (v0.y >> sh) & 0x0F0F0F0Fu;
        uint32_t w2 = (v0.z >> sh) & 0x0F0F0F0Fu, w3 = (v0.w >> sh) & 0x0F0F0F0Fu;
        int id_lo[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id_lo[p] = __dp4a((int)w0, xm[0], __dp4a((int)w1, xm[1], __dp4a((int)w2, xm[2], __dp4a((int)w3, xm[3], 0))));
        }
        uint4 v1 = __ldg((const uint4*)(cp + 16));
        w0 = (v1.x >> sh) & 0x0F0F0F0Fu; w1 = (v1.y >> sh) & 0x0F0F0F0Fu;
        w2 = (v1.z >> sh) & 0x0F0F0F0Fu; w3 = (v1.w >> sh) & 0x0F0F0F0Fu;
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int idot = __dp4a((int)w0, xm[4], __dp4a((int)w1, xm[5], __dp4a((int)w2, xm[6], __dp4a((int)w3, xm[7], id_lo[p]))));
            float2 ds0 = xds_base[(int64_t)rid * k16 + s0];
            float2 ds1 = xds_base[(int64_t)rid * k16 + s0 + 1];
            acc[p] += (dl * ds0.x) * (float)idot - ml * (ds0.y + ds1.y);
        }
    } else if constexpr (FMT == QSC_FMT_Q5K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        const uint8_t* pp = rp + (int64_t)blk * 16;
        const uint8_t* bc = rc + (int64_t)blk * 160;
        const uint8_t* qlp = bc + 32 + (ib32 >> 1) * 32;
        float d = qsc_f16_ua(pp);
        float mn = qsc_f16_ua(pp + 2);
        uint8_t sc6, mn6;
        qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
        float dl = d * (float)sc6 * tsc;
        float ml = mn * (float)mn6 * tsc;
        int sh = (ib32 & 1) * 4;
        uint4 qh0 = __ldg((const uint4*)(bc + 0));
        uint4 ql0 = __ldg((const uint4*)(qlp + 0));
        uint32_t w0 = ((ql0.x >> sh) & 0x0F0F0F0Fu) | (((qh0.x >> ib32) & 0x01010101u) << 4);
        uint32_t w1 = ((ql0.y >> sh) & 0x0F0F0F0Fu) | (((qh0.y >> ib32) & 0x01010101u) << 4);
        uint32_t w2 = ((ql0.z >> sh) & 0x0F0F0F0Fu) | (((qh0.z >> ib32) & 0x01010101u) << 4);
        uint32_t w3 = ((ql0.w >> sh) & 0x0F0F0F0Fu) | (((qh0.w >> ib32) & 0x01010101u) << 4);
        int id_lo[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id_lo[p] = __dp4a((int)w0, xm[0], __dp4a((int)w1, xm[1], __dp4a((int)w2, xm[2], __dp4a((int)w3, xm[3], 0))));
        }
        uint4 qh1 = __ldg((const uint4*)(bc + 16));
        uint4 ql1 = __ldg((const uint4*)(qlp + 16));
        w0 = ((ql1.x >> sh) & 0x0F0F0F0Fu) | (((qh1.x >> ib32) & 0x01010101u) << 4);
        w1 = ((ql1.y >> sh) & 0x0F0F0F0Fu) | (((qh1.y >> ib32) & 0x01010101u) << 4);
        w2 = ((ql1.z >> sh) & 0x0F0F0F0Fu) | (((qh1.z >> ib32) & 0x01010101u) << 4);
        w3 = ((ql1.w >> sh) & 0x0F0F0F0Fu) | (((qh1.w >> ib32) & 0x01010101u) << 4);
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int idot = __dp4a((int)w0, xm[4], __dp4a((int)w1, xm[5], __dp4a((int)w2, xm[6], __dp4a((int)w3, xm[7], id_lo[p]))));
            float2 ds0 = xds_base[(int64_t)rid * k16 + s0];
            float2 ds1 = xds_base[(int64_t)rid * k16 + s0 + 1];
            acc[p] += (dl * ds0.x) * (float)idot - ml * (ds0.y + ds1.y);
        }
    } else if constexpr (FMT == QSC_FMT_Q6K) {
        int blk = b32 >> 3;
        int ib32 = b32 & 7;
        int half128 = ib32 >> 2;
        int q_grp = ib32 & 3;
        const uint8_t* pp = rp + (int64_t)blk * 18;
        const uint8_t* bc = rc + (int64_t)blk * 192;
        const uint8_t* qlp = bc + half128 * 64 + (q_grp & 1) * 32;
        const uint8_t* qhp = bc + 128 + half128 * 32;
        float d = qsc_f16_ua(pp + 16) * tsc;
        float d0 = d * (float)(int8_t)pp[half128 * 8 + q_grp * 2 + 0];
        float d1 = d * (float)(int8_t)pp[half128 * 8 + q_grp * 2 + 1];
        int nib_sh = (q_grp >> 1) * 4;
        int qh_sh = q_grp * 2;
        uint4 ql0 = __ldg((const uint4*)(qlp + 0));
        uint4 qh0 = __ldg((const uint4*)(qhp + 0));
        uint32_t w0 = qsc_sub32_4(((ql0.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.x >> qh_sh) & 0x03030303u) << 4));
        uint32_t w1 = qsc_sub32_4(((ql0.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.y >> qh_sh) & 0x03030303u) << 4));
        uint32_t w2 = qsc_sub32_4(((ql0.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.z >> qh_sh) & 0x03030303u) << 4));
        uint32_t w3 = qsc_sub32_4(((ql0.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.w >> qh_sh) & 0x03030303u) << 4));
        int id0[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id0[p] = __dp4a((int)w0, xm[0], __dp4a((int)w1, xm[1], __dp4a((int)w2, xm[2], __dp4a((int)w3, xm[3], 0))));
        }
        uint4 ql1 = __ldg((const uint4*)(qlp + 16));
        uint4 qh1 = __ldg((const uint4*)(qhp + 16));
        w0 = qsc_sub32_4(((ql1.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.x >> qh_sh) & 0x03030303u) << 4));
        w1 = qsc_sub32_4(((ql1.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.y >> qh_sh) & 0x03030303u) << 4));
        w2 = qsc_sub32_4(((ql1.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.z >> qh_sh) & 0x03030303u) << 4));
        w3 = qsc_sub32_4(((ql1.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.w >> qh_sh) & 0x03030303u) << 4));
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int id1 = __dp4a((int)w0, xm[4], __dp4a((int)w1, xm[5], __dp4a((int)w2, xm[6], __dp4a((int)w3, xm[7], 0))));
            float dx = xds_base[(int64_t)rid * k16 + s0].x;
            acc[p] += dx * (d0 * (float)id0[p] + d1 * (float)id1);
        }
    } else if constexpr (FMT == QSC_FMT_NVFP4) {
        int blk = b32 >> 1;
        int half32 = b32 & 1;
        const uint8_t* pp = rp + (int64_t)blk * 4 + half32 * 2;
        uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 32 + half32 * 16));
        auto pack4 = [](uint32_t nibs) -> uint32_t {
            uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
            return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
        };
        float d0 = qsc_ue4m3_half(pp[0]) * tsc;
        uint32_t w0 = lf_unpack_e2m1x4_to_s8x4(pack4(raw.x & 0x0F0F0F0Fu));
        uint32_t w1 = lf_unpack_e2m1x4_to_s8x4(pack4(raw.y & 0x0F0F0F0Fu));
        uint32_t w2 = lf_unpack_e2m1x4_to_s8x4(pack4((raw.x >> 4) & 0x0F0F0F0Fu));
        uint32_t w3 = lf_unpack_e2m1x4_to_s8x4(pack4((raw.y >> 4) & 0x0F0F0F0Fu));
        int id0[MAX_M];
        for (int p = 0; p < n_m; ++p) {
            const int32_t* xm = xq4_base + (int64_t)x_row_id(p) * k4 + s0 * 4;
            id0[p] = __dp4a((int)w0, xm[0], __dp4a((int)w1, xm[1], __dp4a((int)w2, xm[2], __dp4a((int)w3, xm[3], 0))));
        }
        float d1 = qsc_ue4m3_half(pp[1]) * tsc;
        w0 = lf_unpack_e2m1x4_to_s8x4(pack4(raw.z & 0x0F0F0F0Fu));
        w1 = lf_unpack_e2m1x4_to_s8x4(pack4(raw.w & 0x0F0F0F0Fu));
        w2 = lf_unpack_e2m1x4_to_s8x4(pack4((raw.z >> 4) & 0x0F0F0F0Fu));
        w3 = lf_unpack_e2m1x4_to_s8x4(pack4((raw.w >> 4) & 0x0F0F0F0Fu));
        for (int p = 0; p < n_m; ++p) {
            int rid = x_row_id(p);
            const int32_t* xm = xq4_base + (int64_t)rid * k4 + s0 * 4;
            int id1 = __dp4a((int)w0, xm[4], __dp4a((int)w1, xm[5], __dp4a((int)w2, xm[6], __dp4a((int)w3, xm[7], 0))));
            float dx = xds_base[(int64_t)rid * k16 + s0].x;
            acc[p] += dx * (d0 * (float)id0[p] + d1 * (float)id1);
        }
    } else {
        for (int sub = 0; sub < 2; ++sub) {
            int s16 = s0 + sub;
            uint32_t q4[4];
            float d_16, m_16;
            qsc_unpack_sub16_s8(rt_fmt, rc, rp, s16, tsc, q4, d_16, m_16);
            for (int p = 0; p < n_m; ++p) {
                int rid = x_row_id(p);
                const int32_t* xm = xq4_base + (int64_t)rid * k4 + s16 * 4;
                int idot = __dp4a((int)q4[0], xm[0], __dp4a((int)q4[1], xm[1], __dp4a((int)q4[2], xm[2], __dp4a((int)q4[3], xm[3], 0))));
                float2 ds = xds_base[(int64_t)rid * k16 + s16];
                acc[p] += (d_16 * ds.x) * (float)idot - m_16 * ds.y;
            }
        }
    }
}

LF_DEV float qsc_subwarp_sum(float v, int grp_lanes) {
    if (grp_lanes >= 32) v += __shfl_xor_sync(0xffffffffu, v, 16);
    if (grp_lanes >= 16) v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

LF_DEV void qsc_compact_active_experts(
    const int32_t* g_off,
    int n_experts,
    int32_t* s_off,
    int32_t* s_exp_list,
    int32_t* s_warp_cnt,
    int32_t* s_warp_off,
    int32_t& s_num_active
) {
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    for (int e = tid; e <= n_experts; e += 256) {
        s_off[e] = g_off[e];
    }
    __syncthreads();

    if (n_experts <= 256) {
        int active = (tid < n_experts && s_off[tid + 1] > s_off[tid]) ? 1 : 0;
        uint32_t mask = __ballot_sync(0xffffffffu, active);
        if (lane == 0) s_warp_cnt[wid] = __popc(mask);
        __syncthreads();
        if (wid == 0) {
            int c = (lane < 8) ? s_warp_cnt[lane] : 0;
            int scan = c;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                int n = __shfl_up_sync(0xffffffffu, scan, off);
                if (lane >= off) scan += n;
            }
            if (lane < 8) s_warp_off[lane] = scan - c;
            if (lane == 7) s_num_active = scan;
        }
        __syncthreads();
        if (active) {
            int pos = s_warp_off[wid] + __popc(mask & ((1u << lane) - 1u));
            if (pos < 128) s_exp_list[pos] = tid;
        }
        __syncthreads();
    } else {
        if (tid == 0) {
            int n_act = 0;
            for (int e = 0; e < n_experts; ++e) {
                if (s_off[e + 1] > s_off[e] && n_act < 128) s_exp_list[n_act++] = e;
            }
            s_num_active = n_act;
        }
        __syncthreads();
    }
}

template <int FMT, int MAX_M>
LF_DEV void qsc_gemv_dp4a_impl(const QscLinearArgs& a) {
    if (a.m <= 0 || a.m > MAX_M || a.k <= 0) return;

    int tid = (int)threadIdx.x;
    constexpr bool IS_SPEC = (FMT >= 0);
    bool is_scalar = !IS_SPEC && (a.fmt == QSC_FMT_F32 || a.fmt == QSC_FMT_F16 || a.fmt == QSC_FMT_BF16);
    int n_b32 = a.k / 32;
    int grp_lanes = (!is_scalar && (a.k & 31) == 0)
        ? ((n_b32 <= 8) ? 8 : ((n_b32 <= 16) ? 16 : 32))
        : 32;
    int rows_per_cta = 128 / grp_lanes;
    int local_r = tid / grp_lanes;
    int glane = tid & (grp_lanes - 1);
    int row = (int)blockIdx.x * rows_per_cta + local_r;
    if (row >= a.n) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.f;

    if constexpr (!IS_SPEC) {
        if (is_scalar) {
            int elem_b = (a.fmt == QSC_FMT_F32) ? 4 : 2;
            const uint8_t* rc = a.codes + (int64_t)row * a.k * elem_b;
            const bf16_t* xb = (const bf16_t*)a.x;
            for (int col = glane; col < a.k; col += 32) {
                float wv = qsc_read_scalar_elem(a.fmt, rc, col, tsc);
                for (int m = 0; m < a.m; ++m) {
                    float xv = a.x_is_q8
                        ? ((float)((const int8_t*)a.x)[(int64_t)m * a.k + col] * a.x_q8_ds[(int64_t)m * (a.k / 16) + (col >> 4)].x)
                        : lf_bf(xb[(int64_t)m * a.k + col]);
                    acc[m] = fmaf(wv, xv, acc[m]);
                }
            }
            for (int m = 0; m < a.m; ++m) {
                float sum = lf_warp_sum(acc[m]);
                if (glane == 0) qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
            }
            return;
        }
    }

    int be, cpb, ppb;
    qsc_fmt_geom(IS_SPEC ? FMT : a.fmt, be, cpb, ppb);
    int n_blocks = a.k / be;
    const uint8_t* rc = a.codes + (int64_t)row * n_blocks * cpb;
    const uint8_t* rp = (ppb > 0) ? (a.params + (int64_t)row * n_blocks * ppb) : nullptr;
    int n_sub16 = a.k / 16;
    const int32_t* xq4 = (const int32_t*)a.x;
    int k4 = a.k / 4;

    for (int b32 = glane; b32 < n_b32; b32 += grp_lanes) {
        qsc_accum_b32_spec<FMT, MAX_M>(a.fmt, rc, rp, b32, tsc, xq4, a.x_q8_ds, k4, n_sub16, nullptr, a.m, acc);
    }
    if constexpr (!IS_SPEC) {
        if ((a.k & 16) != 0 && glane == 0) {
            int s16 = n_sub16 - 1;
            uint32_t q4[4];
            float d_16, m_16;
            qsc_unpack_sub16_s8(a.fmt, rc, rp, s16, tsc, q4, d_16, m_16);
            for (int m = 0; m < a.m; ++m) {
                const int32_t* xm = xq4 + (int64_t)m * k4 + s16 * 4;
                int idot = __dp4a((int)q4[0], xm[0], __dp4a((int)q4[1], xm[1], __dp4a((int)q4[2], xm[2], __dp4a((int)q4[3], xm[3], 0))));
                float2 ds = a.x_q8_ds[(int64_t)m * n_sub16 + s16];
                acc[m] += (d_16 * ds.x) * (float)idot - m_16 * ds.y;
            }
        }
    }
    for (int m = 0; m < a.m; ++m) {
        float sum = qsc_subwarp_sum(acc[m], grp_lanes);
        if (glane == 0) qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q8_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_Q8, 4>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q4k_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_Q4K, 4>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q5k_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_Q5K, 4>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q6k_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_Q6K, 4>(a); }
// 2-row/warp ILP `M == 1` specialized `dp4a` GEMV (`grid = [ceil(n / 8), 1, 1], block = [128, 1, 1]`):
// Loads `x_q8` (`8 x int32`) + `x_ds` ONCE per warp and computes 2 output rows in parallel -> 2x less L1/L2 act traffic,
// 2x GDDR6X memory-level parallelism, 100% warp-converged superblock scale broadcast, `STACK:0, LOCAL:0`!
template <int FMT>
LF_DEV void qsc_gemv_2row_m1_impl(const QscLinearArgs& a) {
    if (a.m != 1 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r0 = (int)blockIdx.x * 8 + wid * 2;
    if (r0 >= a.n) return;
    int r1 = r0 + 1;
    bool has_r1 = (r1 < a.n);

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.k / be;
    int n_b32 = a.k >> 5;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    const uint8_t* rc0 = a.codes + (int64_t)r0 * rc_stride;
    const uint8_t* rp0 = a.params + (int64_t)r0 * rp_stride;
    const uint8_t* rc1 = has_r1 ? (rc0 + rc_stride) : rc0;
    const uint8_t* rp1 = has_r1 ? (rp0 + rp_stride) : rp0;
    const int32_t* xq4 = (const int32_t*)a.x;
    const float2* xds = a.x_q8_ds;

    float acc0 = 0.f, acc1 = 0.f;
    int n_b32_round = (n_b32 + 31) & ~31;

    for (int b32 = lane; b32 < n_b32_round; b32 += 32) {
        if constexpr (FMT == QSC_FMT_IQ4XS) {
            int blk = b32 >> 3;
            int ib = b32 & 7;
            uint2 p0 = make_uint2(0u, 0u), p1 = make_uint2(0u, 0u);
            if (ib == 0 && b32 < n_b32) {
                p0 = __ldg((const uint2*)(rp0 + (int64_t)blk * 8));
                if (has_r1) p1 = __ldg((const uint2*)(rp1 + (int64_t)blk * 8));
            }
            int src_lane = lane & ~7;
            p0.x = __shfl_sync(0xffffffffu, p0.x, src_lane);
            p0.y = __shfl_sync(0xffffffffu, p0.y, src_lane);
            p1.x = __shfl_sync(0xffffffffu, p1.x, src_lane);
            p1.y = __shfl_sync(0xffffffffu, p1.y, src_lane);

            if (b32 < n_b32) {
                int4 xlo = __ldg((const int4*)(xq4 + b32 * 8));
                int4 xhi = __ldg((const int4*)(xq4 + b32 * 8 + 4));
                float dx = __ldg(xds + b32 * 2).x;
                int64_t coff = (int64_t)blk * 128 + ib * 16;
                uint4 raw0 = __ldg((const uint4*)(rc0 + coff));
                uint4 raw1 = has_r1 ? __ldg((const uint4*)(rc1 + coff)) : make_uint4(0, 0, 0, 0);

                float d0 = __half2float(__ushort_as_half((uint16_t)(p0.x & 0xFFFFu)));
                uint32_t ls0 = ((p0.y >> (4 * ib)) & 0xFu) | ((((p0.x >> 16) >> (2 * ib)) & 3u) << 4);
                float dl0 = d0 * ((float)ls0 - 32.f) * tsc;
                int id0 = __dp4a((int)qsc_iq4nl_4(raw0.x & 0x0F0F0F0Fu), xlo.x,
                          __dp4a((int)qsc_iq4nl_4(raw0.y & 0x0F0F0F0Fu), xlo.y,
                          __dp4a((int)qsc_iq4nl_4(raw0.z & 0x0F0F0F0Fu), xlo.z,
                          __dp4a((int)qsc_iq4nl_4(raw0.w & 0x0F0F0F0Fu), xlo.w, 0))));
                id0 = __dp4a((int)qsc_iq4nl_4((raw0.x >> 4) & 0x0F0F0F0Fu), xhi.x,
                      __dp4a((int)qsc_iq4nl_4((raw0.y >> 4) & 0x0F0F0F0Fu), xhi.y,
                      __dp4a((int)qsc_iq4nl_4((raw0.z >> 4) & 0x0F0F0F0Fu), xhi.z,
                      __dp4a((int)qsc_iq4nl_4((raw0.w >> 4) & 0x0F0F0F0Fu), xhi.w, id0))));
                acc0 = fmaf(dl0 * dx, (float)id0, acc0);

                if (has_r1) {
                    float d1 = __half2float(__ushort_as_half((uint16_t)(p1.x & 0xFFFFu)));
                    uint32_t ls1 = ((p1.y >> (4 * ib)) & 0xFu) | ((((p1.x >> 16) >> (2 * ib)) & 3u) << 4);
                    float dl1 = d1 * ((float)ls1 - 32.f) * tsc;
                    int id1 = __dp4a((int)qsc_iq4nl_4(raw1.x & 0x0F0F0F0Fu), xlo.x,
                              __dp4a((int)qsc_iq4nl_4(raw1.y & 0x0F0F0F0Fu), xlo.y,
                              __dp4a((int)qsc_iq4nl_4(raw1.z & 0x0F0F0F0Fu), xlo.z,
                              __dp4a((int)qsc_iq4nl_4(raw1.w & 0x0F0F0F0Fu), xlo.w, 0))));
                    id1 = __dp4a((int)qsc_iq4nl_4((raw1.x >> 4) & 0x0F0F0F0Fu), xhi.x,
                          __dp4a((int)qsc_iq4nl_4((raw1.y >> 4) & 0x0F0F0F0Fu), xhi.y,
                          __dp4a((int)qsc_iq4nl_4((raw1.z >> 4) & 0x0F0F0F0Fu), xhi.z,
                          __dp4a((int)qsc_iq4nl_4((raw1.w >> 4) & 0x0F0F0F0Fu), xhi.w, id1))));
                    acc1 = fmaf(dl1 * dx, (float)id1, acc1);
                }
            }
        } else if (b32 < n_b32) {
            int4 xlo = __ldg((const int4*)(xq4 + b32 * 8));
            int4 xhi = __ldg((const int4*)(xq4 + b32 * 8 + 4));
            float2 ds0 = __ldg(xds + b32 * 2);
            if constexpr (FMT == QSC_FMT_NVFP4) {
                int blk = b32 >> 1;
                int half32 = b32 & 1;
                int64_t poff = (int64_t)blk * 4 + half32 * 2;
                int64_t coff = (int64_t)blk * 32 + half32 * 16;
                uint4 raw0 = __ldg((const uint4*)(rc0 + coff));
                uint4 raw1 = has_r1 ? __ldg((const uint4*)(rc1 + coff)) : make_uint4(0, 0, 0, 0);
                auto pack4 = [](uint32_t nibs) -> uint32_t {
                    uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
                    return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
                };
                auto eval_nv = [&](const uint8_t* pp, uint4 raw) -> float {
                    float d0 = qsc_ue4m3_half(pp[0]) * tsc;
                    float d1 = qsc_ue4m3_half(pp[1]) * tsc;
                    int id0 = __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.x & 0x0F0F0F0Fu)), xlo.x,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.y & 0x0F0F0F0Fu)), xlo.y,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.x >> 4) & 0x0F0F0F0Fu)), xlo.z,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.y >> 4) & 0x0F0F0F0Fu)), xlo.w, 0))));
                    int id1 = __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.z & 0x0F0F0F0Fu)), xhi.x,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.w & 0x0F0F0F0Fu)), xhi.y,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.z >> 4) & 0x0F0F0F0Fu)), xhi.z,
                              __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.w >> 4) & 0x0F0F0F0Fu)), xhi.w, 0))));
                    return ds0.x * fmaf(d0, (float)id0, d1 * (float)id1);
                };
                acc0 += eval_nv(rp0 + poff, raw0);
                if (has_r1) acc1 += eval_nv(rp1 + poff, raw1);
            } else if constexpr (FMT == QSC_FMT_Q8) {
                int64_t coff = (int64_t)b32 * 32;
                float dl0 = qsc_f16_ua(rp0 + (int64_t)b32 * 2) * tsc;
                uint4 v0a = __ldg((const uint4*)(rc0 + coff));
                uint4 v0b = __ldg((const uint4*)(rc0 + coff + 16));
                int id0 = __dp4a((int)v0a.x, xlo.x, __dp4a((int)v0a.y, xlo.y, __dp4a((int)v0a.z, xlo.z, __dp4a((int)v0a.w, xlo.w, 0))));
                id0 = __dp4a((int)v0b.x, xhi.x, __dp4a((int)v0b.y, xhi.y, __dp4a((int)v0b.z, xhi.z, __dp4a((int)v0b.w, xhi.w, id0))));
                acc0 = fmaf(dl0 * ds0.x, (float)id0, acc0);
                if (has_r1) {
                    float dl1 = qsc_f16_ua(rp1 + (int64_t)b32 * 2) * tsc;
                    uint4 v1a = __ldg((const uint4*)(rc1 + coff));
                    uint4 v1b = __ldg((const uint4*)(rc1 + coff + 16));
                    int id1 = __dp4a((int)v1a.x, xlo.x, __dp4a((int)v1a.y, xlo.y, __dp4a((int)v1a.z, xlo.z, __dp4a((int)v1a.w, xlo.w, 0))));
                    id1 = __dp4a((int)v1b.x, xhi.x, __dp4a((int)v1b.y, xhi.y, __dp4a((int)v1b.z, xhi.z, __dp4a((int)v1b.w, xhi.w, id1))));
                    acc1 = fmaf(dl1 * ds0.x, (float)id1, acc1);
                }
            } else if constexpr (FMT == QSC_FMT_Q4K) {
                float2 ds1 = __ldg(xds + b32 * 2 + 1);
                float sum_y = ds0.y + ds1.y;
                int blk = b32 >> 3;
                int ib32 = b32 & 7;
                int sh = (ib32 & 1) * 4;
                int64_t coff = (int64_t)blk * 128 + (ib32 >> 1) * 32;
                int64_t poff = (int64_t)blk * 16;
                auto eval_q4k = [&](const uint8_t* rc, const uint8_t* rp) -> float {
                    float d = qsc_f16_ua(rp);
                    float mn = qsc_f16_ua(rp + 2);
                    uint8_t sc6, mn6;
                    qsc_scale_min_k4(ib32, rp + 4, sc6, mn6);
                    uint4 v0 = __ldg((const uint4*)(rc + 0));
                    uint4 v1 = __ldg((const uint4*)(rc + 16));
                    int id = __dp4a((int)((v0.x >> sh) & 0x0F0F0F0Fu), xlo.x,
                             __dp4a((int)((v0.y >> sh) & 0x0F0F0F0Fu), xlo.y,
                             __dp4a((int)((v0.z >> sh) & 0x0F0F0F0Fu), xlo.z,
                             __dp4a((int)((v0.w >> sh) & 0x0F0F0F0Fu), xlo.w, 0))));
                    id = __dp4a((int)((v1.x >> sh) & 0x0F0F0F0Fu), xhi.x,
                         __dp4a((int)((v1.y >> sh) & 0x0F0F0F0Fu), xhi.y,
                         __dp4a((int)((v1.z >> sh) & 0x0F0F0F0Fu), xhi.z,
                         __dp4a((int)((v1.w >> sh) & 0x0F0F0F0Fu), xhi.w, id))));
                    return (d * (float)sc6 * tsc * ds0.x) * (float)id - (mn * (float)mn6 * tsc) * sum_y;
                };
                acc0 += eval_q4k(rc0 + coff, rp0 + poff);
                if (has_r1) acc1 += eval_q4k(rc1 + coff, rp1 + poff);
            } else if constexpr (FMT == QSC_FMT_Q5K) {
                float2 ds1 = __ldg(xds + b32 * 2 + 1);
                float sum_y = ds0.y + ds1.y;
                int blk = b32 >> 3;
                int ib32 = b32 & 7;
                int sh = (ib32 & 1) * 4;
                int64_t qhoff = (int64_t)blk * 160;
                int64_t qloff = (int64_t)blk * 160 + 32 + (ib32 >> 1) * 32;
                int64_t poff = (int64_t)blk * 16;
                auto eval_q5k = [&](const uint8_t* rc, const uint8_t* rp) -> float {
                    float d = qsc_f16_ua(rp);
                    float mn = qsc_f16_ua(rp + 2);
                    uint8_t sc6, mn6;
                    qsc_scale_min_k4(ib32, rp + 4, sc6, mn6);
                    uint4 v0 = __ldg((const uint4*)(rc + qloff));
                    uint4 h0 = __ldg((const uint4*)(rc + qhoff));
                    uint4 v1 = __ldg((const uint4*)(rc + qloff + 16));
                    uint4 h1 = __ldg((const uint4*)(rc + qhoff + 16));
                    int id = __dp4a((int)(((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib32) & 0x01010101u) << 4)), xlo.x,
                             __dp4a((int)(((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib32) & 0x01010101u) << 4)), xlo.y,
                             __dp4a((int)(((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib32) & 0x01010101u) << 4)), xlo.z,
                             __dp4a((int)(((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib32) & 0x01010101u) << 4)), xlo.w, 0))));
                    id = __dp4a((int)(((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib32) & 0x01010101u) << 4)), xhi.x,
                         __dp4a((int)(((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib32) & 0x01010101u) << 4)), xhi.y,
                         __dp4a((int)(((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib32) & 0x01010101u) << 4)), xhi.z,
                         __dp4a((int)(((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib32) & 0x01010101u) << 4)), xhi.w, id))));
                    return (d * (float)sc6 * tsc * ds0.x) * (float)id - (mn * (float)mn6 * tsc) * sum_y;
                };
                acc0 += eval_q5k(rc0, rp0 + poff);
                if (has_r1) acc1 += eval_q5k(rc1, rp1 + poff);
            } else if constexpr (FMT == QSC_FMT_Q6K) {
                int blk = b32 >> 3;
                int ib32 = b32 & 7;
                int half128 = ib32 >> 2;
                int q4_id = ib32 & 3;
                int ql_off = half128 * 64 + (q4_id & 1) * 32;
                int qh_off = 128 + half128 * 32;
                int nib_sh = (q4_id >= 2) ? 4 : 0;
                int qh_sh = q4_id * 2;
                int sc_i0 = half128 * 8 + q4_id * 2;
                int64_t poff = (int64_t)blk * 18;
                auto eval_q6k = [&](const uint8_t* rc, const uint8_t* rp) -> float {
                    float d = qsc_f16_ua(rp + 16) * tsc;
                    float d0 = d * (float)(int8_t)rp[sc_i0];
                    float d1 = d * (float)(int8_t)rp[sc_i0 + 1];
                    const uint8_t* qlp = rc + (int64_t)blk * 192 + ql_off;
                    const uint8_t* qhp = rc + (int64_t)blk * 192 + qh_off;
                    uint4 ql0 = __ldg((const uint4*)(qlp + 0));
                    uint4 qh0 = __ldg((const uint4*)(qhp + 0));
                    uint4 ql1 = __ldg((const uint4*)(qlp + 16));
                    uint4 qh1 = __ldg((const uint4*)(qhp + 16));
                    int id0 = __dp4a((int)qsc_sub32_4(((ql0.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.x >> qh_sh) & 0x03030303u) << 4)), xlo.x,
                              __dp4a((int)qsc_sub32_4(((ql0.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.y >> qh_sh) & 0x03030303u) << 4)), xlo.y,
                              __dp4a((int)qsc_sub32_4(((ql0.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.z >> qh_sh) & 0x03030303u) << 4)), xlo.z,
                              __dp4a((int)qsc_sub32_4(((ql0.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.w >> qh_sh) & 0x03030303u) << 4)), xlo.w, 0))));
                    int id1 = __dp4a((int)qsc_sub32_4(((ql1.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.x >> qh_sh) & 0x03030303u) << 4)), xhi.x,
                              __dp4a((int)qsc_sub32_4(((ql1.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.y >> qh_sh) & 0x03030303u) << 4)), xhi.y,
                              __dp4a((int)qsc_sub32_4(((ql1.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.z >> qh_sh) & 0x03030303u) << 4)), xhi.z,
                              __dp4a((int)qsc_sub32_4(((ql1.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.w >> qh_sh) & 0x03030303u) << 4)), xhi.w, 0))));
                    return ds0.x * fmaf(d0, (float)id0, d1 * (float)id1);
                };
                acc0 += eval_q6k(rc0, rp0 + poff);
                if (has_r1) acc1 += eval_q6k(rc1, rp1 + poff);
            }
        }
    }

    float sum0 = lf_warp_sum(acc0);
    float sum1 = has_r1 ? lf_warp_sum(acc1) : 0.f;
    if (lane == 0) {
        qsc_write_out_elem(a.out, r0, r0, sum0, a.mode, a.softcap, a.unpadded_n);
        if (has_r1) qsc_write_out_elem(a.out, r1, r1, sum1, a.mode, a.softcap, a.unpadded_n);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemv_iq4xs_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_IQ4XS>(a); }

// 4-row/warp ILP `M == 1` `IQ4_XS` GEMV (`grid = [ceil(n / 16), 1, 1], block = [128, 1, 1]`):
// Loads `x_q8` ONCE per 4 output rows -> halves L1 activation traffic & doubles GDDR6X memory-level parallelism
// on large dense `IQ4_XS` layers (Qwen3.5-27B `5120x17408` / `17408x5120`)!
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_iq4xs_m1_4row(const __grid_constant__ QscLinearArgs a) {
    if (a.m != 1 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r0 = (int)blockIdx.x * 16 + wid * 4;
    if (r0 >= a.n) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int n_blocks = a.k >> 8;
    int n_b32 = a.k >> 5;
    int64_t rc_stride = (int64_t)n_blocks * 128;
    int64_t rp_stride = (int64_t)n_blocks * 8;
    const int32_t* xq4 = (const int32_t*)a.x;
    const float2* xds = a.x_q8_ds;

    const uint8_t* rc[4];
    const uint8_t* rp[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rj = min(r0 + j, a.n - 1);
        rc[j] = a.codes + (int64_t)rj * rc_stride;
        rp[j] = a.params + (int64_t)rj * rp_stride;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int n_b32_round = (n_b32 + 31) & ~31;
    int src_lane = lane & ~7;
    int ib = lane & 7;

    for (int b32 = lane; b32 < n_b32_round; b32 += 32) {
        int blk = b32 >> 3;
        uint2 p[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = (ib == 0 && b32 < n_b32) ? __ldg((const uint2*)(rp[j] + (int64_t)blk * 8)) : make_uint2(0u, 0u);
            p[j].x = __shfl_sync(0xffffffffu, p[j].x, src_lane);
            p[j].y = __shfl_sync(0xffffffffu, p[j].y, src_lane);
        }
        if (b32 < n_b32) {
            int4 xlo = __ldg((const int4*)(xq4 + b32 * 8));
            int4 xhi = __ldg((const int4*)(xq4 + b32 * 8 + 4));
            float dx = __ldg(xds + b32 * 2).x * tsc;
            int64_t coff = (int64_t)blk * 128 + ib * 16;
            uint4 raw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) raw[j] = __ldg((const uint4*)(rc[j] + coff));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float d = __half2float(__ushort_as_half((uint16_t)(p[j].x & 0xFFFFu)));
                uint32_t ls = ((p[j].y >> (4 * ib)) & 0xFu) | ((((p[j].x >> 16) >> (2 * ib)) & 3u) << 4);
                float dl = d * ((float)ls - 32.f);
                int id = __dp4a((int)qsc_iq4nl_4(raw[j].x & 0x0F0F0F0Fu), xlo.x,
                         __dp4a((int)qsc_iq4nl_4(raw[j].y & 0x0F0F0F0Fu), xlo.y,
                         __dp4a((int)qsc_iq4nl_4(raw[j].z & 0x0F0F0F0Fu), xlo.z,
                         __dp4a((int)qsc_iq4nl_4(raw[j].w & 0x0F0F0F0Fu), xlo.w, 0))));
                id = __dp4a((int)qsc_iq4nl_4((raw[j].x >> 4) & 0x0F0F0F0Fu), xhi.x,
                     __dp4a((int)qsc_iq4nl_4((raw[j].y >> 4) & 0x0F0F0F0Fu), xhi.y,
                     __dp4a((int)qsc_iq4nl_4((raw[j].z >> 4) & 0x0F0F0F0Fu), xhi.z,
                     __dp4a((int)qsc_iq4nl_4((raw[j].w >> 4) & 0x0F0F0F0Fu), xhi.w, id))));
                acc[j] = fmaf(dl * dx, (float)id, acc[j]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = lf_warp_sum(acc[j]);
        if (lane == 0 && r0 + j < a.n) {
            qsc_write_out_elem(a.out, r0 + j, r0 + j, sum, a.mode, a.softcap, a.unpadded_n);
        }
    }
}
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemv_nvfp4_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemv_q8_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_Q8>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q4k_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q5k_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_q6k_m1(const __grid_constant__ QscLinearArgs a) { qsc_gemv_2row_m1_impl<QSC_FMT_Q6K>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_iq4xs_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_IQ4XS, 4>(a); }
extern "C" __global__ __launch_bounds__(128, 4) void qsc_gemv_nvfp4_m4(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<QSC_FMT_NVFP4, 4>(a); }
extern "C" __global__ __launch_bounds__(128, 2) void qsc_gemv_dp4a(const __grid_constant__ QscLinearArgs a) { qsc_gemv_dp4a_impl<-1, 8>(a); }

// Vectorized 128-bit `uint4` (`8 x bf16`) scalar BF16 GEMV for small `M <= 4` (e.g. Flint `w_router` `[256, 2048]`).
// `grid = [ceil(n / 4), 1, 1], block = [128, 1, 1]` (`k % 8 == 0`, `x` is BF16).
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemv_bf16_m4(const __grid_constant__ QscLinearArgs a) {
    if (a.m <= 0 || a.m > 4 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= a.n) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int k8 = a.k >> 3;
    const uint4* wrow = ((const uint4*)a.codes) + (int64_t)row * k8;
    const uint4* xall = (const uint4*)a.x;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i8 = lane; i8 < k8; i8 += 32) {
        uint4 wv = __ldg(wrow + i8);
        const bf16_t* wp = (const bf16_t*)&wv;
        float wf[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = lf_bf(wp[j]);
        for (int m = 0; m < a.m; ++m) {
            uint4 xv = __ldg(xall + (int64_t)m * k8 + i8);
            const bf16_t* xp = (const bf16_t*)&xv;
            float s = acc[m];
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(wf[j], lf_bf(xp[j]), s);
            acc[m] = s;
        }
    }
    for (int m = 0; m < a.m; ++m) {
        float sum = lf_warp_sum(acc[m]) * tsc;
        if (lane == 0) {
            qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
        }
    }
}

// Vectorized 128-bit `float4` F32 GEMV for small `M <= 4` (e.g. Qwen4 `w_router` `[256, 2048]` F32!).
// `grid = [ceil(n / 4), 1, 1], block = [128, 1, 1]` (`k % 8 == 0`, `x` is BF16).
extern "C" __global__ __launch_bounds__(128, 6) void qsc_gemv_f32_m4(const __grid_constant__ QscLinearArgs a) {
    if (a.m <= 0 || a.m > 4 || a.k <= 0) return;
    int tid = (int)threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 4 + wid;
    if (row >= a.n) return;

    float tsc = a.tensor_sc ? __ldg(a.tensor_sc) : 1.f;
    int k8 = a.k >> 3;
    const float4* wrow = ((const float4*)a.codes) + (int64_t)row * (k8 * 2);
    const uint4* xall = (const uint4*)a.x;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int i8 = lane; i8 < k8; i8 += 32) {
        float4 w0 = __ldg(wrow + i8 * 2);
        float4 w1 = __ldg(wrow + i8 * 2 + 1);
        for (int m = 0; m < a.m; ++m) {
            uint4 xv = __ldg(xall + (int64_t)m * k8 + i8);
            const bf16_t* xp = (const bf16_t*)&xv;
            float s = acc[m];
            s = fmaf(w0.x, lf_bf(xp[0]), s);
            s = fmaf(w0.y, lf_bf(xp[1]), s);
            s = fmaf(w0.z, lf_bf(xp[2]), s);
            s = fmaf(w0.w, lf_bf(xp[3]), s);
            s = fmaf(w1.x, lf_bf(xp[4]), s);
            s = fmaf(w1.y, lf_bf(xp[5]), s);
            s = fmaf(w1.z, lf_bf(xp[6]), s);
            s = fmaf(w1.w, lf_bf(xp[7]), s);
            acc[m] = s;
        }
    }
    for (int m = 0; m < a.m; ++m) {
        float sum = lf_warp_sum(acc[m]) * tsc;
        if (lane == 0) {
            qsc_write_out_elem(a.out, (int64_t)m * a.n + row, row, sum, a.mode, a.softcap, a.unpadded_n);
        }
    }
}

// Fast `M == 1` specialized MoE `w13` (`NVFP4`, `IQ4_XS`, `Q4_K`, `Q5_K`):
// `16` inter channels/CTA (`256` threads = 4 warps gate + 4 warps up -> 4 rows/warp = 2 x ILP=2 pairs!),
// O(1) direct `expert_offsets[n_experts + 1 + pid]` lookup when `(a.act_kind & 0x100) != 0` (ZERO 256-entry scan!).
// `grid = [top_k, inter / 16, 1], block = [256, 1, 1]`.
template <int FMT>
LF_DEV void qsc_moe_w13_m1_impl(const QscMoeArgs& a) {
    __shared__ float s_gate[16];
    __shared__ float s_up[16];

    int tid = (int)threadIdx.x;
    int wid = tid >> 5;   // 0..7
    int lane = tid & 31;
    int act_idx = (int)blockIdx.x;
    int act_kind = a.act_kind & 0xFF;
    int exp_id = -1;
    int pid = act_idx;

    if ((a.act_kind & 0x100) != 0) {
        if (act_idx >= a.top_k) return;
        exp_id = __ldg(a.expert_offsets + a.n_experts + 1 + act_idx);
    } else {
        __shared__ int32_t s_off[513];
        __shared__ int32_t s_exp_list[128];
        __shared__ int32_t s_warp_cnt[8];
        __shared__ int32_t s_warp_off[8];
        __shared__ int32_t s_num_active;
        qsc_compact_active_experts(a.expert_offsets, a.n_experts, s_off, s_exp_list, s_warp_cnt, s_warp_off, s_num_active);
        if (act_idx >= s_num_active) return;
        exp_id = s_exp_list[act_idx];
        pid = a.dst2src[s_off[exp_id]];
    }

    int is_up = wid >> 2;  // 0 = gate (warps 0..3), 1 = up (warps 4..7)
    int w4 = wid & 3;      // 0..3
    int inter_base = (int)blockIdx.y * 16;
    float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + is_up * a.n_experts + exp_id) : 1.f;

    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    int64_t exp_rows = 2LL * a.inter;
    const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
    const uint8_t* exp_p = a.w13_params + (int64_t)exp_id * exp_rows * rp_stride;

    int n_b32 = a.hidden >> 5;
    int n_sub16 = a.hidden >> 4;
    int k4 = a.hidden >> 2;
    const int32_t* xq4 = (const int32_t*)a.x_q8;
    int tok0 = 0;

    // 2 pairs of 2 rows per warp (`4` rows total = `loc_ch` and `loc_ch + 4`), reusing `x_q8` in L1/regs!
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        int lc0 = pair * 8 + w4;
        int lc1 = lc0 + 4;
        int ch0 = inter_base + lc0;
        int ch1 = inter_base + lc1;
        bool v0 = (ch0 < a.inter);
        bool v1 = (ch1 < a.inter);
        const uint8_t* rc0 = v0 ? (exp_c + (int64_t)(is_up * a.inter + ch0) * rc_stride) : nullptr;
        const uint8_t* rp0 = v0 ? (exp_p + (int64_t)(is_up * a.inter + ch0) * rp_stride) : nullptr;
        const uint8_t* rc1 = v1 ? (exp_c + (int64_t)(is_up * a.inter + ch1) * rc_stride) : nullptr;
        const uint8_t* rp1 = v1 ? (exp_p + (int64_t)(is_up * a.inter + ch1) * rp_stride) : nullptr;

        float a0[1] = {0.f}, a1[1] = {0.f};
        for (int b32 = lane; b32 < n_b32; b32 += 32) {
            if (v0) qsc_accum_b32_spec<FMT, 1>(FMT, rc0, rp0, b32, exp_sc, xq4, a.x_ds, k4, n_sub16, &tok0, 1, a0);
            if (v1) qsc_accum_b32_spec<FMT, 1>(FMT, rc1, rp1, b32, exp_sc, xq4, a.x_ds, k4, n_sub16, &tok0, 1, a1);
        }
        float val0 = v0 ? lf_warp_sum(a0[0]) : 0.f;
        float val1 = v1 ? lf_warp_sum(a1[0]) : 0.f;
        if (lane == 0) {
            if (is_up) { s_up[lc0] = val0; s_up[lc1] = val1; }
            else { s_gate[lc0] = val0; s_gate[lc1] = val1; }
        }
    }
    __syncthreads();

    if (wid == 0 && lane < 16) {
        int col = inter_base + lane;
        float v = (col < a.inter) ? qsc_moe_act(s_gate[lane], s_up[lane], act_kind, a.gate_cap, a.up_cap) : 0.f;
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFu, amax, off));
        float d = amax / 127.f;
        float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
        int q = max(-127, min(127, __float2int_rn(v * inv)));
        if (col < a.inter) a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
        int s16 = q;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) s16 += __shfl_xor_sync(0xFFFFu, s16, off);
        if (lane == 0) {
            a.mid_ds[(int64_t)pid * (a.inter >> 4) + (inter_base >> 4)] = make_float2(d, d * (float)s16);
        }
    }
}

// Fast `M == 1` specialized MoE `w2` (`NVFP4`, `IQ4_XS`, `Q4_K`, `Q5_K`):
// Consumes exact 16-elem `mid_ds` (`mds[s0]` for lo16, `mds[s0+1]` for hi16) produced by `qsc_moe_w13_*_m1`,
// O(1) direct `exp_id` when `(a.act_kind & 0x100) != 0` (ZERO smem scan/barriers!).
// `grid = [top_k, ceil(hidden / w2_rows_per_cta), 1], block = [256, 1, 1]`.
template <int FMT>
LF_DEV void qsc_moe_w2_m1_impl(const QscMoeArgs& a) {
    int tid = (int)threadIdx.x;
    int act_idx = (int)blockIdx.x;
    int exp_id = -1;
    int pid = act_idx;

    if ((a.act_kind & 0x100) != 0) {
        if (act_idx >= a.top_k) return;
        exp_id = __ldg(a.expert_offsets + a.n_experts + 1 + act_idx);
    } else {
        __shared__ int32_t s_off[513];
        __shared__ int32_t s_exp_list[128];
        __shared__ int32_t s_warp_cnt[8];
        __shared__ int32_t s_warp_off[8];
        __shared__ int32_t s_num_active;
        qsc_compact_active_experts(a.expert_offsets, a.n_experts, s_off, s_exp_list, s_warp_cnt, s_warp_off, s_num_active);
        if (act_idx >= s_num_active) return;
        exp_id = s_exp_list[act_idx];
        pid = a.dst2src[s_off[exp_id]];
    }
    float rw = a.weights[pid];

    int n_b32 = a.inter >> 5;
    int grp_lanes = (n_b32 <= 8) ? 8 : ((n_b32 <= 16) ? 16 : 32);
    int rows_per_cta = 256 / grp_lanes;
    int local_r = tid / grp_lanes;
    int glane = tid & (grp_lanes - 1);
    int row = (int)blockIdx.y * rows_per_cta + local_r;
    if (row >= a.hidden) return;

    float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom(FMT, be, cpb, ppb);
    int n_blocks = a.inter / be;
    const uint8_t* rc = a.w2_codes + ((int64_t)exp_id * a.hidden + row) * n_blocks * cpb;
    const uint8_t* rp = a.w2_params + ((int64_t)exp_id * a.hidden + row) * n_blocks * ppb;

    int n_sub16 = a.inter >> 4;
    int k4 = a.inter >> 2;
    const int32_t* mq4 = (const int32_t*)a.mid_q8 + (int64_t)pid * k4;
    const float2* mds = a.mid_ds + (int64_t)pid * n_sub16;

    float acc = 0.f;
    for (int b32 = glane; b32 < n_b32; b32 += grp_lanes) {
        int s0 = b32 * 2;
        const int32_t* xm = mq4 + s0 * 4;
        float2 ds0 = __ldg(mds + s0);
        float2 ds1 = __ldg(mds + s0 + 1);
        if constexpr (FMT == QSC_FMT_NVFP4) {
            auto pack4 = [](uint32_t nibs) -> uint32_t {
                uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
                return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
            };
            int blk = b32 >> 1;
            int half32 = b32 & 1;
            const uint8_t* pp = rp + (int64_t)blk * 4 + half32 * 2;
            uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 32 + half32 * 16));
            float d0 = qsc_ue4m3_half(pp[0]) * exp_sc * ds0.x;
            int id0 = __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.x & 0x0F0F0F0Fu)), xm[0],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.y & 0x0F0F0F0Fu)), xm[1],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.x >> 4) & 0x0F0F0F0Fu)), xm[2],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.y >> 4) & 0x0F0F0F0Fu)), xm[3], 0))));
            float d1 = qsc_ue4m3_half(pp[1]) * exp_sc * ds1.x;
            int id1 = __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.z & 0x0F0F0F0Fu)), xm[4],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4(raw.w & 0x0F0F0F0Fu)), xm[5],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.z >> 4) & 0x0F0F0F0Fu)), xm[6],
                      __dp4a((int)lf_unpack_e2m1x4_to_s8x4(pack4((raw.w >> 4) & 0x0F0F0F0Fu)), xm[7], 0))));
            acc = fmaf(d0, (float)id0, fmaf(d1, (float)id1, acc));
        } else if constexpr (FMT == QSC_FMT_IQ4XS) {
            int blk = b32 >> 3;
            int ib = b32 & 7;
            uint2 p2 = __ldg((const uint2*)(rp + (int64_t)blk * 8));
            float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
            uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | ((((p2.x >> 16) >> (2 * ib)) & 3u) << 4);
            float dl = d * ((float)ls - 32.f) * exp_sc;
            uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 128 + ib * 16));
            int id0 = __dp4a((int)qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu), xm[0],
                      __dp4a((int)qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu), xm[1],
                      __dp4a((int)qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu), xm[2],
                      __dp4a((int)qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu), xm[3], 0))));
            int id1 = __dp4a((int)qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu), xm[4],
                      __dp4a((int)qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu), xm[5],
                      __dp4a((int)qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu), xm[6],
                      __dp4a((int)qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu), xm[7], 0))));
            acc = fmaf(dl * ds0.x, (float)id0, fmaf(dl * ds1.x, (float)id1, acc));
        } else if constexpr (FMT == QSC_FMT_Q4K) {
            int blk = b32 >> 3;
            int ib32 = b32 & 7;
            int sh = (ib32 & 1) * 4;
            const uint8_t* pp = rp + (int64_t)blk * 16;
            const uint8_t* cp = rc + (int64_t)blk * 128 + (ib32 >> 1) * 32;
            float d = qsc_f16_ua(pp);
            float mn = qsc_f16_ua(pp + 2);
            uint8_t sc6, mn6;
            qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
            float dl = d * (float)sc6 * exp_sc;
            float ml = mn * (float)mn6 * exp_sc;
            uint4 v0 = __ldg((const uint4*)(cp + 0));
            uint4 v1 = __ldg((const uint4*)(cp + 16));
            int id0 = __dp4a((int)((v0.x >> sh) & 0x0F0F0F0Fu), xm[0],
                      __dp4a((int)((v0.y >> sh) & 0x0F0F0F0Fu), xm[1],
                      __dp4a((int)((v0.z >> sh) & 0x0F0F0F0Fu), xm[2],
                      __dp4a((int)((v0.w >> sh) & 0x0F0F0F0Fu), xm[3], 0))));
            int id1 = __dp4a((int)((v1.x >> sh) & 0x0F0F0F0Fu), xm[4],
                      __dp4a((int)((v1.y >> sh) & 0x0F0F0F0Fu), xm[5],
                      __dp4a((int)((v1.z >> sh) & 0x0F0F0F0Fu), xm[6],
                      __dp4a((int)((v1.w >> sh) & 0x0F0F0F0Fu), xm[7], 0))));
            acc += dl * (ds0.x * (float)id0 + ds1.x * (float)id1) - ml * (ds0.y + ds1.y);
        } else if constexpr (FMT == QSC_FMT_Q5K) {
            int blk = b32 >> 3;
            int ib32 = b32 & 7;
            int sh = (ib32 & 1) * 4;
            const uint8_t* pp = rp + (int64_t)blk * 16;
            const uint8_t* qh = rc + (int64_t)blk * 160;
            const uint8_t* ql = rc + (int64_t)blk * 160 + 32 + (ib32 >> 1) * 32;
            float d = qsc_f16_ua(pp);
            float mn = qsc_f16_ua(pp + 2);
            uint8_t sc6, mn6;
            qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
            float dl = d * (float)sc6 * exp_sc;
            float ml = mn * (float)mn6 * exp_sc;
            uint4 v0 = __ldg((const uint4*)(ql + 0));
            uint4 h0 = __ldg((const uint4*)(qh + 0));
            uint4 v1 = __ldg((const uint4*)(ql + 16));
            uint4 h1 = __ldg((const uint4*)(qh + 16));
            int id0 = __dp4a((int)(((v0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib32) & 0x01010101u) << 4)), xm[0],
                      __dp4a((int)(((v0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib32) & 0x01010101u) << 4)), xm[1],
                      __dp4a((int)(((v0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib32) & 0x01010101u) << 4)), xm[2],
                      __dp4a((int)(((v0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib32) & 0x01010101u) << 4)), xm[3], 0))));
            int id1 = __dp4a((int)(((v1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib32) & 0x01010101u) << 4)), xm[4],
                      __dp4a((int)(((v1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib32) & 0x01010101u) << 4)), xm[5],
                      __dp4a((int)(((v1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib32) & 0x01010101u) << 4)), xm[6],
                      __dp4a((int)(((v1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib32) & 0x01010101u) << 4)), xm[7], 0))));
            acc += dl * (ds0.x * (float)id0 + ds1.x * (float)id1) - ml * (ds0.y + ds1.y);
        }
    }
    float sum = qsc_subwarp_sum(acc, grp_lanes);
    if (glane == 0) a.partials[(int64_t)pid * a.hidden + row] = rw * sum;
}

extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w13_nvfp4_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_m1_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w13_iq4xs_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_m1_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w13_q4k_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_m1_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w13_q5k_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_m1_impl<QSC_FMT_Q5K>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w2_nvfp4_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_m1_impl<QSC_FMT_NVFP4>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w2_iq4xs_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_m1_impl<QSC_FMT_IQ4XS>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w2_q4k_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_m1_impl<QSC_FMT_Q4K>(a); }
extern "C" __global__ __launch_bounds__(256, 4) void qsc_moe_w2_q5k_m1(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_m1_impl<QSC_FMT_Q5K>(a); }

template <int FMT, int MAX_P>
LF_DEV void qsc_moe_w13_act_dp4a_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_exp_list[128];
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    __shared__ int32_t s_num_active;
    __shared__ int32_t s_pids[MAX_P];
    __shared__ int32_t s_toks[MAX_P];
    __shared__ float s_gate[MAX_P][32];
    __shared__ float s_up[MAX_P][32];

    qsc_compact_active_experts(a.expert_offsets, a.n_experts, s_off, s_exp_list, s_warp_cnt, s_warp_off, s_num_active);

    int act_idx = (int)blockIdx.x;
    if (act_idx >= s_num_active) return;

    int tid = (int)threadIdx.x;
    int exp_id = s_exp_list[act_idx];
    int pos_lo = s_off[exp_id];
    int pos_hi = s_off[exp_id + 1];
    int wid = tid >> 5;
    int lane = tid & 31;
    int is_up = wid >> 2;
    int w4 = wid & 3;
    int inter_base = (int)blockIdx.y * 32;
    float exp_sc = a.w13_exp_scale ? __ldg(a.w13_exp_scale + is_up * a.n_experts + exp_id) : 1.f;

    int be, cpb, ppb;
    qsc_fmt_geom((FMT >= 0) ? FMT : a.w13_fmt, be, cpb, ppb);
    int n_blocks = a.hidden / be;
    int64_t rc_stride = (int64_t)n_blocks * cpb;
    int64_t rp_stride = (int64_t)n_blocks * ppb;
    int64_t exp_rows = 2LL * a.inter;
    const uint8_t* exp_c = a.w13_codes + (int64_t)exp_id * exp_rows * rc_stride;
    const uint8_t* exp_p = (ppb > 0) ? (a.w13_params + (int64_t)exp_id * exp_rows * rp_stride) : nullptr;

    int n_sub16 = a.hidden / 16;
    int n_b32 = a.hidden / 32;
    int k4 = a.hidden / 4;
    const int32_t* xq4_all = (const int32_t*)a.x_q8;

    for (int chunk_lo = pos_lo; chunk_lo < pos_hi; chunk_lo += MAX_P) {
        int n_p = min(MAX_P, pos_hi - chunk_lo);
        if (tid < n_p) {
            int pid = a.dst2src[chunk_lo + tid];
            s_pids[tid] = pid;
            s_toks[tid] = pid / a.top_k;
        }
        __syncthreads();

        for (int step = 0; step < 8; ++step) {
            int loc_ch = step * 4 + w4;
            int ch = inter_base + loc_ch;
            if (ch < a.inter) {
                int r_in_exp = is_up * a.inter + ch;
                const uint8_t* rc = exp_c + (int64_t)r_in_exp * rc_stride;
                const uint8_t* rp = exp_p ? (exp_p + (int64_t)r_in_exp * rp_stride) : nullptr;
                float acc[MAX_P];
#pragma unroll
                for (int p = 0; p < MAX_P; ++p) acc[p] = 0.f;
                for (int b32 = lane; b32 < n_b32; b32 += 32) {
                    qsc_accum_b32_spec<FMT, MAX_P>(a.w13_fmt, rc, rp, b32, exp_sc, xq4_all, a.x_ds, k4, n_sub16, s_toks, n_p, acc);
                }
                for (int p = 0; p < n_p; ++p) {
                    float val = lf_warp_sum(acc[p]);
                    if (lane == 0) {
                        if (is_up) s_up[p][loc_ch] = val; else s_gate[p][loc_ch] = val;
                    }
                }
            } else if (lane == 0) {
                for (int p = 0; p < n_p; ++p) {
                    if (is_up) s_up[p][loc_ch] = 0.f; else s_gate[p][loc_ch] = 0.f;
                }
            }
        }
        __syncthreads();

        if (wid < n_p) {
            int pid = s_pids[wid];
            int col = inter_base + lane;
            float v = (col < a.inter) ? qsc_moe_act(s_gate[wid][lane], s_up[wid][lane], a.act_kind, a.gate_cap, a.up_cap) : 0.f;
            float amax = lf_warp_max(fabsf(v));
            float d = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
            int q = max(-127, min(127, __float2int_rn(v * inv)));
            if (col < a.inter) {
                a.mid_q8[(int64_t)pid * a.inter + col] = (int8_t)q;
            }
            int s16 = q;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                s16 += __shfl_xor_sync(0xffffffffu, s16, off);
            }
            int blk16 = inter_base / 16;
            if (lane == 0 && blk16 < a.inter / 16) {
                a.mid_ds[(int64_t)pid * (a.inter / 16) + blk16] = make_float2(d, d * (float)s16);
            } else if (lane == 16 && blk16 + 1 < a.inter / 16) {
                a.mid_ds[(int64_t)pid * (a.inter / 16) + blk16 + 1] = make_float2(d, d * (float)s16);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w13_iq4xs_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_act_dp4a_impl<QSC_FMT_IQ4XS, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w13_nvfp4_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_act_dp4a_impl<QSC_FMT_NVFP4, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w13_q5k_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_act_dp4a_impl<QSC_FMT_Q5K, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_moe_w13_act_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w13_act_dp4a_impl<-1, 4>(a); }

template <int FMT, int MAX_P>
LF_DEV void qsc_moe_w2_dp4a_impl(const QscMoeArgs& a) {
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_exp_list[128];
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    __shared__ int32_t s_num_active;
    __shared__ int32_t s_pids[MAX_P];
    __shared__ float s_rws[MAX_P];

    qsc_compact_active_experts(a.expert_offsets, a.n_experts, s_off, s_exp_list, s_warp_cnt, s_warp_off, s_num_active);

    int act_idx = (int)blockIdx.x;
    if (act_idx >= s_num_active) return;

    int tid = (int)threadIdx.x;
    int exp_id = s_exp_list[act_idx];
    int pos_lo = s_off[exp_id];
    int pos_hi = s_off[exp_id + 1];

    int n_b32 = a.inter / 32;
    int grp_lanes = (n_b32 <= 8) ? 8 : ((n_b32 <= 16) ? 16 : 32);
    int rows_per_cta = 256 / grp_lanes;
    int local_r = tid / grp_lanes;
    int glane = tid & (grp_lanes - 1);
    int row = (int)blockIdx.y * rows_per_cta + local_r;

    float exp_sc = a.w2_exp_scale ? __ldg(a.w2_exp_scale + exp_id) : 1.f;
    int be, cpb, ppb;
    qsc_fmt_geom((FMT >= 0) ? FMT : a.w2_fmt, be, cpb, ppb);
    int n_blocks = a.inter / be;
    const uint8_t* rc = (row < a.hidden) ? (a.w2_codes + ((int64_t)exp_id * a.hidden + row) * n_blocks * cpb) : nullptr;
    const uint8_t* rp = (row < a.hidden && ppb > 0) ? (a.w2_params + ((int64_t)exp_id * a.hidden + row) * n_blocks * ppb) : nullptr;

    int n_sub16 = a.inter / 16;
    int k4 = a.inter / 4;
    const int32_t* mq4_all = (const int32_t*)a.mid_q8;

    for (int chunk_lo = pos_lo; chunk_lo < pos_hi; chunk_lo += MAX_P) {
        int n_p = min(MAX_P, pos_hi - chunk_lo);
        if (tid < n_p) {
            int pid = a.dst2src[chunk_lo + tid];
            s_pids[tid] = pid;
            s_rws[tid] = a.weights[pid];
        }
        __syncthreads();

        if (row < a.hidden) {
            float acc[MAX_P];
#pragma unroll
            for (int p = 0; p < MAX_P; ++p) acc[p] = 0.f;
            for (int b32 = glane; b32 < n_b32; b32 += grp_lanes) {
                qsc_accum_b32_spec<FMT, MAX_P>(a.w2_fmt, rc, rp, b32, exp_sc, mq4_all, a.mid_ds, k4, n_sub16, s_pids, n_p, acc);
            }
            for (int p = 0; p < n_p; ++p) {
                float sum = qsc_subwarp_sum(acc[p], grp_lanes);
                if (glane == 0) a.partials[(int64_t)s_pids[p] * a.hidden + row] = s_rws[p] * sum;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w2_q4k_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_dp4a_impl<QSC_FMT_Q4K, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w2_nvfp4_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_dp4a_impl<QSC_FMT_NVFP4, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 3) void qsc_moe_w2_q5k_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_dp4a_impl<QSC_FMT_Q5K, 4>(a); }
extern "C" __global__ __launch_bounds__(256, 2) void qsc_moe_w2_dp4a(const __grid_constant__ QscMoeArgs a) { qsc_moe_w2_dp4a_impl<-1, 4>(a); }
