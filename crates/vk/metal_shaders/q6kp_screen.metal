// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon port of `q6kp_screen.comp` (bit-exact planar Q6_K screened lm_head).
// MSL has no integer dot-product intrinsic; `dp4a` is a software equivalent (same lowering SPIRV-Cross emits).
// Spec consts:
//   0: SPEC_OP: 0=REPACK 1=XMETA 2=SCREEN 3=SEED 4=RESCORE 5=FINALIZE 6=FULL_LOGITS
//   1: BATCH_M (1..=4)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 1u
#endif
constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint BATCH_M = SPEC_1;

struct Pc {
    uint n_rows;
    uint k;
    uint lo2_off_u32; // n_rows * (k/256) * 32
    uint pad;
};

constant uint N_SCREEN_WG  = 128u;
constant uint N_RESCORE_WG = 64u;
// Offsets inside b6u (u32 words):
//   [0 .. 4*128*3)           = wg_meta   [M, 128, 3]: (lb_ord, c_ord, c_row)
//   [1536 .. 1536 + 4*4)     = seed_st   [M, 4]     : (thr_bits, seed_ord, seed_row, 0)
//   [1552 .. 1552 + 4*64*2)  = wg_win    [M, 64, 2] : (best_ord, best_row)
constant uint OFF_SEED = 1536u;
constant uint OFF_WIN  = 1552u;

// Sign-extend the i-th byte of a packed word to int32 (i = 0..3).
inline int sext8(uint v, uint i) {
    return int(v << ((3u - i) * 8u)) >> 24;
}

// Software int8x4 dot product (MSL has no dp4a intrinsic).
inline int dp4a(uint a, uint b) {
    return sext8(a, 0u) * sext8(b, 0u) + sext8(a, 1u) * sext8(b, 1u)
         + sext8(a, 2u) * sext8(b, 2u) + sext8(a, 3u) * sext8(b, 3u);
}

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline uint f32_to_ord(float f) {
    uint u = as_type<uint>(f);
    return ((u & 0x80000000u) != 0u) ? ~u : (u ^ 0x80000000u);
}

inline float ord_to_f32(uint o) {
    uint u = ((o & 0x80000000u) != 0u) ? (o ^ 0x80000000u) : ~o;
    return as_type<float>(u);
}

inline bool better_ord(uint oa, uint ra, uint ob, uint rb) {
    return (oa > ob) || (oa == ob && ra < rb);
}


inline uint p8(device const uint* b1u, uint byte_off) {
    return (b1u[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
inline float pi8f(uint v) { return float(int(v) - (int(v & 0x80u) << 1)); }
inline float h16_p(device const uint* b1u, uint byte_off) {
    return float(as_type<half2>(uint(p8(b1u, byte_off) | (p8(b1u, byte_off + 1u) << 8u))).x);
}

// Signed subtract 32 from each of 4 packed 6-bit bytes (0..63 -> -32..31 as int8x4!)
inline uint sub32_4(uint q) {
    uint low5 = q & 0x1F1F1F1Fu;
    uint neg_mask = ((~q) & 0x20202020u); // 0x20 if q < 32 else 0
    uint sign_ext = neg_mask | (neg_mask << 1u) | (neg_mask << 2u); // 0xE0 if q < 32 else 0
    return low5 | sign_ext;
}

// Exact Q6KP dot product for one `(tok, row)` computed cooperatively across one 32-lane warp!
inline float q6kp_warp_exact_dot(device const uint* b0u, device const uint* b1u,
                                 device const int* b2i, device const float* b4f,
                                 constant Pc& pc, uint lane, uint tok, uint row) {
        uint nb = pc.k >> 8u;
        uint n_sub16 = pc.k >> 4u;
        uint hi_base = row * nb * 32u;
        uint lo_base = pc.lo2_off_u32 + row * nb * 16u;
        uint p_base  = row * nb * 18u;
        uint x_base  = tok * (pc.k >> 2u);
        uint xm_base = tok * n_sub16 * 4u;

        uint p = lane & 7u;   // 0..7 -> 2 subblocks of 16
        uint b0 = lane >> 3u; // 0..3
        float acc = 0.0;
        for (uint blk = b0; blk < nb; blk += 4u) {
            uint pb = p_base + blk * 18u;
            float dt = h16_p(b1u, pb + 16u);
            uint s0 = p * 2u;
            uint s1 = s0 + 1u;
            float dw0 = dt * pi8f(p8(b1u, pb + s0));
            float dw1 = dt * pi8f(p8(b1u, pb + s1));

            uint ho = hi_base + blk * 32u + p * 4u;
            uint lo = lo_base + blk * 16u + p * 2u;
            uint hx = b0u[ho + 0u], hy = b0u[ho + 1u], hz = b0u[ho + 2u], hw = b0u[ho + 3u];
            uint lx = b0u[lo + 0u], ly = b0u[lo + 1u];

            uint g0 = blk * 16u + s0;
            uint g1 = g0 + 1u;
            uint x0o = x_base + g0 * 4u;
            uint x1o = x_base + g1 * 4u;
            float dx0 = b4f[xm_base + g0 * 4u];
            float dx1 = b4f[xm_base + g1 * 4u];

            int id0 = dp4a(sub32_4(((hx & 0x0F0F0F0Fu) << 2u) | (lx & 0x03030303u)), uint(b2i[x0o + 0u]));
            id0    += dp4a(sub32_4(((hy & 0x0F0F0F0Fu) << 2u) | ((lx >> 2u) & 0x03030303u)), uint(b2i[x0o + 1u]));
            id0    += dp4a(sub32_4((((hx >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lx >> 4u) & 0x03030303u)), uint(b2i[x0o + 2u]));
            id0    += dp4a(sub32_4((((hy >> 4u) & 0x0F0F0F0Fu) << 2u) | ((lx >> 6u) & 0x03030303u)), uint(b2i[x0o + 3u]));

            int id1 = dp4a(sub32_4(((hz & 0x0F0F0F0Fu) << 2u) | (ly & 0x03030303u)), uint(b2i[x1o + 0u]));
            id1    += dp4a(sub32_4(((hw & 0x0F0F0F0Fu) << 2u) | ((ly >> 2u) & 0x03030303u)), uint(b2i[x1o + 1u]));
            id1    += dp4a(sub32_4((((hz >> 4u) & 0x0F0F0F0Fu) << 2u) | ((ly >> 4u) & 0x03030303u)), uint(b2i[x1o + 2u]));
            id1    += dp4a(sub32_4((((hw >> 4u) & 0x0F0F0F0Fu) << 2u) | ((ly >> 6u) & 0x03030303u)), uint(b2i[x1o + 3u]));

            acc = fma(dw0 * dx0, float(id0), acc);
            acc = fma(dw1 * dx1, float(id1), acc);
        }
        return warp_sum(acc);
}

kernel void main0(
    device uint* b0u [[buffer(0)]],
    device const uint* b1u [[buffer(1)]],
    device int* b2i [[buffer(2)]],
    device const float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device uint* b6u [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    device const uint* b2u = reinterpret_cast<device const uint*>(b2i);
    device uint* b7u = reinterpret_cast<device uint*>(b7f);

    threadgroup uint sm_lb[128];
    threadgroup uint sm_cv[128];
    threadgroup uint sm_cr[128];

    uint wid = tid >> 5u;   // 0..3
    uint lane = tid & 31u;  // 0..31


    // ---- OP 0: One-time GPU repack: raw Q6_K codes (b1u) -> planar hi4 + lo2 (b0u) ----
    // Dispatch: (ceil(n_rows * (k/256) * 16 / 128), 1, 1)
    if (SPEC_OP == 0u) {
        uint nb = pc.k >> 8u;
        uint total_sub16 = pc.n_rows * nb * 16u;
        uint idx = wg_id.x * 128u + tid;
        if (idx >= total_sub16) { return; }

        uint s = idx & 15u;
        uint row_blk = idx >> 4u;
        uint half128 = s >> 3u;
        uint q_grp = (s >> 1u) & 3u;
        uint hi16 = s & 1u;

        uint bc = row_blk * 48u; // 192 B = 48 u32s
        uint ql_o = bc + half128 * 16u + (q_grp & 1u) * 8u + hi16 * 4u;
        uint qh_o = bc + 32u + half128 * 8u + hi16 * 4u;
        uint nib_sh = (q_grp >> 1u) * 4u;
        uint qh_sh = q_grp * 2u;

        uint u0 = ((b1u[ql_o + 0u] >> nib_sh) & 0x0F0F0F0Fu) | (((b1u[qh_o + 0u] >> qh_sh) & 0x03030303u) << 4u);
        uint u1 = ((b1u[ql_o + 1u] >> nib_sh) & 0x0F0F0F0Fu) | (((b1u[qh_o + 1u] >> qh_sh) & 0x03030303u) << 4u);
        uint u2 = ((b1u[ql_o + 2u] >> nib_sh) & 0x0F0F0F0Fu) | (((b1u[qh_o + 2u] >> qh_sh) & 0x03030303u) << 4u);
        uint u3 = ((b1u[ql_o + 3u] >> nib_sh) & 0x0F0F0F0Fu) | (((b1u[qh_o + 3u] >> qh_sh) & 0x03030303u) << 4u);

        uint h0 = (u0 >> 2u) & 0x0F0F0F0Fu;
        uint h1 = (u1 >> 2u) & 0x0F0F0F0Fu;
        uint h2 = (u2 >> 2u) & 0x0F0F0F0Fu;
        uint h3 = (u3 >> 2u) & 0x0F0F0F0Fu;

        uint dst_hi = row_blk * 32u + s * 2u;
        b0u[dst_hi + 0u] = h0 | (h2 << 4u);
        b0u[dst_hi + 1u] = h1 | (h3 << 4u);

        uint lo_out = (u0 & 0x03030303u)
                    | ((u1 & 0x03030303u) << 2u)
                    | ((u2 & 0x03030303u) << 4u)
                    | ((u3 & 0x03030303u) << 6u);
        b0u[pc.lo2_off_u32 + row_blk * 16u + s] = lo_out;
        return;
    }

    // ---- OP 1: XMETA — precompute per-16-elem `(dx, dx*sum16, dx*abs16*1.50015, 0)` from Q8_0 acts! ----
    // Dispatch: (BATCH_M, 1, 1)
    if (SPEC_OP == 1u) {
        uint tok = wg_id.x;
        uint n_sub16 = pc.k >> 4u;
        uint x_base = tok * (pc.k >> 2u);
        uint sa_base = tok * (pc.k >> 5u);
        uint xm_base = tok * n_sub16 * 4u;
        for (uint s = tid; s < n_sub16; s += 128u) {
            float dx = b3f[sa_base + (s >> 1u)];
            int ssum = 0;
            int asum = 0;
            for (uint w = 0u; w < 4u; ++w) {
                int v = b2i[x_base + s * 4u + w];
                int b0 = sext8(uint(v), 0u);
                int b1 = sext8(uint(v), 1u);
                int b2 = sext8(uint(v), 2u);
                int b3 = sext8(uint(v), 3u);
                ssum += b0 + b1 + b2 + b3;
                asum += abs(b0) + abs(b1) + abs(b2) + abs(b3);
            }
            uint mo = xm_base + s * 4u;
            b4f[mo + 0u] = dx;
            b4f[mo + 1u] = dx * float(ssum);
            b4f[mo + 2u] = dx * float(asum) * 1.50015;
            b4f[mo + 3u] = 0.0;
        }
        return;
    }

    // ---- OP 2: SCREEN — persistent 128-WG pass reading ONLY hi4 + params (`69.5%` bytes!) ----
    // Dispatch: (128, 1, 1)
    if (SPEC_OP == 2u) {
        uint wg = wg_id.x;
        uint nb = pc.k >> 8u;
        uint n_sub16 = pc.k >> 4u;
        uint p = lane & 7u;
        uint b0 = lane >> 3u;
        uint warp_stride = N_SCREEN_WG * 4u;

        uint blb[4]; uint bcv[4]; uint bcr[4];
        for (uint t = 0u; t < BATCH_M; ++t) {
            blb[t] = 0u; bcv[t] = 0u; bcr[t] = 0xFFFFFFFFu;
        }

        for (uint row = wg * 4u + wid; row < pc.n_rows; row += warp_stride) {
            uint hi_base = row * nb * 32u;
            uint p_base  = row * nb * 18u;
            float cv0 = 0.0, mv0 = 0.0, cv1 = 0.0, mv1 = 0.0, cv2 = 0.0, mv2 = 0.0, cv3 = 0.0, mv3 = 0.0;

            for (uint blk = b0; blk < nb; blk += 4u) {
                uint pb = p_base + blk * 18u;
                float dt = h16_p(b1u, pb + 16u);
                uint s0 = p * 2u;
                uint s1 = s0 + 1u;
                float dw0 = dt * pi8f(p8(b1u, pb + s0));
                float dw1 = dt * pi8f(p8(b1u, pb + s1));
                float adw0 = abs(dw0);
                float adw1 = abs(dw1);

                uint ho = hi_base + blk * 32u + p * 4u;
                uint hx = b0u[ho + 0u], hy = b0u[ho + 1u], hz = b0u[ho + 2u], hw = b0u[ho + 3u];
                int w00 = int(hx & 0x0F0F0F0Fu);
                int w01 = int(hy & 0x0F0F0F0Fu);
                int w02 = int((hx >> 4u) & 0x0F0F0F0Fu);
                int w03 = int((hy >> 4u) & 0x0F0F0F0Fu);
                int w10 = int(hz & 0x0F0F0F0Fu);
                int w11 = int(hw & 0x0F0F0F0Fu);
                int w12 = int((hz >> 4u) & 0x0F0F0F0Fu);
                int w13 = int((hw >> 4u) & 0x0F0F0F0Fu);

                uint g0 = blk * 16u + s0;
                uint g1 = g0 + 1u;

                #define SCREEN_TOK(T, CV, MV) { \
                    uint xo0 = (T) * (pc.k >> 2u) + g0 * 4u; \
                    uint xo1 = (T) * (pc.k >> 2u) + g1 * 4u; \
                    uint mo0 = ((T) * n_sub16 + g0) * 4u; \
                    uint mo1 = ((T) * n_sub16 + g1) * 4u; \
                    int id0 = dp4a(uint(w00), uint(b2i[xo0 + 0u])) \
                            + dp4a(uint(w01), uint(b2i[xo0 + 1u])) \
                            + dp4a(uint(w02), uint(b2i[xo0 + 2u])) \
                            + dp4a(uint(w03), uint(b2i[xo0 + 3u])); \
                    int id1 = dp4a(uint(w10), uint(b2i[xo1 + 0u])) \
                            + dp4a(uint(w11), uint(b2i[xo1 + 1u])) \
                            + dp4a(uint(w12), uint(b2i[xo1 + 2u])) \
                            + dp4a(uint(w13), uint(b2i[xo1 + 3u])); \
                    CV = fma(dw0, fma(4.0 * b4f[mo0], float(id0), -30.5 * b4f[mo0 + 1u]), CV); \
                    CV = fma(dw1, fma(4.0 * b4f[mo1], float(id1), -30.5 * b4f[mo1 + 1u]), CV); \
                    MV = fma(adw0, b4f[mo0 + 2u], MV); \
                    MV = fma(adw1, b4f[mo1 + 2u], MV); \
                }
                SCREEN_TOK(0u, cv0, mv0)
                if (BATCH_M > 1u) { SCREEN_TOK(1u, cv1, mv1) }
                if (BATCH_M > 2u) { SCREEN_TOK(2u, cv2, mv2) }
                if (BATCH_M > 3u) { SCREEN_TOK(3u, cv3, mv3) }
                #undef SCREEN_TOK
            }

            #define EMIT_ROW(T, CV, MV) { \
                float c = warp_sum(CV); \
                float m = warp_sum(MV) + 1e-4; \
                if (lane == 0u) { \
                    b5f[(T) * pc.n_rows + row] = c + m; \
                    uint olb = f32_to_ord(c - m); \
                    if (olb > blb[T]) { blb[T] = olb; } \
                    uint oc = f32_to_ord(c); \
                    if (better_ord(oc, row, bcv[T], bcr[T])) { bcv[T] = oc; bcr[T] = row; } \
                } \
            }
            EMIT_ROW(0u, cv0, mv0)
            if (BATCH_M > 1u) { EMIT_ROW(1u, cv1, mv1) }
            if (BATCH_M > 2u) { EMIT_ROW(2u, cv2, mv2) }
            if (BATCH_M > 3u) { EMIT_ROW(3u, cv3, mv3) }
            #undef EMIT_ROW
        }

        for (uint t = 0u; t < BATCH_M; ++t) {
            if (lane == 0u) {
                sm_lb[wid] = blb[t];
                sm_cv[wid] = bcv[t];
                sm_cr[wid] = bcr[t];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                uint glb = sm_lb[0], gcv = sm_cv[0], gcr = sm_cr[0];
                for (uint w = 1u; w < 4u; ++w) {
                    if (sm_lb[w] > glb) { glb = sm_lb[w]; }
                    if (better_ord(sm_cv[w], sm_cr[w], gcv, gcr)) { gcv = sm_cv[w]; gcr = sm_cr[w]; }
                }
                uint mo = (t * N_SCREEN_WG + wg) * 3u;
                b6u[mo + 0u] = glb;
                b6u[mo + 1u] = gcv;
                b6u[mo + 2u] = gcr;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // ---- OP 3: SEED — reduce 128 wg_meta -> exact dot(seed_row) -> thr = max(best_lb, ex) ----
    // Dispatch: (BATCH_M, 1, 1)
    if (SPEC_OP == 3u) {
        uint tok = wg_id.x;
        uint mo = (tok * N_SCREEN_WG + tid) * 3u;
        sm_lb[tid] = b6u[mo + 0u];
        sm_cv[tid] = b6u[mo + 1u];
        sm_cr[tid] = b6u[mo + 2u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 64u; step > 0u; step >>= 1u) {
            if (tid < step) {
                if (sm_lb[tid + step] > sm_lb[tid]) { sm_lb[tid] = sm_lb[tid + step]; }
                if (better_ord(sm_cv[tid + step], sm_cr[tid + step], sm_cv[tid], sm_cr[tid])) {
                    sm_cv[tid] = sm_cv[tid + step];
                    sm_cr[tid] = sm_cr[tid + step];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (wid == 0u) {
            uint seed_row = sm_cr[0];
            if (seed_row >= pc.n_rows) { seed_row = 0u; }
            float ex = q6kp_warp_exact_dot(b0u, b1u, b2i, b4f, pc, lane, tok, seed_row);
            if (lane == 0u) {
                float lb_v = ord_to_f32(sm_lb[0]);
                float thr = max(lb_v, ex);
                uint so = OFF_SEED + tok * 4u;
                b6u[so + 0u] = as_type<uint>(thr);
                b6u[so + 1u] = f32_to_ord(ex);
                b6u[so + 2u] = seed_row;
                b6u[so + 3u] = 0u;
            }
        }
        return;
    }

    // ---- OP 4: RESCORE — persistent 64-WG scan of upper[tok, r] >= thr -> exact hi4+lo2 dot! ----
    // Dispatch: (64, BATCH_M, 1)
    if (SPEC_OP == 4u) {
        uint wg = wg_id.x;
        uint tok = wg_id.y;
        float thr = as_type<float>(b6u[OFF_SEED + tok * 4u]);
        uint up_base = tok * pc.n_rows;
        uint warp_id = wg * 4u + wid;
        uint n_warps = N_RESCORE_WG * 4u;

        uint best_o = 0u;
        uint best_r = 0xFFFFFFFFu;
        for (uint base = warp_id * 32u; base < pc.n_rows; base += n_warps * 32u) {
            uint r = base + lane;
            bool surv = (r < pc.n_rows) && (b5f[up_base + r] >= thr);
            uint mask = surv ? (1u << lane) : 0u;
            for (uint off = 16u; off > 0u; off >>= 1u) { mask |= simd_shuffle_xor(mask, off); }
            while (mask != 0u) {
                uint b = ctz(mask);
                mask &= (mask - 1u);
                uint sr = base + b;
                float ex = q6kp_warp_exact_dot(b0u, b1u, b2i, b4f, pc, lane, tok, sr);
                if (lane == 0u) {
                    uint oe = f32_to_ord(ex);
                    if (better_ord(oe, sr, best_o, best_r)) {
                        best_o = oe;
                        best_r = sr;
                    }
                }
            }
        }
        if (lane == 0u) {
            sm_cv[wid] = best_o;
            sm_cr[wid] = best_r;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bo = sm_cv[0], br = sm_cr[0];
            for (uint w = 1u; w < 4u; ++w) {
                if (better_ord(sm_cv[w], sm_cr[w], bo, br)) { bo = sm_cv[w]; br = sm_cr[w]; }
            }
            uint wo = OFF_WIN + (tok * N_RESCORE_WG + wg) * 2u;
            b6u[wo + 0u] = bo;
            b6u[wo + 1u] = br;
        }
        return;
    }

    // ---- OP 5: FINALIZE — reduce 64 wg_win + seed_st -> exact lowest-row argmax -> b7u[tok] ----
    // Dispatch: (BATCH_M, 1, 1)
    if (SPEC_OP == 5u) {
        uint tok = wg_id.x;
        if (tid < N_RESCORE_WG) {
            uint wo = OFF_WIN + (tok * N_RESCORE_WG + tid) * 2u;
            sm_cv[tid] = b6u[wo + 0u];
            sm_cr[tid] = b6u[wo + 1u];
        } else if (tid == N_RESCORE_WG) {
            uint so = OFF_SEED + tok * 4u;
            sm_cv[tid] = b6u[so + 1u];
            sm_cr[tid] = b6u[so + 2u];
        } else {
            sm_cv[tid] = 0u;
            sm_cr[tid] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint step = 64u; step > 0u; step >>= 1u) {
            if (tid < step) {
                if (better_ord(sm_cv[tid + step], sm_cr[tid + step], sm_cv[tid], sm_cr[tid])) {
                    sm_cv[tid] = sm_cv[tid + step];
                    sm_cr[tid] = sm_cr[tid + step];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) {
            b7u[tok] = sm_cr[0];
        }
        return;
    }

    // ---- OP 6: FULL_LOGITS — exact full-vocab Q6KP GEMV (`M = 1..4`) for eval_logits / sampling! ----
    // Dispatch: (ceil(n_rows / 4), 1, 1)
    if (SPEC_OP == 6u) {
        uint row = wg_id.x * 4u + wid;
        if (row >= pc.n_rows) { return; }
        for (uint t = 0u; t < BATCH_M; ++t) {
            float v = q6kp_warp_exact_dot(b0u, b1u, b2i, b4f, pc, lane, t, row);
            if (lane == 0u) {
                b7f[t * pc.n_rows + row] = v;
            }
        }
        return;
    }
}
