// Apple10+ Metal 4 NAX FlashAttention / Split-KV Tree-Masked FlashDecoding kernels for Glimmer 1.5
// (Target GQA-16 32Q/2KV & DFlash-2 Draft GQA-4 32Q/8KV, D=128, FP16 and Q8_0 KV).
//
// Zero-copy FP16 KV (KV_Q8 == 0) 4-simdgroup 128-token/step NAX architecture:
// - Q staged once in threadgroup half q_smem[ATTN_M][128] (4-8 KiB).
// - K and V are read DIRECTLY from device half KV cache via 2D strided Metal tensors (0 B K/V SLM!).
// - Each of 4 SGs computes Q@K^T over its own 32-token KV block (128 KV tokens per super-step).
// - Softmax weights written to threadgroup half p_smem[4][ATTN_M][32] (4-8 KiB).
// - Each of 4 SGs owns 32 output dims of D=128 (single acc cooperative tensor -> zero spills!).
// - Rare ring-wrap, partial-tail (<32), tree (flags=2), and segmented suffix (flags=1) tokens use an
//   exact zero-SLM scalar pass over q_smem + cache directly into row_m/row_l/acc.
//
// Fused (token, head-in-group) Q tiling, MatmulLaneQuads row-reduction shuffles, 4-SG 128-token
// super-steps, and L2-friendly (q_tile, kv_head, split) grid ordering adapted from Splash 1.9.3
// (Apache-2.0; see NOTICE).
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define ATTN_HAS_MPP 1
#else
#define ATTN_HAS_MPP 0
#endif

using namespace metal;

struct AttnFrame { uint pos, n, flags, n_segs; };
struct AttnParams { uint k, m, ring, window; float eps, theta, scale, cap; };

#ifndef ATTN_OP
#define ATTN_OP 0
#endif
#ifndef KV_Q8
#define KV_Q8 0
#endif
#ifndef ATTN_GQA
#define ATTN_GQA 16
#endif
#ifndef ATTN_M
#define ATTN_M 32
#endif
#ifndef ATTN_LOCAL
#define ATTN_LOCAL 1
#endif
#ifndef ATTN_SPLITS
#define ATTN_SPLITS 1
#endif
#ifndef ATTN_GATED
#define ATTN_GATED 1
#endif
#ifndef ATTN_BATCHED
#define ATTN_BATCHED 0
#endif
#ifndef KV_PAGED
#define KV_PAGED 0
#endif

struct BatchTile {
    uint row0;
    uint tile_n;
    uint slot_pos;
    uint slot_row0;
    uint slot_n;
    uint swa_base;
    uint glob_base;
    uint flags;
};

constexpr constant uint BATCH_ROWS_OFF = 0u;
constexpr constant uint BATCH_ANC_OFF = 4096u;
constexpr constant uint BATCH_TILES_OFF = 5120u;

#if (ATTN_OP == 0 || ATTN_OP == 2 || ATTN_OP == 3) && ATTN_HAS_MPP

inline float attn_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));
    return max(v, simd_shuffle_xor(v, 8u));
}

inline float attn_row_sum(float v) {
    v += simd_shuffle_xor(v, 1u);
    return v + simd_shuffle_xor(v, 8u);
}

inline uint attn_window_begin(uint pos, uint window) {
    return (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
}

inline uint attn_phys(uint j, uint kv_base, uint ring, uint window) {
#if ATTN_BATCHED
    return kv_base + ((window != 0u) ? (j % ring) : j);
#else
    return j % ring;
#endif
}
#endif

#if ATTN_OP == 0 && ATTN_HAS_MPP

#if KV_Q8 == 0 || KV_PAGED == 1
// ============================================================================
// FP16 / Paged-INT8 KV Zero-Copy 128-token/step NAX FlashAttention / Split-KV FlashDecoding
// Total SLM: ~24.9 KiB FP16 / ~17.5 KiB INT8 (ATTN_M=32) or ~16.5 / ~10.9 KiB (ATTN_M=16).
// Threads/TG: 128 (4 simdgroups).
// Grid:
//   tg.x = q_tile (0 .. ceil(f.n / TOKS_PER_TG) - 1)
//   tg.y = kv_head + split * kv_heads
// ============================================================================
kernel void main0(
    device const float *q [[buffer(0)]],
#if KV_Q8
    device int8_t *cache_b [[buffer(1)]],
#else
    device half *cache_h [[buffer(1)]],
#endif
#if ATTN_SPLITS > 1
    device float *p_out [[buffer(2)]],
    device float2 *p_stats [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
#else
    device const float *gate [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
#endif
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint TOKS_PER_TG = ATTN_M / ATTN_GQA;
    constexpr uint OWN_ROWS = ATTN_M / 8u; // 2 for M=16, 4 for M=32
    constexpr float SCORE_SCALE = 0.08838834764831845f * 1.4426950408889634f; // rsqrt(128) * log2(e)

    uint tid = uint(sg) * 32u + uint(lane);
    uint q_tile = tg.x;
    uint kv_heads = p.m;
    uint heads = p.k;
    uint kvh = tg.y % kv_heads;
    uint split = tg.y / kv_heads;
#if ATTN_BATCHED
    device const uint4 *brows = reinterpret_cast<device const uint4 *>(batch_meta + BATCH_ROWS_OFF);
    device const uint *banc = batch_meta + BATCH_ANC_OFF;
    device const BatchTile *btiles = reinterpret_cast<device const BatchTile *>(batch_meta + BATCH_TILES_OFF);
    BatchTile bt = btiles[q_tile];
    uint q_row0 = bt.row0;
    uint tile_n = bt.tile_n;
    uint slot_pos = bt.slot_pos;
    uint slot_row0 = bt.slot_row0;
    uint slot_n = bt.slot_n;
    uint kv_base = (p.window != 0u) ? bt.swa_base : bt.glob_base;
    uint tg_tok0 = q_row0 - slot_row0;
    uint tg_tok_end = tg_tok0 + tile_n;
    bool is_seg = false;
    bool is_tree = (ATTN_GQA == 16u) && (bt.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return brows[slot_row0 + local_t].x; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return banc[slot_row0 + local_t]; };
#else
    uint tg_tok0 = q_tile * TOKS_PER_TG;
    if (tg_tok0 >= f.n) return;
    uint tg_tok_end = min(tg_tok0 + TOKS_PER_TG, f.n);
    uint q_row0 = tg_tok0;
    uint tile_n = tg_tok_end - tg_tok0;
    uint slot_pos = f.pos;
    uint slot_row0 = 0u;
    uint slot_n = f.n;
    uint kv_base = 0u;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    bool is_seg = (ATTN_GQA == 16u) && (f.flags == 1u);
    bool is_tree = (ATTN_GQA == 16u) && (f.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[8u + local_t]; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[264u + local_t]; };
#endif
    bool non_causal = (p.scale != 0.0f);

    // Compute history range [kv_begin, kv_end).
    // For segmented (ATTN_M==16, 1 token/TG): history is [begin, min(pos+1, slot_pos)), suffix is [slot_pos, pos+1).
    // For tree (flags==2): history is [min_begin, slot_pos), tree is 0..slot_n at phys = slot_pos + c.
    uint kv_begin = 0xFFFFFFFFu;
    uint kv_end = 0u;
    uint seg0 = 0u;
    uint seg_pos = 0u;
    if (is_seg) {
        seg_pos = row_pos_at(tg_tok0);
        seg0 = row_anc_at(tg_tok0);
        kv_begin = attn_window_begin(seg_pos, p.window);
        kv_end = seg_pos + 1u;
    } else if (is_tree) {
        for (uint t = tg_tok0; t < tg_tok_end; ++t) {
            kv_begin = min(kv_begin, attn_window_begin(row_pos_at(t), p.window));
        }
        kv_end = slot_pos;
    } else if (non_causal) {
        kv_begin = attn_window_begin(slot_pos + tg_tok0, p.window);
        kv_end = slot_pos + slot_n;
    } else {
        kv_begin = attn_window_begin(slot_pos + tg_tok0, p.window);
        kv_end = slot_pos + tg_tok_end;
    }

#if KV_PAGED
    uint kv_begin_loop = kv_begin & ~31u;
#else
    uint kv_begin_loop = kv_begin;
#endif
    uint total_hist = (kv_end > kv_begin_loop) ? (kv_end - kv_begin_loop) : 0u;
    // Partition history into 128-token super-steps across SPLITS.
    uint total_super = (total_hist + 127u) >> 7u;
    uint super_per_split = (total_super + ATTN_SPLITS - 1u) / ATTN_SPLITS;
    uint sb_start = split * super_per_split;
    uint sb_end = min(sb_start + super_per_split, total_super);
    bool do_tree_blk = is_tree && (split == 0u);

#if ATTN_SPLITS > 1
    if (sb_start >= sb_end && !do_tree_blk) {
        if (tid < ATTN_M) {
            uint dt = tid / ATTN_GQA;
            if (dt < tile_n) {
                uint tok = q_row0 + dt;
                uint qh = kvh * ATTN_GQA + (tid % ATTN_GQA);
                ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
                p_stats[st_idx] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }
#endif

#if KV_Q8
    threadgroup int8_t q_smem[ATTN_M][128];
    threadgroup float q_scale[ATTN_M];
    threadgroup int8_t p_smem[4][ATTN_M][32];
    threadgroup float p_sc[4][ATTN_M];
    threadgroup int8_t cross_kv[32][128];
    threadgroup half cross_ks[32];
    threadgroup half cross_vs[32];
#else
    threadgroup half q_smem[ATTN_M][128];
    threadgroup half p_smem[4][ATTN_M][32];
    threadgroup half cross_kv[32][128]; // 8 KiB zero-padded staging for partial tails, ring wrap, tree, and segmented blocks
#endif
    threadgroup float red[4][ATTN_M];
    threadgroup float row_m[ATTN_M];
    threadgroup float row_l[ATTN_M];
    threadgroup float row_rescale[ATTN_M];

    // Load Q[ATTN_M][128] once into q_smem.
    for (uint r = uint(sg); r < ATTN_M; r += 4u) {
        uint dt = r / ATTN_GQA;
        uint qh = kvh * ATTN_GQA + (r % ATTN_GQA);
        if (dt < tile_n) {
            uint tok = q_row0 + dt;
            device const float4 *q4 = reinterpret_cast<device const float4 *>(
                q + (ulong(tok) * ulong(heads) + ulong(qh)) * 128u);
#if KV_Q8
            float4 qv = q4[lane];
            float qa = simd_max(max(max(abs(qv.x), abs(qv.y)), max(abs(qv.z), abs(qv.w))));
            float qsc = qa / 127.0f;
            bool q_nz = (qsc > 1e-30f);
            float q_inv = q_nz ? (1.0f / qsc) : 0.0f;
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) =
                char4(rint(clamp(qv * q_inv, -127.0f, 127.0f)));
            if (lane == 0u) q_scale[r] = q_nz ? (qsc * SCORE_SCALE) : 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) =
                half4(clamp(q4[lane], -65504.0f, 65504.0f));
#endif
        } else {
#if KV_Q8
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) = char4(0);
            if (lane == 0u) q_scale[r] = 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) = half4(0.0h);
#endif
        }
    }
    if (tid < ATTN_M) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_rescale[tid] = 1.0f;
    }

    uint lane_x = ((uint(lane) >> 3u) & 1u) * 8u + (uint(lane) & 1u) * 4u;
    uint lane_y = ((uint(lane) >> 4u) & 1u) * 4u + ((uint(lane) >> 1u) & 3u);

    uint own_begin[OWN_ROWS];
    uint own_end[OWN_ROWS];
    bool own_active[OWN_ROWS];
    #pragma unroll
    for (uint r = 0u; r < OWN_ROWS; ++r) {
        uint row = lane_y + r * 8u;
        uint dt = row / ATTN_GQA;
        own_active[r] = (dt < tile_n);
        if (own_active[r]) {
            uint local_t = tg_tok0 + dt;
            uint pos_r = (is_tree || is_seg) ? row_pos_at(local_t) : (slot_pos + local_t);
            own_begin[r] = attn_window_begin(pos_r, p.window);
            own_end[r] = non_causal ? (slot_pos + slot_n - 1u) : pos_r;
        } else {
            own_begin[r] = 0xFFFFFFFFu;
            own_end[r] = 0u;
        }
    }

    constexpr auto desc_qk = matmul2d_descriptor(
        ATTN_M, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
#if KV_Q8
    constexpr auto desc_pv = matmul2d_descriptor(
        ATTN_M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
#elif KV_PAGED
    constexpr auto desc_pv = matmul2d_descriptor(
        ATTN_M, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#else
    constexpr auto desc_pv = matmul2d_descriptor(
        ATTN_M, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto q_tile_t = tensor(&q_smem[0][0], extents<int, 128, ATTN_M>(), array<int, 2>{1, 128});
#if KV_Q8
    auto make_k_dev = [&](uint phys0) __attribute__((always_inline)) {
        device int8_t *kp = cache_b + (ulong(phys0 >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint phys0) __attribute__((always_inline)) {
        device int8_t *vp = cache_b + (ulong(phys0 >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#elif KV_PAGED
    auto make_k_dev = [&](uint phys0) __attribute__((always_inline)) {
        device half *kp = cache_h + (ulong(phys0 >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint phys0) __attribute__((always_inline)) {
        device half *vp = cache_h + (ulong(phys0 >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#else
    int kv_tok_stride = int(kv_heads * 256u);
    auto make_k_dev = [&](uint phys0) __attribute__((always_inline)) {
        device half *kp = cache_h + (ulong(phys0) * ulong(kv_heads) + ulong(kvh)) * 256u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, kv_tok_stride});
    };
    auto make_v_dev = [&](uint phys0) __attribute__((always_inline)) {
        device half *vp = cache_h + (ulong(phys0) * ulong(kv_heads) + ulong(kvh)) * 256u + 128u + ulong(sg) * 32u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, kv_tok_stride});
    };
#endif
    auto make_p_tile = [&](uint p_idx) __attribute__((always_inline)) {
        return tensor(&p_smem[p_idx][0][0], extents<int, 32, ATTN_M>(), array<int, 2>{1, 32});
    };

    using KDev = decltype(make_k_dev(0u));
    using VDev = decltype(make_v_dev(0u));
    using PTile = decltype(make_p_tile(0u));
#if KV_Q8
    float acc[OWN_ROWS * 8u];
    #pragma unroll
    for (uint k = 0u; k < OWN_ROWS * 8u; ++k) acc[k] = 0.0f;
    auto accum_pv = [&](thread const auto &pv_i32, uint p_idx) __attribute__((always_inline)) {
        #pragma unroll
        for (uint r = 0u; r < OWN_ROWS; ++r) {
            float sc = p_sc[p_idx][lane_y + r * 8u];
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                acc[e0]      += float(pv_i32[e0])      * sc;
                acc[e0 + 1u] += float(pv_i32[e0 + 1u]) * sc;
                acc[e0 + 2u] += float(pv_i32[e0 + 2u]) * sc;
                acc[e0 + 3u] += float(pv_i32[e0 + 3u]) * sc;
            }
        }
    };
#else
    auto acc = op_pv.template get_destination_cooperative_tensor<PTile, VDev, float>();
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

#if !KV_Q8
    device const half4 *cache_h4 = reinterpret_cast<device const half4 *>(cache_h);
#endif

    // TG-wide full-visibility bounds for fast-path skip of per-key mask checks.
    uint tg_max_begin = 0u;
    uint tg_min_end = 0xFFFFFFFFu;
    if (is_seg) {
        tg_max_begin = kv_begin;
        tg_min_end = seg_pos;
    } else if (is_tree) {
        for (uint t = tg_tok0; t < tg_tok_end; ++t) {
            tg_max_begin = max(tg_max_begin, attn_window_begin(row_pos_at(t), p.window));
        }
        tg_min_end = (slot_pos > 0u) ? (slot_pos - 1u) : 0u;
    } else if (non_causal) {
        tg_max_begin = attn_window_begin(slot_pos + tg_tok_end - 1u, p.window);
        tg_min_end = slot_pos + slot_n - 1u;
    } else {
        tg_max_begin = attn_window_begin(slot_pos + tg_tok_end - 1u, p.window);
        tg_min_end = slot_pos + tg_tok0;
    }

    // Main loop: 128 KV tokens per super-step (4 SGs x 32 tokens each).
    for (uint sb = sb_start; sb < sb_end; ++sb) {
        uint step_base = kv_begin_loop + sb * 128u;
        uint j_sg = step_base + uint(sg) * 32u;
        uint sg_valid = (j_sg < kv_end) ? min(32u, kv_end - j_sg) : 0u;

        // Classify each of the 4 32-token sub-blocks:
        // - fast_mask bit pi: FULL 32-token contiguous non-wrapping block in device half cache_h
        //   (requiring vcnt == 32u prevents 0.0 * NaN/Inf reads from unwritten/stale tail slots).
        //   For is_seg, only pure-prefix blocks enter fast_mask so routing is 100% independent of seg0!
        // - staged_mask: any remaining valid sub-block (partial tail <32, ring wrap, or segmented suffix)
        //   is zero-padded into cross_kv[32][128] so it participates in the exact same 4-SG NAX reduction
        //   with zero seg0 dependence, zero NaN/Inf exposure, and bit-exact M=16 vs M=32 parity!
        uint fast_mask = 0u;
        uint staged_mask = 0u;
        uint phys_base[4] = { 0u, 0u, 0u, 0u };
        #pragma unroll
        for (uint pi = 0u; pi < 4u; ++pi) {
            uint jp = step_base + pi * 32u;
            if (jp >= kv_end) continue;
            uint vcnt = min(32u, kv_end - jp);
#if KV_PAGED
            bool page_ok = (vcnt == 32u) && ((jp & 31u) == 0u) && (jp >= kv_begin);
#else
            bool page_ok = (vcnt == 32u);
#endif
            if (!is_seg) {
#if ATTN_BATCHED
                if (p.window == 0u) {
                    if (page_ok) {
                        fast_mask |= (1u << pi);
                        phys_base[pi] = kv_base + jp;
                    }
                } else {
                    uint r0 = jp % p.ring;
                    if (page_ok && r0 + 32u <= p.ring) {
                        fast_mask |= (1u << pi);
                        phys_base[pi] = kv_base + r0;
                    }
                }
#else
                uint p0 = jp % p.ring;
                if (page_ok && p0 + 32u <= p.ring) {
                    fast_mask |= (1u << pi);
                    phys_base[pi] = p0;
                }
#endif
            } else {
                if (page_ok && jp + 32u <= slot_pos) {
                    uint p0 = jp % p.ring;
                    if (p0 + 32u <= p.ring) {
                        fast_mask |= (1u << pi);
                        phys_base[pi] = p0;
                    }
                }
            }
            if ((fast_mask & (1u << pi)) == 0u) {
                staged_mask |= (1u << pi);
            }
        }

        uint nax_mask = fast_mask | staged_mask;
        bool sg_fast = (fast_mask & (1u << uint(sg))) != 0u;
        bool sg_nax = (nax_mask & (1u << uint(sg))) != 0u;

        if (nax_mask != 0u) {
#if KV_Q8
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
            float4 ksc0 = float4(0.0f), ksc1 = float4(0.0f);
            float4 vsc0 = float4(0.0f), vsc1 = float4(0.0f);
            if (sg_fast) {
                ulong pbase = (ulong(phys_base[sg] >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                device const half *vs_p = reinterpret_cast<device const half *>(cache_b + pbase + 8256u);
                ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
                auto k_dev = make_k_dev(phys_base[sg]);
                op_qk.run(q_tile_t, k_dev, scores);
            }
            if (staged_mask != 0u) {
                for (uint pi = 0u; pi < 4u; ++pi) {
                    if ((staged_mask & (1u << pi)) == 0u) continue;
                    uint jc = step_base + pi * 32u;
                    uint vc = min(32u, kv_end - jc);
                    for (uint c = uint(sg); c < 32u; c += 4u) {
                        if (c < vc && (jc + c) >= kv_begin) {
                            uint kj = jc + c;
                            uint phys = (is_seg && kj >= slot_pos) ? (slot_pos + seg0 + (kj - slot_pos)) : kj;
                            uint p_slot = attn_phys(phys, kv_base, p.ring, p.window);
                            ulong pbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                            ulong pt = ulong(p_slot & 31u);
                            *reinterpret_cast<threadgroup char4 *>(&cross_kv[c][uint(lane) * 4u]) =
                                *reinterpret_cast<device const char4 *>(cache_b + pbase + pt * 128u + ulong(lane) * 4u);
                            if (lane == 0u) {
                                cross_ks[c] = *reinterpret_cast<device const half *>(cache_b + pbase + 8192u + pt * 2u);
                                cross_vs[c] = *reinterpret_cast<device const half *>(cache_b + pbase + 8256u + pt * 2u);
                            }
                        } else {
                            *reinterpret_cast<threadgroup char4 *>(&cross_kv[c][uint(lane) * 4u]) = char4(0);
                            if (lane == 0u) {
                                cross_ks[c] = half(0.0h);
                                cross_vs[c] = half(0.0h);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (uint(sg) == pi) {
                        auto k_cr = tensor(&cross_kv[0][0], extents<int, 128, 32>(), array<int, 2>{1, 128});
                        op_qk.run(q_tile_t, k_cr, scores);
                        ksc0 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_ks[lane_x]));
                        ksc1 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_ks[lane_x + 16u]));
                        vsc0 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_vs[lane_x]));
                        vsc1 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_vs[lane_x + 16u]));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#else
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
            if (sg_fast) {
                auto k_dev = make_k_dev(phys_base[sg]);
                op_qk.run(q_tile_t, k_dev, scores);
            }
            if (staged_mask != 0u) {
                for (uint pi = 0u; pi < 4u; ++pi) {
                    if ((staged_mask & (1u << pi)) == 0u) continue;
                    uint jc = step_base + pi * 32u;
                    uint vc = min(32u, kv_end - jc);
                    for (uint c = uint(sg); c < 32u; c += 4u) {
                        if (c < vc && (jc + c) >= kv_begin) {
                            uint kj = jc + c;
                            uint phys = (is_seg && kj >= slot_pos) ? (slot_pos + seg0 + (kj - slot_pos)) : kj;
                            uint p_slot = attn_phys(phys, kv_base, p.ring, p.window);
#if KV_PAGED
                            ulong p_base = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + ulong(p_slot & 31u) * 128u;
                            *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) =
                                *reinterpret_cast<device const half4 *>(cache_h + p_base + ulong(lane) * 4u);
#else
                            ulong slot = (ulong(p_slot) * ulong(kv_heads) + ulong(kvh)) * 64u + ulong(lane);
                            *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = cache_h4[slot];
#endif
                        } else {
                            *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (uint(sg) == pi) {
                        auto k_cr = tensor(&cross_kv[0][0], extents<int, 128, 32>(), array<int, 2>{1, 128});
                        op_qk.run(q_tile_t, k_cr, scores);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
#endif

            // Exact online softmax with vectorized half4 p_smem stores:
            // Keeps exact FP16 dynamic range across SPLITS=1/4/16/32 and Segmented vs Causal
            // (used for N <= 256, decode, verify, and /v1/decisions; long N > 256 prefill
            // uses the dedicated lazy-reference ATTN_OP == 2 kernel).
            bool full_vis = sg_nax && (sg_valid == 32u) && (j_sg >= tg_max_begin) && (j_sg + 31u <= tg_min_end);
            float bmax[OWN_ROWS];
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) bmax[r] = -INFINITY;
            if (sg_nax) {
                #pragma unroll
                for (uint r = 0u; r < OWN_ROWS; ++r) {
#if KV_Q8
                    float qsc = q_scale[lane_y + r * 8u];
#endif
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                        uint col0 = lane_x + j * 16u;
#if KV_Q8
                        float4 sv = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ((j == 0u) ? ksc0 : ksc1));
#else
                        float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
#endif
                        if (!full_vis) {
                            uint4 c4 = uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                            uint4 kj = j_sg + c4;
                            bool4 vis = bool4(own_active[r]) && (c4 < sg_valid) && (kj >= own_begin[r]) && (kj <= own_end[r]);
                            sv = select(float4(-INFINITY), sv, vis);
                        }
                        bmax[r] = max(bmax[r], max(max(sv.x, sv.y), max(sv.z, sv.w)));
                    }
                }
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                float rm = attn_row_max(bmax[r]);
                if (lane_x == 0u) red[sg][lane_y + r * 8u] = rm;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < ATTN_M) {
                float rm = max(max(red[0][tid], red[1][tid]), max(red[2][tid], red[3][tid]));
                if (rm > -1e30f) {
                    float m_old = row_m[tid];
                    float m_new = max(m_old, rm);
                    float sc = (m_old > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                    row_m[tid] = m_new;
                    row_rescale[tid] = sc;
                    row_l[tid] *= sc;
                } else {
                    row_rescale[tid] = 1.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float psum[OWN_ROWS];
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) psum[r] = 0.0f;
            if (sg_nax) {
                #pragma unroll
                for (uint r = 0u; r < OWN_ROWS; ++r) {
                    uint row = lane_y + r * 8u;
                    float m_cur = row_m[row];
#if KV_Q8
                    float qsc = q_scale[row];
                    uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                    float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ksc0);
                    float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * ksc1);
                    float4 w0 = (m_cur > -1e30f) ? fast::exp2(sv0 - m_cur) : float4(0.0f);
                    float4 w1 = (m_cur > -1e30f) ? fast::exp2(sv1 - m_cur) : float4(0.0f);
                    if (!full_vis) {
                        uint4 c0 = uint4(lane_x, lane_x + 1u, lane_x + 2u, lane_x + 3u);
                        uint4 c1 = uint4(lane_x + 16u, lane_x + 17u, lane_x + 18u, lane_x + 19u);
                        uint4 kj0 = j_sg + c0;
                        uint4 kj1 = j_sg + c1;
                        bool4 vis0 = bool4(own_active[r]) && (c0 < sg_valid) && (kj0 >= own_begin[r]) && (kj0 <= own_end[r]);
                        bool4 vis1 = bool4(own_active[r]) && (c1 < sg_valid) && (kj1 >= own_begin[r]) && (kj1 <= own_end[r]);
                        w0 = select(float4(0.0f), w0, vis0);
                        w1 = select(float4(0.0f), w1, vis1);
                    }
                    psum[r] += ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                    float4 wv0 = select(float4(0.0f), w0 * vsc0, w0 > 0.0f);
                    float4 wv1 = select(float4(0.0f), w1 * vsc1, w1 > 0.0f);
                    float p_hi = attn_row_max(max(
                        max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                        max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                    bool nz = (p_hi > 1e-30f);
                    float inv = nz ? (127.0f / p_hi) : 0.0f;
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x]) =
                        char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x + 16u]) =
                        char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                    if (lane_x == 0u) p_sc[sg][row] = nz ? (p_hi * (1.0f / 127.0f)) : 0.0f;
#else
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                        uint col0 = lane_x + j * 16u;
                        float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
                        float4 w = (m_cur > -1e30f) ? fast::exp2(sv - m_cur) : float4(0.0f);
                        if (!full_vis) {
                            uint4 c4 = uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                            uint4 kj = j_sg + c4;
                            bool4 vis = bool4(own_active[r]) && (c4 < sg_valid) && (kj >= own_begin[r]) && (kj <= own_end[r]);
                            w = select(float4(0.0f), w, vis);
                        }
                        psum[r] += (w.x + w.y) + (w.z + w.w);
                        *reinterpret_cast<threadgroup half4 *>(&p_smem[sg][row][col0]) = half4(w);
                    }
#endif
                }
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                float rs = attn_row_sum(psum[r]);
                if (lane_x == 0u) red[sg][lane_y + r * 8u] = rs;
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                float sc = row_rescale[lane_y + r * 8u];
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    acc[e0] *= sc;
                    acc[e0 + 1u] *= sc;
                    acc[e0 + 2u] *= sc;
                    acc[e0 + 3u] *= sc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < ATTN_M) {
                row_l[tid] += (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
            }

            #pragma clang loop unroll(disable)
            for (uint pi = 0u; pi < 4u; ++pi) {
                if ((nax_mask & (1u << pi)) == 0u) continue;
                auto pt = make_p_tile(pi);
                if ((staged_mask & (1u << pi)) != 0u) {
                    uint jc = step_base + pi * 32u;
                    uint vc = min(32u, kv_end - jc);
#if KV_Q8
                    threadgroup int8_t *cv = &cross_kv[0][0];
                    uint c = uint(lane);
                    bool valid_c = (c < vc) && ((jc + c) >= kv_begin);
                    uint p_slot = 0u;
                    if (valid_c) {
                        uint kj = jc + c;
                        uint phys = (is_seg && kj >= slot_pos) ? (slot_pos + seg0 + (kj - slot_pos)) : kj;
                        p_slot = attn_phys(phys, kv_base, p.ring, p.window);
                    }
                    ulong p_vbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u + 4096u + ulong(p_slot & 31u);
                    for (uint d = uint(sg); d < 128u; d += 4u) {
                        cv[d * 32u + c] = valid_c ? cache_b[p_vbase + ulong(d) * 32u] : int8_t(0);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto v_cr = tensor(&cross_kv[0][0] + uint(sg) * 1024u, extents<int, 32, 32>(), array<int, 2>{1, 32});
                    auto pv_i32 = op_pv.template get_destination_cooperative_tensor<PTile, decltype(v_cr), int>();
                    op_pv.run(pt, v_cr, pv_i32);
                    accum_pv(pv_i32, pi);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
#elif KV_PAGED
                    threadgroup half *cv = &cross_kv[0][0];
                    uint c = uint(lane);
                    bool valid_c = (c < vc) && ((jc + c) >= kv_begin);
                    uint p_slot = 0u;
                    if (valid_c) {
                        uint kj = jc + c;
                        uint phys = (is_seg && kj >= slot_pos) ? (slot_pos + seg0 + (kj - slot_pos)) : kj;
                        p_slot = attn_phys(phys, kv_base, p.ring, p.window);
                    }
                    ulong p_vbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(p_slot & 31u);
                    for (uint d = uint(sg); d < 128u; d += 4u) {
                        cv[d * 32u + c] = valid_c ? cache_h[p_vbase + ulong(d) * 32u] : half(0.0h);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto v_cr = tensor(&cross_kv[0][0] + uint(sg) * 1024u, extents<int, 32, 32>(), array<int, 2>{1, 32});
                    op_pv.run(pt, v_cr, acc);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
#else
                    for (uint c = uint(sg); c < 32u; c += 4u) {
                        if (c < vc) {
                            uint kj = jc + c;
                            uint phys = (is_seg && kj >= slot_pos) ? (slot_pos + seg0 + (kj - slot_pos)) : kj;
                            uint p_slot = attn_phys(phys, kv_base, p.ring, p.window);
                            ulong slot = (ulong(p_slot) * ulong(kv_heads) + ulong(kvh)) * 64u + 32u + ulong(lane);
                            *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = cache_h4[slot];
                        } else {
                            *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = half4(0.0h);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    auto v_cr = tensor(&cross_kv[0][0] + uint(sg) * 32u, extents<int, 32, 32>(), array<int, 2>{1, 128});
                    op_pv.run(pt, v_cr, acc);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
                } else {
                    auto vd = make_v_dev(phys_base[pi]);
#if KV_Q8
                    auto pv_i32 = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
                    op_pv.run(pt, vd, pv_i32);
                    accum_pv(pv_i32, pi);
#else
                    op_pv.run(pt, vd, acc);
#endif
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (do_tree_blk) {
        // Unified NAX path for tree block (1..32 nodes): direct device KV when full 32-node
        // non-wrapping block, otherwise zero-padded into cross_kv[32][128] (100% NaN/Inf-immune).
        uint tree_p0 = attn_phys(slot_pos, kv_base, p.ring, p.window);
#if KV_PAGED
        bool tree_direct = (slot_n == 32u) && ((slot_pos & 31u) == 0u) && ((ATTN_BATCHED && p.window == 0u) || ((slot_pos % p.ring) + 32u <= p.ring));
#else
        bool tree_direct = (slot_n == 32u && ((ATTN_BATCHED && p.window == 0u) || ((slot_pos % p.ring) + 32u <= p.ring)));
#endif
        if (!tree_direct) {
            for (uint c = uint(sg); c < 32u; c += 4u) {
                if (c < slot_n) {
                    uint p_slot = attn_phys(slot_pos + c, kv_base, p.ring, p.window);
#if KV_Q8
                    ulong pbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    ulong pt = ulong(p_slot & 31u);
                    *reinterpret_cast<threadgroup char4 *>(&cross_kv[c][uint(lane) * 4u]) =
                        *reinterpret_cast<device const char4 *>(cache_b + pbase + pt * 128u + ulong(lane) * 4u);
                    if (lane == 0u) {
                        cross_ks[c] = *reinterpret_cast<device const half *>(cache_b + pbase + 8192u + pt * 2u);
                        cross_vs[c] = *reinterpret_cast<device const half *>(cache_b + pbase + 8256u + pt * 2u);
                    }
#elif KV_PAGED
                    ulong p_base = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + ulong(p_slot & 31u) * 128u;
                    *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) =
                        *reinterpret_cast<device const half4 *>(cache_h + p_base + ulong(lane) * 4u);
#else
                    ulong slot = (ulong(p_slot) * ulong(kv_heads) + ulong(kvh)) * 64u + ulong(lane);
                    *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = cache_h4[slot];
#endif
                } else {
#if KV_Q8
                    *reinterpret_cast<threadgroup char4 *>(&cross_kv[c][uint(lane) * 4u]) = char4(0);
                    if (lane == 0u) {
                        cross_ks[c] = half(0.0h);
                        cross_vs[c] = half(0.0h);
                    }
#else
                    *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = half4(0.0h);
#endif
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#if KV_Q8
        auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
        ulong tree_pbase = (ulong(tree_p0 >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
#else
        auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
#endif
        uint own_anc[OWN_ROWS];
        #pragma unroll
        for (uint r = 0u; r < OWN_ROWS; ++r) {
            uint dt = (lane_y + r * 8u) / ATTN_GQA;
            own_anc[r] = (dt < tile_n) ? row_anc_at(tg_tok0 + dt) : 0u;
        }
        if (sg == 0u) {
            if (tree_direct) {
                auto k_dev = make_k_dev(tree_p0);
                op_qk.run(q_tile_t, k_dev, scores);
            } else {
                auto k_cr = tensor(&cross_kv[0][0], extents<int, 128, 32>(), array<int, 2>{1, 128});
                op_qk.run(q_tile_t, k_cr, scores);
            }
            float bmax[OWN_ROWS];
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) bmax[r] = -INFINITY;
            #pragma unroll
            for (uint16_t e = 0u; e < scores.get_capacity(); ++e) {
                if (!scores.is_valid_element(e)) continue;
                auto c = scores.get_multidimensional_index(e);
                uint r = uint(c[1]) >> 3u;
                uint col = uint(c[0]);
                bool vis = own_active[r] && (col < slot_n)
                        && (((own_anc[r] >> col) & 1u) != 0u)
                        && (row_pos_at(col) >= own_begin[r]);
#if KV_Q8
                float ks_c = tree_direct
                    ? float(*reinterpret_cast<device const half *>(cache_b + tree_pbase + 8192u + ulong(col) * 2u))
                    : float(cross_ks[col]);
                float sv = vis ? (float(scores[e]) * q_scale[uint(c[1])] * ks_c) : -INFINITY;
#else
                float sv = vis ? (scores[e] * SCORE_SCALE) : -INFINITY;
                scores[e] = sv;
#endif
                bmax[r] = max(bmax[r], sv);
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                float rm = attn_row_max(bmax[r]);
                if (lane_x == 0u) red[0][lane_y + r * 8u] = rm;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < ATTN_M) {
            float rm = red[0][tid];
            if (rm > -1e30f) {
                float m_old = row_m[tid];
                float m_new = max(m_old, rm);
                float sc = (m_old > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                row_m[tid] = m_new;
                row_rescale[tid] = sc;
                row_l[tid] *= sc;
            } else {
                row_rescale[tid] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
#if KV_Q8
            float4 t_ksc0, t_ksc1, t_vsc0, t_vsc1;
            if (tree_direct) {
                device const half *ks_p = reinterpret_cast<device const half *>(cache_b + tree_pbase + 8192u);
                device const half *vs_p = reinterpret_cast<device const half *>(cache_b + tree_pbase + 8256u);
                t_ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                t_ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                t_vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                t_vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
            } else {
                t_ksc0 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_ks[lane_x]));
                t_ksc1 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_ks[lane_x + 16u]));
                t_vsc0 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_vs[lane_x]));
                t_vsc1 = float4(*reinterpret_cast<threadgroup const half4 *>(&cross_vs[lane_x + 16u]));
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                uint row = lane_y + r * 8u;
                float m_cur = row_m[row];
                float qsc = q_scale[row];
                uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                bool4 vis0, vis1;
                #pragma unroll
                for (uint k = 0u; k < 4u; ++k) {
                    uint c0 = lane_x + k;
                    uint c1 = lane_x + 16u + k;
                    vis0[k] = own_active[r] && (c0 < slot_n) && (((own_anc[r] >> c0) & 1u) != 0u) && (row_pos_at(c0) >= own_begin[r]);
                    vis1[k] = own_active[r] && (c1 < slot_n) && (((own_anc[r] >> c1) & 1u) != 0u) && (row_pos_at(c1) >= own_begin[r]);
                }
                float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * select(float4(0.0f), t_ksc0, vis0));
                float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * select(float4(0.0f), t_ksc1, vis1));
                float4 w0 = (m_cur > -1e30f) ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv0 - m_cur, vis0)), vis0) : float4(0.0f);
                float4 w1 = (m_cur > -1e30f) ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv1 - m_cur, vis1)), vis1) : float4(0.0f);
                float ps = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                float4 wv0 = select(float4(0.0f), w0 * t_vsc0, w0 > 0.0f);
                float4 wv1 = select(float4(0.0f), w1 * t_vsc1, w1 > 0.0f);
                float p_hi = attn_row_max(max(
                    max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                    max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                bool nz = (p_hi > 1e-30f);
                float inv = nz ? (127.0f / p_hi) : 0.0f;
                *reinterpret_cast<threadgroup char4 *>(&p_smem[0][row][lane_x]) =
                    char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                *reinterpret_cast<threadgroup char4 *>(&p_smem[0][row][lane_x + 16u]) =
                    char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                float rs = attn_row_sum(ps);
                if (lane_x == 0u) {
                    red[0][row] = rs;
                    p_sc[0][row] = nz ? (p_hi * (1.0f / 127.0f)) : 0.0f;
                }
            }
#else
            float m_cur[OWN_ROWS];
            float psum[OWN_ROWS];
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                m_cur[r] = row_m[lane_y + r * 8u];
                psum[r] = 0.0f;
            }
            #pragma unroll
            for (uint16_t e = 0u; e < scores.get_capacity(); ++e) {
                if (!scores.is_valid_element(e)) continue;
                auto c = scores.get_multidimensional_index(e);
                uint r = uint(c[1]) >> 3u;
                float sv = scores[e];
                float w = (sv > -1e30f && m_cur[r] > -1e30f) ? fast::exp2(sv - m_cur[r]) : 0.0f;
                psum[r] += w;
                p_smem[0][uint(c[1])][uint(c[0])] = half(w);
            }
            #pragma unroll
            for (uint r = 0u; r < OWN_ROWS; ++r) {
                float rs = attn_row_sum(psum[r]);
                if (lane_x == 0u) red[0][lane_y + r * 8u] = rs;
            }
#endif
        }
#if KV_Q8
        #pragma unroll
        for (uint r = 0u; r < OWN_ROWS; ++r) {
            float sc = row_rescale[lane_y + r * 8u];
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                acc[e0] *= sc;
                acc[e0 + 1u] *= sc;
                acc[e0 + 2u] *= sc;
                acc[e0 + 3u] *= sc;
            }
        }
#else
        #pragma unroll
        for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                uint row = uint(acc.get_multidimensional_index(e)[1]);
                acc[e] *= row_rescale[row];
            }
        }
#endif
        if (!tree_direct) {
#if KV_Q8
            threadgroup int8_t *cv = &cross_kv[0][0];
            uint c = uint(lane);
            bool valid_c = (c < slot_n);
            uint p_slot = valid_c ? attn_phys(slot_pos + c, kv_base, p.ring, p.window) : 0u;
            ulong p_vbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u + 4096u + ulong(p_slot & 31u);
            for (uint d = uint(sg); d < 128u; d += 4u) {
                cv[d * 32u + c] = valid_c ? cache_b[p_vbase + ulong(d) * 32u] : int8_t(0);
            }
#elif KV_PAGED
            threadgroup half *cv = &cross_kv[0][0];
            uint c = uint(lane);
            bool valid_c = (c < slot_n);
            uint p_slot = valid_c ? attn_phys(slot_pos + c, kv_base, p.ring, p.window) : 0u;
            ulong p_vbase = (ulong(p_slot >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(p_slot & 31u);
            for (uint d = uint(sg); d < 128u; d += 4u) {
                cv[d * 32u + c] = valid_c ? cache_h[p_vbase + ulong(d) * 32u] : half(0.0h);
            }
#else
            for (uint c = uint(sg); c < 32u; c += 4u) {
                if (c < slot_n) {
                    uint p_slot = attn_phys(slot_pos + c, kv_base, p.ring, p.window);
                    ulong slot = (ulong(p_slot) * ulong(kv_heads) + ulong(kvh)) * 64u + 32u + ulong(lane);
                    *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = cache_h4[slot];
                } else {
                    *reinterpret_cast<threadgroup half4 *>(&cross_kv[c][uint(lane) * 4u]) = half4(0.0h);
                }
            }
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < ATTN_M) row_l[tid] += red[0][tid];
        auto pt = make_p_tile(0u);
        if (tree_direct) {
            auto vd = make_v_dev(tree_p0);
#if KV_Q8
            auto pv_i32 = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
            op_pv.run(pt, vd, pv_i32);
            accum_pv(pv_i32, 0u);
#else
            op_pv.run(pt, vd, acc);
#endif
        } else {
#if KV_PAGED
            auto v_cr = tensor(&cross_kv[0][0] + uint(sg) * 1024u, extents<int, 32, 32>(), array<int, 2>{1, 32});
#else
            auto v_cr = tensor(&cross_kv[0][0] + uint(sg) * 32u, extents<int, 32, 32>(), array<int, 2>{1, 128});
#endif
#if KV_Q8
            auto pv_i32 = op_pv.template get_destination_cooperative_tensor<PTile, decltype(v_cr), int>();
            op_pv.run(pt, v_cr, pv_i32);
            accum_pv(pv_i32, 0u);
#else
            op_pv.run(pt, v_cr, acc);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output or Split-KV partials.
#if ATTN_SPLITS > 1
#if KV_Q8
    #pragma unroll
    for (uint r = 0u; r < OWN_ROWS; ++r) {
        uint row = lane_y + r * 8u;
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        ulong base = ((ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh)) * 128u;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
            uint d0 = uint(sg) * 32u + lane_x + j * 16u;
            *reinterpret_cast<device float4 *>(p_out + base + ulong(d0)) =
                float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]);
        }
    }
#else
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        uint d = uint(sg) * 32u + uint(c[0]);
        ulong base = ((ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh)) * 128u;
        p_out[base + ulong(d)] = acc[e];
    }
#endif
    if (tid < ATTN_M) {
        uint dt = tid / ATTN_GQA;
        if (dt < tile_n) {
            uint tok = q_row0 + dt;
            uint qh = kvh * ATTN_GQA + (tid % ATTN_GQA);
            ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
            p_stats[st_idx] = float2(row_m[tid], row_l[tid]);
        }
    }
#else
#if KV_Q8
    #pragma unroll
    for (uint r = 0u; r < OWN_ROWS; ++r) {
        uint row = lane_y + r * 8u;
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        float denom = row_l[row];
        float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        ulong base = (ulong(tok) * ulong(heads) + ulong(qh)) * 128u;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
            uint d0 = uint(sg) * 32u + lane_x + j * 16u;
            ulong idx = base + ulong(d0);
            float4 val = float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]) * inv_l;
#if ATTN_GATED
            float4 g = *reinterpret_cast<device const float4 *>(gate + idx);
            val /= (1.0f + exp(-g));
#endif
            *reinterpret_cast<device float4 *>(out + idx) = val;
        }
    }
#else
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        uint d = uint(sg) * 32u + uint(c[0]);
        ulong idx = (ulong(tok) * ulong(heads) + ulong(qh)) * 128u + ulong(d);
        float denom = row_l[row];
        float val = (denom > 0.0f) ? (acc[e] / denom) : 0.0f;
#if ATTN_GATED
        val /= (1.0f + exp(-gate[idx]));
#endif
        out[idx] = val;
    }
#endif
#endif
}

#else
// ============================================================================
// Q8_0 KV Staged BN=32 NAX FlashAttention / Split-KV FlashDecoding
// Total SLM: ~18.5 KiB (ATTN_M=32) or ~13.5 KiB (ATTN_M=16).
// ============================================================================
template <bool LoadV>
inline void load_q8_32(
    device const uint *cache,
    threadgroup half (&kv_smem)[32][128],
    uint base_phys,
    uint valid_cnt,
    uint kvh,
    uint kv_heads,
    uint kv_base,
    uint ring,
    uint window,
    ushort sg,
    ushort lane) {
    for (uint tok = uint(sg); tok < 32u; tok += 4u) {
        if (tok < valid_cnt) {
            uint p_slot = attn_phys(base_phys + tok, kv_base, ring, window);
            ulong slot = (ulong(p_slot) * ulong(kv_heads) + ulong(kvh)) * 68u;
            uint blk = uint(lane) >> 3u;
            uint scale_off = LoadV ? 66u : 32u;
            uint data_off = LoadV ? 34u : 0u;
            float sc = float(reinterpret_cast<device const half *>(cache + slot + scale_off)[blk]);
            float4 vv = float4(as_type<char4>(cache[slot + data_off + ulong(lane)])) * sc;
            *reinterpret_cast<threadgroup half4 *>(&kv_smem[tok][uint(lane) * 4u]) =
                half4(clamp(vv, -65504.0f, 65504.0f));
        } else {
            *reinterpret_cast<threadgroup half4 *>(&kv_smem[tok][uint(lane) * 4u]) = half4(0.0h);
        }
    }
}

kernel void main0(
    device const float *q [[buffer(0)]],
    device const uint *cache [[buffer(1)]],
#if ATTN_SPLITS > 1
    device float *p_out [[buffer(2)]],
    device float2 *p_stats [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
#else
    device const float *gate [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
#endif
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr uint TOKS_PER_TG = ATTN_M / ATTN_GQA;
    constexpr uint QK_N = (ATTN_M == 32u) ? 16u : 8u;
    constexpr uint COL_SPLITS = 32u / QK_N; // 2 for M=32, 4 for M=16
    constexpr float SCORE_SCALE = 0.08838834764831845f * 1.4426950408889634f;

    uint tid = uint(sg) * 32u + uint(lane);
    uint q_tile = tg.x;
    uint kv_heads = p.m;
    uint heads = p.k;
    uint kvh = tg.y % kv_heads;
    uint split = tg.y / kv_heads;
#if ATTN_BATCHED
    device const uint4 *brows = reinterpret_cast<device const uint4 *>(batch_meta + BATCH_ROWS_OFF);
    device const uint *banc = batch_meta + BATCH_ANC_OFF;
    device const BatchTile *btiles = reinterpret_cast<device const BatchTile *>(batch_meta + BATCH_TILES_OFF);
    BatchTile bt = btiles[q_tile];
    uint q_row0 = bt.row0;
    uint tile_n = bt.tile_n;
    uint slot_pos = bt.slot_pos;
    uint slot_row0 = bt.slot_row0;
    uint slot_n = bt.slot_n;
    uint kv_base = (p.window != 0u) ? bt.swa_base : bt.glob_base;
    uint tg_tok0 = q_row0 - slot_row0;
    uint tg_tok_end = tg_tok0 + tile_n;
    bool is_tree = (ATTN_GQA == 16u) && (bt.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return brows[slot_row0 + local_t].x; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return banc[slot_row0 + local_t]; };
#else
    uint tg_tok0 = q_tile * TOKS_PER_TG;
    if (tg_tok0 >= f.n) return;
    uint tg_tok_end = min(tg_tok0 + TOKS_PER_TG, f.n);
    uint q_row0 = tg_tok0;
    uint tile_n = tg_tok_end - tg_tok0;
    uint slot_pos = f.pos;
    uint slot_row0 = 0u;
    uint slot_n = f.n;
    uint kv_base = 0u;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    bool is_tree = (ATTN_GQA == 16u) && (f.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[8u + local_t]; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[264u + local_t]; };
#endif
    bool non_causal = (p.scale != 0.0f);

    uint kv_begin = 0xFFFFFFFFu;
    uint kv_end = 0u;
    if (is_tree) {
        for (uint t = tg_tok0; t < tg_tok_end; ++t) {
            kv_begin = min(kv_begin, attn_window_begin(row_pos_at(t), p.window));
        }
        kv_end = slot_pos;
    } else if (non_causal) {
        kv_begin = attn_window_begin(slot_pos + tg_tok0, p.window);
        kv_end = slot_pos + slot_n;
    } else {
        kv_begin = attn_window_begin(slot_pos + tg_tok0, p.window);
        kv_end = slot_pos + tg_tok_end;
    }

    uint total_hist = (kv_end > kv_begin) ? (kv_end - kv_begin) : 0u;
    uint total_blocks = (total_hist + 31u) >> 5u;
    uint blocks_per_split = (total_blocks + ATTN_SPLITS - 1u) / ATTN_SPLITS;
    uint b_start = split * blocks_per_split;
    uint b_end = min(b_start + blocks_per_split, total_blocks);
    bool do_tree_blk = is_tree && (split == 0u);

#if ATTN_SPLITS > 1
    if (b_start >= b_end && !do_tree_blk) {
        if (tid < ATTN_M) {
            uint dt = tid / ATTN_GQA;
            if (dt < tile_n) {
                uint tok = q_row0 + dt;
                uint qh = kvh * ATTN_GQA + (tid % ATTN_GQA);
                ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
                p_stats[st_idx] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }
#endif

    threadgroup half q_smem[ATTN_M][128];
    threadgroup half kv_smem[32][128];
    threadgroup half p_smem[ATTN_M][32];
    threadgroup float red[COL_SPLITS][ATTN_M];
    threadgroup float row_m[ATTN_M];
    threadgroup float row_l[ATTN_M];
    threadgroup float row_rescale[ATTN_M];

    for (uint r = uint(sg); r < ATTN_M; r += 4u) {
        uint dt = r / ATTN_GQA;
        uint qh = kvh * ATTN_GQA + (r % ATTN_GQA);
        if (dt < tile_n) {
            uint tok = q_row0 + dt;
            device const float4 *q4 = reinterpret_cast<device const float4 *>(
                q + (ulong(tok) * ulong(heads) + ulong(qh)) * 128u);
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) =
                half4(clamp(q4[lane], -65504.0f, 65504.0f));
        } else {
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) = half4(0.0h);
        }
    }
    if (tid < ATTN_M) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_rescale[tid] = 1.0f;
    }

    uint sg_r = (ATTN_M == 32u) ? (uint(sg) >> 1u) : 0u;
    uint sg_c = (ATTN_M == 32u) ? (uint(sg) & 1u) : uint(sg);
    uint qk_row0 = sg_r * 16u;
    uint qk_col0 = sg_c * QK_N;
    uint lane_x = ((uint(lane) >> 3u) & 1u) * 8u + (uint(lane) & 1u) * 4u;
    uint lane_y = ((uint(lane) >> 4u) & 1u) * 4u + ((uint(lane) >> 1u) & 3u);

    uint qk_begin[2];
    uint qk_end[2];
    uint qk_anc[2];
    bool qk_active[2];
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
        uint row = qk_row0 + lane_y + r * 8u;
        uint dt = row / ATTN_GQA;
        qk_active[r] = (dt < tile_n);
        if (qk_active[r]) {
            uint local_t = tg_tok0 + dt;
            uint pos_r = is_tree ? row_pos_at(local_t) : (slot_pos + local_t);
            qk_begin[r] = attn_window_begin(pos_r, p.window);
            qk_end[r] = non_causal ? (slot_pos + slot_n - 1u) : pos_r;
            qk_anc[r] = is_tree ? row_anc_at(local_t) : 0xFFFFFFFFu;
        } else {
            qk_begin[r] = 0xFFFFFFFFu;
            qk_end[r] = 0u;
            qk_anc[r] = 0u;
        }
    }

    constexpr auto desc_qk = matmul2d_descriptor(
        16, QK_N, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(
        ATTN_M, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto q_tile_t = tensor(&q_smem[qk_row0][0], extents<int, 128, 16>(), array<int, 2>{1, 128});
    auto k_tile_t = tensor(&kv_smem[qk_col0][0], extents<int, 128, QK_N>(), array<int, 2>{1, 128});
    auto p_tile_t = tensor(&p_smem[0][0], extents<int, 32, ATTN_M>(), array<int, 2>{1, 32});
    auto v_tile_t = tensor(&kv_smem[0][0] + uint(sg) * 32u, extents<int, 32, 32>(), array<int, 2>{1, 128});

    auto acc = op_pv.template get_destination_cooperative_tensor<decltype(p_tile_t), decltype(v_tile_t), float>();
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    const auto process_block = [&](uint base_phys, uint valid_cnt, uint mode) __attribute__((always_inline)) {
        load_q8_32<false>(cache, kv_smem, base_phys, valid_cnt, kvh, kv_heads, kv_base, p.ring, p.window, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), decltype(k_tile_t), float>();
        op_qk.run(q_tile_t, k_tile_t, scores);

        float bmax[2] = { -INFINITY, -INFINITY };
        #pragma unroll
        for (uint16_t e = 0u; e < scores.get_capacity(); ++e) {
            if (!scores.is_valid_element(e)) continue;
            auto c = scores.get_multidimensional_index(e);
            uint r = uint(c[1]) >> 3u;
            uint col = qk_col0 + uint(c[0]);
            bool vis = qk_active[r] && (col < valid_cnt);
            if (vis && mode == 1u) {
                uint key_j = base_phys + col;
                vis = (key_j >= qk_begin[r]) && (key_j <= qk_end[r]);
            } else if (vis && mode == 2u) {
                vis = (((qk_anc[r] >> col) & 1u) != 0u) && (row_pos_at(col) >= qk_begin[r]);
            }
            float sv = vis ? (scores[e] * SCORE_SCALE) : -INFINITY;
            scores[e] = sv;
            bmax[r] = max(bmax[r], sv);
        }
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float rm = attn_row_max(bmax[r]);
            if (lane_x == 0u) red[sg_c][qk_row0 + lane_y + r * 8u] = rm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < ATTN_M) {
            float rm = red[0][tid];
            #pragma unroll
            for (uint cs = 1u; cs < COL_SPLITS; ++cs) rm = max(rm, red[cs][tid]);
            if (rm > -1e30f) {
                float m_old = row_m[tid];
                float m_new = max(m_old, rm);
                float sc = (m_old > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                row_m[tid] = m_new;
                row_rescale[tid] = sc;
                row_l[tid] *= sc;
            } else {
                row_rescale[tid] = 1.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_cur[2] = { row_m[qk_row0 + lane_y], row_m[qk_row0 + lane_y + 8u] };
        float psum[2] = { 0.0f, 0.0f };
        #pragma unroll
        for (uint16_t e = 0u; e < scores.get_capacity(); ++e) {
            if (!scores.is_valid_element(e)) continue;
            auto c = scores.get_multidimensional_index(e);
            uint r = uint(c[1]) >> 3u;
            uint row = qk_row0 + uint(c[1]);
            uint col = qk_col0 + uint(c[0]);
            float sv = scores[e];
            float w = (sv > -1e30f && m_cur[r] > -1e30f) ? fast::exp2(sv - m_cur[r]) : 0.0f;
            psum[r] += w;
            p_smem[row][col] = half(w);
        }
        #pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
            float rs = attn_row_sum(psum[r]);
            if (lane_x == 0u) red[sg_c][qk_row0 + lane_y + r * 8u] = rs;
        }
        #pragma unroll
        for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
            if (acc.is_valid_element(e)) {
                uint row = uint(acc.get_multidimensional_index(e)[1]);
                acc[e] *= row_rescale[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < ATTN_M) {
            float add_s = 0.0f;
            #pragma unroll
            for (uint cs = 0u; cs < COL_SPLITS; ++cs) add_s += red[cs][tid];
            row_l[tid] += add_s;
        }

        load_q8_32<true>(cache, kv_smem, base_phys, valid_cnt, kvh, kv_heads, kv_base, p.ring, p.window, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_pv.run(p_tile_t, v_tile_t, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    };

    for (uint b = b_start; b < b_end; ++b) {
        uint j0 = kv_begin + b * 32u;
        uint valid_cnt = min(32u, kv_end - j0);
        process_block(j0, valid_cnt, 1u);
    }
    if (do_tree_blk) {
        process_block(slot_pos, slot_n, 2u);
    }

#if ATTN_SPLITS > 1
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        uint d = uint(sg) * 32u + uint(c[0]);
        ulong base = ((ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh)) * 128u;
        p_out[base + ulong(d)] = acc[e];
    }
    if (tid < ATTN_M) {
        uint dt = tid / ATTN_GQA;
        if (dt < tile_n) {
            uint tok = q_row0 + dt;
            uint qh = kvh * ATTN_GQA + (tid % ATTN_GQA);
            ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
            p_stats[st_idx] = float2(row_m[tid], row_l[tid]);
        }
    }
#else
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row / ATTN_GQA;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * ATTN_GQA + (row % ATTN_GQA);
        uint d = uint(sg) * 32u + uint(c[0]);
        ulong idx = (ulong(tok) * ulong(heads) + ulong(qh)) * 128u + ulong(d);
        float denom = row_l[row];
        float val = (denom > 0.0f) ? (acc[e] / denom) : 0.0f;
#if ATTN_GATED
        val /= (1.0f + exp(-gate[idx]));
#endif
        out[idx] = val;
    }
#endif
}
#endif

#elif ATTN_OP == 2 && ATTN_HAS_MPP && KV_PAGED == 1
// ============================================================================
// Fast Causal Prefill NAX FlashAttention (M=32, GQA=16, SPLITS=1, KV_PAGED=1, FP16 or INT8).
// Dedicated lean kernel with zero tree/segmented/non-causal register baggage and a
// tight unmasked `plain` super-step loop so `scores` never stays live across barriers.
// Lazy-reference online softmax and plain/general loop split adapted from Splash 1.9.3
// (Apache-2.0; see NOTICE).
// ============================================================================
kernel void main0(
    device const float *q [[buffer(0)]],
#if KV_Q8
    device int8_t *cache_b [[buffer(1)]],
#else
    device half *cache_h [[buffer(1)]],
#endif
    device const float *gate [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr float SCORE_SCALE = 0.08838834764831845f * 1.4426950408889634f; // rsqrt(128) * log2(e)
    constexpr float CHUNK_HEAD = 4.0f;
    constexpr float CHUNK_MOST_WEIGHT = 32768.0f; // 0x1p15f

    uint tid = uint(sg) * 32u + uint(lane);
    uint q_tile = tg.x;
    uint heads = p.k;
    uint kv_heads = p.m;
    uint kvh = tg.y;

#if ATTN_BATCHED
    device const BatchTile *btiles = reinterpret_cast<device const BatchTile *>(batch_meta + BATCH_TILES_OFF);
    BatchTile bt = btiles[q_tile];
    uint q_row0 = bt.row0;
    uint tile_n = bt.tile_n;
    uint slot_pos = bt.slot_pos;
    uint tg_tok0 = q_row0 - bt.slot_row0;
    uint kv_base = (p.window != 0u) ? bt.swa_base : bt.glob_base;
#else
    uint tg_tok0 = q_tile * 2u;
    if (tg_tok0 >= f.n) return;
    uint tile_n = min(2u, f.n - tg_tok0);
    uint q_row0 = tg_tok0;
    uint slot_pos = f.pos;
    uint kv_base = 0u;
#endif

    uint pos0 = slot_pos + tg_tok0;
    uint pos1 = pos0 + 1u;
#if ATTN_LOCAL
    uint begin0 = attn_window_begin(pos0, p.window);
    uint begin1 = (tile_n > 1u) ? attn_window_begin(pos1, p.window) : begin0;
#else
    const uint begin0 = 0u;
    const uint begin1 = 0u;
#endif
    uint kv_end = pos0 + tile_n;
    uint page_begin = begin0 >> 5u;
    uint page_end = (kv_end + 31u) >> 5u;
#if KV_Q8
    // INT8 K/V + int8*int8->int32 NAX matmuls are 100% NaN/Inf-immune even on partial edge
    // pages (scales are masked to 0 before multiply), so run [page_begin, page_end) on NAX
    // directly with zero scalar edge epilogue!
    uint full_page_begin = page_begin;
    uint full_page_end = page_end;
#else
    uint full_page_begin = (begin0 + 31u) >> 5u;
    uint full_page_end = kv_end >> 5u;
#endif
    uint plain_begin = max((begin0 + 31u) >> 5u, (begin1 + 31u) >> 5u);
    uint plain_end = min(kv_end >> 5u, (pos0 + 1u) >> 5u);
    uint ring_pages = p.ring >> 5u;
    uint kv_base_pages = kv_base >> 5u;

#if KV_Q8
    threadgroup int8_t q_smem[32][128];
    threadgroup float q_scale[32];
    alignas(16) threadgroup int8_t p_smem[4][32][32];
    threadgroup float p_sc[4][32];
#else
    threadgroup half q_smem[32][128];
    alignas(16) threadgroup half p_smem[4][32][32];
#endif
    threadgroup float red[4][32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_rescale[32];
    threadgroup atomic_uint raised_mask;

    for (uint r = uint(sg); r < 32u; r += 4u) {
        uint dt = r >> 4u;
        uint qh = kvh * 16u + (r & 15u);
        if (dt < tile_n) {
            device const float4 *q4 = reinterpret_cast<device const float4 *>(
                q + (ulong(q_row0 + dt) * ulong(heads) + ulong(qh)) * 128u);
#if KV_Q8
            float4 qv = q4[lane];
            float qa = simd_max(max(max(abs(qv.x), abs(qv.y)), max(abs(qv.z), abs(qv.w))));
            float qsc = qa / 127.0f;
            bool q_nz = (qsc > 1e-30f);
            float q_inv = q_nz ? (1.0f / qsc) : 0.0f;
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) =
                char4(rint(clamp(qv * q_inv, -127.0f, 127.0f)));
            if (lane == 0u) q_scale[r] = q_nz ? (qsc * SCORE_SCALE) : 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) =
                half4(clamp(q4[lane], -65504.0f, 65504.0f));
#endif
        } else {
#if KV_Q8
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) = char4(0);
            if (lane == 0u) q_scale[r] = 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) = half4(0.0h);
#endif
        }
    }
    if (tid < 32u) {
        // Inactive rows (when tile_n == 1) use 0.0f reference so exp2(0 - 0) = 1.0 never trips raised_mask.
        row_m[tid] = (tid < tile_n * 16u) ? -INFINITY : 0.0f;
        row_l[tid] = 0.0f;
        row_rescale[tid] = 1.0f;
    }
    if (tid == 0u) {
        atomic_store_explicit(&raised_mask, 0u, memory_order_relaxed);
    }

    uint lane_x = ((uint(lane) >> 3u) & 1u) * 8u + (uint(lane) & 1u) * 4u;
    uint lane_y = ((uint(lane) >> 4u) & 1u) * 4u + ((uint(lane) >> 1u) & 3u);

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
#if KV_Q8
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
#else
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto q_tile_t = tensor(&q_smem[0][0], extents<int, 128, 32>(), array<int, 2>{1, 128});
    auto phys_page = [&](uint pg) __attribute__((always_inline)) {
#if ATTN_LOCAL
        return kv_base_pages + ((p.window != 0u) ? (pg % ring_pages) : pg);
#else
        return kv_base_pages + pg;
#endif
    };
#if KV_Q8
    auto make_k_dev = [&](uint ppage) __attribute__((always_inline)) {
        device int8_t *kp = cache_b + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8320u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint ppage) __attribute__((always_inline)) {
        device int8_t *vp = cache_b + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8320u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#else
    auto make_k_dev = [&](uint ppage) __attribute__((always_inline)) {
        device half *kp = cache_h + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint ppage) __attribute__((always_inline)) {
        device half *vp = cache_h + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#endif
    auto make_p_tile = [&](uint p_idx) __attribute__((always_inline)) {
        return tensor(&p_smem[p_idx][0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    };

    using KDev = decltype(make_k_dev(0u));
    using VDev = decltype(make_v_dev(0u));
    using PTile = decltype(make_p_tile(0u));
#if KV_Q8
    float acc[32];
    #pragma unroll
    for (uint k = 0u; k < 32u; ++k) acc[k] = 0.0f;
#else
    auto acc = op_pv.template get_destination_cooperative_tensor<PTile, VDev, float>();
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Main loop over all complete 32-token pages [full_page_begin, full_page_end):
    // `scores` is NEVER live across any threadgroup_barrier or `acc *= sc`, keeping
    // register pressure minimal. `can_retry` guarantees at most one raise per `first`
    // so even NaN/Inf inputs can never infinite-loop.
    bool raise = true;
    bool can_retry = true;
    for (uint first = full_page_begin; first < full_page_end; ) {
        if (!raise && can_retry && first >= plain_begin && plain_end >= first + 4u && (!ATTN_LOCAL || ring_pages >= 4u)) {
#if ATTN_LOCAL
            uint pp0 = (p.window != 0u) ? (first % ring_pages) : first;
#else
            uint pp0 = first;
#endif
            float m_reg[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) m_reg[r] = row_m[lane_y + r * 8u];
#if KV_Q8
            float qsc_reg[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) qsc_reg[r] = q_scale[lane_y + r * 8u];
#endif
            do {
                uint pg_k = pp0 + uint(sg);
#if ATTN_LOCAL
                if (p.window != 0u && pg_k >= ring_pages) pg_k -= ring_pages;
#endif
                uint ppage_k = kv_base_pages + pg_k;
                auto k_dev = make_k_dev(ppage_k);
                {
#if KV_Q8
                    ulong pbase = (ulong(ppage_k) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                    device const half *vs_p = reinterpret_cast<device const half *>(cache_b + pbase + 8256u);
                    float4 ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                    float4 ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                    float4 vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                    float4 vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
                    auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
#else
                    auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
#endif
                    op_qk.run(q_tile_t, k_dev, scores);
                    uint local_raise = 0u;
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        uint row = lane_y + r * 8u;
                        float m_cur = m_reg[r];
#if KV_Q8
                        float qsc = qsc_reg[r];
                        uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                        float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ksc0);
                        float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * ksc1);
                        float4 w0 = fast::exp2(sv0 - m_cur);
                        float4 w1 = fast::exp2(sv1 - m_cur);
                        float ps = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                        float4 wv0 = w0 * vsc0;
                        float4 wv1 = w1 * vsc1;
                        float hi = attn_row_max(max(
                            max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                            max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                        bool nz = (hi > 1e-30f);
                        float inv = nz ? (127.0f / hi) : 0.0f;
                        *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x]) =
                            char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                        *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x + 16u]) =
                            char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                        if (!(ps < CHUNK_MOST_WEIGHT)) local_raise |= (1u << row);
                        float rs = attn_row_sum(ps);
                        if (lane_x == 0u) {
                            red[sg][row] = rs;
                            p_sc[sg][row] = nz ? (hi * (1.0f / 127.0f)) : 0.0f;
                        }
#else
                        float ps = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
                            float4 w = fast::exp2(sv - m_cur);
                            ps += (w.x + w.y) + (w.z + w.w);
                            *reinterpret_cast<threadgroup half4 *>(&p_smem[sg][row][lane_x + j * 16u]) = half4(w);
                        }
                        if (!(ps < CHUNK_MOST_WEIGHT)) local_raise |= (1u << row);
                        float rs = attn_row_sum(ps);
                        if (lane_x == 0u) red[sg][row] = rs;
#endif
                    }
                    if (local_raise != 0u) {
                        atomic_fetch_or_explicit(&raised_mask, local_raise, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&raised_mask, memory_order_relaxed) != 0u) {
                    raise = true;
                    break;
                }
                if (tid < 32u) {
                    row_l[tid] += (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
                }
                #pragma clang loop unroll(disable)
                for (uint pi = 0u; pi < 4u; ++pi) {
                    uint pg_v = pp0 + pi;
#if ATTN_LOCAL
                    if (p.window != 0u && pg_v >= ring_pages) pg_v -= ring_pages;
#endif
                    auto pt = make_p_tile(pi);
                    auto vd = make_v_dev(kv_base_pages + pg_v);
#if KV_Q8
                    auto oi = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
                    op_pv.run(pt, vd, oi);
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        float psc = p_sc[pi][lane_y + r * 8u];
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            acc[e0]      += float(oi[e0])      * psc;
                            acc[e0 + 1u] += float(oi[e0 + 1u]) * psc;
                            acc[e0 + 2u] += float(oi[e0 + 2u]) * psc;
                            acc[e0 + 3u] += float(oi[e0 + 3u]) * psc;
                        }
                    }
#else
                    op_pv.run(pt, vd, acc);
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                first += 4u;
                pp0 += 4u;
#if ATTN_LOCAL
                if (p.window != 0u && pp0 >= ring_pages) pp0 -= ring_pages;
#endif
            } while (plain_end >= first + 4u);
            continue;
        }

        // General full-page step: rare reference raise OR SWA/causal boundary full page.
        uint pg = first + uint(sg);
        bool held = (pg < full_page_end);
        uint j_sg = pg << 5u;

        if (raise) {
            {
#if KV_Q8
                float4 ksc0 = float4(0.0f), ksc1 = float4(0.0f);
                auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
                if (held) {
                    uint pp = phys_page(pg);
                    ulong pbase = (ulong(pp) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                    ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                    ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                    auto k_dev = make_k_dev(pp);
                    op_qk.run(q_tile_t, k_dev, scores);
                }
#else
                auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
                if (held) {
                    auto k_dev = make_k_dev(phys_page(pg));
                    op_qk.run(q_tile_t, k_dev, scores);
                }
#endif
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint row = lane_y + r * 8u;
                    bool active = (r < tile_n * 2u);
                    uint r_beg = (r < 2u) ? begin0 : begin1;
                    uint r_end = (r < 2u) ? pos0 : pos1;
                    float bmax = -INFINITY;
                    if (held && active) {
#if KV_Q8
                        float qsc = q_scale[row];
#endif
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            uint col0 = lane_x + j * 16u;
                            uint4 kj = j_sg + uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                            bool4 vis = (kj >= r_beg) && (kj <= r_end);
#if KV_Q8
                            float4 ksc_safe = select(float4(0.0f), (j == 0u) ? ksc0 : ksc1, vis);
                            float4 sv = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ksc_safe);
#else
                            float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
#endif
                            sv = select(float4(-INFINITY), sv, vis);
                            bmax = max(bmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
                        }
                    }
                    float rm = attn_row_max(bmax);
                    if (lane_x == 0u) red[sg][row] = rm;
                }
            }
            // `scores` is dead before barrier and before rescaling `acc`.
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                uint rmask = atomic_load_explicit(&raised_mask, memory_order_relaxed);
                float rm = max(max(red[0][tid], red[1][tid]), max(red[2][tid], red[3][tid]));
                float m_old = row_m[tid];
                bool want_raise = (m_old <= -1e30f) || ((rmask & (1u << tid)) != 0u);
                if (tid < tile_n * 16u && want_raise && rm > -1e30f) {
                    float m_new = max(m_old, rm - CHUNK_HEAD);
                    float sc = (m_old > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                    row_m[tid] = m_new;
                    row_rescale[tid] = sc;
                    row_l[tid] *= sc;
                } else {
                    row_rescale[tid] = 1.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    atomic_store_explicit(&raised_mask, 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float sc = row_rescale[lane_y + r * 8u];
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    acc[e0] *= sc;
                    acc[e0 + 1u] *= sc;
                    acc[e0 + 2u] *= sc;
                    acc[e0 + 3u] *= sc;
                }
            }
            raise = false;
            can_retry = false;
            continue;
        }

        {
#if KV_Q8
            float4 ksc0 = float4(0.0f), ksc1 = float4(0.0f);
            float4 vsc0 = float4(0.0f), vsc1 = float4(0.0f);
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
            if (held) {
                uint pp = phys_page(pg);
                ulong pbase = (ulong(pp) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                device const half *vs_p = reinterpret_cast<device const half *>(cache_b + pbase + 8256u);
                ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
                auto k_dev = make_k_dev(pp);
                op_qk.run(q_tile_t, k_dev, scores);
            }
#else
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
            if (held) {
                auto k_dev = make_k_dev(phys_page(pg));
                op_qk.run(q_tile_t, k_dev, scores);
            }
#endif
            uint local_raise = 0u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint row = lane_y + r * 8u;
                bool active = (r < tile_n * 2u);
                uint r_beg = (r < 2u) ? begin0 : begin1;
                uint r_end = (r < 2u) ? pos0 : pos1;
                float m_cur = row_m[row];
                float ps = 0.0f;
#if KV_Q8
                float qsc = q_scale[row];
                float p_hi = 0.0f;
                if (held) {
                    if (can_retry && active && m_cur <= -1e30f && (j_sg <= r_end && j_sg + 32u > r_beg)) {
                        local_raise |= (1u << row);
                    }
                    uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                    uint4 kj0 = j_sg + uint4(lane_x, lane_x + 1u, lane_x + 2u, lane_x + 3u);
                    uint4 kj1 = j_sg + uint4(lane_x + 16u, lane_x + 17u, lane_x + 18u, lane_x + 19u);
                    bool4 vis0 = bool4(active) && (kj0 >= r_beg) && (kj0 <= r_end);
                    bool4 vis1 = bool4(active) && (kj1 >= r_beg) && (kj1 <= r_end);
                    float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * select(float4(0.0f), ksc0, vis0));
                    float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * select(float4(0.0f), ksc1, vis1));
                    float4 w0 = (m_cur > -1e30f)
                        ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv0 - m_cur, vis0)), vis0)
                        : float4(0.0f);
                    float4 w1 = (m_cur > -1e30f)
                        ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv1 - m_cur, vis1)), vis1)
                        : float4(0.0f);
                    ps = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                    float4 wv0 = w0 * select(float4(0.0f), vsc0, vis0);
                    float4 wv1 = w1 * select(float4(0.0f), vsc1, vis1);
                    p_hi = attn_row_max(max(
                        max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                        max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                    bool nz = (p_hi > 1e-30f);
                    float inv = nz ? (127.0f / p_hi) : 0.0f;
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x]) =
                        char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x + 16u]) =
                        char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                    if (can_retry && active && !(ps < CHUNK_MOST_WEIGHT)) {
                        local_raise |= (1u << row);
                    }
                }
                float rs = attn_row_sum(ps);
                if (lane_x == 0u) {
                    red[sg][row] = rs;
                    p_sc[sg][row] = (p_hi > 1e-30f) ? (p_hi * (1.0f / 127.0f)) : 0.0f;
                }
#else
                if (held) {
                    if (can_retry && active && m_cur <= -1e30f && (j_sg <= r_end && j_sg + 32u > r_beg)) {
                        local_raise |= (1u << row);
                    }
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                        uint col0 = lane_x + j * 16u;
                        float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
                        uint4 kj = j_sg + uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                        bool4 vis = bool4(active) && (kj >= r_beg) && (kj <= r_end);
                        float4 w = (m_cur > -1e30f)
                            ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv - m_cur, vis)), vis)
                            : float4(0.0f);
                        ps += (w.x + w.y) + (w.z + w.w);
                        *reinterpret_cast<threadgroup half4 *>(&p_smem[sg][row][col0]) = half4(w);
                    }
                    if (can_retry && active && !(ps < CHUNK_MOST_WEIGHT)) {
                        local_raise |= (1u << row);
                    }
                }
                float rs = attn_row_sum(ps);
                if (lane_x == 0u) red[sg][row] = rs;
#endif
            }
            if (local_raise != 0u) {
                atomic_fetch_or_explicit(&raised_mask, local_raise, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (can_retry && atomic_load_explicit(&raised_mask, memory_order_relaxed) != 0u) {
            raise = true;
            continue;
        }
        if (tid < 32u) {
            row_l[tid] += (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
        }

        #pragma clang loop unroll(disable)
        for (uint pi = 0u; pi < 4u; ++pi) {
            if (first + pi >= full_page_end) break;
            auto pt = make_p_tile(pi);
            auto vd = make_v_dev(phys_page(first + pi));
#if KV_Q8
            auto oi = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
            op_pv.run(pt, vd, oi);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float psc = p_sc[pi][lane_y + r * 8u];
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    acc[e0]      += float(oi[e0])      * psc;
                    acc[e0 + 1u] += float(oi[e0 + 1u]) * psc;
                    acc[e0 + 2u] += float(oi[e0 + 2u]) * psc;
                    acc[e0 + 3u] += float(oi[e0 + 3u]) * psc;
                }
            }
#else
            op_pv.run(pt, vd, acc);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        can_retry = true;
        first += 4u;
    }

#if !KV_Q8
    // Zero-SLM scalar epilogue for at most 2 partial boundary pages (SWA unaligned head and/or
    // causal partial tail, <= 62 tokens total). Never reads out-of-range K/V -> 100% NaN/Inf-immune
    // and avoids adding `cross_kv` or extra `op_qk`/`op_pv` instances to the kernel!
    uint edge_pages[2];
    uint n_edge = 0u;
    if ((begin0 & 31u) != 0u && page_begin < page_end) {
        edge_pages[n_edge++] = page_begin;
    }
    if ((kv_end & 31u) != 0u && page_end > 0u) {
        uint last_pg = page_end - 1u;
        if (n_edge == 0u || last_pg != edge_pages[0]) {
            edge_pages[n_edge++] = last_pg;
        }
    }
    for (uint ei = 0u; ei < n_edge; ++ei) {
        uint ep = edge_pages[ei];
        uint j_ep = ep << 5u;
        uint ppage = phys_page(ep);
        ulong kbase = (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u;
        threadgroup float *sc_slm = reinterpret_cast<threadgroup float *>(&p_smem[2][0][0]);
        uint c_lo = (begin0 > j_ep) ? (begin0 - j_ep) : 0u;
        uint c_hi = min(32u, kv_end - j_ep);

        for (uint row = uint(sg); row < tile_n * 16u; row += 4u) {
            uint r_beg = (row < 16u) ? begin0 : begin1;
            uint r_end = (row < 16u) ? pos0 : pos1;
            float4 qv = float4(*reinterpret_cast<threadgroup const half4 *>(&q_smem[row][uint(lane) * 4u]));
            float rmax = -INFINITY;
            for (uint c = c_lo; c < c_hi; ++c) {
                uint kj = j_ep + c;
                if (kj >= r_beg && kj <= r_end) {
                    float4 kv = float4(*reinterpret_cast<device const half4 *>(cache_h + kbase + ulong(c) * 128u + ulong(lane) * 4u));
                    float s = simd_sum(dot(qv, kv)) * SCORE_SCALE;
                    if (lane == 0u) sc_slm[row * 32u + c] = s;
                    rmax = max(rmax, s);
                } else if (lane == 0u) {
                    sc_slm[row * 32u + c] = -INFINITY;
                }
            }
            if (lane == 0u) {
                float m_old = row_m[row];
                float m_new = max(m_old, rmax);
                float sc = (m_old > -1e30f && m_new > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                if (rmax <= -1e30f) sc = 1.0f;
                row_m[row] = m_new;
                row_rescale[row] = sc;
                row_l[row] *= sc;
                float l_add = 0.0f;
                for (uint c = c_lo; c < c_hi; ++c) {
                    float s = sc_slm[row * 32u + c];
                    float w = (s > -1e30f) ? fast::exp2(s - m_new) : 0.0f;
                    l_add += w;
                    p_smem[0][row][c] = half(w);
                }
                row_l[row] += l_add;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale `acc` and accumulate V for [c_lo, c_hi) directly into `acc`!
        ulong vbase = kbase + 4096u + ulong(sg) * 1024u;
        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint row = lane_y + r * 8u;
            bool active = (row < tile_n * 16u);
            float sc = active ? row_rescale[row] : 1.0f;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                uint d0 = lane_x + j * 16u;
                float4 a = float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]) * sc;
                if (active) {
                    for (uint c = c_lo; c < c_hi; ++c) {
                        float w = float(p_smem[0][row][c]);
                        if (w != 0.0f) {
                            a.x += w * float(cache_h[vbase + ulong(d0) * 32u + ulong(c)]);
                            a.y += w * float(cache_h[vbase + ulong(d0 + 1u) * 32u + ulong(c)]);
                            a.z += w * float(cache_h[vbase + ulong(d0 + 2u) * 32u + ulong(c)]);
                            a.w += w * float(cache_h[vbase + ulong(d0 + 3u) * 32u + ulong(c)]);
                        }
                    }
                }
                acc[e0] = a.x;
                acc[e0 + 1u] = a.y;
                acc[e0 + 2u] = a.z;
                acc[e0 + 3u] = a.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#endif

    // Write gated FP32 output.
#if KV_Q8
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint row = lane_y + r * 8u;
        uint dt = row >> 4u;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * 16u + (row & 15u);
        float inv_l = (row_l[row] > 0.0f) ? (1.0f / row_l[row]) : 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
            uint d0 = uint(sg) * 32u + lane_x + j * 16u;
            ulong idx = (ulong(tok) * ulong(heads) + ulong(qh)) * 128u + ulong(d0);
            float4 val = float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]) * inv_l;
#if ATTN_GATED
            float4 gv = *reinterpret_cast<device const float4 *>(gate + idx);
            val /= (float4(1.0f) + exp(-gv));
#endif
            *reinterpret_cast<device float4 *>(out + idx) = val;
        }
    }
#else
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row >> 4u;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * 16u + (row & 15u);
        uint d = uint(sg) * 32u + uint(c[0]);
        float inv_l = (row_l[row] > 0.0f) ? (1.0f / row_l[row]) : 0.0f;
        ulong idx = (ulong(tok) * ulong(heads) + ulong(qh)) * 128u + ulong(d);
        float val = acc[e] * inv_l;
#if ATTN_GATED
        val /= (1.0f + exp(-gate[idx]));
#endif
        out[idx] = val;
    }
#endif
}

#elif ATTN_OP == 3 && ATTN_HAS_MPP && KV_PAGED == 1 && ATTN_SPLITS > 1
// ============================================================================
// Lean Zero-cross_kv Split-KV NAX FlashDecoding for Tree/Causal Verify (M=32, GQA=16, KV_PAGED=1, FP16 or INT8).
// Drops SLM from 24.9 KiB -> 16.9 KiB FP16 / 12.9 KiB INT8 (higher occupancy) and keeps `scores` dead
// across all threadgroup_barriers using the lazy-reference `plain` loop over complete history pages,
// with zero-SLM scalar epilogues on split 0 for partial edge pages and the <=32-node tree block.
// ============================================================================
kernel void main0(
    device const float *q [[buffer(0)]],
#if KV_Q8
    device int8_t *cache_b [[buffer(1)]],
#else
    device half *cache_h [[buffer(1)]],
#endif
    device float *p_out [[buffer(2)]],
    device float2 *p_stats [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
#if ATTN_BATCHED
    device const uint *batch_meta [[buffer(5)]],
    constant AttnParams &p [[buffer(6)]],
#else
    constant AttnParams &p [[buffer(5)]],
#endif
    uint2 tg [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr float SCORE_SCALE = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float CHUNK_HEAD = 4.0f;
    constexpr float CHUNK_MOST_WEIGHT = 32768.0f;

    uint tid = uint(sg) * 32u + uint(lane);
    uint q_tile = tg.x;
    uint heads = p.k;
    uint kv_heads = p.m;
    uint kvh = tg.y % kv_heads;
    uint split = tg.y / kv_heads;

#if ATTN_BATCHED
    device const uint4 *brows = reinterpret_cast<device const uint4 *>(batch_meta + BATCH_ROWS_OFF);
    device const uint *banc = batch_meta + BATCH_ANC_OFF;
    device const BatchTile *btiles = reinterpret_cast<device const BatchTile *>(batch_meta + BATCH_TILES_OFF);
    BatchTile bt = btiles[q_tile];
    uint q_row0 = bt.row0;
    uint tile_n = bt.tile_n;
    uint slot_pos = bt.slot_pos;
    uint slot_row0 = bt.slot_row0;
    uint slot_n = bt.slot_n;
    uint kv_base = (p.window != 0u) ? bt.swa_base : bt.glob_base;
    uint tg_tok0 = q_row0 - slot_row0;
    bool is_tree = (bt.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return brows[slot_row0 + local_t].x; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return banc[slot_row0 + local_t]; };
#else
    uint tg_tok0 = q_tile * 2u;
    if (tg_tok0 >= f.n) return;
    uint tile_n = min(2u, f.n - tg_tok0);
    uint q_row0 = tg_tok0;
    uint slot_pos = f.pos;
    uint slot_n = f.n;
    uint kv_base = 0u;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    bool is_tree = (f.flags == 2u);
    auto row_pos_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[8u + local_t]; };
    auto row_anc_at = [&](uint local_t) __attribute__((always_inline)) { return f_ext[264u + local_t]; };
#endif

    uint pos0 = is_tree ? row_pos_at(tg_tok0) : (slot_pos + tg_tok0);
    uint pos1 = (tile_n > 1u) ? (is_tree ? row_pos_at(tg_tok0 + 1u) : (slot_pos + tg_tok0 + 1u)) : pos0;
    // ATTN_OP == 3 is only compiled for Global (non-local) paged FP16 layers.
    const uint begin0 = 0u;
    const uint begin1 = 0u;
    uint anc0 = is_tree ? row_anc_at(tg_tok0) : 0u;
    uint anc1 = (is_tree && tile_n > 1u) ? row_anc_at(tg_tok0 + 1u) : 0u;

    uint kv_begin = min(begin0, begin1);
    uint kv_end = is_tree ? slot_pos : (slot_pos + tg_tok0 + tile_n);
    uint page_begin = kv_begin >> 5u;
    uint page_end = (kv_end + 31u) >> 5u;
#if KV_Q8
    uint full_page_begin = page_begin;
    uint full_page_end = page_end;
#else
    uint full_page_begin = (kv_begin + 31u) >> 5u;
    uint full_page_end = kv_end >> 5u;
#endif
    uint n_full_pages = (full_page_end > full_page_begin) ? (full_page_end - full_page_begin) : 0u;

    uint n_super = (n_full_pages + 3u) >> 2u;
    uint super_per_split = (n_super + ATTN_SPLITS - 1u) / ATTN_SPLITS;
    uint sp_first = full_page_begin + (split * super_per_split) * 4u;
    uint sp_end = min(full_page_begin + ((split + 1u) * super_per_split) * 4u, full_page_end);
    bool has_full = (sp_first < sp_end);
#if KV_Q8
    const bool has_edges = false;
#else
    bool has_edges = (split == 0u) && (kv_end > kv_begin)
                                   && ((((kv_begin & 31u) != 0u) && (page_begin < page_end))
                                       || (((kv_end & 31u) != 0u) && (page_end > 0u)));
#endif
    bool do_tree_blk = is_tree && (split == 0u);

    if (!has_full && !has_edges && !do_tree_blk) {
        if (tid < 32u) {
            uint dt = tid >> 4u;
            if (dt < tile_n) {
                uint tok = q_row0 + dt;
                uint qh = kvh * 16u + (tid & 15u);
                ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
                p_stats[st_idx] = float2(-INFINITY, 0.0f);
            }
        }
        return;
    }

    uint max_begin = max(begin0, begin1);
    uint plain_begin = max((kv_begin + 31u) >> 5u, (max_begin + 31u) >> 5u);
    uint min_end_excl = is_tree ? slot_pos : (slot_pos + tg_tok0 + 1u);
    uint plain_end = min(kv_end >> 5u, min_end_excl >> 5u);
    uint kv_base_pages = kv_base >> 5u;

#if KV_Q8
    threadgroup int8_t q_smem[32][128];
    threadgroup float q_scale[32];
    alignas(16) threadgroup int8_t p_smem[4][32][32];
    threadgroup float p_sc[4][32];
#else
    threadgroup half q_smem[32][128];
    alignas(16) threadgroup half p_smem[4][32][32];
#endif
    threadgroup float red[4][32];
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    threadgroup float row_rescale[32];
    threadgroup atomic_uint raised_mask;

    for (uint r = uint(sg); r < 32u; r += 4u) {
        uint dt = r >> 4u;
        uint qh = kvh * 16u + (r & 15u);
        if (dt < tile_n) {
            device const float4 *q4 = reinterpret_cast<device const float4 *>(
                q + (ulong(q_row0 + dt) * ulong(heads) + ulong(qh)) * 128u);
#if KV_Q8
            float4 qv = q4[lane];
            float qa = simd_max(max(max(abs(qv.x), abs(qv.y)), max(abs(qv.z), abs(qv.w))));
            float qsc = qa / 127.0f;
            bool q_nz = (qsc > 1e-30f);
            float q_inv = q_nz ? (1.0f / qsc) : 0.0f;
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) =
                char4(rint(clamp(qv * q_inv, -127.0f, 127.0f)));
            if (lane == 0u) q_scale[r] = q_nz ? (qsc * SCORE_SCALE) : 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) =
                half4(clamp(q4[lane], -65504.0f, 65504.0f));
#endif
        } else {
#if KV_Q8
            *reinterpret_cast<threadgroup char4 *>(&q_smem[r][uint(lane) * 4u]) = char4(0);
            if (lane == 0u) q_scale[r] = 0.0f;
#else
            *reinterpret_cast<threadgroup half4 *>(&q_smem[r][uint(lane) * 4u]) = half4(0.0h);
#endif
        }
    }
    if (tid < 32u) {
        row_m[tid] = (tid < tile_n * 16u) ? -INFINITY : 0.0f;
        row_l[tid] = 0.0f;
        row_rescale[tid] = 1.0f;
    }
    if (tid == 0u) {
        atomic_store_explicit(&raised_mask, 0u, memory_order_relaxed);
    }

    uint lane_x = ((uint(lane) >> 3u) & 1u) * 8u + (uint(lane) & 1u) * 4u;
    uint lane_y = ((uint(lane) >> 4u) & 1u) * 4u + ((uint(lane) >> 1u) & 3u);

    constexpr auto desc_qk = matmul2d_descriptor(
        32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
#if KV_Q8
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
#else
    constexpr auto desc_pv = matmul2d_descriptor(
        32, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
#endif
    matmul2d<desc_qk, execution_simdgroup> op_qk;
    matmul2d<desc_pv, execution_simdgroup> op_pv;

    auto q_tile_t = tensor(&q_smem[0][0], extents<int, 128, 32>(), array<int, 2>{1, 128});
    auto phys_page = [&](uint pg) __attribute__((always_inline)) {
        return kv_base_pages + pg;
    };
#if KV_Q8
    auto make_k_dev = [&](uint ppage) __attribute__((always_inline)) {
        device int8_t *kp = cache_b + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8320u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint ppage) __attribute__((always_inline)) {
        device int8_t *vp = cache_b + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8320u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#else
    auto make_k_dev = [&](uint ppage) __attribute__((always_inline)) {
        device half *kp = cache_h + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u;
        return tensor(kp, extents<int, 128, 32>(), array<int, 2>{1, 128});
    };
    auto make_v_dev = [&](uint ppage) __attribute__((always_inline)) {
        device half *vp = cache_h + (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(sg) * 1024u;
        return tensor(vp, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
#endif
    auto make_p_tile = [&](uint p_idx) __attribute__((always_inline)) {
        return tensor(&p_smem[p_idx][0][0], extents<int, 32, 32>(), array<int, 2>{1, 32});
    };

    using KDev = decltype(make_k_dev(0u));
    using VDev = decltype(make_v_dev(0u));
    using PTile = decltype(make_p_tile(0u));
#if KV_Q8
    float acc[32];
    #pragma unroll
    for (uint k = 0u; k < 32u; ++k) acc[k] = 0.0f;
#else
    auto acc = op_pv.template get_destination_cooperative_tensor<PTile, VDev, float>();
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (acc.is_valid_element(e)) acc[e] = 0.0f;
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sp_plain_end = min(sp_end, plain_end);
    bool raise = true;
    bool can_retry = true;
    for (uint first = sp_first; first < sp_end; ) {
        if (!raise && can_retry && first >= plain_begin && sp_plain_end >= first + 4u) {
            uint pp0 = first;
            float m_reg[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) m_reg[r] = row_m[lane_y + r * 8u];
#if KV_Q8
            float qsc_reg[4];
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) qsc_reg[r] = q_scale[lane_y + r * 8u];
#endif
            do {
                uint ppage_k = kv_base_pages + pp0 + uint(sg);
                auto k_dev = make_k_dev(ppage_k);
                {
#if KV_Q8
                    ulong pbase = (ulong(ppage_k) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                    device const half *vs_p = reinterpret_cast<device const half *>(cache_b + pbase + 8256u);
                    float4 ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                    float4 ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                    float4 vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                    float4 vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
                    auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
#else
                    auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
#endif
                    op_qk.run(q_tile_t, k_dev, scores);
                    uint local_raise = 0u;
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        uint row = lane_y + r * 8u;
                        float m_cur = m_reg[r];
#if KV_Q8
                        float qsc = qsc_reg[r];
                        uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                        float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ksc0);
                        float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * ksc1);
                        float4 w0 = fast::exp2(sv0 - m_cur);
                        float4 w1 = fast::exp2(sv1 - m_cur);
                        float ps = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                        float4 wv0 = w0 * vsc0;
                        float4 wv1 = w1 * vsc1;
                        float hi = attn_row_max(max(
                            max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                            max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                        bool nz = (hi > 1e-30f);
                        float inv = nz ? (127.0f / hi) : 0.0f;
                        *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x]) =
                            char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                        *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x + 16u]) =
                            char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                        if (!(ps < CHUNK_MOST_WEIGHT)) local_raise |= (1u << row);
                        float rs = attn_row_sum(ps);
                        if (lane_x == 0u) {
                            red[sg][row] = rs;
                            p_sc[sg][row] = nz ? (hi * (1.0f / 127.0f)) : 0.0f;
                        }
#else
                        float ps = 0.0f;
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
                            float4 w = fast::exp2(sv - m_cur);
                            ps += (w.x + w.y) + (w.z + w.w);
                            *reinterpret_cast<threadgroup half4 *>(&p_smem[sg][row][lane_x + j * 16u]) = half4(w);
                        }
                        if (!(ps < CHUNK_MOST_WEIGHT)) local_raise |= (1u << row);
                        float rs = attn_row_sum(ps);
                        if (lane_x == 0u) red[sg][row] = rs;
#endif
                    }
                    if (local_raise != 0u) {
                        atomic_fetch_or_explicit(&raised_mask, local_raise, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (atomic_load_explicit(&raised_mask, memory_order_relaxed) != 0u) {
                    raise = true;
                    break;
                }
                if (tid < 32u) {
                    row_l[tid] += (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
                }
                #pragma clang loop unroll(disable)
                for (uint pi = 0u; pi < 4u; ++pi) {
                    uint pg_v = pp0 + pi;
                    auto pt = make_p_tile(pi);
                    auto vd = make_v_dev(kv_base_pages + pg_v);
#if KV_Q8
                    auto oi = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
                    op_pv.run(pt, vd, oi);
                    #pragma unroll
                    for (uint r = 0u; r < 4u; ++r) {
                        float psc = p_sc[pi][lane_y + r * 8u];
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            acc[e0]      += float(oi[e0])      * psc;
                            acc[e0 + 1u] += float(oi[e0 + 1u]) * psc;
                            acc[e0 + 2u] += float(oi[e0 + 2u]) * psc;
                            acc[e0 + 3u] += float(oi[e0 + 3u]) * psc;
                        }
                    }
#else
                    op_pv.run(pt, vd, acc);
#endif
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                first += 4u;
                pp0 += 4u;
            } while (sp_plain_end >= first + 4u);
            continue;
        }

        uint pg = first + uint(sg);
        bool held = (pg < sp_end);
        uint j_sg = pg << 5u;

        if (raise) {
            {
#if KV_Q8
                float4 ksc0 = float4(0.0f), ksc1 = float4(0.0f);
                auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
                if (held) {
                    uint pp = phys_page(pg);
                    ulong pbase = (ulong(pp) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                    ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                    ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                    auto k_dev = make_k_dev(pp);
                    op_qk.run(q_tile_t, k_dev, scores);
                }
#else
                auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
                if (held) {
                    auto k_dev = make_k_dev(phys_page(pg));
                    op_qk.run(q_tile_t, k_dev, scores);
                }
#endif
                #pragma unroll
                for (uint r = 0u; r < 4u; ++r) {
                    uint row = lane_y + r * 8u;
                    bool active = (r < tile_n * 2u);
                    uint r_beg = (r < 2u) ? begin0 : begin1;
                    uint r_end_excl = is_tree ? slot_pos : (((r < 2u) ? pos0 : pos1) + 1u);
                    float bmax = -INFINITY;
                    if (held && active) {
#if KV_Q8
                        float qsc = q_scale[row];
#endif
                        #pragma unroll
                        for (uint j = 0u; j < 2u; ++j) {
                            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                            uint col0 = lane_x + j * 16u;
                            uint4 kj = j_sg + uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                            bool4 vis = (kj >= r_beg) && (kj < r_end_excl);
#if KV_Q8
                            float4 ksc_safe = select(float4(0.0f), (j == 0u) ? ksc0 : ksc1, vis);
                            float4 sv = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * ksc_safe);
#else
                            float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
#endif
                            sv = select(float4(-INFINITY), sv, vis);
                            bmax = max(bmax, max(max(sv.x, sv.y), max(sv.z, sv.w)));
                        }
                    }
                    float rm = attn_row_max(bmax);
                    if (lane_x == 0u) red[sg][row] = rm;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 32u) {
                uint rmask = atomic_load_explicit(&raised_mask, memory_order_relaxed);
                float rm = max(max(red[0][tid], red[1][tid]), max(red[2][tid], red[3][tid]));
                float m_old = row_m[tid];
                bool want_raise = (m_old <= -1e30f) || ((rmask & (1u << tid)) != 0u);
                if (tid < tile_n * 16u && want_raise && rm > -1e30f) {
                    float m_new = max(m_old, rm - CHUNK_HEAD);
                    float sc = (m_old > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                    row_m[tid] = m_new;
                    row_rescale[tid] = sc;
                    row_l[tid] *= sc;
                } else {
                    row_rescale[tid] = 1.0f;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    atomic_store_explicit(&raised_mask, 0u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float sc = row_rescale[lane_y + r * 8u];
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    acc[e0] *= sc;
                    acc[e0 + 1u] *= sc;
                    acc[e0 + 2u] *= sc;
                    acc[e0 + 3u] *= sc;
                }
            }
            raise = false;
            can_retry = false;
            continue;
        }

        {
#if KV_Q8
            float4 ksc0 = float4(0.0f), ksc1 = float4(0.0f);
            float4 vsc0 = float4(0.0f), vsc1 = float4(0.0f);
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, int>();
            if (held) {
                uint pp = phys_page(pg);
                ulong pbase = (ulong(pp) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                device const half *ks_p = reinterpret_cast<device const half *>(cache_b + pbase + 8192u);
                device const half *vs_p = reinterpret_cast<device const half *>(cache_b + pbase + 8256u);
                ksc0 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x));
                ksc1 = float4(*reinterpret_cast<device const half4 *>(ks_p + lane_x + 16u));
                vsc0 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x));
                vsc1 = float4(*reinterpret_cast<device const half4 *>(vs_p + lane_x + 16u));
                auto k_dev = make_k_dev(pp);
                op_qk.run(q_tile_t, k_dev, scores);
            }
#else
            auto scores = op_qk.template get_destination_cooperative_tensor<decltype(q_tile_t), KDev, float>();
            if (held) {
                auto k_dev = make_k_dev(phys_page(pg));
                op_qk.run(q_tile_t, k_dev, scores);
            }
#endif
            uint local_raise = 0u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint row = lane_y + r * 8u;
                bool active = (r < tile_n * 2u);
                uint r_beg = (r < 2u) ? begin0 : begin1;
                uint r_end_excl = is_tree ? slot_pos : (((r < 2u) ? pos0 : pos1) + 1u);
                float m_cur = row_m[row];
                float ps = 0.0f;
#if KV_Q8
                float qsc = q_scale[row];
                float p_hi = 0.0f;
                if (held) {
                    if (can_retry && active && m_cur <= -1e30f && (j_sg < r_end_excl && j_sg + 32u > r_beg)) {
                        local_raise |= (1u << row);
                    }
                    uint e0 = ((r >> 1u) * 16u) + ((r & 1u) * 4u);
                    uint4 kj0 = j_sg + uint4(lane_x, lane_x + 1u, lane_x + 2u, lane_x + 3u);
                    uint4 kj1 = j_sg + uint4(lane_x + 16u, lane_x + 17u, lane_x + 18u, lane_x + 19u);
                    bool4 vis0 = bool4(active) && (kj0 >= r_beg) && (kj0 < r_end_excl);
                    bool4 vis1 = bool4(active) && (kj1 >= r_beg) && (kj1 < r_end_excl);
                    float4 sv0 = float4(int4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u])) * (qsc * select(float4(0.0f), ksc0, vis0));
                    float4 sv1 = float4(int4(scores[e0 + 8u], scores[e0 + 9u], scores[e0 + 10u], scores[e0 + 11u])) * (qsc * select(float4(0.0f), ksc1, vis1));
                    float4 w0 = (m_cur > -1e30f)
                        ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv0 - m_cur, vis0)), vis0)
                        : float4(0.0f);
                    float4 w1 = (m_cur > -1e30f)
                        ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv1 - m_cur, vis1)), vis1)
                        : float4(0.0f);
                    ps = ((w0.x + w0.y) + (w0.z + w0.w)) + ((w1.x + w1.y) + (w1.z + w1.w));
                    float4 wv0 = w0 * select(float4(0.0f), vsc0, vis0);
                    float4 wv1 = w1 * select(float4(0.0f), vsc1, vis1);
                    p_hi = attn_row_max(max(
                        max(max(wv0.x, wv0.y), max(wv0.z, wv0.w)),
                        max(max(wv1.x, wv1.y), max(wv1.z, wv1.w))));
                    bool nz = (p_hi > 1e-30f);
                    float inv = nz ? (127.0f / p_hi) : 0.0f;
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x]) =
                        char4(rint(clamp(wv0 * inv, 0.0f, 127.0f)));
                    *reinterpret_cast<threadgroup char4 *>(&p_smem[sg][row][lane_x + 16u]) =
                        char4(rint(clamp(wv1 * inv, 0.0f, 127.0f)));
                    if (can_retry && active && !(ps < CHUNK_MOST_WEIGHT)) {
                        local_raise |= (1u << row);
                    }
                }
                float rs = attn_row_sum(ps);
                if (lane_x == 0u) {
                    red[sg][row] = rs;
                    p_sc[sg][row] = (p_hi > 1e-30f) ? (p_hi * (1.0f / 127.0f)) : 0.0f;
                }
#else
                if (held) {
                    if (can_retry && active && m_cur <= -1e30f && (j_sg < r_end_excl && j_sg + 32u > r_beg)) {
                        local_raise |= (1u << row);
                    }
                    #pragma unroll
                    for (uint j = 0u; j < 2u; ++j) {
                        uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                        uint col0 = lane_x + j * 16u;
                        float4 sv = float4(scores[e0], scores[e0 + 1u], scores[e0 + 2u], scores[e0 + 3u]) * SCORE_SCALE;
                        uint4 kj = j_sg + uint4(col0, col0 + 1u, col0 + 2u, col0 + 3u);
                        bool4 vis = bool4(active) && (kj >= r_beg) && (kj < r_end_excl);
                        float4 w = (m_cur > -1e30f)
                            ? select(float4(0.0f), fast::exp2(select(float4(-1e30f), sv - m_cur, vis)), vis)
                            : float4(0.0f);
                        ps += (w.x + w.y) + (w.z + w.w);
                        *reinterpret_cast<threadgroup half4 *>(&p_smem[sg][row][col0]) = half4(w);
                    }
                    if (can_retry && active && !(ps < CHUNK_MOST_WEIGHT)) {
                        local_raise |= (1u << row);
                    }
                }
                float rs = attn_row_sum(ps);
                if (lane_x == 0u) red[sg][row] = rs;
#endif
            }
            if (local_raise != 0u) {
                atomic_fetch_or_explicit(&raised_mask, local_raise, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (can_retry && atomic_load_explicit(&raised_mask, memory_order_relaxed) != 0u) {
            raise = true;
            continue;
        }
        if (tid < 32u) {
            row_l[tid] += (red[0][tid] + red[1][tid]) + (red[2][tid] + red[3][tid]);
        }

        #pragma clang loop unroll(disable)
        for (uint pi = 0u; pi < 4u; ++pi) {
            if (first + pi >= sp_end) break;
            auto pt = make_p_tile(pi);
            auto vd = make_v_dev(phys_page(first + pi));
#if KV_Q8
            auto oi = op_pv.template get_destination_cooperative_tensor<PTile, VDev, int>();
            op_pv.run(pt, vd, oi);
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                float psc = p_sc[pi][lane_y + r * 8u];
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    acc[e0]      += float(oi[e0])      * psc;
                    acc[e0 + 1u] += float(oi[e0 + 1u]) * psc;
                    acc[e0 + 2u] += float(oi[e0 + 2u]) * psc;
                    acc[e0 + 3u] += float(oi[e0 + 3u]) * psc;
                }
            }
#else
            op_pv.run(pt, vd, acc);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        can_retry = true;
        first += 4u;
    }

#if !KV_Q8
    // Split 0 zero-SLM scalar epilogue for <=2 partial history boundary pages.
    if (has_edges) {
        uint edge_pages[2];
        uint n_edge = 0u;
        if ((kv_begin & 31u) != 0u && page_begin < page_end && kv_end > kv_begin) {
            edge_pages[n_edge++] = page_begin;
        }
        if ((kv_end & 31u) != 0u && page_end > 0u && kv_end > kv_begin) {
            uint last_pg = page_end - 1u;
            if (n_edge == 0u || last_pg != edge_pages[0]) {
                edge_pages[n_edge++] = last_pg;
            }
        }
        threadgroup float *sc_slm = reinterpret_cast<threadgroup float *>(&p_smem[2][0][0]);
        for (uint ei = 0u; ei < n_edge; ++ei) {
            uint ep = edge_pages[ei];
            uint j_ep = ep << 5u;
            uint ppage = phys_page(ep);
            ulong kbase = (ulong(ppage) * ulong(kv_heads) + ulong(kvh)) * 8192u;
            uint c_lo = (kv_begin > j_ep) ? (kv_begin - j_ep) : 0u;
            uint c_hi = min(32u, kv_end - j_ep);
            for (uint row = uint(sg); row < tile_n * 16u; row += 4u) {
                uint r_beg = (row < 16u) ? begin0 : begin1;
                uint r_end_excl = is_tree ? slot_pos : (((row < 16u) ? pos0 : pos1) + 1u);
                float4 qv = float4(*reinterpret_cast<threadgroup const half4 *>(&q_smem[row][uint(lane) * 4u]));
                float rmax = -INFINITY;
                for (uint c = c_lo; c < c_hi; ++c) {
                    uint kj = j_ep + c;
                    if (kj >= r_beg && kj < r_end_excl) {
                        float4 kv = float4(*reinterpret_cast<device const half4 *>(cache_h + kbase + ulong(c) * 128u + ulong(lane) * 4u));
                        float s = simd_sum(dot(qv, kv)) * SCORE_SCALE;
                        if (lane == 0u) sc_slm[row * 32u + c] = s;
                        rmax = max(rmax, s);
                    } else if (lane == 0u) {
                        sc_slm[row * 32u + c] = -INFINITY;
                    }
                }
                if (lane == 0u) {
                    float m_old = row_m[row];
                    float m_new = max(m_old, rmax);
                    float sc = (m_old > -1e30f && m_new > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                    if (rmax <= -1e30f) sc = 1.0f;
                    row_m[row] = m_new;
                    row_rescale[row] = sc;
                    row_l[row] *= sc;
                    float l_add = 0.0f;
                    for (uint c = c_lo; c < c_hi; ++c) {
                        float s = sc_slm[row * 32u + c];
                        float w = (s > -1e30f) ? fast::exp2(s - m_new) : 0.0f;
                        l_add += w;
                        p_smem[0][row][c] = half(w);
                    }
                    row_l[row] += l_add;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            ulong vbase = kbase + 4096u + ulong(sg) * 1024u;
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                uint row = lane_y + r * 8u;
                bool active = (row < tile_n * 16u);
                float sc = active ? row_rescale[row] : 1.0f;
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) {
                    uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                    uint d0 = lane_x + j * 16u;
                    float4 a = float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]) * sc;
                    if (active) {
                        for (uint c = c_lo; c < c_hi; ++c) {
                            float w = float(p_smem[0][row][c]);
                            if (w != 0.0f) {
                                a.x += w * float(cache_h[vbase + ulong(d0) * 32u + ulong(c)]);
                                a.y += w * float(cache_h[vbase + ulong(d0 + 1u) * 32u + ulong(c)]);
                                a.z += w * float(cache_h[vbase + ulong(d0 + 2u) * 32u + ulong(c)]);
                                a.w += w * float(cache_h[vbase + ulong(d0 + 3u) * 32u + ulong(c)]);
                            }
                        }
                    }
                    acc[e0] = a.x;
                    acc[e0 + 1u] = a.y;
                    acc[e0 + 2u] = a.z;
                    acc[e0 + 3u] = a.w;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
#endif

    // Split 0 zero-SLM scalar epilogue for <=32-node tree block.
    if (do_tree_blk) {
#if KV_Q8
        threadgroup uint *tree_pslot = reinterpret_cast<threadgroup uint *>(&red[0][0]);
        threadgroup float *sc_slm = reinterpret_cast<threadgroup float *>(&p_smem[0][0][0]);
#else
        threadgroup uint *tree_pslot = reinterpret_cast<threadgroup uint *>(&p_smem[1][0][0]);
        threadgroup float *sc_slm = reinterpret_cast<threadgroup float *>(&p_smem[2][0][0]);
#endif
        if (tid < slot_n) {
            tree_pslot[tid] = attn_phys(slot_pos + tid, kv_base, p.ring, p.window);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = uint(sg); row < tile_n * 16u; row += 4u) {
            uint r_beg = (row < 16u) ? begin0 : begin1;
            uint r_anc = (row < 16u) ? anc0 : anc1;
#if KV_Q8
            char4 qv = *reinterpret_cast<threadgroup const char4 *>(&q_smem[row][uint(lane) * 4u]);
            float qsc = q_scale[row];
#else
            float4 qv = float4(*reinterpret_cast<threadgroup const half4 *>(&q_smem[row][uint(lane) * 4u]));
#endif
            float rmax = -INFINITY;
            for (uint c = 0u; c < slot_n; ++c) {
                if ((((r_anc >> c) & 1u) != 0u) && (row_pos_at(c) >= r_beg)) {
                    uint ps = tree_pslot[c];
#if KV_Q8
                    ulong pbase = (ulong(ps >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                    ulong pt = ulong(ps & 31u);
                    char4 kv = *reinterpret_cast<device const char4 *>(cache_b + pbase + pt * 128u + ulong(lane) * 4u);
                    float kd = float(*reinterpret_cast<device const half *>(cache_b + pbase + 8192u + pt * 2u));
                    int idot = int(qv.x) * int(kv.x) + int(qv.y) * int(kv.y) + int(qv.z) * int(kv.z) + int(qv.w) * int(kv.w);
                    float s = float(simd_sum(idot)) * (qsc * kd);
#else
                    ulong kbase = (ulong(ps >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + ulong(ps & 31u) * 128u;
                    float4 kv = float4(*reinterpret_cast<device const half4 *>(cache_h + kbase + ulong(lane) * 4u));
                    float s = simd_sum(dot(qv, kv)) * SCORE_SCALE;
#endif
                    if (lane == 0u) sc_slm[row * 32u + c] = s;
                    rmax = max(rmax, s);
                } else if (lane == 0u) {
                    sc_slm[row * 32u + c] = -INFINITY;
                }
            }
            if (lane == 0u) {
                float m_old = row_m[row];
                float m_new = max(m_old, rmax);
                float sc = (m_old > -1e30f && m_new > -1e30f) ? fast::exp2(m_old - m_new) : 0.0f;
                if (rmax <= -1e30f) sc = 1.0f;
                row_m[row] = m_new;
                row_rescale[row] = sc;
                row_l[row] *= sc;
                float l_add = 0.0f;
                for (uint c = 0u; c < slot_n; ++c) {
                    float s = sc_slm[row * 32u + c];
                    float w = (s > -1e30f) ? fast::exp2(s - m_new) : 0.0f;
                    l_add += w;
#if KV_Q8
                    sc_slm[row * 32u + c] = w;
#else
                    p_smem[0][row][c] = half(w);
#endif
                }
                row_l[row] += l_add;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
            uint row = lane_y + r * 8u;
            bool active = (row < tile_n * 16u);
            float sc = active ? row_rescale[row] : 1.0f;
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) {
                uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
                uint d0 = lane_x + j * 16u;
                float4 a = float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]) * sc;
                if (active) {
                    for (uint c = 0u; c < slot_n; ++c) {
#if KV_Q8
                        float w = sc_slm[row * 32u + c];
                        if (w != 0.0f) {
                            uint ps = tree_pslot[c];
                            ulong pbase = (ulong(ps >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
                            ulong pt = ulong(ps & 31u);
                            float wv = w * float(*reinterpret_cast<device const half *>(cache_b + pbase + 8256u + pt * 2u));
                            ulong vbase = pbase + 4096u + ulong(sg) * 1024u + pt;
                            a.x += wv * float(cache_b[vbase + ulong(d0) * 32u]);
                            a.y += wv * float(cache_b[vbase + ulong(d0 + 1u) * 32u]);
                            a.z += wv * float(cache_b[vbase + ulong(d0 + 2u) * 32u]);
                            a.w += wv * float(cache_b[vbase + ulong(d0 + 3u) * 32u]);
                        }
#else
                        float w = float(p_smem[0][row][c]);
                        if (w != 0.0f) {
                            uint ps = tree_pslot[c];
                            ulong vbase = (ulong(ps >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u
                                + 4096u + ulong(sg) * 1024u + ulong(ps & 31u);
                            a.x += w * float(cache_h[vbase + ulong(d0) * 32u]);
                            a.y += w * float(cache_h[vbase + ulong(d0 + 1u) * 32u]);
                            a.z += w * float(cache_h[vbase + ulong(d0 + 2u) * 32u]);
                            a.w += w * float(cache_h[vbase + ulong(d0 + 3u) * 32u]);
                        }
#endif
                    }
                }
                acc[e0] = a.x;
                acc[e0 + 1u] = a.y;
                acc[e0 + 2u] = a.z;
                acc[e0 + 3u] = a.w;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write Split-KV partials.
#if KV_Q8
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
        uint row = lane_y + r * 8u;
        uint dt = row >> 4u;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * 16u + (row & 15u);
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            uint e0 = ((r >> 1u) * 16u) + (j * 8u) + ((r & 1u) * 4u);
            uint d0 = uint(sg) * 32u + lane_x + j * 16u;
            ulong base = ((ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh)) * 128u;
            *reinterpret_cast<device float4 *>(p_out + base + ulong(d0)) =
                float4(acc[e0], acc[e0 + 1u], acc[e0 + 2u], acc[e0 + 3u]);
        }
    }
#else
    #pragma unroll
    for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
        if (!acc.is_valid_element(e)) continue;
        auto c = acc.get_multidimensional_index(e);
        uint row = uint(c[1]);
        uint dt = row >> 4u;
        if (dt >= tile_n) continue;
        uint tok = q_row0 + dt;
        uint qh = kvh * 16u + (row & 15u);
        uint d = uint(sg) * 32u + uint(c[0]);
        ulong base = ((ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh)) * 128u;
        p_out[base + ulong(d)] = acc[e];
    }
#endif
    if (tid < 32u) {
        uint dt = tid >> 4u;
        if (dt < tile_n) {
            uint tok = q_row0 + dt;
            uint qh = kvh * 16u + (tid & 15u);
            ulong st_idx = (ulong(split) * ulong(f.n) + ulong(tok)) * ulong(heads) + ulong(qh);
            p_stats[st_idx] = float2(row_m[tid], row_l[tid]);
        }
    }
}

#elif ATTN_OP == 1
// Split-KV Pass 2 Reduce: combines ATTN_SPLITS splits (m in log2 units) and optionally applies sigmoid gate.
// Grid: (heads = p.k, f.n), 32 threads/TG (each lane owns float4 = 4 of 128 head dims).
kernel void main0(
    device const float4 *p_out [[buffer(0)]],
    device const float2 *p_stats [[buffer(1)]],
    device const float4 *gate [[buffer(2)]],
    device float4 *out [[buffer(3)]],
    constant AttnFrame &f [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    uint2 g [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_simdgroup]]) {
    uint h = g.x;
    uint tok = g.y;
    if (tok >= f.n) return;
    uint heads = p.k;
    ulong row_head = ulong(tok) * ulong(heads) + ulong(h);
    ulong split_stride = ulong(f.n) * ulong(heads);

    float hi = -INFINITY;
    float2 st[ATTN_SPLITS];
    #pragma unroll
    for (uint s = 0u; s < ATTN_SPLITS; ++s) {
        st[s] = p_stats[ulong(s) * split_stride + row_head];
        if (st[s].y > 0.0f) hi = max(hi, st[s].x);
    }

    float sum = 0.0f;
    float4 acc = float4(0.0f);
    #pragma unroll
    for (uint s = 0u; s < ATTN_SPLITS; ++s) {
        if (st[s].y > 0.0f) {
            float a = fast::exp2(st[s].x - hi);
            sum += st[s].y * a;
            acc += p_out[(ulong(s) * split_stride + row_head) * 32u + ulong(i)] * a;
        }
    }
    ulong idx = row_head * 32u + ulong(i);
    float4 res = (sum > 0.0f) ? (acc / sum) : float4(0.0f);
#if ATTN_GATED
    res /= (1.0f + exp(-gate[idx]));
#endif
    out[idx] = res;
}
#endif
