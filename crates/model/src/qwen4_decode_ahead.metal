// @lunatic:math=safe
#include <metal_stdlib>
using namespace metal;

constant uint SPEC_MAX_TREE_NODES = 32u;
constant uint SPEC_TOP_K = 64u;
constant uint Q4_RMODE_TREE = 0x08000000u;
constant uint Q4_TILES_FULL = 0xFFFFFFFFu;

struct TopPair {
    float val;
    uint id;
};

struct SpecLaneOut {
    uint retained_count;
    uint accepted_count;
    uint next_anchor;
    uint stopped;
    uint retained_rows[SPEC_MAX_TREE_NODES];
    uint output_tokens[SPEC_MAX_TREE_NODES];
};

struct Q4DaLaneCfg {
    uint start_pos;
    uint first_row;
    uint width;
    uint target_lane;
    uint live_slot;
    uint n_state_slots;
    uint flags; // bit 0: is_tree, bit 1: has_mrope
    uint rpos;
};

inline bool is_finite_f32(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

#if Q4_DA_OP == 0 || Q4_DA_OP == 4
// =============================================================================
// OP 0 + OP 4: Two-pass parallel exact Top-64 extraction from Qwen4 LM-head logits
//   OP 0: Grid (Q4_EXTRACT_PARTS, pass_width, 1), 256 threads/TG — per-partition Top-64
//   OP 4: Grid (pass_width, 1, 1), 256 threads/TG — final merge of P_eff * 64 candidates
// Uses intra-warp `simd_shuffle_xor` bitonic sort (0 TG barriers for stride < 32)
// and batched threshold filtering (`cand[1024]`) so inner scan loops run barrier-free.
// =============================================================================
constant uint Q4_EXTRACT_PARTS = 32u;

struct ExtractPush {
    uint vocab;
    uint n_tiles;
    uint row_mask;
    uint has_tiles;
};

inline bool pair_better(float va, uint ida, float vb, uint idb) {
    return (va > vb) || ((va == vb) && (ida < idb));
}

inline void warp_bitonic_step(thread float& v, thread uint& id, uint lane, uint stride, bool want_desc) {
    const float ov = simd_shuffle_xor(v, stride);
    const uint  oi = simd_shuffle_xor(id, stride);
    const bool is_lo = (lane & stride) == 0u;
    const bool other_better = pair_better(ov, oi, v, id);
    const bool self_better  = pair_better(v, id, ov, oi);
    const bool want_max = (want_desc == is_lo);
    if (want_max ? other_better : self_better) {
        v = ov;
        id = oi;
    }
}

inline void tg_bitonic_step(
    thread float& v,
    thread uint& id,
    threadgroup float* sh_v,
    threadgroup uint* sh_id,
    uint tid,
    uint stride,
    bool want_desc,
    bool need_trailing_bar
) {
    sh_v[tid] = v;
    sh_id[tid] = id;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint partner = tid ^ stride;
    const float ov = sh_v[partner];
    const uint  oi = sh_id[partner];
    const bool is_lo = (tid & stride) == 0u;
    const bool other_better = pair_better(ov, oi, v, id);
    const bool self_better  = pair_better(v, id, ov, oi);
    const bool want_max = (want_desc == is_lo);
    if (want_max ? other_better : self_better) {
        v = ov;
        id = oi;
    }
    if (need_trailing_bar) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Sort 256 register elements `(v, id)` descending and merge the top 64 into sorted `best[0..64]`.
// Caller must ensure `best[0..64]` is safe to read/write (synchronized across all 256 threads).
inline void merge_256_into_best(
    float v,
    uint id,
    uint tid,
    uint lane,
    threadgroup float* sh_v,
    threadgroup uint* sh_id,
    threadgroup float* best_v,
    threadgroup uint* best_id
) {
    // Stages size = 2, 4, 8, 16, 32: 100% intra-warp (0 threadgroup barriers).
    for (uint size = 2u; size <= 32u; size <<= 1u) {
        const bool want_desc = ((tid & size) == 0u);
        for (uint stride = size >> 1u; stride > 0u; stride >>= 1u) {
            warp_bitonic_step(v, id, lane, stride, want_desc);
        }
    }

    // Stage size = 64: stride 32 via TG SRAM (1 barrier), then 16..1 in warp registers.
    {
        const bool want_desc = ((tid & 64u) == 0u);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 32u, want_desc, false);
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            warp_bitonic_step(v, id, lane, stride, want_desc);
        }
    }

    // Stage size = 128: strides 64, 32 via TG SRAM, then 16..1 in warp registers.
    {
        const bool want_desc = ((tid & 128u) == 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 64u, want_desc, true);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 32u, want_desc, false);
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            warp_bitonic_step(v, id, lane, stride, want_desc);
        }
    }

    // Stage size = 256 (always descending): strides 128, 64, 32 via TG SRAM, then 16..1 in warp registers.
    {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 128u, true, true);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 64u, true, true);
        tg_bitonic_step(v, id, sh_v, sh_id, tid, 32u, true, false);
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            warp_bitonic_step(v, id, lane, stride, true);
        }
    }

    // 128-element bitonic merge of sorted descending `tid in 0..64` with reversed `best[0..64]`.
    if (tid >= 64u && tid < 128u) {
        const uint k = 63u - (tid - 64u);
        v = best_v[k];
        id = best_id[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        sh_v[tid] = v;
        sh_id[tid] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint partner = tid ^ 64u;
        const float ov = sh_v[partner];
        const uint  oi = sh_id[partner];
        const bool is_lo = (tid & 64u) == 0u;
        const bool other_better = pair_better(ov, oi, v, id);
        const bool self_better  = pair_better(v, id, ov, oi);
        if (is_lo ? other_better : self_better) {
            v = ov;
            id = oi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        sh_v[tid] = v;
        sh_id[tid] = id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        const uint partner = tid ^ 32u;
        const float ov = sh_v[partner];
        const uint  oi = sh_id[partner];
        const bool is_lo = (tid & 32u) == 0u;
        const bool other_better = pair_better(ov, oi, v, id);
        const bool self_better  = pair_better(v, id, ov, oi);
        if (is_lo ? other_better : self_better) {
            v = ov;
            id = oi;
        }
        for (uint stride = 16u; stride > 0u; stride >>= 1u) {
            warp_bitonic_step(v, id, lane, stride, true);
        }
        if (tid < 64u) {
            best_v[tid] = v;
            best_id[tid] = id;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

#if Q4_DA_OP == 0
kernel void main0(
    device const float* logits         [[buffer(0)]],
    device const uint*  survived_tiles [[buffer(1)]],
    device TopPair*     out_parts      [[buffer(2)]],
    constant ExtractPush& pc           [[buffer(3)]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint3 tgid                         [[threadgroup_position_in_grid]]
) {
    const uint part = tgid.x;
    const uint row  = tgid.y;
    if (pc.row_mask != 0u && ((pc.row_mask >> row) & 1u) == 0u) {
        return;
    }

    const uint raw_count = (pc.has_tiles != 0u) ? survived_tiles[0] : Q4_TILES_FULL;
    const bool use_compact = (pc.has_tiles != 0u) && (raw_count != Q4_TILES_FULL);
    const uint tile_count = use_compact ? min(raw_count, pc.n_tiles) : pc.n_tiles;
    if (tile_count == 0u) {
        return;
    }
    const uint p_eff = min(Q4_EXTRACT_PARTS, (tile_count + 7u) / 8u);
    if (part >= p_eff) {
        return;
    }

    threadgroup float best_v[64];
    threadgroup uint  best_id[64];
    threadgroup float sh_v[256];
    threadgroup uint  sh_id[256];
    threadgroup float cand_v[1024];
    threadgroup uint  cand_id[1024];
    threadgroup atomic_uint cand_n;

    if (tid < 64u) {
        best_v[tid] = -HUGE_VALF;
        best_id[tid] = 0xFFFFFFFFu;
    }
    if (tid == 0u) {
        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float* row_lg = logits + ulong(row) * ulong(pc.vocab);
    const uint stride_tiles = p_eff * 8u;
    const uint n_steps = (tile_count + stride_tiles - 1u) / stride_tiles;

    uint batch_cnt = 0u;
    for (uint step = 0u; step < n_steps; ++step) {
        const uint ti = part * 8u + sg + step * stride_tiles;
        float val = -HUGE_VALF;
        uint id = 0xFFFFFFFFu;
        if (ti < tile_count) {
            const uint tile = use_compact ? survived_tiles[1u + ti] : ti;
            const uint col = tile * 32u + lane;
            if (col < pc.vocab) {
                const float raw = row_lg[col];
                if (is_finite_f32(raw)) {
                    val = raw;
                    id = col;
                }
            }
        }

        if (step == 0u) {
            // Seed `best[0..64]` immediately from the first 256 elements.
            merge_256_into_best(val, id, tid, lane, sh_v, sh_id, best_v, best_id);
            continue;
        }

        const float fl_v = best_v[63];
        const uint fl_id = best_id[63];
        const bool beats = (id != 0xFFFFFFFFu) && pair_better(val, id, fl_v, fl_id);
        const uint w_cnt = simd_sum(uint(beats));
        const uint lane_off = simd_prefix_exclusive_sum(uint(beats));
        uint base_off = 0u;
        if (w_cnt != 0u && lane == 0u) {
            base_off = atomic_fetch_add_explicit(&cand_n, w_cnt, memory_order_relaxed);
        }
        base_off = simd_broadcast(base_off, 0u);
        if (beats) {
            const uint slot = base_off + lane_off;
            cand_v[slot] = val;
            cand_id[slot] = id;
        }

        batch_cnt += 1u;
        const bool last_step = (step + 1u == n_steps);
        if (batch_cnt == 4u || last_step) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nc = atomic_load_explicit(&cand_n, memory_order_relaxed);
            if (nc >= 256u || (last_step && nc > 0u)) {
                for (uint off = 0u; off < nc; off += 256u) {
                    const uint idx = off + tid;
                    const float cv = (idx < nc) ? cand_v[idx] : -HUGE_VALF;
                    const uint  ci = (idx < nc) ? cand_id[idx] : 0xFFFFFFFFu;
                    merge_256_into_best(cv, ci, tid, lane, sh_v, sh_id, best_v, best_id);
                }
                if (tid == 0u) {
                    atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                batch_cnt = 0u;
            } else {
                // Ensure all threads finish reading `cand_n` before any warp increments it in `step + 1`.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // `nc < 256`, so at most 3 more steps (768 elems) can safely accumulate into `cand[1024]`.
                batch_cnt = 1u;
            }
        }
    }

    if (tid < SPEC_TOP_K) {
        device TopPair* dst = out_parts + (ulong(row) * ulong(Q4_EXTRACT_PARTS) + ulong(part)) * ulong(SPEC_TOP_K);
        dst[tid] = TopPair { best_v[tid], best_id[tid] };
    }
}

#else
// Q4_DA_OP == 4: Final merge of `P_eff * 64` partition winners into exact `out_top64[row * 64..]`.
kernel void main0(
    device const TopPair* in_parts       [[buffer(0)]],
    device const uint*    survived_tiles [[buffer(1)]],
    device TopPair*       out_top64      [[buffer(2)]],
    constant ExtractPush& pc             [[buffer(3)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint3 tgid                           [[threadgroup_position_in_grid]]
) {
    const uint row = tgid.x;
    device TopPair* dst = out_top64 + ulong(row) * ulong(SPEC_TOP_K);
    if (pc.row_mask != 0u && ((pc.row_mask >> row) & 1u) == 0u) {
        if (tid < SPEC_TOP_K) {
            dst[tid] = TopPair { -HUGE_VALF, 0xFFFFFFFFu };
        }
        return;
    }

    const uint raw_count = (pc.has_tiles != 0u) ? survived_tiles[0] : Q4_TILES_FULL;
    const bool use_compact = (pc.has_tiles != 0u) && (raw_count != Q4_TILES_FULL);
    const uint tile_count = use_compact ? min(raw_count, pc.n_tiles) : pc.n_tiles;
    if (tile_count == 0u) {
        if (tid < SPEC_TOP_K) {
            dst[tid] = TopPair { -HUGE_VALF, 0xFFFFFFFFu };
        }
        return;
    }
    const uint p_eff = min(Q4_EXTRACT_PARTS, (tile_count + 7u) / 8u);
    device const TopPair* src = in_parts + ulong(row) * ulong(Q4_EXTRACT_PARTS) * ulong(SPEC_TOP_K);
    const uint total = p_eff * SPEC_TOP_K;

    if (p_eff == 1u) {
        if (tid < SPEC_TOP_K) {
            dst[tid] = src[tid];
        }
        return;
    }

    threadgroup float best_v[64];
    threadgroup uint  best_id[64];
    threadgroup float sh_v[256];
    threadgroup uint  sh_id[256];
    threadgroup float cand_v[1024];
    threadgroup uint  cand_id[1024];
    threadgroup atomic_uint cand_n;

    if (tid < 64u) {
        best_v[tid] = -HUGE_VALF;
        best_id[tid] = 0xFFFFFFFFu;
    }
    if (tid == 0u) {
        atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_steps = (total + 255u) / 256u;
    uint batch_cnt = 0u;
    for (uint step = 0u; step < n_steps; ++step) {
        const uint idx = step * 256u + tid;
        float val = -HUGE_VALF;
        uint id = 0xFFFFFFFFu;
        if (idx < total) {
            const TopPair tp = src[idx];
            if (tp.id != 0xFFFFFFFFu && is_finite_f32(tp.val)) {
                val = tp.val;
                id = tp.id;
            }
        }

        if (step == 0u) {
            merge_256_into_best(val, id, tid, lane, sh_v, sh_id, best_v, best_id);
            continue;
        }

        const float fl_v = best_v[63];
        const uint fl_id = best_id[63];
        const bool beats = (id != 0xFFFFFFFFu) && pair_better(val, id, fl_v, fl_id);
        const uint w_cnt = simd_sum(uint(beats));
        const uint lane_off = simd_prefix_exclusive_sum(uint(beats));
        uint base_off = 0u;
        if (w_cnt != 0u && lane == 0u) {
            base_off = atomic_fetch_add_explicit(&cand_n, w_cnt, memory_order_relaxed);
        }
        base_off = simd_broadcast(base_off, 0u);
        if (beats) {
            const uint slot = base_off + lane_off;
            cand_v[slot] = val;
            cand_id[slot] = id;
        }

        batch_cnt += 1u;
        const bool last_step = (step + 1u == n_steps);
        if (batch_cnt == 4u || last_step) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nc = atomic_load_explicit(&cand_n, memory_order_relaxed);
            if (nc >= 256u || (last_step && nc > 0u)) {
                for (uint off = 0u; off < nc; off += 256u) {
                    const uint k = off + tid;
                    const float cv = (k < nc) ? cand_v[k] : -HUGE_VALF;
                    const uint  ci = (k < nc) ? cand_id[k] : 0xFFFFFFFFu;
                    merge_256_into_best(cv, ci, tid, lane, sh_v, sh_id, best_v, best_id);
                }
                if (tid == 0u) {
                    atomic_store_explicit(&cand_n, 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                batch_cnt = 0u;
            } else {
                // Ensure all threads finish reading `cand_n` before any warp increments it in `step + 1`.
                threadgroup_barrier(mem_flags::mem_threadgroup);
                batch_cnt = 1u;
            }
        }
    }

    if (tid < SPEC_TOP_K) {
        dst[tid] = TopPair { best_v[tid], best_id[tid] };
    }
}
#endif

#elif Q4_DA_OP == 1
// =============================================================================
// OP 1: Device-driven ReplaySSM / Q4_OP_TREE_COMPACT_KV frame prep
// Grid: (n_lanes, 1, 1), 32 threads/TG.
// =============================================================================
struct CommitPrepPush {
    uint n_lanes;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void main0(
    device const SpecLaneOut* lanes_out [[buffer(0)]],
    device const Q4DaLaneCfg* cfgs      [[buffer(1)]],
    device uint*              frame0    [[buffer(2)]],
    device uint*              frame1    [[buffer(3)]],
    device uint*              frame2    [[buffer(4)]],
    device uint*              frame3    [[buffer(5)]],
    constant CommitPrepPush&  pc        [[buffer(6)]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint3 tgid                          [[threadgroup_position_in_grid]]
) {
    if (tid != 0u) return;
    const uint b = tgid.x;
    if (b >= pc.n_lanes) return;

    const Q4DaLaneCfg cfg = cfgs[b];
    device uint* dst = (cfg.target_lane == 0u) ? frame0
                     : (cfg.target_lane == 1u) ? frame1
                     : (cfg.target_lane == 2u) ? frame2
                     : frame3;

    for (uint i = 0u; i < 24u; ++i) {
        dst[i] = 0u;
    }

    const uint max_n = min(cfg.width, 16u);
    const uint n_kept = max(1u, min(lanes_out[b].retained_count, max_n));
    const bool is_tree = (cfg.flags & 1u) != 0u;
    const bool has_mrope = (cfg.flags & 2u) != 0u;

    dst[0] = cfg.start_pos;
    dst[1] = cfg.live_slot;
    dst[2] = cfg.n_state_slots;
    if (is_tree && has_mrope) {
        dst[3] = 0x80000000u;
        dst[4] = 1u;
        dst[5] = cfg.rpos;
    }
    dst[6] = 0x50000000u | (is_tree ? Q4_RMODE_TREE : 0u) | n_kept;

    if (is_tree) {
        uint pack_lo = 0u;
        uint pack_hi = 0u;
        for (uint k = 1u; k < n_kept; ++k) {
            const uint row_idx = lanes_out[b].retained_rows[k] & 15u;
            if (k < 8u) {
                pack_lo |= row_idx << (k * 4u);
            } else {
                pack_hi |= row_idx << ((k - 8u) * 4u);
            }
        }
        dst[12] = pack_lo;
        dst[15] = pack_hi;
    }
}

#elif Q4_DA_OP == 2
// =============================================================================
// OP 2: Device-driven DFlash-2 DecodeAhead draft prep (commit frames + slot
//       frames + GPU-dequantized anchor embeddings from zero-copy mmap table)
// Grid: (ceil(H / 256), n_lanes, 1), 256 threads/TG.
// =============================================================================
struct DraftPrepPush {
    uint h;
    uint vocab;
    uint row_bytes;
    uint n_lanes;
    uint mode; // 0 = single-lane, 1 = multi-lane
    uint pad0;
    uint pad1;
    float emb_scale;
};

inline float read_f16_le(device const uchar* p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8u);
    return float(as_type<half>(bits));
}

inline uint read_u16_le(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u);
}

inline uint read_u32_le(device const uchar* p) {
    return uint(p[0]) | (uint(p[1]) << 8u) | (uint(p[2]) << 16u) | (uint(p[3]) << 24u);
}

inline void scale_min_k4(uint j, device const uchar* q, thread uint& sc, thread uint& mn) {
    if (j < 4u) {
        sc = uint(q[j] & 63u);
        mn = uint(q[j + 4u] & 63u);
    } else {
        sc = uint(q[j + 4u] & 0xFu) | (uint(q[j - 4u] >> 6u) << 4u);
        mn = uint(q[j + 4u] >> 4u) | (uint(q[j] >> 6u) << 4u);
    }
}

constant int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};

constant int8_t KVALUES_MXFP4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float dequant_elem(device const uchar* row_ptr, uint col) {
#if Q4_EMB_FMT == 0
    // F32
    return as_type<float>(read_u32_le(row_ptr + ulong(col) * 4ul));
#elif Q4_EMB_FMT == 1
    // F16
    return read_f16_le(row_ptr + ulong(col) * 2ul);
#elif Q4_EMB_FMT == 30
    // BF16
    uint bits = read_u16_le(row_ptr + ulong(col) * 2ul) << 16u;
    return as_type<float>(bits);
#elif Q4_EMB_FMT == 8
    // Q8_0 (32 elems / 34 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 34ul;
    return read_f16_le(b) * float(int(as_type<char>(b[2u + i])));
#elif Q4_EMB_FMT == 2
    // Q4_0 (32 elems / 18 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 18ul;
    float d = read_f16_le(b);
    uchar byte = b[2u + (i & 15u)];
    int q = int((i < 16u) ? (byte & 0xFu) : (byte >> 4u)) - 8;
    return d * float(q);
#elif Q4_EMB_FMT == 3
    // Q4_1 (32 elems / 20 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 20ul;
    float d = read_f16_le(b);
    float m = read_f16_le(b + 2u);
    uchar byte = b[4u + (i & 15u)];
    int q = int((i < 16u) ? (byte & 0xFu) : (byte >> 4u));
    return float(q) * d + m;
#elif Q4_EMB_FMT == 6
    // Q5_0 (32 elems / 22 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 22ul;
    float d = read_f16_le(b);
    uint qh = read_u32_le(b + 2u);
    uint j = i & 15u;
    uchar byte = b[6u + j];
    uint xh = (i < 16u) ? (((qh >> j) << 4u) & 0x10u) : ((qh >> (j + 12u)) & 0x10u);
    uint xl = (i < 16u) ? uint(byte & 0xFu) : uint(byte >> 4u);
    return float(int(xl | xh) - 16) * d;
#elif Q4_EMB_FMT == 7
    // Q5_1 (32 elems / 24 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 24ul;
    float d = read_f16_le(b);
    float m = read_f16_le(b + 2u);
    uint qh = read_u32_le(b + 4u);
    uint j = i & 15u;
    uchar byte = b[8u + j];
    uint xh = (i < 16u) ? (((qh >> j) << 4u) & 0x10u) : ((qh >> (j + 12u)) & 0x10u);
    uint xl = (i < 16u) ? uint(byte & 0xFu) : uint(byte >> 4u);
    return float(int(xl | xh)) * d + m;
#elif Q4_EMB_FMT == 12
    // Q4_K (256 elems / 144 B)
    uint blk = col >> 8u;
    uint i = col & 255u;
    device const uchar* b = row_ptr + ulong(blk) * 144ul;
    float d = read_f16_le(b);
    float mn_all = read_f16_le(b + 2u);
    uint pair = i >> 6u;
    uint in_pair = i & 63u;
    uint hi = in_pair >> 5u;
    uint l = in_pair & 31u;
    uint sc, mn;
    scale_min_k4(pair * 2u + hi, b + 4u, sc, mn);
    uchar byte = b[16u + pair * 32u + l];
    uint q = hi ? uint(byte >> 4u) : uint(byte & 0xFu);
    return (d * float(sc)) * float(q) - (mn_all * float(mn));
#elif Q4_EMB_FMT == 13
    // Q5_K (256 elems / 176 B)
    uint blk = col >> 8u;
    uint i = col & 255u;
    device const uchar* b = row_ptr + ulong(blk) * 176ul;
    float d = read_f16_le(b);
    float mn_all = read_f16_le(b + 2u);
    uint pair = i >> 6u;
    uint in_pair = i & 63u;
    uint hi = in_pair >> 5u;
    uint l = in_pair & 31u;
    uint sc, mn;
    scale_min_k4(pair * 2u + hi, b + 4u, sc, mn);
    uchar qh_byte = b[16u + l];
    uchar ql_byte = b[48u + pair * 32u + l];
    uint ubit = 1u << (pair * 2u + hi);
    uint q = (hi ? uint(ql_byte >> 4u) : uint(ql_byte & 0xFu)) + ((uint(qh_byte) & ubit) != 0u ? 16u : 0u);
    return (d * float(sc)) * float(q) - (mn_all * float(mn));
#elif Q4_EMB_FMT == 14
    // Q6_K (256 elems / 210 B)
    uint blk = col >> 8u;
    uint i = col & 255u;
    device const uchar* b = row_ptr + ulong(blk) * 210ul;
    float d = read_f16_le(b + 208u);
    uint half_idx = i >> 7u;
    uint in_half = i & 127u;
    uint quad = in_half >> 5u;
    uint l = in_half & 31u;
    uint qlo = half_idx * 64u;
    uint qho = half_idx * 32u;
    uint sco = half_idx * 8u;
    uint is = l >> 4u;
    uchar ql_byte = b[qlo + l + ((quad & 1u) != 0u ? 32u : 0u)];
    uchar qh_byte = b[128u + qho + l];
    uint q_lo4 = (quad < 2u) ? uint(ql_byte & 0xFu) : uint(ql_byte >> 4u);
    uint q_hi2 = (uint(qh_byte) >> (quad * 2u)) & 3u;
    int q = int(q_lo4 | (q_hi2 << 4u)) - 32;
    int sc = int(as_type<char>(b[192u + sco + is + quad * 2u]));
    return d * float(sc) * float(q);
#elif Q4_EMB_FMT == 20
    // IQ4_NL (32 elems / 18 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 18ul;
    float d = read_f16_le(b);
    uchar byte = b[2u + (i & 15u)];
    uint idx = (i < 16u) ? uint(byte & 0xFu) : uint(byte >> 4u);
    return d * float(KVALUES_IQ4NL[idx]);
#elif Q4_EMB_FMT == 23
    // IQ4_XS (256 elems / 136 B)
    uint blk = col >> 8u;
    uint i = col & 255u;
    device const uchar* b = row_ptr + ulong(blk) * 136ul;
    float d = read_f16_le(b);
    uint scales_h = read_u16_le(b + 2u);
    uint ib = i >> 5u;
    uint in_sub = i & 31u;
    uint j = in_sub & 15u;
    uchar sl = b[4u + (ib >> 1u)];
    uint ls = ((uint(sl) >> (4u * (ib & 1u))) & 0xFu) | (((scales_h >> (2u * ib)) & 3u) << 4u);
    float dl = d * (float(ls) - 32.0f);
    uchar byte = b[8u + ib * 16u + j];
    uint idx = (in_sub < 16u) ? uint(byte & 0xFu) : uint(byte >> 4u);
    return dl * float(KVALUES_IQ4NL[idx]);
#elif Q4_EMB_FMT == 39
    // MXFP4 (32 elems / 17 B)
    uint blk = col >> 5u;
    uint i = col & 31u;
    device const uchar* b = row_ptr + ulong(blk) * 17ul;
    uint e = uint(b[0]);
    uint bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23u);
    float d = as_type<float>(bits);
    uchar byte = b[1u + (i & 15u)];
    uint idx = (i < 16u) ? uint(byte & 0xFu) : uint(byte >> 4u);
    return float(KVALUES_MXFP4[idx]) * d;
#else
    return 0.0f;
#endif
}

kernel void main0(
    device const uchar*       emb_table     [[buffer(0)]],
    device const SpecLaneOut* lanes_out     [[buffer(1)]],
    device const Q4DaLaneCfg* cfgs          [[buffer(2)]],
    device uint*              commit_frames [[buffer(3)]],
    device uint*              sframe0       [[buffer(4)]],
    device uint*              sframe1       [[buffer(5)]],
    device uint*              sframe2       [[buffer(6)]],
    device uint*              sframe3       [[buffer(7)]],
    device float*             anchor0       [[buffer(8)]],
    device float*             anchor1       [[buffer(9)]],
    device float*             anchor2       [[buffer(10)]],
    device float*             anchor3       [[buffer(11)]],
    constant DraftPrepPush&   pc            [[buffer(12)]],
    uint tid                                [[thread_index_in_threadgroup]],
    uint3 tgid                              [[threadgroup_position_in_grid]]
) {
    const uint b = tgid.y;
    if (b >= pc.n_lanes) return;

    const Q4DaLaneCfg cfg = cfgs[b];
    const uint max_n = min(cfg.width, 16u);
    const uint n_kept = max(1u, min(lanes_out[b].retained_count, max_n));
    uint tok = lanes_out[b].next_anchor;
    if (tok >= pc.vocab) tok = 0u;

    if (tgid.x == 0u && tid == 0u) {
        device uint* sf = (b == 0u) ? sframe0
                        : (b == 1u) ? sframe1
                        : (b == 2u) ? sframe2
                        : sframe3;
        sf[0] = cfg.start_pos + n_kept;
        sf[1] = tok;
        sf[2] = 0u;
        sf[3] = 0u;

        if (pc.mode == 0u) {
            commit_frames[0] = cfg.start_pos;
            commit_frames[1] = n_kept;
            commit_frames[2] = 0u;
            commit_frames[3] = 0u;
        } else {
            // Multi-lane `commit_frames`: 256-byte stride (64 u32s per row).
            for (uint k = 0u; k < cfg.width; ++k) {
                const uint base = (cfg.first_row + k) * 64u;
                commit_frames[base + 0u] = (k < n_kept) ? (cfg.start_pos + k) : 0xFFFFFFFFu;
                commit_frames[base + 1u] = 0u;
                commit_frames[base + 2u] = 0u;
                commit_frames[base + 3u] = 0u;
            }
        }
    }

    const uint col = tgid.x * 256u + tid;
    if (col < pc.h) {
        device float* anc = (b == 0u) ? anchor0
                          : (b == 1u) ? anchor1
                          : (b == 2u) ? anchor2
                          : anchor3;
        device const uchar* row_ptr = emb_table + ulong(tok) * ulong(pc.row_bytes);
        anc[col] = dequant_elem(row_ptr, col) * pc.emb_scale;
    }
}

#elif Q4_DA_OP == 3
// =============================================================================
// OP 3: GPU exact multi-child residual rejection tree verifier (`walk_drafts_reject`)
//       + greedy + single-draw sampling, matching CPU `verify_lane_reject_cpu` bit-for-bit.
// Grid: (n_lanes, 1, 1), 64 threads/TG.
// =============================================================================
constant uint SPEC_MAX_STOPS = 8u;
constant uint Q4_REJECT_MAX_NODES = 16u;
constant uint Q4_REJECT_MAX_Q = 32u;
constant uint Q4_REJECT_MODE_GREEDY = 0u;
constant uint Q4_REJECT_MODE_SPEC_REJECT = 1u;
constant uint Q4_REJECT_MODE_SINGLE_DRAW = 2u;

struct SpecLaneIn {
    uint row_offset;
    uint active_len;
    uint max_retained;
    uint input_mode;

    float temp;
    uint top_k;
    float top_p;
    float min_p;

    uint n_stops;
    uint pad0;
    uint pad1;
    uint pad2;

    uint stop_tokens[SPEC_MAX_STOPS];
    uint tokens[SPEC_MAX_TREE_NODES];
    int parents[SPEC_MAX_TREE_NODES];
    uint rng_keys_lo[SPEC_MAX_TREE_NODES];
    uint rng_keys_hi[SPEC_MAX_TREE_NODES];
};

struct Q4RejectLaneIn {
    uint rng_state_lo;
    uint rng_state_hi;
    uint mode; // 0 = greedy, 1 = spec_reject, 2 = single_draw
    uint pad0;
    uint is_det[Q4_REJECT_MAX_NODES];
    uint q_len[Q4_REJECT_MAX_NODES];
    uint q_ids[Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q];
    float q_probs[Q4_REJECT_MAX_NODES * Q4_REJECT_MAX_Q];
};

struct Q4RejectPush {
    uint n_lanes;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Deterministic IEEE-754 f32 exp(x) for x <= 0.0, bit-identical to `sample::exp_neg_f32`.
inline float exp_neg_f32(float x) {
    const float INV_LN2 = 1.4426950408889634f;
    const float LN2_HI = 0.693145751953125f;
    const float LN2_LO = 1.428606765330187e-6f;
    if (!is_finite_f32(x)) {
        return (isnan(x) || x < 0.0f) ? 0.0f : 1.0f;
    }
    if (x >= 0.0f) {
        return 1.0f;
    }
    if (x <= -87.33654f) {
        return 0.0f;
    }
    float kf = trunc(fma(x, INV_LN2, -0.5f));
    int k = int(kf);
    float r = fma(kf, -LN2_HI, x);
    r = fma(kf, -LN2_LO, r);
    float p = fma(r, 1.3888889e-3f, 8.333334e-3f);
    p = fma(r, p, 4.1666668e-2f);
    p = fma(r, p, 1.6666667e-1f);
    p = fma(r, p, 0.5f);
    p = fma(r, p, 1.0f);
    p = fma(r, p, 1.0f);
    float scale = as_type<float>(uint(k + 127) << 23);
    return scale * p;
}

inline ulong xorshift64_next_u64(thread ulong& st) {
    ulong x = st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    st = x;
    return x * 0x2545F4914F6CDD1Dul;
}

inline float xorshift64_next_f32(thread ulong& st) {
    return float(xorshift64_next_u64(st) >> 40) * 0x1p-24f;
}

kernel void main0(
    device const TopPair*        top64_buf   [[buffer(0)]],
    device const uint*           winners_buf [[buffer(1)]],
    device const SpecLaneIn*     lanes_in    [[buffer(2)]],
    device const Q4RejectLaneIn* reject_in   [[buffer(3)]],
    device SpecLaneOut*          lanes_out   [[buffer(4)]],
    device uint*                 rng_out     [[buffer(5)]],
    constant Q4RejectPush&       pc          [[buffer(6)]],
    uint lane                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_position_in_threadgroup]]
) {
    if (lane >= pc.n_lanes) {
        return;
    }

    device const SpecLaneIn& in = lanes_in[lane];
    device const Q4RejectLaneIn& rej = reject_in[lane];
    device SpecLaneOut& out = lanes_out[lane];

    ulong rng_st = ulong(rej.rng_state_lo) | (ulong(rej.rng_state_hi) << 32);
    if (rng_st == 0ul) rng_st = 1ul;

    const uint active_len = min(in.active_len, Q4_REJECT_MAX_NODES);
    const uint loop_limit = min(in.max_retained, active_len);
    if (active_len == 0u || loop_limit == 0u) {
        if (tid == 0u) {
            out.retained_count = 0u;
            out.accepted_count = 0u;
            out.next_anchor = 0u;
            out.stopped = 0u;
            for (uint i = 0u; i < SPEC_MAX_TREE_NODES; ++i) {
                out.retained_rows[i] = 0u;
                out.output_tokens[i] = 0u;
            }
            rng_out[lane * 2u] = uint(rng_st);
            rng_out[lane * 2u + 1u] = uint(rng_st >> 32);
        }
        return;
    }

    const uint mode = rej.mode;
    const bool use_winners = (mode == Q4_REJECT_MODE_GREEDY) && (in.input_mode == 1u);
    const bool temp_normal = (in.temp >= 1.17549435e-38f) && is_finite_f32(in.temp);
    const float inv_t = (mode != Q4_REJECT_MODE_GREEDY && temp_normal) ? precise::divide(1.0f, in.temp) : 0.0f;
    const bool is_sampled = (mode != Q4_REJECT_MODE_GREEDY) && temp_normal && is_finite_f32(inv_t) && (inv_t >= 1.17549435e-38f);
    const uint k_cap = (in.top_k == 0u) ? SPEC_TOP_K : min(in.top_k, SPEC_TOP_K);
    const uint n_stops = min(in.n_stops, SPEC_MAX_STOPS);

    threadgroup uint tg_cur;
    threadgroup uint tg_done;
    threadgroup uint tg_retained;
    threadgroup uint tg_accepted;
    threadgroup uint tg_last_tok;
    threadgroup uint tg_stopped;

    threadgroup uint  tg_valid[SPEC_TOP_K];
    threadgroup uint  tg_id[SPEC_TOP_K];
    threadgroup float tg_w[SPEC_TOP_K];

    if (tid == 0u) {
        tg_cur = 0u;
        tg_done = 0u;
        tg_retained = 0u;
        tg_accepted = 0u;
        tg_last_tok = 0u;
        tg_stopped = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < loop_limit; ++step) {
        const uint cur = tg_cur;
        const uint row = in.row_offset + cur;

        if (is_sampled) {
            const ulong row_base = ulong(row) * ulong(SPEC_TOP_K);
            const TopPair p0 = top64_buf[row_base];
            const TopPair pi = top64_buf[row_base + tid];
            const bool ok = (tid < k_cap) && is_finite_f32(pi.val) && (pi.id != 0xFFFFFFFFu);
            tg_valid[tid] = ok ? 1u : 0u;
            tg_id[tid] = pi.id;
            if (ok && is_finite_f32(p0.val)) {
                tg_w[tid] = exp_neg_f32((pi.val - p0.val) * inv_t);
            } else {
                tg_w[tid] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            out.retained_rows[step] = cur;
            const uint retained = step + 1u;
            tg_retained = retained;

            uint token = 0u;
            uint found_child = Q4_REJECT_MAX_NODES;
            const int cur_i = int(cur);

            if (!is_sampled) {
                if (use_winners) {
                    token = winners_buf[row];
                } else {
                    const TopPair p0 = top64_buf[ulong(row) * ulong(SPEC_TOP_K)];
                    if (is_finite_f32(p0.val) && p0.id != 0xFFFFFFFFu) {
                        token = p0.id;
                    }
                }
                for (uint c = cur + 1u; c < active_len; ++c) {
                    if (in.parents[c] == cur_i && in.tokens[c] == token) {
                        found_child = c;
                        break;
                    }
                }
            } else {
                uint n = 0u;
                while (n < k_cap && tg_valid[n] != 0u) {
                    ++n;
                }
                if (n > 0u) {
                    if (in.min_p > 0.0f) {
                        const float floor_w = tg_w[0] * in.min_p;
                        uint keep = 1u;
                        while (keep < n && tg_w[keep] >= floor_w) {
                            ++keep;
                        }
                        n = keep;
                    }
                    float sum = 0.0f;
                    for (uint i = 0u; i < n; ++i) {
                        sum += tg_w[i];
                    }
                    if (in.top_p < 1.0f && sum > 0.0f) {
                        const float thresh = in.top_p * sum;
                        float cum = 0.0f;
                        uint keep = n;
                        for (uint j = 0u; j < n; ++j) {
                            cum += tg_w[j];
                            if (cum >= thresh) {
                                keep = j + 1u;
                                break;
                            }
                        }
                        n = max(1u, min(keep, n));
                    }

                    float p_cur[SPEC_TOP_K];
                    float p_sum = 0.0f;
                    for (uint i = 0u; i < n; ++i) {
                        const float w = (tg_w[i] > 0.0f && is_finite_f32(tg_w[i])) ? tg_w[i] : 0.0f;
                        p_cur[i] = w;
                        p_sum += w;
                    }
                    if (p_sum > 0.0f) {
                        const float inv_p = precise::divide(1.0f, p_sum);
                        for (uint i = 0u; i < n; ++i) {
                            p_cur[i] *= inv_p;
                        }
                    } else {
                        p_cur[0] = 1.0f;
                        for (uint i = 1u; i < n; ++i) {
                            p_cur[i] = 0.0f;
                        }
                    }

                    if (mode == Q4_REJECT_MODE_SINGLE_DRAW) {
                        const float u = xorshift64_next_f32(rng_st);
                        float cum = 0.0f;
                        uint last_pos = 0u;
                        bool picked = false;
                        for (uint i = 0u; i < n; ++i) {
                            if (p_cur[i] > 0.0f) {
                                last_pos = i;
                                cum += p_cur[i];
                                if (cum > u) {
                                    token = tg_id[i];
                                    picked = true;
                                    break;
                                }
                            }
                        }
                        if (!picked) {
                            token = tg_id[last_pos];
                        }
                        for (uint c = cur + 1u; c < active_len; ++c) {
                            if (in.parents[c] == cur_i && in.tokens[c] == token) {
                                found_child = c;
                                break;
                            }
                        }
                    } else {
                        // Exact multi-child recursive residual rejection (`walk_drafts_reject`).
                        const uint q_n = min(rej.q_len[cur], Q4_REJECT_MAX_Q);
                        const uint q_base = cur * Q4_REJECT_MAX_Q;
                        uint q_ids_loc[Q4_REJECT_MAX_Q];
                        float q_cur[Q4_REJECT_MAX_Q];
                        float q_sum = 0.0f;
                        for (uint j = 0u; j < q_n; ++j) {
                            q_ids_loc[j] = rej.q_ids[q_base + j];
                            const float qv = rej.q_probs[q_base + j];
                            const float clean = (qv > 0.0f && is_finite_f32(qv)) ? qv : 0.0f;
                            q_cur[j] = clean;
                            q_sum += clean;
                        }
                        if (q_sum > 0.0f) {
                            const float inv_q = precise::divide(1.0f, q_sum);
                            for (uint j = 0u; j < q_n; ++j) {
                                q_cur[j] *= inv_q;
                            }
                        }

                        for (uint c = cur + 1u; c < active_len; ++c) {
                            if (in.parents[c] != cur_i) {
                                continue;
                            }
                            const uint c_tok = in.tokens[c];
                            const bool det = (rej.is_det[c] != 0u) || (q_n == 0u);
                            float p_c = 0.0f;
                            for (uint i = 0u; i < n; ++i) {
                                if (tg_id[i] == c_tok) {
                                    p_c += p_cur[i];
                                }
                            }

                            if (det) {
                                if (xorshift64_next_f32(rng_st) < p_c) {
                                    found_child = c;
                                    break;
                                }
                                float rem_p = 0.0f;
                                for (uint i = 0u; i < n; ++i) {
                                    if (tg_id[i] == c_tok) {
                                        p_cur[i] = 0.0f;
                                    } else {
                                        rem_p += p_cur[i];
                                    }
                                }
                                if (rem_p <= 0.0f) {
                                    found_child = c;
                                    break;
                                }
                                const float inv_p = precise::divide(1.0f, rem_p);
                                for (uint i = 0u; i < n; ++i) {
                                    p_cur[i] *= inv_p;
                                }
                                if (q_n > 0u) {
                                    float rem_q = 0.0f;
                                    for (uint j = 0u; j < q_n; ++j) {
                                        if (q_ids_loc[j] == c_tok) {
                                            q_cur[j] = 0.0f;
                                        } else {
                                            rem_q += q_cur[j];
                                        }
                                    }
                                    if (rem_q > 0.0f) {
                                        const float inv_q = precise::divide(1.0f, rem_q);
                                        for (uint j = 0u; j < q_n; ++j) {
                                            q_cur[j] *= inv_q;
                                        }
                                    }
                                }
                            } else {
                                float q_c = 0.0f;
                                for (uint j = 0u; j < q_n; ++j) {
                                    if (q_ids_loc[j] == c_tok) {
                                        q_c += q_cur[j];
                                    }
                                }
                                const float accept_prob = (q_c > 0.0f) ? min(1.0f, precise::divide(p_c, q_c)) : 0.0f;
                                if (xorshift64_next_f32(rng_st) < accept_prob) {
                                    found_child = c;
                                    break;
                                }
                                float rem_p = 0.0f;
                                for (uint i = 0u; i < n; ++i) {
                                    const uint id = tg_id[i];
                                    float qv = 0.0f;
                                    for (uint j = 0u; j < q_n; ++j) {
                                        if (q_ids_loc[j] == id) {
                                            qv += q_cur[j];
                                        }
                                    }
                                    const float diff = max(p_cur[i] - qv, 0.0f);
                                    p_cur[i] = diff;
                                    rem_p += diff;
                                }
                                if (rem_p <= 0.0f) {
                                    found_child = c;
                                    break;
                                }
                                const float inv_p = precise::divide(1.0f, rem_p);
                                for (uint i = 0u; i < n; ++i) {
                                    p_cur[i] *= inv_p;
                                }
                                float rem_q = 0.0f;
                                for (uint j = 0u; j < q_n; ++j) {
                                    if (q_ids_loc[j] == c_tok) {
                                        q_cur[j] = 0.0f;
                                    } else {
                                        rem_q += q_cur[j];
                                    }
                                }
                                if (rem_q > 0.0f) {
                                    const float inv_q = precise::divide(1.0f, rem_q);
                                    for (uint j = 0u; j < q_n; ++j) {
                                        q_cur[j] *= inv_q;
                                    }
                                }
                            }
                        }

                        if (found_child < Q4_REJECT_MAX_NODES) {
                            token = in.tokens[found_child];
                        } else {
                            const float u = xorshift64_next_f32(rng_st);
                            float cum = 0.0f;
                            uint last_pos = 0u;
                            bool picked = false;
                            for (uint i = 0u; i < n; ++i) {
                                if (p_cur[i] > 0.0f) {
                                    last_pos = i;
                                    cum += p_cur[i];
                                    if (cum > u) {
                                        token = tg_id[i];
                                        picked = true;
                                        break;
                                    }
                                }
                            }
                            if (!picked) {
                                token = tg_id[last_pos];
                            }
                        }
                    }
                }
            }

            out.output_tokens[step] = token;
            tg_last_tok = token;

            bool is_stop_tok = false;
            for (uint s = 0u; s < n_stops; ++s) {
                if (in.stop_tokens[s] == token) {
                    is_stop_tok = true;
                    break;
                }
            }
            const bool stop_now = is_stop_tok || (retained >= in.max_retained);

            if (found_child < Q4_REJECT_MAX_NODES) {
                tg_accepted += 1u;
                if (stop_now) {
                    tg_stopped = 1u;
                    tg_done = 1u;
                } else {
                    tg_cur = found_child;
                }
            } else {
                tg_stopped = stop_now ? 1u : 0u;
                tg_done = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_done != 0u) {
            break;
        }
    }

    if (tid == 0u) {
        for (uint i = tg_retained; i < SPEC_MAX_TREE_NODES; ++i) {
            out.retained_rows[i] = 0u;
            out.output_tokens[i] = 0u;
        }
        out.retained_count = tg_retained;
        out.accepted_count = tg_accepted;
        out.next_anchor = tg_last_tok;
        out.stopped = tg_stopped;
        rng_out[lane * 2u] = uint(rng_st);
        rng_out[lane * 2u + 1u] = uint(rng_st >> 32);
    }
}
#endif
