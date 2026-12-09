// LMTL_SLOTS: 0,1,2,3,4
// LMTL_PUSH: 30
// Native Apple Silicon Metal `simdgroup_matrix` Lightning Indexer + Zero-Skip Radix Top-512 + 4-Query Hash Union (`qwen4_qsa_idx.metal`).
// Fits comfortably in 32 KiB Apple threadgroup SRAM across all 3 ops:
//   SPEC_OP 0 (WG=128 = 4 simdgroups): 16.4 KiB
//   SPEC_OP 1 (WG=256 = 8 simdgroups):  1.0 KiB
//   SPEC_OP 2 (WG=256 = 8 simdgroups): 18.0 KiB (packed 4-bit atomic mask array!)
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 0u
#endif
#ifndef SPEC_1
#define SPEC_1 128u
#endif

constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint WG_SIZE = SPEC_1;

struct Pc {
    uint layer;
    uint max_pool;
    uint q_off;
    uint q_cnt;
    uint top_blk;
    float scale;
};

constexpr constant uint HD2 = 64u;
constexpr constant uint SDH = 128u;
constexpr constant uint UNION_STRIDE = 2049u;

kernel void main0(
    device const uint* iq [[buffer(0)]],
    device const uint* kp [[buffer(1)]],
    device uint*       sc [[buffer(2)]],
    device uint*       sel [[buffer(3)]],
    device const uint* fr [[buffer(4)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]
) {
    uint pos0 = fr[0];

#if SPEC_0 == 2u
    // OP 2: 4-Query SLM Hash Union (18.0 KiB threadgroup SRAM < 32 KiB!)
    threadgroup atomic_uint ht_key[4096];   // 16,384 B
    threadgroup atomic_uint ht_mask4[512];  //  2,048 B (8 x 4-bit masks per u32!)
    threadgroup atomic_uint sm_wr;

    uint g = tgid.x;
    uint N = pc.q_cnt;
    uint q0 = g * 4u;
    if (q0 >= N) { return; }
    uint q_len = min(4u, N - q0);

    for (uint i = tid; i < 4096u; i += 256u) {
        atomic_store_explicit(&ht_key[i], 0xFFFFFFFFu, memory_order_relaxed);
    }
    for (uint i = tid; i < 512u; i += 256u) {
        atomic_store_explicit(&ht_mask4[i], 0u, memory_order_relaxed);
    }
    if (tid == 0u) { atomic_store_explicit(&sm_wr, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total_in = q_len * pc.top_blk;
    for (uint idx = tid; idx < total_in; idx += 256u) {
        uint r = idx / pc.top_blk;
        uint k = idx - r * pc.top_blk;
        uint blk = sel[(q0 + r) * pc.top_blk + k];
        if (blk == 0xFFFFFFFFu) { continue; }
        uint slot = (blk * 2654435761u) >> 20u;
        uint bit = 1u << r;
        for (uint probe = 0u; probe < 4096u; ++probe) {
            uint expected = 0xFFFFFFFFu;
            bool won = atomic_compare_exchange_weak_explicit(
                &ht_key[slot], &expected, blk, memory_order_relaxed, memory_order_relaxed
            );
            if (won || expected == blk) {
                uint m_word = slot >> 3u;
                uint m_sh   = (slot & 7u) * 4u;
                atomic_fetch_or_explicit(&ht_mask4[m_word], bit << m_sh, memory_order_relaxed);
                break;
            }
            slot = (slot + 1u) & 4095u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint obase = g * UNION_STRIDE;
    for (uint i = tid; i < 4096u; i += 256u) {
        uint key = atomic_load_explicit(&ht_key[i], memory_order_relaxed);
        if (key != 0xFFFFFFFFu) {
            uint mask4 = (atomic_load_explicit(&ht_mask4[i >> 3u], memory_order_relaxed) >> ((i & 7u) * 4u)) & 0xFu;
            uint dst = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            sc[obase + 1u + dst] = (key << 4u) | mask4;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sc[obase] = atomic_load_explicit(&sm_wr, memory_order_relaxed);
    }
    return;

#elif SPEC_0 == 0u
    // OP 0: `simdgroup_matrix` Indexer Score [32, 32] -> packed f16 (WG=128 = 4 simdgroups)
    threadgroup half2 sh_k[32u * HD2]; // 8,192 B
    threadgroup half2 sh_q[32u * HD2]; // 8,192 B
    threadgroup float sh_s[32u * 32u]; // 4,096 B (20 KiB total!)

    threadgroup half* sh_kh = reinterpret_cast<threadgroup half*>(sh_k);
    threadgroup half* sh_qh = reinterpret_cast<threadgroup half*>(sh_q);

    uint q_blk = tgid.x;
    uint k_blk = tgid.y;
    uint q0 = q_blk * 32u;
    uint k0 = k_blk * 32u;
    if (q0 >= pc.q_cnt) { return; }
    uint q_len = min(32u, pc.q_cnt - q0);
    uint max_pool_valid = (pos0 + pc.q_off + q0 + q_len) >> 2u;
    if (k0 >= max_pool_valid) { return; }
    uint k_len = min(32u, max_pool_valid - k0);

    uint kp_layer_base = pc.layer * pc.max_pool * HD2;
    for (uint c = sg; c < 32u; c += 4u) {
        uint dst = c * HD2;
        if (c < k_len) {
            uint kb = kp_layer_base + (k0 + c) * HD2;
            sh_k[dst + lane]       = as_type<half2>(kp[kb + lane]);
            sh_k[dst + 32u + lane] = as_type<half2>(kp[kb + 32u + lane]);
        } else {
            sh_k[dst + lane]       = half2(0.0h);
            sh_k[dst + 32u + lane] = half2(0.0h);
        }
    }

    // 4 simdgroups partition [32, 32] as 2 along Q (16 rows/sg) x 2 along K (16 cols/sg) = 4 `8x8` tiles/sg!
    uint sg_q = sg & 1u;
    uint sg_k = sg >> 1u;
    uint r0 = sg_q * 16u;
    uint c0 = sg_k * 16u;

    for (uint i = tid; i < 1024u; i += 128u) { sh_s[i] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint h = 0u; h < 4u; ++h) {
        for (uint r = sg; r < 32u; r += 4u) {
            uint dst = r * HD2;
            if (r < q_len) {
                uint qb = ((pc.q_off + q0 + r) * 4u + h) * HD2;
                sh_q[dst + lane]       = as_type<half2>(iq[qb + lane]);
                sh_q[dst + 32u + lane] = as_type<half2>(iq[qb + 32u + lane]);
            } else {
                sh_q[dst + lane]       = half2(0.0h);
                sh_q[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dot_t[2][2];
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 2u; ++ct) {
                dot_t[rt][ct] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint ks = 0u; ks < 16u; ++ks) {
            simdgroup_half8x8 mq0, mq1, mk0, mk1;
            simdgroup_load(mq0, sh_qh + (r0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), false);
            simdgroup_load(mq1, sh_qh + (r0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), false);
            simdgroup_load(mk0, sh_kh + (c0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
            simdgroup_load(mk1, sh_kh + (c0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(dot_t[0][0], mq0, mk0, dot_t[0][0]);
            simdgroup_multiply_accumulate(dot_t[0][1], mq0, mk1, dot_t[0][1]);
            simdgroup_multiply_accumulate(dot_t[1][0], mq1, mk0, dot_t[1][0]);
            simdgroup_multiply_accumulate(dot_t[1][1], mq1, mk1, dot_t[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Accumulate ReLU(dot) into sh_s via dead sh_qh slice
        threadgroup float* stg = reinterpret_cast<threadgroup float*>(sh_q) + sg * 64u;
        #pragma unroll
        for (uint rt = 0u; rt < 2u; ++rt) {
            #pragma unroll
            for (uint ct = 0u; ct < 2u; ++ct) {
                simdgroup_store(dot_t[rt][ct], stg, 8u, ulong2(0, 0), false);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint it = 0u; it < 2u; ++it) {
                    uint idx = it * 32u + lane;
                    uint rr = idx >> 3u, cc = idx & 7u;
                    sh_s[(r0 + rt * 8u + rr) * 32u + c0 + ct * 8u + cc] += max(stg[idx], 0.0f);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint sc_stride2 = pc.max_pool >> 1u;
    for (uint idx = tid; idx < 32u * 16u; idx += 128u) {
        uint r = idx >> 4u;
        uint p2 = idx & 15u;
        uint col = k0 + p2 * 2u;
        if (r < q_len && col < pc.max_pool) {
            float v0 = sh_s[r * 32u + p2 * 2u + 0u] * pc.scale;
            float v1 = sh_s[r * 32u + p2 * 2u + 1u] * pc.scale;
            sc[(q0 + r) * sc_stride2 + (col >> 1u)] = as_type<uint>(half2(half(v0), half(v1)));
        }
    }
    return;

#else
    // OP 1: Zero-Skip 3-Pass FP16 Radix Top-512 Emitter (256 threads)
    threadgroup atomic_uint sm_hist[256];
    threadgroup uint sm_piv_hi;
    threadgroup uint sm_rem_hi;
    threadgroup uint sm_piv_u16;
    threadgroup atomic_uint sm_wr;

    uint q_loc = tgid.x;
    if (q_loc >= pc.q_cnt) { return; }
    uint q = pc.q_off + q_loc;
    uint pos = pos0 + q;
    uint n_pool = (pos + 1u) >> 2u;
    uint obase = q * pc.top_blk;

    if (n_pool <= pc.top_blk) {
        for (uint b = tid; b < pc.top_blk; b += 256u) {
            sel[obase + b] = (b < n_pool) ? b : 0xFFFFFFFFu;
        }
        return;
    }

    uint sc_stride2 = pc.max_pool >> 1u;
    uint sc_base = q_loc * sc_stride2;
    uint n_pairs = n_pool >> 1u;
    bool has_odd = (n_pool & 1u) != 0u;

    atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = w & 0xFFFFu;
        uint hi = w >> 16u;
        if (lo != 0u && (lo & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[lo >> 7u], 1u, memory_order_relaxed); }
        if (hi != 0u && (hi & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[hi >> 7u], 1u, memory_order_relaxed); }
    }
    if (has_odd && tid == 0u) {
        uint lo = sc[sc_base + n_pairs] & 0xFFFFu;
        if (lo != 0u && (lo & 0x8000u) == 0u) { atomic_fetch_add_explicit(&sm_hist[lo >> 7u], 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint nz_tot = 0u;
        for (uint b = 0u; b < 256u; ++b) { nz_tot += atomic_load_explicit(&sm_hist[b], memory_order_relaxed); }
        uint h0_val = atomic_load_explicit(&sm_hist[0], memory_order_relaxed) + (n_pool - nz_tot);
        atomic_store_explicit(&sm_hist[0], h0_val, memory_order_relaxed);
        uint acc = 0u, piv = 0u;
        for (int b = 255; b >= 0; --b) {
            uint c = atomic_load_explicit(&sm_hist[uint(b)], memory_order_relaxed);
            if (acc + c >= pc.top_blk) { piv = uint(b); break; }
            acc += c;
        }
        sm_piv_hi = piv;
        sm_rem_hi = pc.top_blk - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint piv_hi = sm_piv_hi;
    uint rem_hi = sm_rem_hi;

    if (tid < 128u) { atomic_store_explicit(&sm_hist[tid], 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = w & 0xFFFFu;
        uint hi = w >> 16u;
        if (lo != 0u && (lo & 0x8000u) == 0u && (lo >> 7u) == piv_hi) { atomic_fetch_add_explicit(&sm_hist[lo & 127u], 1u, memory_order_relaxed); }
        if (hi != 0u && (hi & 0x8000u) == 0u && (hi >> 7u) == piv_hi) { atomic_fetch_add_explicit(&sm_hist[hi & 127u], 1u, memory_order_relaxed); }
    }
    if (has_odd && tid == 0u) {
        uint lo = sc[sc_base + n_pairs] & 0xFFFFu;
        if (lo != 0u && (lo & 0x8000u) == 0u && (lo >> 7u) == piv_hi) { atomic_fetch_add_explicit(&sm_hist[lo & 127u], 1u, memory_order_relaxed); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        if (piv_hi == 0u) { atomic_store_explicit(&sm_hist[0], n_pool, memory_order_relaxed); }
        uint acc = 0u, piv_lo = 0u;
        for (int b = 127; b >= 0; --b) {
            uint c = atomic_load_explicit(&sm_hist[uint(b)], memory_order_relaxed);
            if (acc + c >= rem_hi) { piv_lo = uint(b); break; }
            acc += c;
        }
        sm_piv_u16 = (piv_hi << 7u) | piv_lo;
        atomic_store_explicit(&sm_wr, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint piv = sm_piv_u16;

    for (uint p = tid; p < n_pairs; p += 256u) {
        uint w = sc[sc_base + p];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        uint hi = ((w & 0x80000000u) != 0u) ? 0u : (w >> 16u);
        if (lo > piv) {
            uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            if (idx < pc.top_blk) { sel[obase + idx] = p * 2u; }
        }
        if (hi > piv) {
            uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            if (idx < pc.top_blk) { sel[obase + idx] = p * 2u + 1u; }
        }
    }
    if (has_odd && tid == 0u) {
        uint w = sc[sc_base + n_pairs];
        uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
        if (lo > piv) {
            uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
            if (idx < pc.top_blk) { sel[obase + idx] = n_pairs * 2u; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&sm_wr, memory_order_relaxed) < pc.top_blk) {
        for (uint p = tid; p < n_pairs; p += 256u) {
            uint w = sc[sc_base + p];
            uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
            uint hi = ((w & 0x80000000u) != 0u) ? 0u : (w >> 16u);
            if (lo == piv) {
                uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
                if (idx < pc.top_blk) { sel[obase + idx] = p * 2u; }
            }
            if (hi == piv) {
                uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
                if (idx < pc.top_blk) { sel[obase + idx] = p * 2u + 1u; }
            }
        }
        if (has_odd && tid == 0u) {
            uint w = sc[sc_base + n_pairs];
            uint lo = ((w & 0x8000u) != 0u) ? 0u : (w & 0xFFFFu);
            if (lo == piv) {
                uint idx = atomic_fetch_add_explicit(&sm_wr, 1u, memory_order_relaxed);
                if (idx < pc.top_blk) { sel[obase + idx] = n_pairs * 2u; }
            }
        }
    }
#endif
}
