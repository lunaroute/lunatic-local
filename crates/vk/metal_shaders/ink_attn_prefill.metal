// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
// LMTL_PUSH: 30
// Native Apple Silicon port of `ink_attn_prefill.comp` (FlashAttention-2 tiled prefill).
// Tiled FlashAttention-2 prefill for Inkling 2 Mini (Br=16 queries/WG, Bc=32 KV/tile in threadgroup memory).
// Reuses every global f16 K/V load 16x per WG (48x across the 3 GQA heads in L2), slashing
// long-context prefill attention traffic by 16-48x while keeping exact causal mask, SWA-1024
// window, on-the-fly relative-position bias, zero-sink softmax, and fused sigmoid(gate)*out -> Q8.
//
// Dispatch: (nh=24, ceil(n_tok / 16), 1), local_size_x = 256 (8 logical 32-lane warps, 2 queries/warp).
#include <metal_stdlib>
using namespace metal;

struct Pc {
    uint op;        // 1 = outv (f32), 2 = fused sigmoid(gate)*out -> (q8, sa)
    uint use_frame; // 1 = read base_pos from frame.pos; pc.pos holds n_tok
    uint pos;       // n_tok in this prefill chunk
    uint ring_mask;
    uint window;
    uint extent;
    uint slot_base; // in u32s (converted to uint2 offset via >> 1)
    uint n_kv;
    uint gqa_rep;
    float kq_scale;
};

struct Fr {
    uint pos;
    float tau;
};

constant uint HD = 128u;
constant uint N_REL = 16u;
constant uint BR = 16u;
constant uint BC = 32u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline float warp_max(float v) {
    v = max(v, simd_shuffle_xor(v, 16u));
    v = max(v, simd_shuffle_xor(v, 8u));
    v = max(v, simd_shuffle_xor(v, 4u));
    v = max(v, simd_shuffle_xor(v, 2u));
    v = max(v, simd_shuffle_xor(v, 1u));
    return v;
}

kernel void main0(
    device const float* q_buf [[buffer(0)]],
    device const float* r_buf [[buffer(1)]],
    device const uint2* K2 [[buffer(2)]],
    device const uint2* V2 [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const float* sinks [[buffer(5)]],
    device float* outv [[buffer(6)]],
    device const Fr* frame [[buffer(7)]],
    device const float* gate [[buffer(8)]],
    device int* q8 [[buffer(9)]],
    device float* sa [[buffer(10)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    threadgroup uint2 sh_K[BC][32];
    threadgroup uint2 sh_V[BC][32];
    threadgroup float sh_o[8][HD];

    uint lane = t & 31u;
    uint warp = t >> 5u;

    uint h = wg_id.x;
    uint nh = tg_per_grid.x;
    device const uint* fu = reinterpret_cast<device const uint*>(frame);
    bool is_seg = (pc.use_frame == 4u);
    uint seg_off = 0u;
    uint n_tok = pc.pos;
    if (is_seg) {
        uint seg_idx = wg_id.z;
        if (seg_idx >= fu[4096u]) { return; }
        seg_off = fu[4097u + seg_idx * 2u];
        n_tok   = fu[4097u + seg_idx * 2u + 1u];
    }
    uint q_blk = wg_id.y * BR;
    if (q_blk >= n_tok) { return; }

    uint base_pos = frame->pos;
    uint kvh = h / pc.gqa_rep;
    uint kvw4 = pc.n_kv * 32u;      // uint2s per f16 KV row
    uint slot_base4 = pc.slot_base >> 1u;
    uint kvh4 = kvh * 32u;

    // Each logical 32-lane warp owns 2 consecutive query tokens (t0_loc, t1_loc)
    uint t0_loc = q_blk + warp * 2u;
    uint t1_loc = t0_loc + 1u;
    bool v0 = (t0_loc < n_tok);
    bool v1 = (t1_loc < n_tok);
    uint p0 = base_pos + t0_loc;
    uint p1 = base_pos + t1_loc;
    uint t0 = seg_off + t0_loc;
    uint t1 = seg_off + t1_loc;
    uint gh0 = t0 * nh + h;
    uint gh1 = t1 * nh + h;

    float q0_0 = 0.0, q0_1 = 0.0, q0_2 = 0.0, q0_3 = 0.0;
    float q1_0 = 0.0, q1_1 = 0.0, q1_2 = 0.0, q1_3 = 0.0;
    float r0 = 0.0, r1 = 0.0;
    float sink0 = 0.0, sink1 = 0.0;
    if (v0) {
        uint qo = gh0 * HD + lane * 4u;
        q0_0 = q_buf[qo]      * pc.kq_scale;
        q0_1 = q_buf[qo + 1u] * pc.kq_scale;
        q0_2 = q_buf[qo + 2u] * pc.kq_scale;
        q0_3 = q_buf[qo + 3u] * pc.kq_scale;
        if (lane < N_REL) { r0 = r_buf[gh0 * N_REL + lane]; }
        sink0 = sinks[gh0];
    }
    if (v1) {
        uint qo = gh1 * HD + lane * 4u;
        q1_0 = q_buf[qo]      * pc.kq_scale;
        q1_1 = q_buf[qo + 1u] * pc.kq_scale;
        q1_2 = q_buf[qo + 2u] * pc.kq_scale;
        q1_3 = q_buf[qo + 3u] * pc.kq_scale;
        if (lane < N_REL) { r1 = r_buf[gh1 * N_REL + lane]; }
        sink1 = sinks[gh1];
    }

    uint s0 = (p0 + 1u > pc.window) ? (p0 + 1u - pc.window) : 0u;
    uint s1 = (p1 + 1u > pc.window) ? (p1 + 1u - pc.window) : 0u;

    uint q_min_pos = base_pos + q_blk;
    uint q_max_pos = base_pos + min(q_blk + BR - 1u, n_tok - 1u);
    uint k_start = (q_min_pos + 1u > pc.window) ? (q_min_pos + 1u - pc.window) : 0u;
    uint k_end = q_max_pos + 1u;

    // Zero-sink online softmax: initialize with virtual zero-value sink token at logit 0.0!
    float m0 = 0.0, l0 = 1.0;
    float o0_0 = 0.0, o0_1 = 0.0, o0_2 = 0.0, o0_3 = 0.0;
    float m1 = 0.0, l1 = 1.0;
    float o1_0 = 0.0, o1_1 = 0.0, o1_2 = 0.0, o1_3 = 0.0;

    for (uint kb = k_start; kb < k_end; kb += BC) {
        uint k_len = min(BC, k_end - kb);
        // Cooperative coalesced load of Bc=32 K/V rows (each warp loads 4 rows)
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint j = warp + rr * 8u;
            if (j < k_len) {
                uint k_log = kb + j;
                uint k_phys = (is_seg && k_log >= base_pos) ? (base_pos + seg_off + (k_log - base_pos)) : k_log;
                uint row = k_phys & pc.ring_mask;
                uint kv_off = slot_base4 + row * kvw4 + kvh4 + lane;
                sh_K[j][lane] = K2[kv_off];
                sh_V[j][lane] = V2[kv_off];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Early skip tile if completely outside both queries' causal/SWA window
        bool tile_q0 = v0 && (kb <= p0) && (kb + k_len > s0);
        bool tile_q1 = v1 && (kb <= p1) && (kb + k_len > s1);
        if (tile_q0 || tile_q1) {
            for (uint j = 0u; j < k_len; ++j) {
                uint kp = kb + j;
                bool a0 = tile_q0 && (kp >= s0) && (kp <= p0);
                bool a1 = tile_q1 && (kp >= s1) && (kp <= p1);
                if (!a0 && !a1) { continue; }

                uint2 kp2 = sh_K[j][lane];
                float2 k01 = float2(as_type<half2>(kp2.x));
                float2 k23 = float2(as_type<half2>(kp2.y));
                uint2 vp2 = sh_V[j][lane];
                float2 v01 = float2(as_type<half2>(vp2.x));
                float2 v23 = float2(as_type<half2>(vp2.y));

                if (a0) {
                    uint dist = p0 - kp;
                    float pd = q0_0 * k01.x + q0_1 * k01.y + q0_2 * k23.x + q0_3 * k23.y;
                    if (dist < pc.extent && lane < N_REL) {
                        pd += r0 * rel_bias[dist * N_REL + lane];
                    }
                    float sc = warp_sum(pd) - sink0;
                    float m_new = max(m0, sc);
                    float alpha = exp(m0 - m_new);
                    float beta = exp(sc - m_new);
                    l0 = l0 * alpha + beta;
                    m0 = m_new;
                    o0_0 = o0_0 * alpha + beta * v01.x;
                    o0_1 = o0_1 * alpha + beta * v01.y;
                    o0_2 = o0_2 * alpha + beta * v23.x;
                    o0_3 = o0_3 * alpha + beta * v23.y;
                }
                if (a1) {
                    uint dist = p1 - kp;
                    float pd = q1_0 * k01.x + q1_1 * k01.y + q1_2 * k23.x + q1_3 * k23.y;
                    if (dist < pc.extent && lane < N_REL) {
                        pd += r1 * rel_bias[dist * N_REL + lane];
                    }
                    float sc = warp_sum(pd) - sink1;
                    float m_new = max(m1, sc);
                    float alpha = exp(m1 - m_new);
                    float beta = exp(sc - m_new);
                    l1 = l1 * alpha + beta;
                    m1 = m_new;
                    o1_0 = o1_0 * alpha + beta * v01.x;
                    o1_1 = o1_1 * alpha + beta * v01.y;
                    o1_2 = o1_2 * alpha + beta * v23.x;
                    o1_3 = o1_3 * alpha + beta * v23.y;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue for query 0 (transpose lane*4+0..3 -> contiguous g*32+lane via sh_o[warp])
    if (v0) {
        float inv_l = 1.0 / l0;
        sh_o[warp][lane * 4u]      = o0_0 * inv_l;
        sh_o[warp][lane * 4u + 1u] = o0_1 * inv_l;
        sh_o[warp][lane * 4u + 2u] = o0_2 * inv_l;
        sh_o[warp][lane * 4u + 3u] = o0_3 * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v0) {
        if (pc.op == 1u) {
            for (uint g = 0u; g < 4u; ++g) {
                uint d = g * 32u + lane;
                outv[gh0 * HD + d] = sh_o[warp][d];
            }
        } else {
            for (uint g = 0u; g < 4u; ++g) {
                uint d = g * 32u + lane;
                float val = sh_o[warp][d] / (1.0 + exp(-gate[gh0 * HD + d]));
                float amax = warp_max(abs(val));
                float sc = amax / 127.0;
                float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
                int q = clamp(int(round(val * inv)), -127, 127);
                int q1 = simd_shuffle_xor(q, 1u);
                int q2 = simd_shuffle_xor(q, 2u);
                int q3 = simd_shuffle_xor(q1, 2u);
                uint grp = gh0 * 4u + g;
                if ((lane & 3u) == 0u) {
                    uint packed = (uint(q) & 0xFFu)
                                | ((uint(q1) & 0xFFu) << 8u)
                                | ((uint(q2) & 0xFFu) << 16u)
                                | ((uint(q3) & 0xFFu) << 24u);
                    q8[grp * 8u + (lane >> 2u)] = int(packed);
                }
                if (lane == 0u) { sa[grp] = sc; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Epilogue for query 1
    if (v1) {
        float inv_l = 1.0 / l1;
        sh_o[warp][lane * 4u]      = o1_0 * inv_l;
        sh_o[warp][lane * 4u + 1u] = o1_1 * inv_l;
        sh_o[warp][lane * 4u + 2u] = o1_2 * inv_l;
        sh_o[warp][lane * 4u + 3u] = o1_3 * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (v1) {
        if (pc.op == 1u) {
            for (uint g = 0u; g < 4u; ++g) {
                uint d = g * 32u + lane;
                outv[gh1 * HD + d] = sh_o[warp][d];
            }
        } else {
            for (uint g = 0u; g < 4u; ++g) {
                uint d = g * 32u + lane;
                float val = sh_o[warp][d] / (1.0 + exp(-gate[gh1 * HD + d]));
                float amax = warp_max(abs(val));
                float sc = amax / 127.0;
                float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
                int q = clamp(int(round(val * inv)), -127, 127);
                int q1 = simd_shuffle_xor(q, 1u);
                int q2 = simd_shuffle_xor(q, 2u);
                int q3 = simd_shuffle_xor(q1, 2u);
                uint grp = gh1 * 4u + g;
                if ((lane & 3u) == 0u) {
                    uint packed = (uint(q) & 0xFFu)
                                | ((uint(q1) & 0xFFu) << 8u)
                                | ((uint(q2) & 0xFFu) << 16u)
                                | ((uint(q3) & 0xFFu) << 24u);
                    q8[grp * 8u + (lane >> 2u)] = int(packed);
                }
                if (lane == 0u) { sa[grp] = sc; }
            }
        }
    }
}
