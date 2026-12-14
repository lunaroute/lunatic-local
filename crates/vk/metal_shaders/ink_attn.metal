// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
// LMTL_PUSH: 30
// Native Apple Silicon port of `ink_attn.comp` (Inkling 2 Mini decode attention).
// 24 WGs (1 per Q head), 256 threads (8 warps, 4 floats/lane = zero register spill),
// branchless online softmax + on-the-fly relative-position bias dot + zero sink +
// fused sigmoid(gate)*out -> (q8, sa) epilogue (op == 2).
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
constexpr constant uint SPEC_OP = SPEC_0;

struct Pc {
    uint op;        // 0 = append, 1 = attend (outv), 2 = attend + fused sigmoid(gate)*out -> (q8, sa)
    uint use_frame; // 0 = use pc.pos, 1 = read pos from binding 7
    uint pos;
    uint ring_mask;
    uint window;
    uint extent;
    uint slot_base;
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

// Exact IEEE-754 f32 -> f16 Round-to-Nearest-Even.
inline uint f32_to_f16_rne(float x) {
    uint b = as_type<uint>(x);
    uint sign = (b >> 16u) & 0x8000u;
    uint mag = b & 0x7FFFFFFFu;
    if (mag >= 0x47800000u) {
        return sign | ((mag > 0x7F800000u) ? 0x7E00u : 0x7C00u);
    }
    if (mag < 0x38800000u) {
        int shift = 126 - int(mag >> 23u);
        if (shift > 24) { return sign; }
        uint mant = (mag & 0x007FFFFFu) | 0x00800000u;
        uint half_ulp = 1u << (shift - 1);
        uint rem = mant & ((1u << shift) - 1u);
        uint res = mant >> shift;
        if (rem > half_ulp || (rem == half_ulp && (res & 1u) != 0u)) { res += 1u; }
        return sign | res;
    }
    return sign | (((mag - 0x38000000u) + 0x0FFFu + ((mag >> 13u) & 1u)) >> 13u);
}

inline uint pack_f16x2_rne(float a, float b) {
    return f32_to_f16_rne(a) | (f32_to_f16_rne(b) << 16u);
}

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
    device const float* q_or_k [[buffer(0)]],
    device const float* r_or_v [[buffer(1)]],
    device uint* K [[buffer(2)]],
    device uint* V [[buffer(3)]],
    device const float* rel_bias [[buffer(4)]],
    device const float* sinks [[buffer(5)]],
    device float* outv [[buffer(6)]],
    device const uint* fu [[buffer(7)]],
    device const float* gate [[buffer(8)]],
    device int* q8 [[buffer(9)]],
    device float* sa [[buffer(10)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 gid [[thread_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device const uint2* K2 = reinterpret_cast<device const uint2*>(K);
    device const uint2* V2 = reinterpret_cast<device const uint2*>(V);
    device const Fr* frame = reinterpret_cast<device const Fr*>(fu);

    threadgroup float sh_q[HD];
    threadgroup float sh_r[N_REL];
    threadgroup float sh_m[8];
    threadgroup float sh_l[8];
    threadgroup float sh_o[8][HD];

    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;
    uint kvw2 = (pc.n_kv * HD) >> 1u;
    uint cur_pos = (pc.use_frame != 0u) ? frame->pos : pc.pos;

    if (op == 0u) {
        uint i = gid.x;
        if (i < kvw2) {
            uint row = cur_pos & pc.ring_mask;
            uint dst = pc.slot_base + row * kvw2 + i;
            K[dst] = pack_f16x2_rne(q_or_k[2u * i], q_or_k[2u * i + 1u]);
            V[dst] = pack_f16x2_rne(r_or_v[2u * i], r_or_v[2u * i + 1u]);
        }
        return;
    }

    uint h = wg_id.x;
    uint tok_m = wg_id.y;
    uint nh = tg_per_grid.x;
    uint gh = tok_m * nh + h;
    uint slot_base_eff = pc.slot_base;
    if ((pc.use_frame & 2u) != 0u) {
        cur_pos = fu[2048u + tok_m];
        uint seq_id = fu[4096u + tok_m];
        slot_base_eff += seq_id * (pc.pos << 16u);
    } else {
        cur_pos += tok_m;
    }
    uint kvh = h / pc.gqa_rep;
    uint kvw4 = kvw2 >> 1u;             // uint2s per KV row (256 for n_kv=8, HD=128)
    uint slot_base4 = slot_base_eff >> 1u;
    uint kvh4 = kvh * 32u;              // 32 uint2s = 128 f16s per KV head
    uint lane = t & 31u;
    uint warp = t >> 5u;

    if (t < HD) { sh_q[t] = q_or_k[gh * HD + t] * pc.kq_scale; }
    if (t < N_REL) { sh_r[t] = r_or_v[gh * N_REL + t]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float q0 = sh_q[lane * 4u];
    float q1 = sh_q[lane * 4u + 1u];
    float q2 = sh_q[lane * 4u + 2u];
    float q3 = sh_q[lane * 4u + 3u];
    float r_lane = (lane < N_REL) ? sh_r[lane] : 0.0;
    float sink_h = sinks[gh];

    uint n_tok = cur_pos + 1u;
    uint start_pos = (n_tok > pc.window) ? (n_tok - pc.window) : 0u;

    float wm = -3.4e38;
    float wl = 0.0;
    float wo0 = 0.0, wo1 = 0.0, wo2 = 0.0, wo3 = 0.0;

    for (uint kp = start_pos + warp; kp <= cur_pos; kp += 8u) {
        uint row = kp & pc.ring_mask;
        // Contiguous 64-bit (uint2) load per lane = single 256 B coalesced warp load!
        uint kv_off = slot_base4 + row * kvw4 + kvh4 + lane;
        uint2 kp2 = K2[kv_off];
        float2 k01 = float2(as_type<half2>(kp2.x));
        float2 k23 = float2(as_type<half2>(kp2.y));

        uint dist = cur_pos - kp;
        float qk = warp_sum(q0 * k01.x + q1 * k01.y + q2 * k23.x + q3 * k23.y);
        float rb_part = (dist < pc.extent && lane < N_REL) ? (r_lane * rel_bias[dist * N_REL + lane]) : 0.0;
        float rb = warp_sum(rb_part);
        float s = (qk + rb - sink_h) * 1.4426950408889634;

        float m_new = max(wm, s);
        float alpha = (wl > 0.0) ? exp2(wm - m_new) : 0.0;
        float beta = exp2(s - m_new);
        wl = wl * alpha + beta;
        wm = m_new;

        uint2 vp2 = V2[kv_off];
        float2 v01 = float2(as_type<half2>(vp2.x));
        float2 v23 = float2(as_type<half2>(vp2.y));
        wo0 = wo0 * alpha + beta * v01.x;
        wo1 = wo1 * alpha + beta * v01.y;
        wo2 = wo2 * alpha + beta * v23.x;
        wo3 = wo3 * alpha + beta * v23.y;
    }

    if (lane == 0u) {
        sh_m[warp] = wm;
        sh_l[warp] = wl;
    }
    sh_o[warp][lane * 4u]      = wo0;
    sh_o[warp][lane * 4u + 1u] = wo1;
    sh_o[warp][lane * 4u + 2u] = wo2;
    sh_o[warp][lane * 4u + 3u] = wo3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t >= HD) { return; }

    float mx = 0.0;
    for (uint w = 0u; w < 8u; ++w) {
        if (sh_l[w] > 0.0) { mx = max(mx, sh_m[w]); }
    }
    float denom = exp2(0.0 - mx);
    float gw0 = (sh_l[0] > 0.0) ? exp2(sh_m[0] - mx) : 0.0; denom += sh_l[0] * gw0;
    float gw1 = (sh_l[1] > 0.0) ? exp2(sh_m[1] - mx) : 0.0; denom += sh_l[1] * gw1;
    float gw2 = (sh_l[2] > 0.0) ? exp2(sh_m[2] - mx) : 0.0; denom += sh_l[2] * gw2;
    float gw3 = (sh_l[3] > 0.0) ? exp2(sh_m[3] - mx) : 0.0; denom += sh_l[3] * gw3;
    float gw4 = (sh_l[4] > 0.0) ? exp2(sh_m[4] - mx) : 0.0; denom += sh_l[4] * gw4;
    float gw5 = (sh_l[5] > 0.0) ? exp2(sh_m[5] - mx) : 0.0; denom += sh_l[5] * gw5;
    float gw6 = (sh_l[6] > 0.0) ? exp2(sh_m[6] - mx) : 0.0; denom += sh_l[6] * gw6;
    float gw7 = (sh_l[7] > 0.0) ? exp2(sh_m[7] - mx) : 0.0; denom += sh_l[7] * gw7;

    float acc = sh_o[0][t] * gw0 + sh_o[1][t] * gw1 + sh_o[2][t] * gw2 + sh_o[3][t] * gw3
              + sh_o[4][t] * gw4 + sh_o[5][t] * gw5 + sh_o[6][t] * gw6 + sh_o[7][t] * gw7;
    float val = acc / denom;

    if (op == 1u) {
        outv[gh * HD + t] = val;
    } else {
        val *= 1.0 / (1.0 + exp(-gate[gh * HD + t]));
        float amax = warp_max(abs(val));
        float d = amax / 127.0;
        float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
        int q = clamp(int(round(val * inv)), -127, 127);
        int q1 = simd_shuffle_xor(q, 1u);
        int q2 = simd_shuffle_xor(q, 2u);
        int q3 = simd_shuffle_xor(q1, 2u);
        uint g = gh * 4u + warp;
        if ((lane & 3u) == 0u) {
            uint packed = (uint(q) & 0xFFu)
                        | ((uint(q1) & 0xFFu) << 8u)
                        | ((uint(q2) & 0xFFu) << 16u)
                        | ((uint(q3) & 0xFFu) << 24u);
            q8[g * 8u + (lane >> 2u)] = int(packed);
        }
        if (lane == 0u) {
            sa[g] = d;
        }
    }
}
