// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon port of `flint_ops.comp` (RecursiveSI Flint fused decode & prefill ops).
// SPEC_0 (id=0): SPEC_OP (dead-code-eliminates all unused ops per pipeline)
// SPEC_1 (id=1): KV_Q8   (0 = packed F16 KV, 1 = Q8_0 KV)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
#ifndef SPEC_1
#define SPEC_1 0u
#endif
constexpr constant uint SPEC_OP = SPEC_0;
constexpr constant uint KV_Q8   = SPEC_1;

struct Pc {
    uint op;
    uint a0;
    uint a1;
    uint a2;
    uint a3;
    uint a4;
    float f0;
    float f1;
};

constant uint FL_OP_RMSNORM_Q                  = 0u;
constant uint FL_OP_RES_ADD_RMSNORM_Q          = 1u;
constant uint FL_OP_QK_NORM_ROPE_KV            = 2u;
constant uint FL_OP_ROUTER_SIGMOID_TOP6        = 3u;
constant uint FL_OP_SWIGLU_Q                   = 4u;
constant uint FL_OP_MOE_SHEXP_ADD_NORM_Q       = 5u;
constant uint FL_OP_RMSNORM_F16                = 6u;
constant uint FL_OP_RES_ADD_RMSNORM_F16        = 7u;
constant uint FL_OP_SWIGLU_F16                 = 8u;
constant uint FL_OP_MOE_SHEXP_COMBINE_NORM_F16 = 9u;
constant uint FL_OP_COPY_LAST                  = 10u;
constant uint FL_OP_ARGMAX_ROWS                = 11u;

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

inline uint pack_f16x2(float a, float b) {
    return as_type<uint>(half2(a, b));
}

inline void quant_store_b4_b5(float val, uint qblk, uint lane, device uint* b4u, device float* b5f) {
    float amax = warp_max(abs(val));
    float d = amax / 127.0;
    float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
    int q = clamp(int(round(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b4u[qblk * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { b5f[qblk] = d; }
}

inline void quant_store_b6_b7(float val, uint qblk, uint lane, device uint* b6u, device float* b7f) {
    float amax = warp_max(abs(val));
    float d = amax / 127.0;
    float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
    int q = clamp(int(round(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b6u[qblk * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { b7f[qblk] = d; }
}

// Store 128 floats across a 128-thread half-WG (4 warps of 32: t_h = 0..127, half_id = 0|1) into Q8_0 head slot.
inline void store_kv128_q8_b4_half(uint head_base, float val, uint t_h, uint half_id, uint warp_h, uint lane,
                                   device uint* b4u, threadgroup float* sm0) {
    float amax = warp_max(abs(val));
    float d = amax / 127.0;
    float inv = (amax > 0.0) ? (127.0 / amax) : 0.0;
    int q = clamp(int(round(val * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q, 1u);
    int q2 = simd_shuffle_xor(q, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint packed = (uint(q) & 0xFFu)
                    | ((uint(q1) & 0xFFu) << 8u)
                    | ((uint(q2) & 0xFFu) << 16u)
                    | ((uint(q3) & 0xFFu) << 24u);
        b4u[head_base + 2u + warp_h * 8u + (lane >> 2u)] = packed;
    }
    if (lane == 0u) { sm0[half_id * 4u + warp_h] = d; }
}

kernel void main0(
    device float* b0f [[buffer(0)]],
    device float* b1f [[buffer(1)]],
    device float* b2f [[buffer(2)]],
    device float* b3f [[buffer(3)]],
    device float* b4f [[buffer(4)]],
    device float* b5f [[buffer(5)]],
    device float* b6f [[buffer(6)]],
    device float* b7f [[buffer(7)]],
    constant Pc& pc [[buffer(30)]],
    uint3 wg_id [[threadgroup_position_in_grid]],
    uint3 tg_per_grid [[threadgroups_per_grid]],
    uint3 gid [[thread_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]
) {
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device uint* b6u = reinterpret_cast<device uint*>(b6f);
    device uint* b7u = reinterpret_cast<device uint*>(b7f);

    threadgroup float sm0[8];
    threadgroup uint  sm_idx[256];
    threadgroup float sm_rope[256];
    threadgroup float sm_sin[64];
    threadgroup float sm_cos[64];

    uint lane = t & 31u;
    uint warp = t >> 5u;
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    // 0: RMSNorm(x, w) -> optional xn_f32 (b3) + q8 (b4u) + sa (b5f).
    // Dispatch: (1, 1, 1). Push: a0=n_embd(2048), a1=write_f32, f0=eps.
    if (op == FL_OP_RMSNORM_Q) {
        uint n = pc.a0;
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[i];
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[i] * sc * b1f[i];
            if (pc.a1 != 0u) { b3f[i] = y; }
            quant_store_b4_b5(y, g, lane, b4u, b5f);
        }
        return;
    }

    // 1: Fused residual add `h += sub` (b0 += b1) + RMSNorm(h, w_norm(b2)) -> xn_f32 (b3, opt) + q8 (b4u) + sa (b5f).
    // Dispatch: (1, 1, 1). Push: a0=n_embd(2048), a1=write_f32, f0=eps.
    if (op == FL_OP_RES_ADD_RMSNORM_Q) {
        uint n = pc.a0;
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[i] + b1f[i];
            b0f[i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b0f[i] * sc * b2f[i];
            if (pc.a1 != 0u) { b3f[i] = y; }
            quant_store_b4_b5(y, g, lane, b4u, b5f);
        }
        return;
    }

    // 2: Per-head Q/K RMSNorm (`hd=128`) + conditional NeoX RoPE (`use_rope = pc.a4`) + KV cache store (F16 or Q8_0)!
    // 2 heads per 256-thread WG (half_id=0 -> warp 0..3, half_id=1 -> warp 4..7).
    // Dispatch: ((n_head + n_kv) / 2, N, 1).
    if (op == FL_OP_QK_NORM_ROPE_KV) {
        uint half_id = t >> 7u;      // 0 or 1
        uint t_h = t & 127u;         // 0..127
        uint warp_h = t_h >> 5u;     // 0..3
        uint head_g = wg_id.x * 2u + half_id;
        uint tok = wg_id.y;
        uint use_rope = pc.a4 & 1u;
        uint n_pool = pc.a4 >> 1u;
        uint pos = (n_pool != 0u) ? b5u[tok * 2u] : (b5u[0] + tok);
        bool is_seg = (n_pool == 0u) && ((b5u[3] & 0x40000000u) != 0u);
        uint pos_rope = is_seg ? b5u[8u + tok] : pos;
        uint kv_layer_idx = (n_pool != 0u) ? (b5u[tok * 2u + 1u] * n_pool + pc.a0) : pc.a0;
        uint hd = 128u;
        uint half_hd = 64u;
        bool is_q = (head_g < pc.a2);
        bool is_k = (!is_q) && (head_g < pc.a2 + pc.a3);

        // Compute sin/cos ONCE per WG on threads 0..63 (shared by both heads in this WG!)
        if (use_rope != 0u && t < 64u) {
            float ang = float(pos_rope) * exp2(-log2(pc.f1) * float(t) * (1.0 / 64.0));
            sm_sin[t] = sin(ang);
            sm_cos[t] = cos(ang);
        }

        float val = 0.0;
        float vv = 0.0;
        if (is_q) {
            val = b0f[(tok * pc.a2 + head_g) * hd + t_h];
        } else if (is_k) {
            uint kh = head_g - pc.a2;
            uint in_base = (tok * pc.a3 + kh) * hd;
            val = b1f[in_base + t_h];
            vv  = b2f[in_base + t_h];
        }
        float ss = warp_sum(val * val);
        if (lane == 0u) { sm0[half_id * 4u + warp_h] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint sb = half_id * 4u;
        float sc = rsqrt((sm0[sb] + sm0[sb + 1u] + sm0[sb + 2u] + sm0[sb + 3u]) * (1.0 / 128.0) + pc.f0);
        if (is_q) { val = val * sc * b3f[t_h]; }
        else if (is_k) { val = val * sc * b3f[hd + t_h]; }
        if (use_rope != 0u) {
            sm_rope[half_id * 128u + t_h] = val;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint pair = (t_h < half_hd) ? t_h : (t_h - half_hd);
            float s = sm_sin[pair], c = sm_cos[pair];
            float x0 = sm_rope[half_id * 128u + pair];
            float x1 = sm_rope[half_id * 128u + pair + half_hd];
            val = (t_h < half_hd) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        if (is_q) {
            b0f[(tok * pc.a2 + head_g) * hd + t_h] = val;
        }
        if (KV_Q8 == 0u) {
            if (is_k) {
                float kv1 = simd_shuffle_xor(val, 1u);
                float vv1 = simd_shuffle_xor(vv, 1u);
                if ((t_h & 1u) == 0u) {
                    uint kh = head_g - pc.a2;
                    uint kv_slot = pos % pc.a1;
                    uint hd2 = 64u;
                    uint slot_stride = 2u * pc.a3 * hd2;
                    uint base = (kv_layer_idx * pc.a1 + kv_slot) * slot_stride;
                    b4u[base + kh * hd2 + (t_h >> 1u)] = pack_f16x2(val, kv1);
                    b4u[base + (pc.a3 + kh) * hd2 + (t_h >> 1u)] = pack_f16x2(vv, vv1);
                }
            }
        } else {
            // Note: Q-head WGs have both halves as Q; K-head WGs have both halves as K (since n_head=32 is even)!
            if (wg_id.x * 2u >= pc.a2) {
                uint kh = head_g - pc.a2;
                uint kv_slot = pos % pc.a1;
                uint head_u32 = 34u;
                uint slot_stride = 2u * pc.a3 * head_u32;
                uint base = (kv_layer_idx * pc.a1 + kv_slot) * slot_stride;
                if (is_k) { store_kv128_q8_b4_half(base + kh * head_u32, val, t_h, half_id, warp_h, lane, b4u, sm0); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_k && t_h < 2u) {
                    b4u[base + kh * head_u32 + t_h] = pack_f16x2(sm0[half_id * 4u + t_h * 2u], sm0[half_id * 4u + t_h * 2u + 1u]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_k) { store_kv128_q8_b4_half(base + (pc.a3 + kh) * head_u32, vv, t_h, half_id, warp_h, lane, b4u, sm0); }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_k && t_h < 2u) {
                    b4u[base + (pc.a3 + kh) * head_u32 + t_h] = pack_f16x2(sm0[half_id * 4u + t_h * 2u], sm0[half_id * 4u + t_h * 2u + 1u]);
                }
            }
        }
        return;
    }

    // 3: 256-expert Sigmoid router -> top-6 ids (b3u) + sum-normalized routing weights (b4f)!
    // Dispatch: (1, N, 1). Only warp 0 runs (32 lanes x 8 experts/lane = 256).
    if (op == FL_OP_ROUTER_SIGMOID_TOP6) {
        if (warp != 0u) { return; }
        uint tok = wg_id.y;
        uint ne = pc.a0;
        uint k_sel = pc.a1;
        uint rb = tok * ne;
        uint ob = tok * k_sel;
        uint i0 = lane,        i1 = lane + 32u,  i2 = lane + 64u,  i3 = lane + 96u,
             i4 = lane + 128u, i5 = lane + 160u, i6 = lane + 192u, i7 = lane + 224u;
        float s0 = (i0 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i0]))) : -1.0;
        float s1 = (i1 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i1]))) : -1.0;
        float s2 = (i2 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i2]))) : -1.0;
        float s3 = (i3 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i3]))) : -1.0;
        float s4 = (i4 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i4]))) : -1.0;
        float s5 = (i5 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i5]))) : -1.0;
        float s6 = (i6 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i6]))) : -1.0;
        float s7 = (i7 < ne) ? (1.0 / (1.0 + exp(-b0f[rb + i7]))) : -1.0;

        float w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0, w4 = 0.0, w5 = 0.0;
        float wsum = 0.0;
        for (uint r = 0u; r < k_sel; ++r) {
            float lm = s0; uint li = i0;
            if (s1 > lm) { lm = s1; li = i1; }
            if (s2 > lm) { lm = s2; li = i2; }
            if (s3 > lm) { lm = s3; li = i3; }
            if (s4 > lm) { lm = s4; li = i4; }
            if (s5 > lm) { lm = s5; li = i5; }
            if (s6 > lm) { lm = s6; li = i6; }
            if (s7 > lm) { lm = s7; li = i7; }
            float gm = warp_max(lm);
            uint cand = (lm == gm) ? li : 0xFFFFFFFFu;
            cand = min(cand, simd_shuffle_xor(cand, 16u));
            cand = min(cand, simd_shuffle_xor(cand, 8u));
            cand = min(cand, simd_shuffle_xor(cand, 4u));
            cand = min(cand, simd_shuffle_xor(cand, 2u));
            cand = min(cand, simd_shuffle_xor(cand, 1u));
            if (i0 == cand) { s0 = -1.0; }
            if (i1 == cand) { s1 = -1.0; }
            if (i2 == cand) { s2 = -1.0; }
            if (i3 == cand) { s3 = -1.0; }
            if (i4 == cand) { s4 = -1.0; }
            if (i5 == cand) { s5 = -1.0; }
            if (i6 == cand) { s6 = -1.0; }
            if (i7 == cand) { s7 = -1.0; }
            if (lane == 0u) {
                b3u[ob + r] = cand;
                wsum += gm;
                if (r == 0u) w0 = gm; else if (r == 1u) w1 = gm; else if (r == 2u) w2 = gm;
                else if (r == 3u) w3 = gm; else if (r == 4u) w4 = gm; else w5 = gm;
            }
        }
        if (lane == 0u) {
            float inv = pc.f0 / max(wsum, 6.103515625e-5);
            if (k_sel > 0u) b4f[ob + 0u] = w0 * inv;
            if (k_sel > 1u) b4f[ob + 1u] = w1 * inv;
            if (k_sel > 2u) b4f[ob + 2u] = w2 * inv;
            if (k_sel > 3u) b4f[ob + 3u] = w3 * inv;
            if (k_sel > 4u) b4f[ob + 4u] = w4 * inv;
            if (k_sel > 5u) b4f[ob + 5u] = w5 * inv;
        }
        return;
    }

    // 4: SwiGLU + int8 quant (`silu(gate) * up -> q8(b4u), sa(b5f)`).
    // Dispatch: (ceil((n_ff/32) / 8), n_slots, 1). Push: a0=n_ff, a1=n_ff/32.
    if (op == FL_OP_SWIGLU_Q) {
        uint g = wg_id.x * 8u + warp;
        if (g >= pc.a1) { return; }
        uint slot = wg_id.y;
        uint off = slot * pc.a0 + g * 32u + lane;
        float gv = b0f[off];
        float y = (gv / (1.0 + exp(-gv))) * b1f[off];
        quant_store_b4_b5(y, slot * pc.a1 + g, lane, b4u, b5f);
        return;
    }

    // 5: Decode fused MoE 6-slot reduce + shared expert + residual add `h` + next layer RMSNorm->q8,sa!
    // Register-cached for n == 2048, k_exp == 6.
    // Dispatch: (1, 1, 1).
    if (op == FL_OP_MOE_SHEXP_ADD_NORM_Q) {
        uint n = pc.a0;
        uint k_exp = pc.a1;
        if (n == 2048u && k_exp == 6u) {
            float v0 = b2f[0u*256u+t] + b1f[0u*256u+t] + b0f[0u*2048u+0u*256u+t] + b0f[1u*2048u+0u*256u+t] + b0f[2u*2048u+0u*256u+t] + b0f[3u*2048u+0u*256u+t] + b0f[4u*2048u+0u*256u+t] + b0f[5u*2048u+0u*256u+t];
            float v1 = b2f[1u*256u+t] + b1f[1u*256u+t] + b0f[0u*2048u+1u*256u+t] + b0f[1u*2048u+1u*256u+t] + b0f[2u*2048u+1u*256u+t] + b0f[3u*2048u+1u*256u+t] + b0f[4u*2048u+1u*256u+t] + b0f[5u*2048u+1u*256u+t];
            float v2 = b2f[2u*256u+t] + b1f[2u*256u+t] + b0f[0u*2048u+2u*256u+t] + b0f[1u*2048u+2u*256u+t] + b0f[2u*2048u+2u*256u+t] + b0f[3u*2048u+2u*256u+t] + b0f[4u*2048u+2u*256u+t] + b0f[5u*2048u+2u*256u+t];
            float v3 = b2f[3u*256u+t] + b1f[3u*256u+t] + b0f[0u*2048u+3u*256u+t] + b0f[1u*2048u+3u*256u+t] + b0f[2u*2048u+3u*256u+t] + b0f[3u*2048u+3u*256u+t] + b0f[4u*2048u+3u*256u+t] + b0f[5u*2048u+3u*256u+t];
            float v4 = b2f[4u*256u+t] + b1f[4u*256u+t] + b0f[0u*2048u+4u*256u+t] + b0f[1u*2048u+4u*256u+t] + b0f[2u*2048u+4u*256u+t] + b0f[3u*2048u+4u*256u+t] + b0f[4u*2048u+4u*256u+t] + b0f[5u*2048u+4u*256u+t];
            float v5 = b2f[5u*256u+t] + b1f[5u*256u+t] + b0f[0u*2048u+5u*256u+t] + b0f[1u*2048u+5u*256u+t] + b0f[2u*2048u+5u*256u+t] + b0f[3u*2048u+5u*256u+t] + b0f[4u*2048u+5u*256u+t] + b0f[5u*2048u+5u*256u+t];
            float v6 = b2f[6u*256u+t] + b1f[6u*256u+t] + b0f[0u*2048u+6u*256u+t] + b0f[1u*2048u+6u*256u+t] + b0f[2u*2048u+6u*256u+t] + b0f[3u*2048u+6u*256u+t] + b0f[4u*2048u+6u*256u+t] + b0f[5u*2048u+6u*256u+t];
            float v7 = b2f[7u*256u+t] + b1f[7u*256u+t] + b0f[0u*2048u+7u*256u+t] + b0f[1u*2048u+7u*256u+t] + b0f[2u*2048u+7u*256u+t] + b0f[3u*2048u+7u*256u+t] + b0f[4u*2048u+7u*256u+t] + b0f[5u*2048u+7u*256u+t];
            b2f[0u*256u+t] = v0; b2f[1u*256u+t] = v1; b2f[2u*256u+t] = v2; b2f[3u*256u+t] = v3;
            b2f[4u*256u+t] = v4; b2f[5u*256u+t] = v5; b2f[6u*256u+t] = v6; b2f[7u*256u+t] = v7;
            if (pc.a2 == 0u) { return; }
            float ss = warp_sum(v0*v0 + v1*v1 + v2*v2 + v3*v3 + v4*v4 + v5*v5 + v6*v6 + v7*v7);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
            quant_store_b6_b7(v0 * sc * b3f[0u*256u+t], warp +  0u, lane, b6u, b7f);
            quant_store_b6_b7(v1 * sc * b3f[1u*256u+t], warp +  8u, lane, b6u, b7f);
            quant_store_b6_b7(v2 * sc * b3f[2u*256u+t], warp + 16u, lane, b6u, b7f);
            quant_store_b6_b7(v3 * sc * b3f[3u*256u+t], warp + 24u, lane, b6u, b7f);
            quant_store_b6_b7(v4 * sc * b3f[4u*256u+t], warp + 32u, lane, b6u, b7f);
            quant_store_b6_b7(v5 * sc * b3f[5u*256u+t], warp + 40u, lane, b6u, b7f);
            quant_store_b6_b7(v6 * sc * b3f[6u*256u+t], warp + 48u, lane, b6u, b7f);
            quant_store_b6_b7(v7 * sc * b3f[7u*256u+t], warp + 56u, lane, b6u, b7f);
            return;
        }
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) {
            float acc = b2f[i] + b1f[i];
            for (uint e = 0u; e < k_exp; ++e) {
                acc += b0f[e * n + i];
            }
            b2f[i] = acc;
            ss += acc * acc;
        }
        if (pc.a2 == 0u) { return; }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        uint n_grp = n >> 5u;
        for (uint g = warp; g < n_grp; g += 8u) {
            uint i = g * 32u + lane;
            float y = b2f[i] * sc * b3f[i];
            quant_store_b6_b7(y, g, lane, b6u, b7f);
        }
        return;
    }

    // 6: Batched prefill RMSNorm(h, w) -> packed F16 `xn_f16 [N, n/2 u32]` (register-cached when n == 2048).
    // Dispatch: (1, N, 1). b0=h, b1=w, b2u=xn_f16. Push: a0=n_embd(2048), f0=eps.
    if (op == FL_OP_RMSNORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        if (n == 2048u) {
            uint p0 = 0u * 256u + t, p1 = 1u * 256u + t, p2 = 2u * 256u + t, p3 = 3u * 256u + t;
            float2 r0 = float2(b0f[base + p0*2u], b0f[base + p0*2u + 1u]);
            float2 r1 = float2(b0f[base + p1*2u], b0f[base + p1*2u + 1u]);
            float2 r2 = float2(b0f[base + p2*2u], b0f[base + p2*2u + 1u]);
            float2 r3 = float2(b0f[base + p3*2u], b0f[base + p3*2u + 1u]);
            float ss = warp_sum(dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3));
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
            b2u[obase + p0] = pack_f16x2(r0.x * sc * b1f[p0*2u], r0.y * sc * b1f[p0*2u + 1u]);
            b2u[obase + p1] = pack_f16x2(r1.x * sc * b1f[p1*2u], r1.y * sc * b1f[p1*2u + 1u]);
            b2u[obase + p2] = pack_f16x2(r2.x * sc * b1f[p2*2u], r2.y * sc * b1f[p2*2u + 1u]);
            b2u[obase + p3] = pack_f16x2(r3.x * sc * b1f[p3*2u], r3.y * sc * b1f[p3*2u + 1u]);
            return;
        }
        float ss = 0.0;
        for (uint i = t; i < n; i += 256u) { float v = b0f[base + i]; ss += v * v; }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b2u[obase + p] = pack_f16x2(b0f[base + i] * sc * b1f[i], b0f[base + i + 1u] * sc * b1f[i + 1u]);
        }
        return;
    }

    // 7: Batched prefill fused `h += sub` + RMSNorm(h, w_norm) -> packed F16 `xn_f16` (1x h read!).
    // Dispatch: (1, N, 1). b0=h, b1=sub, b2=w_norm, b3u=xn_f16. Push: a0=n_embd(2048), f0=eps.
    if (op == FL_OP_RES_ADD_RMSNORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        if (n == 2048u) {
            uint p0 = 0u * 256u + t, p1 = 1u * 256u + t, p2 = 2u * 256u + t, p3 = 3u * 256u + t;
            float2 r0 = float2(b0f[base + p0*2u], b0f[base + p0*2u + 1u]) + float2(b1f[base + p0*2u], b1f[base + p0*2u + 1u]);
            float2 r1 = float2(b0f[base + p1*2u], b0f[base + p1*2u + 1u]) + float2(b1f[base + p1*2u], b1f[base + p1*2u + 1u]);
            float2 r2 = float2(b0f[base + p2*2u], b0f[base + p2*2u + 1u]) + float2(b1f[base + p2*2u], b1f[base + p2*2u + 1u]);
            float2 r3 = float2(b0f[base + p3*2u], b0f[base + p3*2u + 1u]) + float2(b1f[base + p3*2u], b1f[base + p3*2u + 1u]);
            b0f[base + p0*2u] = r0.x; b0f[base + p0*2u + 1u] = r0.y;
            b0f[base + p1*2u] = r1.x; b0f[base + p1*2u + 1u] = r1.y;
            b0f[base + p2*2u] = r2.x; b0f[base + p2*2u + 1u] = r2.y;
            b0f[base + p3*2u] = r3.x; b0f[base + p3*2u + 1u] = r3.y;
            float ss = warp_sum(dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3));
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
            b3u[obase + p0] = pack_f16x2(r0.x * sc * b2f[p0*2u], r0.y * sc * b2f[p0*2u + 1u]);
            b3u[obase + p1] = pack_f16x2(r1.x * sc * b2f[p1*2u], r1.y * sc * b2f[p1*2u + 1u]);
            b3u[obase + p2] = pack_f16x2(r2.x * sc * b2f[p2*2u], r2.y * sc * b2f[p2*2u + 1u]);
            b3u[obase + p3] = pack_f16x2(r3.x * sc * b2f[p3*2u], r3.y * sc * b2f[p3*2u + 1u]);
            return;
        }
        return;
    }

    // 8: Batched prefill SwiGLU -> packed F16 `mid_f16 [N, n_ff/2 u32]`.
    // Dispatch: (ceil((n_ff/2) / 256), N, 1). b0=gate, b1=up, b2u=mid_f16. Push: a0=n_ff.
    if (op == FL_OP_SWIGLU_F16) {
        uint p = wg_id.x * 256u + t;
        uint n2 = pc.a0 >> 1u;
        if (p >= n2) { return; }
        uint tok = wg_id.y;
        uint i = tok * pc.a0 + p * 2u;
        float g0 = b0f[i], g1 = b0f[i + 1u];
        float y0 = (g0 / (1.0 + exp(-g0))) * b1f[i];
        float y1 = (g1 / (1.0 + exp(-g1))) * b1f[i + 1u];
        y0 = clamp(y0, -65504.0, 65504.0);
        y1 = clamp(y1, -65504.0, 65504.0);
        b2u[tok * n2 + p] = pack_f16x2(y0, y1);
        return;
    }

    // 9: Batched prefill gather-sum 6 linear FP16 `exp_down[inv_slots]` + `sh_down` + `h` + optional next layer RMSNorm->xn_f16!
    // Dispatch: (1, N, 1).
    if (op == FL_OP_MOE_SHEXP_COMBINE_NORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint k_exp = pc.a1;
        uint n2 = n >> 1u;
        uint base = tok * n;
        uint ib = tok * k_exp;
        uint s0 = b2u[ib + 0u], s1 = b2u[ib + 1u], s2 = b2u[ib + 2u];
        uint s3 = b2u[ib + 3u], s4 = b2u[ib + 4u], s5 = b2u[ib + 5u];

        // Register-cached for n == 2048 (4 pairs per thread = 1x h read + 1x h write!)
        uint p0 = 0u * 256u + t, p1 = 1u * 256u + t, p2 = 2u * 256u + t, p3 = 3u * 256u + t;
        float2 r0 = float2(b3f[base + p0*2u], b3f[base + p0*2u + 1u]) + float2(b1f[base + p0*2u], b1f[base + p0*2u + 1u])
                + float2(as_type<half2>(b0u[s0*n2 + p0])) + float2(as_type<half2>(b0u[s1*n2 + p0])) + float2(as_type<half2>(b0u[s2*n2 + p0]))
                + float2(as_type<half2>(b0u[s3*n2 + p0])) + float2(as_type<half2>(b0u[s4*n2 + p0])) + float2(as_type<half2>(b0u[s5*n2 + p0]));
        float2 r1 = float2(b3f[base + p1*2u], b3f[base + p1*2u + 1u]) + float2(b1f[base + p1*2u], b1f[base + p1*2u + 1u])
                + float2(as_type<half2>(b0u[s0*n2 + p1])) + float2(as_type<half2>(b0u[s1*n2 + p1])) + float2(as_type<half2>(b0u[s2*n2 + p1]))
                + float2(as_type<half2>(b0u[s3*n2 + p1])) + float2(as_type<half2>(b0u[s4*n2 + p1])) + float2(as_type<half2>(b0u[s5*n2 + p1]));
        float2 r2 = float2(b3f[base + p2*2u], b3f[base + p2*2u + 1u]) + float2(b1f[base + p2*2u], b1f[base + p2*2u + 1u])
                + float2(as_type<half2>(b0u[s0*n2 + p2])) + float2(as_type<half2>(b0u[s1*n2 + p2])) + float2(as_type<half2>(b0u[s2*n2 + p2]))
                + float2(as_type<half2>(b0u[s3*n2 + p2])) + float2(as_type<half2>(b0u[s4*n2 + p2])) + float2(as_type<half2>(b0u[s5*n2 + p2]));
        float2 r3 = float2(b3f[base + p3*2u], b3f[base + p3*2u + 1u]) + float2(b1f[base + p3*2u], b1f[base + p3*2u + 1u])
                + float2(as_type<half2>(b0u[s0*n2 + p3])) + float2(as_type<half2>(b0u[s1*n2 + p3])) + float2(as_type<half2>(b0u[s2*n2 + p3]))
                + float2(as_type<half2>(b0u[s3*n2 + p3])) + float2(as_type<half2>(b0u[s4*n2 + p3])) + float2(as_type<half2>(b0u[s5*n2 + p3]));
        b3f[base + p0*2u] = r0.x; b3f[base + p0*2u + 1u] = r0.y;
        b3f[base + p1*2u] = r1.x; b3f[base + p1*2u + 1u] = r1.y;
        b3f[base + p2*2u] = r2.x; b3f[base + p2*2u + 1u] = r2.y;
        b3f[base + p3*2u] = r3.x; b3f[base + p3*2u + 1u] = r3.y;
        if (pc.a2 == 0u) { return; }
        float ss = warp_sum(dot(r0, r0) + dot(r1, r1) + dot(r2, r2) + dot(r3, r3));
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0 / 2048.0) + pc.f0);
        uint obase = tok * n2;
        b5u[obase + p0] = pack_f16x2(r0.x * sc * b4f[p0*2u], r0.y * sc * b4f[p0*2u + 1u]);
        b5u[obase + p1] = pack_f16x2(r1.x * sc * b4f[p1*2u], r1.y * sc * b4f[p1*2u + 1u]);
        b5u[obase + p2] = pack_f16x2(r2.x * sc * b4f[p2*2u], r2.y * sc * b4f[p2*2u + 1u]);
        b5u[obase + p3] = pack_f16x2(r3.x * sc * b4f[p3*2u], r3.y * sc * b4f[p3*2u + 1u]);
        return;
    }

    // 10: Copy last token's hidden state `pf_h[tok_idx]` -> `h_m1` (b0 -> b1).
    if (op == FL_OP_COPY_LAST) {
        uint i = gid.x;
        if (i < pc.a0) { b1f[i] = b0f[pc.a1 * pc.a0 + i]; }
        return;
    }

    // 11: Multi-row greedy argmax over `logits [W, vocab]` (b0f -> b3u [W]), grid = (1, W, 1), block = 256.
    if (op == FL_OP_ARGMAX_ROWS) {
        uint tid = t;
        uint row = wg_id.y;
        uint vocab = pc.a0;
        uint base = row * vocab;
        float best_v = -3.4e38;
        uint best_i = 0u;
        for (uint i = tid; i < vocab; i += 256u) {
            float v = b0f[base + i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
        sm_rope[tid] = best_v;
        sm_idx[tid] = best_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) {
                float ov = sm_rope[tid + s];
                uint oi = sm_idx[tid + s];
                if (ov > sm_rope[tid] || (ov == sm_rope[tid] && oi < sm_idx[tid])) {
                    sm_rope[tid] = ov;
                    sm_idx[tid] = oi;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) { b3u[row] = sm_idx[0]; }
        return;
    }
}
