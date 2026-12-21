// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon Metal fused ops for Nemotron 3.5 Decision 8B (`mistral3` bidirectional).
// SPEC_0 (id=0): SPEC_OP (dead-code-eliminates all unused ops per pipeline)
#include <metal_stdlib>
using namespace metal;

#ifndef SPEC_0
#define SPEC_0 255u
#endif
constexpr constant uint SPEC_OP = SPEC_0;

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

constant uint ND_OP_RMSNORM_F16         = 0u;
constant uint ND_OP_RES_ADD_RMSNORM_F16 = 1u;
constant uint ND_OP_ROPE_QK_F16         = 2u;
constant uint ND_OP_SWIGLU_F16          = 3u;
constant uint ND_OP_GATHER_NORM_F16     = 4u;

inline float warp_sum(float v) {
    v += simd_shuffle_xor(v, 16u);
    v += simd_shuffle_xor(v, 8u);
    v += simd_shuffle_xor(v, 4u);
    v += simd_shuffle_xor(v, 2u);
    v += simd_shuffle_xor(v, 1u);
    return v;
}

inline uint pack_f16x2(float a, float b) {
    return as_type<uint>(half2(a, b));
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
    uint t [[thread_index_in_threadgroup]]
) {
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device const uint* b6u = reinterpret_cast<device const uint*>(b6f);

    uint lane = t & 31u;
    uint warp = t >> 5u;
    threadgroup float sm0[8];
    uint op = (SPEC_OP < 255u) ? SPEC_OP : pc.op;

    // 0: RMSNorm(h, w) -> packed F16 `xn_f16 [N, d/2 u32]` (register-cached at d == 4096).
    // Dispatch: (1, N, 1). b0=h, b1=w, b2u=xn_f16. Push: a0=d, f0=eps.
    if (op == ND_OP_RMSNORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        if (n == 4096u) {
            float2 r[8];
            float ss_loc = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint p = k * 256u + t;
                r[k] = float2(b0f[base + p * 2u], b0f[base + p * 2u + 1u]);
                ss_loc += dot(r[k], r[k]);
            }
            float ss = warp_sum(ss_loc);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0f / 4096.0f) + pc.f0);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint p = k * 256u + t;
                b2u[obase + p] = pack_f16x2(r[k].x * sc * b1f[p * 2u], r[k].y * sc * b1f[p * 2u + 1u]);
            }
            return;
        }
        float ss = 0.0f;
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

    // 1: Fused `h += sub` + RMSNorm(h, w_norm) -> packed F16 `xn_f16` (register-cached at d == 4096).
    // Dispatch: (1, N, 1). b0=h, b1=sub, b2=w_norm, b3u=xn_f16. Push: a0=d, f0=eps.
    if (op == ND_OP_RES_ADD_RMSNORM_F16) {
        uint tok = wg_id.y;
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        uint obase = tok * n2;
        if (n == 4096u) {
            float2 r[8];
            float ss_loc = 0.0f;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint p = k * 256u + t;
                float2 v = float2(b0f[base + p * 2u] + b1f[base + p * 2u],
                                  b0f[base + p * 2u + 1u] + b1f[base + p * 2u + 1u]);
                b0f[base + p * 2u]      = v.x;
                b0f[base + p * 2u + 1u] = v.y;
                r[k] = v;
                ss_loc += dot(v, v);
            }
            float ss = warp_sum(ss_loc);
            if (lane == 0u) { sm0[warp] = ss; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) * (1.0f / 4096.0f) + pc.f0);
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                uint p = k * 256u + t;
                b3u[obase + p] = pack_f16x2(r[k].x * sc * b2f[p * 2u], r[k].y * sc * b2f[p * 2u + 1u]);
            }
            return;
        }
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) {
            float v = b0f[base + i] + b1f[base + i];
            b0f[base + i] = v;
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            b3u[obase + p] = pack_f16x2(b0f[base + i] * sc * b2f[i], b0f[base + i + 1u] * sc * b2f[i + 1u]);
        }
        return;
    }

    // 2: Normal (adjacent-pair) YaRN RoPE + Llama-4 Q-scaling + pack Q/K/V to F16!
    // Dispatch: (n_head + 2 * n_kv, N, 1). WG=256 (t < hd/2 active).
    // b0=q_f32, b1=k_f32, b2=v_f32, b3u=q_f16, b4u=k_f16, b5u=v_f16, b6u=pos_ids, b7f=inv_freq.
    // Push: a0=n_head, a1=n_kv, a2=hd, a3=rope_half, a4=orig_ctx, f0=attn_temp_scale, f1=attn_factor.
    if (op == ND_OP_ROPE_QK_F16) {
        uint head_idx = wg_id.x;
        uint tok = wg_id.y;
        uint n_head = pc.a0;
        uint n_kv = pc.a1;
        uint hd = pc.a2;
        uint hd2 = hd >> 1u;
        if (t >= hd2) { return; }

        uint pos = b6u[tok];
        if (head_idx < n_head) {
            uint off = (tok * n_head + head_idx) * hd + t * 2u;
            uint ooff = (tok * n_head + head_idx) * hd2 + t;
            float x0 = b0f[off];
            float x1 = b0f[off + 1u];
            float qs = (pc.f0 != 0.0f && pc.a4 > 0u)
                ? (1.0f + pc.f0 * log(1.0f + float(pos / pc.a4)))
                : 1.0f;
            if (t < pc.a3) {
                float ang = float(pos) * b7f[t];
                float c = cos(ang) * pc.f1 * qs;
                float s = sin(ang) * pc.f1 * qs;
                b3u[ooff] = pack_f16x2(x0 * c - x1 * s, x0 * s + x1 * c);
            } else {
                b3u[ooff] = pack_f16x2(x0 * qs, x1 * qs);
            }
        } else if (head_idx < n_head + n_kv) {
            uint kvh = head_idx - n_head;
            uint off = (tok * n_kv + kvh) * hd + t * 2u;
            uint ooff = (tok * n_kv + kvh) * hd2 + t;
            float x0 = b1f[off];
            float x1 = b1f[off + 1u];
            if (t < pc.a3) {
                float ang = float(pos) * b7f[t];
                float c = cos(ang) * pc.f1;
                float s = sin(ang) * pc.f1;
                b4u[ooff] = pack_f16x2(x0 * c - x1 * s, x0 * s + x1 * c);
            } else {
                b4u[ooff] = pack_f16x2(x0, x1);
            }
        } else {
            uint kvh = head_idx - n_head - n_kv;
            uint off = (tok * n_kv + kvh) * hd + t * 2u;
            uint ooff = (tok * n_kv + kvh) * hd2 + t;
            b5u[ooff] = pack_f16x2(b2f[off], b2f[off + 1u]);
        }
        return;
    }

    // 3: SwiGLU (`silu(gate) * up -> packed F16`).
    // Dispatch: (ceil((n_ff/2) / 256), N, 1). b0=gate, b1=up, b2u=out_f16. Push: a0=n_ff.
    if (op == ND_OP_SWIGLU_F16) {
        uint tok = wg_id.y;
        uint n_ff = pc.a0;
        uint n2 = n_ff >> 1u;
        uint p = wg_id.x * 256u + t;
        if (p >= n2) { return; }
        uint off = tok * n_ff + p * 2u;
        float g0 = b0f[off],      u0 = b1f[off];
        float g1 = b0f[off + 1u], u1 = b1f[off + 1u];
        float y0 = (g0 / (1.0f + exp(-g0))) * u0;
        float y1 = (g1 / (1.0f + exp(-g1))) * u1;
        b2u[tok * n2 + p] = pack_f16x2(y0, y1);
        return;
    }

    // 4: Gather `readout_pos[r]` + RMSNorm -> `out_f16 [Q, d/2 u32]` and `out_f32 [Q, d]`.
    // Dispatch: (1, Q, 1). b0=h, b1=w_norm, b2u=readout_pos, b3u=out_f16, b4f=out_f32. Push: a0=d, f0=eps.
    if (op == ND_OP_GATHER_NORM_F16) {
        uint r = wg_id.y;
        uint tok = b2u[r];
        uint n = pc.a0;
        uint base = tok * n;
        uint n2 = n >> 1u;
        float ss = 0.0f;
        for (uint i = t; i < n; i += 256u) { float v = b0f[base + i]; ss += v * v; }
        ss = warp_sum(ss);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(n) + pc.f0);
        for (uint p = t; p < n2; p += 256u) {
            uint i = p * 2u;
            float y0 = b0f[base + i]      * sc * b1f[i];
            float y1 = b0f[base + i + 1u] * sc * b1f[i + 1u];
            b3u[r * n2 + p] = pack_f16x2(y0, y1);
            b4f[r * n + i]      = y0;
            b4f[r * n + i + 1u] = y1;
        }
        return;
    }
}
