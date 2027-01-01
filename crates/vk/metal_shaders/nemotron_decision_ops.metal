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
constant uint ND_OP_Q35_Q_NORM_MROPE_F16  = 5u;
constant uint ND_OP_Q35_KV_NORM_MROPE_F16 = 6u;
constant uint ND_OP_Q35_ATTN_GATE_F16     = 7u;
constant uint ND_OP_GATHER_PAIR_U32       = 8u;
constant uint ND_OP_LORA_ADD              = 9u;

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
    device uint* b0u = reinterpret_cast<device uint*>(b0f);
    device uint* b1u = reinterpret_cast<device uint*>(b1f);
    device uint* b2u = reinterpret_cast<device uint*>(b2f);
    device uint* b3u = reinterpret_cast<device uint*>(b3f);
    device uint* b4u = reinterpret_cast<device uint*>(b4f);
    device uint* b5u = reinterpret_cast<device uint*>(b5f);
    device const uint* b6u = reinterpret_cast<device const uint*>(b6f);

    uint lane = t & 31u;
    uint warp = t >> 5u;
    threadgroup float sm0[8];
    threadgroup float sm_rope[256];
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

    // 5: Qwen3.5 Q/gate split + per-head Q RMSNorm + partial interleaved 3D M-RoPE -> packed F16 Q & gate.
    // Dispatch: (n_head, n_tok, 1). WG=256 (t < hd active, hd <= 256).
    // b0f=q_full [N, n_head, 2*hd], b1f=q_norm [hd], b2u=mrope_pos [N*3], b3u=q_f16, b4u=gate_f16.
    // Push: a0=n_head, a1=hd, a2=n_rot, a3=s0|(s1<<8)|(s2<<16), a4=n_tok, f0=eps, f1=rope_base.
    if (op == ND_OP_Q35_Q_NORM_MROPE_F16) {
        uint h = wg_id.x;
        uint tok = wg_id.y;
        uint n_head = pc.a0;
        uint hd = pc.a1;
        uint n_rot = pc.a2;
        uint hd2 = hd >> 1u;
        uint qg_base = (tok * n_head + h) * (2u * hd);

        float qv = (t < hd) ? b0f[qg_base + t] : 0.0f;
        float ss = warp_sum(qv * qv);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(hd) + pc.f0);
        if (t < hd) { qv = qv * sc * b1f[t]; }
        if (t < n_rot) { sm_rope[t] = qv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t < n_rot) {
            uint half_r = n_rot >> 1u;
            uint pair = (t < half_r) ? t : (t - half_r);
            uint s1_lim = ((pc.a3 >> 8u) & 0xFFu) * 3u;
            uint s2_lim = ((pc.a3 >> 16u) & 0xFFu) * 3u;
            uint r = pair % 3u;
            uint pt = b2u[tok * 3u + 0u];
            uint py = b2u[tok * 3u + 1u];
            uint px = b2u[tok * 3u + 2u];
            uint p = (r == 1u && pair < s1_lim) ? py : ((r == 2u && pair < s2_lim) ? px : pt);
            float freq = pow(pc.f1, -2.0f * float(pair) / float(n_rot));
            float ang = float(p) * freq;
            float c;
            float s = sincos(ang, c);
            float x0 = sm_rope[pair];
            float x1 = sm_rope[pair + half_r];
            qv = (t < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        float qv_hi = simd_shuffle_xor(qv, 1u);
        float gv = (t < hd) ? b0f[qg_base + hd + t] : 0.0f;
        float gv_hi = simd_shuffle_xor(gv, 1u);
        if (t < hd && (t & 1u) == 0u) {
            uint ooff = (tok * n_head + h) * hd2 + (t >> 1u);
            b3u[ooff] = pack_f16x2(qv, qv_hi);
            b4u[ooff] = pack_f16x2(gv, gv_hi);
        }
        return;
    }

    // 6: Qwen3.5 per-head K RMSNorm + partial interleaved 3D M-RoPE + V pack -> packed F16 K & V.
    // Dispatch: (n_kv, n_tok, 1). WG=256 (t < hd active, hd <= 256).
    // b0f=k_in [N, n_kv, hd], b1f=v_in [N, n_kv, hd], b2f=k_norm [hd], b3u=mrope_pos [N*3], b4u=k_f16, b5u=v_f16.
    // Push: a0=n_kv, a1=hd, a2=n_rot, a3=s0|(s1<<8)|(s2<<16), a4=n_tok, f0=eps, f1=rope_base.
    if (op == ND_OP_Q35_KV_NORM_MROPE_F16) {
        uint kh = wg_id.x;
        uint tok = wg_id.y;
        uint n_kv = pc.a0;
        uint hd = pc.a1;
        uint n_rot = pc.a2;
        uint hd2 = hd >> 1u;
        uint base = (tok * n_kv + kh) * hd;

        float kv = (t < hd) ? b0f[base + t] : 0.0f;
        float ss = warp_sum(kv * kv);
        if (lane == 0u) { sm0[warp] = ss; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sc = rsqrt((sm0[0]+sm0[1]+sm0[2]+sm0[3]+sm0[4]+sm0[5]+sm0[6]+sm0[7]) / float(hd) + pc.f0);
        if (t < hd) { kv = kv * sc * b2f[t]; }
        if (t < n_rot) { sm_rope[t] = kv; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (t < n_rot) {
            uint half_r = n_rot >> 1u;
            uint pair = (t < half_r) ? t : (t - half_r);
            uint s1_lim = ((pc.a3 >> 8u) & 0xFFu) * 3u;
            uint s2_lim = ((pc.a3 >> 16u) & 0xFFu) * 3u;
            uint r = pair % 3u;
            uint pt = b3u[tok * 3u + 0u];
            uint py = b3u[tok * 3u + 1u];
            uint px = b3u[tok * 3u + 2u];
            uint p = (r == 1u && pair < s1_lim) ? py : ((r == 2u && pair < s2_lim) ? px : pt);
            float freq = pow(pc.f1, -2.0f * float(pair) / float(n_rot));
            float ang = float(p) * freq;
            float c;
            float s = sincos(ang, c);
            float x0 = sm_rope[pair];
            float x1 = sm_rope[pair + half_r];
            kv = (t < half_r) ? (x0 * c - x1 * s) : (x0 * s + x1 * c);
        }
        float kv_hi = simd_shuffle_xor(kv, 1u);
        float vv = (t < hd) ? b1f[base + t] : 0.0f;
        float vv_hi = simd_shuffle_xor(vv, 1u);
        if (t < hd && (t & 1u) == 0u) {
            uint ooff = (tok * n_kv + kh) * hd2 + (t >> 1u);
            b4u[ooff] = pack_f16x2(kv, kv_hi);
            b5u[ooff] = pack_f16x2(vv, vv_hi);
        }
        return;
    }

    // 7: Output-gated attention (`attn_f16 * sigmoid(gate_f16) -> out_f16`).
    // Dispatch: (ceil(total_pairs / 256), 1, 1). b0u=attn_f16, b1u=gate_f16, b2u=out_f16. Push: a0=total_pairs.
    if (op == ND_OP_Q35_ATTN_GATE_F16) {
        uint p = wg_id.x * 256u + t;
        if (p >= pc.a0) { return; }
        float2 a = float2(as_type<half2>(b0u[p]));
        float2 g = float2(as_type<half2>(b1u[p]));
        float2 y = a / (1.0f + exp(-g));
        b2u[p] = pack_f16x2(y.x, y.y);
        return;
    }

    // 8: Gather `n_readouts` rows of two buffers at `b4u[r]` into contiguous rows `0..n_readouts`.
    // Dispatch: (ceil(max(a0, a1) / 256), n_readouts, 1).
    // b0u=src0, b1u=dst0, b2u=src1, b3u=dst1, b4u=readout_pos. Push: a0=stride0_u32, a1=stride1_u32.
    if (op == ND_OP_GATHER_PAIR_U32) {
        uint r = wg_id.y;
        uint tok = b4u[r];
        uint i = wg_id.x * 256u + t;
        if (i < pc.a0) { b1u[r * pc.a0 + i] = b0u[tok * pc.a0 + i]; }
        if (i < pc.a1) { b3u[r * pc.a1 + i] = b2u[tok * pc.a1 + i]; }
        return;
    }

    // 9: Scaled LoRA residual add (`out[tok, col_off..col_off+cols] += scale * delta[tok, 0..cols]`).
    // Dispatch: (ceil(a0 / 256), n_tok, 1). b0=out (rw, f32 if a3==0 else packed f16 pairs), b1=delta (ro, f32).
    // Push: a0=delta_cols (or pairs if a3==1), a1=out_stride (or pairs), a2=col_off (or pairs), a3=is_f16, f0=scale.
    if (op == ND_OP_LORA_ADD) {
        uint c = wg_id.x * 256u + t;
        if (c >= pc.a0) { return; }
        uint tok = wg_id.y;
        uint oidx = tok * pc.a1 + pc.a2 + c;
        if (pc.a3 == 0u) {
            b0f[oidx] += pc.f0 * b1f[tok * pc.a0 + c];
        } else {
            uint didx = (tok * pc.a0 + c) * 2u;
            float2 y = float2(as_type<half2>(b0u[oidx]));
            y.x += pc.f0 * b1f[didx];
            y.y += pc.f0 * b1f[didx + 1u];
            b0u[oidx] = pack_f16x2(y.x, y.y);
        }
        return;
    }
}
