// LMTL_SLOTS: 0, 1, 2, 3, 4, 5, 6, 7
// LMTL_PUSH: 30
// Native Apple Silicon MSL kernel for Qwen3.5 elementwise, norm, RoPE, conv1d, argmax & fused Q8 quantize (`elementwise.metal`)
// - Replaces 8-barrier shared-memory reduction trees with 1-barrier `simd_sum` / `simd_max` / `simd_min`
// - Fuses Q8 quantization directly in registers via `simd_max(fabs(y))` + `simd_shuffle_xor` (zero 128B-strided DRAM re-reads!)
// - Vectorizes 248K-vocab `ARGMAX` with `simd_max` / `simd_min`
#include <metal_stdlib>
using namespace metal;

constexpr constant uint RMS_NORM         = 0u;
constexpr constant uint SILU             = 1u;
constexpr constant uint SILU_MUL         = 2u;
constexpr constant uint ADD              = 3u;
constexpr constant uint SIGMUL           = 4u;
constexpr constant uint ALPHA_BETA       = 5u;
constexpr constant uint GATED_NORM       = 6u;
constexpr constant uint L2_GROUP         = 7u;
constexpr constant uint ROPE             = 8u;
constexpr constant uint ARGMAX           = 9u;
constexpr constant uint CONV             = 10u;
constexpr constant uint HEAD_NORM        = 11u;
constexpr constant uint UNSPLIT          = 12u;
constexpr constant uint RMS_NORM_OUT     = 13u;
constexpr constant uint QUANT            = 14u;
constexpr constant uint RMS_NORM_QUANT   = 19u;
constexpr constant uint GATED_NORM_QUANT = 20u;
constexpr constant uint SILU_MUL_QUANT     = 21u;
constexpr constant uint SIGMUL_QUANT       = 22u;
constexpr constant uint ADD_RMS_NORM_QUANT = 23u;
constexpr constant uint GEMV_Q8_ROW        = 24u;
constexpr constant uint PF_RMS_NORM_F16    = 25u;
constexpr constant uint PF_GDN_AB_CONV     = 26u;
constexpr constant uint PF_GDN_GATE_F16    = 27u;
constexpr constant uint PF_SWIGLU_F16      = 28u;
constexpr constant uint PF_ATTN_PREP_KV    = 29u;
constexpr constant uint PF_BATCH_ARGMAX    = 30u;
constexpr constant uint M1_ATTN_PREP_KV    = 31u;
constexpr constant uint CONV_AB            = 32u;
constexpr constant uint PF_PACK_TAP_F16    = 33u;

struct Pc {
    uint  op;
    uint  n;
    float p0;
    float p1;
    uint  a0;
    uint  a1;
    uint  a2;
};

inline float silu_f(float x)     { return x / (1.0f + exp(-x)); }
inline float sigmoid_f(float x)  { return 1.0f / (1.0f + exp(-x)); }
inline float softplus_f(float x) { return (x > 20.0f) ? x : log(1.0f + exp(x)); }

inline void warp_quant_store_f(
    float y,
    uint lane,
    uint grp_idx,
    device float* dst_q8_as_f,
    device float* dst_sa
) {
    float amax = simd_max(fabs(y));
    float d    = amax * (1.0f / 127.0f);
    float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q0 = clamp(int(rint(y * inv)), -127, 127);
    int q1 = simd_shuffle_xor(q0, 1u);
    int q2 = simd_shuffle_xor(q0, 2u);
    int q3 = simd_shuffle_xor(q1, 2u);
    if ((lane & 3u) == 0u) {
        uint pk = (uint(q0) & 0xFFu)
                | ((uint(q1) & 0xFFu) << 8u)
                | ((uint(q2) & 0xFFu) << 16u)
                | ((uint(q3) & 0xFFu) << 24u);
        dst_q8_as_f[grp_idx * 8u + (lane >> 2u)] = as_type<float>(pk);
    }
    if (lane == 0u) {
        dst_sa[grp_idx] = d;
    }
}

kernel void main0(
    device float*       A       [[buffer(0)]],
    device float*       B       [[buffer(1)]],
    device float*       W       [[buffer(2)]],
    device float*       V       [[buffer(3)]],
    device float*       O       [[buffer(4)]],
    device const float* Y_add   [[buffer(5)]],
    device const uint*  pos_buf [[buffer(6)]],
    device float*       Ext7    [[buffer(7)]],
    constant Pc&        pc      [[buffer(30)]],
    uint3         wg_id [[threadgroup_position_in_grid]],
    uint3         gid   [[thread_position_in_grid]],
    uint          t     [[thread_index_in_threadgroup]],
    uint          lane  [[thread_index_in_simdgroup]],
    uint          warp  [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm[24];
    threadgroup uint  smi[16];

    uint g  = wg_id.x;
    uint gt = gid.x;

    switch (pc.op) {
        case SILU: {
            if (gt < pc.n) A[gt] = silu_f(A[gt]);
            return;
        }
        case SILU_MUL: {
            if (gt < pc.n) A[gt] = silu_f(A[gt]) * B[gt];
            return;
        }
        case ADD: {
            if (gt < pc.n) A[gt] += B[gt];
            return;
        }
        case SIGMUL: {
            if (gt < pc.n) A[gt] = A[gt] * sigmoid_f(B[pc.a2 + gt]);
            return;
        }
        case ALPHA_BETA: {
            if (gt < pc.a0) {
                O[pc.a1 + gt]         = softplus_f(A[gt] + W[gt]) * V[gt];
                O[pc.a1 + pc.a0 + gt] = sigmoid_f(B[gt]);
            }
            return;
        }
        case UNSPLIT: {
            if (gt < pc.n) {
                uint hd = pc.a1;
                uint h  = gt / hd;
                uint c  = gt - h * hd;
                O[gt]        = A[h * 2u * hd + c];
                O[pc.n + gt] = A[h * 2u * hd + hd + c];
            }
            return;
        }
        case CONV: {
            uint cd = pc.n;
            uint dc = pc.a0;
            uint sb = pc.a2;
            uint c  = gt;
            if (c < cd) {
                float t0 = B[sb + c];
                float t1 = B[sb + cd + c];
                float t2 = B[sb + 2u * cd + c];
                float x  = A[c];
                B[sb + c]           = t1;
                B[sb + cd + c]      = t2;
                B[sb + 2u * cd + c] = x;
                if ((pc.a1 & 1u) != 0u) {
                    V[sb + c]           = t1;
                    V[sb + cd + c]      = t2;
                    V[sb + 2u * cd + c] = x;
                }
                float acc = fma(W[c * dc + 3u], x, fma(W[c * dc + 2u], t2, fma(W[c * dc + 1u], t1, W[c * dc + 0u] * t0)));
                O[(pc.a1 >> 1u) + c] = silu_f(acc);
            }
            return;
        }
        case ROPE: {
            uint rd = pc.a1;
            uint hf = rd >> 1u;
            if (t < hf) {
                float pos_eff = (pc.p1 < 0.0f) ? (float(pos_buf[0]) + (-pc.p1 - 1.0f)) : pc.p1;
                if ((pc.a2 & 0x80000000u) != 0u) {
                    uint r = t % 3u;
                    if (r == 1u && t < 33u)      pos_eff = float((pc.a2 >> 15u) & 0x7FFFu);
                    else if (r == 2u && t < 30u) pos_eff = float(pc.a2 & 0x7FFFu);
                }
                float theta = pos_eff * pow(pc.p0, -2.0f * float(t) / float(rd));
                float c;
                float s = sincos(theta, c);
                uint j  = g * pc.n + t;
                uint j2 = j + hf;
                float x0 = A[j], x1 = A[j2];
                A[j]  = x0 * c - x1 * s;
                A[j2] = x0 * s + x1 * c;
            }
            return;
        }
        case RMS_NORM: {
            float acc = 0.0f;
            for (uint i = t; i < pc.n; i += 256u) { float v = A[i]; acc = fma(v, v, acc); }
            acc = simd_sum(acc);
            if (lane == 0u) sm[warp] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            float scale = rsqrt(tot / float(pc.n) + pc.p0);
            for (uint i = t; i < pc.n; i += 256u) A[i] = A[i] * scale * W[i];
            return;
        }
        case RMS_NORM_OUT: {
            float acc = 0.0f;
            for (uint i = t; i < pc.n; i += 256u) { float v = A[i]; acc = fma(v, v, acc); }
            acc = simd_sum(acc);
            if (lane == 0u) sm[warp] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            float scale = rsqrt(tot / float(pc.n) + pc.p0);
            for (uint i = t; i < pc.n; i += 256u) O[i] = A[i] * scale * W[i];
            return;
        }
        case RMS_NORM_QUANT: {
            float acc = 0.0f;
            for (uint i = t; i < pc.n; i += 256u) { float v = A[pc.a2 + i]; acc = fma(v, v, acc); }
            acc = simd_sum(acc);
            if (lane == 0u) sm[warp] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            float scale = rsqrt(tot / float(pc.n) + pc.p0);
            uint n_grp  = pc.n >> 5u;
            uint d_grp0 = (pc.a0 + pc.a1) >> 5u;
            for (uint grp = warp; grp < n_grp; grp += 8u) {
                uint i = grp * 32u + lane;
                float y = A[pc.a2 + i] * scale * W[i];
                O[pc.a1 + i] = y;
                warp_quant_store_f(y, lane, d_grp0 + grp, B, V);
            }
            return;
        }
        case ADD_RMS_NORM_QUANT: {
            float acc = 0.0f;
            for (uint i = t; i < pc.n; i += 256u) {
                float v = A[pc.a2 + i] + Y_add[pc.a2 + i];
                A[pc.a2 + i] = v;
                acc = fma(v, v, acc);
            }
            acc = simd_sum(acc);
            if (lane == 0u) sm[warp] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            float scale = rsqrt(tot / float(pc.n) + pc.p0);
            uint n_grp  = pc.n >> 5u;
            uint d_grp0 = (pc.a0 + pc.a1) >> 5u;
            for (uint grp = warp; grp < n_grp; grp += 8u) {
                uint i = grp * 32u + lane;
                float y = A[pc.a2 + i] * scale * W[i];
                O[pc.a1 + i] = y;
                warp_quant_store_f(y, lane, d_grp0 + grp, B, V);
            }
            return;
        }
        case HEAD_NORM: {
            uint hd = pc.a1;
            float v = (t < hd) ? A[pc.n + g * hd + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            if (t < hd) {
                float scale = rsqrt(tot / float(hd) + pc.p0);
                A[pc.n + g * hd + t] = v * scale * W[t];
            }
            return;
        }
        case L2_GROUP: {
            uint hd = pc.a1;
            float v = (t < hd) ? A[pc.a2 + g * hd + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            if (t < hd) {
                A[pc.a2 + g * hd + t] = v / max(sqrt(tot), pc.p0);
            }
            return;
        }
        case GATED_NORM: {
            uint hd = pc.a1;
            float v = (t < hd) ? A[g * hd + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            if (t < hd) {
                float scale = rsqrt(tot / float(hd) + pc.p0);
                A[g * hd + t] = v * scale * W[t] * silu_f(B[g * hd + t]);
            }
            return;
        }
        case GATED_NORM_QUANT: {
            uint hd = pc.a1;
            float v = (t < hd) ? A[pc.n + g * hd + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            if (t < hd) {
                float scale = rsqrt(tot / float(hd) + pc.p0);
                float y = v * scale * W[t] * silu_f(B[g * hd + t]);
                A[pc.n + g * hd + t] = y;
                uint grp_idx = ((pc.a2 + g * hd) >> 5u) + warp;
                warp_quant_store_f(y, lane, grp_idx, O, V);
            }
            return;
        }
        case SILU_MUL_QUANT: {
            float y = (gt < pc.n) ? (silu_f(A[gt]) * B[gt]) : 0.0f;
            if (gt < pc.n) A[gt] = y;
            if ((g * 256u + warp * 32u + 32u) <= pc.n) {
                uint grp_idx = (pc.a0 >> 5u) + g * 8u + warp;
                warp_quant_store_f(y, lane, grp_idx, O, V);
            }
            return;
        }
        case SIGMUL_QUANT: {
            float y = (gt < pc.n) ? (A[gt] * sigmoid_f(B[pc.a2 + gt])) : 0.0f;
            if (gt < pc.n) A[gt] = y;
            if ((g * 256u + warp * 32u + 32u) <= pc.n) {
                uint grp_idx = (pc.a0 >> 5u) + g * 8u + warp;
                warp_quant_store_f(y, lane, grp_idx, O, V);
            }
            return;
        }
        case QUANT: {
            // Note: callers dispatch QUANT with `groups = (n / 32).div_ceil(256)` (1 thread = 1 32-group)!
            uint g32 = gt;
            uint off = g32 * 32u;
            if (off + 32u <= pc.n) {
                float amax = 0.0f;
                for (uint i = 0u; i < 32u; ++i) amax = max(amax, fabs(A[off + i]));
                float d   = amax * (1.0f / 127.0f);
                float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                for (uint j = 0u; j < 8u; ++j) {
                    uint pk = 0u;
                    for (uint i = 0u; i < 4u; ++i) {
                        int q = clamp(int(rint(A[off + 4u * j + i] * inv)), -127, 127);
                        pk |= (uint(q) & 0xFFu) << (8u * i);
                    }
                    O[g32 * 8u + j] = as_type<float>(pk);
                }
                V[g32] = d;
            }
            return;
        }
        case ARGMAX: {
            float best = -3.4e38f;
            uint  bi   = 0xFFFFFFFFu;
            uint  n4   = pc.n >> 2u;
            device const float4* A4 = reinterpret_cast<device const float4*>(A);
            for (uint i4 = t; i4 < n4; i4 += 256u) {
                float4 v4 = A4[i4];
                uint b0 = i4 * 4u;
                if (v4.x > best) { best = v4.x; bi = b0 + 0u; }
                if (v4.y > best) { best = v4.y; bi = b0 + 1u; }
                if (v4.z > best) { best = v4.z; bi = b0 + 2u; }
                if (v4.w > best) { best = v4.w; bi = b0 + 3u; }
            }
            for (uint i = (n4 * 4u) + t; i < pc.n; i += 256u) {
                float v = A[i];
                if (v > best) { best = v; bi = i; }
            }
            float wmax = simd_max(best);
            uint  widx = simd_min((best == wmax) ? bi : 0xFFFFFFFFu);
            if (lane == 0u) {
                sm[warp]  = wmax;
                smi[warp] = widx;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (warp == 0u) {
                float v = (lane < 8u) ? sm[lane]  : -3.4e38f;
                uint  k = (lane < 8u) ? smi[lane] : 0xFFFFFFFFu;
                float gmax = simd_max(v);
                uint  gidx = simd_min((v == gmax) ? k : 0xFFFFFFFFu);
                if (lane == 0u) O[0] = float(gidx);
            }
            return;
        }
        case GEMV_Q8_ROW: {
            // 1 WG = 1 output row (`g`), `pc.n` = `n_blocks` (`k / 32`).
            // A = codes (`char4[row * n_blocks * 8]`), B = params (`half[row * n_blocks]`), W = x (`float4[n_blocks * 8]`), O = out (`float[n_rows]`)
            uint n_blk = pc.n;
            uint n_w4  = n_blk * 8u;
            device const char4*  q_row = reinterpret_cast<device const char4*>(A) + g * n_w4;
            device const half*   d_row = reinterpret_cast<device const half*>(B)  + g * n_blk;
            device const float4* x4    = reinterpret_cast<device const float4*>(W);
            float acc = 0.0f;
            for (uint i4 = t; i4 < n_w4; i4 += 256u) {
                float d = float(d_row[i4 >> 3u]);
                acc = fma(d, dot(float4(q_row[i4]), x4[i4]), acc);
            }
            float wsum = simd_sum(acc);
            if (lane == 0u) sm[warp] = wsum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 0u) {
                O[g] = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            }
            return;
        }
        case PF_RMS_NORM_F16: {
            bool y_f16 = (pc.a1 != 0u);
            device const half* Y_h = reinterpret_cast<device const half*>(Y_add);
            if (pc.a0 == 2u) {
                uint base = pc.a2 * pc.n;
                for (uint i = t; i < pc.n; i += 256u) {
                    float yv = y_f16 ? float(Y_h[base + i]) : Y_add[base + i];
                    O[i] = A[base + i] + yv;
                }
                return;
            }
            // 1 WG = 1 token (`g = tok in 0..N`), `pc.n = E`, `pc.a0 = fuse_add`, `pc.a1 = y_f16`, `O = half[N * E]`
            uint base = g * pc.n;
            float acc = 0.0f;
            if (pc.a0 != 0u) {
                for (uint i = t; i < pc.n; i += 256u) {
                    float yv = y_f16 ? float(Y_h[base + i]) : Y_add[base + i];
                    float v = A[base + i] + yv;
                    A[base + i] = v;
                    acc = fma(v, v, acc);
                }
            } else {
                for (uint i = t; i < pc.n; i += 256u) {
                    float v = A[base + i];
                    acc = fma(v, v, acc);
                }
            }
            acc = simd_sum(acc);
            if (lane == 0u) sm[warp] = acc;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            float scale = rsqrt(tot / float(pc.n) + pc.p0);
            device half* O_h = reinterpret_cast<device half*>(O);
            for (uint i = t; i < pc.n; i += 256u) {
                O_h[base + i] = half(A[base + i] * scale * W[i]);
            }
            return;
        }
        case PF_GDN_AB_CONV: {
            if (pc.a1 == 0u) {
                // Batched ALPHA_BETA: `pc.n = n_tok`, `pc.a0 = hv`
                // `gt` in `0 .. n_tok * hv`: `A = alpha [N][hv]`, `B = beta [N][hv]`, `W = dt_bias [hv]`, `V = ssm_a [hv]`, `O = gb [N][2*hv]`
                uint hv = pc.a0;
                if (gt < pc.n * hv) {
                    uint tok = gt / hv;
                    uint h   = gt - tok * hv;
                    O[tok * 2u * hv + h]      = softplus_f(A[gt] + W[h]) * V[h];
                    O[tok * 2u * hv + hv + h] = sigmoid_f(B[gt]);
                }
            } else {
                // Batched CONV + SiLU -> `half` (`QKV_F16 = 1` for `qwen4_gdn_chunk` / `deltarule`!):
                // `pc.n = cd`, `pc.a0 = n_tok | (l_main << 16) | (parent_b << 24)`, `pc.a2 = blk * 3 * cd`
                uint cd       = pc.n;
                uint n_tok    = pc.a0 & 0xFFFFu;
                uint l_main   = (pc.a0 >> 16u) & 0xFFu;
                uint parent_b = pc.a0 >> 24u;
                if (l_main == 0u) l_main = n_tok;
                uint c = gt;
                if (c < cd) {
                    uint sb = pc.a2;
                    float t0 = B[sb + c];
                    float t1 = B[sb + cd + c];
                    float t2 = B[sb + 2u * cd + c];
                    float b0 = t0, b1 = t1, b2 = t2;
                    float w0 = W[c * 4u + 0u], w1 = W[c * 4u + 1u], w2 = W[c * 4u + 2u], w3 = W[c * 4u + 3u];
                    device half* O_h = reinterpret_cast<device half*>(O);
                    device const half* A_h = reinterpret_cast<device const half*>(A);
                    bool qkv_f16    = (pc.a1 >= 2u);
                    bool state_only = (pc.a1 == 3u);
                    bool ro_seg     = (pc.a1 == 4u);
                    if (ro_seg) {
                        device const uint* fr = reinterpret_cast<device const uint*>(V);
                        float p0 = t0, p1 = t1, p2 = t2;
                        for (uint tok = 0u; tok < n_tok; ++tok) {
                            if (fr[8u + tok] != 0u) {
                                t0 = p0; t1 = p1; t2 = p2;
                            }
                            float x = float(A_h[tok * cd + c]);
                            float acc = fma(w3, x, fma(w2, t2, fma(w1, t1, w0 * t0)));
                            O_h[tok * cd + c] = half(silu_f(acc));
                            t0 = t1; t1 = t2; t2 = x;
                        }
                        return;
                    }
                    for (uint tok = 0u; tok < l_main; ++tok) {
                        float x = qkv_f16 ? float(A_h[tok * cd + c]) : A[tok * cd + c];
                        if (!state_only) {
                            float acc = fma(w3, x, fma(w2, t2, fma(w1, t1, w0 * t0)));
                            O_h[tok * cd + c] = half(silu_f(acc));
                        }
                        t0 = t1; t1 = t2; t2 = x;
                        if (tok == parent_b) { b0 = t0; b1 = t1; b2 = t2; }
                    }
                    B[sb + c]           = t0;
                    B[sb + cd + c]      = t1;
                    B[sb + 2u * cd + c] = t2;
                    if (!state_only) {
                        for (uint tok = l_main; tok < n_tok; ++tok) {
                            float x = qkv_f16 ? float(A_h[tok * cd + c]) : A[tok * cd + c];
                            float acc = fma(w3, x, fma(w2, b2, fma(w1, b1, w0 * b0)));
                            O_h[tok * cd + c] = half(silu_f(acc));
                            b0 = b1; b1 = b2; b2 = x;
                        }
                    }
                }
            }
            return;
        }
        case PF_GDN_GATE_F16: {
            // 1 WG = 1 `(tok, head)` (`g in 0 .. n_tok * hv`), `pc.a1 = hd (128)`, `A = gdn_out [N][inner] f32`, `B = z [N][inner] half (if pc.a0 != 0) or f32`, `W = ssm_norm_w [hd]`, `O = out_f16 [N][inner] half`
            uint hd = pc.a1;
            uint base = g * hd;
            float v = (t < hd) ? A[base + t] : 0.0f;
            float ss = simd_sum(v * v);
            if (lane == 0u) sm[warp] = ss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
            if (t < hd) {
                float scale = rsqrt(tot / float(hd) + pc.p0);
                float zv = (pc.a0 != 0u) ? float(reinterpret_cast<device const half*>(B)[base + t]) : B[base + t];
                device half* O_h = reinterpret_cast<device half*>(O);
                O_h[base + t] = half(v * scale * W[t] * silu_f(zv));
            }
            return;
        }
        case PF_SWIGLU_F16: {
            // `pc.n = n_tok * ffn`, `pc.a0 = in_f16`, `pc.a1 = fused_ffn_stride (0 if split A/B, else ffn)`, `O = ffn_f16 [N][ffn] half`
            if (gt < pc.n) {
                device half* O_h = reinterpret_cast<device half*>(O);
                if (pc.a1 != 0u) {
                    uint ffn = pc.a1;
                    uint tok = gt / ffn;
                    uint col = gt - tok * ffn;
                    device const half* GU = reinterpret_cast<device const half*>(A) + tok * (2u * ffn);
                    float gv = float(GU[col]);
                    float uv = float(GU[ffn + col]);
                    O_h[gt] = half(silu_f(gv) * uv);
                } else if (pc.a0 != 0u) {
                    float gv = float(reinterpret_cast<device const half*>(A)[gt]);
                    float uv = float(reinterpret_cast<device const half*>(B)[gt]);
                    O_h[gt] = half(silu_f(gv) * uv);
                } else {
                    O_h[gt] = half(silu_f(A[gt]) * B[gt]);
                }
            }
            return;
        }
        case PF_ATTN_PREP_KV: {
            // Fused UNSPLIT + Q_NORM + K_NORM + partial ROPE + KV_CACHE_APPEND across all `N` tokens!
            // 1 WG = 1 `(tok, head_or_kvh)` (`g in 0 .. n_tok * (nh + nkv)`):
            // `pc.n = hd (256)`, `pc.a0 = nh | (nkv << 16)`, `pc.a1 = rd (64)`, `pc.a2 = pos0`
            // `pc.p0 = eps`, `pc.p1 = rope_base`
            // `A = q_full [N][2*nh*hd] f32` (in) / `qg [N][2*nh*hd] f32` (out in-place? No: `A = q_full`, `Y_add = v [N][nkv*hd]`? Wait: unsplit writes into `O` = `qg [N][2*nh*hd]`? Let's bind:
            //  `A = q_full` (read) AND `qg` (`O` f32 write for Q/gate!), `B = k [N][nkv*hd] f32` (in-place norm+RoPE, wait we also need `kv_k` and `kv_v`!)
            // Cleanest 2-mode split (`(pc.a2 & 0x80000000u) == 0u` = Q prep, `!= 0u` = K norm+RoPE+KV append):
            uint seg_off  = pc.a0 >> 16u;
            uint nh_kvh   = pc.a0 & 0xFFFFu;
            uint hd       = pc.n;
            uint rd       = pc.a1 & 0xFFFFu;
            uint l_main   = (pc.a1 >> 16u) & 0xFFu;
            uint parent_b = pc.a1 >> 24u;
            uint hf       = rd >> 1u;
            bool is_k     = (pc.a2 & 0x80000000u) != 0u;
            bool no_gate  = (pc.a2 & 0x40000000u) != 0u;
            // Hy-MT3: bits 29/28 select a relocated prompt / independent decode rows.
            // Each decode pair is (physical slot base, logical position).
            bool batch = (pc.a2 & 0x10000000u) != 0u;
            uint pos0 = pc.a2 & 0x0FFFFFFFu;
            uint slot = 0u;
            if (batch) {
                uint row = g / nh_kvh;
                slot = pos_buf[8u + 2u * row];
                pos0 = pos_buf[9u + 2u * row];
            } else if ((pc.a2 & 0x20000000u) != 0u) {
                slot = pos_buf[8u + seg_off];
            }
            if (!is_k) {
                uint nh        = nh_kvh;
                uint tok_local = g / nh;
                uint h         = g - tok_local * nh;
                uint tok       = seg_off + tok_local;
                uint rope_pos  = (l_main > 0u && tok >= l_main) ? (pos0 + parent_b + 1u + (tok - l_main)) : (pos0 + tok_local);
                if (batch) rope_pos = pos0;
                uint src       = no_gate ? ((tok * nh + h) * hd) : ((tok * nh + h) * (2u * hd));
                uint q_dst     = no_gate ? src : ((tok * 2u * nh + h) * hd);
                float v       = (t < hd) ? A[src + t] : 0.0f;
                if (!no_gate && t < hd) O[q_dst + nh * hd + t] = A[src + hd + t];
                float ss = simd_sum(v * v);
                if (lane == 0u) sm[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float scale = rsqrt(tot / float(hd) + pc.p0);
                float vn = (t < hd) ? (v * scale * W[t]) : 0.0f;
                if (t < hd) O[q_dst + t] = vn;
                threadgroup_barrier(mem_flags::mem_device);
                if (t < hf) {
                    float theta = float(rope_pos) * pow(pc.p1, -2.0f * float(t) / float(rd));
                    float c; float s = sincos(theta, c);
                    float x0 = O[q_dst + t], x1 = O[q_dst + hf + t];
                    O[q_dst + t]      = x0 * c - x1 * s;
                    O[q_dst + hf + t] = x0 * s + x1 * c;
                }
            } else {
                // K prep + KV append (`g = tok * nkv + kvh`): `A = k [N][nkv*hd]`, `B = v_in [N][nkv*hd]`, `W = k_norm_w [hd]`, `V = kv_k (half*)`, `O = kv_v (half*)`
                uint nkv       = nh_kvh;
                uint tok_local = g / nkv;
                uint kvh       = g - tok_local * nkv;
                uint tok       = seg_off + tok_local;
                uint rope_pos  = (l_main > 0u && tok >= l_main) ? (pos0 + parent_b + 1u + (tok - l_main)) : (pos0 + tok_local);
                if (batch) rope_pos = pos0;
                uint base     = (tok * nkv + kvh) * hd;
                float kv_val = (t < hd) ? A[base + t] : 0.0f;
                float ss = simd_sum(kv_val * kv_val);
                if (lane == 0u) sm[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float scale = rsqrt(tot / float(hd) + pc.p0);
                if (t < hd) A[base + t] = kv_val * scale * W[t];
                threadgroup_barrier(mem_flags::mem_device);
                if (t < hf) {
                    float theta = float(rope_pos) * pow(pc.p1, -2.0f * float(t) / float(rd));
                    float c; float s = sincos(theta, c);
                    float x0 = A[base + t], x1 = A[base + hf + t];
                    A[base + t]      = x0 * c - x1 * s;
                    A[base + hf + t] = x0 * s + x1 * c;
                }
                threadgroup_barrier(mem_flags::mem_device);
                if (t < hd) {
                    uint kv_tok = (pc.a2 & 0x20000000u) ? tok_local : tok;
                    uint kv_off = ((slot + pos0 + (batch ? 0u : kv_tok)) * nkv + kvh) * hd + t;
                    reinterpret_cast<device half*>(V)[kv_off] = half(A[base + t]);
                    reinterpret_cast<device half*>(O)[kv_off] = half(B[base + t]);
                }
            }
            return;
        }
        case PF_BATCH_ARGMAX: {
            // 1 WG = 1 `(tok, chunk)` (`g in 0 .. n_tok * 32`, `32` chunks per token):
            // When `pc.a2 != 0` (`n_tok`), fuses exact full-vocab online-softmax `(top1, p_top1, top2, p_top2)` in one single pass (`0` extra DRAM traffic!):
            device uint* O_u = reinterpret_cast<device uint*>(O);
            bool want_prob = (pc.a2 != 0u);
            if (pc.a0 == 0u) {
                uint tok = g >> 5u;
                uint chk = g & 31u;
                uint vocab = pc.n;
                uint per_chk = (((vocab + 31u) >> 5u) + 3u) & ~3u;
                uint i_lo = chk * per_chk;
                uint i_hi = min(i_lo + per_chk, vocab);
                float best  = -3.4e38f;
                float best2 = -3.4e38f;
                float l_sum = 0.0f;
                uint  bi    = 0xFFFFFFFFu;
                uint  bi2   = 0xFFFFFFFFu;
                uint i4_lo = i_lo >> 2u, i4_hi = i_hi >> 2u;
                #define UPD_LOGIT(val, idx) do { \
                    float _v = (val); uint _i = (idx); \
                    if (_v > best) { l_sum = l_sum * exp(best - _v) + 1.0f; best2 = best; bi2 = bi; best = _v; bi = _i; } \
                    else { l_sum += exp(_v - best); if (_v > best2) { best2 = _v; bi2 = _i; } } \
                } while (0)
                if (pc.a1 != 0u) {
                    device const half* rowh = reinterpret_cast<device const half*>(A) + tok * vocab;
                    device const half4* rowh4 = reinterpret_cast<device const half4*>(rowh);
                    if (want_prob) {
                        for (uint i4 = i4_lo + t; i4 < i4_hi; i4 += 256u) {
                            float4 v4 = float4(rowh4[i4]);
                            uint b0 = i4 * 4u;
                            UPD_LOGIT(v4.x, b0 + 0u);
                            UPD_LOGIT(v4.y, b0 + 1u);
                            UPD_LOGIT(v4.z, b0 + 2u);
                            UPD_LOGIT(v4.w, b0 + 3u);
                        }
                        for (uint i = (i4_hi * 4u) + t; i < i_hi; i += 256u) {
                            UPD_LOGIT(float(rowh[i]), i);
                        }
                    } else {
                        for (uint i4 = i4_lo + t; i4 < i4_hi; i4 += 256u) {
                            float4 v4 = float4(rowh4[i4]);
                            uint b0 = i4 * 4u;
                            if (v4.x > best) { best = v4.x; bi = b0 + 0u; }
                            if (v4.y > best) { best = v4.y; bi = b0 + 1u; }
                            if (v4.z > best) { best = v4.z; bi = b0 + 2u; }
                            if (v4.w > best) { best = v4.w; bi = b0 + 3u; }
                        }
                        for (uint i = (i4_hi * 4u) + t; i < i_hi; i += 256u) {
                            float v = float(rowh[i]);
                            if (v > best) { best = v; bi = i; }
                        }
                    }
                } else {
                    device const float* row = A + tok * vocab;
                    device const float4* row4 = reinterpret_cast<device const float4*>(row);
                    if (want_prob) {
                        for (uint i4 = i4_lo + t; i4 < i4_hi; i4 += 256u) {
                            float4 v4 = row4[i4];
                            uint b0 = i4 * 4u;
                            UPD_LOGIT(v4.x, b0 + 0u);
                            UPD_LOGIT(v4.y, b0 + 1u);
                            UPD_LOGIT(v4.z, b0 + 2u);
                            UPD_LOGIT(v4.w, b0 + 3u);
                        }
                        for (uint i = (i4_hi * 4u) + t; i < i_hi; i += 256u) {
                            UPD_LOGIT(row[i], i);
                        }
                    } else {
                        for (uint i4 = i4_lo + t; i4 < i4_hi; i4 += 256u) {
                            float4 v4 = row4[i4];
                            uint b0 = i4 * 4u;
                            if (v4.x > best) { best = v4.x; bi = b0 + 0u; }
                            if (v4.y > best) { best = v4.y; bi = b0 + 1u; }
                            if (v4.z > best) { best = v4.z; bi = b0 + 2u; }
                            if (v4.w > best) { best = v4.w; bi = b0 + 3u; }
                        }
                        for (uint i = (i4_hi * 4u) + t; i < i_hi; i += 256u) {
                            float v = row[i];
                            if (v > best) { best = v; bi = i; }
                        }
                    }
                }
                #undef UPD_LOGIT
                float wmax = simd_max(best);
                uint  widx = simd_min((best == wmax) ? bi : 0xFFFFFFFFu);
                if (want_prob) {
                    float wl    = simd_sum((l_sum > 0.0f) ? (l_sum * exp(best - wmax)) : 0.0f);
                    float c2_v  = (bi == widx) ? best2 : best;
                    uint  c2_i  = (bi == widx) ? bi2   : bi;
                    float wmax2 = simd_max(c2_v);
                    uint  widx2 = simd_min((c2_v == wmax2) ? c2_i : 0xFFFFFFFFu);
                    if (lane == 0u) {
                        sm[warp]       = wmax;
                        sm[8u + warp]  = wl;
                        sm[16u + warp] = wmax2;
                        smi[warp]      = widx;
                        smi[8u + warp] = widx2;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float v1 = (lane < 8u) ? sm[lane]  : -3.4e38f;
                        uint  k1 = (lane < 8u) ? smi[lane] : 0xFFFFFFFFu;
                        float gmax1 = simd_max(v1);
                        uint  gidx1 = simd_min((v1 == gmax1) ? k1 : 0xFFFFFFFFu);
                        float gl    = simd_sum((lane < 8u) ? (sm[8u + lane] * exp(v1 - gmax1)) : 0.0f);
                        float v2    = (lane < 8u) ? ((k1 == gidx1) ? sm[16u + lane]  : v1) : -3.4e38f;
                        uint  k2    = (lane < 8u) ? ((k1 == gidx1) ? smi[8u + lane] : k1) : 0xFFFFFFFFu;
                        float gmax2 = simd_max(v2);
                        uint  gidx2 = simd_min((v2 == gmax2) ? k2 : 0xFFFFFFFFu);
                        if (lane == 0u) {
                            B[g * 4u + 0u]   = gmax1;
                            B[g * 4u + 1u]   = gl;
                            B[g * 4u + 2u]   = gmax2;
                            O_u[g * 2u + 0u] = gidx1;
                            O_u[g * 2u + 1u] = gidx2;
                        }
                    }
                } else {
                    if (lane == 0u) { sm[warp] = wmax; smi[warp] = widx; }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (warp == 0u) {
                        float v = (lane < 8u) ? sm[lane]  : -3.4e38f;
                        uint  k = (lane < 8u) ? smi[lane] : 0xFFFFFFFFu;
                        float gmax = simd_max(v);
                        uint  gidx = simd_min((v == gmax) ? k : 0xFFFFFFFFu);
                        if (lane == 0u) { B[g] = gmax; O_u[g] = gidx; }
                    }
                }
            } else {
                uint tok = g;
                device const uint* B_u = reinterpret_cast<device const uint*>(B);
                if (want_prob) {
                    float v1 = (t < 32u) ? A[tok * 128u + t * 4u + 0u] : -3.4e38f;
                    float l1 = (t < 32u) ? A[tok * 128u + t * 4u + 1u] : 0.0f;
                    float v2 = (t < 32u) ? A[tok * 128u + t * 4u + 2u] : -3.4e38f;
                    uint  k1 = (t < 32u) ? B_u[tok * 64u + t * 2u + 0u] : 0xFFFFFFFFu;
                    uint  k2 = (t < 32u) ? B_u[tok * 64u + t * 2u + 1u] : 0xFFFFFFFFu;
                    if (warp == 0u) {
                        float gmax1 = simd_max(v1);
                        uint  gidx1 = simd_min((v1 == gmax1) ? k1 : 0xFFFFFFFFu);
                        float gl    = max(simd_sum((l1 > 0.0f) ? (l1 * exp(v1 - gmax1)) : 0.0f), 1.0f);
                        float cv2   = (k1 == gidx1) ? v2 : v1;
                        uint  ck2   = (k1 == gidx1) ? k2 : k1;
                        float gmax2 = simd_max(cv2);
                        uint  gidx2 = simd_min((cv2 == gmax2) ? ck2 : 0xFFFFFFFFu);
                        if (lane == 0u) {
                            uint nt = pc.a2;
                            O_u[0u * nt + tok] = gidx1;
                            O_u[1u * nt + tok] = as_type<uint>(1.0f / gl);
                            O_u[2u * nt + tok] = gidx2;
                            O_u[3u * nt + tok] = as_type<uint>(exp(gmax2 - gmax1) / gl);
                        }
                    }
                } else {
                    float v = (t < 32u) ? A[tok * 32u + t] : -3.4e38f;
                    uint  k = (t < 32u) ? B_u[tok * 32u + t] : 0xFFFFFFFFu;
                    if (warp == 0u) {
                        float gmax = simd_max(v);
                        uint  gidx = simd_min((v == gmax) ? k : 0xFFFFFFFFu);
                        if (lane == 0u) O_u[tok] = gidx;
                    }
                }
            }
            return;
        }
        case M1_ATTN_PREP_KV: {
            // Fused single-dispatch M=1 `UNSPLIT + Q_NORM + K_NORM + partial ROPE + KV_APPEND` (`groups = nh + nkv = 20`)!
            threadgroup float sh_vec[256];
            uint hd  = pc.n & 0xFFFFu;
            uint nkv = pc.n >> 16u;
            uint nh  = pc.a0;
            bool packed_q = (pc.a1 >> 31u) != 0u;
            uint rd  = pc.a1 & 0x7FFFFFFFu;
            uint hf  = rd >> 1u;
            uint pos = (pc.a2 == 0xFFFFFFFFu) ? pos_buf[0] : pc.a2;
            if (g < nh) {
                uint h   = g;
                uint src = h * (packed_q ? 1u : 2u) * hd;
                float v  = (t < hd) ? A[src + t] : 0.0f;
                if (!packed_q && t < hd) O[nh * hd + h * hd + t] = A[src + hd + t];
                float ss = simd_sum(v * v);
                if (lane == 0u) sm[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float sc  = rsqrt(tot / float(hd) + pc.p0);
                if (t < hd) sh_vec[t] = v * sc * W[t];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t < hf) {
                    float theta = float(pos) * pow(pc.p1, -2.0f * float(t) / float(rd));
                    float c; float s = sincos(theta, c);
                    float x0 = sh_vec[t], x1 = sh_vec[hf + t];
                    sh_vec[t]      = x0 * c - x1 * s;
                    sh_vec[hf + t] = x0 * s + x1 * c;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t < hd) O[h * hd + t] = sh_vec[t];
            } else {
                uint kvh  = g - nh;
                uint base = kvh * hd;
                float kv  = (t < hd) ? Y_add[base + t] : 0.0f;
                float ss  = simd_sum(kv * kv);
                if (lane == 0u) sm[warp] = ss;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = (sm[0]+sm[1]) + (sm[2]+sm[3]) + (sm[4]+sm[5]) + (sm[6]+sm[7]);
                float sc  = rsqrt(tot / float(hd) + pc.p0);
                if (t < hd) sh_vec[t] = kv * sc * W[hd + t];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t < hf) {
                    float theta = float(pos) * pow(pc.p1, -2.0f * float(t) / float(rd));
                    float c; float s = sincos(theta, c);
                    float x0 = sh_vec[t], x1 = sh_vec[hf + t];
                    sh_vec[t]      = x0 * c - x1 * s;
                    sh_vec[hf + t] = x0 * s + x1 * c;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (t < hd) {
                    uint kv_off = (pos * nkv + kvh) * hd + t;
                    reinterpret_cast<device half*>(V)[kv_off]    = half(sh_vec[t]);
                    reinterpret_cast<device half*>(Ext7)[kv_off] = half(B[base + t]);
                }
            }
            return;
        }
        case CONV_AB: {
            // Fused `CONV + ALPHA_BETA` in 1 dispatch!
            // `A = qkv`, `B = conv_state`, `W = conv_w`, `V = [dtb(hv), ssa(hv)]`, `O = conv_out`,
            // `Y_add = alpha`, `pos_buf = beta (as float*)`, `Ext7 = gb`
            // `pc.n = cd`, `pc.a0 = 4`, `pc.a1 = hv`, `pc.a2 = blk * 3 * cd`
            uint cd = pc.n;
            uint dc = pc.a0;
            uint hv = pc.a1;
            uint sb = pc.a2;
            uint c  = gt;
            if (c < cd) {
                float t0 = B[sb + c];
                float t1 = B[sb + cd + c];
                float t2 = B[sb + 2u * cd + c];
                float x  = A[c];
                B[sb + c]           = t1;
                B[sb + cd + c]      = t2;
                B[sb + 2u * cd + c] = x;
                float acc = fma(W[c * dc + 3u], x, fma(W[c * dc + 2u], t2, fma(W[c * dc + 1u], t1, W[c * dc + 0u] * t0)));
                O[c] = silu_f(acc);
            }
            if (c < hv) {
                device const float* beta_in = reinterpret_cast<device const float*>(pos_buf);
                Ext7[c]      = softplus_f(Y_add[c] + V[c]) * V[hv + c];
                Ext7[hv + c] = sigmoid_f(beta_in[c]);
            }
            return;
        }
        case PF_PACK_TAP_F16: {
            // Pack target residual tap `A [n_tok, E] f32` into `O [n_tok, n_taps, E] f16` at `(tok_off + tok, tap_idx)`!
            // `pc.n = n_tok * E`, `pc.a0 = E`, `pc.a1 = n_taps | (tap_idx << 16)`, `pc.a2 = tok_off`
            if (gt < pc.n) {
                uint E       = pc.a0;
                uint n_taps  = pc.a1 & 0xFFFFu;
                uint tap_idx = pc.a1 >> 16u;
                uint tok     = gt / E;
                uint col     = gt - tok * E;
                device half* O_h = reinterpret_cast<device half*>(O);
                O_h[((pc.a2 + tok) * n_taps + tap_idx) * E + col] = half(A[gt]);
            }
            return;
        }
        default:
            return;
    }
}
