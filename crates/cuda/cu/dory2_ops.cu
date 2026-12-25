// Engine-private kernels for NVIDIA Dory 2.0 (`crates/cuda/src/dory2.rs`).
//
// Plain FMA CUDA: f32 accumulation, BF16/Q8 projections through `QscLinear`,
// f16 attention KV with 64-bit offsets, no architecture-specific instruction
// (the same source serves sm_86 / sm_120a / sm_121a).
//
//   d2_embed        token embedding gather (bf16 table -> f32)
//   d2_elem         elementwise op switch (`op`): RMSNorm (+ loop conditioning
//                   and input mixing), residual add, ReLU², loop-seam state
//                   update and exit gate, gated emit (f32/bf16/Q8_1_16), and
//                   the DeltaProduct grouped gate-norm
//   d2_gdp_conv     causal depthwise k=4 conv + SiLU over `[v|k|q]`, advances tail
//   d2_gdp_prep     L2-normalise the key/query heads, `decay = exp(g)`, `beta`
//   d2_gdp_recur    rank-3 Householder recurrence per value head over the chunk
//   d2_kv_write     f16 KV store at `((slot * kv_len + pos) * 2 * n_kv * head_dim)`
//   d2_attn_decode  M=1 split-K attention partials
//   d2_attn_reduce  merge the decode partials
//   d2_attn_prefill causal GQA attention for a batch (one warp per (token, head))
#include "qsc_common.cuh"

// Operation codes of `d2_elem` (`DORY2_OP_*` in `crates/cuda/src/dory2.rs`).
enum {
    D2_OP_NORM = 1,
    D2_OP_RESID = 2,
    D2_OP_RELU2 = 3,
    D2_OP_SEAM_UPDATE = 4,
    D2_OP_SEAM_EXIT = 5,
    D2_OP_EMIT = 6,
    D2_OP_GATE_NORM = 7,
    D2_OP_RESID_NORM = 8,
};

struct Dory2ElemArgs {
    const float* x;
    const float* y;
    const float* z;
    const float* w;
    const float* w2;
    const float* w3;
    const float* w4;
    float* out;
    bf16_t* out_bf16;
    int8_t* out_q8;
    float2* out_ds;
    int32_t rows;
    int32_t dim;
    int32_t op;
    int32_t flags; // NORM: bit 0 = cond (`y`+`w2`+`w3`), bit 1 = mixing (`y`+`w4`); RESID: bit 0 = gate `y` by `1 + w`
    int32_t group; // D2_OP_GATE_NORM: group width (`vd / key_heads`)
    float eps;
    float prior;   // D2_OP_SEAM_EXIT: 1 at loop 0, else 0
    int32_t y_stride; // row stride of `y` in f32 elements (0 = `dim`)
};
static_assert(sizeof(Dory2ElemArgs) == 120, "Dory2ElemArgs ABI mismatch");

struct Dory2GdpArgs {
    const float* proj[6]; // `[v | k | q | z | a | b]` row-0 pointers (column offset folded in)
    const float* conv_w;  // f32 `[conv_dim, conv_kernel]`
    float* tail;          // f32 `[(conv_kernel - 1) * conv_dim]`, oldest first
    float* conv;          // f32 `[rows, conv_dim]`
    const float* ssm_a;
    const float* dt_bias;
    float* decay;         // f32 `[rows, val_heads]`
    float* beta;          // f32 `[rows, householder * val_heads]`
    float* state;         // f32 `[val_heads * val_dim * key_dim]`, value-major
    float* o;             // f32 `[rows, val_heads * val_dim]`
    int32_t pstride[6];   // f32 row strides of the six projection parts
    int32_t rows;
    int32_t conv_dim;
    int32_t conv_kernel;
    int32_t householder;
    int32_t key_heads;
    int32_t key_dim;
    int32_t val_heads;
    int32_t val_dim;
    float pscale[6];
};
static_assert(sizeof(Dory2GdpArgs) == 200, "Dory2GdpArgs ABI mismatch");

struct Dory2AttnArgs {
    const float* q;
    const float* k;
    const float* v;
    uint16_t* kv_cache;   // f16 pool
    float* out;
    float* part_o;
    float* part_ml;
    const int32_t* pos;   // absolute position of row 0 (device memory: an M=1 launch list is graph-captured)
    int32_t rows;
    int32_t q_stride;
    int32_t k_stride;
    int32_t v_stride;
    int32_t slot;
    int32_t kv_len;
    int32_t n_head;
    int32_t n_kv;
    int32_t head_dim;
    int32_t split_k;
    float scale;
    float k_scale;
    float v_scale;
};
static_assert(sizeof(Dory2AttnArgs) == 120, "Dory2AttnArgs ABI mismatch");

struct Dory2SparseArgs {
    const float* x;       // f32 [n_ff] (compact input)
    float* out;           // f32 [dim] (gemv output)
    uint32_t* out_idx; // u32 [n_ff] active indices
    float* out_val;    // f32 [n_ff] active values
    uint32_t* cnt;        // u32 [1] active count
    const void* w;        // bf16 or i8 [n_ff, dim] transposed `ffn_down`
    const uint16_t* w_scales; // f16 [n_ff, dim/32] block scales (Q8_0 sparse path)
    float* part;          // f32 [sk, dim] split-K partials
    int32_t dim;
    int32_t n_ff;
    int32_t sk;           // split-K over the active list (1 = direct write)
    int32_t pad;
};
static_assert(sizeof(Dory2SparseArgs) == 80, "Dory2SparseArgs ABI mismatch");

struct Dory2GemvArgs {
    const bf16_t* w; // bf16 [n, k]
    const float* x;  // f32 [k]
    float* out;      // f32 [n]
    int32_t n;
    int32_t k;
};
static_assert(sizeof(Dory2GemvArgs) == 32, "Dory2GemvArgs ABI mismatch");


// As ggml's CPU softplus.
LF_DEV float d2_softplus(float x) { return x > 20.f ? x : log1pf(expf(x)); }
LF_DEV float d2_sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
LF_DEV float d2_silu(float x) { return x / (1.f + expf(-x)); }

LF_DEV void d2_load8(const float* p, int64_t off, float (&o)[8]) {
    const float4 a0 = *(const float4*)(p + off);
    const float4 a1 = *(const float4*)(p + off + 4);
    o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w;
    o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
}

// Write one 8-element chunk: optional f32 value, BF16, and the `Q8_1_16`
// activation layout `QscLinear` reads (one `(d, d * sum16)` `float2` per 16
// elements; the amax of the enclosing 32-element block is shared by the four
// lanes that hold it). `off` is the flat element offset (multiple of 8); with
// `valid` false every store is skipped, while warp shuffles only run when
// `dst_q8 && dst_ds` (uniform across the warp).
LF_DEV void d2_emit8(
    const float (&v)[8],
    int64_t off,
    bool valid,
    float* dst_f32,
    bf16_t* dst_bf16,
    int8_t* dst_q8,
    float2* dst_ds
) {
    if (valid && dst_f32) {
        *(float4*)(dst_f32 + off)     = make_float4(v[0], v[1], v[2], v[3]);
        *(float4*)(dst_f32 + off + 4) = make_float4(v[4], v[5], v[6], v[7]);
    }
    const bool want_q8 = (dst_q8 != nullptr) && (dst_ds != nullptr);
    if (!dst_bf16 && !want_q8) return;
    bf16_t b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = lf_tobf(v[i]);
    if (valid && dst_bf16) {
        uint4 p;
        p.x = (uint32_t)__bfloat16_as_ushort(b[0]) | ((uint32_t)__bfloat16_as_ushort(b[1]) << 16);
        p.y = (uint32_t)__bfloat16_as_ushort(b[2]) | ((uint32_t)__bfloat16_as_ushort(b[3]) << 16);
        p.z = (uint32_t)__bfloat16_as_ushort(b[4]) | ((uint32_t)__bfloat16_as_ushort(b[5]) << 16);
        p.w = (uint32_t)__bfloat16_as_ushort(b[6]) | ((uint32_t)__bfloat16_as_ushort(b[7]) << 16);
        *(uint4*)(dst_bf16 + off) = p;
    }
    if (!want_q8) return;
    float f[8];
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        f[i] = lf_bf(b[i]);
        amax = fmaxf(amax, fabsf(f[i]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float d = amax / 127.f;
    float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
    int q[8];
    int s16 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = max(-127, min(127, __float2int_rn(f[i] * inv)));
        s16 += q[i];
    }
    s16 += __shfl_xor_sync(0xffffffffu, s16, 1);
    if (!valid) return;
    uint2 u;
    u.x = (uint32_t)(uint8_t)q[0] | ((uint32_t)(uint8_t)q[1] << 8) | ((uint32_t)(uint8_t)q[2] << 16)
        | ((uint32_t)(uint8_t)q[3] << 24);
    u.y = (uint32_t)(uint8_t)q[4] | ((uint32_t)(uint8_t)q[5] << 8) | ((uint32_t)(uint8_t)q[6] << 16)
        | ((uint32_t)(uint8_t)q[7] << 24);
    *(uint2*)(dst_q8 + off) = u;
    if ((threadIdx.x & 1) == 0) dst_ds[off >> 4] = make_float2(d, d * (float)s16);
}

// Token embedding gather: `x` = token ids, `y` = BF16 table, `out` = f32 rows.
LF_KERNEL(d2_embed, Dory2ElemArgs) {
    const int row = (int)blockIdx.x;
    if (row >= a.rows || a.dim <= 0) return;
    const int tok = ((const int32_t*)a.x)[row];
    const bf16_t* erow = (const bf16_t*)a.y + (int64_t)tok * a.dim;
    float* orow = a.out + (int64_t)row * a.dim;
    for (int i = (int)threadIdx.x; i < a.dim; i += (int)blockDim.x) orow[i] = lf_bf(erow[i]);
}

LF_KERNEL(d2_elem, Dory2ElemArgs) {
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int dim = a.dim;
    if (dim <= 0) return;
    __shared__ float sm[32];

    if (a.op == D2_OP_GATE_NORM) {
        // grid = [key_heads, rows]; one CTA per (group, token): grouped RMSNorm of
        // `o * silu(z)` over `group` channels, times `ssm_norm`.
        const int g = (int)blockIdx.x;
        const int row = (int)blockIdx.y;
        const int gsz = a.group;
        if (row >= a.rows || gsz <= 0) return;
        const int gbase = g * gsz;
        const int n_chunks = gsz >> 3;
        const int n_iter = (n_chunks + nthreads - 1) / nthreads;
        const int ys = a.y_stride > 0 ? a.y_stride : dim;
        const int64_t row_base = (int64_t)row * dim + gbase;
        const int64_t z_base = (int64_t)row * ys + gbase;
        const float zsc = (a.prior != 0.f) ? a.prior : 1.f;
        float ss = 0.f;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            if (c < n_chunks) {
                const int64_t off = row_base + (int64_t)c * 8;
                const int64_t zoff = z_base + (int64_t)c * 8;
                float xv[8], zv[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.y, zoff, zv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float gv = xv[i] * d2_silu(zv[i] * zsc);
                    ss = fmaf(gv, gv, ss);
                }
            }
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float tot = (lane < nwarps) ? sm[lane] : 0.f;
        const float r = rsqrtf(lf_warp_sum(tot) / (float)gsz + a.eps);
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            const bool valid = c < n_chunks;
            const int64_t off = row_base + (int64_t)c * 8;
            const int64_t zoff = z_base + (int64_t)c * 8;
            const int64_t col = gbase + (int64_t)c * 8;
            float v[8];
            if (valid) {
                float xv[8], zv[8], wv[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.y, zoff, zv);
                d2_load8(a.w, col, wv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    v[i] = (xv[i] * d2_silu(zv[i] * zsc)) * r * wv[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
            d2_emit8(v, off, valid, a.out, a.out_bf16, a.out_q8, a.out_ds);
        }
        return;
    }

    // grid = [rows, 1]: one CTA per token row.
    const int row = (int)blockIdx.x;
    if (row >= a.rows) return;
    const int n_chunks = dim >> 3;
    const int n_iter = (n_chunks + nthreads - 1) / nthreads;
    const int64_t base = (int64_t)row * dim;

    if (a.op == D2_OP_NORM) {
        // `RMSNorm(x; w)`, then optional `*(1 + gamma) + beta` and `+ h_in * mix`.
        float ss = 0.f;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            if (c < n_chunks) {
                float xv[8];
                d2_load8(a.x, base + (int64_t)c * 8, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
            }
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float tot = (lane < nwarps) ? sm[lane] : 0.f;
        const float r = rsqrtf(lf_warp_sum(tot) / (float)dim + a.eps);
        const bool cond = (a.flags & 1) != 0;
        const bool mix = (a.flags & 2) != 0;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            const bool valid = c < n_chunks;
            const int64_t off = base + (int64_t)c * 8;
            const int64_t col = (int64_t)c * 8;
            float v[8];
            if (valid) {
                float xv[8], wv[8], g2[8], g3[8], yv[8], g4[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.w, col, wv);
                if (cond) { d2_load8(a.w2, col, g2); d2_load8(a.w3, col, g3); }
                if (mix) { d2_load8(a.y, off, yv); d2_load8(a.w4, col, g4); }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float y = xv[i] * r * wv[i];
                    if (cond) y = y * (1.f + g2[i]) + g3[i];
                    if (mix) y += yv[i] * g4[i];
                    v[i] = y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
            d2_emit8(v, off, valid, a.out, a.out_bf16, a.out_q8, a.out_ds);
        }
        return;
    }

    if (a.op == D2_OP_RESID_NORM) {
        // Fused end-of-layer `x += mo * (1 + prev_gate)` + next-layer `RMSNorm(x; z)` with optional cond.
        // `flags`: bit 0 = prev_gate (`w`), bit 1 = next_cond (`w2`, `w3`). `a.x` updated in-place.
        float ss = 0.f;
        const bool prev_gate = (a.flags & 1) != 0;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            if (c < n_chunks) {
                const int64_t off = base + (int64_t)c * 8;
                const int64_t col = (int64_t)c * 8;
                float xv[8], yv[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.y, off, yv);
                if (prev_gate) {
                    float gw[8];
                    d2_load8(a.w, col, gw);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        xv[i] += yv[i] * (1.f + gw[i]);
                        ss = fmaf(xv[i], xv[i], ss);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        xv[i] += yv[i];
                        ss = fmaf(xv[i], xv[i], ss);
                    }
                }
                float* xw = (float*)a.x + off;
                *(float4*)xw       = make_float4(xv[0], xv[1], xv[2], xv[3]);
                *(float4*)(xw + 4) = make_float4(xv[4], xv[5], xv[6], xv[7]);
            }
        }
        ss = lf_warp_sum(ss);
        if (lane == 0) sm[warp] = ss;
        __syncthreads();
        const float tot = (lane < nwarps) ? sm[lane] : 0.f;
        const float r = rsqrtf(lf_warp_sum(tot) / (float)dim + a.eps);
        const bool next_cond = (a.flags & 2) != 0;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            const bool valid = c < n_chunks;
            const int64_t off = base + (int64_t)c * 8;
            const int64_t col = (int64_t)c * 8;
            float v[8];
            if (valid) {
                float xv[8], wv[8], g2[8], g3[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.z, col, wv);
                if (next_cond) { d2_load8(a.w2, col, g2); d2_load8(a.w3, col, g3); }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float y = xv[i] * r * wv[i];
                    if (next_cond) y = y * (1.f + g2[i]) + g3[i];
                    v[i] = y;
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
            d2_emit8(v, off, valid, a.out, a.out_bf16, a.out_q8, a.out_ds);
        }
        return;
    }

    for (int it = 0; it < n_iter; ++it) {
        const int c = it * nthreads + tid;
        const bool valid = c < n_chunks;
        const int64_t off = base + (int64_t)c * 8;
        const int64_t col = (int64_t)c * 8;
        float v[8];
        if (valid) {
            if (a.op == D2_OP_RESID) {
                const bool gate = a.w && (a.flags & 1) != 0;
                float xv[8];
                d2_load8(a.x, off, xv);
                if (a.y) {
                    float yv[8];
                    d2_load8(a.y, off, yv);
                    if (gate) {
                        float wv[8];
                        d2_load8(a.w, col, wv);
#pragma unroll
                        for (int i = 0; i < 8; ++i) v[i] = xv[i] + yv[i] * (1.f + wv[i]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) v[i] = xv[i] + yv[i];
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = xv[i];
                }
            } else if (a.op == D2_OP_RELU2) {
                float xv[8];
                d2_load8(a.x, off, xv);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float t = fmaxf(xv[i], 0.f);
                    v[i] = t * t;
                }
            } else if (a.op == D2_OP_SEAM_UPDATE) {
                float xv[8], yv[8], zv[8], wv[8], w2v[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.y, off, yv);
                d2_load8(a.z, off, zv);
                d2_load8(a.w, col, wv);
                d2_load8(a.w2, col, w2v);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float beta = d2_sigmoid(xv[i] + wv[i]) * w2v[i];
                    v[i] = yv[i] + beta * (zv[i] - yv[i]);
                }
            } else if (a.op == D2_OP_SEAM_EXIT) {
                float xv[8], yv[8], wv[8];
                d2_load8(a.x, off, xv);
                d2_load8(a.y, off, yv);
                d2_load8(a.w, col, wv);
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = xv[i] + (wv[i] + a.prior) * (yv[i] - xv[i]);
            } else if (a.op == D2_OP_EMIT) {
                float xv[8];
                d2_load8(a.x, off, xv);
                if (a.w) {
                    float wv[8];
                    d2_load8(a.w, col, wv);
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = xv[i] * wv[i];
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) v[i] = xv[i];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = 0.f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0.f;
        }
        d2_emit8(v, off, valid, a.out, a.out_bf16, a.out_q8, a.out_ds);
    }
}

// DeltaProduct convolution: causal depthwise over the leading `conv_dim`
// channels (`v | k | q`) of the projection, kernel taps `[channel][tap]` with
// the last tap on the current token, then SiLU. `tail` holds the previous
// `conv_kernel - 1` pre-convolution vectors (oldest first) and is advanced.
LF_KERNEL(d2_gdp_conv, Dory2GdpArgs) {
    const int c = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (c >= a.conv_dim || a.rows <= 0) return;
    const int cd = a.conv_dim;
    const int ker = a.conv_kernel;
    const int m = a.householder;
    const int hv = a.val_heads;
    const int mv = m * hv * a.val_dim;
    const int mk = m * a.key_heads * a.key_dim;

    const float* src;
    int stride;
    int off;
    float ps;
    if (c < mv) {
        src = a.proj[0];
        stride = a.pstride[0];
        off = c;
        ps = a.pscale[0];
    } else if (c < mv + mk) {
        src = a.proj[1];
        stride = a.pstride[1];
        off = c - mv;
        ps = a.pscale[1];
    } else {
        src = a.proj[2];
        stride = a.pstride[2];
        off = c - mv - mk;
        ps = a.pscale[2];
    }
    if (ps == 0.f) ps = 1.f;
    src += off;

    const float* w = a.conv_w + (int64_t)c * ker;
    float* tail = a.tail + c;
    float* out = a.conv + c;
    if (ker == 4) {
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float h0 = tail[0], h1 = tail[cd], h2 = tail[2 * cd];
        for (int t = 0; t < a.rows; ++t) {
            const float xv = src[(int64_t)t * stride] * ps;
            const float acc = fmaf(w3, xv, fmaf(w2, h2, fmaf(w1, h1, w0 * h0)));
            out[(int64_t)t * cd] = d2_silu(acc);
            h0 = h1;
            h1 = h2;
            h2 = xv;
        }
        tail[0] = h0;
        tail[cd] = h1;
        tail[2 * cd] = h2;
        return;
    }
    const int hist = ker - 1;
    for (int t = 0; t < a.rows; ++t) {
        float acc = 0.f;
        for (int i = 0; i < ker; ++i) {
            const int p = t + i;
            const float xv = (p < hist) ? tail[p * cd] : (src[(int64_t)(p - hist) * stride] * ps);
            acc += w[i] * xv;
        }
        out[(int64_t)t * cd] = d2_silu(acc);
    }
    for (int j = 0; j < hist; ++j) {
        const int p = a.rows + j;
        tail[j * cd] = (p < hist) ? tail[p * cd] : (src[(int64_t)(p - hist) * stride] * ps);
    }
}

// DeltaProduct preparation: L2-normalise every key and query head of `conv`
// in place (`x / sqrt(sum(x²) + 1e-6)`), and from the trailing `a` and `b`
// projection parts write `decay = exp(ssm_a * softplus(a + dt_bias))` and
// `beta = sigmoid(b)`.
LF_KERNEL(d2_gdp_prep, Dory2GdpArgs) {
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    if (t >= a.rows) return;
    const int m = a.householder;
    const int hv = a.val_heads;
    const int vd = hv * a.val_dim;
    const int kd = a.key_dim;
    const int n_heads = (m + 1) * a.key_heads;
    float* cv = a.conv + (int64_t)t * a.conv_dim + (int64_t)m * vd;
    for (int head = warp; head < n_heads; head += nwarps) {
        float* x = cv + (int64_t)head * kd;
        float ss = 0.f;
        for (int i = lane; i < kd; i += 32) ss = fmaf(x[i], x[i], ss);
        ss = lf_warp_sum(ss);
        const float r = rsqrtf(ss + 1e-6f);
        for (int i = lane; i < kd; i += 32) x[i] *= r;
    }
    const int nthreads = (int)blockDim.x;
    const float* ap = a.proj[4] + (int64_t)t * a.pstride[4];
    const float* bp = a.proj[5] + (int64_t)t * a.pstride[5];
    float* dec = a.decay + (int64_t)t * hv;
    float* bet = a.beta + (int64_t)t * m * hv;
    const float asc = (a.pscale[4] != 0.f) ? a.pscale[4] : 1.f;
    const float bsc = (a.pscale[5] != 0.f) ? a.pscale[5] : 1.f;
    for (int h = tid; h < hv; h += nthreads) {
        dec[h] = expf(a.ssm_a[h] * d2_softplus(ap[h] * asc + a.dt_bias[h]));
    }
    const int nb = m * hv;
    for (int j = tid; j < nb; j += nthreads) bet[j] = d2_sigmoid(bp[j] * bsc);
}

// DeltaProduct recurrence: one CTA per value head, chunk tokens in order.
// `state` is that head's `val_dim × key_dim` matrix (row `c` = value column
// `c`); `decay` scales it once per token, then each Householder step reads
// `u = Sᵀk_j` and adds `k_j ⊗ β_j(v_j − u)`; `o = Sᵀq / sqrt(key_dim)`.
LF_KERNEL(d2_gdp_recur, Dory2GdpArgs) {
    extern __shared__ float smem[];
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int nthreads = (int)blockDim.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    const int hv = a.val_heads;
    if (h >= hv || a.rows <= 0) return;
    const int m = a.householder;
    const int kd = a.key_dim;
    const int dv = a.val_dim;
    const int dk = a.key_heads * kd;
    const int vd = hv * dv;
    const int kh = h / (hv / a.key_heads);
    const int nk = (m + 1) * kd;
    float* sk = smem;
    float* sv = sk + nk;
    float* sb = sv + m * dv;
    float* S = a.state + (int64_t)h * dv * kd;
    const float scale = rsqrtf((float)kd);

    for (int t = 0; t < a.rows; ++t) {
        const float* cv = a.conv + (int64_t)t * a.conv_dim;
        for (int i = tid; i < nk; i += nthreads) {
            const int j = i / kd;
            const int r = i - j * kd;
            sk[i] = cv[m * vd + j * dk + kh * kd + r];
        }
        for (int i = tid; i < m * dv; i += nthreads) {
            const int j = i / dv;
            const int c = i - j * dv;
            sv[i] = cv[j * vd + h * dv + c];
        }
        for (int j = tid; j < m; j += nthreads) sb[j] = a.beta[((int64_t)t * m + j) * hv + h];
        const float dec = a.decay[(int64_t)t * hv + h];
        __syncthreads();
        for (int c = tid; c < dv; c += nthreads) {
            float* row = S + (int64_t)c * kd;
            for (int i = 0; i < kd; ++i) row[i] *= dec;
        }
        __syncthreads();
        for (int j = 0; j < m; ++j) {
            const float* kk = sk + j * kd;
            const float bj = sb[j];
            for (int c = warp; c < dv; c += nwarps) {
                float* row = S + (int64_t)c * kd;
                float u = 0.f;
                for (int i = lane; i < kd; i += 32) u = fmaf(row[i], kk[i], u);
                u = lf_warp_sum(u);
                const float delta = (sv[j * dv + c] - u) * bj;
                for (int i = lane; i < kd; i += 32) row[i] = fmaf(kk[i], delta, row[i]);
            }
        }
        const float* q = sk + m * kd;
        for (int c = warp; c < dv; c += nwarps) {
            const float* row = S + (int64_t)c * kd;
            float acc = 0.f;
            for (int i = lane; i < kd; i += 32) acc = fmaf(row[i], q[i], acc);
            acc = lf_warp_sum(acc);
            if (lane == 0) a.o[(int64_t)t * vd + h * dv + c] = acc * scale;
        }
        __syncthreads();
    }
}

// Register-resident DeltaProduct recurrence for the real Dory 2.0 geometry
// (`val_dim == 32, key_dim == 64, householder == 3`): 4 warps = 128 threads,
// 8 value rows per warp, 4 lanes per row (`sub4 = lane & 3`, 16 state elements
// per lane in registers), only 2 warp shuffles per step (10x fewer than 32-lane
// reductions), 4x float4 SMEM broadcast loads, 8-token SMEM tiling.
extern "C" __global__ __launch_bounds__(128, 4) void d2_gdp_recur_fast(const __grid_constant__ Dory2GdpArgs a) {
    __shared__ __align__(16) float sk[8][4][64];
    __shared__ float sv[8][3][32];
    __shared__ float so[8][32];
    __shared__ float sb[8][3];
    __shared__ float sdec[8];

    const int h = (int)blockIdx.x;
    const int hv = a.val_heads;
    if (h >= hv || a.rows <= 0) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int vi = warp * 8 + (lane >> 2); // 0..31 (value row owned by this 4-lane group)
    const int sub4 = lane & 3;             // 0..3 (quarter of K=64 -> 16 contiguous elements)
    const int vd = hv * 32;
    const int dk = a.key_heads * 64;
    const int kh = h / (hv / a.key_heads);
    float* S = a.state + (int64_t)h * 2048;

    float4 s[4];
    {
        const float4* srow = (const float4*)(S + vi * 64);
#pragma unroll
        for (int q = 0; q < 4; ++q) s[q] = srow[sub4 * 4 + q];
    }

    for (int t0 = 0; t0 < a.rows; t0 += 8) {
        const int n_tile = min(8, a.rows - t0);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int bt = warp + pass * 4;
            if (bt < n_tile) {
                const int t = t0 + bt;
                const float* cv = a.conv + (int64_t)t * a.conv_dim;
                const float* kv_base = cv + (int64_t)3 * vd + (int64_t)kh * 64;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float* src = kv_base + (int64_t)j * dk;
                    sk[bt][j][lane] = src[lane];
                    sk[bt][j][lane + 32] = src[lane + 32];
                }
#pragma unroll
                for (int j = 0; j < 3; ++j) {
                    sv[bt][j][lane] = cv[(int64_t)j * vd + (int64_t)h * 32 + lane];
                }
                if (lane < 3) sb[bt][lane] = a.beta[((int64_t)t * 3 + lane) * hv + h];
                if (lane == 0) sdec[bt] = a.decay[(int64_t)t * hv + h];
            }
        }
        __syncthreads();

        for (int bt = 0; bt < n_tile; ++bt) {
            const float dec = sdec[bt];
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                const float4* kp4 = (const float4*)sk[bt][j];
                const float4 k0 = kp4[sub4 * 4 + 0];
                const float4 k1 = kp4[sub4 * 4 + 1];
                const float4 k2 = kp4[sub4 * 4 + 2];
                const float4 k3 = kp4[sub4 * 4 + 3];
                if (j == 0) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        s[q].x *= dec; s[q].y *= dec; s[q].z *= dec; s[q].w *= dec;
                    }
                }
                float u0 = fmaf(s[0].x, k0.x, s[0].y * k0.y);
                float u1 = fmaf(s[0].z, k0.z, s[0].w * k0.w);
                float u2 = fmaf(s[1].x, k1.x, s[1].y * k1.y);
                float u3 = fmaf(s[1].z, k1.z, s[1].w * k1.w);
                u0 = fmaf(s[2].x, k2.x, fmaf(s[2].y, k2.y, u0));
                u1 = fmaf(s[2].z, k2.z, fmaf(s[2].w, k2.w, u1));
                u2 = fmaf(s[3].x, k3.x, fmaf(s[3].y, k3.y, u2));
                u3 = fmaf(s[3].z, k3.z, fmaf(s[3].w, k3.w, u3));
                float u = (u0 + u1) + (u2 + u3);
                u += __shfl_xor_sync(0xffffffffu, u, 1);
                u += __shfl_xor_sync(0xffffffffu, u, 2);
                const float delta = (sv[bt][j][vi] - u) * sb[bt][j];
                s[0].x = fmaf(k0.x, delta, s[0].x); s[0].y = fmaf(k0.y, delta, s[0].y);
                s[0].z = fmaf(k0.z, delta, s[0].z); s[0].w = fmaf(k0.w, delta, s[0].w);
                s[1].x = fmaf(k1.x, delta, s[1].x); s[1].y = fmaf(k1.y, delta, s[1].y);
                s[1].z = fmaf(k1.z, delta, s[1].z); s[1].w = fmaf(k1.w, delta, s[1].w);
                s[2].x = fmaf(k2.x, delta, s[2].x); s[2].y = fmaf(k2.y, delta, s[2].y);
                s[2].z = fmaf(k2.z, delta, s[2].z); s[2].w = fmaf(k2.w, delta, s[2].w);
                s[3].x = fmaf(k3.x, delta, s[3].x); s[3].y = fmaf(k3.y, delta, s[3].y);
                s[3].z = fmaf(k3.z, delta, s[3].z); s[3].w = fmaf(k3.w, delta, s[3].w);
            }
            const float4* qp4 = (const float4*)sk[bt][3];
            const float4 q0 = qp4[sub4 * 4 + 0];
            const float4 q1 = qp4[sub4 * 4 + 1];
            const float4 q2 = qp4[sub4 * 4 + 2];
            const float4 q3 = qp4[sub4 * 4 + 3];
            float qd0 = fmaf(s[0].x, q0.x, s[0].y * q0.y);
            float qd1 = fmaf(s[0].z, q0.z, s[0].w * q0.w);
            float qd2 = fmaf(s[1].x, q1.x, s[1].y * q1.y);
            float qd3 = fmaf(s[1].z, q1.z, s[1].w * q1.w);
            qd0 = fmaf(s[2].x, q2.x, fmaf(s[2].y, q2.y, qd0));
            qd1 = fmaf(s[2].z, q2.z, fmaf(s[2].w, q2.w, qd1));
            qd2 = fmaf(s[3].x, q3.x, fmaf(s[3].y, q3.y, qd2));
            qd3 = fmaf(s[3].z, q3.z, fmaf(s[3].w, q3.w, qd3));
            float acc = (qd0 + qd1) + (qd2 + qd3);
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            if (sub4 == 0) so[bt][vi] = acc * 0.125f;
        }
        __syncthreads();

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int bt = warp + pass * 4;
            if (bt < n_tile) {
                a.o[(int64_t)(t0 + bt) * vd + (int64_t)h * 32 + lane] = so[bt][lane];
            }
        }
        if (t0 + 8 < a.rows) __syncthreads();
    }

    {
        float4* srow = (float4*)(S + vi * 64);
#pragma unroll
        for (int q = 0; q < 4; ++q) srow[sub4 * 4 + q] = s[q];
    }
}

// f16 KV store: `kv[(slot * kv_len + pos) * 2 * n_kv * head_dim]`, keys then values.
LF_KERNEL(d2_kv_write, Dory2AttnArgs) {
    const int kh = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    if (t >= a.rows || d >= a.head_dim || kh >= a.n_kv) return;
    const int pos = *a.pos + t;
    const int64_t tok_elems = (int64_t)2 * a.n_kv * a.head_dim;
    const int64_t base = ((int64_t)a.slot * a.kv_len + pos) * tok_elems;
    const int in = kh * a.head_dim + d;
    const float ksc = (a.k_scale != 0.f) ? a.k_scale : 1.f;
    const float vsc = (a.v_scale != 0.f) ? a.v_scale : 1.f;
    a.kv_cache[base + in] = __half_as_ushort(__float2half_rn(a.k[(int64_t)t * a.k_stride + in] * ksc));
    a.kv_cache[base + a.n_kv * a.head_dim + in] =
        __half_as_ushort(__float2half_rn(a.v[(int64_t)t * a.v_stride + in] * vsc));
}

// Attention online softmax over keys `[start, end)` of one (kv head, split) for
// a single query row: one warp per query head of the group; writes partial
// `(max, sum)` and the unnormalised output row.
LF_DEV void d2_attn_slice(const Dory2AttnArgs& a, int kh, int sp, int start, int end, int group) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = (int)blockDim.x >> 5;
    const int hd = a.head_dim;
    const int nh = a.n_head;
    const int64_t tok_elems = (int64_t)2 * a.n_kv * hd;
    const uint16_t* kbase = a.kv_cache + ((int64_t)a.slot * a.kv_len) * tok_elems + kh * hd;
    const uint16_t* vbase = kbase + a.n_kv * hd;
    for (int g = warp; g < group; g += nwarps) {
        const int h = kh * group + g;
        const float* qh = a.q + (int64_t)h * hd;
        float qr[4];
        float acc[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            qr[r] = (d < hd) ? qh[d] : 0.f;
            acc[r] = 0.f;
        }
        float m = -INFINITY;
        float l = 0.f;
        for (int j = start; j < end; ++j) {
            const uint16_t* kp = kbase + (int64_t)j * tok_elems;
            float dot = 0.f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int d = lane + 32 * r;
                if (d < hd) dot = fmaf(qr[r], __half2float(__ushort_as_half(kp[d])), dot);
            }
            dot = lf_warp_sum(dot) * a.scale;
            if (dot > m) {
                const float corr = expf(m - dot);
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[r] *= corr;
                l *= corr;
                m = dot;
            }
            const float p = expf(dot - m);
            l += p;
            const uint16_t* vp = vbase + (int64_t)j * tok_elems;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int d = lane + 32 * r;
                if (d < hd) acc[r] = fmaf(p, __half2float(__ushort_as_half(vp[d])), acc[r]);
            }
        }
        const int64_t pi = (int64_t)sp * nh + h;
        if (lane == 0) {
            a.part_ml[pi * 2] = m;
            a.part_ml[pi * 2 + 1] = l;
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            if (d < hd) a.part_o[pi * hd + d] = acc[r];
        }
    }
}

// M=1 decode: `grid = [n_kv, split_k, 1]`.
LF_KERNEL(d2_attn_decode, Dory2AttnArgs) {
    const int kh = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int hd = a.head_dim;
    const int nh = a.n_head;
    const int nkv = a.n_kv;
    if (kh >= nkv || sp >= a.split_k) return;
    const int group = nh / nkv;
    const int len = *a.pos + 1;
    const int per = (len + a.split_k - 1) / a.split_k;
    const int start = sp * per;
    if (start >= len) {
        // An empty split still reports a valid partial so the reduce sees every split.
        const int tid = (int)threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int nwarps = (int)blockDim.x >> 5;
        for (int g = warp; g < group; g += nwarps) {
            const int64_t pi = (int64_t)sp * nh + kh * group + g;
            if (lane == 0) {
                a.part_ml[pi * 2] = -INFINITY;
                a.part_ml[pi * 2 + 1] = 0.f;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int d = lane + 32 * r;
                if (d < hd) a.part_o[pi * hd + d] = 0.f;
            }
        }
        return;
    }
    const int end = min(len, start + per);
    d2_attn_slice(a, kh, sp, start, end, group);
}

// Vectorized GQA-3 `M = 1` decode attention for `head_dim == 128`:
// all 4 warps share the key range strided by 4, each warp evaluates all 3
// query heads of KV head `kh` on ONE streaming `uint2` (`__ldcs`, 8 B/lane =
// 256 B/warp) K load and ONE streaming V load, then merges the 4 warps in SMEM.
extern "C" __global__ __launch_bounds__(128, 4) void d2_attn_decode_hd128_g3(const __grid_constant__ Dory2AttnArgs a) {
    __shared__ float sm_m[4][3];
    __shared__ float sm_l[4][3];
    __shared__ float4 sm_o[4][3][32];

    const int kh = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    const int nh = a.n_head;
    const int nkv = a.n_kv;
    if (kh >= nkv || sp >= a.split_k) return;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int len = *a.pos + 1;
    const int per = (len + a.split_k - 1) / a.split_k;
    const int start = sp * per;
    if (start >= len) {
        if (warp < 3) {
            const int64_t pi = (int64_t)sp * nh + kh * 3 + warp;
            if (lane == 0) {
                a.part_ml[pi * 2] = -INFINITY;
                a.part_ml[pi * 2 + 1] = 0.f;
            }
            ((float4*)(a.part_o + pi * 128))[lane] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        return;
    }
    const int end = min(len, start + per);
    const int64_t tok_elems = (int64_t)2 * nkv * 128;
    const uint16_t* kbase = a.kv_cache + ((int64_t)a.slot * a.kv_len) * tok_elems + (int64_t)kh * 128;
    const uint16_t* vbase = kbase + (int64_t)nkv * 128;

    const float sc = a.scale;
    float4 q0 = ((const float4*)(a.q + (int64_t)(kh * 3 + 0) * 128))[lane];
    float4 q1 = ((const float4*)(a.q + (int64_t)(kh * 3 + 1) * 128))[lane];
    float4 q2 = ((const float4*)(a.q + (int64_t)(kh * 3 + 2) * 128))[lane];
    q0.x *= sc; q0.y *= sc; q0.z *= sc; q0.w *= sc;
    q1.x *= sc; q1.y *= sc; q1.z *= sc; q1.w *= sc;
    q2.x *= sc; q2.y *= sc; q2.z *= sc; q2.w *= sc;

    float4 o0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 o2 = make_float4(0.f, 0.f, 0.f, 0.f);
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY;
    float l0 = 0.f, l1 = 0.f, l2 = 0.f;

    for (int j = start + warp; j < end; j += 4) {
        const uint2 kr = __ldcs(((const uint2*)(kbase + (int64_t)j * tok_elems)) + lane);
        const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kr.x));
        const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kr.y));
        float d0 = fmaf(q0.x, k01.x, fmaf(q0.y, k01.y, fmaf(q0.z, k23.x, q0.w * k23.y)));
        float d1 = fmaf(q1.x, k01.x, fmaf(q1.y, k01.y, fmaf(q1.z, k23.x, q1.w * k23.y)));
        float d2 = fmaf(q2.x, k01.x, fmaf(q2.y, k01.y, fmaf(q2.z, k23.x, q2.w * k23.y)));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, off);
            d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            d2 += __shfl_xor_sync(0xffffffffu, d2, off);
        }
        const uint2 vr = __ldcs(((const uint2*)(vbase + (int64_t)j * tok_elems)) + lane);
        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vr.x));
        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vr.y));

        if (d0 > m0) { float c = expf(m0 - d0); o0.x *= c; o0.y *= c; o0.z *= c; o0.w *= c; l0 *= c; m0 = d0; }
        { float p = expf(d0 - m0); l0 += p; o0.x = fmaf(p, v01.x, o0.x); o0.y = fmaf(p, v01.y, o0.y); o0.z = fmaf(p, v23.x, o0.z); o0.w = fmaf(p, v23.y, o0.w); }

        if (d1 > m1) { float c = expf(m1 - d1); o1.x *= c; o1.y *= c; o1.z *= c; o1.w *= c; l1 *= c; m1 = d1; }
        { float p = expf(d1 - m1); l1 += p; o1.x = fmaf(p, v01.x, o1.x); o1.y = fmaf(p, v01.y, o1.y); o1.z = fmaf(p, v23.x, o1.z); o1.w = fmaf(p, v23.y, o1.w); }

        if (d2 > m2) { float c = expf(m2 - d2); o2.x *= c; o2.y *= c; o2.z *= c; o2.w *= c; l2 *= c; m2 = d2; }
        { float p = expf(d2 - m2); l2 += p; o2.x = fmaf(p, v01.x, o2.x); o2.y = fmaf(p, v01.y, o2.y); o2.z = fmaf(p, v23.x, o2.z); o2.w = fmaf(p, v23.y, o2.w); }
    }

    if (lane == 0) {
        sm_m[warp][0] = m0; sm_m[warp][1] = m1; sm_m[warp][2] = m2;
        sm_l[warp][0] = l0; sm_l[warp][1] = l1; sm_l[warp][2] = l2;
    }
    sm_o[warp][0][lane] = o0;
    sm_o[warp][1][lane] = o1;
    sm_o[warp][2][lane] = o2;
    __syncthreads();

    if (warp < 3) {
        const int g = warp;
        float M = fmaxf(fmaxf(sm_m[0][g], sm_m[1][g]), fmaxf(sm_m[2][g], sm_m[3][g]));
        float ltot = 0.f;
        float4 otot = make_float4(0.f, 0.f, 0.f, 0.f);
        if (M > -INFINITY) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float mw = sm_m[w][g];
                if (mw > -INFINITY) {
                    const float c = expf(mw - M);
                    ltot += sm_l[w][g] * c;
                    const float4 ow = sm_o[w][g][lane];
                    otot.x = fmaf(ow.x, c, otot.x);
                    otot.y = fmaf(ow.y, c, otot.y);
                    otot.z = fmaf(ow.z, c, otot.z);
                    otot.w = fmaf(ow.w, c, otot.w);
                }
            }
        }
        const int64_t pi = (int64_t)sp * nh + kh * 3 + g;
        if (lane == 0) {
            a.part_ml[pi * 2] = M;
            a.part_ml[pi * 2 + 1] = ltot;
        }
        ((float4*)(a.part_o + pi * 128))[lane] = otot;
    }
}

// Merge the decode Split-K partials: `grid = [n_head, 1, 1]`.
LF_KERNEL(d2_attn_reduce, Dory2AttnArgs) {
    const int h = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int nh = a.n_head;
    if (h >= nh) return;
    const int sk = a.split_k;
    float M = -INFINITY;
    for (int s = 0; s < sk; ++s) M = fmaxf(M, a.part_ml[((int64_t)s * nh + h) * 2]);
    float ltot = 0.f;
    for (int s = 0; s < sk; ++s) {
        const int64_t pi = (int64_t)s * nh + h;
        ltot += a.part_ml[pi * 2 + 1] * expf(a.part_ml[pi * 2] - M);
    }
    const int hd = a.head_dim;
    if (tid >= hd) return;
    float acc = 0.f;
    for (int s = 0; s < sk; ++s) {
        const int64_t pi = (int64_t)s * nh + h;
        acc += a.part_o[pi * hd + tid] * expf(a.part_ml[pi * 2] - M);
    }
    a.out[h * hd + tid] = acc / ltot;
}

// Causal GQA attention for a batch: one warp per (token, query head).
LF_KERNEL(d2_attn_prefill, Dory2AttnArgs) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = (int)blockIdx.x * ((int)blockDim.x >> 5) + warp;
    const int nh = a.n_head;
    const int hd = a.head_dim;
    const int nkv = a.n_kv;
    const int total = a.rows * nh;
    if (wg >= total || hd <= 0) return;
    const int t = wg / nh;
    const int h = wg - t * nh;
    const int kh = h / (nh / nkv);
    const int len = *a.pos + t + 1;
    const int64_t tok_elems = (int64_t)2 * nkv * hd;
    const uint16_t* kbase = a.kv_cache + ((int64_t)a.slot * a.kv_len) * tok_elems + kh * hd;
    const uint16_t* vbase = kbase + nkv * hd;
    const float* qh = a.q + (int64_t)t * a.q_stride + h * hd;
    float qr[4];
    float acc[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        qr[r] = (d < hd) ? qh[d] : 0.f;
        acc[r] = 0.f;
    }
    float m = -INFINITY;
    float l = 0.f;
    for (int j = 0; j < len; ++j) {
        const uint16_t* kp = kbase + (int64_t)j * tok_elems;
        float dot = 0.f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            if (d < hd) dot = fmaf(qr[r], __half2float(__ushort_as_half(kp[d])), dot);
        }
        dot = lf_warp_sum(dot) * a.scale;
        if (dot > m) {
            const float corr = expf(m - dot);
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[r] *= corr;
            l *= corr;
            m = dot;
        }
        const float p = expf(dot - m);
        l += p;
        const uint16_t* vp = vbase + (int64_t)j * tok_elems;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int d = lane + 32 * r;
            if (d < hd) acc[r] = fmaf(p, __half2float(__ushort_as_half(vp[d])), acc[r]);
        }
    }
    const float inv = 1.f / l;
    float* oh = a.out + ((int64_t)t * nh + h) * hd;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int d = lane + 32 * r;
        if (d < hd) oh[d] = acc[r] * inv;
    }
}

// ---------------------------------------------------------------------------
// `ReLU²`-sparse `ffn_down` for `M = 1` decode + exact `bf16 x f32` GEMV.
// ---------------------------------------------------------------------------

/// Fused `ReLU²` + compact for `M = 1` MLP: reads raw `ffn_up` f32 output
/// `x [n_ff]` via `float4` (4 floats/thread = 2048 floats/iter at 512 threads),
/// writes active `(idx, v * v)` into `out_idx` / `out_val` and `cnt[0]`.
LF_KERNEL(d2_sparse_compact, Dory2SparseArgs) {
    const uint n4 = (uint)a.n_ff >> 2u;
    const uint tid = (uint)threadIdx.x;
    const uint lane = tid & 31u;
    const uint wid = tid >> 5u;
    const uint nwarps = (uint)(blockDim.x >> 5u);
    __shared__ uint wcnt[32];
    const float4* x4 = (const float4*)a.x;
    uint running = 0u;
    for (uint base = 0u; base < n4; base += (uint)blockDim.x) {
        const uint i4 = base + tid;
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        uint cnt_t = 0u;
        if (i4 < n4) {
            const float4 q = x4[i4];
            v0 = q.x; v1 = q.y; v2 = q.z; v3 = q.w;
            cnt_t = (uint)(v0 > 0.f) + (uint)(v1 > 0.f) + (uint)(v2 > 0.f) + (uint)(v3 > 0.f);
        }
        uint psum = cnt_t;
#pragma unroll
        for (uint off = 1u; off < 32u; off <<= 1u) {
            const uint nval = __shfl_up_sync(0xffffffffu, psum, off);
            if (lane >= off) psum += nval;
        }
        if (lane == 31u) wcnt[wid] = psum;
        __syncthreads();
        uint woff = 0u;
        uint total = 0u;
        for (uint w = 0u; w < nwarps; ++w) {
            if (w < wid) woff += wcnt[w];
            total += wcnt[w];
        }
        if (cnt_t > 0u) {
            uint pos = running + woff + (psum - cnt_t);
            const uint i0 = i4 << 2u;
            if (v0 > 0.f) { a.out_idx[pos] = i0;      a.out_val[pos] = v0 * v0; ++pos; }
            if (v1 > 0.f) { a.out_idx[pos] = i0 + 1u; a.out_val[pos] = v1 * v1; ++pos; }
            if (v2 > 0.f) { a.out_idx[pos] = i0 + 2u; a.out_val[pos] = v2 * v2; ++pos; }
            if (v3 > 0.f) { a.out_idx[pos] = i0 + 3u; a.out_val[pos] = v3 * v3; ++pos; }
        }
        running += total;
        __syncthreads();
    }
    if (tid == 0u) a.cnt[0] = running;
}

/// Vectorized `uint4` (`8` BF16 outputs/thread) `ReLU²`-sparse `ffn_down` GEMV:
/// `out[c] = Σ_{k active} w_t[row_k, c] * val_k`, split-K over the active list
/// (`grid = [ceil(dim / 8 / 128), sk]`) with streaming `__ldcs` row loads.
extern "C" __global__ __launch_bounds__(128, 4) void d2_ffn_down_sparse(const __grid_constant__ Dory2SparseArgs a) {
    const uint c8 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint dim8 = (uint)a.dim >> 3u;
    if (c8 >= dim8) return;
    const uint sk = (a.sk > 0) ? (uint)a.sk : 1u;
    const uint sid = blockIdx.y;
    const uint cnt = a.cnt[0];
    const uint k0 = (uint)((uint64_t)cnt * sid / sk);
    const uint k1 = (uint)((uint64_t)cnt * (sid + 1u) / sk);
    const int64_t d8 = dim8;
    const uint4* wt8 = (const uint4*)a.w;
    const uint32_t* idx = a.out_idx;
    const float* val = a.out_val;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float a4 = 0.f, a5 = 0.f, a6 = 0.f, a7 = 0.f;
    uint k = k0;
    for (; k + 1u < k1; k += 2u) {
        const uint r0 = idx[k];
        const uint r1 = idx[k + 1u];
        const float v0 = val[k];
        const float v1 = val[k + 1u];
        const uint4 w0 = __ldcs(wt8 + (int64_t)r0 * d8 + c8);
        const uint4 w1 = __ldcs(wt8 + (int64_t)r1 * d8 + c8);
        a0 = fmaf(__uint_as_float(w0.x << 16), v0, a0);
        a1 = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), v0, a1);
        a2 = fmaf(__uint_as_float(w0.y << 16), v0, a2);
        a3 = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), v0, a3);
        a4 = fmaf(__uint_as_float(w0.z << 16), v0, a4);
        a5 = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), v0, a5);
        a6 = fmaf(__uint_as_float(w0.w << 16), v0, a6);
        a7 = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), v0, a7);
        a0 = fmaf(__uint_as_float(w1.x << 16), v1, a0);
        a1 = fmaf(__uint_as_float(w1.x & 0xFFFF0000u), v1, a1);
        a2 = fmaf(__uint_as_float(w1.y << 16), v1, a2);
        a3 = fmaf(__uint_as_float(w1.y & 0xFFFF0000u), v1, a3);
        a4 = fmaf(__uint_as_float(w1.z << 16), v1, a4);
        a5 = fmaf(__uint_as_float(w1.z & 0xFFFF0000u), v1, a5);
        a6 = fmaf(__uint_as_float(w1.w << 16), v1, a6);
        a7 = fmaf(__uint_as_float(w1.w & 0xFFFF0000u), v1, a7);
    }
    if (k < k1) {
        const float v0 = val[k];
        const uint4 w0 = __ldcs(wt8 + (int64_t)idx[k] * d8 + c8);
        a0 = fmaf(__uint_as_float(w0.x << 16), v0, a0);
        a1 = fmaf(__uint_as_float(w0.x & 0xFFFF0000u), v0, a1);
        a2 = fmaf(__uint_as_float(w0.y << 16), v0, a2);
        a3 = fmaf(__uint_as_float(w0.y & 0xFFFF0000u), v0, a3);
        a4 = fmaf(__uint_as_float(w0.z << 16), v0, a4);
        a5 = fmaf(__uint_as_float(w0.z & 0xFFFF0000u), v0, a5);
        a6 = fmaf(__uint_as_float(w0.w << 16), v0, a6);
        a7 = fmaf(__uint_as_float(w0.w & 0xFFFF0000u), v0, a7);
    }
    float* dst = (sk == 1u) ? a.out : (a.part + (int64_t)sid * a.dim);
    *(float4*)(dst + (c8 << 3u))      = make_float4(a0, a1, a2, a3);
    *(float4*)(dst + (c8 << 3u) + 4u) = make_float4(a4, a5, a6, a7);
}

/// Vectorized `uint4` (`16` `int8` outputs/thread + `f16` block-32 scale)
/// `ReLU²`-sparse `ffn_down` GEMV for quantized checkpoints (`1.88x` less VRAM
/// and DRAM traffic than BF16 `down_t`). `grid = [ceil(dim/16 / 64), sk]`, `block = [64]`.
extern "C" __global__ __launch_bounds__(64, 8) void d2_ffn_down_sparse_q8(const __grid_constant__ Dory2SparseArgs a) {
    const uint c16 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint dim16 = (uint)a.dim >> 4u;
    if (c16 >= dim16) return;
    const uint sk = (a.sk > 0) ? (uint)a.sk : 1u;
    const uint sid = blockIdx.y;
    const uint cnt = a.cnt[0];
    const uint k0 = (uint)((uint64_t)cnt * sid / sk);
    const uint k1 = (uint)((uint64_t)cnt * (sid + 1u) / sk);
    const int64_t d16 = dim16;
    const int64_t d32 = dim16 >> 1;
    const uint b32 = c16 >> 1u;
    const uint4* w16 = (const uint4*)a.w;
    const uint16_t* wsc = a.w_scales;
    const uint32_t* idx = a.out_idx;
    const float* val = a.out_val;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.f;
    for (uint k = k0; k < k1; ++k) {
        const uint row = idx[k];
        const uint4 w = __ldcs(w16 + (int64_t)row * d16 + c16);
        const float d = __half2float(__ushort_as_half(wsc[(int64_t)row * d32 + b32]));
        const float sv = val[k] * d;
        const char4 c0 = *reinterpret_cast<const char4*>(&w.x);
        const char4 c1 = *reinterpret_cast<const char4*>(&w.y);
        const char4 c2 = *reinterpret_cast<const char4*>(&w.z);
        const char4 c3 = *reinterpret_cast<const char4*>(&w.w);
        acc[0]  = fmaf((float)c0.x, sv, acc[0]);  acc[1]  = fmaf((float)c0.y, sv, acc[1]);
        acc[2]  = fmaf((float)c0.z, sv, acc[2]);  acc[3]  = fmaf((float)c0.w, sv, acc[3]);
        acc[4]  = fmaf((float)c1.x, sv, acc[4]);  acc[5]  = fmaf((float)c1.y, sv, acc[5]);
        acc[6]  = fmaf((float)c1.z, sv, acc[6]);  acc[7]  = fmaf((float)c1.w, sv, acc[7]);
        acc[8]  = fmaf((float)c2.x, sv, acc[8]);  acc[9]  = fmaf((float)c2.y, sv, acc[9]);
        acc[10] = fmaf((float)c2.z, sv, acc[10]); acc[11] = fmaf((float)c2.w, sv, acc[11]);
        acc[12] = fmaf((float)c3.x, sv, acc[12]); acc[13] = fmaf((float)c3.y, sv, acc[13]);
        acc[14] = fmaf((float)c3.z, sv, acc[14]); acc[15] = fmaf((float)c3.w, sv, acc[15]);
    }
    float* dst = (sk == 1u) ? a.out : (a.part + (int64_t)sid * a.dim);
    float4* dst4 = (float4*)(dst + (c16 << 4u));
    dst4[0] = make_float4(acc[0],  acc[1],  acc[2],  acc[3]);
    dst4[1] = make_float4(acc[4],  acc[5],  acc[6],  acc[7]);
    dst4[2] = make_float4(acc[8],  acc[9],  acc[10], acc[11]);
    dst4[3] = make_float4(acc[12], acc[13], acc[14], acc[15]);
}

/// Sum the `sk` split-K partials of `d2_ffn_down_sparse` into `out [dim]` via `float4`.
LF_KERNEL(d2_sparse_reduce, Dory2SparseArgs) {
    const uint c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint dim4 = (uint)a.dim >> 2u;
    if (c4 >= dim4) return;
    const float4* p4 = (const float4*)a.part;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < a.sk; ++s) {
        const float4 v = p4[(int64_t)s * dim4 + c4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    ((float4*)a.out)[c4] = acc;
}

/// Vectorized `uint4` (`8` BF16s/lane) `out[n] = Σ_k w[n, k] * x[k]` with a raw
/// BF16 weight matrix and an F32 activation row (exact `bf16 x f32 -> f32`).
extern "C" __global__ __launch_bounds__(256, 2) void d2_bf16_gemv_f32x(const __grid_constant__ Dory2GemvArgs a) {
    const uint n = (uint)a.n;
    const uint k8 = (uint)a.k >> 3u;
    const uint wid = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint lane = (uint)threadIdx.x & 31u;
    if (wid >= n) return;
    const uint4* w8 = (const uint4*)(a.w + (int64_t)wid * a.k);
    const float4* x4 = (const float4*)a.x;
    float acc = 0.f;
    for (uint b = lane; b < k8; b += 32u) {
        const uint4 w = __ldcs(w8 + b);
        const float4 x0 = x4[b * 2u];
        const float4 x1 = x4[b * 2u + 1u];
        acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
        acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u), x0.y, acc);
        acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
        acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u), x0.w, acc);
        acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
        acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u), x1.y, acc);
        acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
        acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u), x1.w, acc);
    }
    acc = lf_warp_sum(acc);
    if (lane == 0u) a.out[wid] = acc;
}

/// Copy the `q` part of the fused QKV projection into a contiguous
/// `[rows, n_head * head_dim]` F32 buffer (`a.q` -> `a.out`), for the
/// Tensor-Core FlashAttention prefill kernel (`fl_attn_prefill_tc`).
LF_KERNEL(d2_q_pack, Dory2AttnArgs) {
    const uint row = blockIdx.x;
    const uint tid = (uint)threadIdx.x;
    const uint n = (uint)tid + (uint)blockIdx.y * (uint)blockDim.x;
    const uint qd = (uint)(a.n_head * a.head_dim);
    if (row >= (uint)a.rows) return;
    const float* src = a.q + (int64_t)row * a.q_stride;
    float* dst = a.out + (int64_t)row * qd;
    for (uint c = n; c < qd; c += (uint)blockDim.x * gridDim.y) dst[c] = src[c];
}
