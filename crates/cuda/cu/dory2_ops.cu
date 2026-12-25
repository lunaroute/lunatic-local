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
};
static_assert(sizeof(Dory2GdpArgs) == 176, "Dory2GdpArgs ABI mismatch");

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
};
static_assert(sizeof(Dory2AttnArgs) == 112, "Dory2AttnArgs ABI mismatch");

struct Dory2SparseArgs {
    const float* x;       // f32 [n_ff] (compact input)
    float* out;           // f32 [dim] (gemv output)
    uint32_t* out_idx; // u32 [n_ff] active indices
    float* out_val;    // f32 [n_ff] active values
    uint32_t* cnt;        // u32 [1] active count
    const bf16_t* w;      // bf16 [n_ff, dim] transposed `ffn_down`
    float* part;          // f32 [sk, dim] split-K partials
    int32_t dim;
    int32_t n_ff;
    int32_t sk;           // split-K over the active list (1 = direct write)
    int32_t pad;
};
static_assert(sizeof(Dory2SparseArgs) == 72, "Dory2SparseArgs ABI mismatch");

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

// Write one 8-element chunk: optional f32 value, BF16, and the `Q8_1_16`
// activation layout `QscLinear` reads (one `(d, d * sum16)` `float2` per 16
// elements; the amax of the enclosing 32-element block is shared by the four
// lanes that hold it). `off` is the flat element offset (multiple of 8); with
// `valid` false every store is skipped, but the warp shuffles still run so a
// partial block converges.
LF_DEV void d2_emit8(
    const float (&v)[8],
    int64_t off,
    bool valid,
    float* dst_f32,
    bf16_t* dst_bf16,
    int8_t* dst_q8,
    float2* dst_ds
) {
    bf16_t b[8];
    float f[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        b[i] = lf_tobf(v[i]);
        f[i] = lf_bf(b[i]);
    }
    if (valid && dst_f32) {
#pragma unroll
        for (int i = 0; i < 8; ++i) dst_f32[off + i] = v[i];
    }
    if (valid && dst_bf16) {
        uint4 p;
        p.x = (uint32_t)__bfloat16_as_ushort(b[0]) | ((uint32_t)__bfloat16_as_ushort(b[1]) << 16);
        p.y = (uint32_t)__bfloat16_as_ushort(b[2]) | ((uint32_t)__bfloat16_as_ushort(b[3]) << 16);
        p.z = (uint32_t)__bfloat16_as_ushort(b[4]) | ((uint32_t)__bfloat16_as_ushort(b[5]) << 16);
        p.w = (uint32_t)__bfloat16_as_ushort(b[6]) | ((uint32_t)__bfloat16_as_ushort(b[7]) << 16);
        *(uint4*)(dst_bf16 + off) = p;
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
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
    if (!(valid && dst_q8 && dst_ds)) return;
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
        float ss = 0.f;
        for (int it = 0; it < n_iter; ++it) {
            const int c = it * nthreads + tid;
            if (c < n_chunks) {
                const int64_t off = row_base + (int64_t)c * 8;
                const int64_t zoff = z_base + (int64_t)c * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float gv = a.x[off + i] * d2_silu(a.y[zoff + i]);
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
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float gv = a.x[off + i] * d2_silu(a.y[zoff + i]);
                    v[i] = gv * r * a.w[col + i];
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
                const int64_t off = base + (int64_t)c * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float v = a.x[off + i];
                    ss = fmaf(v, v, ss);
                }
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
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t j = col + i;
                    float y = a.x[off + i] * r * a.w[j];
                    if (cond) y = y * (1.f + a.w2[j]) + a.w3[j];
                    if (mix) y += a.y[off + i] * a.w4[j];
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
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sub = a.y ? a.y[off + i] : 0.f;
                    if (gate) sub *= 1.f + a.w[col + i];
                    v[i] = a.x[off + i] + sub;
                }
            } else if (a.op == D2_OP_RELU2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float t = fmaxf(a.x[off + i], 0.f);
                    v[i] = t * t;
                }
            } else if (a.op == D2_OP_SEAM_UPDATE) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t j = col + i;
                    const float s0 = a.y[off + i];
                    const float beta = d2_sigmoid(a.x[off + i] + a.w[j]) * a.w2[j];
                    v[i] = s0 + beta * (a.z[off + i] - s0);
                }
            } else if (a.op == D2_OP_SEAM_EXIT) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t j = col + i;
                    const float s0 = a.x[off + i];
                    const float s1 = a.y[off + i];
                    v[i] = s0 + (a.w[j] + a.prior) * (s1 - s0);
                }
            } else if (a.op == D2_OP_EMIT) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t j = col + i;
                    v[i] = a.x[off + i] * (a.w ? a.w[j] : 1.f);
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
    if (c < mv) {
        src = a.proj[0];
        stride = a.pstride[0];
        off = c;
    } else if (c < mv + mk) {
        src = a.proj[1];
        stride = a.pstride[1];
        off = c - mv;
    } else {
        src = a.proj[2];
        stride = a.pstride[2];
        off = c - mv - mk;
    }
    src += off;

    const float* w = a.conv_w + (int64_t)c * ker;
    float* tail = a.tail + c;
    float* out = a.conv + c;
    if (ker == 4) {
        const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        float h0 = tail[0], h1 = tail[cd], h2 = tail[2 * cd];
        for (int t = 0; t < a.rows; ++t) {
            const float xv = src[(int64_t)t * stride];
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
            const float xv = (p < hist) ? tail[p * cd] : src[(int64_t)(p - hist) * stride];
            acc += w[i] * xv;
        }
        out[(int64_t)t * cd] = d2_silu(acc);
    }
    for (int j = 0; j < hist; ++j) {
        const int p = a.rows + j;
        tail[j * cd] = (p < hist) ? tail[p * cd] : src[(int64_t)(p - hist) * stride];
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
    for (int h = tid; h < hv; h += nthreads) {
        dec[h] = expf(a.ssm_a[h] * d2_softplus(ap[h] + a.dt_bias[h]));
    }
    const int nb = m * hv;
    for (int j = tid; j < nb; j += nthreads) bet[j] = d2_sigmoid(bp[j]);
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
    a.kv_cache[base + in] = __half_as_ushort(__float2half_rn(a.k[(int64_t)t * a.k_stride + in]));
    a.kv_cache[base + a.n_kv * a.head_dim + in] =
        __half_as_ushort(__float2half_rn(a.v[(int64_t)t * a.v_stride + in]));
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
// `ReLU²`-sparse `ffn_down` for `M = 1` decode.
// ---------------------------------------------------------------------------

/// Compact the non-zeros of the f32 `ReLU²` MLP activation `x [n_ff]` into
/// `out_idx` / `out_val` (`bf16`) and write the active count to `cnt[0]`.
/// One CTA: every thread walks the same chunk boundaries.
LF_KERNEL(d2_sparse_compact, Dory2SparseArgs) {
    const uint n = (uint)a.n_ff;
    const uint tid = (uint)threadIdx.x;
    const uint lane = tid & 31u;
    const uint wid = tid >> 5u;
    const uint nwarps = (uint)(blockDim.x >> 5u);
    __shared__ uint wcnt[32];
    uint running = 0u;
    for (uint base = 0u; base < n; base += (uint)blockDim.x) {
        const uint i = base + tid;
        const float v = (i < n) ? a.x[i] : 0.f;
        const bool nz = (i < n) && (v > 0.f);
        const uint mask = __ballot_sync(0xffffffffu, nz);
        if (lane == 0u) wcnt[wid] = (uint)__popc(mask);
        __syncthreads();
        uint off = 0u;
        uint total = 0u;
        for (uint w = 0u; w < nwarps; ++w) {
            if (w < wid) off += wcnt[w];
            total += wcnt[w];
        }
        if (nz) {
            const uint pos = running + off + (uint)__popc(mask & ((1u << lane) - 1u));
            a.out_idx[pos] = i;
            a.out_val[pos] = v;
        }
        running += total;
        __syncthreads();
    }
    if (tid == 0u) a.cnt[0] = running;
}

/// `out[c] = Σ_{k active} w_t[row_k, c] * val_k`, `w_t` a transposed BF16
/// `ffn_down` (`[n_ff, dim]`). One thread per output channel, split-K over the
/// active list (`grid = [ceil(dim / 128), sk]`) with 4 active rows in flight so
/// the random row loads overlap; the active count is read from device memory so
/// a captured `M = 1` graph is valid.
LF_KERNEL(d2_ffn_down_sparse, Dory2SparseArgs) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (uint)a.dim) return;
    const uint sk = (a.sk > 0) ? (uint)a.sk : 1u;
    const uint sid = blockIdx.y;
    const uint cnt = a.cnt[0];
    const uint k0 = (uint)((uint64_t)cnt * sid / sk);
    const uint k1 = (uint)((uint64_t)cnt * (sid + 1u) / sk);
    const int64_t d = a.dim;
    const bf16_t* wt = a.w;
    const uint32_t* idx = a.out_idx;
    const float* val = a.out_val;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    uint k = k0;
    for (; k + 3u < k1; k += 4u) {
        const uint r0 = idx[k], r1 = idx[k + 1u], r2 = idx[k + 2u], r3 = idx[k + 3u];
        const bf16_t w0 = wt[(int64_t)r0 * d + c];
        const bf16_t w1 = wt[(int64_t)r1 * d + c];
        const bf16_t w2 = wt[(int64_t)r2 * d + c];
        const bf16_t w3 = wt[(int64_t)r3 * d + c];
        acc0 = fmaf(lf_bf(w0), val[k], acc0);
        acc1 = fmaf(lf_bf(w1), val[k + 1u], acc1);
        acc2 = fmaf(lf_bf(w2), val[k + 2u], acc2);
        acc3 = fmaf(lf_bf(w3), val[k + 3u], acc3);
    }
    for (; k < k1; ++k) {
        acc0 = fmaf(lf_bf(wt[(int64_t)idx[k] * d + c]), val[k], acc0);
    }
    const float acc = (acc0 + acc1) + (acc2 + acc3);
    if (sk == 1u) a.out[c] = acc;
    else a.part[(int64_t)sid * d + c] = acc;
}

/// Sum the `sk` split-K partials of `d2_ffn_down_sparse` into `out [dim]`.
LF_KERNEL(d2_sparse_reduce, Dory2SparseArgs) {
    const uint c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= (uint)a.dim) return;
    float acc = 0.f;
    for (int s = 0; s < a.sk; ++s) acc += a.part[(int64_t)s * a.dim + c];
    a.out[c] = acc;
}


/// `out[n] = Σ_k w[n, k] * x[k]` with a raw BF16 weight matrix and an F32
/// activation row (exact `bf16 × f32 -> f32`), one warp per output row.
LF_KERNEL(d2_bf16_gemv_f32x, Dory2GemvArgs) {
    const uint n = (uint)a.n;
    const uint kdim = (uint)a.k;
    const uint wid = blockIdx.x * (blockDim.x >> 5u) + (threadIdx.x >> 5u);
    const uint lane = (uint)threadIdx.x & 31u;
    if (wid >= n) return;
    const bf16_t* w = a.w + (int64_t)wid * kdim;
    float acc = 0.f;
    for (uint k = lane; k < kdim; k += 32u) acc = fmaf(lf_bf(w[k]), a.x[k], acc);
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
