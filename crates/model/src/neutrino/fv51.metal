#if !defined(NEUTRINO_NO_MPP) && (defined(OP_Expert) || defined(OP_Projection)) && __METAL_VERSION__ >= 400 && \
    defined(__HAVE_TENSOR__) && (LUNATIC_APPLE_FAMILY == 9 || (LUNATIC_APPLE_FAMILY >= 10 && defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX))
#define USE_MPP 1
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_simdgroup_matrix>
#include <metal_stdlib>
using namespace metal;
#ifndef VERIFY
#define VERIFY 1
#endif
#define ARG(T, N, I) device T *N [[buffer(I)]]
#define IN(T, N, I) device const T *N [[buffer(I)]]
#define PC(I) constant uint4 &p [[buffer(I)]]
#define GRID                                                                                                 \
    uint3 coord [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]],                         \
        uint3 tg [[threadgroup_position_in_grid]]
#define i coord.x
#define g tg.x
#define batch tg.y
// Fused expert decode reads the packed cyclic bitstream instead of expanded codes.
#if defined(NEUTRINO_FUSED)
#define NEU_TAIL_5 IN(uint4, meta, 5), PC(6)
#define NEU_TAIL_6 IN(uint4, meta, 6), PC(7)
#define NEU_TAIL_7 IN(uint4, meta, 7), PC(8)
#else
#define NEU_TAIL_5 PC(5)
#define NEU_TAIL_6 PC(6)
#define NEU_TAIL_7 PC(7)
#endif
constant uint stride = 4 * 2304;
constant uint D = 2304;
constant uint history_size = 48 * 6656 * 3;
// The low 16 bits count rows. The upper bits give the snapshot interval
// (one for verification, 64 for prompt edits, zero to skip snapshots).
// Slot zero already holds the final state.
inline void store_history(device float *h, float3 state) {
    h[0] = state.x;
    h[1] = state.y;
    h[2] = state.z;
}
inline void snapshot(device float *h, float3 state, uint row, uint flags) {
    uint interval = flags >> 16;
    if (interval && row + 1 < (flags & 65535) && (row + 1) % interval == 0)
        store_history(h + ((row + 1) / interval) * history_size, state);
}
constant float eps = 1e-6f;

inline float reduce_sum(float value, uint t, threadgroup float *scratch, uint n) {
    float a = simd_sum(value);
    if ((t & 31) == 0)
        scratch[t >> 5] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float b = simd_sum((t & 31) < (n >> 5) ? scratch[t & 31] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return b;
}

// Only the last group of an expert can be partial. A u16 slot is
// the token index times eight plus the rank of the selected expert.
constant uint route_limit = 32;
constant uint missing = 65535;
using RouteGroup = metal::array<ushort, 32>;
#if defined(OP_Gather)
// The first projection shares its input across the eight routes. The
// second has a distinct half-width input for each route. Pad to eight.

kernel void main0(IN(half4, x, 0), IN(RouteGroup, links, 1), ARG(half4, packed, 2), PC(3), GRID) {
    if (links[batch][0] == missing)
        return;
    uint slot = links[batch][g];
    if (slot == missing && g >= 8 && links[batch][g / 8 * 8] == missing)
        return;
    for (uint k = t; k < p.x; k += 128)
        packed[(batch * route_limit + g) * p.x + k] =
            slot == missing ? half4(0) : x[(slot / 8) * stride / 4 + (slot % 8) * p.y + k];
}
#endif
#if defined(OP_Projection) || defined(OP_Nf4) || defined(OP_Nf3) || defined(OP_DraftNf)
constexpr constant half nf4[16] = {-2.732589h, -2.069017h, -1.618046h, -1.256231h, -.942340h, -.656759h,
                                   -.388048h,  -.128395h,  .128395h,   .388048h,   .656759h,  .942340h,
                                   1.256231h,  1.618046h,  2.069017h,  2.732589h};
constant half nf3[8] = {-2.151946h, -1.343909h, -.756005h, -.245094h,
                        .245094h,   .756005h,   1.343909h, 2.151946h};
struct Pairs {
    half2 v[256];
    constexpr Pairs() : v{} {
        for (uint a = 0; a < 256; a++)
            v[a] = half2(nf4[a % 16], nf4[a / 16]);
    }
};
constant Pairs pairs = Pairs();
#endif
#if defined(OP_Expand)
// Expand the cyclic bitstream into one 16-bit code per four weights. Each
// 576-column tile is independent. A block holds 16 symbols for each of 32 rows.
kernel void main0(IN(uchar, src, 0), IN(uint4, meta, 1), ARG(ushort, dst, 2), PC(3), GRID) {
    uint lane = i % 32, j = (i / 32) % 144, tile = i / (32 * 144);
    uint expert = tile / (72 * p.x);
    uint4 m = meta[p.z ? 0 : expert];
    uint r = m[p.y], b = j / 16, k = j % 16;
    uint start = m[2 + p.y] + (p.z ? tile : tile % (72 * p.x)) * 576 * r;
    device const uchar *base = src + start;
    uint shift = k * r % 32;
    uint buf = 0;
    for (int q = -1; q <= 1; q++) {
        int bit = int((j % 16) * r) + q * 16;
        int block = int(b);
        if (bit < 0) {
            block = (block + 8) % 9;
            bit += 16 * r;
        }
        if (bit >= int(16 * r)) {
            block = (block + 1) % 9;
            bit -= 16 * r;
        }
        uint part = uint(bit) / 16;
        device const uchar *s = base + uint(block) * 64 * r;
        uint at;
        if (r == 8)
            at = lane * 16 + 2 * (part ^ 1);
        else if (part < 4)
            at = lane * 8 + 2 * (part ^ 1);
        else if (part == r - 1 && r % 2)
            at = (r - 1) * 64 + 2 * lane;
        else
            at = 256 + lane * 4 + 2 * ((part - 4) ^ 1);
        buf = (buf << 16) | uint(s[at]) | (uint(s[at + 1]) << 8);
        if (q == 0 && (shift % 16) + r <= 16)
            break;
    }
    ushort v = ushort(buf >> ((32 - ((shift % 16) + r)) % 16));
    v = ushort((v ^ (v >> 8)) * 34997u);
    v = ushort((v ^ (v >> 7)) * 56109u);
    uint dstIndex = ((i / 128) * 32 + lane) * 4 + (j % 4);
    ushort code = v ^ (v >> 9);
    dst[dstIndex] = (code & 1023) | ((code >> 14) << 10) | ((code & 15360) << 2);
}
#elif defined(OP_Expert) || defined(OP_Projection) || defined(OP_Tail) || defined(OP_ExpertSmall)
inline half4 decode(device const half4 *lut, ushort index) {
    half4 v = lut[index & 4095];
    return as_type<half4>(as_type<ushort4>(v) ^ ((ushort4(index) << ushort4(3, 2, 1, 0)) & ushort4(32768)));
}
#if defined(NEUTRINO_FUSED)
inline ushort fused_hash(ushort v) {
    v = ushort((v ^ (v >> 8)) * 34997u);
    v = ushort((v ^ (v >> 7)) * 56109u);
    ushort code = v ^ (v >> 9);
    return (code & 1023) | ((code >> 14) << 10) | ((code & 15360) << 2);
}
// Stream all 16 codes of one block `(tile, blk)` to `fn(j, code)` using coalesced
// vector loads specialized on the threadgroup-uniform `rate` (4..=8).
// Consuming each code inline avoids a 16-element register array and overlaps LUT
// load latency with the shift/hash arithmetic.
template <typename Fn>
inline void fused_block_apply(device const uchar *group_base, uint rate, uint lane, uint tile, uint blk,
                              Fn fn) {
    uint prev_blk = blk == 0 ? 8u : blk - 1u;
    device const uchar *tbase = group_base + tile * (576u * rate);
    device const uchar *s = tbase + blk * (64u * rate);
    device const uchar *sp = tbase + prev_blk * (64u * rate);
    if (rate == 4u) {
        uint2 p03 = *(device const uint2 *)(s + lane * 8u);
        uint st = *(device const ushort *)(sp + lane * 8u + 4u);
        uint w = p03.x;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            st = (st << 4) | (w >> 28);
            w <<= 4;
            fn(j, fused_hash(ushort(st)));
        }
        w = p03.y;
        #pragma unroll
        for (uint j = 8; j < 16; j++) {
            st = (st << 4) | (w >> 28);
            w <<= 4;
            fn(j, fused_hash(ushort(st)));
        }
    } else if (rate == 8u) {
        uint4 p07 = *(device const uint4 *)(s + lane * 16u);
        uint st = *(device const ushort *)(sp + lane * 16u + 12u);
        uint ws[4] = {p07.x, p07.y, p07.z, p07.w};
        #pragma unroll
        for (uint q = 0; q < 4; q++) {
            uint w = ws[q];
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                fn(q * 4 + j, fused_hash(ushort(st)));
            }
        }
    } else {
        uint2 p03 = *(device const uint2 *)(s + lane * 8u);
        ulong b0 = (ulong(p03.x) << 32) | ulong(p03.y);
        ulong b1;
        uint st;
        if (rate == 5u) {
            uint p4 = *(device const ushort *)(s + 256u + lane * 2u);
            st = *(device const ushort *)(sp + 256u + lane * 2u);
            b1 = (b0 << 40) | (ulong(p4) << 24);
        } else if (rate == 6u) {
            uint p45 = *(device const uint *)(s + 256u + lane * 4u);
            st = *(device const ushort *)(sp + 256u + lane * 4u);
            b1 = (b0 << 48) | (ulong(p45) << 16);
        } else {
            uint p45 = *(device const uint *)(s + 256u + lane * 4u);
            uint p6 = *(device const ushort *)(s + 384u + lane * 2u);
            st = *(device const ushort *)(sp + 384u + lane * 2u);
            b1 = (b0 << 56) | (ulong(p45) << 24) | (ulong(p6) << 8);
        }
        uint rsh = 64u - rate;
        #pragma unroll
        for (uint j = 0; j < 8; j++) {
            st = (st << rate) | uint(b0 >> rsh);
            b0 <<= rate;
            fn(j, fused_hash(ushort(st)));
        }
        #pragma unroll
        for (uint j = 8; j < 16; j++) {
            st = (st << rate) | uint(b1 >> rsh);
            b1 <<= rate;
            fn(j, fused_hash(ushort(st)));
        }
    }
}
// Decode either the first 8 (`hi == false`) or second 8 (`hi == true`) codes of a block,
// avoiding redundant hashing and loads in prefill `ExpertTile::unpack`.
inline void fused_half_block(device const uchar *group_base, uint rate, uint lane, uint tile, uint blk,
                             bool hi, device const half4 *lut, threadgroup half4 *dest) {
    device const uchar *tbase = group_base + tile * (576u * rate);
    device const uchar *s = tbase + blk * (64u * rate);
    if (rate == 4u) {
        if (!hi) {
            uint prev_blk = blk == 0 ? 8u : blk - 1u;
            uint w = *(device const uint *)(s + lane * 8u);
            uint st = *(device const ushort *)(tbase + prev_blk * (64u * rate) + lane * 8u + 4u);
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                st = (st << 4) | (w >> 28);
                w <<= 4;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        } else {
            uint2 p03 = *(device const uint2 *)(s + lane * 8u);
            uint st = p03.x & 0xFFFFu;
            uint w = p03.y;
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                st = (st << 4) | (w >> 28);
                w <<= 4;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        }
    } else if (rate == 8u) {
        if (!hi) {
            uint prev_blk = blk == 0 ? 8u : blk - 1u;
            uint2 p03 = *(device const uint2 *)(s + lane * 16u);
            uint st = *(device const ushort *)(tbase + prev_blk * (64u * rate) + lane * 16u + 12u);
            uint w = p03.x;
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
            w = p03.y;
            #pragma unroll
            for (uint j = 4; j < 8; j++) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        } else {
            uint4 p07 = *(device const uint4 *)(s + lane * 16u);
            uint st = p07.y & 0xFFFFu;
            uint w = p07.z;
            #pragma unroll
            for (uint j = 0; j < 4; j++) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
            w = p07.w;
            #pragma unroll
            for (uint j = 4; j < 8; j++) {
                st = (st << 8) | (w >> 24);
                w <<= 8;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        }
    } else {
        uint2 p03 = *(device const uint2 *)(s + lane * 8u);
        ulong b0 = (ulong(p03.x) << 32) | ulong(p03.y);
        uint rsh = 64u - rate;
        if (!hi) {
            uint prev_blk = blk == 0 ? 8u : blk - 1u;
            device const uchar *sp = tbase + prev_blk * (64u * rate);
            uint st = rate == 5u   ? *(device const ushort *)(sp + 256u + lane * 2u)
                      : rate == 6u ? *(device const ushort *)(sp + 256u + lane * 4u)
                                   : *(device const ushort *)(sp + 384u + lane * 2u);
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                st = (st << rate) | uint(b0 >> rsh);
                b0 <<= rate;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        } else {
            // Last 16 bits of the first 8 symbols are bits [8*rate - 16 .. 8*rate) of b0.
            uint st = uint(b0 >> (64u - 8u * rate));
            ulong b1;
            if (rate == 5u) {
                uint p4 = *(device const ushort *)(s + 256u + lane * 2u);
                b1 = (b0 << 40) | (ulong(p4) << 24);
            } else if (rate == 6u) {
                uint p45 = *(device const uint *)(s + 256u + lane * 4u);
                b1 = (b0 << 48) | (ulong(p45) << 16);
            } else {
                uint p45 = *(device const uint *)(s + 256u + lane * 4u);
                uint p6 = *(device const ushort *)(s + 384u + lane * 2u);
                b1 = (b0 << 56) | (ulong(p45) << 24) | (ulong(p6) << 8);
            }
            #pragma unroll
            for (uint j = 0; j < 8; j++) {
                st = (st << rate) | uint(b1 >> rsh);
                b1 <<= rate;
                dest[j] = decode(lut, fused_hash(ushort(st)));
            }
        }
    }
}
#endif
#if defined(OP_ExpertSmall)
// Register-direct expert projection for decode (SINGLE_TOKEN) and EAGLE3
// verification batches (route_limit = 4 via scalar uint links).
// Uses float4 dot products with FP32 accumulation across 8 SIMD K-splits (6 when fused).
#ifdef SINGLE_TOKEN
kernel void main0(IN(ushort4, w, 0), IN(half, sc, 1), IN(uint, ids, 2), IN(half4, x, 3), ARG(float, out, 4),
                  IN(half4, lut, 5), NEU_TAIL_6, GRID) {
#ifdef NEUTRINO_FUSED
    threadgroup float partial[192];
    uint slot = g / 72, group = g % 72, lane = t & 31, row = group * 32 + lane;
    uint expert = ids[slot], r = expert * D + row;
    uint n = p.x, kind = n == 288 ? 1u : 0u;
    uint xstep = kind ? 288u : 0u;
    device const half4 *v = x + slot * xstep;
    uint4 m = meta[expert];
    uint rate = m[kind];
    device const uchar *group_base =
        (device const uchar *)w + m[2 + kind] + group * (4u >> kind) * 576u * rate;
    uint n_blocks = n >> 4;
    float4 sum = 0.f;
    for (uint b = t >> 5; b < n_blocks; b += 6) {
        uint tile = (b * 7282u) >> 16;
        uint blk = b - tile * 9u;
        device const half4 *vb = v + (b << 4);
        fused_block_apply(group_base, rate, lane, tile, blk, [&](uint j, ushort code) {
            sum = fma(float4(decode(lut, code)), float4(vb[j]), sum);
        });
    }
    partial[t] = sum.x + sum.y + sum.z + sum.w;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        float total = 0.f;
        for (uint j = 0; j < 6; j++)
            total += partial[j * 32 + lane];
        out[slot * D + row] = (total * (1.f / 36.f)) * float(sc[r]);
    }
#else
    threadgroup float partial[256];
    uint slot = g / 72, row = (g % 72) * 32 + (t & 31);
    uint r = ids[slot] * D + row;
    uint n = p.x, lane = t & 31;
    uint xstep = n == 288 ? 288u : 0u;
    uint start = (r / 32) * n * 8 + lane;
    device const half4 *v = x + slot * xstep;
    float4 sum = 0.f;
#pragma unroll 3
    for (uint k = (t >> 5) * 4; k < n; k += 32) {
        ushort4 code = w[start + k * 8];
        float4 w0 = float4(decode(lut, code.x)), w1 = float4(decode(lut, code.y)),
               w2 = float4(decode(lut, code.z)), w3 = float4(decode(lut, code.w));
        sum += float4(dot(w0, float4(v[k])), dot(w1, float4(v[k + 1])), dot(w2, float4(v[k + 2])),
                      dot(w3, float4(v[k + 3])));
    }
    partial[t] = dot(sum, float4(1.f));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 32) {
        float total = 0.f;
        for (uint j = 0; j < 8; j++)
            total += partial[j * 32 + lane];
        out[slot * D + row] = (total * (1.f / 36.f)) * float(sc[r]);
    }
#endif
}
#else
template <uint N>
inline void small_routes(device const ushort4 *w, device const half4 *x, device const half4 *lut, uint4 slots,
                         uint start, uint t, uint4 p, threadgroup float (*partial)[256], uint expert, uint group,
                         device const uint4 *meta) {
    float4 sums[N] = {};
    uint n = p.x;
    uint xstep = n == 288 ? 288u : 0u;
#ifdef NEUTRINO_FUSED
    uint kind = n == 288 ? 1u : 0u, lane = t & 31;
    uint4 m = meta[expert];
    uint rate = m[kind];
    device const uchar *group_base =
        (device const uchar *)w + m[2 + kind] + group * (4u >> kind) * 576u * rate;
    uint n_blocks = n >> 4;
    for (uint b = t >> 5; b < n_blocks; b += 6) {
        uint tile = (b * 7282u) >> 16;
        uint blk = b - tile * 9u;
        uint k = b << 4;
        fused_block_apply(group_base, rate, lane, tile, blk, [&](uint j, ushort code) {
            float4 wj = float4(decode(lut, code));
            for (uint a = 0; a < N; a++) {
                uint s = slots[a];
                device const half4 *v = x + (s / 8) * (stride / 4) + (s % 8) * xstep + k + j;
                sums[a] = fma(wj, float4(*v), sums[a]);
            }
        });
    }
#else
#pragma unroll 3
    for (uint k = (t >> 5) * 4; k < n; k += 32) {
        ushort4 code = w[start + k * 8];
        float4 w0 = float4(decode(lut, code.x)), w1 = float4(decode(lut, code.y)),
               w2 = float4(decode(lut, code.z)), w3 = float4(decode(lut, code.w));
        for (uint a = 0; a < N; a++) {
            uint s = slots[a];
            device const half4 *v = x + (s / 8) * (stride / 4) + (s % 8) * xstep + k;
            sums[a] += float4(dot(w0, float4(v[0])), dot(w1, float4(v[1])), dot(w2, float4(v[2])),
                              dot(w3, float4(v[3])));
        }
    }
#endif
    for (uint a = 0; a < N; a++)
        partial[a][t] = dot(sums[a], float4(1.f));
}

kernel void main0(IN(ushort4, w, 0), IN(half, sc, 1), IN(uint, ids, 2), IN(half4, x, 3), ARG(float, out, 4),
                  IN(half4, lut, 5), IN(uint4, links, 6), NEU_TAIL_7, GRID) {
    uint4 slots = links[batch];
    if (slots.x == 0xffffffffu)
        return;
    uint lane = t & 31;
    uint expert = ids[slots.x], row = g * 32 + lane, r = expert * D + row;
    uint start = (r / 32) * p.x * 8 + lane;
    threadgroup float partial[4][256];
#ifdef NEUTRINO_FUSED
    device const uint4 *m = meta;
    constexpr uint splits = 6;
#else
    device const uint4 *m = nullptr;
    constexpr uint splits = 8;
#endif
    if (slots.y == 0xffffffffu)
        small_routes<1>(w, x, lut, slots, start, t, p, partial, expert, g, m);
    else if (slots.z == 0xffffffffu)
        small_routes<2>(w, x, lut, slots, start, t, p, partial, expert, g, m);
    else if (slots.w == 0xffffffffu)
        small_routes<3>(w, x, lut, slots, start, t, p, partial, expert, g, m);
    else
        small_routes<4>(w, x, lut, slots, start, t, p, partial, expert, g, m);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint a = t >> 5;
    if (a < 4 && slots[a] != 0xffffffffu) {
        float total = 0.f;
        for (uint j = 0; j < splits; j++)
            total += partial[a][j * 32 + lane];
        out[slots[a] * D + row] = (total * (1.f / 36.f)) * float(sc[r]);
    }
}
#endif
#elif defined(OP_Expert) || defined(OP_Projection)
// A SIMD group stages 1024 weights per step. Short NF4 projections
// split the 32 outputs across two SIMD groups. Larger projections
// split the input rows instead. Both paths accumulate in FP32.
#if defined(OP_Projection) && !defined(PROMPT_PROJECTION)
constexpr constant uint cols = 16;
#else
constexpr constant uint cols = 32;
#endif
constexpr constant uint depth = 1024 / cols;
template <uint TROWS, typename Tile>
inline void project(Tile tile, device half *input, uint pitch, uint width, uint lane,
                    threadgroup half *my_stage) {
#ifdef USE_MPP
    constexpr auto desc =
        mpp::tensor_ops::matmul2d_descriptor(int(TROWS), cols, depth, false, true, false,
                                             mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt0(
        my_stage, dextents<int32_t, 2>{depth, cols}, array<int32_t, 2>{1, depth});
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> bt1(
        my_stage + 1024u, dextents<int32_t, 2>{depth, cols}, array<int32_t, 2>{1, depth});
    auto b0 = bt0.template slice<depth, cols>(0, 0);
    auto b1 = bt1.template slice<depth, cols>(0, 0);

    auto a = tensor(input, dextents<int32_t, 2>{int(pitch), int(TROWS)}, array<int32_t, 2>{1, int(pitch)});
    auto aproto = a.template slice<depth, int(TROWS)>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(aproto), decltype(b0), float>();
    for (uint16_t j = 0; j < acc.get_capacity(); j++)
        if (acc.is_valid_element(j))
            acc[j] = 0.f;
#else
    simdgroup_float8x8 acc[TROWS / 8][cols / 8];
    for (uint u = 0; u < TROWS / 8; u++)
        for (uint v = 0; v < cols / 8; v++)
            acc[u][v] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
#endif
    for (uint k = 0; k < width; k += depth) {
        threadgroup half4 *dest = (threadgroup half4 *)my_stage + (k / depth % 2) * 256 +
                                  (lane % cols) * (depth / 4) + (lane / cols) * 8;
        tile.unpack(dest, k, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#ifdef USE_MPP
        auto aslice = a.template slice<depth, int(TROWS)>(int(k), 0);
        if (k / depth % 2 == 0)
            op.run(aslice, b0, acc);
        else
            op.run(aslice, b1, acc);
#else
        for (uint j = 0; j < depth; j += 8) {
            simdgroup_half8x8 rhs[cols / 8];
            for (uint v = 0; v < cols / 8; v++)
                simdgroup_load(rhs[v], my_stage + (k / depth % 2) * 1024 + v * 8 * depth + j, depth,
                               ulong2(0), true);
            for (uint u = 0; u < TROWS / 8; u++) {
                simdgroup_half8x8 lhs;
                simdgroup_load(lhs, input + u * 8 * pitch + k + j, pitch);
                for (uint v = 0; v < cols / 8; v++)
                    simdgroup_multiply_accumulate(acc[u][v], lhs, rhs[v], acc[u][v]);
            }
        }
#endif
    }
#ifdef USE_MPP
    for (uint16_t j = 0; j < acc.get_capacity(); j++)
        if (acc.is_valid_element(j)) {
            auto coords = acc.get_multidimensional_index(j);
            tile.store(uint(coords[1]), uint(coords[0]), acc[j]);
        }
#else
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *buf = (threadgroup float *)my_stage;
    for (uint u = 0; u < TROWS / 8; u++)
        for (uint v = 0; v < cols / 8; v++)
            simdgroup_store(acc[u][v], buf + u * 8 * cols + v * 8, cols);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = lane; j < TROWS * cols; j += 32)
        tile.store(j / cols, j % cols, buf[j]);
#endif
}
#ifdef OP_Projection
// The attention projections use one NF4 scale per 128 input columns.
// Decode the packed indices directly into the next weight tile.
struct AttentionTile {
    device const uint4 *src;
    device const half *sc;
    device float *out;
    void unpack(threadgroup half4 *dest, uint k, uint lane) const {
        uint4 u = src[k + (lane / cols) * 32 + lane % cols];
        half scale = sc[k / 128 * 32 + lane % cols];
        for (uint j = 0; j < 8; j++) {
            uint b = u[j / 2] >> ((j % 2) * 16);
            dest[j] = half4(pairs.v[b & 255], pairs.v[(b >> 8) & 255]) * scale;
        }
    }
    void store(uint row, uint col, float value) const {
        out[row * stride + col] = value;
    }
};
kernel void main0(IN(uint4, src, 0), IN(half, sc, 1), ARG(half, x, 2), ARG(float, y, 3), PC(4), GRID) {
#ifdef PROMPT_PROJECTION
    constexpr uint rows = 32;
    uint start = (batch * 2 + t / 32) * rows, offset = 0;
#else
    constexpr uint rows = 8;
    uint start = batch * rows, offset = t / 32 * cols;
#endif
    // Input and output have BATCH rows. Padding at the end of a tile
    // stays in scratch and cannot enter history or the KV cache.
    AttentionTile tile = {src + g * p.x * 128 + offset, sc + g * p.x * 32 + offset,
                          y + start * stride + g * 32 + offset};
    threadgroup half stage[4096];
    project<rows>(tile, x + start * stride + p.y * 4, stride, p.x * 128, t % 32, stage + t / 32 * 2048);
}
#else
struct ExpertTile {
    device const ushort4 *w;
    device const half *sc;
    device const half4 *lut;
    device float *out;
    RouteGroup slots;
#if defined(NEUTRINO_FUSED)
    device const uchar *group_base;
    uint rate;
#endif
    void unpack(threadgroup half4 *dest, uint k, uint lane) const {
#if defined(NEUTRINO_FUSED)
        uint b = k >> 6;
        uint tile = (b * 7282u) >> 16;
        uint blk = b - tile * 9u;
        fused_half_block(group_base, rate, lane, tile, blk, (k & 32u) != 0u, lut, dest);
#else
        for (uint q = 0; q < 2; q++) {
            ushort4 code = w[k * 2 + 32 * q + lane];
            for (uint j = 0; j < 4; j++)
                dest[q * 4 + j] = decode(lut, code[j]);
        }
#endif
    }
    void store(uint row, uint col, float value) const {
        uint slot = slots[row];
        if (slot != missing)
            out[slot * D + col] = value * (1.f / 36) * float(sc[col]);
    }
};
kernel void main0(IN(ushort4, w, 0), IN(half, sc, 1), IN(uint, ids, 2), ARG(half, x, 3), ARG(float, out, 4),
                  IN(half4, lut, 5), IN(RouteGroup, links, 6), NEU_TAIL_7, GRID) {
    RouteGroup slots = links[batch];
    if (slots[0] == missing)
        return;
    uint col = g * 64 + t / 32 * 32, expert = ids[slots[0]], r = expert * D + col;
#ifdef NEUTRINO_FUSED
    uint kind = p.x == 288 ? 1u : 0u;
    uint4 m = meta[expert];
    uint rate = m[kind];
    device const uchar *group_base =
        (device const uchar *)w + m[2 + kind] + (col >> 5) * (4u >> kind) * 576u * rate;
    ExpertTile tile = {w, sc + r, lut, out + col, slots, group_base, rate};
#else
    ExpertTile tile = {w + (r / 32) * p.x * 8, sc + r, lut, out + col, slots};
#endif
    uint width = p.x * 4;
    device half *input = x + batch * route_limit * width;
    threadgroup half stage[4096];
    threadgroup half *scratch = stage + t / 32 * 2048;
    if (slots[8] == missing)
        project<8>(tile, input, width, width, t % 32, scratch);
    else if (slots[16] == missing)
        project<16>(tile, input, width, width, t % 32, scratch);
#if !(defined(USE_MPP) && defined(LUNATIC_HAS_NAX) && LUNATIC_HAS_NAX)
    else if (slots[24] == missing)
        project<24>(tile, input, width, width, t % 32, scratch);
#endif
    else
        project<32>(tile, input, width, width, t % 32, scratch);
}
#endif
#else
// Each matrix packet is four consecutive four-weight codes of an output row.
kernel void main0(IN(ushort4, w, 0), IN(half, sc, 1), IN(uint, ids, 2), IN(half4, x, 3), ARG(float, out, 4),
                  IN(half4, lut, 5), PC(6), GRID) {
    x += batch * stride / 4;
    out += batch * 200058;
    threadgroup float partial[VERIFY][256];
    uint r = g * 32 + t % 32;
    uint n = p.x;
    device const half4 *v = x;
    uint lane = t % 32;
    uint start = (r / 32) * n * 32 + 4 * lane;
    float4 sum[VERIFY] = {};
#pragma unroll 3
    for (uint k = (t / 32) * 4; k < n; k += 4 * p.z) {
        ushort4 ptr = w[start / 4 + k * 8];
        half4 a = decode(lut, ptr[0]), b = decode(lut, ptr[1]), c = decode(lut, ptr[2]),
              d = decode(lut, ptr[3]);
        for (uint rr = 0; rr < VERIFY; rr++) {
            uint j = k + rr * stride / 4;
            sum[rr] += float4(dot(a, v[j]), dot(b, v[j + 1]), dot(c, v[j + 2]), dot(d, v[j + 3]));
        }
    }
    for (uint rr = 0; rr < VERIFY; rr++)
        partial[rr][t] = dot(sum[rr], float4(1.f / 36));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint rr = t / 32; rr < VERIFY; rr += p.z) {
        float total = 0;
        for (uint k = 0; k < p.z; k++)
            total += partial[rr][k * 32 + lane];
        out[rr * 200058 + p.w + g * 32 + lane] = total * float(sc[r]);
    }
}
#endif
#endif

#if defined(OP_Depth)
// A single group produces one depth query. Store a normalized copy of each
// completed block, so only the current residual needs normalization here.
kernel void main0(IN(float, cur, 0), IN(float, blocks, 1), IN(float, q, 2), ARG(float, out, 3), PC(4), GRID) {
    cur += batch * stride;
    blocks += batch * stride;
    out += batch * stride;
    threadgroup float scratch[8], scores[5];
    float ss = 0;
    for (uint j = t; j < D; j += 256)
        ss += cur[j] * cur[j];
    float scale = rsqrt(reduce_sum(ss, t, scratch, 256) / D + eps);
    if (p.z) {
        for (uint j = t; j < D; j += 256)
            out[p.z - 1 + j] = cur[j] * scale;
        return;
    }
    q += (p.y + g) * D;
    uint b = t / 32;
    if (b <= p.x) {
        float4 v = 0;
        device const float4 *state = (device const float4 *)(b == p.x ? cur : blocks + b * D);
        for (uint k = t % 32; k < D / 4; k += 32)
            v += ((device const float4 *)q)[k] * state[k];
        float s = simd_sum(dot(v, float4(1))) * (b == p.x ? scale : 1.f);
        if (t % 32 == 0)
            scores[b] = s / 48;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mx = scores[0];
    for (uint k = 1; k <= p.x; k++)
        mx = max(mx, scores[k]);
    float den = 0;
    float vals[9] = {};
    for (uint k = 0; k <= p.x; k++) {
        float w = exp(scores[k] - mx);
        den += w;
        for (uint a = 0; a < 9; a++) {
            uint j = t + 256 * a;
            vals[a] += w * (k == p.x ? cur[j] * scale : blocks[k * D + j]);
        }
    }
    for (uint a = 0; a < 9; a++)
        out[g * D + t + 256 * a] = vals[a] / den;
}
#elif defined(OP_Rotate)
// The up and down expert transforms use 256 and 128 columns respectively.
kernel void main0(IN(float, x, 0), IN(float, norm, 1), IN(float, signs, 2), IN(float, q, 3),
                  ARG(half, rot, 4), ARG(float, normed, 5), PC(6), GRID) {
    x += batch * (p.x == 128 ? 8 * D : stride);
    normed += batch * stride;
    rot += batch * stride;
    threadgroup float scratch[8], buf[256];
    bool down = p.x == 128;
    uint size = p.x, row = g / 9, k = g % 9;
    x += row * D;
    float scale = 1;
    if (!down) {
        float ss = 0;
        for (uint j = t; j < D; j += 256)
            ss += x[j] * x[j];
        scale = rsqrt(reduce_sum(ss, t, scratch, 256) / D + eps);
    }
    float v = 0;
    for (uint h = 0; h < 9; h++) {
        uint j = h * size + t;
        float a = x[j];
        if (down)
            a = 100 * tanh(a * .25f) * tanh(x[j + 1152] * .04f) / (1 + exp(-a));
        else {
            a *= scale * norm[j + (p.y ? row * D : 0)];
            if (h == k)
                normed[j + row * D] = a;
        }
        v += a * signs[j] * q[k * 9 + h];
    }
    for (uint s = 1; s < 32; s *= 2)
        v = simd_shuffle_xor(v, s) + ((t & s) ? -v : v);
    for (uint s = 32; s < size; s *= 2) {
        buf[t] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        v = buf[t ^ s] + ((t & s) ? -v : v);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    rot[i] = half(v * rsqrt(float(size)));
}
#elif defined(OP_RotateOutput)
kernel void main0(IN(float, x, 0), IN(float, sg, 1), IN(float, Q, 2), ARG(half, y, 3), PC(4), GRID) {
    x += batch * stride;
    y += batch * stride;
    threadgroup float tmp[256];
    float a[4];
    for (uint h = 0; h < 4; h++) {
        uint z = t + h * 256;
        float v = 0;
        for (uint b = 0; b < 3; b++)
            v += Q[3 * g + b] * sg[b * 1024 + z] * x[b * 1024 + z];
        for (uint s = 1; s < 32; s *= 2)
            v = simd_shuffle_xor(v, s) + ((t & s) ? -v : v);
        for (uint s = 32; s < 256; s *= 2) {
            tmp[t] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            v = tmp[t ^ s] + ((t & s) ? -v : v);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        a[h] = v;
    }
    for (uint h = 0; h < 4; h++) {
        float v =
            a[0] + ((h & 1) ? -a[1] : a[1]) + ((h & 2) ? -a[2] : a[2]) + ((h == 1 || h == 2) ? -a[3] : a[3]);
        y[g * 1024 + h * 256 + t] = half(v / 32);
    }
}
#elif defined(OP_Nf4) || defined(OP_Nf3) || defined(OP_DraftNf)
// Each SIMD group computes a disjoint subset of the 128-column groups.

kernel void main0(IN(uint4, src, 0), IN(half, sc, 1), IN(half4, x, 2), ARG(float, y, 3), PC(4), GRID) {
    x += batch * VERIFY * stride / 4;
    y += batch * VERIFY * (p.w == 1 ? 200058 : stride);
    threadgroup float partial[VERIFY][256];
    uint lane = t % 32, split = t / 32;
    float sum[VERIFY] = {};
    uint groupsPerSplit = p.x == 72 ? 9 : 3;
    for (uint j = split * groupsPerSplit; j < (split + 1) * groupsPerSplit; j++) {
        uint group = g * p.x + j;
        float4 dots[VERIFY] = {};
#if defined(OP_Nf4) || defined(OP_DraftNf)
        half scale = sc[group * 32 + lane];
        for (uint w = 0; w < 4; w++) {
            uint4 u = src[group * 128 + w * 32 + lane];
#if VERIFY == 8
#pragma unroll 2
#endif
            for (uint k = 0; k < 8; k++) {
                uint b = u[k / 2] >> ((k % 2) * 16);
                float4 wt = float4(half4(pairs.v[b & 255], pairs.v[(b >> 8) & 255]) * scale);
                for (uint r = 0; r < VERIFY; r++)
                    dots[r] += wt * float4(x[r * stride / 4 + p.y + j * 32 + w * 8 + k]);
            }
        }
        for (uint r = 0; r < VERIFY; r++)
            sum[r] += dot(dots[r], float4(1.f));
#else
        uint4 high = src[group * 96 + 64 + lane];
        for (uint w = 0; w < 2; w++) {
            uint4 low = src[group * 96 + w * 32 + lane];
            for (uint k = 0; k < 16; k++) {
                uint b = low[k / 4] >> (8 * (k % 4)), h = high[w * 2 + k / 8] >> (4 * (k % 8));
                float4 wt = float4(half4(nf3[(b & 3) | ((h << 2) & 4)], nf3[((b >> 2) & 3) | ((h << 1) & 4)],
                                         nf3[((b >> 4) & 3) | (h & 4)], nf3[((b >> 6) & 3) | ((h >> 1) & 4)]));
                for (uint r = 0; r < VERIFY; r++)
                    dots[r] += wt * float4(x[r * stride / 4 + j * 32 + w * 16 + k]);
            }
        }
        for (uint r = 0; r < VERIFY; r++)
            sum[r] += dot(dots[r], float4(float(sc[group * 32 + lane])));
#endif
    }
    for (uint r = 0; r < VERIFY; r++)
        partial[r][t] = sum[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = t / 32; r < VERIFY; r += p.x / groupsPerSplit) {
        float total = 0;
        for (uint b = 0; b < p.x / groupsPerSplit; b++)
            total += partial[r][b * 32 + lane];
        y[r * (p.w == 1 ? 200058 : stride) + p.z + g * 32 + lane] = total;
    }
}
#elif defined(OP_Dense)
// FP16 small projections. One threadgroup per output row; batches VERIFY rows per weight load.
kernel void main0(IN(half4, w, 0), IN(float4, x, 1), ARG(float, y, 2), PC(3), GRID) {
    x += batch * VERIFY * stride / 4;
    uint ystride = p.w == 1 ? 200058 : stride;
    y += batch * VERIFY * ystride;
    threadgroup float scratch[8];
    float4 v[VERIFY] = {};
    for (uint k = t; k < p.x; k += 256) {
        float4 wt = float4(w[g * p.x + k]);
        for (uint r = 0; r < VERIFY; r++)
            v[r] += wt * x[r * stride / 4 + p.y + k];
    }
    for (uint r = 0; r < VERIFY; r++) {
        float total = reduce_sum(dot(v[r], float4(1)), t, scratch, 256);
        if (!t)
            y[r * ystride + p.z + g] = total;
    }
}
#elif defined(OP_Route)
kernel void main0(IN(float, score, 0), IN(float, bias, 1), ARG(uint, ids, 2), ARG(float, rw, 3), PC(4),
                  GRID) {
    score += batch * stride;
    ids += batch * 8;
    rw += batch * 8;
    float4 a, b;
    for (uint k = 0; k < 4; k++) {
        a[k] = 1 / (1 + exp(-score[t + 32 * k]));
        b[k] = a[k] + bias[p.x * 128 + t + 32 * k];
    }
    float s = 0;
    for (uint j = 0; j < 8; j++) {
        float mx = simd_max(max(max(b.x, b.y), max(b.z, b.w)));
        uint id = 128;
        for (uint k = 0; k < 4; k++)
            if (b[k] == mx)
                id = min(id, t + 32 * k);
        id = simd_min(id);
        float prob = simd_broadcast(a[min(id / 32, 3u)], id % 32);
        if (t == 0) {
            ids[j] = min(id, 127u);
            rw[j] = prob;
        }
        if (id % 32 == t)
            b[min(id / 32, 3u)] = -INFINITY;
        s += prob;
    }
    if (t == 0)
        for (uint j = 0; j < 8; j++)
            rw[j] *= 8 / (s + 1e-20f);
}
#elif defined(OP_Residual)
// Each block owns CONV_ROWS outputs. Later blocks read three preceding
// inputs directly, so only block zero touches the live history. The
// checkpoint slots are disjoint and store the last three raw inputs.
inline float residual_input(device const float *x, device const float *rw, uint j, uint row, uint mixed) {
    if (!mixed)
        return x[row * stride + j];
    float v = 0;
    for (uint k = 0; k < 8; k++)
        v += x[(row * 8 + k) * D + j] * rw[row * 8 + k];
    return v;
}
kernel void main0(IN(float, x, 0), IN(float, rw, 1), IN(float4, w, 2), ARG(float, history, 3),
                  IN(float, res, 4), ARG(float, out, 5), PC(6), GRID) {
    uint n = p.w & 65535, start = batch * CONV_ROWS;
    device float *h = history + p.y + i * 3;
    float3 state;
    for (uint j = 0; j < 3; j++)
        state[j] = start ? residual_input(x, rw, i, start - 3 + j, p.x) : h[j];
    for (uint row = start; row < min(n, start + CONV_ROWS); row++) {
        float v = residual_input(x, rw, i, row, p.x);
        float4 tap = float4(state, v);
        state = tap.yzw;
        snapshot(h, state, row, p.w);
        out[row * stride + i] = (v + dot(tap, w[i])) * rsqrt(5.f) + (p.z ? res[row * stride + i] : 0.f);
    }
    if (!start) {
        if (n > CONV_ROWS)
            for (uint j = 0; j < 3; j++)
                state[j] = residual_input(x, rw, i, n - 3 + j, p.x);
        store_history(h, state);
    }
}
#endif
#if defined(OP_UpdateKv)
// K/V short convolution and normalization. All time-dependent state lives
// in the logical visit, independently of the shared physical weight index.
kernel void main0(IN(float, k, 0), IN(float, v, 1), IN(float, kw, 2), IN(float, vw, 3), IN(float, dyn, 4),
                  ARG(float, hist, 5), ARG(half, kv, 6), IN(uint, pos, 7), PC(8), GRID) {
    threadgroup float scratch[4];
    uint n = p.w & 65535, start = batch * CONV_ROWS;
    device float *h = hist + p.x + 3 * i;
    uint j = i % 1024;
    bool val = i >= 1024;
    device const float *input = (val ? v : k) + j;
    device const float *w = val ? vw : kw;
    float3 state;
    for (uint l = 0; l < 3; l++)
        state[l] = start ? input[(start - 3 + l) * stride] : h[l];
    for (uint row = start; row < min(n, start + CONV_ROWS); row++) {
        float a = input[row * stride];
        float4 tap = float4(state, a);
        state = tap.yzw;
        snapshot(h, state, row, p.w);
        if (p.y) {
            float4 u;
            for (uint l = 0; l < 4; l++)
                u[l] = w[(3 - l) * 1024 + j] + dyn[row * stride + 24 + g * 4 + 3 - l];
            a = (a + dot(tap, u)) / 3.f;
        } else {
            a = (a + dot(tap, ((device const float4 *)w)[j])) * rsqrt(5.f);
        }
        float ss = reduce_sum(a * a, t, scratch, 128);
        a *= val ? rsqrt(ss / 128 + eps) : min(1.f, sqrt(512.f / max(ss, eps)));
        kv[((*pos + row) % p.z) * 2048 + i] = half(a);
    }
    if (!start) {
        if (n > CONV_ROWS)
            for (uint l = 0; l < 3; l++)
                state[l] = input[(n - 3 + l) * stride];
        store_history(h, state);
    }
}
#elif defined(OP_Attention)
// Online softmax includes a zero-valued sink. Relative bias has 16 channels.
kernel void main0(IN(float, q, 0), IN(float, rel, 1), IN(float, gate, 2), IN(float, extra, 3),
                  IN(float, qscale, 4), IN(float, rscale, 5), IN(float, rproj, 6), IN(half, cache, 7),
                  IN(uint, pos, 8), ARG(float, y, 9), PC(10), GRID) {
    q += batch * stride;
    rel += batch * stride;
    gate += batch * stride;
    extra += batch * stride;
    y += batch * stride;
    // Four SIMD groups split history by position. Lanes handle four channels each.
    uint lane = t % 32, part = t / 32;
    // Each KV head serves three query heads. In prefill there are enough
    // rows to keep the GPU busy while one group handles all three queries.
#ifdef GROUPED_QUERY
    constexpr uint heads = 3;
#else
    constexpr uint heads = 1;
#endif
    uint first = g * heads;
    uint base = first / 3 * 32 + lane;
    uint n = min(*pos + batch + 1, p.y ? p.x : 1024u);
    float tau = p.y ? 1 + .1f * log(max(1.f, float(*pos + batch + 1) / 8192)) : 1;
    float4 a[heads], value[heads] = {};
    float rv[heads], den[heads], mx[heads] = {}, bias[heads];
    for (uint h = 0; h < heads; h++) {
        uint head = first + h, j = head * 32 + lane;
        a[h] = ((device const float4 *)q)[j] * ((device const float4 *)qscale)[j];
        a[h] *= tau * min(1.f, sqrt(512.f / max(simd_sum(dot(a[h], a[h])), eps))) * rsqrt(128.f);
        rv[h] = lane < 16 ? rel[head * 16 + lane] * rscale[head * 16 + lane] : 0;
        rv[h] *= tau * min(1.f, sqrt(64.f / max(simd_sum(rv[h] * rv[h]), eps)));
        den[h] = part == 0 ? 1 : 0;
        bias[h] = extra[head];
    }
    device const half4 *kv = (device const half4 *)cache;
    // Each partition walks backwards by four rows. Wrap once per ring
    // crossing instead of dividing by the ring size on every cache read.
    uint cursor = (*pos + batch + p.x - part) % p.x;
    for (uint d = part; d < n; d += 4) {
        uint row = cursor * 512 + base;
        cursor = (cursor < 4 ? cursor + p.x : cursor) - 4;
        float4 key = float4(kv[row]), val = float4(kv[row + 256]);
        for (uint h = 0; h < heads; h++) {
            // Keep the relative bias product inside the conditional. Moving
            // it into the dot-product sum changes rounding on Apple GPUs.
            float z = lane < 16 && d < 1024 ? rv[h] * rproj[lane * 1024 + d] : 0;
            float s = simd_sum(dot(a[h], key) + z) - bias[h];
            float m = max(mx[h], s), v0 = exp(mx[h] - m), v1 = exp(s - m);
            value[h] = value[h] * v0 + v1 * val;
            den[h] = den[h] * v0 + v1;
            mx[h] = m;
        }
    }
    threadgroup float4 sums[heads][128];
    threadgroup float2 factor[heads][4];
    for (uint h = 0; h < heads; h++) {
        sums[h][t] = value[h];
        if (!lane)
            factor[h][part] = float2(mx[h], den[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One SIMD group per head combines the four history partitions.
    if (part < heads) {
        uint j = (first + part) * 32 + lane;
        threadgroup float2 *f = factor[part];
        float m = max(max(f[0].x, f[1].x), max(f[2].x, f[3].x));
        float4 result = 0;
        float total = 0;
        for (uint k = 0; k < 4; k++) {
            float z = exp(f[k].x - m);
            result += z * sums[part][lane + 32 * k];
            total += z * f[k].y;
        }
        ((device float4 *)y)[j] = result / total / (1 + exp(-((device const float4 *)gate)[j]));
    }
}
#elif defined(OP_AttentionPrefill)
// Matrix-core simdgroup_half8x8 FlashAttention-2 for prefill (BR=32, BC=32, HD=128, 256 threads = 8 SGs).
// Preserves per-row tau scaling, relative bias (skipped when d >= 1024), zero-valued sink, local ring wrap,
// and output sigmoid gate. Dispatch: (24 query heads, ceil(n / 32), 1).
kernel void main0(IN(float, q, 0), IN(float, rel, 1), IN(float, gate, 2), IN(float, extra, 3),
                  IN(float, qscale, 4), IN(float, rscale, 5), IN(float, rproj, 6), IN(half, cache, 7),
                  IN(uint, pos, 8), ARG(float, y, 9), PC(10), GRID) {
    constexpr uint BR  = 32u;
    constexpr uint BC  = 32u;
    constexpr uint SD  = 66u;   // 64 half2 + 2 pad
    constexpr uint SDH = 132u;  // 128 half + 4 pad
    constexpr uint SCH = 36u;   // 32 half + 4 pad
    constexpr uint SCF = 34u;   // 32 float + 2 pad

    threadgroup half2 sh_q[BR * SD];
    threadgroup half2 sh_kv[BC * SD];
    threadgroup float sh_s[BR * SCF];
    threadgroup half  sh_ph[BR * SCH];
    threadgroup float sh_r[BR * 16u];
    threadgroup float sh_bias[BR];
    threadgroup float sh_m[BR];
    threadgroup float sh_l[BR];
    threadgroup float sh_alpha[BR];

    threadgroup half*  sh_qh  = reinterpret_cast<threadgroup half*>(sh_q);
    threadgroup half*  sh_kvh = reinterpret_cast<threadgroup half*>(sh_kv);

    uint n_rows = p.w;
    uint q_start = batch * BR;
    if (q_start >= n_rows)
        return;
    uint q_len = min(BR, n_rows - q_start);
    uint head = g;
    uint kvh = head / 3u;
    uint lane = t & 31u;
    uint sg = t >> 5u;
    uint base_pos = *pos;
    uint ring = p.x;
    uint is_global = p.y;
    uint max_win = is_global ? ring : 1024u;

    device const float4* q4 = reinterpret_cast<device const float4*>(q);
    device const float4* qs4 = reinterpret_cast<device const float4*>(qscale);
    device const uint* kv_u = reinterpret_cast<device const uint*>(cache);
    float4 qs_lane = qs4[head * 32u + lane];
    float rs_lane = lane < 16u ? rscale[head * 16u + lane] : 0.f;

    for (uint r = sg; r < BR; r += 8u) {
        uint dst = r * SD;
        if (r < q_len) {
            uint qr = q_start + r;
            uint q_pos = base_pos + qr;
            float tau = is_global ? 1.f + .1f * log(max(1.f, float(q_pos + 1u) / 8192.f)) : 1.f;
            float4 qv = q4[qr * (stride / 4u) + head * 32u + lane] * qs_lane;
            float q_norm = tau * min(1.f, sqrt(512.f / max(simd_sum(dot(qv, qv)), eps))) * rsqrt(128.f);
            qv *= q_norm;
            sh_q[dst + lane * 2u + 0u] = half2(qv.x, qv.y);
            sh_q[dst + lane * 2u + 1u] = half2(qv.z, qv.w);
            float rvv = lane < 16u ? rel[qr * stride + head * 16u + lane] * rs_lane : 0.f;
            float r_norm = tau * min(1.f, sqrt(64.f / max(simd_sum(rvv * rvv), eps)));
            if (lane < 16u)
                sh_r[r * 16u + lane] = rvv * r_norm;
            if (lane == 0u)
                sh_bias[r] = extra[qr * stride + head];
        } else {
            sh_q[dst + lane * 2u + 0u] = half2(0.0h);
            sh_q[dst + lane * 2u + 1u] = half2(0.0h);
            if (lane < 16u)
                sh_r[r * 16u + lane] = 0.f;
            if (lane == 0u)
                sh_bias[r] = 0.f;
        }
    }
    if (t < BR) {
        sh_m[t] = 0.f;
        sh_l[t] = 1.f;
        sh_alpha[t] = 1.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_m = sg & 3u;
    uint sg_d = sg >> 2u;
    uint r0 = sg_m * 8u;
    uint d0 = sg_d * 64u;

    simdgroup_float8x8 o_reg[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j)
        o_reg[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint q_min_pos = base_pos + q_start;
    uint q_max_pos = base_pos + q_start + q_len - 1u;
    uint k_min = q_min_pos >= (max_win - 1u) ? q_min_pos - (max_win - 1u) : 0u;
    uint k_end = q_max_pos + 1u;

    for (uint k_start = k_min; k_start < k_end; k_start += BC) {
        uint k_len = min(BC, k_end - k_start);
        for (uint c = sg; c < BC; c += 8u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint k_phys = (k_start + c) % ring;
                uint kb = k_phys * 1024u + kvh * 64u;
                sh_kv[dst + lane]       = as_type<half2>(kv_u[kb + lane]);
                sh_kv[dst + 32u + lane] = as_type<half2>(kv_u[kb + 32u + lane]);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            uint c0 = sg_d * 16u;
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint ks = 0u; ks < 16u; ++ks) {
                simdgroup_half8x8 ma, mb0, mb1;
                simdgroup_load(ma,  sh_qh + r0 * SDH + ks * 8u,         SDH, ulong2(0, 0), false);
                simdgroup_load(mb0, sh_kvh + (c0 + 0u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_load(mb1, sh_kvh + (c0 + 8u) * SDH + ks * 8u, SDH, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, ma, mb0, s0);
                simdgroup_multiply_accumulate(s1, ma, mb1, s1);
            }
            simdgroup_store(s0, sh_s + r0 * SCF + c0 + 0u, SCF, ulong2(0, 0), false);
            simdgroup_store(s1, sh_s + r0 * SCF + c0 + 8u, SCF, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_rproj = q_min_pos < (k_start + k_len - 1u + 1024u);
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            uint r = sg * 4u + rr;
            uint q_pos = q_min_pos + r;
            uint k_pos = k_start + lane;
            bool keep = (r < q_len) && (lane < k_len) && (k_pos <= q_pos) && (q_pos - k_pos < max_win);
            float s = -3.4e38f;
            if (keep) {
                s = sh_s[r * SCF + lane];
                uint d = q_pos - k_pos;
                if (need_rproj && d < 1024u) {
                    float z = 0.f;
                    #pragma unroll
                    for (uint ch = 0u; ch < 16u; ++ch)
                        z += sh_r[r * 16u + ch] * rproj[ch * 1024u + d];
                    s += z;
                }
                s -= sh_bias[r];
            }
            float m_blk = simd_max(s);
            float m_old = sh_m[r];
            if (m_blk > -1e30f) {
                float m_new = max(m_old, m_blk);
                float alpha = exp(m_old - m_new);
                float pv = keep ? exp(s - m_new) : 0.f;
                float l_blk = simd_sum(pv);
                sh_ph[r * SCH + lane] = half(pv);
                if (lane == 0u) {
                    sh_alpha[r] = alpha;
                    sh_l[r] = sh_l[r] * alpha + l_blk;
                    sh_m[r] = m_new;
                }
            } else {
                sh_ph[r * SCH + lane] = 0.0h;
                if (lane == 0u)
                    sh_alpha[r] = 1.f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = sg; c < BC; c += 8u) {
            uint dst = c * SD;
            if (c < k_len) {
                uint k_phys = (k_start + c) % ring;
                uint vb = k_phys * 1024u + 512u + kvh * 64u;
                sh_kv[dst + lane]       = as_type<half2>(kv_u[vb + lane]);
                sh_kv[dst + 32u + lane] = as_type<half2>(kv_u[vb + 32u + lane]);
            } else {
                sh_kv[dst + lane]       = half2(0.0h);
                sh_kv[dst + 32u + lane] = half2(0.0h);
            }
        }
        {
            uint blk_m = t >> 6u;
            uint sub64 = t & 63u;
            uint dr = sub64 >> 3u, dc = sub64 & 7u;
            sh_s[t] = (dr == dc) ? sh_alpha[blk_m * 8u + dr] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dmat;
        simdgroup_load(dmat, sh_s + sg_m * 64u, 8u, ulong2(0, 0), false);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j)
            simdgroup_multiply(o_reg[j], dmat, o_reg[j]);
        #pragma unroll
        for (uint ks = 0u; ks < 4u; ++ks) {
            simdgroup_half8x8 ma;
            simdgroup_load(ma, sh_ph + r0 * SCH + ks * 8u, SCH, ulong2(0, 0), false);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                simdgroup_half8x8 mb;
                simdgroup_load(mb, sh_kvh + (ks * 8u) * SDH + d0 + j * 8u, SDH, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_reg[j], ma, mb, o_reg[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_stg = reinterpret_cast<threadgroup float*>(sh_kv) + sg * 64u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        simdgroup_store(o_reg[j], sg_stg, 8u, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r_sub = lane >> 2u;
        uint p2    = lane & 3u;
        uint r     = r0 + r_sub;
        if (r < q_len) {
            uint idx = (q_start + r) * stride + head * 128u + d0 + j * 8u + p2 * 2u;
            float inv_l = 1.f / sh_l[r];
            float v0 = (sg_stg[r_sub * 8u + p2 * 2u + 0u] * inv_l) / (1.f + exp(-gate[idx + 0u]));
            float v1 = (sg_stg[r_sub * 8u + p2 * 2u + 1u] * inv_l) / (1.f + exp(-gate[idx + 1u]));
            y[idx + 0u] = v0;
            y[idx + 1u] = v1;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#elif defined(OP_DenseFloat)
kernel void main0(IN(float4, w, 0), IN(float4, x, 1), ARG(float, y, 2), PC(3), GRID) {
    x += batch * VERIFY * stride / 4;
    y += batch * VERIFY * stride;
    threadgroup float scratch[8];
    float4 v[VERIFY] = {};
    for (uint k = t; k < p.x; k += 256) {
        float4 wt = w[g * p.x + k];
        for (uint r = 0; r < VERIFY; r++)
            v[r] += wt * x[r * stride / 4 + p.y + k];
    }
    for (uint r = 0; r < VERIFY; r++) {
        float total = reduce_sum(dot(v[r], float4(1)), t, scratch, 256);
        if (!t)
            y[r * stride + p.z + g] = total;
    }
}
#elif defined(OP_NormalizePair)
// Message gating takes unit RMS inputs to the low-rank projection.
kernel void main0(IN(float, a, 0), IN(float, b, 1), ARG(float, z, 2), PC(3), GRID) {
    a += batch * stride;
    b += batch * stride;
    z += batch * stride;
    threadgroup float scratch[8];
    uint side = g + p.z;
    device const float *x = (side ? b + p.y * D : a + p.x * D);
    float ss = 0;
    for (uint j = t; j < D; j += 256)
        ss += x[j] * x[j];
    float r = rsqrt(reduce_sum(ss, t, scratch, 256) / D + eps);
    for (uint j = t; j < D; j += 256)
        z[side * D + j] = x[j] * r;
}
#elif defined(OP_Unpermute)
kernel void main0(IN(float, logits, 0), IN(uint, perm, 1), ARG(float, result, 2), ARG(uint2, candidates, 3),
                  PC(4), GRID) {
    // Retain full logits for sampling. Greedy decode and verify only read the SIMD winners.
    logits += batch * 200058;
    candidates += batch * 6256;
    float score = -INFINITY;
    if (i < 200058) {
        score = 30 * tanh(logits[perm[i]] / 30.f);
#ifndef GREEDY_VERIFY
        if (batch == 0)
            result[i] = score;
#endif
    }
    float best = simd_max(score);
    uint id = simd_min(score == best ? i : 0xffffffffu);
    if (t % 32 == 0)
        candidates[i / 32] = uint2(as_type<uint>(best), id);
}
#endif
#if defined(OP_Copy)
kernel void main0(IN(float, src, 0), ARG(float, dst, 1), PC(2), GRID) {
    src += batch * stride;
    dst += batch * stride;
    dst[i] = src[p.x + i];
}
#endif
#if defined(OP_KvProjection) || defined(OP_UnpackKv)
constant half nf5[16] = {.065979h,   .19836426h, .3317871h,  .46728516h, .60546875h, .7480469h,
                         .8955078h,  1.0498047h, 1.2128906h, 1.3876953h, 1.5771484h, 1.7880859h,
                         2.0292969h, 2.3183594h, 2.6914062h, 3.2617188h};
#if defined(OP_UnpackKv)
kernel void main0(IN(uint4, src, 0), IN(half, sc, 1), ARG(half4, w, 2), PC(3), GRID) {
    uint group = i / 32, row = group / 36 * 32 + t % 32;
    uint j = group % 36, l = t % 32;
    device const uint4 *u = src + group * 80;
    uint2 hi = ((device const uint2 *)(u + 64))[l];
    for (uint k = 0; k < 2; k++) {
        uint4 lo = u[k * 32 + l];
        for (uint a = 0; a < 8; a++) {
            uint bits = lo[a / 2] >> ((a % 2) * 16);
            half4 v;
            for (uint c = 0; c < 4; c++) {
                uint idx = (bits >> (4 * c)) & 15;
                v[c] = ((hi[k] >> (4 * a + c)) & 1) ? nf5[idx] : -nf5[15 - idx];
            }
            w[row * 576 + j * 16 + k * 8 + a] = v * sc[i];
        }
    }
}
#else
kernel void main0(IN(half4, w, 0), IN(half4, x, 1), ARG(float, y, 2), PC(3), GRID) {
    x += batch * VERIFY * stride / 4;
    y += batch * VERIFY * stride;
    uint row = i / 32;
    float4 acc[VERIFY] = {};
    for (uint j = t % 32; j < 576; j += 32) {
        half4 weights = w[row * 576 + j];
        for (uint r = 0; r < VERIFY; r++)
            acc[r] += float4(weights * x[r * stride / 4 + p.y + j]);
    }
    for (uint r = 0; r < VERIFY; r++) {
        float v = simd_sum(dot(acc[r], float4(1)));
        if (t % 32 == 0)
            y[r * stride + row] = v;
    }
}
#endif
#elif defined(OP_Correction)
kernel void main0(IN(half4, w, 0), IN(float4, x, 1), ARG(float, y, 2), PC(3), GRID) {
    x += batch * VERIFY * stride / 4;
    y += batch * VERIFY * stride;
    float v[VERIFY] = {};
    for (uint j = 0; j < 8; j++) {
        float4 wt = float4(w[i * 8 + j]);
        for (uint r = 0; r < VERIFY; r++)
            v[r] += dot(wt, x[r * stride / 4 + j]);
    }
    for (uint r = 0; r < VERIFY; r++)
        y[r * stride + i] += v[r];
}
#endif

#if defined(OP_MessageGate)
kernel void main0(IN(half4, gain, 0), IN(half4, forget, 1), IN(float4, low, 2), IN(float, mixed, 3),
                  IN(float, msg, 4), ARG(float, out, 5), PC(6), GRID) {
    low += batch * VERIFY * stride / 4;
    mixed += batch * VERIFY * stride;
    msg += batch * VERIFY * stride;
    out += batch * VERIFY * stride;
    float2 gate[VERIFY] = {};
    for (uint j = 0; j < 16; j++) {
        float4 gwt = float4(gain[i * 16 + j]);
        float4 fwt = float4(forget[i * 16 + j]);
        for (uint r = 0; r < VERIFY; r++) {
            float4 lv = low[r * stride / 4 + j];
            gate[r] += float2(dot(gwt, lv), dot(fwt, lv));
        }
    }
    for (uint r = 0; r < VERIFY; r++) {
        float2 gt = tanh(gate[r]);
        out[r * stride + p.z * D + i] = mixed[r * stride + p.x * D + i] * (1 - gt.y) + msg[r * stride + p.y * D + i] * gt.x;
    }
}
#endif

#if defined(OP_LinkSmall)
kernel void main0(IN(uint, ids, 0), ARG(uint, links, 1), PC(2), GRID) {
    threadgroup atomic_uint counts[128];
    threadgroup uint starts[128];
    atomic_store_explicit(counts + t, 0, memory_order_relaxed);
    for (uint j = t; j < p.x * 4; j += 128)
        links[j] = 0xffffffffu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rank = 0;
    bool active = t < 8 * p.w;
    if (active)
        rank = atomic_fetch_add_explicit(counts + ids[t], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint j = 0; j < t; j++) {
        uint count = atomic_load_explicit(counts + j, memory_order_relaxed);
        base += (count + 3) / 4;
    }
    starts[t] = base;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (active)
        links[(starts[ids[t]] + rank / 4) * 4 + (rank % 4)] = t;
}
#endif

#if defined(OP_LinkRoutes)
// The two projections use the same groups. Each result goes back to its
// original slot (token * 8 + route), independent of the order within a group.
kernel void main0(IN(uint, ids, 0), ARG(RouteGroup, links, 1), PC(2), GRID) {
    // One thread per expert. Assign unique ranks without scanning all
    // earlier routes. Clear even the unused groups in the dispatch bound.
    threadgroup atomic_uint counts[128];
    threadgroup uint starts[128];
    atomic_store_explicit(counts + t, 0, memory_order_relaxed);
    RouteGroup empty = {};
    for (uint a = 0; a < route_limit; a++)
        empty[a] = missing;
    for (uint j = t; j < p.x; j += 128)
        links[j] = empty;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ushort ranks[32]; // 512 tokens * 8 routes / 128 threads
    for (uint j = t; j < 8 * p.w; j += 128)
        ranks[j / 128] = atomic_fetch_add_explicit(counts + ids[j], 1, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint base = 0;
    for (uint j = 0; j < t; j++) {
        uint count = atomic_load_explicit(counts + j, memory_order_relaxed);
        base += (count + route_limit - 1) / route_limit;
    }
    starts[t] = base;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint j = t; j < 8 * p.w; j += 128) {
        uint rank = ranks[j / 128];
        links[starts[ids[j]] + rank / route_limit][rank % route_limit] = j;
    }
}
#endif
