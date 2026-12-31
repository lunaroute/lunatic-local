// Canonical `.qsc` sidecar block decoders (`STREAM_CODES` + `STREAM_PARAMS`) for CUDA (`sm_86` + `sm_120a`).
// Matches `crates/quant/src/dequant.rs` and `crates/sidecar/src/header.rs` byte-for-byte.
#pragma once
#include "common.cuh"
#include "qsc_tables.cuh"

enum QscFmt : int32_t {
    QSC_FMT_F32    = 0,
    QSC_FMT_F16    = 1,
    QSC_FMT_Q8     = 2,
    QSC_FMT_Q2K    = 3,
    QSC_FMT_Q3K    = 4,
    QSC_FMT_Q4K    = 5,
    QSC_FMT_Q5K    = 6,
    QSC_FMT_Q6K    = 7,
    QSC_FMT_IQ2XXS = 8,
    QSC_FMT_IQ2XS  = 9,
    QSC_FMT_IQ2S   = 10,
    QSC_FMT_IQ3XXS = 11,
    QSC_FMT_IQ3S   = 12,
    QSC_FMT_IQ4NL  = 13,
    QSC_FMT_IQ4XS  = 14,
    QSC_FMT_BF16   = 15,
    QSC_FMT_Q5_0   = 16,
    QSC_FMT_NVFP4  = 17,
    QSC_FMT_Q4_0   = 18,
    QSC_FMT_Q4_1   = 19,
    QSC_FMT_Q5_1   = 20,
    QSC_FMT_IQ1S   = 21,
    QSC_FMT_IQ1M   = 22,
    QSC_FMT_MXFP4  = 23, // ggml type 39: 32 elems / 1B E8M0 + 16B E2M1 (low nibble = elems 0..15)
};

struct QscLinearArgs {
    const uint8_t* codes;
    const uint8_t* params;
    const void* x;          // const bf16_t* (or const int8_t* when x_is_q8 != 0)
    const float2* x_q8_ds;  // const float2* [M, K/16] (`x = d, y = d * sum_q8`)
    const float* tensor_sc; // optional [1] scalar `.scale` (0 = 1.0f)
    void* out;              // bf16_t* (mode=0) or float* (mode=1,2)
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t fmt;
    int32_t mode;           // 0 = bf16, 1 = f32, 2 = softcap f32
    float softcap;
    int32_t unpadded_n;
    int32_t x_is_q8;
};

struct QscQuantXArgs {
    const bf16_t* x_bf16;
    int8_t* x_q8;
    float2* x_ds;           // [rows, cols / 16]: `.x = d`, `.y = d * sum(q[0..16])`
    int32_t rows;
    int32_t cols;
};

struct QscMoeArgs {
    const bf16_t* x_bf16;
    const int8_t* x_q8;
    const float2* x_ds;
    const int32_t* dst2src;
    const int32_t* expert_offsets;
    const float* weights;
    const uint8_t* w13_codes;
    const uint8_t* w13_params;
    const float* w13_exp_scale; // optional [n_experts] `.scale` (0 = 1.0f)
    const uint8_t* w2_codes;
    const uint8_t* w2_params;
    const float* w2_exp_scale;  // optional [n_experts] `.scale` (0 = 1.0f)
    int8_t* mid_q8;             // [total_pairs, inter]
    float2* mid_ds;             // [total_pairs, inter / 16]
    float* partials;            // [total_pairs, hidden]
    int32_t tokens;
    int32_t hidden;
    int32_t inter;
    int32_t top_k;
    int32_t n_experts;
    int32_t w13_fmt;
    int32_t w2_fmt;
    int32_t act_kind;           // 0 = Inkling SiTU (gate_cap, up_cap), 1 = SwiGLU (silu(gate) * up)
    float gate_cap;
    float up_cap;
    const uint8_t* w3_codes;    // optional separate up_exps when gate/up have different canonicals (0 = packed in w13)
    const uint8_t* w3_params;
    int32_t w3_fmt;             // -1 when packed in w13
    int32_t _pad_w3;
};

struct QscScreenArgs {
    const uint8_t* hi4;
    const uint8_t* lo2;
    const uint8_t* params;
    const int8_t* x_q8;
    const float2* x_ds;
    float* x_abs;
    float* upper;
    uint64_t* meta;
    float* out_vals;
    uint32_t* out_idxs;
    const float* tensor_sc;
    int32_t m;
    int32_t n;
    int32_t k;
    int32_t vocab_off;
};
static_assert(sizeof(QscScreenArgs) == 104, "QscScreenArgs ABI mismatch");

struct QscSplitKReduceArgs {
    const float* partials;
    void* out;
    int32_t total_elems;
    int32_t split_k;
    int32_t mode;
    int32_t unpadded_n;
    int32_t n;
    float softcap;
};
static_assert(sizeof(QscSplitKReduceArgs) == 40, "QscSplitKReduceArgs ABI mismatch");

LF_DEV uint16_t qsc_u16_ua(const uint8_t* p) {
    if (((uintptr_t)p & 1u) == 0u) return __ldg((const uint16_t*)p);
    return (uint16_t)__ldg(p) | ((uint16_t)__ldg(p + 1) << 8);
}

LF_DEV uint32_t qsc_u32_ua(const uint8_t* p) {
    if (((uintptr_t)p & 3u) == 0u) return __ldg((const uint32_t*)p);
    if (((uintptr_t)p & 1u) == 0u) {
        return (uint32_t)__ldg((const uint16_t*)p) | ((uint32_t)__ldg((const uint16_t*)(p + 2)) << 16);
    }
    return (uint32_t)__ldg(p) | ((uint32_t)__ldg(p + 1) << 8)
         | ((uint32_t)__ldg(p + 2) << 16) | ((uint32_t)__ldg(p + 3) << 24);
}

LF_DEV float qsc_f16_ua(const uint8_t* p) {
    return __half2float(__ushort_as_half(qsc_u16_ua(p)));
}

// Bit-identical to `quant::dequant::ue4m3_to_fp32_half` (folds * 0.5 for doubled `KVALUES_MXFP4`).
LF_DEV float qsc_ue4m3_half(uint8_t x) {
    if (x == 0u || x == 0x7Fu) return 0.f;
    uint32_t exp = (x >> 3) & 0xFu;
    uint32_t man = x & 0x7u;
    if (exp == 0u) return (float)man * (1.f / 1024.f);
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

LF_DEV void qsc_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
    if (j < 4) {
        sc = q[j] & 63u;
        mn = q[j + 4] & 63u;
    } else {
        sc = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

LF_DEV int qsc_q3k_scale6(const uint8_t* sraw, int is) {
    int k = is >> 2; // 0..3
    int b = is & 3;  // 0..3
    uint8_t a_byte = sraw[(k & 1) * 4 + b];
    uint8_t t_byte = sraw[8 + b];
    uint8_t low4 = (k < 2) ? (a_byte & 0xFu) : (a_byte >> 4);
    uint8_t hi2 = (t_byte >> (2 * k)) & 0x3u;
    return (int)(low4 | (hi2 << 4));
}

// Bit-identical to `quant::dequant::ue8m0_to_fp32_half` (folds the `*0.5` for doubled `E2M1`).
LF_DEV float qsc_e8m0_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1) << 23);
    return __uint_as_float(bits);
}

LF_DEV void qsc_fmt_geom(int fmt, int& block_elems, int& cpb, int& ppb) {
    switch (fmt) {
        case QSC_FMT_F32:    block_elems = 1;   cpb = 4;   ppb = 0;  break;
        case QSC_FMT_F16:    block_elems = 1;   cpb = 2;   ppb = 0;  break;
        case QSC_FMT_BF16:   block_elems = 1;   cpb = 2;   ppb = 0;  break;
        case QSC_FMT_Q8:     block_elems = 32;  cpb = 32;  ppb = 2;  break;
        case QSC_FMT_Q4_0:   block_elems = 32;  cpb = 16;  ppb = 2;  break;
        case QSC_FMT_Q4_1:   block_elems = 32;  cpb = 16;  ppb = 4;  break;
        case QSC_FMT_Q5_0:   block_elems = 32;  cpb = 16;  ppb = 6;  break;
        case QSC_FMT_Q5_1:   block_elems = 32;  cpb = 16;  ppb = 8;  break;
        case QSC_FMT_IQ4NL:  block_elems = 32;  cpb = 16;  ppb = 2;  break;
        case QSC_FMT_NVFP4:  block_elems = 64;  cpb = 32;  ppb = 4;  break;
        case QSC_FMT_MXFP4:  block_elems = 32;  cpb = 16;  ppb = 1;  break;
        case QSC_FMT_Q2K:    block_elems = 256; cpb = 64;  ppb = 20; break;
        case QSC_FMT_Q3K:    block_elems = 256; cpb = 96;  ppb = 14; break;
        case QSC_FMT_Q4K:    block_elems = 256; cpb = 128; ppb = 16; break;
        case QSC_FMT_Q5K:    block_elems = 256; cpb = 160; ppb = 16; break;
        case QSC_FMT_Q6K:    block_elems = 256; cpb = 192; ppb = 18; break;
        case QSC_FMT_IQ1S:   block_elems = 256; cpb = 32;  ppb = 18; break;
        case QSC_FMT_IQ1M:   block_elems = 256; cpb = 32;  ppb = 24; break;
        case QSC_FMT_IQ2XXS: block_elems = 256; cpb = 64;  ppb = 2;  break;
        case QSC_FMT_IQ2XS:  block_elems = 256; cpb = 64;  ppb = 10; break;
        case QSC_FMT_IQ2S:   block_elems = 256; cpb = 64;  ppb = 18; break;
        case QSC_FMT_IQ3XXS: block_elems = 256; cpb = 96;  ppb = 2;  break;
        case QSC_FMT_IQ3S:   block_elems = 256; cpb = 64;  ppb = 46; break;
        case QSC_FMT_IQ4XS:  block_elems = 256; cpb = 128; ppb = 8;  break;
        default:             block_elems = 32;  cpb = 32;  ppb = 2;  break;
    }
}

// Branchless SWAR 32-element `Q5_0` unpack (`cpb = 16`, `ppb = 6`: f16 `d` + u32 `qh`):
// Each element `v in 0..31` -> signed `v - 16 in -16..15`.
// Zero loops, zero branches, zero constant-cache lookups!
LF_DEV uint32_t qsc_q5_0_pack4(uint32_t nibs4, uint32_t hb4) {
    uint32_t h = ((hb4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return ((h ^ 0x01010101u) * 0xF0u) | (nibs4 & 0x0F0F0F0Fu);
}

LF_DEV void qsc_q5_0_sub32(const uint8_t* rc, const uint8_t* rp, int b32, float sc, uint32_t (&w8)[8], float& dl) {
    const uint8_t* pp = rp + (int64_t)b32 * 6;
    dl = qsc_f16_ua(pp) * sc;
    uint32_t qh = qsc_u32_ua(pp + 2);
    uint4 raw = __ldg((const uint4*)(rc + (int64_t)b32 * 16));
    w8[0] = qsc_q5_0_pack4(raw.x,      qh);
    w8[1] = qsc_q5_0_pack4(raw.y,      qh >> 4);
    w8[2] = qsc_q5_0_pack4(raw.z,      qh >> 8);
    w8[3] = qsc_q5_0_pack4(raw.w,      qh >> 12);
    w8[4] = qsc_q5_0_pack4(raw.x >> 4, qh >> 16);
    w8[5] = qsc_q5_0_pack4(raw.y >> 4, qh >> 20);
    w8[6] = qsc_q5_0_pack4(raw.z >> 4, qh >> 24);
    w8[7] = qsc_q5_0_pack4(raw.w >> 4, qh >> 28);
}

// Branchless in-register `prmt.b32` 4-element `KVALUES_IQ4NL` lookup (0 memory/constant-cache traffic!).
LF_DEV uint32_t qsc_iq4nl_4(uint32_t nibs4) {
    uint32_t sel = lf_prmt_b32(nibs4 | (nibs4 >> 4), 0u, 0x0020u);
    uint32_t sel7 = sel & 0x7777u;
    uint32_t v_lo = lf_prmt_b32(0xBFAD9881u, 0xF6EADDCFu, sel7);
    uint32_t v_hi = lf_prmt_b32(0x26190D01u, 0x71594535u, sel7);
    return lf_prmt_b32(v_lo, v_hi, 0x3210u | ((sel & 0x8888u) >> 1));
}

// Branchless SIMD signed `u - 32` for 4 packed unsigned 6-bit integers (`0..63` -> `-32..+31`).
LF_DEV uint32_t qsc_sub32_4(uint32_t u) {
    uint32_t neg = (~u) & 0x20202020u;
    return (u & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2);
}

// Branchless 4-byte SWAR conditional negation: negates byte j of `g` (`0..127`) iff bit j of `s4` is 1.
// Uses `__vsub4` (byte-wise subtract with zero cross-byte borrow), so `0` bytes stay `0` cleanly!
LF_DEV uint32_t qsc_apply_signs4(uint32_t g, uint32_t s4) {
    uint32_t ones = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t mask = ones * 0xFFu;
    uint32_t neg = __vsub4(0u, g);
    return (neg & mask) | (g & ~mask);
}

// Fast 2-op conditional negation when EVERY byte in `g` is guaranteed nonzero (e.g. `IQ3_S`, odd grid `1..15`).
LF_DEV uint32_t qsc_apply_signs4_nz(uint32_t g, uint32_t s4) {
    uint32_t ones = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    uint32_t mask = ones * 0xFFu;
    return (g ^ mask) + ones;
}

// Fast zero-branch 32-element inline decoders (`w8[0..7]` = 8 packed `4 x int8` words, ready for `__dp4a` & `IMMA.16832`):
LF_DEV void qsc_iq3s_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 46;
    const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib32;
    float d = qsc_f16_ua(pp);
    int sc4 = (pp[42 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xF;
    dl = d * (float)(1 + 2 * sc4) * tsc;
    uint32_t qhb = __ldg(pp + 2 + ib32);
    uint2 idx8 = __ldg((const uint2*)bc);
    uint32_t sn32 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib32)
                  | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib32) << 16);
    uint32_t x0 = idx8.x, x1 = idx8.y;
    w8[0] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 & 0xFFu)         | ((qhb << 8) & 0x100u)]), sn32);
    w8[1] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 8) & 0xFFu)  | ((qhb << 7) & 0x100u)]), sn32 >> 4);
    w8[2] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u)]), sn32 >> 8);
    w8[3] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 >> 24)           | ((qhb << 5) & 0x100u)]), sn32 >> 12);
    w8[4] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 & 0xFFu)         | ((qhb << 4) & 0x100u)]), sn32 >> 16);
    w8[5] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 8) & 0xFFu)  | ((qhb << 3) & 0x100u)]), sn32 >> 20);
    w8[6] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u)]), sn32 >> 24);
    w8[7] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 >> 24)           | ((qhb << 1) & 0x100u)]), sn32 >> 28);
}

LF_DEV uint4 qsc_ldcs_l2_256_u4(const uint4* p) {
#if __CUDA_ARCH__ >= 800
    uint4 r;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
#else
    return __ldcs(p);
#endif
}

LF_DEV uint2 qsc_ldcs_l2_256_u2(const uint2* p) {
#if LF_ARCH >= 800
    uint2 v;
    asm volatile("ld.global.cs.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

LF_DEV uint32_t qsc_ldcs_l2_256_u32(const uint32_t* p) {
#if LF_ARCH >= 800
    uint32_t v;
    asm volatile("ld.global.cs.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldcs(p);
#endif
}

// Warp-broadcast `IQ3_S` decoder when 8 consecutive lanes share one 256-elem superblock (`b32 = blk*8 + (lane & 7)`):
// Lane `ib32 == 0` loads `d`, `sc32` (all 8 4-bit scales), and `qh0/qh1` (all 8 high-bit bytes) ONCE -> 8x fewer header loads!
template <bool L2_PF>
LF_DEV void qsc_iq3s_sub32_shfl(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl, bool active = true
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    int src_lane = ((int)threadIdx.x & 31) & ~7;
    const uint8_t* pp = rp + (int64_t)blk * 46;
    const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib32;
    float d = 0.f;
    uint32_t sc32 = 0u, qh0 = 0u, qh1 = 0u;
    if (active && ib32 == 0) {
        d = qsc_f16_ua(pp) * tsc;
        sc32 = qsc_u32_ua(pp + 42);
        qh0 = qsc_u32_ua(pp + 2);
        qh1 = qsc_u32_ua(pp + 6);
    }
    unsigned act_mask = __activemask();
    d = __shfl_sync(act_mask, d, src_lane);
    sc32 = __shfl_sync(act_mask, sc32, src_lane);
    qh0 = __shfl_sync(act_mask, qh0, src_lane);
    qh1 = __shfl_sync(act_mask, qh1, src_lane);
    if (!active) { dl = 0.f; return; }
    int sc4 = (int)((sc32 >> (4 * ib32)) & 0xFu);
    dl = d * (float)(1 + 2 * sc4);
    uint32_t qhb = (((ib32 < 4) ? qh0 : qh1) >> (8 * (ib32 & 3))) & 0xFFu;
    uint2 idx8 = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)bc) : __ldg((const uint2*)bc);
    uint32_t sn32 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib32)
                  | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib32) << 16);
    uint32_t x0 = idx8.x, x1 = idx8.y;
    w8[0] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 & 0xFFu)         | ((qhb << 8) & 0x100u)]), sn32);
    w8[1] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 8) & 0xFFu)  | ((qhb << 7) & 0x100u)]), sn32 >> 4);
    w8[2] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u)]), sn32 >> 8);
    w8[3] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 >> 24)           | ((qhb << 5) & 0x100u)]), sn32 >> 12);
    w8[4] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 & 0xFFu)         | ((qhb << 4) & 0x100u)]), sn32 >> 16);
    w8[5] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 8) & 0xFFu)  | ((qhb << 3) & 0x100u)]), sn32 >> 20);
    w8[6] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u)]), sn32 >> 24);
    w8[7] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 >> 24)           | ((qhb << 1) & 0x100u)]), sn32 >> 28);
}

template <bool L2_PF = false>
LF_DEV void qsc_iq3s_sub32_smem(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    const uint32_t* s_grid, uint32_t (&w8)[8], float& dl, bool active = true
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    int src_lane = (int)(threadIdx.x & 31) & ~7;
    const uint8_t* pp = rp + (int64_t)blk * 46;
    const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib32;
    float d = 0.f;
    uint32_t sc32 = 0u, qh0 = 0u, qh1 = 0u;
    if (active && ib32 == 0) {
        d = qsc_f16_ua(pp) * tsc;
        sc32 = qsc_u32_ua(pp + 42);
        qh0 = (uint32_t)qsc_u16_ua(pp + 2) | ((uint32_t)qsc_u16_ua(pp + 4) << 16);
        qh1 = (uint32_t)qsc_u16_ua(pp + 6) | ((uint32_t)qsc_u16_ua(pp + 8) << 16);
    }
    d    = __shfl_sync(0xffffffffu, d,    src_lane);
    sc32 = __shfl_sync(0xffffffffu, sc32, src_lane);
    qh0  = __shfl_sync(0xffffffffu, qh0,  src_lane);
    qh1  = __shfl_sync(0xffffffffu, qh1,  src_lane);
    if (!active) { dl = 0.f; return; }
    int sc4 = (int)((sc32 >> (4 * ib32)) & 0xFu);
    dl = d * (float)(1 + 2 * sc4);
    uint32_t qhb = (((ib32 < 4) ? qh0 : qh1) >> (8 * (ib32 & 3))) & 0xFFu;
    uint2 idx8 = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)bc) : __ldg((const uint2*)bc);
    uint32_t sn32 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib32)
                  | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib32) << 16);
    uint32_t x0 = idx8.x, x1 = idx8.y;
    w8[0] = qsc_apply_signs4_nz(s_grid[(x0 & 0xFFu)         | ((qhb << 8) & 0x100u)], sn32);
    w8[1] = qsc_apply_signs4_nz(s_grid[((x0 >> 8) & 0xFFu)  | ((qhb << 7) & 0x100u)], sn32 >> 4);
    w8[2] = qsc_apply_signs4_nz(s_grid[((x0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u)], sn32 >> 8);
    w8[3] = qsc_apply_signs4_nz(s_grid[(x0 >> 24)           | ((qhb << 5) & 0x100u)], sn32 >> 12);
    w8[4] = qsc_apply_signs4_nz(s_grid[(x1 & 0xFFu)         | ((qhb << 4) & 0x100u)], sn32 >> 16);
    w8[5] = qsc_apply_signs4_nz(s_grid[((x1 >> 8) & 0xFFu)  | ((qhb << 3) & 0x100u)], sn32 >> 20);
    w8[6] = qsc_apply_signs4_nz(s_grid[((x1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u)], sn32 >> 24);
    w8[7] = qsc_apply_signs4_nz(s_grid[(x1 >> 24)           | ((qhb << 1) & 0x100u)], sn32 >> 28);
}

LF_DEV void qsc_iq3xxs_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    float d = qsc_f16_ua(rp + (int64_t)blk * 2);
    const uint8_t* bc = rc + (int64_t)blk * 96;
    uint32_t aux = __ldg((const uint32_t*)(bc + 64 + 4 * ib32));
    dl = d * (0.5f + (float)(aux >> 28)) * 0.5f * tsc;
    uint2 idx8 = __ldg((const uint2*)(bc + 8 * ib32));
    uint32_t x0 = idx8.x, x1 = idx8.y;
    uint8_t s0 = __ldg(&QSC_KSIGNS_IQ2XS[aux & 127u]);
    uint8_t s1 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 7) & 127u]);
    uint8_t s2 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 14) & 127u]);
    uint8_t s3 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 21) & 127u]);
    w8[0] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x0 & 0xFFu]),         s0);
    w8[1] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x0 >> 8) & 0xFFu]),  s0 >> 4);
    w8[2] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x0 >> 16) & 0xFFu]), s1);
    w8[3] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x0 >> 24]),           s1 >> 4);
    w8[4] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x1 & 0xFFu]),         s2);
    w8[5] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x1 >> 8) & 0xFFu]),  s2 >> 4);
    w8[6] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x1 >> 16) & 0xFFu]), s3);
    w8[7] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x1 >> 24]),           s3 >> 4);
}

LF_DEV void qsc_iq2xxs_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    float d = qsc_f16_ua(rp + (int64_t)blk * 2);
    uint2 q = __ldg((const uint2*)(rc + (int64_t)blk * 64 + 8 * ib32));
    dl = d * (0.5f + (float)(q.y >> 28)) * 0.25f * tsc;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t grid = __ldg(&QSC_IQ2XXS_GRID[(q.x >> (8 * l)) & 0xFFu]);
        uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[(q.y >> (7 * l)) & 127u]);
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

LF_DEV void qsc_iq2s_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 18;
    const uint8_t* bc = rc + (int64_t)blk * 64;
    float dt = qsc_f16_ua(pp) * 0.25f * tsc;
    uint8_t scb = __ldg(pp + 10 + ib32);
    dl0 = dt * (0.5f + (float)(scb & 0xFu));
    dl1 = dt * (0.5f + (float)(scb >> 4));
    uint32_t qhb = __ldg(pp + 2 + ib32);
    uint32_t qs4 = __ldg((const uint32_t*)(bc + 4 * ib32));
    uint32_t sn4 = __ldg((const uint32_t*)(bc + 32 + 4 * ib32));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qidx = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
        uint64_t grid = __ldg(&QSC_IQ2S_GRID[qidx]);
        uint32_t s8 = (sn4 >> (8 * l)) & 0xFFu;
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

LF_DEV void qsc_iq2xs_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 10;
    const uint8_t* bc = rc + (int64_t)blk * 64;
    float dt = qsc_f16_ua(pp) * 0.25f * tsc;
    uint8_t scb = __ldg(pp + 2 + ib32);
    dl0 = dt * (0.5f + (float)(scb & 0xFu));
    dl1 = dt * (0.5f + (float)(scb >> 4));
    uint2 qv4 = __ldg((const uint2*)(bc + 8 * ib32));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qv = (((l < 2) ? qv4.x : qv4.y) >> (16 * (l & 1))) & 0xFFFFu;
        uint64_t grid = __ldg(&QSC_IQ2XS_GRID[qv & 511u]);
        uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[qv >> 9]);
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

LF_DEV void qsc_iq4nl_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    dl = qsc_f16_ua(rp + (int64_t)b32 * 2) * tsc;
    uint4 raw = __ldg((const uint4*)(rc + (int64_t)b32 * 16));
    w8[0] = qsc_iq4nl_4(raw.x & 0x0F0F0F0Fu);
    w8[1] = qsc_iq4nl_4(raw.y & 0x0F0F0F0Fu);
    w8[2] = qsc_iq4nl_4(raw.z & 0x0F0F0F0Fu);
    w8[3] = qsc_iq4nl_4(raw.w & 0x0F0F0F0Fu);
    w8[4] = qsc_iq4nl_4((raw.x >> 4) & 0x0F0F0F0Fu);
    w8[5] = qsc_iq4nl_4((raw.y >> 4) & 0x0F0F0F0Fu);
    w8[6] = qsc_iq4nl_4((raw.z >> 4) & 0x0F0F0F0Fu);
    w8[7] = qsc_iq4nl_4((raw.w >> 4) & 0x0F0F0F0Fu);
}

// Branchless 2-op SWAR unpack for `IQ1_S`/`IQ1_M`: `8 * tr + delta` (`tr in {-1,0,+1}`, `delta in {-1,+1}`).
LF_DEV uint32_t qsc_iq1_scale4(uint32_t g4, uint32_t dlt4) {
    return __vadd4((g4 << 3) & 0xF8F8F8F8u, dlt4);
}

LF_DEV void qsc_iq1s_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 18;
    const uint8_t* bc = rc + (int64_t)blk * 32;
    float d = qsc_f16_ua(pp);
    uint16_t qh = qsc_u16_ua(pp + 2 + 2 * ib);
    dl = d * (float)(2 * ((qh >> 12) & 7) + 1) * 0.125f * tsc;
    uint32_t dlt4 = (qh & 0x8000u) ? 0xFFFFFFFFu : 0x01010101u;
    uint32_t qs4 = __ldg((const uint32_t*)(bc + 4 * ib));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t idx = ((qs4 >> (8 * l)) & 0xFFu) | (((uint32_t)(qh >> (3 * l)) & 7u) << 8);
        uint64_t g64 = __ldg(&QSC_IQ1S_GRID[idx]);
        w8[2 * l + 0] = qsc_iq1_scale4((uint32_t)g64, dlt4);
        w8[2 * l + 1] = qsc_iq1_scale4((uint32_t)(g64 >> 32), dlt4);
    }
}

LF_DEV void qsc_iq1m_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 24;
    const uint8_t* bc = rc + (int64_t)blk * 32;
    uint16_t sc0 = qsc_u16_ua(pp + 16);
    uint16_t sc1 = qsc_u16_ua(pp + 18);
    uint16_t sc2 = qsc_u16_ua(pp + 20);
    uint16_t sc3 = qsc_u16_ua(pp + 22);
    uint16_t d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
    float dt = __half2float(__ushort_as_half(d_bits)) * 0.125f * tsc;
    uint16_t sw = (ib >> 1) == 0 ? sc0 : ((ib >> 1) == 1 ? sc1 : ((ib >> 1) == 2 ? sc2 : sc3));
    int sh0 = 6 * (ib & 1);
    dl0 = dt * (float)(2 * ((sw >> sh0) & 7) + 1);
    dl1 = dt * (float)(2 * ((sw >> (sh0 + 3)) & 7) + 1);
    uint32_t qs4 = __ldg((const uint32_t*)(bc + 4 * ib));
    uint16_t qh16 = qsc_u16_ua(pp + 2 * ib);
#pragma unroll
    for (int hi16 = 0; hi16 < 2; ++hi16) {
        uint32_t qhb = (qh16 >> (8 * hi16)) & 0xFFu;
        uint32_t idx0 = ((qs4 >> (16 * hi16)) & 0xFFu)      | ((qhb << 8) & 0x700u);
        uint32_t idx1 = ((qs4 >> (16 * hi16 + 8)) & 0xFFu)  | ((qhb << 4) & 0x700u);
        uint32_t dlt0 = (qhb & 0x08u) ? 0xFFFFFFFFu : 0x01010101u;
        uint32_t dlt1 = (qhb & 0x80u) ? 0xFFFFFFFFu : 0x01010101u;
        uint64_t g0 = __ldg(&QSC_IQ1S_GRID[idx0]);
        uint64_t g1 = __ldg(&QSC_IQ1S_GRID[idx1]);
        w8[4 * hi16 + 0] = qsc_iq1_scale4((uint32_t)g0, dlt0);
        w8[4 * hi16 + 1] = qsc_iq1_scale4((uint32_t)(g0 >> 32), dlt0);
        w8[4 * hi16 + 2] = qsc_iq1_scale4((uint32_t)g1, dlt1);
        w8[4 * hi16 + 3] = qsc_iq1_scale4((uint32_t)(g1 >> 32), dlt1);
    }
}

LF_DEV void qsc_q2k_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    uint32_t (&w8)[8], float& dl0, float& ml0, float& dl1, float& ml1
) {
    int blk = b32 >> 3;
    int s0 = (b32 & 7) * 2;
    int half128 = (b32 >> 2) & 1;
    int shift = (b32 & 3) * 2;
    const uint8_t* pp = rp + (int64_t)blk * 20;
    float d = qsc_f16_ua(pp + 16) * tsc;
    float mn = qsc_f16_ua(pp + 18) * tsc;
    uint8_t sb0 = __ldg(pp + s0);
    uint8_t sb1 = __ldg(pp + s0 + 1);
    dl0 = d * (float)(sb0 & 0xFu);
    ml0 = mn * (float)(sb0 >> 4);
    dl1 = d * (float)(sb1 & 0xFu);
    ml1 = mn * (float)(sb1 >> 4);
    const uint8_t* cp = rc + (int64_t)blk * 64 + half128 * 32;
    uint4 v0 = __ldg((const uint4*)(cp + 0));
    uint4 v1 = __ldg((const uint4*)(cp + 16));
    w8[0] = (v0.x >> shift) & 0x03030303u;
    w8[1] = (v0.y >> shift) & 0x03030303u;
    w8[2] = (v0.z >> shift) & 0x03030303u;
    w8[3] = (v0.w >> shift) & 0x03030303u;
    w8[4] = (v1.x >> shift) & 0x03030303u;
    w8[5] = (v1.y >> shift) & 0x03030303u;
    w8[6] = (v1.z >> shift) & 0x03030303u;
    w8[7] = (v1.w >> shift) & 0x03030303u;
}

LF_DEV void qsc_q3k_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int s0 = (b32 & 7) * 2;
    int half128 = (b32 >> 2) & 1;
    int shift_idx = b32 & 3;
    int shift = shift_idx * 2;
    int hbit_sh = half128 * 4 + shift_idx;
    const uint8_t* pp = rp + (int64_t)blk * 14;
    float d_all = qsc_f16_ua(pp + 12) * tsc;
    dl0 = d_all * (float)(qsc_q3k_scale6(pp, s0) - 32);
    dl1 = d_all * (float)(qsc_q3k_scale6(pp, s0 + 1) - 32);
    const uint8_t* bc = rc + (int64_t)blk * 96;
    uint4 hm0 = __ldg((const uint4*)(bc + 0));
    uint4 hm1 = __ldg((const uint4*)(bc + 16));
    uint4 qs0 = __ldg((const uint4*)(bc + 32 + half128 * 32 + 0));
    uint4 qs1 = __ldg((const uint4*)(bc + 32 + half128 * 32 + 16));
    auto q3_4 = [&](uint32_t q, uint32_t h) -> uint32_t {
        uint32_t lo2 = (q >> shift) & 0x03030303u;
        uint32_t hb = (h >> hbit_sh) & 0x01010101u;
        return lo2 | (((~hb) & 0x01010101u) * 0xFCu);
    };
    w8[0] = q3_4(qs0.x, hm0.x); w8[1] = q3_4(qs0.y, hm0.y);
    w8[2] = q3_4(qs0.z, hm0.z); w8[3] = q3_4(qs0.w, hm0.w);
    w8[4] = q3_4(qs1.x, hm1.x); w8[5] = q3_4(qs1.y, hm1.y);
    w8[6] = q3_4(qs1.z, hm1.z); w8[7] = q3_4(qs1.w, hm1.w);
}

// `L2::256B` streaming-weight variants of the compact IQ decoders: identical math, but the weight code
// stream uses `ld.global.cs.L2::256B` (evict-first + 256B L2 prefetch) so huge dense matrices never pollute
// the L2 working set (activation row / KV cache) while keeping full 2-row-per-warp ILP (no lane shuffles).
template <bool L2_PF = true>
LF_DEV void qsc_iq3s_sub32_pf(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 46;
    const uint8_t* bc = rc + (int64_t)blk * 64 + 8 * ib32;
    float d = qsc_f16_ua(pp);
    int sc4 = (pp[42 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xF;
    dl = d * (float)(1 + 2 * sc4) * tsc;
    uint32_t qhb = __ldg(pp + 2 + ib32);
    uint2 idx8 = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)bc) : __ldg((const uint2*)bc);
    uint32_t sn32 = (uint32_t)qsc_u16_ua(pp + 10 + 4 * ib32)
                  | ((uint32_t)qsc_u16_ua(pp + 12 + 4 * ib32) << 16);
    uint32_t x0 = idx8.x, x1 = idx8.y;
    w8[0] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 & 0xFFu)         | ((qhb << 8) & 0x100u)]), sn32);
    w8[1] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 8) & 0xFFu)  | ((qhb << 7) & 0x100u)]), sn32 >> 4);
    w8[2] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x0 >> 16) & 0xFFu) | ((qhb << 6) & 0x100u)]), sn32 >> 8);
    w8[3] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x0 >> 24)           | ((qhb << 5) & 0x100u)]), sn32 >> 12);
    w8[4] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 & 0xFFu)         | ((qhb << 4) & 0x100u)]), sn32 >> 16);
    w8[5] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 8) & 0xFFu)  | ((qhb << 3) & 0x100u)]), sn32 >> 20);
    w8[6] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[((x1 >> 16) & 0xFFu) | ((qhb << 2) & 0x100u)]), sn32 >> 24);
    w8[7] = qsc_apply_signs4_nz(__ldg(&QSC_IQ3S_GRID[(x1 >> 24)           | ((qhb << 1) & 0x100u)]), sn32 >> 28);
}

template <bool L2_PF = true>
LF_DEV void qsc_iq3xxs_sub32_pf(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    float d = qsc_f16_ua(rp + (int64_t)blk * 2);
    const uint8_t* bc = rc + (int64_t)blk * 96;
    uint32_t aux = __ldg((const uint32_t*)(bc + 64 + 4 * ib32));
    dl = d * (0.5f + (float)(aux >> 28)) * 0.5f * tsc;
    uint2 idx8 = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)(bc + 8 * ib32)) : __ldg((const uint2*)(bc + 8 * ib32));
    uint32_t x0 = idx8.x, x1 = idx8.y;
    uint8_t s0 = __ldg(&QSC_KSIGNS_IQ2XS[aux & 127u]);
    uint8_t s1 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 7) & 127u]);
    uint8_t s2 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 14) & 127u]);
    uint8_t s3 = __ldg(&QSC_KSIGNS_IQ2XS[(aux >> 21) & 127u]);
    w8[0] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x0 & 0xFFu]),         s0);
    w8[1] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x0 >> 8) & 0xFFu]),  s0 >> 4);
    w8[2] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x0 >> 16) & 0xFFu]), s1);
    w8[3] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x0 >> 24]),           s1 >> 4);
    w8[4] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x1 & 0xFFu]),         s2);
    w8[5] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x1 >> 8) & 0xFFu]),  s2 >> 4);
    w8[6] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[(x1 >> 16) & 0xFFu]), s3);
    w8[7] = qsc_apply_signs4(__ldg(&QSC_IQ3XXS_GRID[x1 >> 24]),           s3 >> 4);
}

template <bool L2_PF = true>
LF_DEV void qsc_iq2xxs_sub32_pf(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    float d = qsc_f16_ua(rp + (int64_t)blk * 2);
    uint2 q = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)(rc + (int64_t)blk * 64 + 8 * ib32))
                    : __ldg((const uint2*)(rc + (int64_t)blk * 64 + 8 * ib32));
    dl = d * (0.5f + (float)(q.y >> 28)) * 0.25f * tsc;
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint64_t grid = __ldg(&QSC_IQ2XXS_GRID[(q.x >> (8 * l)) & 0xFFu]);
        uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[(q.y >> (7 * l)) & 127u]);
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

template <bool L2_PF = true>
LF_DEV void qsc_iq2s_sub32_pf(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 18;
    const uint8_t* bc = rc + (int64_t)blk * 64;
    float dt = qsc_f16_ua(pp) * 0.25f * tsc;
    uint8_t scb = __ldg(pp + 10 + ib32);
    dl0 = dt * (0.5f + (float)(scb & 0xFu));
    dl1 = dt * (0.5f + (float)(scb >> 4));
    uint32_t qhb = __ldg(pp + 2 + ib32);
    uint32_t qs4 = L2_PF ? qsc_ldcs_l2_256_u32((const uint32_t*)(bc + 4 * ib32)) : __ldg((const uint32_t*)(bc + 4 * ib32));
    uint32_t sn4 = L2_PF ? qsc_ldcs_l2_256_u32((const uint32_t*)(bc + 32 + 4 * ib32)) : __ldg((const uint32_t*)(bc + 32 + 4 * ib32));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qidx = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
        uint64_t grid = __ldg(&QSC_IQ2S_GRID[qidx]);
        uint32_t s8 = (sn4 >> (8 * l)) & 0xFFu;
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

template <bool L2_PF = true>
LF_DEV void qsc_iq2xs_sub32_pf(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc, uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    const uint8_t* pp = rp + (int64_t)blk * 10;
    const uint8_t* bc = rc + (int64_t)blk * 64;
    float dt = qsc_f16_ua(pp) * 0.25f * tsc;
    uint8_t scb = __ldg(pp + 2 + ib32);
    dl0 = dt * (0.5f + (float)(scb & 0xFu));
    dl1 = dt * (0.5f + (float)(scb >> 4));
    uint2 qv4 = L2_PF ? qsc_ldcs_l2_256_u2((const uint2*)(bc + 8 * ib32)) : __ldg((const uint2*)(bc + 8 * ib32));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
        uint32_t qv = (((l < 2) ? qv4.x : qv4.y) >> (16 * (l & 1))) & 0xFFFFu;
        uint64_t grid = __ldg(&QSC_IQ2XS_GRID[qv & 511u]);
        uint8_t s8 = __ldg(&QSC_KSIGNS_IQ2XS[qv >> 9]);
        w8[2 * l + 0] = qsc_apply_signs4((uint32_t)grid,         s8);
        w8[2 * l + 1] = qsc_apply_signs4((uint32_t)(grid >> 32), s8 >> 4);
    }
}

LF_DEV void qsc_q6k_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 3;
    int ib32 = b32 & 7;
    int half128 = ib32 >> 2;
    int q_grp = ib32 & 3;
    const uint8_t* pp = rp + (int64_t)blk * 18;
    const uint8_t* bc = rc + (int64_t)blk * 192;
    const uint8_t* qlp = bc + half128 * 64 + (q_grp & 1) * 32;
    const uint8_t* qhp = bc + 128 + half128 * 32;
    float d = qsc_f16_ua(pp + 16) * tsc;
    dl0 = d * (float)(int8_t)__ldg(pp + half128 * 8 + q_grp * 2 + 0);
    dl1 = d * (float)(int8_t)__ldg(pp + half128 * 8 + q_grp * 2 + 1);
    int nib_sh = (q_grp >> 1) * 4;
    int qh_sh = q_grp * 2;
    uint4 ql0 = __ldg((const uint4*)(qlp + 0));
    uint4 qh0 = __ldg((const uint4*)(qhp + 0));
    uint4 ql1 = __ldg((const uint4*)(qlp + 16));
    uint4 qh1 = __ldg((const uint4*)(qhp + 16));
    w8[0] = qsc_sub32_4(((ql0.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.x >> qh_sh) & 0x03030303u) << 4));
    w8[1] = qsc_sub32_4(((ql0.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.y >> qh_sh) & 0x03030303u) << 4));
    w8[2] = qsc_sub32_4(((ql0.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.z >> qh_sh) & 0x03030303u) << 4));
    w8[3] = qsc_sub32_4(((ql0.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh0.w >> qh_sh) & 0x03030303u) << 4));
    w8[4] = qsc_sub32_4(((ql1.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.x >> qh_sh) & 0x03030303u) << 4));
    w8[5] = qsc_sub32_4(((ql1.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.y >> qh_sh) & 0x03030303u) << 4));
    w8[6] = qsc_sub32_4(((ql1.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.z >> qh_sh) & 0x03030303u) << 4));
    w8[7] = qsc_sub32_4(((ql1.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh1.w >> qh_sh) & 0x03030303u) << 4));
}

LF_DEV void qsc_nvfp4_sub32(
    const uint8_t* rc, const uint8_t* rp, int b32, float tsc,
    uint32_t (&w8)[8], float& dl0, float& dl1
) {
    int blk = b32 >> 1;
    int half32 = b32 & 1;
    const uint8_t* pp = rp + (int64_t)blk * 4 + half32 * 2;
    dl0 = qsc_ue4m3_half(__ldg(pp + 0)) * tsc;
    dl1 = qsc_ue4m3_half(__ldg(pp + 1)) * tsc;
    uint4 raw = __ldg((const uint4*)(rc + (int64_t)blk * 32 + half32 * 16));
    auto pack4 = [](uint32_t nibs) -> uint32_t {
        uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
        return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
    };
    w8[0] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.x & 0x0F0F0F0Fu));
    w8[1] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.y & 0x0F0F0F0Fu));
    w8[2] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.x >> 4) & 0x0F0F0F0Fu));
    w8[3] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.y >> 4) & 0x0F0F0F0Fu));
    w8[4] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.z & 0x0F0F0F0Fu));
    w8[5] = lf_unpack_e2m1x4_to_s8x4(pack4(raw.w & 0x0F0F0F0Fu));
    w8[6] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.z >> 4) & 0x0F0F0F0Fu));
    w8[7] = lf_unpack_e2m1x4_to_s8x4(pack4((raw.w >> 4) & 0x0F0F0F0Fu));
}

// Universal lossless 16-element sub-block decoder for all 15 quantized `.qsc` formats:
// Produces `w[i] = d_16 * q_s8[i] - m_16` (`i = 0..15`), packed into `uint32_t q4[4]` (`4 x s8` per word)
// for direct consumption by both `__dp4a` (`M <= 8`) and `IMMA.16816` (`284 TOPS`, `M > 8`)!
LF_DEV void qsc_unpack_sub16_s8(
    int fmt,
    const uint8_t* row_codes,
    const uint8_t* row_params,
    int sub16_idx,
    float tensor_scale,
    uint32_t (&q4)[4],
    float& d_16,
    float& m_16
) {
    int8_t qb[16];
    m_16 = 0.f;

    switch (fmt) {
        case QSC_FMT_Q8: {
            int blk = sub16_idx >> 1;
            int s = sub16_idx & 1;
            d_16 = qsc_f16_ua(row_params + (int64_t)blk * 2) * tensor_scale;
            uint4 v = __ldg((const uint4*)(row_codes + (int64_t)blk * 32 + s * 16));
            q4[0] = v.x; q4[1] = v.y; q4[2] = v.z; q4[3] = v.w;
            return;
        }
        case QSC_FMT_NVFP4: {
            int blk = sub16_idx >> 2;
            int s = sub16_idx & 3;
            const uint8_t* pp = row_params + (int64_t)blk * 4;
            uint2 v = __ldg((const uint2*)(row_codes + (int64_t)blk * 32 + s * 8));
            d_16 = qsc_ue4m3_half(pp[s]) * tensor_scale;
            auto pack4 = [](uint32_t nibs) -> uint32_t {
                uint32_t p = (nibs & 0x000F000Fu) | ((nibs >> 4) & 0x00F000F0u);
                return (p & 0xFFu) | ((p >> 8) & 0xFF00u);
            };
            q4[0] = lf_unpack_e2m1x4_to_s8x4(pack4(v.x & 0x0F0F0F0Fu));
            q4[1] = lf_unpack_e2m1x4_to_s8x4(pack4(v.y & 0x0F0F0F0Fu));
            q4[2] = lf_unpack_e2m1x4_to_s8x4(pack4((v.x >> 4) & 0x0F0F0F0Fu));
            q4[3] = lf_unpack_e2m1x4_to_s8x4(pack4((v.y >> 4) & 0x0F0F0F0Fu));
            return;
        }
        case QSC_FMT_MXFP4: {
            // ggml type 39: `1B` E8M0 scale + `16B` E2M1 nibbles; low nibbles hold elements
            // `0..15` and high nibbles elements `16..31`. `qsc_e8m0_half` folds the `*0.5` that
            // compensates for the doubled `2 * E2M1` integer codes below.
            int blk = sub16_idx >> 1;
            int half = sub16_idx & 1;
            d_16 = qsc_e8m0_half(row_params[blk]) * tensor_scale;
            const uint8_t* cp = row_codes + (int64_t)blk * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint8_t b = cp[j];
                uint8_t nib = half ? (b >> 4) : (b & 0xFu);
                qb[j] = (int8_t)__float2int_rn(2.0f * lf_e2m1_to_f32(nib));
            }
            break;
        }
        case QSC_FMT_IQ4XS: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib = s >> 1;
            int sh = (s & 1) * 4;
            uint2 p2 = __ldg((const uint2*)(row_params + (int64_t)blk * 8));
            float d = __half2float(__ushort_as_half((uint16_t)(p2.x & 0xFFFFu)));
            uint32_t scales_h = p2.x >> 16;
            uint32_t ls = ((p2.y >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4);
            d_16 = d * ((float)ls - 32.f) * tensor_scale;
            uint4 raw = __ldg((const uint4*)(row_codes + (int64_t)blk * 128 + ib * 16));
            q4[0] = qsc_iq4nl_4((raw.x >> sh) & 0x0F0F0F0Fu);
            q4[1] = qsc_iq4nl_4((raw.y >> sh) & 0x0F0F0F0Fu);
            q4[2] = qsc_iq4nl_4((raw.z >> sh) & 0x0F0F0F0Fu);
            q4[3] = qsc_iq4nl_4((raw.w >> sh) & 0x0F0F0F0Fu);
            return;
        }
        case QSC_FMT_IQ4NL: {
            int blk = sub16_idx >> 1;
            int sh = (sub16_idx & 1) * 4;
            d_16 = qsc_f16_ua(row_params + (int64_t)blk * 2) * tensor_scale;
            uint4 raw = __ldg((const uint4*)(row_codes + (int64_t)blk * 16));
            q4[0] = qsc_iq4nl_4((raw.x >> sh) & 0x0F0F0F0Fu);
            q4[1] = qsc_iq4nl_4((raw.y >> sh) & 0x0F0F0F0Fu);
            q4[2] = qsc_iq4nl_4((raw.z >> sh) & 0x0F0F0F0Fu);
            q4[3] = qsc_iq4nl_4((raw.w >> sh) & 0x0F0F0F0Fu);
            return;
        }
        case QSC_FMT_Q5_0: {
            int blk = sub16_idx >> 1;
            int hi16 = sub16_idx & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 6;
            const uint8_t* cp = row_codes + (int64_t)blk * 16;
            d_16 = qsc_f16_ua(pp) * tensor_scale;
            uint32_t qh = qsc_u32_ua(pp + 2);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint32_t nib = hi16 ? (cp[j] >> 4) : (cp[j] & 0xFu);
                uint32_t hbit = hi16 ? ((qh >> (j + 12)) & 0x10u) : (((qh >> j) << 4) & 0x10u);
                qb[j] = (int8_t)((int)(nib | hbit) - 16);
            }
            break;
        }
        case QSC_FMT_Q4K: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 16;
            uint4 raw = __ldg((const uint4*)(row_codes + (int64_t)blk * 128 + (ib32 >> 1) * 32 + hi16 * 16));
            float d = qsc_f16_ua(pp);
            float mn = qsc_f16_ua(pp + 2);
            uint8_t sc6, mn6;
            qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
            d_16 = d * (float)sc6 * tensor_scale;
            m_16 = mn * (float)mn6 * tensor_scale;
            int sh = (ib32 & 1) * 4;
            q4[0] = (raw.x >> sh) & 0x0F0F0F0Fu;
            q4[1] = (raw.y >> sh) & 0x0F0F0F0Fu;
            q4[2] = (raw.z >> sh) & 0x0F0F0F0Fu;
            q4[3] = (raw.w >> sh) & 0x0F0F0F0Fu;
            return;
        }
        case QSC_FMT_Q5K: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 16;
            const uint8_t* bc = row_codes + (int64_t)blk * 160;
            uint4 qh = __ldg((const uint4*)(bc + hi16 * 16));
            uint4 ql = __ldg((const uint4*)(bc + 32 + (ib32 >> 1) * 32 + hi16 * 16));
            float d = qsc_f16_ua(pp);
            float mn = qsc_f16_ua(pp + 2);
            uint8_t sc6, mn6;
            qsc_scale_min_k4(ib32, pp + 4, sc6, mn6);
            d_16 = d * (float)sc6 * tensor_scale;
            m_16 = mn * (float)mn6 * tensor_scale;
            int sh = (ib32 & 1) * 4;
            q4[0] = ((ql.x >> sh) & 0x0F0F0F0Fu) | (((qh.x >> ib32) & 0x01010101u) << 4);
            q4[1] = ((ql.y >> sh) & 0x0F0F0F0Fu) | (((qh.y >> ib32) & 0x01010101u) << 4);
            q4[2] = ((ql.z >> sh) & 0x0F0F0F0Fu) | (((qh.z >> ib32) & 0x01010101u) << 4);
            q4[3] = ((ql.w >> sh) & 0x0F0F0F0Fu) | (((qh.w >> ib32) & 0x01010101u) << 4);
            return;
        }
        case QSC_FMT_Q6K: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int half128 = s >> 3;
            int q_grp = (s >> 1) & 3;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 18;
            const uint8_t* bc = row_codes + (int64_t)blk * 192;
            uint4 ql = __ldg((const uint4*)(bc + half128 * 64 + (q_grp & 1) * 32 + hi16 * 16));
            uint4 qh = __ldg((const uint4*)(bc + 128 + half128 * 32 + hi16 * 16));
            float d = qsc_f16_ua(pp + 16);
            int8_t sc_i8 = (int8_t)pp[half128 * 8 + q_grp * 2 + hi16];
            d_16 = d * (float)sc_i8 * tensor_scale;
            int nib_sh = (q_grp >> 1) * 4;
            int qh_sh = q_grp * 2;
            q4[0] = qsc_sub32_4(((ql.x >> nib_sh) & 0x0F0F0F0Fu) | (((qh.x >> qh_sh) & 0x03030303u) << 4));
            q4[1] = qsc_sub32_4(((ql.y >> nib_sh) & 0x0F0F0F0Fu) | (((qh.y >> qh_sh) & 0x03030303u) << 4));
            q4[2] = qsc_sub32_4(((ql.z >> nib_sh) & 0x0F0F0F0Fu) | (((qh.z >> qh_sh) & 0x03030303u) << 4));
            q4[3] = qsc_sub32_4(((ql.w >> nib_sh) & 0x0F0F0F0Fu) | (((qh.w >> qh_sh) & 0x03030303u) << 4));
            return;
        }
        case QSC_FMT_Q2K: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int half128 = s >> 3;
            int rem = s & 7;
            int shift = (rem >> 1) * 2;
            int hi16 = rem & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 20;
            const uint8_t* cp = row_codes + (int64_t)blk * 64 + half128 * 32 + hi16 * 16;
            float d = qsc_f16_ua(pp + 16);
            float mn = qsc_f16_ua(pp + 18);
            uint8_t sc_b = pp[s];
            d_16 = d * (float)(sc_b & 0xFu) * tensor_scale;
            m_16 = mn * (float)(sc_b >> 4) * tensor_scale;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                qb[j] = (int8_t)((cp[j] >> shift) & 3u);
            }
            break;
        }
        case QSC_FMT_Q3K: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int half128 = s >> 3;
            int rem = s & 7;
            int shift_idx = rem >> 1;
            int hi16 = rem & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 14;
            const uint8_t* bc = row_codes + (int64_t)blk * 96;
            const uint8_t* hmp = bc + hi16 * 16;
            const uint8_t* qsp = bc + 32 + half128 * 32 + hi16 * 16;
            float d_all = qsc_f16_ua(pp + 12);
            int sc6 = qsc_q3k_scale6(pp, s);
            d_16 = d_all * (float)(sc6 - 32) * tensor_scale;
            int shift = shift_idx * 2;
            uint8_t m_bit = (uint8_t)(1u << (half128 * 4 + shift_idx));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int v = ((qsp[j] >> shift) & 3u) - ((hmp[j] & m_bit) ? 0 : 4);
                qb[j] = (int8_t)v;
            }
            break;
        }
        case QSC_FMT_IQ2XXS: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            float d = qsc_f16_ua(row_params + (int64_t)blk * 2);
            const uint8_t* q = row_codes + (int64_t)blk * 64 + 8 * ib32;
            uint32_t aux1 = qsc_u32_ua(q + 4);
            d_16 = d * (0.5f + (float)(aux1 >> 28)) * 0.25f * tensor_scale;
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                int l = 2 * hi16 + sub8;
                uint64_t grid = QSC_IQ2XXS_GRID[q[l]];
                uint8_t signs = QSC_KSIGNS_IQ2XS[(aux1 >> (7 * l)) & 127u];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int g = (int)((grid >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j] = (int8_t)((signs & QSC_KMASK_IQ2XS[j]) ? -g : g);
                }
            }
            break;
        }
        case QSC_FMT_IQ2XS: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 10;
            const uint8_t* bc = row_codes + (int64_t)blk * 64;
            float d = qsc_f16_ua(pp);
            uint8_t sc4 = (pp[2 + ib32] >> (4 * hi16)) & 0xFu;
            d_16 = d * (0.5f + (float)sc4) * 0.25f * tensor_scale;
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                int l = 2 * hi16 + sub8;
                uint16_t qv = qsc_u16_ua(bc + 8 * ib32 + 2 * l);
                uint64_t grid = QSC_IQ2XS_GRID[qv & 511u];
                uint8_t signs = QSC_KSIGNS_IQ2XS[qv >> 9];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int g = (int)((grid >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j] = (int8_t)((signs & QSC_KMASK_IQ2XS[j]) ? -g : g);
                }
            }
            break;
        }
        case QSC_FMT_IQ2S: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 18;
            const uint8_t* bc = row_codes + (int64_t)blk * 64;
            float d = qsc_f16_ua(pp);
            uint8_t qhb = pp[2 + ib32];
            uint8_t sc4 = (pp[10 + ib32] >> (4 * hi16)) & 0xFu;
            d_16 = d * (0.5f + (float)sc4) * 0.25f * tensor_scale;
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                int l = 2 * hi16 + sub8;
                uint32_t qidx = (uint32_t)bc[4 * ib32 + l] | (((uint32_t)qhb << (8 - 2 * l)) & 0x300u);
                uint64_t grid = QSC_IQ2S_GRID[qidx];
                uint8_t signs = bc[32 + 4 * ib32 + l];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int g = (int)((grid >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j] = (int8_t)((signs & QSC_KMASK_IQ2XS[j]) ? -g : g);
                }
            }
            break;
        }
        case QSC_FMT_IQ3XXS: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            float d = qsc_f16_ua(row_params + (int64_t)blk * 2);
            const uint8_t* bc = row_codes + (int64_t)blk * 96;
            uint32_t aux = qsc_u32_ua(bc + 64 + 4 * ib32);
            d_16 = d * (0.5f + (float)(aux >> 28)) * 0.5f * tensor_scale;
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                int l = 2 * hi16 + sub8;
                uint8_t signs = QSC_KSIGNS_IQ2XS[(aux >> (7 * l)) & 127u];
                uint32_t g1 = QSC_IQ3XXS_GRID[bc[8 * ib32 + 2 * l]];
                uint32_t g2 = QSC_IQ3XXS_GRID[bc[8 * ib32 + 2 * l + 1]];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int v1 = (int)((g1 >> (8 * j)) & 0xFFu);
                    int v2 = (int)((g2 >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j]     = (int8_t)((signs & QSC_KMASK_IQ2XS[j]) ? -v1 : v1);
                    qb[sub8 * 8 + j + 4] = (int8_t)((signs & QSC_KMASK_IQ2XS[j + 4]) ? -v2 : v2);
                }
            }
            break;
        }
        case QSC_FMT_IQ3S: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib32 = s >> 1;
            int hi16 = s & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 46;
            const uint8_t* bc = row_codes + (int64_t)blk * 64;
            float d = qsc_f16_ua(pp);
            int sc4 = (pp[42 + (ib32 >> 1)] >> (4 * (ib32 & 1))) & 0xF;
            d_16 = d * (float)(1 + 2 * sc4) * tensor_scale;
            uint32_t qhb = pp[2 + ib32];
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                int l = 2 * hi16 + sub8;
                uint32_t i1 = (uint32_t)bc[8 * ib32 + 2 * l]     | ((qhb << (8 - 2 * l)) & 0x100u);
                uint32_t i2 = (uint32_t)bc[8 * ib32 + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 0x100u);
                uint32_t g1 = QSC_IQ3S_GRID[i1];
                uint32_t g2 = QSC_IQ3S_GRID[i2];
                uint8_t signs = pp[10 + 4 * ib32 + l];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int v1 = (int)((g1 >> (8 * j)) & 0xFFu);
                    int v2 = (int)((g2 >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j]     = (int8_t)((signs & QSC_KMASK_IQ2XS[j]) ? -v1 : v1);
                    qb[sub8 * 8 + j + 4] = (int8_t)((signs & QSC_KMASK_IQ2XS[j + 4]) ? -v2 : v2);
                }
            }
            break;
        }
        case QSC_FMT_Q4_0:
        case QSC_FMT_Q4_1: {
            int blk = sub16_idx >> 1;
            int sh = (sub16_idx & 1) * 4;
            const uint8_t* pp = row_params + (int64_t)blk * ((fmt == QSC_FMT_Q4_0) ? 2 : 4);
            float d = qsc_f16_ua(pp);
            d_16 = d * tensor_scale;
            m_16 = (fmt == QSC_FMT_Q4_0) ? (8.f * d_16) : (-qsc_f16_ua(pp + 2) * tensor_scale);
            uint4 raw = __ldg((const uint4*)(row_codes + (int64_t)blk * 16));
            q4[0] = (raw.x >> sh) & 0x0F0F0F0Fu;
            q4[1] = (raw.y >> sh) & 0x0F0F0F0Fu;
            q4[2] = (raw.z >> sh) & 0x0F0F0F0Fu;
            q4[3] = (raw.w >> sh) & 0x0F0F0F0Fu;
            return;
        }
        case QSC_FMT_Q5_1: {
            int blk = sub16_idx >> 1;
            int hi16 = sub16_idx & 1;
            const uint8_t* pp = row_params + (int64_t)blk * 8;
            float d = qsc_f16_ua(pp);
            float m = qsc_f16_ua(pp + 2);
            uint32_t qh = qsc_u32_ua(pp + 4) >> (hi16 * 16);
            d_16 = d * tensor_scale;
            m_16 = -m * tensor_scale;
            uint4 raw = __ldg((const uint4*)(row_codes + (int64_t)blk * 16));
            int sh = hi16 * 4;
            uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t nibs = (u[w] >> sh) & 0x0F0F0F0Fu;
                uint32_t hb = qh >> (w * 4);
                uint32_t h4 = ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12)
                            | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
                q4[w] = nibs | h4;
            }
            return;
        }
        case QSC_FMT_IQ1S:
        case QSC_FMT_IQ1M: {
            int blk = sub16_idx >> 4;
            int s = sub16_idx & 15;
            int ib = s >> 1;
            int hi16 = s & 1;
            const uint8_t* bc = row_codes + (int64_t)blk * 32;
            uint32_t idx2[2];
            int dlt2[2];
            if (fmt == QSC_FMT_IQ1S) {
                const uint8_t* pp = row_params + (int64_t)blk * 18;
                float d = qsc_f16_ua(pp);
                uint16_t qh_ib = (uint16_t)pp[2 + 2 * ib] | ((uint16_t)pp[3 + 2 * ib] << 8);
                d_16 = d * (float)(2 * ((qh_ib >> 12) & 7) + 1) * 0.125f * tensor_scale;
                int dv = (qh_ib & 0x8000u) ? -1 : 1;
                for (int sub8 = 0; sub8 < 2; ++sub8) {
                    int l = 2 * hi16 + sub8;
                    idx2[sub8] = (uint32_t)bc[4 * ib + l] | (((uint32_t)(qh_ib >> (3 * l)) & 7u) << 8);
                    dlt2[sub8] = dv;
                }
            } else {
                const uint8_t* pp = row_params + (int64_t)blk * 24;
                uint16_t sc0 = (uint16_t)pp[16] | ((uint16_t)pp[17] << 8);
                uint16_t sc1 = (uint16_t)pp[18] | ((uint16_t)pp[19] << 8);
                uint16_t sc2 = (uint16_t)pp[20] | ((uint16_t)pp[21] << 8);
                uint16_t sc3 = (uint16_t)pp[22] | ((uint16_t)pp[23] << 8);
                uint16_t d_bits = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
                float d = __half2float(__ushort_as_half(d_bits));
                uint16_t sw = (ib >> 1) == 0 ? sc0 : ((ib >> 1) == 1 ? sc1 : ((ib >> 1) == 2 ? sc2 : sc3));
                int sh = 6 * (ib & 1) + (hi16 ? 3 : 0);
                d_16 = d * (float)(2 * ((sw >> sh) & 7) + 1) * 0.125f * tensor_scale;
                uint8_t qhb = pp[2 * ib + hi16];
                idx2[0] = (uint32_t)bc[4 * ib + 2 * hi16]     | (((uint32_t)qhb << 8) & 0x700u);
                idx2[1] = (uint32_t)bc[4 * ib + 2 * hi16 + 1] | (((uint32_t)qhb << 4) & 0x700u);
                dlt2[0] = (qhb & 0x08u) ? -1 : 1;
                dlt2[1] = (qhb & 0x80u) ? -1 : 1;
            }
#pragma unroll
            for (int sub8 = 0; sub8 < 2; ++sub8) {
                uint64_t g64 = QSC_IQ1S_GRID[idx2[sub8]];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int8_t tr = (int8_t)((g64 >> (8 * j)) & 0xFFu);
                    qb[sub8 * 8 + j] = (int8_t)(8 * (int)tr + dlt2[sub8]);
                }
            }
            break;
        }
        case QSC_FMT_F32:
        case QSC_FMT_F16:
        case QSC_FMT_BF16: {
            float vals[16];
            float amax = 0.f;
            int base = sub16_idx * 16;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                float v = (fmt == QSC_FMT_F32)
                    ? (((const float*)row_codes)[base + j] * tensor_scale)
                    : ((fmt == QSC_FMT_F16)
                        ? (__half2float(((const __half*)row_codes)[base + j]) * tensor_scale)
                        : (lf_bf(((const bf16_t*)row_codes)[base + j]) * tensor_scale));
                vals[j] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            d_16 = amax / 127.f;
            float inv = (amax > 0.f) ? (127.f / amax) : 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                int q = max(-127, min(127, __float2int_rn(vals[j] * inv)));
                qb[j] = (int8_t)q;
            }
            break;
        }
        default: {
            d_16 = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) qb[j] = 0;
            break;
        }
    }

#pragma unroll
    for (int w = 0; w < 4; ++w) {
        q4[w] = (uint32_t)(uint8_t)qb[4 * w + 0]
              | ((uint32_t)(uint8_t)qb[4 * w + 1] << 8)
              | ((uint32_t)(uint8_t)qb[4 * w + 2] << 16)
              | ((uint32_t)(uint8_t)qb[4 * w + 3] << 24);
    }
}

LF_DEV float qsc_read_scalar_elem(int fmt, const uint8_t* row_codes, int col, float tensor_scale) {
    if (fmt == QSC_FMT_F32) {
        return ((const float*)row_codes)[col] * tensor_scale;
    } else if (fmt == QSC_FMT_F16) {
        return __half2float(((const __half*)row_codes)[col]) * tensor_scale;
    } else {
        return lf_bf(((const bf16_t*)row_codes)[col]) * tensor_scale;
    }
}

LF_DEV void qsc_write_out_elem(void* out, int64_t idx, int col, float val, int mode, float softcap, int unpadded_n) {
    if (mode == 0) {
        ((bf16_t*)out)[idx] = lf_tobf(val);
    } else if (unpadded_n > 0 && col >= unpadded_n) {
        ((float*)out)[idx] = -INFINITY;
    } else if (mode == 2 && softcap > 0.f) {
        ((float*)out)[idx] = softcap * tanhf(val / softcap);
    } else {
        ((float*)out)[idx] = val;
    }
}

// Inkling SiTU (`act_kind == 0`), standard SwiGLU (`act_kind == 1`), or GLM-5 clamped SwiGLU (`act_kind == 2`).
LF_DEV float qsc_moe_act(float gate, float up, int act_kind, float gate_cap, float up_cap) {
    if (act_kind == 0) {
        float g = (gate_cap > 0.f) ? (gate_cap * tanhf(gate / gate_cap)) : gate;
        float act = g * lf_sigmoid(gate);
        float lin = (up_cap > 0.f) ? (up_cap * tanhf(up / up_cap)) : up;
        return act * lin;
    } else if (act_kind == 2) {
        float g = (gate_cap > 0.f && gate > gate_cap) ? gate_cap : gate;
        float u = (up_cap > 0.f) ? fminf(fmaxf(up, -up_cap), up_cap) : up;
        return lf_silu(g) * u;
    } else {
        return lf_silu(gate) * up;
    }
}
