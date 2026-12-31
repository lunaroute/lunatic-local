// Metal-only direct GGUF graph. The frame contains the logical position and
// active token count; recorded dispatches never bake in a cache position.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if OP == 12
#define GLIMMER_TILE 16u
#define GLIMMER_BN 8u
#define GLIMMER_KS ((QTYPE == 12) ? 64u : 32u)
#elif OP == 10
#define GLIMMER_TILE 32u
#define GLIMMER_BN 16u
#define GLIMMER_KS ((QTYPE == 12) ? 64u : 16u)
#elif OP == 5
#define GLIMMER_TILE 32u
#define GLIMMER_BN 32u
#define GLIMMER_KS 32u
#else
#define GLIMMER_TILE 64u
#define GLIMMER_BN 64u
#define GLIMMER_KS 32u
#endif
#define GLIMMER_SMALL (OP == 10 || OP == 12)
#define GLIMMER_COLS ((GLIMMER_SMALL && QTYPE != 12) ? (GLIMMER_TILE / 8u) : 2u)
#define GLIMMER_ROWS (GLIMMER_TILE / 16u)
#define GLIMMER_SUB_M (GLIMMER_COLS * 8u)
#define GLIMMER_SUB_N (GLIMMER_ROWS * 8u)
#ifndef KV_Q8
#define KV_Q8 0
#endif
#ifndef KV_PAGED
#define KV_PAGED 0
#endif

// Require M or N sub-tile divisible by 16 via preprocessor macros (M5 NAX rule #80).
#if (OP == 5 || OP == 6 || OP == 10 || OP == 12) && \
    ((GLIMMER_REQUEST_MPP > 0) || (LUNATIC_HAS_NAX && GLIMMER_REQUEST_MPP >= 0)) && \
    __METAL_VERSION__ >= 400 && defined(__HAVE_TENSOR__) && \
    (GLIMMER_SUB_M % 16u == 0u || GLIMMER_SUB_N % 16u == 0u)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define GLIMMER_MPP 1
#else
#define GLIMMER_MPP 0
#endif
using namespace metal;
struct Frame { uint pos, n, flags, n_segs; };
struct Params { uint k, m, ring, window; float eps, theta, scale, cap; };

#if KV_PAGED && !KV_Q8
// 32-token paged FP16 KV layout: [ring/32, kv_heads, K[32][128] + V[128][32]] (32 KiB/page for kv=2).
inline float4 kv_paged_k(device const half4 *cache, uint phys, uint kv_heads, uint kvh, uint i) {
    device const half *ch = reinterpret_cast<device const half *>(cache);
    ulong base = (ulong(phys >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u;
    return float4(*reinterpret_cast<device const half4 *>(ch + base + ulong(phys & 31u) * 128u + ulong(i) * 4u));
}
inline float4 kv_paged_v(device const half4 *cache, uint phys, uint kv_heads, uint kvh, uint i) {
    device const half *ch = reinterpret_cast<device const half *>(cache);
    ulong base = (ulong(phys >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8192u + 4096u + ulong(i) * 128u + ulong(phys & 31u);
    return float4(float(ch[base]), float(ch[base + 32u]), float(ch[base + 64u]), float(ch[base + 96u]));
}
#elif KV_PAGED && KV_Q8
// 32-token paged INT8 KV layout: [ring/32, kv_heads, K_i8[32][128] (4096B) + V_i8[128][32] (4096B) + K_scale[32] (64B) + V_scale[32] (64B)] = 8320 B/page/head.
inline float4 kv_paged_q8_k(device const uint *cache, uint phys, uint kv_heads, uint kvh, uint i) {
    device const int8_t *cb = reinterpret_cast<device const int8_t *>(cache);
    ulong base = (ulong(phys >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
    ulong pt = ulong(phys & 31u);
    float kd = float(*reinterpret_cast<device const half *>(cb + base + 8192u + pt * 2u));
    char4 kq = *reinterpret_cast<device const char4 *>(cb + base + pt * 128u + ulong(i) * 4u);
    return float4(kq) * kd;
}
inline float4 kv_paged_q8_v(device const uint *cache, uint phys, uint kv_heads, uint kvh, uint i) {
    device const int8_t *cb = reinterpret_cast<device const int8_t *>(cache);
    ulong base = (ulong(phys >> 5u) * ulong(kv_heads) + ulong(kvh)) * 8320u;
    ulong pt = ulong(phys & 31u);
    float vd = float(*reinterpret_cast<device const half *>(cb + base + 8256u + pt * 2u));
    ulong vb = base + 4096u + ulong(i) * 128u + pt;
    return float4(float(cb[vb]), float(cb[vb + 32u]), float(cb[vb + 64u]), float(cb[vb + 96u])) * vd;
}
#endif

// Specialize mixed GGUF layouts at pipeline creation.
#define IQ_GROUPED (QTYPE==16 || QTYPE==17 || QTYPE==18 || QTYPE==21 || QTYPE==22)
#if IQ_GROUPED
#if QTYPE == 18 || QTYPE == 21
constant uint iq_grid[] = { IQ_GRID };
#else
constant uint2 iq_grid[] = { IQ_GRID };
#endif
constant uint2 iq_masks[] = { IQ_MASKS };
#if QTYPE == 16 || QTYPE == 18
// XXS packs four 7-bit signs and a 4-bit scale at a two-byte alignment.
inline uint iq_aux(device const uchar *block,uint j) {
    device const ushort *p=reinterpret_cast<device const ushort *>(block+(QTYPE==16 ? 6+8*j : 66+4*j));
    return uint(p[0])|(uint(p[1])<<16);
}
#endif
inline void iq_unpack(device const uchar *block,uint group,thread float4 &lo,thread float4 &hi) {
#if QTYPE == 17
    uint code=reinterpret_cast<device const ushort *>(block)[1+group];
    uint2 grid=iq_grid[code&511];
    uint2 mask=iq_masks[code>>9];
#elif QTYPE == 16 || QTYPE == 18
    uint2 mask=iq_masks[(iq_aux(block,group/4)>>(7*(group%4)))&127];
#if QTYPE == 16
    uint2 grid=iq_grid[block[2+8*(group/4)+group%4]];
#else
    uint2 grid=uint2(iq_grid[block[2+2*group]],iq_grid[block[3+2*group]]);
#endif
#else
    uint high=(block[66+group/4]>>(2*(group%4)))&3;
#if QTYPE == 22
    uint2 grid=iq_grid[block[2+group]+256*high];
    uint2 mask=iq_masks[block[34+group]];
#else
    uint2 grid=uint2(iq_grid[block[2+2*group]+256*(high&1)],iq_grid[block[3+2*group]+128*(high&2)]);
    uint2 mask=iq_masks[block[74+group]];
#endif
#endif
    // Nonzero magnitudes prevent the negation increment carrying across bytes.
    uint2 signedg=(grid^mask)+(mask&0x01010101u);
    lo=float4(as_type<char4>(signedg.x));
    hi=float4(as_type<char4>(signedg.y));
}
inline float iq_scale(device const uchar *block,uint sub) {
    float d=float(*reinterpret_cast<device const half *>(block));
#if QTYPE == 16 || QTYPE == 18
    return d*(0.5f+float(iq_aux(block,sub/2)>>28))*(QTYPE==16 ? 0.25f : 0.5f);
#elif QTYPE == 21
    return d*(1+2*((block[106+sub/4]>>(4*((sub/2)%2)))&15));
#else
    uint s=(block[(QTYPE==17 ? 66 : 74)+sub/2]>>(4*(sub%2)))&15;
    return d*(0.125f+0.25f*s);
#endif
}
inline float4 unpack4(device const uchar *block, uint offset) {
    uint group = offset >> 3u;
    uint sub = offset >> 4u;
    float4 lo, hi;
    iq_unpack(block, group, lo, hi);
    return iq_scale(block, sub) * (((offset & 4u) != 0u) ? hi : lo);
}
#elif QTYPE == 10
inline float4 unpack4(device const uchar *block,uint offset) {
    uint sc=block[offset/16];
    float2 dm=float2(*reinterpret_cast<device const half2 *>(block+80));
    uint q=*reinterpret_cast<device const uint *>(block+16+(offset/128)*32+offset%32);
    uchar4 codes=as_type<uchar4>((q>>(2*((offset/32)%4)))&0x03030303u);
    return float4(codes)*(dm.x*(sc&15))-dm.y*(sc>>4);
}
#elif QTYPE == 0 || QTYPE == 1
inline float4 unpack4(device const uchar *block,uint offset) {
#if QTYPE == 0
    return reinterpret_cast<device const float4 *>(block)[offset/4];
#else
    return float4(reinterpret_cast<device const half4 *>(block)[offset/4]);
#endif
}
#elif QTYPE == 2 || QTYPE == 3 || QTYPE == 6 || QTYPE == 7 || QTYPE == 8 || QTYPE == 20 || QTYPE == 23
#if QTYPE == 20 || QTYPE == 23
constant char iq_values[] = { IQ_GRID };
#endif
inline float4 unpack4(device const uchar *block,uint offset) {
    uint j=offset/32, l=offset%32;
#if QTYPE == 23
    uint high=reinterpret_cast<device const ushort *>(block)[1];
    uint sc=((block[4+j/2]>>(4*(j%2)))&15)|(((high>>(2*j))&3)<<4);
    float d=float(*reinterpret_cast<device const half *>(block))*(int(sc)-32);
    device const uchar *codes=block+8+16*j;
#else
    block+=j*(BLOCK_BYTES/8);
    float d=float(*reinterpret_cast<device const half *>(block));
#if QTYPE == 8
    device const char2 *v=reinterpret_cast<device const char2 *>(block+2+l);
    return d*float4(char4(v[0],v[1]));
#else
    device const uchar *codes=block+BLOCK_BYTES/8-16;
#endif
#endif
#if QTYPE != 8
    device const uchar2 *v=reinterpret_cast<device const uchar2 *>(codes+l%16);
    uchar4 q=(uchar4(v[0],v[1])>>(4*(l/16)))&uchar(15);
#if QTYPE == 20 || QTYPE == 23
    return d*float4(iq_values[q.x],iq_values[q.y],iq_values[q.z],iq_values[q.w]);
#else
#if QTYPE == 6 || QTYPE == 7
    uint h=(codes-4)[l/8]>>(l%8);
    q|=uchar4((uint4(h)>>uint4(0,1,2,3))&1u)<<4;
#endif
#if QTYPE == 3 || QTYPE == 7
    return d*float4(q)+float(reinterpret_cast<device const half *>(block)[1]);
#else
    return d*(float4(q)-(QTYPE==2 ? 8.f : 16.f));
#endif
#endif
#endif
}
#elif QTYPE == 30
inline float4 unpack4(device const uchar *block, uint offset) {
    return as_type<float4>(uint4(reinterpret_cast<device const ushort4 *>(block)[offset/4]) << 16);
}
#elif QTYPE == 11 || QTYPE == 13 || QTYPE == 14
// Q3_K and Q6_K blocks are only two-byte aligned.
inline uchar4 bytes4(device const uchar *ptr) {
    device const uchar2 *v = reinterpret_cast<device const uchar2 *>(ptr);
    return uchar4(v[0],v[1]);
}
inline float4 unpack4(device const uchar *block, uint offset) {
    uint j=offset/32, l=offset%32, sub=offset/16;
#if QTYPE == 11
    uint scale=((block[96+sub%8] >> (4*(sub/8))) & 15) |
               (((block[104+sub%4] >> (2*(sub/4))) & 3) << 4);
    float d=float(*reinterpret_cast<device const half *>(block+108))*(int(scale)-32);
    uchar4 low=(bytes4(block+32+32*(j/4)+l) >> (2*(j%4))) & uchar(3);
    uchar4 high=(bytes4(block+l) >> j) & uchar(1);
    return d*(float4(low + (high << 2))-4.f);
#elif QTYPE == 13
    float2 dm=float2(*reinterpret_cast<device const half2 *>(block));
    device const uchar *s=block+4;
    uint d=j<4 ? s[j]&63 : (s[j+4]&15)|((s[j-4]>>6)<<4);
    uint z=j<4 ? s[j+4]&63 : (s[j+4]>>4)|((s[j]>>6)<<4);
    uchar4 low=(bytes4(block+48+32*(j/2)+l) >> (4*(j%2))) & uchar(15);
    uchar4 high=(bytes4(block+16+l) >> j) & uchar(1);
    return float4(low + (high << 4))*(dm.x*d)-dm.y*z;
#else
    float d=float(*reinterpret_cast<device const half *>(block+208))*float(as_type<char>(block[192+sub]));
    uchar4 low=(bytes4(block+64*(j/4)+32*(j%2)+l) >> (4*((j/2)%2))) & uchar(15);
    uchar4 high=(bytes4(block+128+32*(j/4)+l) >> (2*(j%4))) & uchar(3);
    return d*(float4(low + (high << 4))-32.f);
#endif
}
#endif

#if QTYPE == 12
// The low and high nibbles of 32 consecutive bytes encode two 32-wide
// groups. Decode their six-bit scale/min pairs together, without divergence.
inline void q4_pair(device const uchar *block, uint pair,
                    thread float2 &scale, thread float2 &bias) {
    float2 dm = float2(*reinterpret_cast<device const half2 *>(block));
    device const uchar2 *s = reinterpret_cast<device const uchar2 *>(block+4);
    uint2 a = uint2(s[pair%2]), b = uint2(s[2+pair%2]), c = uint2(s[4+pair%2]);
    uint2 d = pair<2 ? a&63u : (c&15u) | ((a>>6)<<4);
    uint2 z = pair<2 ? b&63u : (c>>4) | ((b>>6)<<4);
    scale = dm.x * float2(d);
    bias = dm.y * float2(z);
}
inline float4 unpack4(device const uchar *block, uint offset) {
    uint pair = offset >> 6u;
    uint in_pair = offset & 63u;
    uint hi_half = in_pair >> 5u;
    uint col = in_pair & 31u;
    float2 scale, bias;
    q4_pair(block, pair, scale, bias);
    uint codes = *reinterpret_cast<device const uint *>(block + 16u + pair * 32u + col);
    uint nibs = hi_half ? ((codes >> 4u) & 0x0f0f0f0fu) : (codes & 0x0f0f0f0fu);
    float s = hi_half ? scale.y : scale.x;
    float b = hi_half ? bias.y : bias.x;
    return float4(as_type<uchar4>(nibs)) * s - b;
}
#endif

#if OP == 0
// Eight rows per threadgroup. Q3_K, Q4_K and grouped IQ use two SIMD
// groups of four rows to reuse each activation across four dot products.
kernel void main0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Frame &f [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                  uint2 grid [[threadgroups_per_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows=(QTYPE==8 || QTYPE==11 || QTYPE==12 || IQ_GROUPED) ? 4 : 2;
    constexpr uint lanes=rows*4;
    uint row = group.x * 8 + sg*rows;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    // The target head scores the final row for prefill, segment ends for
    // decisions, or every row for decode-equivalent sampled verification.
    uint t = (p.ring && f.flags == 1u) ? f_ext[520u + group.y] : (p.ring && grid.y == 1u ? f.n - 1u : group.y);
    if (row >= p.m) return;
    float sums[rows] = {};
    uint pair = lane/2 % 4, j = (lane%2)*16, a = pair*2;
    uint nb = p.k / 256;
    for (uint b = lane/lanes; b < nb; b += 32/lanes) {
#if QTYPE == 8
      uint j8 = (lane >> 1u) & 7u, half16 = lane & 1u;
      device const float4 *v = reinterpret_cast<device const float4 *>(x + t * p.k + b * 256u + j8 * 32u + half16 * 16u);
#elif QTYPE == 10
      uint col=(lane%4)*8, half_idx=(lane/4)%2;
      device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.k+b*256+half_idx*128+col);
#elif QTYPE == 12
      // Two blocks per SIMD group divide both 26- and 78-block FFN rows exactly.
      uint plane=(lane/4)%4, col=(lane%4)*8;
      device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.k+b*256+plane*64+col);
      // Factor the minimum correction out of the per-weight dot products.
      float2 vsum=float2(dot(v[0]+v[1],float4(1)),dot(v[8]+v[9],float4(1)));
#elif IQ_GROUPED
      uint sub=lane%16;
      device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.k+b*256+sub*16);
#elif QTYPE == 11
      // Q3_K: pair the two 128-wide halves. Each lane reuses one scale
      // byte and one sign mask for both halves of a 16-element group.
      uint sub=(lane/2)%8, plane=sub/2, shift=2*plane, col=(lane%4)*8;
      device const float4 *v = reinterpret_cast<device const float4 *>(x + t*p.k + b*256 + plane*32 + col);
#else
      device const float4 *v = reinterpret_cast<device const float4 *>(x + t*p.k + b*256 + pair*64 + j);
#endif
      #pragma unroll
      for (uint r=0; r<rows; ++r) {
        if (row+r>=p.m) continue;
        device const uchar *block = w + ulong((row+r) * nb + b) * BLOCK_BYTES;
#if QTYPE == 8
        device const uchar *b32 = block + j8 * 34u;
        float d = float(*reinterpret_cast<device const half *>(b32));
        device const char2 *c2 = reinterpret_cast<device const char2 *>(b32 + 2u + half16 * 16u);
        float acc8 = dot(float4(char4(c2[0], c2[1])), v[0])
                   + dot(float4(char4(c2[2], c2[3])), v[1])
                   + dot(float4(char4(c2[4], c2[5])), v[2])
                   + dot(float4(char4(c2[6], c2[7])), v[3]);
        sums[r] += d * acc8;
#elif QTYPE == 10
        // One eight-byte load supplies all four 2-bit planes.
        float2 dm=float2(*reinterpret_cast<device const half2 *>(block+80));
        device const uint *codes=reinterpret_cast<device const uint *>(block+16+half_idx*32+col);
        uint2 packed=uint2(codes[0],codes[1]);
        #pragma unroll
        for(uint u=0;u<4;++u) {
            uint sc=block[half_idx*8+u*2+col/16];
            uint2 bits=(packed>>(2*u))&0x03030303u;
            float d=dm.x*(sc&15), z=dm.y*(sc>>4);
            sums[r]+=dot(float4(as_type<uchar4>(bits.x))*d-z,v[u*8])+dot(float4(as_type<uchar4>(bits.y))*d-z,v[u*8+1]);
        }
#elif IQ_GROUPED
        float4 l0,h0,l1,h1;
        iq_unpack(block,sub*2,l0,h0);
        iq_unpack(block,sub*2+1,l1,h1);
        sums[r]+=iq_scale(block,sub)*(dot(v[0],l0)+dot(v[1],h0)+dot(v[2],l1)+dot(v[3],h1));
#elif QTYPE == 11
        uint sc=block[96+sub], ext=block[104+sub%4] >> (2*(sub/4));
        float d=float(*reinterpret_cast<device const half *>(block+108));
        float2 scales=d*(float2((sc&15)|((ext&3)<<4),(sc>>4)|(ext&48))-32.f);
        float2 acc=0;
        #pragma unroll
        for (uint u=0;u<2;++u) {
            device const uchar *ptr=block+col+4*u;
            uint mask=as_type<uint>(bytes4(ptr)) >> plane;
            uint low=(as_type<uint>(bytes4(ptr+32)) >> shift) & 0x03030303u;
            uint high=(as_type<uint>(bytes4(ptr+64)) >> shift) & 0x03030303u;
            low |= (mask&0x01010101u)<<2;
            high |= (mask&0x10101010u)>>2;
            acc.x+=dot(float4(as_type<uchar4>(low))-4.f,v[u]);
            acc.y+=dot(float4(as_type<uchar4>(high))-4.f,v[u+32]);
        }
        sums[r]+=dot(acc,scales);
#elif QTYPE == 12
        float2 scale,bias;
        q4_pair(block,plane,scale,bias);
        uint2 codes=*reinterpret_cast<device const uint2 *>(block+16+plane*32+col);
        uint2 lo=codes&0x0f0f0f0fu, hi=(codes>>4)&0x0f0f0f0fu;
        float2 acc=float2(dot(float4(as_type<uchar4>(lo.x)),v[0])+dot(float4(as_type<uchar4>(lo.y)),v[1]),
                          dot(float4(as_type<uchar4>(hi.x)),v[8])+dot(float4(as_type<uchar4>(hi.y)),v[9]));
        sums[r]+=dot(acc,scale)-dot(vsum,bias);
#elif QTYPE == 13
        float2 dm = float2(*reinterpret_cast<device const half2 *>(block));
        device const uchar *s = block + 4;
        // Q4_K and Q5_K share eight six-bit scales and minima.
        uint2 d, z;
        if (a < 4) {
            d = uint2(s[a], s[a+1]) & 63u;
            z = uint2(s[a+4], s[a+5]) & 63u;
        } else {
            uint2 hi = uint2(s[a+4], s[a+5]);
            d = (hi & 15u) | ((uint2(s[a-4], s[a-3]) >> 6) << 4);
            z = (hi >> 4) | ((uint2(s[a], s[a+1]) >> 6) << 4);
        }
        device const uchar4 *codes = reinterpret_cast<device const uchar4 *>(block + 48 + pair * 32 + j);
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            uchar4 q = codes[u];
            uchar4 low=q&uchar(15), high=q>>4;
            uint msb=(*reinterpret_cast<device const uint *>(block+16+j+4*u))>>a;
            low |= as_type<uchar4>((msb&0x01010101u)<<4);
            high |= as_type<uchar4>((msb&0x02020202u)<<3);
            float4 lo = float4(low) * (dm.x * d.x) - dm.y * z.x;
            float4 hi = float4(high) * (dm.x * d.y) - dm.y * z.y;
            sums[r] += dot(lo, v[u]) + dot(hi, v[u+8]);
        }
#else
        #pragma unroll
        for (uint u=0; u<4; ++u) {
            uint off=pair*64+j+u*4;
            sums[r]+=dot(unpack4(block,off),v[u])+dot(unpack4(block,off+32),v[u+8]);
        }
#endif
      }
    }
    for (uint r=0; r<rows; ++r) {
        float val = simd_sum(sums[r]);
        if (p.ring) {
            val *= p.scale;
            // tanh rounds to ±1 at this magnitude in FP32. Bound the fast
            // Metal implementation to avoid overflow in saturated logits.
            if (p.cap > 0) val = p.cap * tanh(clamp(val / p.cap, -10.f, 10.f));
        }
        if (lane == 0 && row+r < p.m) out[group.y*p.m + row+r] = val;
    }
}
#elif OP == 5 || OP == 6 || OP == 10 || OP == 12
// Short verifiers produce 8x16 or 16x32 outputs and load activations directly
// from padded scratch. Longer prefill tiles share activations across SIMD groups.
// Keep FP32 SLM + accumulators across all 20 GGML types (< 1e-4 precision).
kernel void main0(device const uchar *w [[buffer(0)]], device float *x [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Frame &f [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                  uint i [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    constexpr bool small = GLIMMER_SMALL;
    constexpr uint tile = GLIMMER_TILE;
    constexpr uint bn = GLIMMER_BN;
    constexpr uint ks = GLIMMER_KS;
    constexpr uint cols = GLIMMER_COLS;
    constexpr uint rows = GLIMMER_ROWS;
    constexpr uint groups = tile / (cols * 8u);
    threadgroup float sw[tile * ks], sx[small ? 1u : tile * 32u];
    uint tr = (sg / groups) * rows * 8u, wr = (sg % groups) * cols * 8u;
    uint x_off = p.ring;
    uint n_valid = f.n > x_off ? f.n - x_off : 0u;
    uint n_base = g.y * bn;
#if GLIMMER_MPP
    constexpr int M = int(cols * 8u), N = int(rows * 8u), K = int(ks);
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        M, N, K, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
    using Tile = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>;
#if OP == 10 || OP == 12
    using Input = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
#else
    using Input = Tile;
#endif
    auto acc = op.get_destination_cooperative_tensor<Tile, Input, float>();
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j)
        if (acc.is_valid_element(j)) acc[j] = 0.f;
#else
    simdgroup_float8x8 acc[rows][cols];
    #pragma unroll
    for (uint a = 0; a < rows; ++a)
        #pragma unroll
        for (uint b = 0; b < cols; ++b)
            acc[a][b] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
#endif
    uint nb = p.k >> 8u;
    for (uint k = 0; k < p.k; k += ks) {
        if (small) simdgroup_barrier(mem_flags::mem_threadgroup);
#if QTYPE == 12 && (OP == 10 || OP == 12)
        uint row = min(g.x * tile + (i >> 1u), p.m - 1u), col = (i & 1u) * 16u, pair = (k >> 6u) & 3u;
        device const uchar *block = w + ulong(row * nb + (k >> 8u)) * BLOCK_BYTES;
        float2 scale, bias;
        q4_pair(block, pair, scale, bias);
        uint4 codes = *reinterpret_cast<device const uint4 *>(block + 16u + pair * 32u + col);
        #pragma unroll
        for (uint a = 0; a < 4u; ++a) {
            threadgroup float4 *dst = reinterpret_cast<threadgroup float4 *>(sw + (i >> 1u) * 64u + col + 4u * a);
            dst[0] = float4(as_type<uchar4>(codes[a] & 0x0f0f0f0fu)) * scale.x - bias.x;
            dst[8] = float4(as_type<uchar4>((codes[a] >> 4u) & 0x0f0f0f0fu)) * scale.y - bias.y;
        }
#else
        #pragma unroll
        for (uint halfTile = 0; halfTile < (small ? 2u : 1u); ++halfTile) {
            uint ix = i + halfTile * 32u;
            uint r = ix / (ks / 8u), col = (ix % (ks / 8u)) * 8u, row = min(g.x * tile + r, p.m - 1u), tok = n_base + r;
            device const uchar *block = w + ulong(row * nb + (k >> 8u)) * BLOCK_BYTES;
#if IQ_GROUPED
            float4 lo, hi;
            iq_unpack(block, (k % 256u + col) / 8u, lo, hi);
            float scale = iq_scale(block, (k % 256u + col) / 16u);
#elif QTYPE == 12
            uint j = (k >> 5u) & 7u;
            uint4 pv = *reinterpret_cast<device const uint4 *>(block);
            half2 d_dm = as_type<half2>(pv.x);
            uint sc, mn;
            if (j < 4u) {
                uint s8 = j * 8u;
                sc = (pv.y >> s8) & 63u;
                mn = (pv.z >> s8) & 63u;
            } else {
                uint s8 = (j - 4u) * 8u;
                uint pw = (pv.w >> s8) & 0xFFu;
                sc = (pw & 0xFu) | (((pv.y >> (s8 + 6u)) & 3u) << 4u);
                mn = (pw >> 4u)  | (((pv.z >> (s8 + 6u)) & 3u) << 4u);
            }
            float ds = float(d_dm.x) * float(sc), zs = float(d_dm.y) * float(mn);
            uint2 qw = (*reinterpret_cast<device const uint2 *>(block + 16u + (j >> 1u) * 32u + col) >> ((j & 1u) * 4u)) & 0x0f0f0f0fu;
            float4 v0 = fma(float4(as_type<uchar4>(qw.x)), ds, -zs);
            float4 v1 = fma(float4(as_type<uchar4>(qw.y)), ds, -zs);
#endif
            for (uint a = 0; a < 2u; ++a) {
#if IQ_GROUPED
                float4 values = (a == 0 ? lo : hi) * scale;
#elif QTYPE == 12
                float4 values = (a == 0) ? v0 : v1;
#else
                float4 values = unpack4(block, k % 256u + col + a * 4u);
#endif
                *reinterpret_cast<threadgroup float4 *>(sw + ix * 8u + a * 4u) = values;
                if (!small) *reinterpret_cast<threadgroup float4 *>(sx + i * 8u + a * 4u) =
                    (tok < n_valid) ? *reinterpret_cast<device const float4 *>(x + (x_off + tok) * p.k + k + col + a * 4u) : float4(0.f);
            }
        }
#endif
        if (small) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
#if GLIMMER_MPP
        auto weights = Tile(sw + wr * ks, dextents<int32_t, 2>(K, M), array<int32_t, 2>{1, K});
#if OP == 10 || OP == 12
        // Direct device loads read an N-row tile; callers must size scratch x for >= x_off + round_up(n_valid, BN) rows.
        uint in_tok = n_base + tr;
        uint safe_in_tok = n_valid > 0u ? min(in_tok, n_valid - 1u) : 0u;
        auto inputs = Input(x + (x_off + safe_in_tok) * p.k + k, dextents<int32_t, 2>(K, N), array<int32_t, 2>{1, int(p.k)});
#else
        auto inputs = Input(sx + tr * ks, dextents<int32_t, 2>(K, N), array<int32_t, 2>{1, K});
#endif
        op.run(weights, inputs, acc);
#else
        #pragma unroll
        for (uint j0 = 0; j0 < ks; j0 += 8u) {
            simdgroup_float8x8 mx[rows], mw[cols];
            #pragma unroll
            for (uint a = 0; a < rows; ++a) {
                if (small) {
                    uint in_tok = n_base + tr + a * 8u;
                    uint safe_in_tok = n_valid > 0u ? min(in_tok, n_valid - 1u) : 0u;
                    simdgroup_load(mx[a], x + (x_off + safe_in_tok) * p.k + k + j0, p.k);
                } else {
                    simdgroup_load(mx[a], sx + (tr + a * 8u) * 32u + j0, 32u);
                }
            }
            #pragma unroll
            for (uint b = 0; b < cols; ++b)
                simdgroup_load(mw[b], sw + (wr + b * 8u) * ks + j0, ks, ulong2(0), true);
            #pragma unroll
            for (uint a = 0; a < rows; ++a)
                #pragma unroll
                for (uint b = 0; b < cols; ++b)
                    simdgroup_multiply_accumulate(acc[a][b], mx[a], mw[b], acc[a][b]);
        }
#endif
        if (!small) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#if GLIMMER_MPP
    #pragma unroll
    for (uint16_t j = 0; j < acc.get_capacity(); ++j) {
        if (acc.is_valid_element(j)) {
            auto coord = acc.get_multidimensional_index(j);
            uint t = n_base + tr + uint(coord[0]);
            uint row = g.x * tile + wr + uint(coord[1]);
            if (t < n_valid && row < p.m) out[t * p.m + row] = acc[j];
        }
    }
#else
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *stg = sw + sg * 64u;
    uint lt0 = lane >> 3u, lr = lane & 7u, lt1 = lt0 + 4u;
    #pragma unroll
    for (uint a = 0; a < rows; ++a) {
        uint tok0 = n_base + tr + a * 8u;
        #pragma unroll
        for (uint b = 0; b < cols; ++b) {
            uint row0 = g.x * tile + wr + b * 8u;
            if (tok0 + 8u <= n_valid && row0 + 8u <= p.m) {
                simdgroup_store(acc[a][b], out + tok0 * p.m + row0, p.m);
            } else if (tok0 < n_valid && row0 < p.m) {
                simdgroup_store(acc[a][b], stg, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (tok0 + lt0 < n_valid && row0 + lr < p.m)
                    out[(tok0 + lt0) * p.m + row0 + lr] = stg[lt0 * 8u + lr];
                if (tok0 + lt1 < n_valid && row0 + lr < p.m)
                    out[(tok0 + lt1) * p.m + row0 + lr] = stg[lt1 * 8u + lr];
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
#endif
}
#elif OP == 1 || OP == 7
// Pre-norm or fused post-norm + residual. 256 threads per token.
kernel void main0(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                  device float *out [[buffer(2)]],
#if OP == 7
                  device float *taps [[buffer(3)]], constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
#else
                  constant Frame &f [[buffer(3)]], constant Params &p [[buffer(4)]],
#endif
                  uint t [[threadgroup_position_in_grid]],
                  uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (t >= f.n) return;
    x += t*p.k; out += t*p.k;
    threadgroup float sums[8];
    float ss = 0;
    for (uint j=i;j<p.k;j+=256) ss += x[j]*x[j];
    ss = simd_sum(ss);
    if (!lane) sums[i/32] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = rsqrt(simd_sum(lane < 8 ? sums[lane] : 0.f) / p.k + p.eps);
    for (uint j=i;j<p.k;j+=256) {
        out[j] = x[j]*r*w[j] + (p.m ? out[j] : 0.f);
#if OP == 7
        taps[(t*5+p.ring)*p.k+j]=out[j];
#endif
    }
}
#elif OP == 14
// Fused post-norm + residual (+ optional tap) + next pre-norm. 256 threads/token.
kernel void main0(device const float *proj [[buffer(0)]], device const float *w_post [[buffer(1)]],
                  device float *x [[buffer(2)]], device const float *w_next [[buffer(3)]],
                  device float *norm_out [[buffer(4)]], device float *taps [[buffer(5)]],
                  constant Frame &f [[buffer(6)]], constant Params &p [[buffer(7)]],
                  uint t [[threadgroup_position_in_grid]],
                  uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    if (t >= f.n) return;
    uint h = p.k;
    proj += t * h; x += t * h; norm_out += t * h;
    threadgroup float sums[8], sums2[8];
    float ss1 = 0.f;
    for (uint j = i; j < h; j += 256u) {
        float v = proj[j];
        ss1 += v * v;
    }
    ss1 = simd_sum(ss1);
    if (!lane) sums[i >> 5u] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r1 = rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.f) / float(h) + p.eps);
    float reg[26];
    float ss2 = 0.f;
    uint n_elems = (h + 255u) / 256u;
    if (n_elems <= 26u) {
        for (uint k = 0u, j = i; j < h; ++k, j += 256u) {
            float xv = x[j] + proj[j] * r1 * w_post[j];
            reg[k] = xv;
            x[j] = xv;
            if (p.m) taps[(t * 5u + p.ring) * h + j] = xv;
            ss2 += xv * xv;
        }
    } else {
        for (uint j = i; j < h; j += 256u) {
            float xv = x[j] + proj[j] * r1 * w_post[j];
            x[j] = xv;
            if (p.m) taps[(t * 5u + p.ring) * h + j] = xv;
            ss2 += xv * xv;
        }
    }
    ss2 = simd_sum(ss2);
    if (!lane) sums2[i >> 5u] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r2 = rsqrt(simd_sum(lane < 8u ? sums2[lane] : 0.f) / float(h) + p.theta);
    if (n_elems <= 26u) {
        for (uint k = 0u, j = i; j < h; ++k, j += 256u)
            norm_out[j] = reg[k] * r2 * w_next[j];
    } else {
        for (uint j = i; j < h; j += 256u)
            norm_out[j] = x[j] * r2 * w_next[j];
    }
}
#elif OP == 24
// Fused post-norm + residual (+ optional tap) + next pre-norm + inline INT8 quant_act
// (exact 64-elem groups per simdgroup, vectorized float2 loads/stores).
// Params: p.k = h (multiple of 64), p.m = tap_en, p.ring = tap_idx,
//         p.window = (storage_rows << 1) | write_norm, p.eps = eps_post, p.theta = eps_next.
// Grid: f.n, 256 threads/TG (8 simdgroups).
kernel void main0(device const float *proj [[buffer(0)]], device const float *w_post [[buffer(1)]],
                  device float *x [[buffer(2)]], device const float *w_next [[buffer(3)]],
                  device float *norm_out [[buffer(4)]], device float *taps [[buffer(5)]],
                  device char *codes [[buffer(6)]], device float2 *scales [[buffer(7)]],
                  constant Frame &f [[buffer(8)]], constant Params &p [[buffer(9)]],
                  uint t [[threadgroup_position_in_grid]],
                  ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    if (t >= f.n) return;
    const uint h = p.k;
    const uint groups = h >> 6u;
    const uint storage_rows = p.window >> 1u;
    const bool write_norm = (p.window & 1u) != 0u;
    const ulong row_off = ulong(t) * ulong(h);
    device const float2 *proj2 = reinterpret_cast<device const float2 *>(proj + row_off);
    device const float2 *wpost2 = reinterpret_cast<device const float2 *>(w_post);
    device float2 *x2 = reinterpret_cast<device float2 *>(x + row_off);
    device const float2 *wnext2 = reinterpret_cast<device const float2 *>(w_next);
    device float2 *norm2 = reinterpret_cast<device float2 *>(norm_out + row_off);
    device float2 *tap2 = reinterpret_cast<device float2 *>(taps + (ulong(t) * 5u + ulong(p.ring)) * ulong(h));

    threadgroup float sums[8], sums2[8];
    float2 reg[16];
    const uint n_per_sg = (groups + 7u) >> 3u;
    float ss1 = 0.f;
    if (n_per_sg <= 16u) {
        for (uint k = 0u, g = uint(sg); g < groups; ++k, g += 8u) {
            float2 pv = proj2[g * 32u + uint(lane)];
            reg[k] = pv;
            ss1 += dot(pv, pv);
        }
    } else {
        for (uint g = uint(sg); g < groups; g += 8u) {
            float2 pv = proj2[g * 32u + uint(lane)];
            ss1 += dot(pv, pv);
        }
    }
    ss1 = simd_sum(ss1);
    if (lane == 0u) sums[sg] = ss1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r1 = rsqrt(simd_sum(lane < 8u ? sums[lane] : 0.f) / float(h) + p.eps);

    float ss2 = 0.f;
    if (n_per_sg <= 16u) {
        for (uint k = 0u, g = uint(sg); g < groups; ++k, g += 8u) {
            uint idx = g * 32u + uint(lane);
            float2 xv = x2[idx] + reg[k] * r1 * wpost2[idx];
            reg[k] = xv;
            x2[idx] = xv;
            if (p.m) tap2[idx] = xv;
            ss2 += dot(xv, xv);
        }
    } else {
        for (uint g = uint(sg); g < groups; g += 8u) {
            uint idx = g * 32u + uint(lane);
            float2 xv = x2[idx] + proj2[idx] * r1 * wpost2[idx];
            x2[idx] = xv;
            if (p.m) tap2[idx] = xv;
            ss2 += dot(xv, xv);
        }
    }
    ss2 = simd_sum(ss2);
    if (lane == 0u) sums2[sg] = ss2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r2 = rsqrt(simd_sum(lane < 8u ? sums2[lane] : 0.f) / float(h) + p.theta);

    if (n_per_sg <= 16u) {
        for (uint k = 0u, g = uint(sg); g < groups; ++k, g += 8u) {
            uint idx = g * 32u + uint(lane);
            float2 nv = reg[k] * r2 * wnext2[idx];
            if (write_norm) norm2[idx] = nv;
            float amax = simd_max(max(abs(nv.x), abs(nv.y)));
            float sum_x = simd_sum(nv.x + nv.y);
            float s = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            *reinterpret_cast<device char2 *>(codes + row_off + ulong(g * 64u + uint(lane) * 2u)) =
                char2(rint(clamp(nv * inv, -127.0f, 127.0f)));
            if (lane == 0u) {
                scales[ulong(g) * ulong(storage_rows) + ulong(t)] = float2(s, sum_x);
            }
        }
    } else {
        for (uint g = uint(sg); g < groups; g += 8u) {
            uint idx = g * 32u + uint(lane);
            float2 nv = x2[idx] * r2 * wnext2[idx];
            if (write_norm) norm2[idx] = nv;
            float amax = simd_max(max(abs(nv.x), abs(nv.y)));
            float sum_x = simd_sum(nv.x + nv.y);
            float s = amax * (1.0f / 127.0f);
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            *reinterpret_cast<device char2 *>(codes + row_off + ulong(g * 64u + uint(lane) * 2u)) =
                char2(rint(clamp(nv * inv, -127.0f, 127.0f)));
            if (lane == 0u) {
                scales[ulong(g) * ulong(storage_rows) + ulong(t)] = float2(s, sum_x);
            }
        }
    }
}
#elif OP == 2
// Per-head RMSNorm, interleaved RoPE on local layers only, FP16 or Q8_0 KV ring write.
kernel void main0(device float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]],
                  device const float4 *v [[buffer(2)]], device const float4 *qw [[buffer(3)]],
                  device const float4 *kw [[buffer(4)]],
#if KV_Q8
                  device uint *cache [[buffer(5)]],
#else
                  device half4 *cache [[buffer(5)]],
#endif
                  device const float2 *inv_freq [[buffer(6)]],
                  constant Frame &f [[buffer(7)]],
#ifdef BATCH_META
                  device const uint *batch_meta [[buffer(8)]],
                  constant Params &p [[buffer(9)]],
#else
                  constant Params &p [[buffer(8)]],
#endif
                  uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    if (g.y>=f.n) return;
    bool key = g.x>=p.k;
    uint h = key ? g.x-p.k : g.x;
#ifdef BATCH_META
    uint4 br = reinterpret_cast<device const uint4 *>(batch_meta)[g.y];
    uint pos = br.x;
    uint phys_slot = (p.window != 0u) ? (br.z + (br.y % p.ring)) : (br.w + br.y);
#else
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    uint pos = f.flags ? f_ext[8u + g.y] : (f.pos + g.y);
    uint phys_slot = (f.pos + g.y) % p.ring;
#endif
    uint idx = (g.y*(key?p.m:p.k)+h)*32+i;
    float4 x = key ? k[idx] : q[idx];
    x *= rsqrt(simd_sum(dot(x,x))/128.f+p.eps) * (key ? kw[i] : qw[i]);
    if (p.window) {
        float2 angle = float(pos) * inv_freq[i];
        float2 a=x.xz, b=x.yw;
        x.xz=a*cos(angle)-b*sin(angle); x.yw=b*cos(angle)+a*sin(angle);
    }
    if (key) {
#if KV_Q8 && KV_PAGED
        float4 vx = v[idx];
        float ka = simd_max(max(max(abs(x.x), abs(x.y)), max(abs(x.z), abs(x.w))));
        float va = simd_max(max(max(abs(vx.x), abs(vx.y)), max(abs(vx.z), abs(vx.w))));
        half kd_h = half(min(ka / 127.f, 65504.f)), vd_h = half(min(va / 127.f, 65504.f));
        float k_inv = kd_h > 0.h ? (1.f / float(kd_h)) : 0.f;
        float v_inv = vd_h > 0.h ? (1.f / float(vd_h)) : 0.f;
        char4 kq = char4(rint(clamp(x * k_inv, -127.f, 127.f)));
        char4 vq = char4(rint(clamp(vx * v_inv, -127.f, 127.f)));
        device int8_t *cb = reinterpret_cast<device int8_t *>(cache);
        ulong page = ulong(phys_slot >> 5u);
        ulong pt = ulong(phys_slot & 31u);
        ulong base = (page * ulong(p.m) + ulong(h)) * 8320u;
        *reinterpret_cast<device char4 *>(cb + base + pt * 128u + ulong(i) * 4u) = kq;
        ulong vb = base + 4096u + ulong(i) * 128u + pt;
        cb[vb] = vq.x;
        cb[vb + 32u] = vq.y;
        cb[vb + 64u] = vq.z;
        cb[vb + 96u] = vq.w;
        if (i == 0u) {
            *reinterpret_cast<device half *>(cb + base + 8192u + pt * 2u) = kd_h;
            *reinterpret_cast<device half *>(cb + base + 8256u + pt * 2u) = vd_h;
        }
#elif KV_Q8
        float4 vx = v[idx];
        float ka = max(max(abs(x.x), abs(x.y)), max(abs(x.z), abs(x.w)));
        float va = max(max(abs(vx.x), abs(vx.y)), max(abs(vx.z), abs(vx.w)));
        ka = max(ka, simd_shuffle_xor(ka, 1u));
        ka = max(ka, simd_shuffle_xor(ka, 2u));
        ka = max(ka, simd_shuffle_xor(ka, 4u));
        va = max(va, simd_shuffle_xor(va, 1u));
        va = max(va, simd_shuffle_xor(va, 2u));
        va = max(va, simd_shuffle_xor(va, 4u));
        half kd_h = half(min(ka / 127.f, 65504.f)), vd_h = half(min(va / 127.f, 65504.f));
        float k_inv = kd_h > 0.h ? (1.f / float(kd_h)) : 0.f;
        float v_inv = vd_h > 0.h ? (1.f / float(vd_h)) : 0.f;
        char4 kq = char4(rint(clamp(x * k_inv, -127.f, 127.f)));
        char4 vq = char4(rint(clamp(vx * v_inv, -127.f, 127.f)));
        ulong slot = (ulong(phys_slot) * ulong(p.m) + ulong(h)) * 68u;
        cache[slot + ulong(i)] = as_type<uint>(kq);
        cache[slot + 34u + ulong(i)] = as_type<uint>(vq);
        if ((i & 7u) == 0u) {
            uint blk = i >> 3u;
            reinterpret_cast<device half *>(cache + slot + 32u)[blk] = kd_h;
            reinterpret_cast<device half *>(cache + slot + 66u)[blk] = vd_h;
        }
#elif KV_PAGED
        device half *ch = reinterpret_cast<device half *>(cache);
        ulong page = ulong(phys_slot >> 5u);
        ulong pt = ulong(phys_slot & 31u);
        ulong base = (page * ulong(p.m) + ulong(h)) * 8192u;
        *reinterpret_cast<device half4 *>(ch + base + pt * 128u + ulong(i) * 4u) = half4(x);
        half4 vh = half4(v[idx]);
        ulong vb = base + 4096u + ulong(i) * 128u + pt;
        ch[vb] = vh.x;
        ch[vb + 32u] = vh.y;
        ch[vb + 64u] = vh.z;
        ch[vb + 96u] = vh.w;
#else
        ulong slot = (ulong(phys_slot) * ulong(p.m) + ulong(h)) * 64u + ulong(i);
        cache[slot]=half4(x); cache[slot+32u]=half4(v[idx]);
#endif
    } else q[idx]=x;
}
#elif OP == 3
// Split a query across eight SIMD groups, combine online softmax states in
// threadgroup memory and fuse the sigmoid output gate. No attention matrix.
kernel void main0(device const float4 *q [[buffer(0)]],
#if KV_Q8
                  device const uint *cache [[buffer(1)]],
#else
                  device const half4 *cache [[buffer(1)]],
#endif
                  device const float4 *gate [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint i [[thread_index_in_simdgroup]]) {
    if (g.y>=f.n) return;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    uint pos = f.flags ? f_ext[8u + g.y] : (f.pos + g.y);
    uint seg0 = f.flags ? f_ext[264u + g.y] : 0u;
    uint idx=(g.y*p.k+g.x)*32+i, kvh=g.x/(p.k/p.m);
    uint begin=p.window && pos+1>p.window ? pos+1-p.window : 0;
    float4 query=q[idx]*rsqrt(128.f), acc=0;
    float hi=-1e30f, sum=0;
    if (f.flags == 2u) {
        uint anc = f_ext[264u + g.y];
        for (uint j=begin+sg;j<f.pos;j+=8u) {
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, j % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, j % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_Q8
            uint slot=((j%p.ring)*p.m+kvh)*68u;
            uint blk=i>>3u;
            float kd=float(reinterpret_cast<device const half *>(cache+slot+32u)[blk]);
            float vd=float(reinterpret_cast<device const half *>(cache+slot+66u)[blk]);
            float4 kk=float4(as_type<char4>(cache[slot+i]))*kd;
            float4 vv=float4(as_type<char4>(cache[slot+34u+i]))*vd;
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, j % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, j % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#else
            uint slot=((j%p.ring)*p.m+kvh)*64+i;
            float score=simd_sum(dot(query,float4(cache[slot])));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+float4(cache[slot+32])*a; sum=sum*old+a; hi=next;
#endif
        }
        for (uint c=sg;c<f.n;c+=8u) {
            if (((anc >> c) & 1u) == 0u || f_ext[8u + c] < begin) continue;
            uint phys = f.pos + c;
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, phys % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_Q8
            uint slot=((phys%p.ring)*p.m+kvh)*68u;
            uint blk=i>>3u;
            float kd=float(reinterpret_cast<device const half *>(cache+slot+32u)[blk]);
            float vd=float(reinterpret_cast<device const half *>(cache+slot+66u)[blk]);
            float4 kk=float4(as_type<char4>(cache[slot+i]))*kd;
            float4 vv=float4(as_type<char4>(cache[slot+34u+i]))*vd;
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, phys % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#else
            uint slot=((phys%p.ring)*p.m+kvh)*64+i;
            float score=simd_sum(dot(query,float4(cache[slot])));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+float4(cache[slot+32])*a; sum=sum*old+a; hi=next;
#endif
        }
    } else {
        // DFlash queries see the complete noise block; target queries stay causal.
        uint end=p.scale!=0.f ? f.pos+f.n-1 : pos;
        for (uint j=begin+sg;j<=end;j+=8) {
            uint phys = (!f.flags || j < f.pos) ? j : (f.pos + seg0 + (j - f.pos));
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, phys % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_Q8
            uint slot=((phys%p.ring)*p.m+kvh)*68u;
            uint blk=i>>3u;
            float kd=float(reinterpret_cast<device const half *>(cache+slot+32u)[blk]);
            float vd=float(reinterpret_cast<device const half *>(cache+slot+66u)[blk]);
            float4 kk=float4(as_type<char4>(cache[slot+i]))*kd;
            float4 vv=float4(as_type<char4>(cache[slot+34u+i]))*vd;
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, phys % p.ring, p.m, kvh, i);
            float score=simd_sum(dot(query,kk));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+vv*a; sum=sum*old+a; hi=next;
#else
            uint slot=((phys%p.ring)*p.m+kvh)*64+i;
            float score=simd_sum(dot(query,float4(cache[slot])));
            float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
            acc=acc*old+float4(cache[slot+32])*a; sum=sum*old+a; hi=next;
#endif
        }
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    partial[sg*32+i]=acc;
    if (!i) stats[sg]=float2(hi,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    hi=simd_max(i<8 ? stats[i].x : -1e30f); sum=0; acc=0;
    for (uint j=0;j<8;++j) {
        if (stats[j].y > 0.f) {
            float a=exp(stats[j].x-hi); sum+=stats[j].y*a; acc+=partial[j*32+i]*a;
        }
    }
    out[idx]=p.scale!=0.f ? acc/sum : acc/sum/(1.f+exp(-gate[idx]));
}
#elif OP == 4
kernel void main0(device float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                  constant Frame &f [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < p.k*f.n/4) { float4 a=gate[i]; gate[i]=a*up[i]/(1.f+exp(-a)); }
}
#elif OP == 15
// GQA-4 Split-KV FlashDecoding Pass 1 (n==1, f.flags==0, p.scale==0, (p.k/p.m) % 4 == 0).
// Grid: (p.k / 4, SPLITS=8). Each TG shares one KV load across 4 Q heads.
kernel void main0(device const float4 *q [[buffer(0)]],
#if KV_Q8
                  device const uint *cache [[buffer(1)]],
#else
                  device const half4 *cache [[buffer(1)]],
#endif
                  device float4 *p_out [[buffer(2)]], device float2 *p_stats [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint i [[thread_index_in_simdgroup]]) {
    constexpr uint SPLITS = 8u;
    uint split = g.y, h0 = g.x * 4u, kvh = h0 / (p.k / p.m);
    uint pos = f.pos;
    uint begin = (p.window && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    uint end = pos;
    float rsq = rsqrt(128.f);
    float4 qv[4], acc[4];
    float hi[4], sum[4];
    #pragma unroll
    for (uint hl = 0; hl < 4u; ++hl) {
        qv[hl] = q[(h0 + hl) * 32u + i] * rsq;
        acc[hl] = float4(0.f);
        hi[hl] = -1e30f;
        sum[hl] = 0.f;
    }
    for (uint j = begin + split * 8u + sg; j <= end; j += SPLITS * 8u) {
#if KV_Q8 && KV_PAGED
        float4 kk = kv_paged_q8_k(cache, j % p.ring, p.m, kvh, i);
        float4 vv = kv_paged_q8_v(cache, j % p.ring, p.m, kvh, i);
#elif KV_Q8
        uint slot = ((j % p.ring) * p.m + kvh) * 68u;
        uint blk = i >> 3u;
        float kd = float(reinterpret_cast<device const half *>(cache + slot + 32u)[blk]);
        float vd = float(reinterpret_cast<device const half *>(cache + slot + 66u)[blk]);
        float4 kk = float4(as_type<char4>(cache[slot + i])) * kd;
        float4 vv = float4(as_type<char4>(cache[slot + 34u + i])) * vd;
#elif KV_PAGED
        float4 kk = kv_paged_k(cache, j % p.ring, p.m, kvh, i);
        float4 vv = kv_paged_v(cache, j % p.ring, p.m, kvh, i);
#else
        uint slot = ((j % p.ring) * p.m + kvh) * 64u + i;
        float4 kk = float4(cache[slot]);
        float4 vv = float4(cache[slot + 32u]);
#endif
        #pragma unroll
        for (uint hl = 0; hl < 4u; ++hl) {
            float score = simd_sum(dot(qv[hl], kk));
            float next = max(score, hi[hl]), old = exp(hi[hl] - next), a = exp(score - next);
            acc[hl] = acc[hl] * old + vv * a;
            sum[hl] = sum[hl] * old + a;
            hi[hl] = next;
        }
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    for (uint hl = 0; hl < 4u; ++hl) {
        partial[sg * 32u + i] = acc[hl];
        if (!i) stats[sg] = float2(hi[hl], sum[hl]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float hm = simd_max(i < 8u ? stats[i].x : -1e30f);
            float s = 0.f;
            float4 ac = float4(0.f);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                if (stats[j].y > 0.f) {
                    float a = exp(stats[j].x - hm);
                    s += stats[j].y * a;
                    ac += partial[j * 32u + i] * a;
                }
            }
            uint dst_h = split * p.k + h0 + hl;
            p_out[dst_h * 32u + i] = ac;
            if (!i) p_stats[dst_h] = float2(hm, s);
        }
        if (hl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#elif OP == 16
// GQA-4 Split-KV FlashDecoding Pass 2: combine 8 splits and apply sigmoid output gate.
kernel void main0(device const float4 *p_out [[buffer(0)]], device const float2 *p_stats [[buffer(1)]],
                  device const float4 *gate [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint h [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    constexpr uint SPLITS = 8u;
    float hi = -1e30f;
    float2 st[SPLITS];
    #pragma unroll
    for (uint s = 0; s < SPLITS; ++s) {
        st[s] = p_stats[s * p.k + h];
        if (st[s].y > 0.f) hi = max(hi, st[s].x);
    }
    float sum = 0.f;
    float4 acc = float4(0.f);
    #pragma unroll
    for (uint s = 0; s < SPLITS; ++s) {
        if (st[s].y > 0.f) {
            float a = exp(st[s].x - hi);
            sum += st[s].y * a;
            acc += p_out[(s * p.k + h) * 32u + i] * a;
        }
    }
    uint idx = h * 32u + i;
    out[idx] = acc / sum / (1.f + exp(-gate[idx]));
}
#elif OP == 17
// GQA-4 single-token multi-head attention (verify N=2..31 and segmented f.flags==1).
// Grid: (p.k / 4, f.n). Shares every K/V read across 4 Q heads (4x less KV traffic).
kernel void main0(device const float4 *q [[buffer(0)]],
#if KV_Q8
                  device const uint *cache [[buffer(1)]],
#else
                  device const half4 *cache [[buffer(1)]],
#endif
                  device const float4 *gate [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint i [[thread_index_in_simdgroup]]) {
    if (g.y >= f.n) return;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    uint pos = f.flags ? f_ext[8u + g.y] : (f.pos + g.y);
    uint seg0 = f.flags ? f_ext[264u + g.y] : 0u;
    uint h0 = g.x * 4u, kvh = h0 / (p.k / p.m);
    uint begin = (p.window && pos + 1u > p.window) ? (pos + 1u - p.window) : 0u;
    float rsq = rsqrt(128.f);
    float4 qv[4], acc[4];
    float hi[4], sum[4];
    #pragma unroll
    for (uint hl = 0; hl < 4u; ++hl) {
        qv[hl] = q[(g.y * p.k + h0 + hl) * 32u + i] * rsq;
        acc[hl] = float4(0.f);
        hi[hl] = -1e30f;
        sum[hl] = 0.f;
    }
    if (f.flags == 2u) {
        uint anc = f_ext[264u + g.y];
        for (uint j = begin + sg; j < f.pos; j += 8u) {
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, j % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, j % p.ring, p.m, kvh, i);
#elif KV_Q8
            uint slot = ((j % p.ring) * p.m + kvh) * 68u;
            uint blk = i >> 3u;
            float kd = float(reinterpret_cast<device const half *>(cache + slot + 32u)[blk]);
            float vd = float(reinterpret_cast<device const half *>(cache + slot + 66u)[blk]);
            float4 kk = float4(as_type<char4>(cache[slot + i])) * kd;
            float4 vv = float4(as_type<char4>(cache[slot + 34u + i])) * vd;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, j % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, j % p.ring, p.m, kvh, i);
#else
            uint slot = ((j % p.ring) * p.m + kvh) * 64u + i;
            float4 kk = float4(cache[slot]);
            float4 vv = float4(cache[slot + 32u]);
#endif
            #pragma unroll
            for (uint hl = 0; hl < 4u; ++hl) {
                float score = simd_sum(dot(qv[hl], kk));
                float next = max(score, hi[hl]), old = exp(hi[hl] - next), a = exp(score - next);
                acc[hl] = acc[hl] * old + vv * a;
                sum[hl] = sum[hl] * old + a;
                hi[hl] = next;
            }
        }
        for (uint c = sg; c < f.n; c += 8u) {
            if (((anc >> c) & 1u) == 0u || f_ext[8u + c] < begin) continue;
            uint phys = f.pos + c;
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, phys % p.ring, p.m, kvh, i);
#elif KV_Q8
            uint slot = ((phys % p.ring) * p.m + kvh) * 68u;
            uint blk = i >> 3u;
            float kd = float(reinterpret_cast<device const half *>(cache + slot + 32u)[blk]);
            float vd = float(reinterpret_cast<device const half *>(cache + slot + 66u)[blk]);
            float4 kk = float4(as_type<char4>(cache[slot + i])) * kd;
            float4 vv = float4(as_type<char4>(cache[slot + 34u + i])) * vd;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, phys % p.ring, p.m, kvh, i);
#else
            uint slot = ((phys % p.ring) * p.m + kvh) * 64u + i;
            float4 kk = float4(cache[slot]);
            float4 vv = float4(cache[slot + 32u]);
#endif
            #pragma unroll
            for (uint hl = 0; hl < 4u; ++hl) {
                float score = simd_sum(dot(qv[hl], kk));
                float next = max(score, hi[hl]), old = exp(hi[hl] - next), a = exp(score - next);
                acc[hl] = acc[hl] * old + vv * a;
                sum[hl] = sum[hl] * old + a;
                hi[hl] = next;
            }
        }
    } else {
        for (uint j = begin + sg; j <= pos; j += 8u) {
            uint phys = (!f.flags || j < f.pos) ? j : (f.pos + seg0 + (j - f.pos));
#if KV_Q8 && KV_PAGED
            float4 kk = kv_paged_q8_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_q8_v(cache, phys % p.ring, p.m, kvh, i);
#elif KV_Q8
            uint slot = ((phys % p.ring) * p.m + kvh) * 68u;
            uint blk = i >> 3u;
            float kd = float(reinterpret_cast<device const half *>(cache + slot + 32u)[blk]);
            float vd = float(reinterpret_cast<device const half *>(cache + slot + 66u)[blk]);
            float4 kk = float4(as_type<char4>(cache[slot + i])) * kd;
            float4 vv = float4(as_type<char4>(cache[slot + 34u + i])) * vd;
#elif KV_PAGED
            float4 kk = kv_paged_k(cache, phys % p.ring, p.m, kvh, i);
            float4 vv = kv_paged_v(cache, phys % p.ring, p.m, kvh, i);
#else
            uint slot = ((phys % p.ring) * p.m + kvh) * 64u + i;
            float4 kk = float4(cache[slot]);
            float4 vv = float4(cache[slot + 32u]);
#endif
            #pragma unroll
            for (uint hl = 0; hl < 4u; ++hl) {
                float score = simd_sum(dot(qv[hl], kk));
                float next = max(score, hi[hl]), old = exp(hi[hl] - next), a = exp(score - next);
                acc[hl] = acc[hl] * old + vv * a;
                sum[hl] = sum[hl] * old + a;
                hi[hl] = next;
            }
        }
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    for (uint hl = 0; hl < 4u; ++hl) {
        partial[sg * 32u + i] = acc[hl];
        if (!i) stats[sg] = float2(hi[hl], sum[hl]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float hm = simd_max(i < 8u ? stats[i].x : -1e30f);
            float s = 0.f;
            float4 ac = float4(0.f);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                if (stats[j].y > 0.f) {
                    float a = exp(stats[j].x - hm);
                    s += stats[j].y * a;
                    ac += partial[j * 32u + i] * a;
                }
            }
            uint idx = (g.y * p.k + h0 + hl) * 32u + i;
            out[idx] = ac / s / (1.f + exp(-gate[idx]));
        }
        if (hl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#elif OP == 18
// GQA-4 x Q-Tile-2 8-SG FlashAttention (n >= 16, f.flags==0, p.scale==0, (p.k/p.m) % 4 == 0).
// Grid: (p.k / 4, ceil(f.n / 2)). Exact j = begin0 + sg; j += 8 reduction tree (matches OP 3/17),
// zero K-loop barriers, zero KV SLM, 8x less KV DRAM traffic.
kernel void main0(device const float4 *q [[buffer(0)]],
#if KV_Q8
                  device const uint *cache [[buffer(1)]],
#else
                  device const half4 *cache [[buffer(1)]],
#endif
                  device const float4 *gate [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint i [[thread_index_in_simdgroup]]) {
    uint t0 = g.y * 2u;
    if (t0 >= f.n) return;
    bool has1 = (t0 + 1u) < f.n;
    uint h0 = g.x * 4u, kvh = h0 / (p.k / p.m);
    uint pos0 = f.pos + t0;
    uint pos1 = pos0 + 1u;
    uint begin0 = (p.window && pos0 + 1u > p.window) ? (pos0 + 1u - p.window) : 0u;
    uint begin1 = (p.window && pos1 + 1u > p.window) ? (pos1 + 1u - p.window) : 0u;
    uint end = has1 ? pos1 : pos0;
    float rsq = rsqrt(128.f);
    float4 q0[4], q1[4], a0[4], a1[4];
    float h0m[4], s0[4], h1m[4], s1[4];
    #pragma unroll
    for (uint hl = 0; hl < 4u; ++hl) {
        q0[hl] = q[(t0 * p.k + h0 + hl) * 32u + i] * rsq;
        q1[hl] = has1 ? q[((t0 + 1u) * p.k + h0 + hl) * 32u + i] * rsq : float4(0.f);
        a0[hl] = float4(0.f);
        a1[hl] = float4(0.f);
        h0m[hl] = -1e30f;
        s0[hl] = 0.f;
        h1m[hl] = -1e30f;
        s1[hl] = 0.f;
    }
    for (uint j = begin0 + sg; j <= end; j += 8u) {
#if KV_Q8 && KV_PAGED
        float4 kk = kv_paged_q8_k(cache, j % p.ring, p.m, kvh, i);
        float4 vv = kv_paged_q8_v(cache, j % p.ring, p.m, kvh, i);
#elif KV_Q8
        uint slot = ((j % p.ring) * p.m + kvh) * 68u;
        uint blk = i >> 3u;
        float kd = float(reinterpret_cast<device const half *>(cache + slot + 32u)[blk]);
        float vd = float(reinterpret_cast<device const half *>(cache + slot + 66u)[blk]);
        float4 kk = float4(as_type<char4>(cache[slot + i])) * kd;
        float4 vv = float4(as_type<char4>(cache[slot + 34u + i])) * vd;
#elif KV_PAGED
        float4 kk = kv_paged_k(cache, j % p.ring, p.m, kvh, i);
        float4 vv = kv_paged_v(cache, j % p.ring, p.m, kvh, i);
#else
        uint slot = ((j % p.ring) * p.m + kvh) * 64u + i;
        float4 kk = float4(cache[slot]);
        float4 vv = float4(cache[slot + 32u]);
#endif
        if (j <= pos0) {
            #pragma unroll
            for (uint hl = 0; hl < 4u; ++hl) {
                float score = simd_sum(dot(q0[hl], kk));
                float next = max(score, h0m[hl]), old = exp(h0m[hl] - next), a = exp(score - next);
                a0[hl] = a0[hl] * old + vv * a;
                s0[hl] = s0[hl] * old + a;
                h0m[hl] = next;
            }
        }
        if (has1 && j >= begin1) {
            #pragma unroll
            for (uint hl = 0; hl < 4u; ++hl) {
                float score = simd_sum(dot(q1[hl], kk));
                float next = max(score, h1m[hl]), old = exp(h1m[hl] - next), a = exp(score - next);
                a1[hl] = a1[hl] * old + vv * a;
                s1[hl] = s1[hl] * old + a;
                h1m[hl] = next;
            }
        }
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    for (uint hl = 0; hl < 4u; ++hl) {
        partial[sg * 32u + i] = a0[hl];
        if (!i) stats[sg] = float2(h0m[hl], s0[hl]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!sg) {
            float hm = simd_max(i < 8u ? stats[i].x : -1e30f);
            float s = 0.f;
            float4 ac = float4(0.f);
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                if (stats[j].y > 0.f) {
                    float a = exp(stats[j].x - hm);
                    s += stats[j].y * a;
                    ac += partial[j * 32u + i] * a;
                }
            }
            uint idx = (t0 * p.k + h0 + hl) * 32u + i;
            out[idx] = ac / s / (1.f + exp(-gate[idx]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (has1) {
        for (uint hl = 0; hl < 4u; ++hl) {
            partial[sg * 32u + i] = a1[hl];
            if (!i) stats[sg] = float2(h1m[hl], s1[hl]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (!sg) {
                float hm = simd_max(i < 8u ? stats[i].x : -1e30f);
                float s = 0.f;
                float4 ac = float4(0.f);
                uint rot = begin1 - begin0;
                #pragma unroll
                for (uint j = 0; j < 8u; ++j) {
                    uint sj = (j + rot) & 7u;
                    if (stats[sj].y > 0.f) {
                        float a = exp(stats[sj].x - hm);
                        s += stats[sj].y * a;
                        ac += partial[sj * 32u + i] * a;
                    }
                }
                uint idx = ((t0 + 1u) * p.k + h0 + hl) * 32u + i;
                out[idx] = ac / s / (1.f + exp(-gate[idx]));
            }
            if (hl < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
#elif OP == 19
// Single-pass barrier-free GPU tree KV compaction for one KV ring buffer.
// Single-slot layout: f_ext[0] = start, f_ext[1] = len, f_ext[2] = kv_base, f_ext[3] = ring override,
//                     f_ext[8 + r] = path[r].
// Multi-slot layout (f_ext[0] == 0xFFFFFFFFu, Grid.y = n_jobs, p.window = is_local):
//   job j at base = 8 + j * 24: [start, len, swa_base, swa_ring, glob_base, glob_ring, path[0..18]].
// Params: p.k = row_words (u32 words per token row), p.ring = ring length, p.window = is_local.
// Grid: (ceil(p.k / 256), n_jobs), 256 threads/TG.
kernel void main0(device uint *cache [[buffer(0)]],
                  constant uint *f_ext [[buffer(1)]],
                  constant Params &p [[buffer(2)]],
                  uint2 gid [[thread_position_in_grid]]) {
    uint col = gid.x;
#if KV_PAGED
    if (col >= 256u) return;
#else
    if (col >= p.k) return;
    ulong stride = ulong(p.k);
#endif
    uint start, len, kv_base, ring, path_off;
    if (f_ext[0u] == 0xFFFFFFFFu) {
        uint base = 8u + gid.y * 24u;
        start = f_ext[base];
        len = f_ext[base + 1u];
        kv_base = (p.window != 0u) ? f_ext[base + 2u] : f_ext[base + 4u];
        ring = (p.window != 0u) ? f_ext[base + 3u] : f_ext[base + 5u];
        path_off = base + 6u;
    } else {
        start = f_ext[0u];
        len = f_ext[1u];
        kv_base = f_ext[2u];
        ring = (f_ext[3u] != 0u) ? f_ext[3u] : p.ring;
        path_off = 8u;
    }
#if KV_PAGED && KV_Q8
    device int8_t *cb = reinterpret_cast<device int8_t *>(cache);
    uint kv_heads = p.m;
    bool is_v = col >= 128u;
    uint d = is_v ? (col - 128u) : col;
    for (uint r = 1u; r < len; ++r) {
        uint src = f_ext[path_off + r];
        if (src == r) continue;
        ulong src_slot = ulong(kv_base) + ulong((start + src) % ring);
        ulong dst_slot = ulong(kv_base) + ulong((start + r) % ring);
        ulong sp = src_slot >> 5u, st = src_slot & 31u;
        ulong dp = dst_slot >> 5u, dt = dst_slot & 31u;
        for (uint h = 0u; h < kv_heads; ++h) {
            ulong s_base = (sp * ulong(kv_heads) + ulong(h)) * 8320u;
            ulong d_base = (dp * ulong(kv_heads) + ulong(h)) * 8320u;
            if (!is_v) {
                cb[d_base + dt * 128u + ulong(d)] = cb[s_base + st * 128u + ulong(d)];
                if (d == 0u) {
                    *reinterpret_cast<device half *>(cb + d_base + 8192u + dt * 2u) =
                        *reinterpret_cast<device half *>(cb + s_base + 8192u + st * 2u);
                }
            } else {
                cb[d_base + 4096u + ulong(d) * 32u + dt] = cb[s_base + 4096u + ulong(d) * 32u + st];
                if (d == 0u) {
                    *reinterpret_cast<device half *>(cb + d_base + 8256u + dt * 2u) =
                        *reinterpret_cast<device half *>(cb + s_base + 8256u + st * 2u);
                }
            }
        }
    }
#elif KV_PAGED
    device half *ch = reinterpret_cast<device half *>(cache);
    uint kv_heads = p.m;
    bool is_v = col >= 128u;
    uint d = is_v ? (col - 128u) : col;
    for (uint r = 1u; r < len; ++r) {
        uint src = f_ext[path_off + r];
        if (src == r) continue;
        ulong src_slot = ulong(kv_base) + ulong((start + src) % ring);
        ulong dst_slot = ulong(kv_base) + ulong((start + r) % ring);
        ulong sp = src_slot >> 5u, st = src_slot & 31u;
        ulong dp = dst_slot >> 5u, dt = dst_slot & 31u;
        for (uint h = 0u; h < kv_heads; ++h) {
            ulong s_base = (sp * ulong(kv_heads) + ulong(h)) * 8192u;
            ulong d_base = (dp * ulong(kv_heads) + ulong(h)) * 8192u;
            if (!is_v) {
                ch[d_base + dt * 128u + ulong(d)] = ch[s_base + st * 128u + ulong(d)];
            } else {
                ch[d_base + 4096u + ulong(d) * 32u + dt] = ch[s_base + 4096u + ulong(d) * 32u + st];
            }
        }
    }
#else
    for (uint r = 1u; r < len; ++r) {
        uint src = f_ext[path_off + r];
        if (src == r) continue;
        ulong src_slot = ulong(kv_base) + ulong((start + src) % ring);
        ulong dst_slot = ulong(kv_base) + ulong((start + r) % ring);
        cache[dst_slot * stride + ulong(col)] =
            cache[src_slot * stride + ulong(col)];
    }
#endif
}
#elif OP == 25
// Device-driven KV compaction metadata prep: translates `SpecVerifierGpu` `SpecLaneOut`
// directly into `compact_frame_buf` (`OP 19` single-slot or multi-slot layout) so `OP 19`
// compacts all Target+Draft KV rings inside `main_cmd` with zero CPU round-trip.
// Params: p.k = n_lanes (1..=4), p.m = is_batch (0 = single-slot, 1 = multi-slot).
// Grid: (1, 1), 32 threads/TG.
struct SpecLaneOut {
    uint retained_count;
    uint accepted_count;
    uint next_anchor;
    uint stopped;
    uint retained_rows[32];
    uint output_tokens[32];
};
struct DecodeAheadLaneCfg {
    uint start_pos;
    uint swa_base;
    uint swa_ring;
    uint glob_base;
    uint glob_ring;
    uint draft_w;
    uint max_ver_n;
    uint pad0;
};
kernel void main0(device const SpecLaneOut *lanes_out [[buffer(0)]],
                  device const DecodeAheadLaneCfg *cfgs [[buffer(1)]],
                  device uint *compact_frame [[buffer(2)]],
                  constant Params &p [[buffer(3)]],
                  uint tid [[thread_index_in_threadgroup]]) {
    if (tid != 0u) return;
    if (p.m == 0u) {
        uint start = cfgs[0].start_pos;
        uint len = min(lanes_out[0].retained_count, 32u);
        bool need = false;
        for (uint r = 1u; r < len; ++r) {
            if (lanes_out[0].retained_rows[r] != r) { need = true; break; }
        }
        compact_frame[0u] = start;
        compact_frame[1u] = need ? len : 1u;
        compact_frame[2u] = 0u;
        compact_frame[3u] = 0u;
        if (need) {
            for (uint r = 0u; r < len; ++r) {
                compact_frame[8u + r] = lanes_out[0].retained_rows[r];
            }
        }
    } else {
        uint n_lanes = min(p.k, 4u);
        compact_frame[0u] = 0xFFFFFFFFu;
        compact_frame[1u] = n_lanes;
        for (uint j = 0u; j < n_lanes; ++j) {
            uint base = 8u + j * 24u;
            uint len = min(lanes_out[j].retained_count, 18u);
            bool need = false;
            for (uint r = 1u; r < len; ++r) {
                if (lanes_out[j].retained_rows[r] != r) { need = true; break; }
            }
            compact_frame[base + 0u] = cfgs[j].start_pos;
            compact_frame[base + 1u] = need ? len : 1u;
            compact_frame[base + 2u] = cfgs[j].swa_base;
            compact_frame[base + 3u] = cfgs[j].swa_ring;
            compact_frame[base + 4u] = cfgs[j].glob_base;
            compact_frame[base + 5u] = cfgs[j].glob_ring;
            if (need) {
                for (uint r = 0u; r < len; ++r) {
                    compact_frame[base + 6u + r] = lanes_out[j].retained_rows[r];
                }
            }
        }
    }
}
#elif OP == 26
// Device-driven `DecodeAhead` draft input + frame/batch_meta prep.
// Dequantizes `[next_anchor]` from zero-copy mmap `token_embd.weight` and fills `[MASK, ...]`
// rows from `mask_emb`, writing `frame` (`buffers[0]`), `x_out` (`buffers[1]`), and (when
// `is_batch != 0`) `batch_meta` (`BatchRow` + `BatchTile`) directly on GPU.
// Params: p.k = H, p.m = vocab, p.ring = n_lanes, p.window = is_batch,
//         as_type<uint>(p.eps) = emb_row_bytes, as_type<uint>(p.theta) = draft_w.
// Grid: (ceil((H / 4) / 256), n_lanes * draft_w), 256 threads/TG.
struct SpecLaneOut {
    uint retained_count;
    uint accepted_count;
    uint next_anchor;
    uint stopped;
    uint retained_rows[32];
    uint output_tokens[32];
};
struct DecodeAheadLaneCfg {
    uint start_pos;
    uint swa_base;
    uint swa_ring;
    uint glob_base;
    uint glob_ring;
    uint draft_w;
    uint max_ver_n;
    uint pad0;
};
kernel void main0(device const uchar *emb_table [[buffer(0)]],
                  device const float *mask_emb [[buffer(1)]],
                  device const SpecLaneOut *lanes_out [[buffer(2)]],
                  device const DecodeAheadLaneCfg *cfgs [[buffer(3)]],
                  device uint *frame [[buffer(4)]],
                  device float *x_out [[buffer(5)]],
                  device uint *batch_meta [[buffer(6)]],
                  constant Params &p [[buffer(7)]],
                  uint2 gid [[thread_position_in_grid]]) {
    uint h = p.k;
    uint h4 = h >> 2u;
    uint vocab = p.m;
    uint n_lanes = p.ring;
    uint is_batch = p.window;
    uint row_bytes = as_type<uint>(p.eps);
    uint draft_w = as_type<uint>(p.theta);
    uint total_rows = n_lanes * draft_w;

    if (gid.x == 0u && gid.y == 0u) {
        if (is_batch == 0u) {
            uint pos_next = cfgs[0].start_pos + lanes_out[0].retained_count;
            frame[0u] = pos_next;
            frame[1u] = draft_w;
            frame[2u] = 0u;
            frame[3u] = 0u;
        } else {
            frame[0u] = 0u;
            frame[1u] = total_rows;
            frame[2u] = 3u;
            frame[3u] = draft_w;
            uint tile_idx = 0u;
            for (uint l = 0u; l < n_lanes; ++l) {
                uint pos_next = cfgs[l].start_pos + lanes_out[l].retained_count;
                uint swa_base = cfgs[l].swa_base;
                uint row0 = l * draft_w;
                for (uint k = 0u; k < draft_w; ++k) {
                    uint p_k = pos_next + k;
                    uint r_off = (row0 + k) * 4u;
                    batch_meta[r_off + 0u] = p_k;
                    batch_meta[r_off + 1u] = p_k;
                    batch_meta[r_off + 2u] = swa_base;
                    batch_meta[r_off + 3u] = 0u;
                }
                uint loc = 0u;
                while (loc < draft_w) {
                    uint tn = min(draft_w - loc, 8u);
                    uint t_off = 5120u + tile_idx * 8u;
                    batch_meta[t_off + 0u] = row0 + loc;
                    batch_meta[t_off + 1u] = tn;
                    batch_meta[t_off + 2u] = pos_next;
                    batch_meta[t_off + 3u] = row0;
                    batch_meta[t_off + 4u] = draft_w;
                    batch_meta[t_off + 5u] = swa_base;
                    batch_meta[t_off + 6u] = 0u;
                    batch_meta[t_off + 7u] = 0u;
                    tile_idx++;
                    loc += tn;
                }
            }
        }
    }

    uint idx4 = gid.x;
    uint row = gid.y;
    if (idx4 >= h4 || row >= total_rows) return;
    uint lane = row / draft_w;
    uint local_r = row - lane * draft_w;
    device float4 *dst = reinterpret_cast<device float4 *>(x_out) + ulong(row) * ulong(h4) + ulong(idx4);
    if (local_r == 0u) {
        uint tok = lanes_out[lane].next_anchor;
        if (tok >= vocab) tok = 0u;
        uint elem = idx4 << 2u;
        uint blk_idx = elem >> 8u;
        uint blk_off = elem & 255u;
        device const uchar *block = emb_table + ulong(tok) * ulong(row_bytes) + ulong(blk_idx) * ulong(BLOCK_BYTES);
        *dst = unpack4(block, blk_off);
    } else {
        *dst = reinterpret_cast<device const float4 *>(mask_emb)[idx4];
    }
}
#endif
