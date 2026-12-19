// Metal-only direct GGUF graph. The frame contains the logical position and
// active token count; recorded dispatches never bake in a cache position.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Frame { uint pos, n; };
struct Params { uint k, m, ring, window; float eps, theta, scale, cap; };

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

#if OP == 0
// Eight rows per threadgroup. Q3_K and grouped IQ use two SIMD groups of four rows;
// splitting each 16-value subblock over two lanes balances the 26-block K.
kernel void main0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Frame &f [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint rows=(QTYPE==11 || IQ_GROUPED) ? 4 : 2;
    constexpr uint lanes=(QTYPE==11 || IQ_GROUPED) ? 16 : 8;
    uint row = group.x * 8 + sg*rows;
    uint t = p.ring ? f.n-1 : group.y;
    if (row >= p.m) return;
    float sums[rows] = {};
    uint pair = lane/2 % 4, j = (lane%2)*16, a = pair*2;
    uint nb = p.k / 256;
    for (uint b = lane/lanes; b < nb; b += 32/lanes) {
#if QTYPE == 10
      uint col=(lane%4)*8, half_idx=(lane/4)%2;
      device const float4 *v=reinterpret_cast<device const float4 *>(x+t*p.k+b*256+half_idx*128+col);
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
        device const uchar *block = w + ulong((row+r) * nb + b) * BLOCK_BYTES;
#if QTYPE == 10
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
#elif QTYPE == 12 || QTYPE == 13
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
        constexpr uint base=QTYPE==13 ? 48 : 16;
        device const uchar4 *codes = reinterpret_cast<device const uchar4 *>(block + base + pair * 32 + j);
        #pragma unroll
        for (uint u = 0; u < 4; ++u) {
            uchar4 q = codes[u];
            uchar4 low=q&uchar(15), high=q>>4;
#if QTYPE == 13
            uint msb=(*reinterpret_cast<device const uint *>(block+16+j+4*u))>>a;
            low |= as_type<uchar4>((msb&0x01010101u)<<4);
            high |= as_type<uchar4>((msb&0x02020202u)<<3);
#endif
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
        if (lane == 0) out[group.y*p.m + row+r] = val;
    }
}
#elif OP == 5 || OP == 6 || OP == 10 || OP == 12
// Short verifiers use one SIMD group for 8x16 or 16x32 outputs and load
// activations directly from CHUNK-padded scratch. Longer prefill tiles
// share activations across SIMD groups. Padding never enters KV.
kernel void main0(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
                  device float *out [[buffer(2)]], constant Frame &f [[buffer(3)]],
                  constant Params &p [[buffer(4)]], uint2 g [[threadgroup_position_in_grid]],
                  uint i [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr bool small=OP==10 || OP==12;
    constexpr uint tile=OP==12 ? 16 : OP==6 ? 64 : 32;
    constexpr uint ks=OP==10 ? 16 : 32;
    constexpr uint cols=small ? tile/8 : 2;
    constexpr uint rows=tile/16;
    constexpr uint groups=tile/(cols*8);
    threadgroup float sw[tile*ks], sx[small ? 1 : tile*32];
    uint tr=(sg/groups)*rows*8, wr=(sg%groups)*cols*8;
    simdgroup_float8x8 acc[rows][cols];
    for (uint a=0;a<rows;++a) for (uint b=0;b<cols;++b)
        acc[a][b]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0;k<p.k;k+=ks) {
        if(small) simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint halfTile=0;halfTile<(small?2:1);++halfTile) {
            uint ix=i+halfTile*32;
            uint r=ix/(ks/8), col=(ix%(ks/8))*8, row=g.x*tile+r, token=g.y*tile+r;
            device const uchar *block=w+ulong(row*(p.k/256)+k/256)*BLOCK_BYTES;
#if IQ_GROUPED
        float4 lo,hi;
        iq_unpack(block,(k%256+col)/8,lo,hi);
        float scale=iq_scale(block,(k%256+col)/16);
#elif QTYPE == 12
        float2 dm=float2(*reinterpret_cast<device const half2 *>(block));
        device const uchar *s=block+4;
        uint j=(k/32)%8;
        uint d=j<4 ? s[j]&63 : (s[j+4]&15)|((s[j-4]>>6)<<4);
        uint z=j<4 ? s[j+4]&63 : (s[j+4]>>4)|((s[j]>>6)<<4);
        device const uchar4 *codes=reinterpret_cast<device const uchar4 *>(block+16+(j/2)*32+(k%32)+col);
#endif
        if(!small) threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint a=0;a<2;++a) {
#if IQ_GROUPED
            float4 values=(a==0 ? lo : hi)*scale;
#elif QTYPE == 12
            uchar4 q=(codes[a] >> ((j%2)*4)) & uchar(15);
            float4 values=float4(q)*(dm.x*d)-dm.y*z;
#else
            float4 values=unpack4(block,k%256+col+a*4);
#endif
            *reinterpret_cast<threadgroup float4 *>(sw+ix*8+a*4)=values;
            if(!small) *reinterpret_cast<threadgroup float4 *>(sx+i*8+a*4)=token<f.n ? *reinterpret_cast<device const float4 *>(x+token*p.k+k+col+a*4) : float4(0);
        }
        }
        if(small) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j0=0;j0<ks;j0+=8) {
            simdgroup_float8x8 mx[rows],mw[cols];
            for (uint a=0;a<rows;++a) {
                if(small) simdgroup_load(mx[a],x+a*8*p.k+k+j0,p.k);
                else simdgroup_load(mx[a],sx+(tr+a*8)*32+j0,32);
            }
            for (uint b=0;b<cols;++b)
                simdgroup_load(mw[b],sw+(wr+b*8)*ks+j0,ks,ulong2(0),true);
            for (uint a=0;a<rows;++a) for (uint b=0;b<cols;++b)
                simdgroup_multiply_accumulate(acc[a][b],mx[a],mw[b],acc[a][b]);
        }
    }
    for (uint a=0;a<rows;++a) for (uint b=0;b<cols;++b)
        simdgroup_store(acc[a][b],out+(g.y*tile+tr+a*8)*p.m+g.x*tile+wr+b*8,p.m);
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
#elif OP == 2
// Per-head RMSNorm, interleaved RoPE on local layers only, FP16 KV ring write.
kernel void main0(device float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]],
                  device const float4 *v [[buffer(2)]], device const float4 *qw [[buffer(3)]],
                  device const float4 *kw [[buffer(4)]], device half4 *cache [[buffer(5)]],
                  constant Frame &f [[buffer(6)]], constant Params &p [[buffer(7)]],
                  uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    if (g.y>=f.n) return;
    bool key = g.x>=p.k;
    uint h = key ? g.x-p.k : g.x, pos=f.pos+g.y;
    uint idx = (g.y*(key?p.m:p.k)+h)*32+i;
    float4 x = key ? k[idx] : q[idx];
    x *= rsqrt(simd_sum(dot(x,x))/128.f+p.eps) * (key ? kw[i] : qw[i]);
    if (p.window) {
        float2 angle = float(pos)*pow(float2(p.theta), -float2(2*i,2*i+1)/64.f);
        float2 a=x.xz, b=x.yw;
        x.xz=a*cos(angle)-b*sin(angle); x.yw=b*cos(angle)+a*sin(angle);
    }
    if (key) {
        uint slot = ((pos%p.ring)*p.m+h)*64+i;
        cache[slot]=half4(x); cache[slot+32]=half4(v[idx]);
    } else q[idx]=x;
}
#elif OP == 3
// Split a query across eight SIMD groups, combine online softmax states in
// threadgroup memory and fuse the sigmoid output gate. No attention matrix.
kernel void main0(device const float4 *q [[buffer(0)]], device const half4 *cache [[buffer(1)]],
                  device const float4 *gate [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]],
                  uint2 g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint i [[thread_index_in_simdgroup]]) {
    if (g.y>=f.n) return;
    uint pos=f.pos+g.y, idx=(g.y*p.k+g.x)*32+i, kvh=g.x/(p.k/p.m);
    uint begin=p.window && pos+1>p.window ? pos+1-p.window : 0;
    float4 query=q[idx]*rsqrt(128.f), acc=0;
    float hi=-1e30f, sum=0;
    // DFlash queries see the complete noise block; target queries stay causal.
    uint end=p.scale!=0.f ? f.pos+f.n-1 : pos;
    for (uint j=begin+sg;j<=end;j+=8) {
        uint slot=((j%p.ring)*p.m+kvh)*64+i;
        float score=simd_sum(dot(query,float4(cache[slot])));
        float next=max(score,hi), old=exp(hi-next), a=exp(score-next);
        acc=acc*old+float4(cache[slot+32])*a; sum=sum*old+a; hi=next;
    }
    threadgroup float4 partial[256];
    threadgroup float2 stats[8];
    partial[sg*32+i]=acc;
    if (!i) stats[sg]=float2(hi,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    hi=simd_max(i<8 ? stats[i].x : -1e30f); sum=0; acc=0;
    for (uint j=0;j<8;++j) {
        float a=exp(stats[j].x-hi); sum+=stats[j].y*a; acc+=partial[j*32+i]*a;
    }
    out[idx]=p.scale!=0.f ? acc/sum : acc/sum/(1.f+exp(-gate[idx]));
}
#elif OP == 4
kernel void main0(device float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                  constant Frame &f [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < p.k*f.n/4) { float4 a=gate[i]; gate[i]=a*up[i]/(1.f+exp(-a)); }
}
#endif
