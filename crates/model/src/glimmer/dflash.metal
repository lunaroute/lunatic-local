#if OP == 13
// Exact shortlist: a global top-16 token must also be in the top 16 of
// its 512-token partition. One SIMD group owns each partition. Emit ties
// in ascending token order so the stable host merge matches a full scan.
kernel void main0(device const float *logits [[buffer(0)]], device float2 *pairs [[buffer(1)]],
                  constant Frame &f [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint base=g.x*512+lane;
    logits+=(g.y+(p.ring ? 0u : 1u))*p.k; // propose_head (p.ring=1) already skips anchor row 0
    pairs+=(g.y*((p.k+511)/512)+g.x)*16;
    float scores[16];
    #pragma unroll
    for(uint j=0;j<16;++j) {
        uint id=base+32*j;
        float v=id<p.k ? logits[id] : -INFINITY;
        scores[j]=(as_type<uint>(v)&0x7fffffffu)<0x7f800000u ? v : -INFINITY;
    }
    for(uint rank=0;rank<16;++rank) {
        float best=-INFINITY;
        uint idx=~0u;
        #pragma unroll
        for(uint j=0;j<16;++j) {
            if(scores[j]>best) { best=scores[j]; idx=base+32*j; }
        }
        float score=simd_max(best);
        uint id=simd_min(best==score ? idx : ~0u);
        if(lane==0) pairs[rank]=float2(score,id==~0u ? 0.f : float(id));
        #pragma unroll
        for(uint j=0;j<16;++j) if(base+32*j==id) scores[j]=-INFINITY;
    }
}
#elif OP == 11
// Keep the full verified vocabulary on the device. Match target argmax,
// including the lowest token ID when softcapping creates a tie.
kernel void main0(device const float4 *logits [[buffer(0)]], device uint *ids [[buffer(1)]],
                  constant Frame &f [[buffer(2)]], constant Params &p [[buffer(3)]],
                  uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float maxima[8];
    threadgroup uint winners[8];
    float best=-INFINITY;
    uint id=0;
    for(uint j=i;j<p.k/4;j+=256) {
        float4 val=logits[t*(p.k/4)+j]*p.scale;
        if(p.cap>0.f) val=p.cap*tanh(clamp(val/p.cap,-10.f,10.f));
        #pragma unroll
        for(uint c=0;c<4;c++) {
            if(val[c]>best) {best=val[c]; id=4*j+c;}
        }
    }
    float m=simd_max(best);
    uint tok=simd_min(best==m ? id : ~0u);
    if(lane==0) {maxima[sg]=m; winners[sg]=tok;}
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg!=0) return;
    best=lane<8 ? maxima[lane] : -INFINITY;
    m=simd_max(best);
    tok=simd_min(lane<8 && best==m ? winners[lane] : ~0u);
    if(lane==0) ids[t]=tok;
}
#elif OP == 8
// Two-tap dynamic convolution, shared coefficients per group of 16 channels.
kernel void main0(device const float4 *x [[buffer(0)]], device const float *coeff [[buffer(1)]],
                  device const float4 *base [[buffer(2)]], device float4 *out [[buffer(3)]],
                  constant Frame &f [[buffer(4)]], constant Params &p [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    uint width=p.k/4, t=i/width, c=i%width;
    if(t>=f.n) return;
    uint b=p.m*2*width+c, d=(t*4+p.m*2)*(width/4)+c/4;
    float4 y=x[i]*(base[b]+coeff[d]);
    if(t) y+=x[i-width]*(base[b+width]+coeff[d+width/4]);
    out[i]=p.m ? out[i]+y : y;
}
#elif OP == 9
// Assistant uses split-half (NeoX) RoPE, unlike the target. k=0 injects
// projected target features into the KV ring without writing queries.
kernel void main0(device float2 *q [[buffer(0)]], device const float2 *k [[buffer(1)]],
                  device const float2 *v [[buffer(2)]], device const float2 *qw [[buffer(3)]],
                  device const float2 *kw [[buffer(4)]], device half2 *cache [[buffer(5)]],
                  device const float2 *inv_freq [[buffer(6)]],
                  constant Frame &f [[buffer(7)]], constant Params &p [[buffer(8)]],
                  uint2 g [[threadgroup_position_in_grid]], uint i [[thread_index_in_simdgroup]]) {
    bool key=g.x>=p.k;
    constant uint *f_ext = reinterpret_cast<constant uint *>(&f);
    uint h=key?g.x-p.k:g.x;
    uint pos=(f.flags == 2u) ? f_ext[8u + g.y] : (f.pos+g.y);
    uint phys=f.pos+g.y;
    uint j=(g.y*(key?p.m:p.k)+h)*64+i;
    float2 a=key?k[j]:q[j], b=key?k[j+32]:q[j+32];
    float inv=rsqrt(simd_sum(dot(a,a)+dot(b,b))/128.f+p.eps);
    a*=inv*(key?kw[i]:qw[i]); b*=inv*(key?kw[i+32]:qw[i+32]);
    float2 angle=float(pos)*inv_freq[i];
    float2 u=a*cos(angle)-b*sin(angle), z=b*cos(angle)+a*sin(angle);
    if(key) {
        uint s=((phys%p.ring)*p.m+h)*128+i;
        cache[s]=half2(u); cache[s+32]=half2(z);
        cache[s+64]=half2(v[j]); cache[s+96]=half2(v[j+32]);
    } else { q[j]=u; q[j+32]=z; }
}
#endif
