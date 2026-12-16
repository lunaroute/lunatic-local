// Qwen and Inkling projectors. Matrices have row-major activations and output-major weights.
#include "common.cuh"
#include <mma.h>

struct VisionArgs {
    const void *x;
    const void *w;
    const float *bias;
    void *y;
    const float *residual;
    const float *scale;
    int m, k, n;
    float param;
};
static_assert(sizeof(VisionArgs) == 64);

// One warp owns one native tile. The caller pads the row allocation to 16
// but excludes padding from all reductions, including bidirectional attention.
LF_KERNEL(q4_vision_linear, VisionArgs) {
    using namespace nvcuda;
    int row = blockIdx.y * 16;
    int col = blockIdx.x * 16;
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> x;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> w;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.f);
    for (int j=0; j<a.k; j+=16) {
        wmma::load_matrix_sync(x, (const half*)a.x + row*a.k+j, a.k);
        wmma::load_matrix_sync(w, (const half*)a.w + col*a.k+j, a.k);
        wmma::mma_sync(acc,x,w,acc);
    }
    __shared__ __align__(32) float tile[256];
    wmma::store_matrix_sync(tile,acc,16,wmma::mem_row_major);
    __syncwarp();
    for (int i=threadIdx.x;i<256;i+=32) {
        int r = row+i/16, c = col+i%16, off = r*a.n+c;
        if (r<a.m) {
            float v = tile[i] + (a.bias ? a.bias[c] : 0.f);
            if (a.scale) v*=a.scale[c];
            ((float*)a.y)[off] = a.residual ? a.residual[off]+v : v;
        }
    }
}

LF_KERNEL(q4_vision_norm, VisionArgs) {
    int base = blockIdx.x*a.k;
    const float *x=(const float*)a.x+base;
    __shared__ float tmp[8];
    float sum=0.f;
    for(int j=threadIdx.x;j<a.k;j+=256) sum+=x[j];
    float mean=lf_block_sum<8>(sum,tmp)/a.k;
    float ss=0.f;
    for(int j=threadIdx.x;j<a.k;j+=256) {
        float d=x[j]-mean;
        ss+=d*d;
    }
    float inv=rsqrtf(lf_block_sum<8>(ss,tmp)/a.k+a.param);
    for(int j=threadIdx.x;j<a.k;j+=256) {
        float out=(x[j]-mean)*inv*((const float*)a.w)[j]+a.bias[j];
        if(a.y==a.x) ((float*)a.y)[base+j]=out;
        else ((half*)a.y)[base+j]=__float2half_rn(out);
    }
}

LF_KERNEL(q4_vision_gelu, VisionArgs) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<a.m*a.k) {
        float x=((const float*)a.x)[j];
        ((half*)a.y)[j]=__float2half_rn(0.5f*x*(1.f+(a.n ? erff(x*0.7071067812f) : tanhf(0.7978845608f*x*(1.f+0.044715f*x*x)))));
    }
}

// Rotate halves of each Q and K head in place. Positions follow merger order.
LF_KERNEL(q4_vision_rope, VisionArgs) {
    int row=blockIdx.x, head=blockIdx.y, half_d=a.k/2;
    int j=threadIdx.x;
    if(j>=half_d) return;
    int axis=j/(half_d/2);
    float pos=((const unsigned*)a.w)[2*row+axis];
    float angle=pos*powf(a.param,-2.f*(j%(half_d/2))/half_d);
    float s,c;
    sincosf(angle,&s,&c);
    for(int off=0;off<2;++off) {
        // Inkling pairs adjacent dimensions, Qwen pairs the split halves.
        int second=a.m ? 1 : half_d;
        float *p=(float*)a.y+row*3*a.n+off*a.n+head*a.k+(a.m ? 2*j : j);
        float l=p[0],r=p[second];
        p[0]=l*c-r*s;
        p[second]=l*s+r*c;
    }
}

// One query/head per CTA. Only the scores of a single query are materialized.
LF_KERNEL(q4_vision_attention, VisionArgs) {
    int row=blockIdx.x, head=blockIdx.y, t=threadIdx.x;
    const float *base=(const float*)a.x+head*a.k;
    __shared__ float q[72], scores[2304], tmp[8];
    if(t<a.k) q[t]=base[row*3*a.n+t];
    __syncthreads();
    float peak=-FLT_MAX;
    // Eight adjacent lanes read one aligned 32-byte key sector together.
    // 64 or 72 channels divide into eight or nine sectors. Keep every
    // lane active through the shuffle, even for a final partial warp.
    int lane=t&7;
    for(int i=t/8;i<(a.m+3)/4*4;i+=256/8) {
        const float *key=base+(3*min(i,a.m-1)+1)*a.n;
        float dot=0.f;
        #pragma unroll
        for(int j=lane;j<64;j+=8) dot=fmaf(q[j],key[j],dot);
        if(a.k==72) dot=fmaf(q[64+lane],key[64+lane],dot);
        #pragma unroll
        for(int d=4;d;d>>=1) dot+=__shfl_xor_sync(0xffffffffu,dot,d);
        float score=dot*rsqrtf(float(a.k));
        if(lane==0 && i<a.m) scores[i]=score;
        peak=fmaxf(peak,score);
    }
    peak=lf_warp_max(peak);
    if((t&31)==0) tmp[t>>5]=peak;
    __syncthreads();
    for(int w=0;w<8;++w) peak=fmaxf(peak,tmp[w]);
    __syncthreads();
    float sum=0.f;
    for(int i=t;i<a.m;i+=256) {
        scores[i]=expf(scores[i]-peak);
        sum+=scores[i];
    }
    float den=lf_block_sum<8>(sum,tmp);
    if(t<a.k) {
        float v=0.f;
        for(int i=0;i<a.m;++i) v=fmaf(scores[i],base[(3*i+2)*a.n+t],v);
        ((half*)a.y)[row*a.n+head*a.k+t]=__float2half_rn(v/den);
    }
}

// Drop Inkling's class token and gather four row-major neighbors per output.
LF_KERNEL(vision_merge, VisionArgs) {
    int r=blockIdx.x, cols=a.n/2;
    for (int j=threadIdx.x;j<4*a.k;j+=blockDim.x) {
        int sub=j/a.k;
        int y=2*(r/cols)+sub/2, x=2*(r%cols)+sub%2;
        float v=((const float*)a.x)[(1+y*a.n+x)*a.k+j%a.k];
        ((half*)a.y)[r*4*a.k+j]=__float2half_rn(v);
    }
}

// Text rows already contain ordinary word embeddings. Visual rows override all HC streams.
LF_KERNEL(q4_vision_inject, VisionArgs) {
    int row=blockIdx.x;
    unsigned idx=((const uint4*)a.w)[row].w;
    if (!idx) return;
    const float *src=(const float*)a.x+(idx-1)*a.k;
    for (int j=threadIdx.x;j<a.k;j+=blockDim.x) {
        for (int h=0;h<a.n;++h) {
            int dst=(row*a.n+h)*a.k+j;
            if (a.param!=0.f) ((bf16_t*)a.y)[dst]=__float2bfloat16(src[j]);
            else ((float*)a.y)[dst]=src[j];
        }
    }
}
