// Shared Wave32 operations for the two FastConformer graphs. Each descriptor
// has an op-specific element type; aliases do not require additional bindings.
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x_id=2) in;
layout(constant_id=0) const uint OP = 0;
layout(push_constant) uniform Params {
    uint a0, a1, a2, a3, a4, a5;
    float f0, f1;
} pc;
#define SLOT(N) \
    layout(binding=N) buffer F##N { float b##N[]; }; \
    layout(binding=N) buffer H##N { float16_t h##N[]; }; \
    layout(binding=N) buffer U##N { uint u##N[]; };
SLOT(0)
SLOT(1)
SLOT(2)
SLOT(3)
SLOT(4)
SLOT(5)
SLOT(6)
#define tid gl_LocalInvocationIndex
#define lane gl_SubgroupInvocationID
#define sg gl_SubgroupID
#define gx gl_WorkGroupID.x
#define gy gl_WorkGroupID.y
#define idx gl_GlobalInvocationID.x

float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }
float silu(float x) { return x * sigmoid(x); }
shared vec2 partials[8];
shared uint indices[8];
shared float glu[520];

vec2 groupSum(vec2 v) {
    vec2 s = subgroupAdd(v);
    if (lane == 0) partials[sg] = s;
    barrier();
    s = vec2(0);
    for (uint i = 0; i < gl_NumSubgroups; ++i) s += partials[i];
    return s;
}

uint argmax(uint base, uint n) {
    float best = -3.402823e38;
    uint id = 0xffffffffu;
    for (uint i = tid; i < n; i += 256) {
        float v = b0[base + i];
        if (v > best) { best = v; id = i; }
    }
    float m = subgroupMax(best);
    uint winner = subgroupMin(best == m ? id : 0xffffffffu);
    if (lane == 0) { partials[sg].x = m; indices[sg] = winner; }
    barrier();
    best = -3.402823e38;
    for (uint i = 0; i < 8; ++i) {
        float v = partials[i].x;
        if (v > best || (v == best && indices[i] < id)) { best = v; id = indices[i]; }
    }
    return id;
}

// Each workgroup owns all 256 channels of one output pixel. The first
// convolution is channel-major; depthwise feeds a pixel-major WMMA GEMM.
void subsample(bool causal, bool depthwise) {
    int pad = causal ? 2 : 1;
    float v = b2[tid];
    for (uint k = 0; k < 9; ++k) {
        uint t = gx * 2 + k / 3 - pad, f = gy * 2 + k % 3 - pad;
        if (t >= pc.a0 || f >= pc.a1) continue;
        uint off = t * pc.a1 + f;
        float x = depthwise ? float(h0[tid * pc.a0 * pc.a1 + off]) : b0[off];
        v = fma(x, b1[tid * 9 + k], v);
    }
    if (depthwise) h3[(gx * pc.a3 + gy) * 256 + tid] = float16_t(v);
    else h3[(tid * pc.a2 + gx) * pc.a3 + gy] = float16_t(causal ? max(v, 0.0) : silu(v));
}

void transposePixel(bool relu) {
    float v = float(h0[(gx * pc.a3 + gy) * 256 + tid]) + b1[tid];
    uint row = pc.a4 == 0 ? tid * pc.a2 + gx : gx * 256 + tid;
    h2[row * pc.a3 + gy] = float16_t(relu ? max(v, 0.0) : silu(v));
}

void residual() {
    if (idx >= pc.a0) return;
    uint i = gy * pc.a0 + idx;
    float v = float(h1[i]);
    if (pc.a2 != 0) v += b2[idx];
    b0[i] = (pc.a3 != 0 ? 0.0 : b0[i]) + v * pc.f0;
}

// One workgroup per channel, up to 512 encoder frames plus eight halo cells.
void conformerConv(bool causal) {
    uint pad = causal ? 8 : 4;
    if (tid < pad) glu[tid] = 0.0;
    if (tid < 8 - pad) glu[pad + pc.a0 + tid] = 0.0;
    for (uint t = tid; t < pc.a0; t += 256) {
        uint p = t * 2 * pc.a1 + gx;
        float a = float(h0[p]), b = float(h0[p + pc.a1]);
        if (!causal) { a += b1[gx]; b += b1[gx + pc.a1]; }
        glu[t + pad] = a * sigmoid(b);
    }
    barrier();
    for (uint t = tid; t < pc.a0; t += 256) {
        float v = causal ? 0.0 : b3[gx];
        for (uint j = 0; j < 9; ++j) {
            uint p = gx * 9 + j;
            v = fma(glu[t+j], causal ? b1[p] : b2[p], v);
        }
        if (causal) b2[t * pc.a1 + gx] = v;
        else h4[t * pc.a1 + gx] = float16_t(silu(v));
    }
}

// GGUF split streams: each 32-value block stores low and high halves
// in the two nibbles of the same 16 bytes.
uint nibble(uint i) {
    uint word = u0[(i >> 5) * 4 + ((i >> 2) & 3)];
    return (word >> ((i & 3) * 8 + ((i >> 2) & 4))) & 15;
}
float q41(uint i) {
    vec2 dm = unpackHalf2x16(u1[i >> 5]);
    return float(nibble(i)) * dm.x + dm.y;
}

// Merge four independent online softmax states without materializing scores.
shared vec4 shOut[128];
vec4 mergeAttention(vec4 acc, float m, float z) {
    if (lane == 0) partials[sg] = vec2(m, z);
    shOut[sg * 32 + lane] = acc;
    barrier();
    float peak = max(max(partials[0].x, partials[1].x), max(partials[2].x, partials[3].x));
    vec4 sum = vec4(0);
    float norm = 0;
    for (uint i = 0; i < 4; ++i) {
        float w = exp(partials[i].x - peak);
        sum += w * shOut[i * 32 + lane];
        norm += w * partials[i].y;
    }
    return sum / norm;
}
