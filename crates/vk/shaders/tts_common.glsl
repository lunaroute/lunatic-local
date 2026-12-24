// Shared declarations for the Qwen3-TTS Vulkan shader modules (`tts_ops.comp`, `tts_conv.comp`,
// `tts_sampler.comp`). Split across modules so each pipeline's static shared-memory footprint is
// minimal: the GEMV/attention/norm module needs only `sh_red`, the tiled convs own their tiles,
// and the sampler owns its vocabulary scratch.
// Vulkan compute kernels for Qwen3-TTS-12Hz (0.6B/1.7B Base + CustomVoice).
// Direct port of the Apple Silicon Metal `qwen3_tts.metal` ops to GLSL (AMD RDNA 3/3.5 Wave32,
// 32-lane subgroups via `subgroupSizeControl`).
//
// One pipeline per op: specialization constant 0 selects `OP`, constant 2 holds the workgroup
// size. Static dimensions live in the 32-byte push constant `pc`. Dynamic per-step values
// (position, sequence length, history length, offsets) live in binding 7 (`FrameState`,
// 8 words) so recorded command buffers can be replayed across decode steps.
//
// Bindings 0..6 are op-specific buffers (see each OP); binding 7 is always the FrameState
// buffer or a dummy. Every pipeline binds all eight slots.

#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

#define SLOT(N) \
    layout(binding = N) buffer F##N { float b##N##f[]; }; \
    layout(binding = N) buffer H##N { float16_t h##N[]; }; \
    layout(binding = N) buffer U##N { uint u##N[]; }; \
    layout(binding = N) buffer V##N { uvec2 v##N[]; };
SLOT(0)
SLOT(1)
SLOT(2)
SLOT(3)
SLOT(4)
SLOT(5)
SLOT(6)
SLOT(7)

layout(push_constant) uniform Params {
    uint n0;
    uint n1;
    uint n2;
    uint n3;
    uint n4;
    uint n5;
    float f0;
    float f1;
} pc;

// FrameState (binding 7): { pos, seq_len, hist_len, tok_id, dst_off, flags, f_scale, pad }
#define ST_POS      u7[0]
#define ST_SEQ_LEN  u7[1]
#define ST_HIST_LEN u7[2]
#define ST_TOK_ID   u7[3]
#define ST_DST_OFF  u7[4]
#define ST_FLAGS    u7[5]

#define TID  gl_LocalInvocationIndex
#define LANE gl_SubgroupInvocationID
#define SG   gl_SubgroupID
#define NSUB gl_NumSubgroups
#define WGX  gl_WorkGroupID.x
#define WGY  gl_WorkGroupID.y
#define WGZ  gl_WorkGroupID.z
#define GIDX gl_GlobalInvocationID.x
#define GIDY gl_GlobalInvocationID.y

#define WGSZ_X gl_WorkGroupSize.x

// Workgroup reduction scratch (256 B; shared by every module).
shared float sh_red[64];

const float NEG_INF = uintBitsToFloat(0xFF800000u);

float silu_f(float x) {
    return x / (1.0 + exp(-x));
}

// Exact erf-based GELU (Abramowitz & Stegun 7.1.26, < 1.5e-7 max error vs mlx.nn.gelu).
float gelu_exact_f(float x) {
    float z = x * 0.7071067811865475;
    float sgn = (z < 0.0) ? -1.0 : 1.0;
    float az = abs(z);
    float t = 1.0 / (1.0 + 0.3275911 * az);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                     - 0.284496736) * t + 0.254829592) * t * exp(-az * az);
    return 0.5 * x * (1.0 + sgn * y);
}

float s8(uint b) {
    return float(int(b << 24u) >> 24);
}

// Reduce a per-invocation value across the whole workgroup.
float wg_sum(float v) {
    float sg = subgroupAdd(v);
    if (LANE == 0u) sh_red[SG] = sg;
    barrier();
    float total = 0.0;
    for (uint s = 0u; s < NSUB; ++s) total += sh_red[s];
    barrier();
    return total;
}

