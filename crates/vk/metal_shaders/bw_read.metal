// LMTL_SLOTS: 0,1
// LMTL_PUSH: 30
#include <metal_stdlib>
using namespace metal;

struct Pc {
    uint n_vec4;
    uint n_threads;
};

kernel void main0(
    device const uint4* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant Pc& pc [[buffer(30)]],
    uint tid [[thread_position_in_grid]],
    uint ltid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tgsz [[threads_per_threadgroup]]
) {
    if (tid >= pc.n_threads) { return; }

    // Contiguous page-local tile per threadgroup so 16 KiB GPU TLB entries never thrash
    // and Apple AGX's hardware L2/SLC stream prefetcher locks onto sequential cache lines!
    uint n_tgs = pc.n_threads / tgsz;
    uint vecs_per_tg = (pc.n_vec4 / n_tgs) & ~1023u;
    uint tg_start = tgid * vecs_per_tg;
    uint tg_end = (tgid + 1u == n_tgs) ? pc.n_vec4 : (tg_start + vecs_per_tg);

    uint4 a0 = uint4(0u), a1 = uint4(0u), a2 = uint4(0u), a3 = uint4(0u);
    uint step = tgsz;
    uint i = tg_start + ltid;
    for (; i + 3u * step < tg_end; i += 4u * step) {
        a0 += src[i];
        a1 += src[i + step];
        a2 += src[i + 2u * step];
        a3 += src[i + 3u * step];
    }
    for (; i < tg_end; i += step) {
        a0 += src[i];
    }

    uint4 s = a0 + a1 + a2 + a3;
    dst[tid] = s.x + s.y + s.z + s.w;
}
