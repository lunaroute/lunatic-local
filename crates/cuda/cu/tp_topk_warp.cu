// Exact warp-queue vocabulary selector for sampled Qwen4 TP decode.
// Keeps the tp_comm.cu:tp_vocab_top64 packet ABI and finite-value/ID ordering.
#include "common.cuh"

struct AsrOpArgs {
    uint64_t b0, b1, b2, b3, b4, b5, b6;
    uint32_t a0, a1, a2, a3, a4, a5;
    float f0, f1;
};
static_assert(sizeof(AsrOpArgs) == 88, "AsrOpArgs ABI mismatch");

// Carry the original bits independently of the comparison key: zero signs must
// survive, while +/-0 compare equal. No FP instructions, including under FTZ.
struct TwCandidate {
    uint32_t bits, id, key;
};

LF_DEV TwCandidate tw_invalid() {
    return {0xff800000u, 0xffffffffu, 0x007fffffu};
}

LF_DEV bool tw_better(TwCandidate a, TwCandidate b) {
    return a.key > b.key || (a.key == b.key && a.id < b.id);
}

LF_DEV TwCandidate tw_select(TwCandidate a, TwCandidate b, bool best) {
    return (best ? tw_better(b, a) : tw_better(a, b)) ? b : a;
}

LF_DEV TwCandidate tw_shuffle(TwCandidate a, uint32_t lane) {
    return {__shfl_sync(0xffffffffu, a.bits, lane),
            __shfl_sync(0xffffffffu, a.id, lane),
            __shfl_sync(0xffffffffu, a.key, lane)};
}

LF_DEV TwCandidate tw_xor(TwCandidate a, uint32_t mask) {
    return {__shfl_xor_sync(0xffffffffu, a.bits, mask),
            __shfl_xor_sync(0xffffffffu, a.id, mask),
            __shfl_xor_sync(0xffffffffu, a.key, mask)};
}

// Descending bitonic merge of a 32-entry sequence, one entry per lane.
LF_DEV TwCandidate tw_merge32(TwCandidate a, uint32_t lane) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        a = tw_select(a, tw_xor(a, delta), (lane & delta) == 0);
    }
    return a;
}

LF_DEV TwCandidate tw_sort32(TwCandidate a, uint32_t lane) {
    #pragma unroll
    for (int size = 2; size <= 32; size <<= 1) {
        #pragma unroll
        for (int delta = size >> 1; delta > 0; delta >>= 1) {
            bool best = ((lane & size) == 0) == ((lane & delta) == 0);
            a = tw_select(a, tw_xor(a, delta), best);
        }
    }
    return a;
}

// Logical slots are [a at lanes 0..31, b at lanes 0..31]. Scalar fields and
// compile-time shuffle stages avoid dynamically indexed register/local arrays.
LF_DEV void tw_sort64(TwCandidate& a, TwCandidate& b, uint32_t lane) {
    a = tw_sort32(a, lane);
    b = tw_shuffle(tw_sort32(b, lane), 31u - lane);
    TwCandidate lo = tw_select(a, b, false);
    a = tw_select(a, b, true);
    b = lo;
    a = tw_merge32(a, lane);
    b = tw_merge32(b, lane);
}

// Exact top-64 of two sorted 64-entry queues. Reverse the second list, perform
// the first stage of a 128-entry bitonic merge, and discard ONLY its lower 64.
// The retained half is bitonic, so six further compare-exchange stages sort it.
LF_DEV void tw_top64(TwCandidate& a, TwCandidate& b,
                     TwCandidate c, TwCandidate d, uint32_t lane) {
    a = tw_select(a, tw_shuffle(d, 31u - lane), true);
    b = tw_select(b, tw_shuffle(c, 31u - lane), true);
    TwCandidate lo = tw_select(a, b, false);
    a = tw_select(a, b, true);
    b = lo;
    a = tw_merge32(a, lane);
    b = tw_merge32(b, lane);
}

template<bool Checked>
LF_DEV TwCandidate tw_load(const uint32_t* input, uint32_t width,
                          uint32_t c, uint32_t end, const AsrOpArgs& a,
                          uint32_t& unsafe) {
    if (c >= end) return tw_invalid();
    uint32_t bits = input[c];
    uint64_t id = a.a3 == 0 ? (uint64_t)a.a1 + c : input[width + c];
    if (id >= a.a2) return tw_invalid();
    const uint32_t exponent = bits & 0x7f800000u;
    if (Checked) {
        // Inspect the bits already loaded, including values that lose top-k.
        // Padding is excluded above; +/-0 are safe even with FTZ enabled.
        unsafe |= exponent == 0x7f800000u
            || (exponent == 0 && (bits & 0x007fffffu) != 0);
    }
    if (exponent == 0x7f800000u) return tw_invalid();
    uint32_t key = (bits & 0x7fffffffu) == 0 ? 0x80000000u
        : lf_xor_b32(bits, (bits >> 31) ? 0xffffffffu : 0x80000000u);
    return {bits, (uint32_t)id, key};
}

LF_DEV TwCandidate tw_top32(TwCandidate a, TwCandidate b, uint32_t lane) {
    return tw_merge32(tw_select(a, tw_shuffle(b, 31u - lane), true), lane);
}

// Small-k specialization: retain 32 exact winners per warp, not 64. Candidate
// input from pass 1 has padded half-packets; skip all-invalid batches uniformly.
template<bool Checked>
LF_DEV void tw_run32(const AsrOpArgs& a, TwCandidate* queues, uint32_t& unsafe) {
    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t width = a.a0, parts = gridDim.x;
    const uint32_t begin = blockIdx.x * width / parts;
    const uint32_t end = (blockIdx.x + 1) * width / parts;
    const uint32_t* input = (const uint32_t*)a.b0 + (uint64_t)blockIdx.y * width * (a.a3 ? 2u : 1u);
    TwCandidate q = tw_invalid();
    const uint32_t step = a.a3 ? 64u : 32u;
    #pragma unroll 1
    for (uint32_t batch = begin + warp * step; batch < end; batch += 8u * step) {
        TwCandidate v = tw_load<Checked>(input, width, batch + lane, end, a, unsafe);
        if (__any_sync(0xffffffffu, v.id != 0xffffffffu)) {
            q = tw_top32(q, tw_sort32(v, lane), lane);
        }
        if (a.a3) {
            v = tw_load<Checked>(input, width, batch + lane + 32, end, a, unsafe);
            if (__any_sync(0xffffffffu, v.id != 0xffffffffu)) {
                q = tw_top32(q, tw_sort32(v, lane), lane);
            }
        }
    }
    queues[warp * 32 + lane] = q;
    #pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        __syncthreads();
        if (warp < 8u / (2u * step)) {
            uint32_t base = warp * 2u * step * 32;
            q = tw_top32(queues[base + lane], queues[base + step * 32 + lane], lane);
            if (step < 4) queues[base + lane] = q;
        }
    }
    if (warp == 0) {
        if (lane >= a.a4) q = tw_invalid();
        const uint32_t out_width = parts * 64, dst = blockIdx.x * 64 + lane;
        uint32_t* output = (uint32_t*)a.b1 + (uint64_t)blockIdx.y * out_width * 2;
        output[dst] = q.bits; output[out_width + dst] = q.id;
        output[dst + 32] = 0xff800000u; output[out_width + dst + 32] = 0xffffffffu;
    }
}

// Exactly the existing tp_vocab_top64 AsrOpArgs ABI:
// b0=input, b1=nonoverlapping output; a0=width, a1=dense global-ID offset,
// a2=exclusive valid-ID bound, a3=mode, a4=0 means 64, otherwise 1..64.
// mode 0: grid=(64,rows,1), width<=262144, input [rows,width] float bits.
// mode 1: grid=(1,rows,1), width=4096, input [rows,8192] u32 words, values
//         followed by global IDs (a1 ignored). Valid IDs must be unique per row.
// Both modes: block=(256,1,1), same a4 in both passes. Output per row is
// [gridDim.x*64 value words, gridDim.x*64 ID words]. Partition p covers
// [p*width/parts,(p+1)*width/parts). All 64 slots are always written;
// discarded/nonfinite/padded slots are (-inf,UINT32_MAX).
//
// Each warp streams ALL its <=512 inputs through a sorted 64-entry queue,
// loading/sorting 64 at a time. An input is discarded only after 64 entries
// from that warp outrank it: no lossy per-thread shortlist. Three exact merge
// rounds combine eight warp queues. There are just THREE block barriers,
// independent of k, and no repeated block-wide winner selection. k<=32 uses a
// 32-entry queue; larger k retains 64 internally.
// No per-thread arrays or register-cap launch bounds; inspect ptxas spill counts
// on sm_86 and sm_121a before adoption rather than assuming zero spills.
template<bool Checked>
LF_DEV void tw_store_flags(const AsrOpArgs& a, uint32_t unsafe) {
    if (Checked) {
        const uint32_t flag = __syncthreads_or(unsafe != 0);
        if (threadIdx.x == 0)
            ((uint32_t*)a.b2)[(uint64_t)blockIdx.y * 64 + blockIdx.x] = flag;
    }
}

template<bool Checked>
LF_DEV void tw_run(const AsrOpArgs& a) {
    if (Checked) {
        // Fail closed on an invalid launch, never reuse a previous safe flag.
        // As with the packet ABI, callers must provide 64 flag slots per row.
        if (a.b2 && blockIdx.x < 64 && threadIdx.x == 0
            && threadIdx.y == 0 && threadIdx.z == 0 && blockIdx.z == 0)
            ((uint32_t*)a.b2)[(uint64_t)blockIdx.y * 64 + blockIdx.x] = 1;
        if (!a.b2 || a.a3 != 0) return;
    }
    if (blockDim.x != 256 || blockDim.y != 1 || blockDim.z != 1 || gridDim.z != 1
        || a.a3 > 1 || a.a4 > 64
        || (a.a3 == 0 && (a.a0 > 262144 || gridDim.x != 64))
        || (a.a3 == 1 && (a.a0 != 4096 || gridDim.x != 1))) return;

    __shared__ TwCandidate queues[8 * 64];
    uint32_t unsafe = 0;
    if (a.a4 > 0 && a.a4 <= 32) {
        tw_run32<Checked>(a, queues, unsafe);
        tw_store_flags<Checked>(a, unsafe);
        return;
    }

    const uint32_t lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const uint32_t width = a.a0, parts = gridDim.x;
    const uint32_t begin = blockIdx.x * width / parts;
    const uint32_t end = (blockIdx.x + 1) * width / parts;
    const uint64_t stride = (a.a3 == 0 ? 1ull : 2ull) * width;
    const uint32_t* input = (const uint32_t*)a.b0 + blockIdx.y * stride;
    TwCandidate q0 = tw_invalid(), q1 = tw_invalid();
    // Warp-uniform bounds: all lanes participate in every full-mask shuffle,
    // including the incomplete final batch. No input is loaded twice or omitted.
    #pragma unroll 1
    for (uint32_t batch = begin + warp * 64; batch < end; batch += 512) {
        TwCandidate v0 = tw_load<Checked>(input, width, batch + lane, end, a, unsafe);
        TwCandidate v1 = tw_load<Checked>(input, width, batch + lane + 32, end, a, unsafe);
        tw_sort64(v0, v1, lane);
        tw_top64(q0, q1, v0, v1, lane);
    }

    queues[warp * 64 + lane] = q0;
    queues[warp * 64 + lane + 32] = q1;
    #pragma unroll
    for (int step = 1; step <= 4; step <<= 1) {
        __syncthreads();
        if (warp < 8u / (2u * step)) {
            uint32_t base = warp * 2u * step * 64;
            q0 = queues[base + lane];
            q1 = queues[base + lane + 32];
            TwCandidate v0 = queues[base + step * 64 + lane];
            TwCandidate v1 = queues[base + step * 64 + lane + 32];
            tw_top64(q0, q1, v0, v1, lane);
            // Disjoint queue pairs per active warp; no cross-warp read/write
            // overlap within a round. The next round starts with a barrier.
            if (step < 4) {
                queues[base + lane] = q0;
                queues[base + lane + 32] = q1;
            }
        }
    }
    if (warp == 0) {
        const uint32_t keep = a.a4 ? a.a4 : 64;
        if (lane >= keep) q0 = tw_invalid();
        if (lane + 32 >= keep) q1 = tw_invalid();
        const uint32_t out_width = parts * 64, dst = blockIdx.x * 64 + lane;
        uint32_t* output = (uint32_t*)a.b1 + (uint64_t)blockIdx.y * out_width * 2;
        output[dst] = q0.bits;
        output[dst + 32] = q1.bits;
        output[out_width + dst] = q0.id;
        output[out_width + dst + 32] = q1.id;
    }
    tw_store_flags<Checked>(a, unsafe);
}

extern "C" __global__ __launch_bounds__(256, 1)
void tp_vocab_top64_warp(const __grid_constant__ AsrOpArgs a) {
    tw_run<false>(a);
}

// FIRST dense pass only: same packet/launch ABI, plus b2 = u32[rows,64]
// flags (0=safe, 1=nonfinite/nonzero subnormal in valid vocabulary).
// Every producer initializes and overwrites its flag on every valid call.
// Second pass remains tp_vocab_top64_warp, with the same requested a4=k.
extern "C" __global__ __launch_bounds__(256, 1)
void tp_vocab_top64_warp_checked(const __grid_constant__ AsrOpArgs a) {
    tw_run<true>(a);
}
