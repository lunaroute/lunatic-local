// LMTL_SLOTS: 0,1,2,3,4,5
// LMTL_PUSH: 30
#include <metal_stdlib>
using namespace metal;

struct Pc {
    uint op;
    uint idx;
    uint val;
};

kernel void main0(
    device atomic_uint* flags [[buffer(0)]],
    device const uint* words [[buffer(1)]],
    device const uint* scales [[buffer(2)]],
    device uint* twin [[buffer(3)]],
    device uint* twin_sa [[buffer(4)]],
    device const atomic_uint* staged [[buffer(5)]],
    constant Pc& pc [[buffer(30)]]
) {
    if (pc.op == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&flags[pc.idx], pc.val, memory_order_relaxed);
    } else if (pc.op == 1u) {
        uint n = 0u;
        while (atomic_load_explicit(&flags[pc.idx], memory_order_relaxed) != pc.val && n < 4000000000u) {
            for (uint j = 0u; j < 256u; ++j) { n += j * 7u + 3u; }
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    } else if (pc.op == 4u) {
        uint h = 2166136261u;
        for (uint i = 0u; i < pc.val; ++i) {
            uint x = words[i];
            h = h * 16777619u ^ x;
            twin[i] = x;
        }
        for (uint i = 0u; i < pc.val / 8u; ++i) {
            uint x = scales[i];
            h = h * 16777619u ^ x;
            twin_sa[i] = x;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&flags[pc.idx], h, memory_order_relaxed);
    } else if (pc.op == 5u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        for (uint i = pc.idx; i < pc.val; ++i) {
            twin[i] = atomic_load_explicit(&staged[i], memory_order_relaxed);
        }
    } else {
        for (uint j = 0u; j < pc.val - pc.idx; ++j) {
            twin[j] = words[pc.idx + j];
        }
    }
}
