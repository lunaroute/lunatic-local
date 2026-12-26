#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <AvailabilityMacros.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include "metal_rt.h"

#if !defined(LUNATIC_FORCE_MTL3_SDK) && defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
#define LUNATIC_HAS_MTL4_SDK 1
#else
#define LUNATIC_HAS_MTL4_SDK 0
#endif

#pragma clang diagnostic ignored "-Wunguarded-availability-new"

static bool macos_at_least(NSInteger major) {
    static NSInteger cached_major = 0;
    if (cached_major == 0) {
        cached_major = [[NSProcessInfo processInfo] operatingSystemVersion].majorVersion;
    }
    return cached_major >= major;
}

static void set_err(char* out, size_t cap, const char* msg) {
    if (out && cap > 0) {
        std::snprintf(out, cap, "%s", msg ? msg : "unknown Metal error");
    }
}

static double now_secs() {
    static mach_timebase_info_data_t tb = {0, 0};
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double)mach_absolute_time() * (double)tb.numer / ((double)tb.denom * 1e9);
}

static const char* kBuiltinUtilMsl = R"(
#include <metal_stdlib>
using namespace metal;

struct FillPc {
    uint count_u32;
    uint val;
};

kernel void lunatic_fill_u32(
    device uint* dst [[buffer(0)]],
    constant FillPc& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < pc.count_u32) {
        dst[gid] = pc.val;
    }
}

struct CopyPc {
    uint count_u32;
    uint rem_bytes;
};

kernel void lunatic_copy_bytes(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    constant CopyPc& pc [[buffer(30)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < pc.count_u32) {
        dst[gid] = src[gid];
    } else if (gid == pc.count_u32 && pc.rem_bytes > 0u) {
        device const uchar* sb = reinterpret_cast<device const uchar*>(src) + pc.count_u32 * 4u;
        device uchar* db = reinterpret_cast<device uchar*>(dst) + pc.count_u32 * 4u;
        for (uint i = 0u; i < pc.rem_bytes; ++i) {
            db[i] = sb[i];
        }
    }
}
)";

struct LmtlBuf {
    id<MTLBuffer> buf;
    uint64_t offset;
    uint64_t size;
    uint8_t* host_ptr;
    uint64_t gpu_addr;
    bool owns_residency;
    bool is_evictable_import;
    bool in_residency;
    uint32_t hotness;
    LmtlBuf* root_import;
};

struct LmtlPipeline {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads;
    uint32_t simd_width;
    bool icb_supported;
};

struct CachedPso {
    id<MTLComputePipelineState> pso;
    uint32_t max_threads;
    uint32_t simd_width;
    bool icb_supported;
};

struct RecordedStep {
    uint8_t kind;
    uint8_t barrier_before;
    uint8_t n_bufs;
    uint8_t push_slot;
    bool icb_ok;
    id<MTLComputePipelineState> pso;
    uint32_t push_off;
    uint32_t push_len;
    uint32_t gx, gy, gz, lx;
    // Pre-resolved buffer bindings (up to 30 slots)
    uint32_t buf_first;
    // Copy / Fill
    id<MTLBuffer> src_buf;
    uint64_t src_off;
    id<MTLBuffer> dst_buf;
    uint64_t dst_off;
    uint64_t size;
    uint32_t fill_val;
};

struct BufRef {
    id<MTLBuffer> buf;
    uint64_t offset;
    uint64_t gpu_addr;
};

struct LmtlRecorded {
    std::vector<RecordedStep> steps;
    std::vector<BufRef> buf_refs;
    std::vector<uint8_t> push_bytes;
    id<MTLBuffer> push_mtl_buf;
    uint64_t push_gpu_base;
    id<MTLIndirectCommandBuffer> icb;
    uint32_t n_icb_cmds;
};

struct LmtlDevice {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue3;
    LmtlDeviceInfo info;

    // Built-in utility kernels + dummy buffer for unbound trailing slots
    id<MTLComputePipelineState> fill_pso;
    id<MTLComputePipelineState> copy_pso;
    id<MTLBuffer> dummy_buf;
    uint64_t dummy_gpu_addr;

    // Residency set (macOS 15+) + ds4-style decayed-hotness working-set budget
    id<MTLResidencySet> residency_set;
    bool residency_dirty;
    bool residency_requested;
    uint64_t pinned_residency_bytes;
    uint64_t wired_import_bytes;
    std::vector<LmtlBuf*> import_bufs;

    // Metal 4 objects (macOS 26+)
    bool use_metal4;
    bool need_device_vis_on_compute;
    id mtl4_queue;
    id mtl4_alloc;
    id mtl4_cmdbuf;
    id mtl4_arg_table;
    id<MTLBuffer> dyn_push_buf;
    uint64_t dyn_push_cap;
    id<MTLSharedEvent> shared_event;
    MTLSharedEventListener* event_listener;
    dispatch_queue_t event_dq;
    bool force_direct_wait = false;
    uint64_t event_seq;
    uint64_t inflight_target;
    double inflight_t0;
    id<MTLCommandBuffer> inflight_cb3;
    id<MTLSharedEvent> pending_io_event;
    uint64_t pending_io_ticket;

    std::unordered_map<std::string, CachedPso> pso_cache;
    std::mutex mu;
};

// Process-wide GPU submission & residency teardown mutex across multiple `LmtlDevice` instances
// sharing the singleton `MTLCreateSystemDefaultDevice()` (e.g. parallel `cargo test` threads).
// Zero overhead in single-engine `serve` / `run` / `bench` (uncontended user-space atomic CAS).
static std::mutex g_mtl_gpu_mu;

static void register_residency_alloc(LmtlDevice* dev, id<MTLAllocation> alloc) {
    if (!alloc) return;
    if (macos_at_least(15)) {
        if (dev->residency_set) {
            [dev->residency_set addAllocation:alloc];
            dev->residency_dirty = true;
        }
    }
}

static void unregister_residency_alloc(LmtlDevice* dev, id<MTLAllocation> alloc) {
    if (!alloc) return;
    if (macos_at_least(15)) {
        if (dev->residency_set) {
            [dev->residency_set removeAllocation:alloc];
            dev->residency_dirty = true;
        }
    }
}

static void register_residency(LmtlDevice* dev, id<MTLBuffer> buf) {
    register_residency_alloc(dev, (id<MTLAllocation>)buf);
}

static void unregister_residency(LmtlDevice* dev, id<MTLBuffer> buf) {
    unregister_residency_alloc(dev, (id<MTLAllocation>)buf);
}

static void rebalance_import_residency_locked(LmtlDevice* dev) {
    if (!macos_at_least(15) || !dev->residency_set || dev->import_bufs.empty()) {
        return;
    }
    uint64_t ws_cap = dev->info.recommended_ws > 0 ? dev->info.recommended_ws : ~0ull;
    uint64_t margin = (ws_cap > (256ull << 20)) ? (64ull << 20) : 0ull;
    uint64_t eff_cap = ws_cap - margin;
    uint64_t import_budget = (eff_cap > dev->pinned_residency_bytes)
        ? (eff_cap - dev->pinned_residency_bytes)
        : 0ull;

    while (dev->wired_import_bytes > import_budget) {
        LmtlBuf* coldest = nullptr;
        for (LmtlBuf* b : dev->import_bufs) {
            if (b->in_residency && (!coldest || b->hotness < coldest->hotness)) {
                coldest = b;
            }
        }
        if (!coldest) break;
        [dev->residency_set removeAllocation:(id<MTLAllocation>)coldest->buf];
        coldest->in_residency = false;
        dev->wired_import_bytes = (dev->wired_import_bytes >= coldest->size)
            ? (dev->wired_import_bytes - coldest->size)
            : 0ull;
        dev->residency_dirty = true;
    }

    for (;;) {
        LmtlBuf* hottest_out = nullptr;
        for (LmtlBuf* b : dev->import_bufs) {
            if (!b->in_residency && (!hottest_out || b->hotness > hottest_out->hotness)) {
                hottest_out = b;
            }
        }
        if (!hottest_out) break;

        if (dev->wired_import_bytes + hottest_out->size <= import_budget) {
            [dev->residency_set addAllocation:(id<MTLAllocation>)hottest_out->buf];
            hottest_out->in_residency = true;
            dev->wired_import_bytes += hottest_out->size;
            dev->residency_dirty = true;
            continue;
        }

        LmtlBuf* coldest_in = nullptr;
        for (LmtlBuf* b : dev->import_bufs) {
            if (b->in_residency && b->size >= hottest_out->size && (!coldest_in || b->hotness < coldest_in->hotness)) {
                coldest_in = b;
            }
        }
        if (coldest_in && hottest_out->hotness > coldest_in->hotness + 8u) {
            [dev->residency_set removeAllocation:(id<MTLAllocation>)coldest_in->buf];
            coldest_in->in_residency = false;
            dev->wired_import_bytes = (dev->wired_import_bytes >= coldest_in->size)
                ? (dev->wired_import_bytes - coldest_in->size)
                : 0ull;
            [dev->residency_set addAllocation:(id<MTLAllocation>)hottest_out->buf];
            hottest_out->in_residency = true;
            dev->wired_import_bytes += hottest_out->size;
            dev->residency_dirty = true;
        } else {
            break;
        }
    }
}

static void flush_residency_locked(LmtlDevice* dev) {
    if (macos_at_least(15)) {
        rebalance_import_residency_locked(dev);
        if (dev->residency_set && dev->residency_dirty) {
            [dev->residency_set commit];
            uint64_t alloc_sz = dev->residency_set.allocatedSize;
            uint64_t ws_cap = dev->info.recommended_ws > 0 ? dev->info.recommended_ws : ~0ull;
            if (alloc_sz <= ws_cap) {
                if (!dev->residency_requested) {
                    [dev->residency_set requestResidency];
                    dev->residency_requested = true;
                }
            } else if (dev->residency_requested) {
                [dev->residency_set endResidency];
                dev->residency_requested = false;
            }
            dev->residency_dirty = false;
        }
    }
}

[[maybe_unused]] static void ensure_dyn_push_locked(LmtlDevice* dev, uint64_t needed) {
    if (needed <= dev->dyn_push_cap && dev->dyn_push_buf != nil) {
        return;
    }
    uint64_t new_cap = dev->dyn_push_cap ? dev->dyn_push_cap : (1ull << 20);
    while (new_cap < needed) {
        new_cap *= 2;
    }
    if (dev->dyn_push_buf) {
        unregister_residency(dev, dev->dyn_push_buf);
    }
    dev->dyn_push_buf = [dev->device newBufferWithLength:(NSUInteger)new_cap
                                                 options:MTLResourceStorageModeShared];
    dev->dyn_push_cap = new_cap;
    register_residency(dev, dev->dyn_push_buf);
}

[[maybe_unused]] static void wait_shared_event(LmtlDevice* dev, uint64_t target) {
    // Fast user-space shared-page poll for ~150 us before sleeping on semaphore:
    // eliminates XPC/GCD wakeup latency on fast decode & micro-kernel launches.
    for (int spin = 0; spin < 6000; ++spin) {
        if (dev->shared_event.signaledValue >= target) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            return;
        }
#if defined(__aarch64__)
        __asm__ volatile("yield");
#endif
    }
    if (dev->shared_event.signaledValue >= target) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    // A synchronous wait skips the listener queue and its extra wakeup for
    // long decode steps or 40-bridge MoE streaming steps. Fall back to the listener for very long submissions.
    static const int direct_wait_env = [] {
        const char* value = std::getenv("LUNATIC_MTL_DIRECT_WAIT");
        if (!value) return -1;
        return std::strcmp(value, "1") == 0 ? 1 : 0;
    }();
    const bool use_direct = (direct_wait_env == 1) || (direct_wait_env < 0 && dev->force_direct_wait);
    if (use_direct && [dev->shared_event waitUntilSignaledValue:target timeoutMS:1000]) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return;
    }
    dispatch_semaphore_t sem = dispatch_semaphore_create(0);
    [dev->shared_event notifyListener:dev->event_listener
                              atValue:target
                                block:^(id<MTLSharedEvent> _Nonnull, uint64_t) {
                                    dispatch_semaphore_signal(sem);
                                }];
    if (dev->shared_event.signaledValue < target) {
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

static int drain_inflight_locked(LmtlDevice* dev, double* out_secs, char* err_out, size_t err_cap) {
    if (dev->inflight_cb3 != nil) {
        id<MTLCommandBuffer> cb = dev->inflight_cb3;
        dev->inflight_cb3 = nil;
        dev->inflight_target = 0;
        [cb waitUntilCompleted];
        std::atomic_thread_fence(std::memory_order_seq_cst);
        double t1 = now_secs();
        if (cb.status == MTLCommandBufferStatusError) {
            set_err(err_out, err_cap, cb.error ? [[cb.error localizedDescription] UTF8String] : "async MTLCommandBuffer execution error");
            return -1;
        }
        if (out_secs) {
            double gpu_dt = cb.GPUEndTime - cb.GPUStartTime;
            *out_secs = (gpu_dt > 0.0) ? gpu_dt : (t1 - dev->inflight_t0);
        }
        return 0;
    }
    if (dev->inflight_target != 0) {
        uint64_t t = dev->inflight_target;
        dev->inflight_target = 0;
        wait_shared_event(dev, t);
        double t1 = now_secs();
        if (out_secs) *out_secs = (t1 - dev->inflight_t0);
    } else if (out_secs) {
        *out_secs = 0.0;
    }
    return 0;
}

extern "C" LmtlDevice* lmtl_device_create(char* err_out, size_t err_cap) {
    return lmtl_device_create_streaming(0, err_out, err_cap);
}

extern "C" LmtlDevice* lmtl_device_create_streaming(uint64_t residency_cap, char* err_out, size_t err_cap) {
    @autoreleasepool {
        const char* no_gpu = std::getenv("LUNATIC_FORCE_NO_GPU");
        if (no_gpu && std::strcmp(no_gpu, "0") != 0 && no_gpu[0] != '\0') {
            set_err(err_out, err_cap, "LUNATIC_FORCE_NO_GPU active");
            return nullptr;
        }
        id<MTLDevice> mtl = MTLCreateSystemDefaultDevice();
        if (!mtl) {
            set_err(err_out, err_cap, "MTLCreateSystemDefaultDevice returned nil");
            return nullptr;
        }
        auto* dev = new LmtlDevice();
        dev->device = mtl;
        dev->queue3 = [mtl newCommandQueue];
        if (!dev->queue3) {
            set_err(err_out, err_cap, "newCommandQueue failed");
            delete dev;
            return nullptr;
        }

        std::memset(&dev->info, 0, sizeof(dev->info));
        const char* nm = [[mtl name] UTF8String];
        std::snprintf(dev->info.name, sizeof(dev->info.name), "%s", nm ? nm : "Apple Silicon GPU");
        bool is_ultra = (std::strstr(dev->info.name, "Ultra") != nullptr);
        uint32_t hw_pkgs = 1;
        size_t pkg_len = sizeof(hw_pkgs);
        if (sysctlbyname("hw.packages", &hw_pkgs, &pkg_len, nullptr, 0) == 0 && hw_pkgs > 1) {
            is_ultra = true;
        }
        dev->need_device_vis_on_compute = is_ultra;

        uint32_t fam = 0;
        for (uint32_t f = 15; f >= 7; --f) {
            MTLGPUFamily gf = (MTLGPUFamily)(1000 + f);
            if ([mtl supportsFamily:gf]) {
                fam = f;
                break;
            }
        }
        if (fam < 7) {
            const char* pv = std::getenv("LUNATIC_ALLOW_PARAVIRT_GPU");
            if (!(pv && std::strcmp(pv, "1") == 0)) {
                set_err(
                    err_out,
                    err_cap,
                    "Metal device lacks MTLGPUFamilyApple7 (paravirtualized/headless VM without hardware simdgroup_matrix)"
                );
                delete dev;
                return nullptr;
            }
        }
        dev->info.apple_family = fam;
        dev->info.has_bfloat = (fam >= 8) ? 1u : 0u;
#if LUNATIC_HAS_MTL4_SDK
        dev->info.has_mpp_matmul = (macos_at_least(26) && fam >= 8) ? 1u : 0u;
#else
        dev->info.has_mpp_matmul = 0u;
#endif
        // On Apple10+ (M5+) with Metal 4 (macOS 26+), enable GPU Neural Accelerators (`mpp::tensor_ops::matmul2d`)
        // by default (`LUNATIC_ENABLE_NAX=0` opts out; `LUNATIC_ENABLE_NAX=force` enables the NAX shader path on
        // Apple8/9 + macOS 26+ for compile/parity testing without M5 hardware).
        const char* en_nax = std::getenv("LUNATIC_ENABLE_NAX");
        const bool nax_disabled = (en_nax && (std::strcmp(en_nax, "0") == 0 || std::strcmp(en_nax, "false") == 0));
        const bool nax_forced = (en_nax && std::strcmp(en_nax, "force") == 0);
        dev->info.has_nax = (dev->info.has_mpp_matmul && !nax_disabled && (fam >= 10 || nax_forced)) ? 1u : 0u;
        dev->info.max_threads_per_tg = (uint32_t)mtl.maxThreadsPerThreadgroup.width;
        dev->info.max_tg_mem_bytes = (uint32_t)mtl.maxThreadgroupMemoryLength;
        dev->info.recommended_ws = (uint64_t)mtl.recommendedMaxWorkingSetSize;
        if (residency_cap && residency_cap < dev->info.recommended_ws) {
            dev->info.recommended_ws = residency_cap;
        }
        // Optional hard cap on the Metal residency working set: `LUNATIC_GPU_WS_MB=<MiB>`.
        // `rebalance_import_residency_locked()` wires (`requestResidency`) every imported `.qsc`
        // window up to `recommended_ws - 64 MiB`. On a 16 GiB Mac (`recommended_ws` = 11.84 GiB)
        // a cap can leave imported weights outside the set. Metal 4 address-based
        // dispatch cannot rely on those weights faulting in automatically.
        if (const char* ws_mb = std::getenv("LUNATIC_GPU_WS_MB")) {
            char* end = nullptr;
            unsigned long long mb = std::strtoull(ws_mb, &end, 10);
            if (end && end != ws_mb && mb >= 256) {
                uint64_t cap = (uint64_t)mb << 20;
                if (cap < dev->info.recommended_ws) {
                    dev->info.recommended_ws = cap;
                }
            }
        }
        dev->info.max_buf_len = (uint64_t)mtl.maxBufferLength;
        long ps = sysconf(_SC_PAGESIZE);
        dev->info.page_size = (ps > 0) ? (uint64_t)ps : 16384ull;

        uint64_t memsize = 0;
        size_t mlen = sizeof(memsize);
        if (sysctlbyname("hw.memsize", &memsize, &mlen, nullptr, 0) == 0 && memsize > 0) {
            dev->info.total_ram = memsize;
        } else {
            dev->info.total_ram = dev->info.recommended_ws;
        }

        dev->residency_set = nil;
        dev->residency_dirty = false;
        dev->residency_requested = false;
        dev->pinned_residency_bytes = 0;
        dev->wired_import_bytes = 0;
        if (macos_at_least(15)) {
            NSError* rerr = nil;
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.label = @"lunatic-local-residency";
            rdesc.initialCapacity = 4096;
            dev->residency_set = [mtl newResidencySetWithDescriptor:rdesc error:&rerr];
        }

        dev->dummy_buf = [mtl newBufferWithLength:256 options:MTLResourceStorageModeShared];
        std::memset(dev->dummy_buf.contents, 0, 256);
        dev->dummy_gpu_addr = dev->dummy_buf.gpuAddress;
        register_residency(dev, dev->dummy_buf);

        // Compile built-in fill & copy utility pipelines
        NSError* uerr = nil;
        MTLCompileOptions* uopts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> ulib = [mtl newLibraryWithSource:[NSString stringWithUTF8String:kBuiltinUtilMsl]
                                                options:uopts
                                                  error:&uerr];
        if (!ulib) {
            set_err(err_out, err_cap, uerr ? [[uerr localizedDescription] UTF8String] : "builtin util shader failed");
            delete dev;
            return nullptr;
        }
        id<MTLFunction> f_fill = [ulib newFunctionWithName:@"lunatic_fill_u32"];
        id<MTLFunction> f_copy = [ulib newFunctionWithName:@"lunatic_copy_bytes"];
        MTLComputePipelineDescriptor* fdesc = [[MTLComputePipelineDescriptor alloc] init];
        fdesc.computeFunction = f_fill;
        fdesc.supportIndirectCommandBuffers = YES;
        dev->fill_pso = [mtl newComputePipelineStateWithDescriptor:fdesc options:MTLPipelineOptionNone reflection:nil error:&uerr];
        MTLComputePipelineDescriptor* cdesc = [[MTLComputePipelineDescriptor alloc] init];
        cdesc.computeFunction = f_copy;
        cdesc.supportIndirectCommandBuffers = YES;
        dev->copy_pso = [mtl newComputePipelineStateWithDescriptor:cdesc options:MTLPipelineOptionNone reflection:nil error:&uerr];
        if (!dev->fill_pso || !dev->copy_pso) {
            set_err(err_out, err_cap, "failed to create builtin fill/copy pipeline");
            delete dev;
            return nullptr;
        }
        register_residency_alloc(dev, (id<MTLAllocation>)dev->fill_pso);
        register_residency_alloc(dev, (id<MTLAllocation>)dev->copy_pso);

        // Check Metal 4 availability (macOS 26.0+) unless disabled via LUNATIC_METAL4=0
        dev->use_metal4 = false;
        dev->dyn_push_buf = nil;
        dev->dyn_push_cap = 0;
        dev->event_seq = 0;
        dev->inflight_target = 0;
        dev->inflight_t0 = 0.0;
        dev->inflight_cb3 = nil;
        dev->pending_io_event = nil;
        dev->pending_io_ticket = 0;
        const char* m4_env = std::getenv("LUNATIC_METAL4");
        bool want_m4 = !residency_cap && !(m4_env && std::strcmp(m4_env, "0") == 0);
#if LUNATIC_HAS_MTL4_SDK
        if (want_m4) {
            if (macos_at_least(26)) {
                if ([mtl respondsToSelector:@selector(newMTL4CommandQueue)]) {
                    id<MTL4CommandQueue> q4 = [mtl newMTL4CommandQueue];
                    id<MTL4CommandAllocator> a4 = [mtl newCommandAllocator];
                    id<MTL4CommandBuffer> cb4 = [mtl newCommandBuffer];
                    MTL4ArgumentTableDescriptor* atd = [[MTL4ArgumentTableDescriptor alloc] init];
                    atd.maxBufferBindCount = 31;
                    atd.initializeBindings = YES;
                    NSError* aerr = nil;
                    id<MTL4ArgumentTable> at4 = [mtl newArgumentTableWithDescriptor:atd error:&aerr];
                    if (q4 && a4 && cb4 && at4) {
                        if (dev->residency_set) {
                            [q4 addResidencySet:dev->residency_set];
                        }
                        dev->mtl4_queue = q4;
                        dev->mtl4_alloc = a4;
                        dev->mtl4_cmdbuf = cb4;
                        dev->mtl4_arg_table = at4;
                        dev->shared_event = [mtl newSharedEvent];
                        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
                            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
                        dev->event_dq = dispatch_queue_create("lunatic.metal4.event", attr);
                        dev->event_listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dev->event_dq];
                        ensure_dyn_push_locked(dev, 2ull << 20);
                        dev->use_metal4 = true;
                        dev->info.has_metal4 = 1u;
                    }
                }
            }
        }
#else
        (void)want_m4;
#endif
        flush_residency_locked(dev);
        return dev;
    }
}

extern "C" void lmtl_device_destroy(LmtlDevice* dev) {
    if (!dev) return;
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        {
            std::lock_guard<std::mutex> lk(dev->mu);
            drain_inflight_locked(dev, nullptr, nullptr, 0);
        }
        if (macos_at_least(15)) {
            if (dev->residency_set && dev->residency_requested) {
                [dev->residency_set endResidency];
            }
        }
        delete dev;
    }
}

extern "C" void lmtl_device_get_info(LmtlDevice* dev, LmtlDeviceInfo* out_info) {
    if (dev && out_info) {
        *out_info = dev->info;
    }
}

extern "C" LmtlBuf* lmtl_buf_alloc(LmtlDevice* dev, uint64_t size, char* err_out, size_t err_cap) {
    @autoreleasepool {
        uint64_t alloc_sz = size > 0 ? size : 16ull;
        // Align up to 16 bytes for vector loads
        alloc_sz = (alloc_sz + 15ull) & ~15ull;
        id<MTLBuffer> mb = [dev->device newBufferWithLength:(NSUInteger)alloc_sz
                                                    options:MTLResourceStorageModeShared];
        if (!mb) {
            set_err(err_out, err_cap, "MTLDevice newBufferWithLength returned nil (out of wired GPU memory)");
            return nullptr;
        }
        // Metal's MTLDevice sub-allocator recycles small freed heap slabs without zeroing them;
        // zero small control/table/frame buffers (<= 1 MiB) once at alloc time so recycled slabs
        // never leak stale flags or NaN bits into unwritten tail words.
        if (alloc_sz <= (1ull << 20) && mb.contents) {
            std::memset(mb.contents, 0, (size_t)alloc_sz);
        }
        {
            std::lock_guard<std::mutex> lk(dev->mu);
            register_residency(dev, mb);
            dev->pinned_residency_bytes += alloc_sz;
        }
        auto* b = new LmtlBuf();
        b->buf = mb;
        b->offset = 0;
        b->size = alloc_sz;
        b->host_ptr = (uint8_t*)mb.contents;
        b->gpu_addr = mb.gpuAddress;
        b->owns_residency = true;
        b->is_evictable_import = false;
        b->in_residency = true;
        b->hotness = 0;
        b->root_import = nullptr;
        return b;
    }
}

extern "C" LmtlBuf* lmtl_buf_import(LmtlDevice* dev, void* host_ptr, uint64_t size, char* err_out, size_t err_cap) {
    @autoreleasepool {
        if (!host_ptr || size == 0) {
            set_err(err_out, err_cap, "null or empty host pointer for zero-copy import");
            return nullptr;
        }
        uint64_t ps = dev->info.page_size;
        uintptr_t addr = (uintptr_t)host_ptr;
        if ((addr & (ps - 1)) != 0 || (size & (ps - 1)) != 0) {
            set_err(err_out, err_cap, "host pointer or size not page-aligned for newBufferWithBytesNoCopy");
            return nullptr;
        }
        id<MTLBuffer> mb = [dev->device newBufferWithBytesNoCopy:host_ptr
                                                          length:(NSUInteger)size
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (!mb) {
            set_err(err_out, err_cap, "newBufferWithBytesNoCopy rejected host mapping");
            return nullptr;
        }
        auto* b = new LmtlBuf();
        b->buf = mb;
        b->offset = 0;
        b->size = size;
        b->host_ptr = (uint8_t*)host_ptr;
        b->gpu_addr = mb.gpuAddress;
        b->owns_residency = true;
        b->is_evictable_import = true;
        b->in_residency = false;
        b->hotness = 16u;
        b->root_import = b;
        {
            std::lock_guard<std::mutex> lk(dev->mu);
            dev->import_bufs.push_back(b);
            rebalance_import_residency_locked(dev);
        }
        return b;
    }
}

extern "C" LmtlBuf* lmtl_buf_subview(LmtlBuf* parent, uint64_t offset, uint64_t size) {
    if (!parent || offset + size > parent->size) {
        return nullptr;
    }
    auto* b = new LmtlBuf();
    b->buf = parent->buf;
    b->offset = parent->offset + offset;
    b->size = size;
    b->host_ptr = parent->host_ptr + offset;
    b->gpu_addr = parent->gpu_addr + offset;
    b->owns_residency = false;
    b->is_evictable_import = false;
    b->in_residency = false;
    b->hotness = 0;
    b->root_import = parent->root_import;
    return b;
}

extern "C" void lmtl_buf_destroy(LmtlDevice* dev, LmtlBuf* buf) {
    if (!buf) return;
    @autoreleasepool {
        if (dev && buf->owns_residency && buf->buf) {
            std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
            std::lock_guard<std::mutex> lk(dev->mu);
            if (buf->is_evictable_import) {
                if (buf->in_residency) {
                    unregister_residency(dev, buf->buf);
                    dev->wired_import_bytes = (dev->wired_import_bytes >= buf->size)
                        ? (dev->wired_import_bytes - buf->size)
                        : 0ull;
                    buf->in_residency = false;
                }
                auto it = std::find(dev->import_bufs.begin(), dev->import_bufs.end(), buf);
                if (it != dev->import_bufs.end()) {
                    dev->import_bufs.erase(it);
                }
            } else {
                unregister_residency(dev, buf->buf);
                dev->pinned_residency_bytes = (dev->pinned_residency_bytes >= buf->size)
                    ? (dev->pinned_residency_bytes - buf->size)
                    : 0ull;
            }
        }
        buf->buf = nil;
        delete buf;
    }
}

extern "C" uint64_t lmtl_nonresident_import_bytes(LmtlDevice* dev) {
    std::lock_guard<std::mutex> lk(dev->mu);
    rebalance_import_residency_locked(dev);
    uint64_t missing = 0;
    for (auto* b : dev->import_bufs) {
        if (!b->in_residency) missing += b->size;
    }
    return missing;
}

extern "C" void lmtl_buf_note_hotness(
    LmtlDevice* dev,
    LmtlBuf* const* bufs,
    const uint32_t* deltas,
    uint32_t count,
    uint32_t decay_shift
) {
    if (!dev) return;
    std::lock_guard<std::mutex> lk(dev->mu);
    if (dev->import_bufs.empty()) return;
    if (decay_shift > 0 && decay_shift < 32) {
        for (LmtlBuf* b : dev->import_bufs) {
            b->hotness >>= decay_shift;
        }
    }
    for (uint32_t i = 0; i < count; ++i) {
        LmtlBuf* b = bufs[i];
        if (!b) continue;
        LmtlBuf* root = b->root_import;
        if (root && root->is_evictable_import) {
            uint32_t d = deltas ? deltas[i] : 1u;
            if (!root->in_residency) d = (d <= 0x7FFFu) ? (d * 2u) : 0xFFFFu;
            uint64_t nh = (uint64_t)root->hotness + (uint64_t)d;
            root->hotness = (nh > 0xFFFFu) ? 0xFFFFu : (uint32_t)nh;
        }
    }
    rebalance_import_residency_locked(dev);
}

extern "C" void* lmtl_buf_host_ptr(LmtlBuf* buf) {
    return buf ? buf->host_ptr : nullptr;
}

extern "C" uint64_t lmtl_buf_gpu_addr(LmtlBuf* buf) {
    return buf ? buf->gpu_addr : 0;
}

extern "C" uint64_t lmtl_buf_size(LmtlBuf* buf) {
    return buf ? buf->size : 0;
}

extern "C" LmtlPipeline* lmtl_pipeline_create(
    LmtlDevice* dev,
    const char* msl_src,
    size_t msl_len,
    const char* entry_name,
    const uint32_t* spec_ids,
    const uint32_t* spec_vals,
    uint32_t n_specs,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        const char* eff_entry = entry_name ? entry_name : "main0";
        const char* mm_env = std::getenv("LUNATIC_MTL_MATH");
        uint8_t math_tag = 0;
        if (mm_env && std::strcmp(mm_env, "safe") == 0) { math_tag = 1; }
        else if (mm_env && std::strcmp(mm_env, "relaxed") == 0) { math_tag = 2; }
        const char* icb_env = std::getenv("LUNATIC_ICB");
        bool want_icb = (icb_env && std::strcmp(icb_env, "1") == 0);

        // Build deterministic 128-bit content hash + specialization key so 40 identical transformer layers
        // share ONE `id<MTLComputePipelineState>` in `MTLResidencySet` & GPU instruction cache instead of 40x!
        uint64_t h1 = 14695981039346656037ull;
        uint64_t h2 = 0x9E3779B97F4A7C15ull ^ (uint64_t)msl_len;
        const uint8_t* sb = reinterpret_cast<const uint8_t*>(msl_src);
        size_t i_b = 0;
        for (; i_b + 8 <= msl_len; i_b += 8) {
            uint64_t w = 0;
            std::memcpy(&w, sb + i_b, 8);
            h1 = (h1 ^ w) * 1099511628211ull;
            h2 = ((h2 << 13) | (h2 >> 51)) ^ (w * 0xBF58476D1CE4E5B9ull);
        }
        for (; i_b < msl_len; ++i_b) {
            h1 = (h1 ^ sb[i_b]) * 1099511628211ull;
            h2 = (h2 ^ sb[i_b]) * 0x94D049BB133111EBull;
        }
        std::string pso_key;
        pso_key.reserve(48 + std::strlen(eff_entry) + (size_t)n_specs * 8);
        pso_key.append(reinterpret_cast<const char*>(&h1), sizeof(h1));
        pso_key.append(reinterpret_cast<const char*>(&h2), sizeof(h2));
        pso_key.append(reinterpret_cast<const char*>(&msl_len), sizeof(msl_len));
        uint8_t flags_hdr[4] = {
            math_tag,
            (uint8_t)(want_icb ? 1 : 0),
            (uint8_t)dev->info.apple_family,
            (uint8_t)dev->info.has_nax
        };
        pso_key.append(reinterpret_cast<const char*>(flags_hdr), sizeof(flags_hdr));
        pso_key.append(eff_entry);
        pso_key.push_back('\0');
        pso_key.append(reinterpret_cast<const char*>(&n_specs), sizeof(n_specs));
        if (n_specs > 0) {
            pso_key.append(reinterpret_cast<const char*>(spec_ids), (size_t)n_specs * sizeof(uint32_t));
            pso_key.append(reinterpret_cast<const char*>(spec_vals), (size_t)n_specs * sizeof(uint32_t));
        }

        {
            std::lock_guard<std::mutex> lk(dev->mu);
            auto it = dev->pso_cache.find(pso_key);
            if (it != dev->pso_cache.end()) {
                auto* p = new LmtlPipeline();
                p->pso = it->second.pso;
                p->max_threads = it->second.max_threads;
                p->simd_width = it->second.simd_width;
                p->icb_supported = it->second.icb_supported;
                return p;
            }
        }

        NSString* src = [[NSString alloc] initWithBytes:msl_src
                                                 length:msl_len
                                               encoding:NSUTF8StringEncoding];
        if (!src) {
            set_err(err_out, err_cap, "invalid UTF-8 MSL shader source");
            return nullptr;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
#if LUNATIC_HAS_MTL4_SDK
        if (macos_at_least(26)) {
            opts.languageVersion = MTLLanguageVersion4_0;
        } else if (macos_at_least(14)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
#else
        if (macos_at_least(14)) {
            opts.languageVersion = MTLLanguageVersion3_1;
        }
#endif

        NSMutableDictionary<NSString*, NSObject*>* macros = [NSMutableDictionary dictionaryWithCapacity:n_specs * 2 + 2];
        macros[@"LUNATIC_APPLE_FAMILY"] = @(dev->info.apple_family);
        macros[@"LUNATIC_HAS_NAX"] = @(dev->info.has_nax);

        MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
        for (uint32_t i = 0; i < n_specs; ++i) {
            uint32_t cid = spec_ids[i];
            uint32_t val = spec_vals[i];
            NSString* val_str = [NSString stringWithFormat:@"%uu", val];
            macros[[NSString stringWithFormat:@"SPEC_%u", cid]] = val_str;
            macros[[NSString stringWithFormat:@"SPIRV_CROSS_CONSTANT_ID_%u", cid]] = val_str;
            [fcv setConstantValue:&val type:MTLDataTypeUInt atIndex:cid];
        }
        opts.preprocessorMacros = macros;
        if (math_tag == 1) { opts.mathMode = MTLMathModeSafe; }
        else if (math_tag == 2) { opts.mathMode = MTLMathModeRelaxed; }

        NSError* err = nil;
        id<MTLLibrary> lib = [dev->device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            set_err(err_out, err_cap, err ? [[err localizedDescription] UTF8String] : "MSL compile failed");
            return nullptr;
        }
        NSString* fn_name = [NSString stringWithUTF8String:eff_entry];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name constantValues:fcv error:&err];
        if (!fn) {
            set_err(err_out, err_cap, err ? [[err localizedDescription] UTF8String] : "MSL entry function not found");
            return nullptr;
        }
        id<MTLComputePipelineState> pso = nil;
        bool icb_ok = false;
        if (want_icb) {
            MTLComputePipelineDescriptor* pdesc = [[MTLComputePipelineDescriptor alloc] init];
            pdesc.computeFunction = fn;
            pdesc.supportIndirectCommandBuffers = YES;
            pso = [dev->device newComputePipelineStateWithDescriptor:pdesc
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&err];
            icb_ok = (pso != nil && pso.supportIndirectCommandBuffers);
        }
        if (!pso) {
            err = nil;
            pso = [dev->device newComputePipelineStateWithFunction:fn error:&err];
            icb_ok = false;
        }
        if (!pso) {
            set_err(err_out, err_cap, err ? [[err localizedDescription] UTF8String] : "newComputePipelineState failed");
            return nullptr;
        }
        CachedPso entry;
        entry.pso = pso;
        entry.max_threads = (uint32_t)pso.maxTotalThreadsPerThreadgroup;
        entry.simd_width = (uint32_t)pso.threadExecutionWidth;
        entry.icb_supported = icb_ok;
        {
            std::lock_guard<std::mutex> lk(dev->mu);
            auto [it, inserted] = dev->pso_cache.emplace(std::move(pso_key), entry);
            if (inserted) {
                register_residency_alloc(dev, (id<MTLAllocation>)pso);
            } else {
                entry = it->second;
            }
        }
        auto* p = new LmtlPipeline();
        p->pso = entry.pso;
        p->max_threads = entry.max_threads;
        p->simd_width = entry.simd_width;
        p->icb_supported = entry.icb_supported;
        return p;
    }
}

extern "C" void lmtl_pipeline_destroy(LmtlPipeline* pipe) {
    if (!pipe) return;
    @autoreleasepool {
        pipe->pso = nil;
        delete pipe;
    }
}

extern "C" uint32_t lmtl_pipeline_max_threads(LmtlPipeline* pipe) {
    return pipe ? pipe->max_threads : 0;
}

extern "C" uint32_t lmtl_pipeline_simd_width(LmtlPipeline* pipe) {
    return pipe ? pipe->simd_width : 32;
}

static void build_recorded_steps(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    uint32_t iters,
    std::vector<RecordedStep>& steps,
    std::vector<BufRef>& refs,
    std::vector<uint8_t>& push_bytes
) {
    steps.clear();
    refs.clear();
    push_bytes.clear();
    steps.reserve(n_ops * iters);
    refs.reserve(n_ops * 8);

    // Note: pushes are deduplicated across `iters`! Only 1 copy of push constants needed!
    std::vector<uint32_t> op_push_offs(n_ops, 0);
    std::vector<uint32_t> op_buf_first(n_ops, 0);
    for (size_t i = 0; i < n_ops; ++i) {
        const LmtlOp& op = ops[i];
        if (op.kind == LMTL_OP_DISPATCH || op.kind == LMTL_OP_DISPATCH_INDIRECT) {
            op_buf_first[i] = (uint32_t)refs.size();
            for (uint32_t b = 0; b < op.n_bufs; ++b) {
                LmtlBuf* lb = op.bufs[b];
                if (lb && lb->buf) {
                    refs.push_back(BufRef{lb->buf, lb->offset, lb->gpu_addr});
                } else {
                    refs.push_back(BufRef{dev->dummy_buf, 0, dev->dummy_gpu_addr});
                }
            }
            if (op.push_len > 0 && op.push_ptr) {
                uint32_t aligned = (uint32_t)((push_bytes.size() + 15ull) & ~15ull);
                push_bytes.resize(aligned + ((op.push_len + 15u) & ~15u), 0);
                std::memcpy(push_bytes.data() + aligned, op.push_ptr, op.push_len);
                op_push_offs[i] = aligned;
            }
        } else if (op.kind == LMTL_OP_FILL) {
            uint32_t aligned = (uint32_t)((push_bytes.size() + 15ull) & ~15ull);
            push_bytes.resize(aligned + 16, 0);
            uint32_t pc[2] = {(uint32_t)(op.size / 4ull), op.fill_val};
            std::memcpy(push_bytes.data() + aligned, pc, 8);
            op_push_offs[i] = aligned;
        } else if (op.kind == LMTL_OP_COPY) {
            uint32_t aligned = (uint32_t)((push_bytes.size() + 15ull) & ~15ull);
            push_bytes.resize(aligned + 16, 0);
            uint32_t pc[2] = {(uint32_t)(op.size / 4ull), (uint32_t)(op.size & 3ull)};
            std::memcpy(push_bytes.data() + aligned, pc, 8);
            op_push_offs[i] = aligned;
        }
    }

    for (uint32_t it = 0; it < iters; ++it) {
        for (size_t i = 0; i < n_ops; ++i) {
            const LmtlOp& op = ops[i];
            RecordedStep st{};
            st.kind = (uint8_t)op.kind;
            st.barrier_before = (it == 0 && i == 0) ? 0 : (uint8_t)(op.barrier_before ? 1 : 0);
            if (op.kind == LMTL_OP_DISPATCH || op.kind == LMTL_OP_DISPATCH_INDIRECT) {
                st.pso = op.pipe->pso;
                st.icb_ok = (op.kind == LMTL_OP_DISPATCH) && op.pipe->icb_supported;
                st.n_bufs = (uint8_t)(op.n_bufs <= 30 ? op.n_bufs : 30);
                st.push_slot = (uint8_t)op.push_slot;
                st.push_off = op_push_offs[i];
                st.push_len = op.push_len;
                st.gx = op.gx ? op.gx : 1;
                st.gy = op.gy ? op.gy : 1;
                st.gz = op.gz ? op.gz : 1;
                uint32_t lx = op.lx ? op.lx : 1;
                if (lx > op.pipe->max_threads) {
                    lx = op.pipe->max_threads;
                }
                st.lx = lx;
                st.buf_first = op_buf_first[i];
                if (op.kind == LMTL_OP_DISPATCH_INDIRECT) {
                    st.src_buf = (op.src && op.src->buf) ? op.src->buf : dev->dummy_buf;
                    st.src_off = ((op.src && op.src->buf) ? op.src->offset : 0ull) + op.src_off;
                }
            } else if (op.kind == LMTL_OP_COPY) {
                st.icb_ok = dev->copy_pso.supportIndirectCommandBuffers;
                st.src_buf = op.src->buf;
                st.src_off = op.src->offset + op.src_off;
                st.dst_buf = op.dst->buf;
                st.dst_off = op.dst->offset + op.dst_off;
                st.size = op.size;
                st.push_off = op_push_offs[i];
            } else if (op.kind == LMTL_OP_FILL) {
                st.icb_ok = dev->fill_pso.supportIndirectCommandBuffers;
                st.dst_buf = op.dst->buf;
                st.dst_off = op.dst->offset + op.dst_off;
                st.size = op.size;
                st.fill_val = op.fill_val;
                st.push_off = op_push_offs[i];
            }
            steps.push_back(st);
        }
    }
}

struct StepSpan {
    const std::vector<RecordedStep>* steps;
    const std::vector<BufRef>* refs;
    const uint8_t* push_host;
    uint64_t push_gpu_base;
    bool barrier_before_span;
};

static int execute_step_spans_locked(
    LmtlDevice* dev,
    const StepSpan* spans,
    size_t n_spans,
    double* out_total_secs,
    char* err_out,
    size_t err_cap,
    id<MTLCommandBuffer> __strong *pending = nullptr,
    uint64_t* out_async_ticket = nullptr
) {
    if (drain_inflight_locked(dev, nullptr, err_out, err_cap) != 0) {
        return -1;
    }
    bool any_steps = false;
    for (size_t s = 0; s < n_spans; ++s) {
        if (spans[s].steps && !spans[s].steps->empty()) { any_steps = true; break; }
    }
    if (!any_steps) {
        if (out_total_secs) *out_total_secs = 0.0;
        if (out_async_ticket) *out_async_ticket = 0;
        return 0;
    }
    flush_residency_locked(dev);

#if LUNATIC_HAS_MTL4_SDK
    if (dev->use_metal4) {
        if (macos_at_least(26)) {
            id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)dev->mtl4_queue;
            id<MTL4CommandAllocator> a4 = (id<MTL4CommandAllocator>)dev->mtl4_alloc;
            id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)dev->mtl4_cmdbuf;
            id<MTL4ArgumentTable> at4 = (id<MTL4ArgumentTable>)dev->mtl4_arg_table;

            [a4 reset];
            [cb4 beginCommandBufferWithAllocator:a4];
            // Note: `dev->residency_set` is already attached to `q4` via `[q4 addResidencySet:]`;
            // omitting redundant per-CB `[cb4 useResidencySet:]` avoids macOS 26 driver validation overhead.
            id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
            if (!enc) {
                set_err(err_out, err_cap, "MTL4CommandBuffer computeCommandEncoder returned nil");
                return -1;
            }
            [enc setArgumentTable:at4];
            // Ensure GPU caches across all shader cores / UltraFusion dies invalidate stale
            // lines and observe prior queue submissions + CPU writes to StorageModeShared buffers
            // (e.g. reset_state zeroing, prefill frame/embeddings, dynamic push constants).
            [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                            beforeStages:(MTLStageDispatch | MTLStageBlit)
                       visibilityOptions:MTL4VisibilityOptionDevice];

            // Single-die Apple Silicon GPUs (M1..M5, Pro, Max) share one unified GPU L2 / SLC across
            // all shader cores, so intra-encoder Dispatch->Dispatch barriers only need execution
            // ordering (`MTL4VisibilityOptionNone`), keeping multi-megabyte prefill scratch tensors hot
            // in L2/SLC (~1.88x faster 32K..128K prefill on M3 Max). Dual-die UltraFusion GPUs
            // (`*Ultra*` / `hw.packages > 1`) have two independent per-die GPU L2 caches and default to
            // `MTL4VisibilityOptionDevice`. `LUNATIC_MTL4_VIS_DEVICE=1` / `LUNATIC_MTL4_VIS_NONE=1` override.
            static int vis_mode = -1; // -1=uninit, 0=auto, 1=force_none, 2=force_device
            if (vis_mode < 0) {
                const char* vd = std::getenv("LUNATIC_MTL4_VIS_DEVICE");
                const char* vn = std::getenv("LUNATIC_MTL4_VIS_NONE");
                if (vd && std::strcmp(vd, "1") == 0) vis_mode = 2;
                else if (vn && std::strcmp(vn, "1") == 0) vis_mode = 1;
                else vis_mode = 0;
            }
            const bool use_dev_vis = (vis_mode == 2) || (vis_mode == 0 && dev->need_device_vis_on_compute);
            const MTL4VisibilityOptions compute_vis = use_dev_vis
                ? MTL4VisibilityOptionDevice
                : MTL4VisibilityOptionNone;

            id<MTLComputePipelineState> cur_pso = nil;
            uint64_t cur_addr[31];
            std::memset(cur_addr, 0, sizeof(cur_addr));
            MTLStages prev_stage = (MTLStages)0;
            size_t emitted = 0;

            for (size_t sp = 0; sp < n_spans; ++sp) {
                if (!spans[sp].steps || spans[sp].steps->empty()) continue;
                const auto& steps = *spans[sp].steps;
                const auto& refs  = *spans[sp].refs;
                const uint64_t push_gpu_base = spans[sp].push_gpu_base;
                const bool span_bar = spans[sp].barrier_before_span;

                for (size_t idx = 0; idx < steps.size(); ++idx, ++emitted) {
                    const RecordedStep& st = steps[idx];
                    bool is_uniform_fill = false;
                    uint8_t fill_byte = (uint8_t)(st.fill_val & 0xFFu);
                    if (st.kind == LMTL_OP_FILL && ((uint32_t)fill_byte * 0x01010101u == st.fill_val)) {
                        is_uniform_fill = true;
                    }
                    bool is_blit = (st.kind == LMTL_OP_COPY) || (st.kind == LMTL_OP_FILL && is_uniform_fill);
                    MTLStages this_stage = is_blit ? MTLStageBlit : MTLStageDispatch;
                    bool want_bar = st.barrier_before || (idx == 0 && span_bar);

                    if (emitted > 0 && (want_bar || is_blit || prev_stage == MTLStageBlit)) {
                        MTL4VisibilityOptions vis = (is_blit || prev_stage == MTLStageBlit)
                            ? MTL4VisibilityOptionDevice
                            : compute_vis;
                        [enc barrierAfterEncoderStages:prev_stage
                                   beforeEncoderStages:this_stage
                                     visibilityOptions:vis];
                    }
                    prev_stage = this_stage;

                    if (st.kind == LMTL_OP_DISPATCH || st.kind == LMTL_OP_DISPATCH_INDIRECT) {
                        if (st.pso != cur_pso) {
                            [enc setComputePipelineState:st.pso];
                            cur_pso = st.pso;
                        }
                        const BufRef* br = refs.data() + st.buf_first;
                        for (uint32_t b = 0; b < st.n_bufs; ++b) {
                            uint64_t ga = br[b].gpu_addr;
                            if (cur_addr[b] != ga) {
                                [at4 setAddress:ga atIndex:b];
                                cur_addr[b] = ga;
                            }
                        }
                        if (st.push_slot < 31 && st.push_len > 0) {
                            uint64_t pa = push_gpu_base + st.push_off;
                            if (cur_addr[st.push_slot] != pa) {
                                [at4 setAddress:pa atIndex:st.push_slot];
                                cur_addr[st.push_slot] = pa;
                            }
                        }
                        if (st.kind == LMTL_OP_DISPATCH_INDIRECT) {
                            uint64_t ind_addr = st.src_buf.gpuAddress + st.src_off;
                            [enc dispatchThreadgroupsWithIndirectBuffer:ind_addr
                                                  threadsPerThreadgroup:MTLSizeMake(st.lx, 1, 1)];
                        } else {
                            [enc dispatchThreadgroups:MTLSizeMake(st.gx, st.gy, st.gz)
                                threadsPerThreadgroup:MTLSizeMake(st.lx, 1, 1)];
                        }
                    } else if (st.kind == LMTL_OP_COPY) {
                        if (st.size > 0) {
                            [enc copyFromBuffer:st.src_buf
                                   sourceOffset:(NSUInteger)st.src_off
                                       toBuffer:st.dst_buf
                              destinationOffset:(NSUInteger)st.dst_off
                                           size:(NSUInteger)st.size];
                            cur_pso = nil;
                            std::memset(cur_addr, 0, sizeof(cur_addr));
                        }
                    } else if (st.kind == LMTL_OP_FILL) {
                        if (st.size > 0) {
                            if (is_uniform_fill) {
                                [enc fillBuffer:st.dst_buf
                                          range:NSMakeRange((NSUInteger)st.dst_off, (NSUInteger)st.size)
                                          value:fill_byte];
                                cur_pso = nil;
                                std::memset(cur_addr, 0, sizeof(cur_addr));
                            } else {
                                if (dev->fill_pso != cur_pso) {
                                    [enc setComputePipelineState:dev->fill_pso];
                                    cur_pso = dev->fill_pso;
                                }
                                uint64_t da = st.dst_buf.gpuAddress + st.dst_off;
                                uint64_t pa = push_gpu_base + st.push_off;
                                if (cur_addr[0] != da) { [at4 setAddress:da atIndex:0]; cur_addr[0] = da; }
                                if (cur_addr[30] != pa) { [at4 setAddress:pa atIndex:30]; cur_addr[30] = pa; }
                                uint32_t words = (uint32_t)(st.size / 4ull);
                                uint32_t gx = (words + 255u) / 256u;
                                if (gx > 0) {
                                    [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
                                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                            }
                        }
                    }
                }
            }

            [enc endEncoding];
            [cb4 endCommandBuffer];

            std::atomic_thread_fence(std::memory_order_seq_cst);
            uint64_t target = ++dev->event_seq;
            id<MTL4CommandBuffer> cbs[1] = { cb4 };
            double t0 = now_secs();
            if (dev->pending_io_event && dev->pending_io_ticket > 0) {
                [q4 waitForEvent:dev->pending_io_event value:dev->pending_io_ticket];
                dev->pending_io_ticket = 0;
            }
            [q4 commit:cbs count:1];
            [q4 signalEvent:dev->shared_event value:target];
            if (out_async_ticket) {
                dev->inflight_target = target;
                dev->inflight_t0 = t0;
                *out_async_ticket = target;
                return 0;
            }
            wait_shared_event(dev, target);
            double t1 = now_secs();
            if (out_total_secs) *out_total_secs = (t1 - t0);
            return 0;
        }
    }
#endif

    // Metal 3 Concurrent Compute Encoder path (single compute pass, zero blit encoder splits!)
    id<MTLCommandBuffer> cb = [dev->queue3 commandBufferWithUnretainedReferences];
    if (macos_at_least(15)) {
        if (dev->residency_set) {
            [cb useResidencySet:dev->residency_set];
        }
    }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    id<MTLComputePipelineState> cur_pso = nil;
    id<MTLBuffer> cur_buf[31];
    uint64_t cur_off[31];
    for (int i = 0; i < 31; ++i) { cur_buf[i] = nil; cur_off[i] = ~0ull; }
    size_t emitted = 0;

    for (size_t sp = 0; sp < n_spans; ++sp) {
        if (!spans[sp].steps || spans[sp].steps->empty()) continue;
        const auto& steps = *spans[sp].steps;
        const auto& refs  = *spans[sp].refs;
        const uint8_t* push_host = spans[sp].push_host;
        const bool span_bar = spans[sp].barrier_before_span;

        for (size_t idx = 0; idx < steps.size(); ++idx, ++emitted) {
            const RecordedStep& st = steps[idx];
            if (emitted > 0 && (st.barrier_before || (idx == 0 && span_bar))) {
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (st.kind == LMTL_OP_DISPATCH || st.kind == LMTL_OP_DISPATCH_INDIRECT) {
                if (st.pso != cur_pso) {
                    [enc setComputePipelineState:st.pso];
                    cur_pso = st.pso;
                }
                const BufRef* br = refs.data() + st.buf_first;
                for (uint32_t b = 0; b < st.n_bufs; ++b) {
                    if (cur_buf[b] != br[b].buf) {
                        [enc setBuffer:br[b].buf offset:(NSUInteger)br[b].offset atIndex:b];
                        cur_buf[b] = br[b].buf;
                        cur_off[b] = br[b].offset;
                    } else if (cur_off[b] != br[b].offset) {
                        [enc setBufferOffset:(NSUInteger)br[b].offset atIndex:b];
                        cur_off[b] = br[b].offset;
                    }
                }
                if (st.push_slot < 31 && st.push_len > 0) {
                    [enc setBytes:(push_host + st.push_off) length:st.push_len atIndex:st.push_slot];
                    cur_buf[st.push_slot] = nil;
                    cur_off[st.push_slot] = ~0ull;
                }
                if (st.kind == LMTL_OP_DISPATCH_INDIRECT) {
                    [enc dispatchThreadgroupsWithIndirectBuffer:st.src_buf
                                           indirectBufferOffset:(NSUInteger)st.src_off
                                          threadsPerThreadgroup:MTLSizeMake(st.lx, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake(st.gx, st.gy, st.gz)
                        threadsPerThreadgroup:MTLSizeMake(st.lx, 1, 1)];
                }
            } else if (st.kind == LMTL_OP_COPY) {
                if (st.size > 0) {
                    if (emitted > 0 && !(st.barrier_before || (idx == 0 && span_bar))) {
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    if (dev->copy_pso != cur_pso) {
                        [enc setComputePipelineState:dev->copy_pso];
                        cur_pso = dev->copy_pso;
                    }
                    [enc setBuffer:st.src_buf offset:(NSUInteger)st.src_off atIndex:0];
                    [enc setBuffer:st.dst_buf offset:(NSUInteger)st.dst_off atIndex:1];
                    [enc setBytes:(push_host + st.push_off) length:8 atIndex:30];
                    cur_buf[0] = nil; cur_buf[1] = nil; cur_buf[30] = nil;
                    uint32_t total_threads = (uint32_t)((st.size + 3ull) / 4ull);
                    uint32_t gx = (total_threads + 255u) / 256u;
                    [enc dispatchThreadgroups:MTLSizeMake(gx ? gx : 1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            } else if (st.kind == LMTL_OP_FILL) {
                if (st.size > 0) {
                    if (dev->fill_pso != cur_pso) {
                        [enc setComputePipelineState:dev->fill_pso];
                        cur_pso = dev->fill_pso;
                    }
                    uint32_t pc[2] = {(uint32_t)(st.size / 4ull), st.fill_val};
                    [enc setBuffer:st.dst_buf offset:(NSUInteger)st.dst_off atIndex:0];
                    [enc setBytes:pc length:8 atIndex:30];
                    cur_buf[0] = nil; cur_buf[30] = nil;
                    uint32_t gx = (pc[0] + 255u) / 256u;
                    if (gx > 0) {
                        [enc dispatchThreadgroups:MTLSizeMake(gx, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }
        }
    }
    [enc endEncoding];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    double t0 = now_secs();
    [cb commit];
    if (pending) {
        id<MTLCommandBuffer> prev = *pending;
        *pending = cb;
        if (!prev) return 0;
        cb = prev;
    }
    if (out_async_ticket) {
        uint64_t tk = ++dev->event_seq;
        dev->inflight_cb3 = cb;
        dev->inflight_target = tk;
        dev->inflight_t0 = t0;
        *out_async_ticket = tk;
        return 0;
    }
    [cb waitUntilCompleted];
    std::atomic_thread_fence(std::memory_order_seq_cst);
    double t1 = now_secs();
    if (cb.status == MTLCommandBufferStatusError) {
        set_err(err_out, err_cap, cb.error ? [[cb.error localizedDescription] UTF8String] : "MTLCommandBuffer execution error");
        return -1;
    }
    if (out_total_secs) {
        double gpu_dt = cb.GPUEndTime - cb.GPUStartTime;
        *out_total_secs = (gpu_dt > 0.0) ? gpu_dt : (t1 - t0);
    }
    return 0;
}

static int execute_steps_locked(
    LmtlDevice* dev,
    const std::vector<RecordedStep>& steps,
    const std::vector<BufRef>& refs,
    const uint8_t* push_host,
    uint64_t push_gpu_base,
    double* out_total_secs,
    char* err_out,
    size_t err_cap,
    id<MTLCommandBuffer> __strong *pending = nullptr,
    uint64_t* out_async_ticket = nullptr
) {
    StepSpan sp{&steps, &refs, push_host, push_gpu_base, false};
    return execute_step_spans_locked(dev, &sp, 1, out_total_secs, err_out, err_cap, pending, out_async_ticket);
}

extern "C" int lmtl_run_ops(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    uint32_t iters,
    double* out_mean_secs,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        if (iters == 0 || n_ops == 0) {
            if (out_mean_secs) *out_mean_secs = 0.0;
            return 0;
        }
        std::vector<RecordedStep> steps;
        std::vector<BufRef> refs;
        std::vector<uint8_t> push_bytes;
        build_recorded_steps(dev, ops, n_ops, iters, steps, refs, push_bytes);

        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        if (drain_inflight_locked(dev, nullptr, err_out, err_cap) != 0) {
            return -1;
        }
        uint64_t push_gpu_base = 0;
        if (dev->use_metal4 && !push_bytes.empty()) {
            ensure_dyn_push_locked(dev, push_bytes.size());
            std::memcpy(dev->dyn_push_buf.contents, push_bytes.data(), push_bytes.size());
            push_gpu_base = dev->dyn_push_buf.gpuAddress;
        }
        double total = 0.0;
        int rc = execute_steps_locked(dev, steps, refs, push_bytes.data(), push_gpu_base, &total, err_out, err_cap);
        if (rc == 0 && out_mean_secs) {
            *out_mean_secs = total / (double)iters;
        }
        return rc;
    }
}

extern "C" int lmtl_run_ops_async(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        if (n_ops == 0) {
            if (out_ticket) *out_ticket = 0;
            return 0;
        }
        std::vector<RecordedStep> steps;
        std::vector<BufRef> refs;
        std::vector<uint8_t> push_bytes;
        build_recorded_steps(dev, ops, n_ops, 1, steps, refs, push_bytes);

        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        if (drain_inflight_locked(dev, nullptr, err_out, err_cap) != 0) {
            return -1;
        }
        uint64_t push_gpu_base = 0;
        if (dev->use_metal4 && !push_bytes.empty()) {
            ensure_dyn_push_locked(dev, push_bytes.size());
            std::memcpy(dev->dyn_push_buf.contents, push_bytes.data(), push_bytes.size());
            push_gpu_base = dev->dyn_push_buf.gpuAddress;
        }
        return execute_steps_locked(dev, steps, refs, push_bytes.data(), push_gpu_base, nullptr, err_out, err_cap, nullptr, out_ticket);
    }
}

extern "C" LmtlRecorded* lmtl_record_ops(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        auto* rec = new LmtlRecorded();
        rec->push_mtl_buf = nil;
        rec->push_gpu_base = 0;
        rec->icb = nil;
        rec->n_icb_cmds = 0;
        build_recorded_steps(dev, ops, n_ops, 1, rec->steps, rec->buf_refs, rec->push_bytes);
        if (rec->push_bytes.empty()) {
            rec->push_bytes.resize(16, 0);
        }
        id<MTLBuffer> pb = [dev->device newBufferWithBytes:rec->push_bytes.data()
                                                    length:rec->push_bytes.size()
                                                   options:MTLResourceStorageModeShared];
        if (!pb) {
            set_err(err_out, err_cap, "failed to allocate RecordedCmd push buffer");
            delete rec;
            return nullptr;
        }
        rec->push_mtl_buf = pb;
        rec->push_gpu_base = pb.gpuAddress;
        {
            std::lock_guard<std::mutex> lk(dev->mu);
            register_residency(dev, pb);
        }

        const char* icb_env = std::getenv("LUNATIC_ICB");
        bool want_icb = (icb_env && std::strcmp(icb_env, "1") == 0);
        bool all_icb_ok = want_icb && !rec->steps.empty();
        for (const auto& st : rec->steps) {
            if (!st.icb_ok) { all_icb_ok = false; break; }
            if (st.kind == LMTL_OP_FILL && (st.size & 3ull) != 0) { all_icb_ok = false; break; }
        }
        if (all_icb_ok) {
            uint32_t cmd_count = 0;
            for (const auto& st : rec->steps) {
                if (st.kind == LMTL_OP_DISPATCH || st.size > 0) ++cmd_count;
            }
            if (cmd_count > 0) {
                MTLIndirectCommandBufferDescriptor* idesc = [[MTLIndirectCommandBufferDescriptor alloc] init];
                idesc.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
                idesc.inheritPipelineState = NO;
                idesc.inheritBuffers = NO;
                idesc.maxKernelBufferBindCount = 31;
                id<MTLIndirectCommandBuffer> icb = [dev->device newIndirectCommandBufferWithDescriptor:idesc
                                                                                       maxCommandCount:cmd_count
                                                                                               options:MTLResourceStorageModeShared];
                if (icb) {
                    uint32_t ci = 0;
                    bool force_next_bar = false;
                    for (size_t idx = 0; idx < rec->steps.size(); ++idx) {
                        const RecordedStep& st = rec->steps[idx];
                        if (st.kind != LMTL_OP_DISPATCH && st.size == 0) {
                            if (st.barrier_before) force_next_bar = true;
                            continue;
                        }
                        id<MTLIndirectComputeCommand> icmd = [icb indirectComputeCommandAtIndex:ci];
                        bool need_bar = (ci > 0) && (st.barrier_before || force_next_bar || st.kind == LMTL_OP_COPY);
                        force_next_bar = (st.kind == LMTL_OP_COPY);
                        if (need_bar) [icmd setBarrier]; else [icmd clearBarrier];
                        if (st.kind == LMTL_OP_DISPATCH) {
                            [icmd setComputePipelineState:st.pso];
                            const BufRef* br = rec->buf_refs.data() + st.buf_first;
                            for (uint32_t b = 0; b < st.n_bufs; ++b) {
                                [icmd setKernelBuffer:br[b].buf offset:(NSUInteger)br[b].offset atIndex:b];
                            }
                            if (st.push_slot < 31 && st.push_len > 0) {
                                [icmd setKernelBuffer:rec->push_mtl_buf offset:(NSUInteger)st.push_off atIndex:st.push_slot];
                            }
                            [icmd concurrentDispatchThreadgroups:MTLSizeMake(st.gx, st.gy, st.gz)
                                           threadsPerThreadgroup:MTLSizeMake(st.lx, 1, 1)];
                        } else if (st.kind == LMTL_OP_COPY) {
                            [icmd setComputePipelineState:dev->copy_pso];
                            [icmd setKernelBuffer:st.src_buf offset:(NSUInteger)st.src_off atIndex:0];
                            [icmd setKernelBuffer:st.dst_buf offset:(NSUInteger)st.dst_off atIndex:1];
                            [icmd setKernelBuffer:rec->push_mtl_buf offset:(NSUInteger)st.push_off atIndex:30];
                            uint32_t total_threads = (uint32_t)((st.size + 3ull) / 4ull);
                            uint32_t gx = (total_threads + 255u) / 256u;
                            [icmd concurrentDispatchThreadgroups:MTLSizeMake(gx ? gx : 1, 1, 1)
                                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        } else if (st.kind == LMTL_OP_FILL) {
                            [icmd setComputePipelineState:dev->fill_pso];
                            [icmd setKernelBuffer:st.dst_buf offset:(NSUInteger)st.dst_off atIndex:0];
                            [icmd setKernelBuffer:rec->push_mtl_buf offset:(NSUInteger)st.push_off atIndex:30];
                            uint32_t words = (uint32_t)(st.size / 4ull);
                            uint32_t gx = (words + 255u) / 256u;
                            [icmd concurrentDispatchThreadgroups:MTLSizeMake(gx ? gx : 1, 1, 1)
                                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        ++ci;
                    }
                    {
                        std::lock_guard<std::mutex> lk(dev->mu);
                        register_residency_alloc(dev, (id<MTLAllocation>)icb);
                        flush_residency_locked(dev);
                        id<MTLCommandBuffer> opt_cb = [dev->queue3 commandBuffer];
                        if (macos_at_least(15)) {
                            if (dev->residency_set) [opt_cb useResidencySet:dev->residency_set];
                        }
                        id<MTLBlitCommandEncoder> blit = [opt_cb blitCommandEncoder];
                        [blit optimizeIndirectCommandBuffer:icb withRange:NSMakeRange(0, ci)];
                        [blit endEncoding];
                        [opt_cb commit];
                        [opt_cb waitUntilCompleted];
                    }
                    rec->icb = icb;
                    rec->n_icb_cmds = ci;
                }
            }
        }
        return rec;
    }
}

extern "C" int lmtl_submit_streaming(LmtlDevice* dev, LmtlRecorded* const* recs,
                                      size_t count, char* err_out, size_t err_cap) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        if (dev->use_metal4) {
            set_err(err_out, err_cap, "Metal 3 queue required");
            return -1;
        }
        id<MTLCommandBuffer> pending = nil;
        int rc = 0;
        for (size_t i = 0; i < count && !rc; ++i) {
            auto* rec = recs[i];
            rc = execute_steps_locked(dev, rec->steps, rec->buf_refs, rec->push_bytes.data(),
                                      0, nullptr, err_out, err_cap, &pending);
        }
        // Drain even on failure: commands reference the caller's live buffers.
        if (pending) {
            [pending waitUntilCompleted];
            if (!rc && pending.status == MTLCommandBufferStatusError) {
                set_err(err_out, err_cap, pending.error ? [[pending.error localizedDescription] UTF8String] : "streaming command buffer failed");
                rc = -1;
            }
        }
        return rc;
    }
}

static int submit_recorded_impl_locked(
    LmtlDevice* dev,
    LmtlRecorded* rec,
    double* out_secs,
    uint64_t* out_async_ticket,
    char* err_out,
    size_t err_cap
) {
    if (drain_inflight_locked(dev, nullptr, err_out, err_cap) != 0) {
        return -1;
    }
    if (rec->icb && rec->n_icb_cmds > 0) {
        flush_residency_locked(dev);
#if LUNATIC_HAS_MTL4_SDK
        if (dev->use_metal4) {
            if (macos_at_least(26)) {
                id<MTL4CommandQueue> q4 = (id<MTL4CommandQueue>)dev->mtl4_queue;
                id<MTL4CommandAllocator> a4 = (id<MTL4CommandAllocator>)dev->mtl4_alloc;
                id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)dev->mtl4_cmdbuf;
                [a4 reset];
                [cb4 beginCommandBufferWithAllocator:a4];
                id<MTL4ComputeCommandEncoder> enc = [cb4 computeCommandEncoder];
                [enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                                beforeStages:MTLStageDispatch
                           visibilityOptions:MTL4VisibilityOptionDevice];
                [enc executeCommandsInBuffer:rec->icb withRange:NSMakeRange(0, rec->n_icb_cmds)];
                [enc endEncoding];
                [cb4 endCommandBuffer];
                std::atomic_thread_fence(std::memory_order_seq_cst);
                uint64_t target = ++dev->event_seq;
                id<MTL4CommandBuffer> cbs[1] = { cb4 };
                double t0 = now_secs();
                if (dev->pending_io_event && dev->pending_io_ticket > 0) {
                    [q4 waitForEvent:dev->pending_io_event value:dev->pending_io_ticket];
                    dev->pending_io_ticket = 0;
                }
                [q4 commit:cbs count:1];
                [q4 signalEvent:dev->shared_event value:target];
                if (out_async_ticket) {
                    dev->inflight_target = target;
                    dev->inflight_t0 = t0;
                    *out_async_ticket = target;
                    return 0;
                }
                wait_shared_event(dev, target);
                double t1 = now_secs();
                if (out_secs) *out_secs = (t1 - t0);
                return 0;
            }
        }
#endif
        id<MTLCommandBuffer> cb = [dev->queue3 commandBufferWithUnretainedReferences];
        if (macos_at_least(15)) {
            if (dev->residency_set) [cb useResidencySet:dev->residency_set];
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        [enc executeCommandsInBuffer:rec->icb withRange:NSMakeRange(0, rec->n_icb_cmds)];
        [enc endEncoding];
        double t0 = now_secs();
        [cb commit];
        if (out_async_ticket) {
            uint64_t tk = ++dev->event_seq;
            dev->inflight_cb3 = cb;
            dev->inflight_target = tk;
            dev->inflight_t0 = t0;
            *out_async_ticket = tk;
            return 0;
        }
        [cb waitUntilCompleted];
        double t1 = now_secs();
        if (cb.status == MTLCommandBufferStatusError) {
            set_err(err_out, err_cap, cb.error ? [[cb.error localizedDescription] UTF8String] : "ICB command buffer failed");
            return -1;
        }
        if (out_secs) {
            double gpu_dt = cb.GPUEndTime - cb.GPUStartTime;
            *out_secs = (gpu_dt > 0.0) ? gpu_dt : (t1 - t0);
        }
        return 0;
    }
    return execute_steps_locked(
        dev,
        rec->steps,
        rec->buf_refs,
        rec->push_bytes.data(),
        rec->push_gpu_base,
        out_secs,
        err_out,
        err_cap,
        nullptr,
        out_async_ticket
    );
}

extern "C" int lmtl_submit_recorded(
    LmtlDevice* dev,
    LmtlRecorded* rec,
    double* out_secs,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        return submit_recorded_impl_locked(dev, rec, out_secs, nullptr, err_out, err_cap);
    }
}

extern "C" int lmtl_submit_recorded_async(
    LmtlDevice* dev,
    LmtlRecorded* rec,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        return submit_recorded_impl_locked(dev, rec, nullptr, out_ticket, err_out, err_cap);
    }
}

static int submit_recorded_pair_impl_locked(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    double* out_secs,
    uint64_t* out_async_ticket,
    char* err_out,
    size_t err_cap
) {
    if (!rec_a && !rec_b) {
        if (out_secs) *out_secs = 0.0;
        if (out_async_ticket) *out_async_ticket = 0;
        return 0;
    }
    if (!rec_b) return submit_recorded_impl_locked(dev, rec_a, out_secs, out_async_ticket, err_out, err_cap);
    if (!rec_a) return submit_recorded_impl_locked(dev, rec_b, out_secs, out_async_ticket, err_out, err_cap);
    if ((rec_a->icb && rec_a->n_icb_cmds > 0) || (rec_b->icb && rec_b->n_icb_cmds > 0)) {
        double sa = 0.0;
        if (submit_recorded_impl_locked(dev, rec_a, &sa, nullptr, err_out, err_cap) != 0) return -1;
        double sb = 0.0;
        int rc = submit_recorded_impl_locked(dev, rec_b, out_async_ticket ? nullptr : &sb, out_async_ticket, err_out, err_cap);
        if (rc == 0 && out_secs) *out_secs = sa + sb;
        return rc;
    }
    // Note: when tree verification is active, `rec_a` (`ReplaySSM` + `Q4_OP_TREE_COMPACT_KV`) compacts
    // `i_taps_f16` rows in place before `rec_b` (`DFlash-2` tap commit) reads `i_taps_f16`, so enforce
    // an intra-encoder barrier between `rec_a` and `rec_b`.
    StepSpan spans[2] = {
        {&rec_a->steps, &rec_a->buf_refs, rec_a->push_bytes.data(), rec_a->push_gpu_base, false},
        {&rec_b->steps, &rec_b->buf_refs, rec_b->push_bytes.data(), rec_b->push_gpu_base, true},
    };
    return execute_step_spans_locked(dev, spans, 2, out_secs, err_out, err_cap, nullptr, out_async_ticket);
}

extern "C" int lmtl_submit_recorded_triple(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    LmtlRecorded* rec_c,
    double* out_secs,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        LmtlRecorded* recs[3] = {rec_a, rec_b, rec_c};
        LmtlRecorded* active[3];
        uint32_t n = 0;
        bool any_icb = false;
        for (uint32_t i = 0; i < 3; ++i) {
            if (recs[i]) {
                active[n++] = recs[i];
                if (recs[i]->icb && recs[i]->n_icb_cmds > 0) any_icb = true;
            }
        }
        if (n == 0) {
            if (out_secs) *out_secs = 0.0;
            return 0;
        }
        if (n == 1) {
            return submit_recorded_impl_locked(dev, active[0], out_secs, nullptr, err_out, err_cap);
        }
        if (any_icb) {
            double tot = 0.0;
            for (uint32_t i = 0; i < n; ++i) {
                double s = 0.0;
                if (submit_recorded_impl_locked(dev, active[i], &s, nullptr, err_out, err_cap) != 0) return -1;
                tot += s;
            }
            if (out_secs) *out_secs = tot;
            return 0;
        }
        StepSpan spans[3];
        for (uint32_t i = 0; i < n; ++i) {
            spans[i] = {&active[i]->steps, &active[i]->buf_refs, active[i]->push_bytes.data(), active[i]->push_gpu_base, i > 0};
        }
        return execute_step_spans_locked(dev, spans, n, out_secs, err_out, err_cap, nullptr, nullptr);
    }
}

extern "C" int lmtl_submit_recorded_pair(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    double* out_secs,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        return submit_recorded_pair_impl_locked(dev, rec_a, rec_b, out_secs, nullptr, err_out, err_cap);
    }
}

extern "C" int lmtl_submit_recorded_pair_async(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        return submit_recorded_pair_impl_locked(dev, rec_a, rec_b, nullptr, out_ticket, err_out, err_cap);
    }
}

extern "C" int lmtl_wait_cmd(
    LmtlDevice* dev,
    uint64_t ticket,
    double* out_secs,
    char* err_out,
    size_t err_cap
) {
    (void)ticket;
    @autoreleasepool {
        std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
        std::lock_guard<std::mutex> lk(dev->mu);
        return drain_inflight_locked(dev, out_secs, err_out, err_cap);
    }
}

extern "C" void lmtl_recorded_destroy(LmtlDevice* dev, LmtlRecorded* rec) {
    if (!rec) return;
    @autoreleasepool {
        if (dev) {
            std::lock_guard<std::mutex> glk(g_mtl_gpu_mu);
            std::lock_guard<std::mutex> lk(dev->mu);
            drain_inflight_locked(dev, nullptr, nullptr, 0);
            if (rec->push_mtl_buf) unregister_residency(dev, rec->push_mtl_buf);
            if (rec->icb) unregister_residency_alloc(dev, (id<MTLAllocation>)rec->icb);
        }
        rec->push_mtl_buf = nil;
        rec->icb = nil;
        delete rec;
    }
}

struct LmtlIoFile {
    LmtlDevice* dev;
    id<MTLIOCommandQueue> queue;
    id<MTLIOFileHandle> handle;
    id<MTLSharedEvent> event;
    MTLSharedEventListener* listener;
    dispatch_queue_t dq;
    std::atomic<uint64_t> seq{0};
    std::atomic<uint32_t> had_error{0};
    std::mutex mu;
};

extern "C" LmtlIoFile* lmtl_io_open(LmtlDevice* dev, const char* path, char* err_out, size_t err_cap) {
    if (!dev || !path) {
        set_err(err_out, err_cap, "null device or path for lmtl_io_open");
        return nullptr;
    }
    @autoreleasepool {
        NSString* ns_path = [NSString stringWithUTF8String:path];
        if (!ns_path) {
            set_err(err_out, err_cap, "invalid UTF-8 file path for lmtl_io_open");
            return nullptr;
        }
        NSURL* url = [NSURL fileURLWithPath:ns_path];
        NSError* err = nil;
        id<MTLIOFileHandle> fh = [dev->device newIOFileHandleWithURL:url error:&err];
        if (!fh) {
            set_err(err_out, err_cap, err ? [[err localizedDescription] UTF8String] : "newIOFileHandleWithURL failed");
            return nullptr;
        }
        MTLIOCommandQueueDescriptor* desc = [[MTLIOCommandQueueDescriptor alloc] init];
        desc.type = MTLIOCommandQueueTypeConcurrent;
        desc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> ioq = [dev->device newIOCommandQueueWithDescriptor:desc error:&err];
        if (!ioq) {
            set_err(err_out, err_cap, err ? [[err localizedDescription] UTF8String] : "newIOCommandQueueWithDescriptor failed");
            return nullptr;
        }
        id<MTLSharedEvent> ev = [dev->device newSharedEvent];
        if (!ev) {
            set_err(err_out, err_cap, "newSharedEvent for MTLIOCommandQueue failed");
            return nullptr;
        }
        dispatch_queue_t dq = dispatch_queue_create("lunatic.mtlio.event", DISPATCH_QUEUE_SERIAL);
        MTLSharedEventListener* listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dq];
        auto* io = new LmtlIoFile();
        io->dev = dev;
        io->queue = ioq;
        io->handle = fh;
        io->event = ev;
        io->listener = listener;
        io->dq = dq;
        dev->force_direct_wait = true;
        return io;
    }
}

extern "C" int lmtl_io_submit(
    LmtlIoFile* io,
    LmtlBuf* dst_buf,
    const LmtlIoReadOp* ops,
    size_t n_ops,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
) {
    if (!io || !dst_buf || (!ops && n_ops > 0)) {
        set_err(err_out, err_cap, "null argument in lmtl_io_submit");
        return -1;
    }
    if (n_ops == 0) {
        if (out_ticket) *out_ticket = 0;
        return 0;
    }
    @autoreleasepool {
        std::lock_guard<std::mutex> lk(io->mu);
        id<MTLIOCommandBuffer> cb = [io->queue commandBuffer];
        if (!cb) {
            set_err(err_out, err_cap, "MTLIOCommandQueue commandBuffer returned nil");
            return -1;
        }
        for (size_t i = 0; i < n_ops; ++i) {
            if (ops[i].byte_len == 0) continue;
            if (ops[i].dst_off + ops[i].byte_len > dst_buf->size) {
                set_err(err_out, err_cap, "MTLIOCommandBuffer destination range out of bounds");
                return -1;
            }
            [cb loadBuffer:dst_buf->buf
                    offset:(NSUInteger)(dst_buf->offset + ops[i].dst_off)
                      size:(NSUInteger)ops[i].byte_len
              sourceHandle:io->handle
        sourceHandleOffset:(NSUInteger)ops[i].file_off];
        }
        std::atomic<uint32_t>* err_ptr = &io->had_error;
        [cb addCompletedHandler:^(id<MTLIOCommandBuffer> _Nonnull done_cb) {
            if (done_cb.status == MTLIOStatusError) {
                err_ptr->store(1u, std::memory_order_release);
            }
        }];
        uint64_t ticket = io->seq.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
        [cb signalEvent:io->event value:ticket];
        [cb commit];
        if (out_ticket) *out_ticket = ticket;
        return 0;
    }
}

extern "C" int lmtl_io_is_ready(LmtlIoFile* io, uint64_t ticket) {
    if (!io || ticket == 0) return 1;
    return (io->event.signaledValue >= ticket) ? 1 : 0;
}

extern "C" int lmtl_io_wait(LmtlIoFile* io, uint64_t ticket, char* err_out, size_t err_cap) {
    if (!io || ticket == 0) return 0;
    @autoreleasepool {
        auto note_dev_fence = [&]() {
            if (io->dev) {
                std::lock_guard<std::mutex> lk(io->dev->mu);
                io->dev->pending_io_event = io->event;
                if (ticket > io->dev->pending_io_ticket) {
                    io->dev->pending_io_ticket = ticket;
                }
            }
        };
        for (int spin = 0; spin < 4000; ++spin) {
            if (io->event.signaledValue >= ticket) {
                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (io->had_error.exchange(0u, std::memory_order_acq_rel) != 0u) {
                    set_err(err_out, err_cap, "MTLIOCommandBuffer completed with MTLIOStatusError");
                    return -1;
                }
                note_dev_fence();
                return 0;
            }
#if defined(__aarch64__)
            __asm__ volatile("yield");
#endif
        }
        if (io->event.signaledValue < ticket) {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [io->event notifyListener:io->listener
                              atValue:ticket
                                block:^(id<MTLSharedEvent> _Nonnull, uint64_t) {
                                    dispatch_semaphore_signal(sem);
                                }];
            if (io->event.signaledValue < ticket) {
                dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            }
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (io->had_error.exchange(0u, std::memory_order_acq_rel) != 0u) {
            set_err(err_out, err_cap, "MTLIOCommandBuffer completed with MTLIOStatusError");
            return -1;
        }
        note_dev_fence();
        return 0;
    }
}

extern "C" void lmtl_io_destroy(LmtlIoFile* io) {
    if (!io) return;
    @autoreleasepool {
        uint64_t last = io->seq.load(std::memory_order_acquire);
        if (last > 0 && io->event.signaledValue < last) {
            char dummy[64];
            lmtl_io_wait(io, last, dummy, sizeof(dummy));
        }
        io->handle = nil;
        io->queue = nil;
        io->event = nil;
        io->listener = nil;
        delete io;
    }
}
