// Apple Neural Engine (ANE) runtime bridge for overlapped GPU+ANE prefill FFN execution.
// Private AppleNeuralEngine.framework selector verification, MIL cache compilation,
// IOSurface tensor binding, and MTLSharedEvent watchdog handoff patterns adapted from
// Splash 1.9.3 (Apache-2.0; see NOTICE).
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <objc/runtime.h>
#include <sys/qos.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include "ane_rt.h"

#pragma clang diagnostic ignored "-Wunguarded-availability-new"

@protocol LaneAneModel
+ (id)modelAtURL:(NSURL *)url key:(NSString *)key;
- (NSDictionary *)modelAttributes;
@end

@protocol LaneAneClient
+ (id)sharedConnection;
- (BOOL)compileModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)compiledModelExistsFor:(id)model;
- (void)purgeCompiledModel:(id)model;
- (BOOL)loadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)unloadModel:(id)model options:(NSDictionary *)options qos:(unsigned)qos error:(NSError **)error;
- (BOOL)evaluateWithModel:(id)model options:(NSDictionary *)options request:(id)request qos:(unsigned)qos
                    error:(NSError **)error;
@end

@protocol LaneAneSurface
+ (id)objectWithIOSurface:(IOSurfaceRef)surface;
@end

@protocol LaneAneRequest
+ (id)requestWithInputs:(NSArray *)inputs inputIndices:(NSArray *)inputIndices outputs:(NSArray *)outputs
          outputIndices:(NSArray *)outputIndices weightsBuffer:(id)weights perfStats:(id)stats
         procedureIndex:(NSNumber *)procedure sharedEvents:(id)events transactionHandle:(NSNumber *)transaction;
- (void)setCompletionHandler:(void (^)(BOOL success, NSError *error))handler;
@end

@protocol LaneAneEvents
+ (id)waitEventWithValue:(uint64_t)value sharedEvent:(id)event eventType:(uint64_t)type;
+ (id)signalEventWithValue:(uint64_t)value symbolIndex:(unsigned)symbol eventType:(int64_t)type sharedEvent:(id)event;
+ (id)sharedEventsWithSignalEvents:(NSArray *)signals waitEvents:(NSArray *)waits;
@end

namespace {

static void set_err(char* out, size_t cap, const char* msg) {
    if (out && cap > 0) {
        std::snprintf(out, cap, "%s", msg ? msg : "unknown ANE error");
    }
}

struct Signature {
    const char* owner;
    char kind;
    const char* selector;
    const char* types;
};

constexpr Signature kSignatures[] = {
    {"_ANEModel", '+', "modelAtURL:key:", "@@:@@"},
    {"_ANEModel", '-', "modelAttributes", "@@:"},
    {"_ANEClient", '+', "sharedConnection", "@@:"},
    {"_ANEClient", '-', "compileModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "compiledModelExistsFor:", "B@:@"},
    {"_ANEClient", '-', "purgeCompiledModel:", "v@:@"},
    {"_ANEClient", '-', "loadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "unloadModel:options:qos:error:", "B@:@@I^@"},
    {"_ANEClient", '-', "evaluateWithModel:options:request:qos:error:", "B@:@@@I^@"},
    {"_ANEIOSurfaceObject", '+', "objectWithIOSurface:", "@@:^{__IOSurface=}"},
    {"_ANERequest", '+',
     "requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:sharedEvents:"
     "transactionHandle:",
     "@@:@@@@@@@@@"},
    {"_ANERequest", '-', "setCompletionHandler:", "v@:@?"},
    {"_ANESharedWaitEvent", '+', "waitEventWithValue:sharedEvent:eventType:", "@@:Q@Q"},
    {"_ANESharedSignalEvent", '+', "signalEventWithValue:symbolIndex:eventType:sharedEvent:", "@@:QIq@"},
    {"_ANESharedEvents", '+', "sharedEventsWithSignalEvents:waitEvents:", "@@:@@"},
};

constexpr unsigned kAneQos = QOS_CLASS_USER_INITIATED;

struct AneApi {
    bool ok = false;
    std::string err;
    __strong id<LaneAneClient> client = nil;
    Class<LaneAneModel> model = nil;
    Class<LaneAneSurface> surface = nil;
    Class<LaneAneEvents> events = nil;
    Class<LaneAneEvents> signalEvent = nil;
    Class<LaneAneEvents> waitEvent = nil;
    Class<LaneAneRequest> request = nil;
    __strong dispatch_queue_t queue = nil;
    __strong dispatch_queue_t notify_queue = nil;
    __strong MTLSharedEventListener* listener = nil;
};

static const AneApi& get_api() {
    static const AneApi* resolved = []() -> const AneApi* {
        auto* api = new AneApi();
        @autoreleasepool {
            @try {
                if (!dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_NOW)) {
                    const char* dl = dlerror();
                    api->err = std::string("AppleNeuralEngine dlopen failed: ") + (dl ? dl : "unknown");
                    return api;
                }
                for (const Signature& sig : kSignatures) {
                    Class owner = NSClassFromString(@(sig.owner));
                    if (!owner) {
                        api->err = std::string("AppleNeuralEngine lacks ") + sig.owner;
                        return api;
                    }
                    SEL sel = sel_registerName(sig.selector);
                    Method m = (sig.kind == '+') ? class_getClassMethod(owner, sel) : class_getInstanceMethod(owner, sel);
                    if (!m) {
                        api->err = std::string("AppleNeuralEngine lacks ") + sig.owner + " " + sig.selector;
                        return api;
                    }
                    const char* enc = method_getTypeEncoding(m);
                    std::string types = enc ? enc : "";
                    types.erase(std::remove_if(types.begin(), types.end(), [](char c) { return c >= '0' && c <= '9'; }),
                                types.end());
                    if (types != sig.types) {
                        api->err = std::string("AppleNeuralEngine signature mismatch on ") + sig.owner + " " + sig.selector;
                        return api;
                    }
                }
                api->model = NSClassFromString(@"_ANEModel");
                api->surface = NSClassFromString(@"_ANEIOSurfaceObject");
                api->events = NSClassFromString(@"_ANESharedEvents");
                api->signalEvent = NSClassFromString(@"_ANESharedSignalEvent");
                api->waitEvent = NSClassFromString(@"_ANESharedWaitEvent");
                api->request = NSClassFromString(@"_ANERequest");
                Class client_cls = NSClassFromString(@"_ANEClient");
                id shared = [(Class<LaneAneClient>)client_cls sharedConnection];
                if (!shared || ![shared isKindOfClass:client_cls]) {
                    api->err = "AppleNeuralEngine sharedConnection unavailable";
                    return api;
                }
                api->client = shared;
                api->queue = dispatch_queue_create("lunatic.ane.service", DISPATCH_QUEUE_SERIAL);
                api->notify_queue = dispatch_queue_create("lunatic.ane.notify", DISPATCH_QUEUE_SERIAL);
                api->listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:api->notify_queue];
                api->ok = true;
            } @catch (NSException* ex) {
                api->err = std::string("ANE init NSException: ") + (ex.reason ? ex.reason.UTF8String : "unknown");
            }
        }
        return api;
    }();
    return *resolved;
}

static uint64_t fnv1a_bytes(const uint8_t* data, size_t len, uint64_t h = 14695981039346656037ull) {
    for (size_t i = 0; i < len; ++i) {
        h = (h ^ data[i]) * 1099511628211ull;
    }
    return h;
}

static std::string hex64(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", (unsigned long long)v);
    return buf;
}

static std::filesystem::path ane_cache_dir() {
    char path[PATH_MAX];
    size_t n = confstr(_CS_DARWIN_USER_CACHE_DIR, path, sizeof(path));
    if (n > 0 && n <= sizeof(path)) {
        return std::filesystem::path(path) / "lunatic-ane";
    }
    return std::filesystem::temp_directory_path() / "lunatic-ane";
}

static bool file_matches(const std::filesystem::path& p, const uint8_t* data, size_t len) {
    std::ifstream in(p, std::ios::binary | std::ios::ate);
    if (!in || (size_t)in.tellg() != len) return false;
    if (len == 0) return true;
    std::vector<uint8_t> buf(len);
    in.seekg(0);
    return in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)len) &&
           std::memcmp(buf.data(), data, len) == 0;
}

static bool write_file_atomic(const std::filesystem::path& p, const uint8_t* data, size_t len) {
    static std::atomic<uint64_t> tmp_seq{0};
    uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
    std::filesystem::path tmp =
        p.string() + "." + std::to_string(getpid()) + "." + std::to_string(seq) + ".tmp";
    std::ofstream out(tmp, std::ios::binary);
    if (len > 0) {
        out.write(reinterpret_cast<const char*>(data), (std::streamsize)len);
    }
    out.close();
    if (!out) {
        std::error_code ec;
        std::filesystem::remove(tmp, ec);
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, p, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        return false;
    }
    return true;
}

struct ProcedureInfo {
    std::string name;
    std::vector<std::string> input_names;
    std::vector<uint32_t> input_symbols;
    uint32_t output_symbol = 0;
};

struct ProgramImpl {
    const AneApi& api;
    __strong id model = nil;
    std::vector<ProcedureInfo> procedures;
    std::atomic<bool> loaded{false};

    explicit ProgramImpl(const AneApi& a) : api(a) {}
    ~ProgramImpl() {
        if (loaded.exchange(false) && model != nil) {
            @autoreleasepool {
                @try {
                    NSError* err = nil;
                    [api.client unloadModel:model options:@{} qos:kAneQos error:&err];
                } @catch (NSException*) {
                }
            }
        }
    }
};

} // namespace

struct LaneProgram {
    std::shared_ptr<ProgramImpl> impl;
};

struct LaneBinding {
    std::weak_ptr<ProgramImpl> prog;
    __strong NSNumber* procedure = nil;
    __strong NSArray* inputs = nil;
    __strong NSArray* input_indices = nil;
    __strong NSArray* outputs = nil;
    __strong NSArray* output_indices = nil;
    std::vector<IOSurfaceRef> retained_surfaces;

    ~LaneBinding() {
        for (IOSurfaceRef s : retained_surfaces) {
            if (s) CFRelease(s);
        }
    }
};

enum class HandoffPhase : uint8_t { Queued, Started, Succeeded, Failed };

struct HandoffJob {
    HandoffPhase phase = HandoffPhase::Queued;
    std::chrono::steady_clock::time_point started{};
    double ran_ms = 0.0;
};

struct HandoffState {
    LmtlEvent* events[2] = {nullptr, nullptr};
    uint32_t timeout_ms = 2000;
    std::mutex mu;
    std::condition_variable cv;
    uint64_t next_vals[2] = {0, 0};
    uint64_t next_job = 0;
    std::chrono::steady_clock::time_point last_report{};
    std::unordered_map<uint64_t, HandoffJob> jobs;
    std::unordered_set<uint64_t> outstanding;
    bool retired = false;
    std::string reason;

    void retire_locked(std::string why) {
        if (!retired) {
            retired = true;
            reason = std::move(why);
        }
        for (int i = 0; i < 2; ++i) {
            if (events[i]) {
                lmtl_event_signal_cpu(events[i], next_vals[i]);
            }
        }
        cv.notify_all();
    }
};

struct LaneHandoff {
    std::shared_ptr<HandoffState> state;
};

extern "C" int lane_available(char* reason_out, size_t reason_cap) {
    const AneApi& api = get_api();
    if (!api.ok) {
        set_err(reason_out, reason_cap, api.err.c_str());
        return 0;
    }
    return 1;
}

extern "C" void* lane_surface_create(
    uint32_t rows,
    uint32_t width,
    uint32_t is_fp16,
    uint32_t* out_stride_bytes,
    uint64_t* out_alloc_bytes,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        uint32_t elem_b = is_fp16 ? 2u : 1u;
        uint32_t stride = ((width * elem_b + 63u) / 64u) * 64u;
        uint64_t page = (uint64_t)getpagesize();
        uint64_t raw_size = (uint64_t)stride * (uint64_t)rows;
        uint64_t alloc_size = ((raw_size + page - 1ull) / page) * page;
        if (alloc_size == 0) alloc_size = page;
        uint32_t pix = is_fp16 ? 0x4c303068u : 0x4c303038u; // 'L00h' / 'L008'
        NSDictionary* props = @{
            (id)kIOSurfaceWidth : @(width),
            (id)kIOSurfaceHeight : @(rows),
            (id)kIOSurfaceBytesPerElement : @(elem_b),
            (id)kIOSurfaceBytesPerRow : @(stride),
            (id)kIOSurfaceAllocSize : @(alloc_size),
            (id)kIOSurfacePixelFormat : @(pix),
        };
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
        if (!surf) {
            set_err(err_out, err_cap, "IOSurfaceCreate failed");
            return nullptr;
        }
        if (IOSurfaceGetBytesPerRow(surf) != stride || IOSurfaceGetAllocSize(surf) != alloc_size) {
            CFRelease(surf);
            set_err(err_out, err_cap, "IOSurface stride/alloc size mismatch");
            return nullptr;
        }
        if (out_stride_bytes) *out_stride_bytes = stride;
        if (out_alloc_bytes) *out_alloc_bytes = alloc_size;
        return (void*)surf;
    }
}

extern "C" void lane_surface_destroy(void* iosurface_ref) {
    if (iosurface_ref) {
        CFRelease((IOSurfaceRef)iosurface_ref);
    }
}

extern "C" LaneProgram* lane_program_create(
    const char* mil_text,
    size_t mil_len,
    const uint8_t* weights_blob,
    size_t weights_len,
    char* err_out,
    size_t err_cap
) {
    const AneApi& api = get_api();
    if (!api.ok) {
        set_err(err_out, err_cap, api.err.c_str());
        return nullptr;
    }
    if ((!mil_text && mil_len > 0) || (!weights_blob && weights_len > 0)) {
        set_err(err_out, err_cap, "null buffer with non-zero length in lane_program_create");
        return nullptr;
    }
    uint64_t h = fnv1a_bytes(reinterpret_cast<const uint8_t*>(mil_text), mil_len);
    h = fnv1a_bytes(weights_blob, weights_len, h);
    std::string key = hex64(h);
    std::filesystem::path dir = ane_cache_dir() / key;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        set_err(err_out, err_cap, "failed to create ANE cache directory");
        return nullptr;
    }
    const auto mil_path = dir / "model.mil";
    const auto wt_path = dir / "weights.bin";
    if (!file_matches(mil_path, reinterpret_cast<const uint8_t*>(mil_text), mil_len)) {
        if (!write_file_atomic(mil_path, reinterpret_cast<const uint8_t*>(mil_text), mil_len)) {
            set_err(err_out, err_cap, "failed to write model.mil");
            return nullptr;
        }
    }
    if (!file_matches(wt_path, weights_blob, weights_len)) {
        if (!write_file_atomic(wt_path, weights_blob, weights_len)) {
            set_err(err_out, err_cap, "failed to write weights.bin");
            return nullptr;
        }
    }

    auto impl = std::shared_ptr<ProgramImpl>(
        new ProgramImpl(api),
        [](ProgramImpl* p) {
            dispatch_async(p->api.queue, ^{
                @autoreleasepool {
                    delete p;
                }
            });
        }
    );

    struct Outcome {
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        std::string err;
    };
    auto out = std::make_shared<Outcome>();
    std::string dir_str = dir.string();
    dispatch_async(api.queue, ^{
        std::string local_err;
        @autoreleasepool {
            @try {
                NSURL* url = [NSURL fileURLWithPath:@(dir_str.c_str()) isDirectory:YES];
                id model = [api.model modelAtURL:url key:@(key.c_str())];
                if (!model) {
                    local_err = "ANE modelAtURL returned nil";
                } else {
                    impl->model = model;
                    BOOL compiled = [api.client compiledModelExistsFor:model];
                    NSDictionary* comp_opts = @{
                        @"kANEFModelType" : @"kANEFModelMIL",
                        @"kANEFNetPlistFilenameKey" : @"model.mil",
                    };
                    NSError* nserr = nil;
                    if (!compiled) {
                        if (![api.client compileModel:model options:comp_opts qos:kAneQos error:&nserr]) {
                            local_err = std::string("ANE compileModel failed: ") +
                                        (nserr ? nserr.description.UTF8String : "unknown");
                        }
                    }
                    if (local_err.empty()) {
                        nserr = nil;
                        if (![api.client loadModel:model options:@{} qos:kAneQos error:&nserr]) {
                            if (compiled) {
                                [api.client purgeCompiledModel:model];
                                nserr = nil;
                                if (![api.client compileModel:model options:comp_opts qos:kAneQos error:&nserr] ||
                                    ![api.client loadModel:model options:@{} qos:kAneQos error:&nserr]) {
                                    local_err = std::string("ANE reload failed: ") +
                                                (nserr ? nserr.description.UTF8String : "unknown");
                                }
                            } else {
                                local_err = std::string("ANE loadModel failed: ") +
                                            (nserr ? nserr.description.UTF8String : "unknown");
                            }
                        }
                    }
                    if (local_err.empty()) {
                        impl->loaded.store(true);
                        NSDictionary* attrs = [model modelAttributes];
                        NSDictionary* desc = [attrs isKindOfClass:NSDictionary.class] ? attrs[@"ANEFModelDescription"] : nil;
                        NSArray* syms = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelInputSymbolsArrayKey"] : nil;
                        NSDictionary* funcs = [desc isKindOfClass:NSDictionary.class] ? desc[@"kANEFModelProcedureNameToIDMapKey"] : nil;
                        NSArray* entries = [desc isKindOfClass:NSDictionary.class] ? desc[@"ANEFModelProcedures"] : nil;
                        if (![syms isKindOfClass:NSArray.class] || ![funcs isKindOfClass:NSDictionary.class] ||
                            ![entries isKindOfClass:NSArray.class] || entries.count != funcs.count) {
                            local_err = "ANE modelAttributes missing procedure description";
                        } else {
                            impl->procedures.resize(entries.count);
                            for (id fn_obj in funcs) {
                                if (![fn_obj isKindOfClass:NSString.class]) {
                                    local_err = "ANE procedure name is not NSString";
                                    break;
                                }
                                NSString* fn = (NSString*)fn_obj;
                                NSNumber* idx = funcs[fn];
                                if (idx.unsignedIntegerValue < entries.count) {
                                    impl->procedures[idx.unsignedIntegerValue].name = fn.UTF8String ? fn.UTF8String : "";
                                }
                            }
                            for (NSDictionary* entry in entries) {
                                if (!local_err.empty()) break;
                                NSNumber* idx = entry[@"ANEFModelProcedureID"];
                                NSArray* outs = entry[@"ANEFModelOutputSymbolIndexArray"];
                                NSArray* ins = entry[@"ANEFModelInputSymbolIndexArray"];
                                if (!idx || !outs || !ins || idx.unsignedIntegerValue >= entries.count || outs.count != 1) {
                                    local_err = "ANE procedure entry malformed";
                                    break;
                                }
                                auto& proc = impl->procedures[idx.unsignedIntegerValue];
                                proc.output_symbol = [outs[0] unsignedIntValue];
                                for (NSNumber* sym_idx in ins) {
                                    uint32_t si = sym_idx.unsignedIntValue;
                                    if (si >= syms.count || ![syms[si] isKindOfClass:NSString.class]) {
                                        local_err = "ANE input symbol index out of bounds";
                                        break;
                                    }
                                    proc.input_symbols.push_back(si);
                                    const char* sname = [(NSString*)syms[si] UTF8String];
                                    proc.input_names.emplace_back(sname ? sname : "");
                                }
                            }
                        }
                    }
                }
            } @catch (NSException* ex) {
                local_err = std::string("ANE compile/load NSException: ") + (ex.reason ? ex.reason.UTF8String : "unknown");
            }
        }
        std::lock_guard<std::mutex> lk(out->mu);
        out->err = std::move(local_err);
        out->done = true;
        out->cv.notify_all();
    });

    std::unique_lock<std::mutex> lk(out->mu);
    if (!out->cv.wait_for(lk, std::chrono::seconds(180), [&] { return out->done; })) {
        set_err(err_out, err_cap, "ANE compile/load timed out after 180s");
        return nullptr;
    }
    if (!out->err.empty()) {
        set_err(err_out, err_cap, out->err.c_str());
        return nullptr;
    }
    auto* prog = new LaneProgram();
    prog->impl = std::move(impl);
    return prog;
}

extern "C" void lane_program_destroy(LaneProgram* prog) {
    delete prog;
}

extern "C" int lane_program_procedure(LaneProgram* prog, const char* fn_name, uint32_t* out_proc_idx) {
    if (!prog || !prog->impl || !fn_name) return -1;
    for (size_t i = 0; i < prog->impl->procedures.size(); ++i) {
        if (prog->impl->procedures[i].name == fn_name) {
            if (out_proc_idx) *out_proc_idx = (uint32_t)i;
            return 0;
        }
    }
    return -1;
}

extern "C" int lane_program_input_count(LaneProgram* prog, uint32_t proc_idx) {
    if (!prog || !prog->impl || proc_idx >= prog->impl->procedures.size()) return -1;
    return (int)prog->impl->procedures[proc_idx].input_names.size();
}

extern "C" const char* lane_program_input_name(LaneProgram* prog, uint32_t proc_idx, uint32_t arg_idx) {
    if (!prog || !prog->impl || proc_idx >= prog->impl->procedures.size()) return nullptr;
    const auto& names = prog->impl->procedures[proc_idx].input_names;
    return (arg_idx < names.size()) ? names[arg_idx].c_str() : nullptr;
}

extern "C" LaneBinding* lane_binding_create(
    LaneProgram* prog,
    uint32_t proc_idx,
    void* const* input_surfaces,
    uint32_t n_inputs,
    void* output_surface,
    char* err_out,
    size_t err_cap
) {
    @autoreleasepool {
        if (!prog || !prog->impl || proc_idx >= prog->impl->procedures.size() || !output_surface) {
            set_err(err_out, err_cap, "invalid arguments to lane_binding_create");
            return nullptr;
        }
        const auto& proc = prog->impl->procedures[proc_idx];
        if (n_inputs != proc.input_symbols.size()) {
            set_err(err_out, err_cap, "ANE binding input count mismatch");
            return nullptr;
        }
        const AneApi& api = prog->impl->api;
        auto* bind = new LaneBinding();
        bind->prog = prog->impl;
        @try {
            NSMutableArray* objs = [NSMutableArray arrayWithCapacity:n_inputs];
            NSMutableArray* idxs = [NSMutableArray arrayWithCapacity:n_inputs];
            for (uint32_t i = 0; i < n_inputs; ++i) {
                IOSurfaceRef s = (IOSurfaceRef)input_surfaces[i];
                if (!s) {
                    delete bind;
                    set_err(err_out, err_cap, "null input IOSurface");
                    return nullptr;
                }
                CFRetain(s);
                bind->retained_surfaces.push_back(s);
                id so = [api.surface objectWithIOSurface:s];
                if (!so) {
                    delete bind;
                    set_err(err_out, err_cap, "_ANEIOSurfaceObject creation failed");
                    return nullptr;
                }
                [objs addObject:so];
                [idxs addObject:@(proc.input_symbols[i])];
            }
            IOSurfaceRef os = (IOSurfaceRef)output_surface;
            CFRetain(os);
            bind->retained_surfaces.push_back(os);
            id oso = [api.surface objectWithIOSurface:os];
            if (!oso) {
                delete bind;
                set_err(err_out, err_cap, "output _ANEIOSurfaceObject creation failed");
                return nullptr;
            }
            bind->inputs = [objs copy];
            bind->input_indices = [idxs copy];
            bind->outputs = @[ oso ];
            bind->output_indices = @[ @(proc.output_symbol) ];
            bind->procedure = @(proc_idx);
        } @catch (NSException* ex) {
            delete bind;
            set_err(err_out, err_cap, ex.reason ? ex.reason.UTF8String : "ANE binding NSException");
            return nullptr;
        }
        return bind;
    }
}

extern "C" void lane_binding_destroy(LaneBinding* bind) {
    @autoreleasepool {
        delete bind;
    }
}

extern "C" LaneHandoff* lane_handoff_create(LmtlDevice* dev, uint32_t timeout_ms, char* err_out, size_t err_cap) {
    LmtlEvent* ev0 = lmtl_event_create(dev, err_out, err_cap);
    if (!ev0) return nullptr;
    LmtlEvent* ev1 = lmtl_event_create(dev, err_out, err_cap);
    if (!ev1) {
        lmtl_event_destroy(ev0);
        return nullptr;
    }
    auto* h = new LaneHandoff();
    h->state = std::make_shared<HandoffState>();
    h->state->events[0] = ev0;
    h->state->events[1] = ev1;
    h->state->timeout_ms = timeout_ms ? timeout_ms : 2000u;
    return h;
}

extern "C" void lane_handoff_destroy(LaneHandoff* h) {
    if (!h) return;
    LmtlEvent* ev0 = nullptr;
    LmtlEvent* ev1 = nullptr;
    {
        std::unique_lock<std::mutex> lk(h->state->mu);
        h->state->retire_locked("handoff destroyed");
        h->state->jobs.clear();
        h->state->cv.wait_for(lk, std::chrono::milliseconds(h->state->timeout_ms),
                              [&] { return h->state->outstanding.empty(); });
        ev0 = h->state->events[0];
        ev1 = h->state->events[1];
        h->state->events[0] = nullptr;
        h->state->events[1] = nullptr;
    }
    if (ev0) lmtl_event_destroy(ev0);
    if (ev1) lmtl_event_destroy(ev1);
    delete h;
}

extern "C" LmtlEvent* lane_handoff_event_lane(LaneHandoff* h, uint32_t lane) {
    return h ? h->state->events[lane & 1u] : nullptr;
}

extern "C" LmtlEvent* lane_handoff_event(LaneHandoff* h) {
    return lane_handoff_event_lane(h, 0);
}

extern "C" uint64_t lane_handoff_next_lane(LaneHandoff* h, uint32_t lane) {
    if (!h) return 0;
    uint32_t l = lane & 1u;
    std::lock_guard<std::mutex> lk(h->state->mu);
    uint64_t v = ++h->state->next_vals[l];
    if (h->state->retired && h->state->events[l]) {
        lmtl_event_signal_cpu(h->state->events[l], v);
    }
    return v;
}

extern "C" uint64_t lane_handoff_next(LaneHandoff* h) {
    return lane_handoff_next_lane(h, 0);
}

extern "C" int lane_handoff_enqueue_lane(
    LaneHandoff* h,
    uint32_t lane,
    LaneProgram* prog,
    LaneBinding* bind,
    uint64_t wait_val,
    uint64_t signal_val,
    char* err_out,
    size_t err_cap
) {
    if (!h || !prog || !prog->impl || !bind) {
        set_err(err_out, err_cap, "invalid arguments to lane_handoff_enqueue");
        return -1;
    }
    if (bind->prog.lock() != prog->impl) {
        set_err(err_out, err_cap, "ANE binding does not belong to program");
        return -1;
    }
    uint32_t l = lane & 1u;
    auto st = h->state;
    uint64_t job_id = 0;
    LmtlEvent* ev = nullptr;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        st->next_vals[l] = std::max(st->next_vals[l], std::max(wait_val, signal_val));
        job_id = ++st->next_job;
        if (st->retired) {
            st->jobs.emplace(job_id, HandoffJob{HandoffPhase::Failed});
            set_err(err_out, err_cap, st->reason.c_str());
            return -1;
        }
        ev = st->events[l];
        st->jobs.emplace(job_id, HandoffJob{HandoffPhase::Queued});
        st->outstanding.insert(job_id);
    }

    const AneApi& api = prog->impl->api;
    @autoreleasepool {
        try {
            @try {
                id native_ev = (__bridge id)lmtl_event_native(ev);
                if (!native_ev || ![native_ev respondsToSelector:NSSelectorFromString(@"eventPort")]) {
                    throw std::runtime_error("MTLSharedEvent lacks eventPort (Metal validation layer active?)");
                }
                id sig_ev = [api.signalEvent signalEventWithValue:signal_val symbolIndex:0 eventType:0 sharedEvent:native_ev];
                id wait_ev = [api.waitEvent waitEventWithValue:wait_val sharedEvent:native_ev eventType:0];
                if (!sig_ev || !wait_ev) {
                    throw std::runtime_error("ANE shared event creation failed");
                }
                id sh_ev = [api.events sharedEventsWithSignalEvents:@[ sig_ev ] waitEvents:@[ wait_ev ]];
                if (!sh_ev) {
                    throw std::runtime_error("ANE sharedEventsWithSignalEvents failed");
                }
                id req = [api.request requestWithInputs:bind->inputs
                                           inputIndices:bind->input_indices
                                                outputs:bind->outputs
                                          outputIndices:bind->output_indices
                                          weightsBuffer:nil
                                              perfStats:nil
                                         procedureIndex:bind->procedure
                                           sharedEvents:sh_ev
                                      transactionHandle:nil];
                if (!req) {
                    throw std::runtime_error("ANE request creation failed");
                }
                std::shared_ptr<HandoffState> cap_st = st;
                [req setCompletionHandler:^(BOOL success, NSError*) {
                    std::lock_guard<std::mutex> lk(cap_st->mu);
                    if (!cap_st->outstanding.erase(job_id)) return;
                    auto it = cap_st->jobs.find(job_id);
                    if (it != cap_st->jobs.end() && it->second.phase != HandoffPhase::Failed) {
                        if (!success) {
                            it->second.phase = HandoffPhase::Failed;
                            cap_st->retire_locked("ANE evaluation reported failure");
                        } else {
                            auto now = std::chrono::steady_clock::now();
                            if (it->second.phase == HandoffPhase::Started) {
                                auto t0 = std::max(it->second.started, cap_st->last_report);
                                it->second.ran_ms = std::chrono::duration<double, std::milli>(now - t0).count();
                            }
                            cap_st->last_report = now;
                            it->second.phase = HandoffPhase::Succeeded;
                        }
                    }
                    cap_st->cv.notify_all();
                }];

                NSError* nserr = nil;
                if (![api.client evaluateWithModel:prog->impl->model options:@{} request:req qos:kAneQos error:&nserr]) {
                    throw std::runtime_error(std::string("ANE evaluateWithModel failed: ") +
                                             (nserr ? nserr.description.UTF8String : "unknown"));
                }

                // Arm per-job watchdog once GPU signals `wait_val`.
                id<MTLSharedEvent> mtl_ev = (id<MTLSharedEvent>)native_ev;
                [mtl_ev notifyListener:api.listener atValue:wait_val block:^(id<MTLSharedEvent>, uint64_t) {
                    {
                        std::lock_guard<std::mutex> lk(cap_st->mu);
                        auto it = cap_st->jobs.find(job_id);
                        if (it == cap_st->jobs.end() || it->second.phase != HandoffPhase::Queued) return;
                        it->second.phase = HandoffPhase::Started;
                        it->second.started = std::chrono::steady_clock::now();
                    }
                    int64_t ns = (int64_t)cap_st->timeout_ms * 1000000ll;
                    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, ns),
                                   dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                        std::lock_guard<std::mutex> lk(cap_st->mu);
                        auto it = cap_st->jobs.find(job_id);
                        if (it != cap_st->jobs.end() && it->second.phase == HandoffPhase::Started) {
                            it->second.phase = HandoffPhase::Failed;
                            cap_st->retire_locked("ANE evaluation timed out");
                        }
                    });
                }];
                return 0;
            } @catch (NSException* ex) {
                throw std::runtime_error(std::string("ANE enqueue NSException: ") +
                                         (ex.reason ? ex.reason.UTF8String : "unknown"));
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(st->mu);
            st->outstanding.erase(job_id);
            auto it = st->jobs.find(job_id);
            if (it != st->jobs.end()) it->second.phase = HandoffPhase::Failed;
            st->retire_locked(e.what());
            set_err(err_out, err_cap, e.what());
            return -1;
        }
    }
}

extern "C" int lane_handoff_enqueue(
    LaneHandoff* h,
    LaneProgram* prog,
    LaneBinding* bind,
    uint64_t wait_val,
    uint64_t signal_val,
    char* err_out,
    size_t err_cap
) {
    return lane_handoff_enqueue_lane(h, 0, prog, bind, wait_val, signal_val, err_out, err_cap);
}

extern "C" int lane_handoff_finish(LaneHandoff* h, double* out_total_ms, char* err_out, size_t err_cap) {
    if (!h) return -1;
    auto st = h->state;
    std::unique_lock<std::mutex> lk(st->mu);
    auto settled = [&] {
        bool all_ok = true;
        for (const auto& kv : st->jobs) {
            if (kv.second.phase == HandoffPhase::Failed) return true;
            if (kv.second.phase != HandoffPhase::Succeeded) all_ok = false;
        }
        return all_ok;
    };
    if (!st->cv.wait_for(lk, std::chrono::milliseconds(st->timeout_ms), settled)) {
        for (auto& kv : st->jobs) {
            if (kv.second.phase != HandoffPhase::Succeeded) {
                kv.second.phase = HandoffPhase::Failed;
                st->retire_locked("ANE evaluation did not report within timeout");
            }
        }
    }
    bool ok = !st->retired;
    double total_ms = 0.0;
    for (const auto& kv : st->jobs) {
        if (kv.second.phase != HandoffPhase::Succeeded) {
            ok = false;
            break;
        }
        total_ms += kv.second.ran_ms;
    }
    st->jobs.clear();
    if (!ok) {
        set_err(err_out, err_cap, st->reason.c_str());
        return -1;
    }
    if (out_total_ms) *out_total_ms = total_ms;
    return 0;
}

extern "C" void lane_handoff_retire(LaneHandoff* h, const char* reason) {
    if (!h) return;
    std::lock_guard<std::mutex> lk(h->state->mu);
    h->state->retire_locked(reason ? reason : "retired by caller");
}

extern "C" int lane_handoff_retired(LaneHandoff* h) {
    if (!h) return 1;
    std::lock_guard<std::mutex> lk(h->state->mu);
    return h->state->retired ? 1 : 0;
}
