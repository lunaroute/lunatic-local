#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LmtlDevice LmtlDevice;
typedef struct LmtlBuf LmtlBuf;
typedef struct LmtlPipeline LmtlPipeline;
typedef struct LmtlRecorded LmtlRecorded;
typedef struct LmtlIoFile LmtlIoFile;
typedef struct LmtlEvent LmtlEvent;

typedef struct {
    uint64_t file_off;
    uint64_t dst_off;
    uint64_t byte_len;
} LmtlIoReadOp;

typedef struct {
    char name[128];
    uint32_t apple_family;       // 7=M1, 8=M2, 9=M3/M4, 10=M5 (NAX), 11=M6+
    uint32_t has_metal4;         // 1 when macOS 26+ MTL4CommandQueue is active
    uint32_t has_mpp_matmul;     // 1 when Metal 4.0 MPP matmul2d + bfloat are available (Apple8+ on macOS 26+)
    uint32_t has_nax;            // 1 on Apple10+ (M5 GPU Neural Accelerators)
    uint32_t has_bfloat;         // 1 on Apple8+ (M2+)
    uint32_t max_threads_per_tg; // 1024 on Apple Silicon
    uint32_t max_tg_mem_bytes;   // 32768 on Apple Silicon
    uint32_t msl_version;        // shading language shaders compile with, as __METAL_VERSION__ (400, 310); 0 = OS default
    uint64_t recommended_ws;     // recommendedMaxWorkingSetSize
    uint64_t total_ram;          // hw.memsize
    uint64_t max_buf_len;        // maxBufferLength
    uint64_t page_size;          // 16384 on Apple Silicon
} LmtlDeviceInfo;

enum {
    LMTL_OP_DISPATCH          = 0,
    LMTL_OP_COPY              = 1,
    LMTL_OP_FILL              = 2,
    LMTL_OP_DISPATCH_INDIRECT = 3,
    LMTL_OP_SIGNAL_EVENT      = 4,
    LMTL_OP_WAIT_EVENT        = 5,
};

typedef struct {
    uint32_t kind;
    uint32_t barrier_before;
    // Dispatch fields
    LmtlPipeline* pipe;
    LmtlBuf* const* bufs;
    uint32_t n_bufs;
    const uint8_t* push_ptr;
    uint32_t push_len;
    uint32_t push_slot; // 30 when active, 0xFF when unused
    uint32_t gx;
    uint32_t gy;
    uint32_t gz;
    uint32_t lx;
    // Copy / Fill fields
    LmtlBuf* src;
    uint64_t src_off;
    LmtlBuf* dst;
    uint64_t dst_off;
    uint64_t size;
    uint32_t fill_val;
    // Shared event fields (LMTL_OP_SIGNAL_EVENT / LMTL_OP_WAIT_EVENT)
    LmtlEvent* event;
    uint64_t event_val;
} LmtlOp;

LmtlDevice* lmtl_device_create(char* err_out, size_t err_cap);
LmtlDevice* lmtl_device_create_streaming(uint64_t residency_cap, char* err_out, size_t err_cap);
void lmtl_device_destroy(LmtlDevice* dev);
void lmtl_device_get_info(LmtlDevice* dev, LmtlDeviceInfo* out_info);

LmtlBuf* lmtl_buf_alloc(LmtlDevice* dev, uint64_t size, char* err_out, size_t err_cap);
LmtlBuf* lmtl_buf_import(LmtlDevice* dev, void* host_ptr, uint64_t size, char* err_out, size_t err_cap);
LmtlBuf* lmtl_buf_from_iosurface(LmtlDevice* dev, void* iosurface_ref, uint64_t size, char* err_out, size_t err_cap);
LmtlBuf* lmtl_buf_subview(LmtlBuf* parent, uint64_t offset, uint64_t size);
void lmtl_buf_destroy(LmtlDevice* dev, LmtlBuf* buf);

LmtlEvent* lmtl_event_create(LmtlDevice* dev, char* err_out, size_t err_cap);
void lmtl_event_destroy(LmtlEvent* ev);
void lmtl_event_signal_cpu(LmtlEvent* ev, uint64_t value);
void* lmtl_event_native(LmtlEvent* ev);
void* lmtl_buf_host_ptr(LmtlBuf* buf);
uint64_t lmtl_buf_gpu_addr(LmtlBuf* buf);
uint64_t lmtl_buf_size(LmtlBuf* buf);
uint64_t lmtl_nonresident_import_bytes(LmtlDevice* dev);
void lmtl_buf_note_hotness(
    LmtlDevice* dev,
    LmtlBuf* const* bufs,
    const uint32_t* deltas,
    uint32_t count,
    uint32_t decay_shift
);

LmtlPipeline* lmtl_pipeline_create(
    LmtlDevice* dev,
    const char* msl_src,
    size_t msl_len,
    const char* entry_name,
    const uint32_t* spec_ids,
    const uint32_t* spec_vals,
    uint32_t n_specs,
    char* err_out,
    size_t err_cap
);
void lmtl_pipeline_destroy(LmtlPipeline* pipe);
uint32_t lmtl_pipeline_max_threads(LmtlPipeline* pipe);
uint32_t lmtl_pipeline_simd_width(LmtlPipeline* pipe);

int lmtl_run_ops(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    uint32_t iters,
    double* out_mean_secs,
    char* err_out,
    size_t err_cap
);
int lmtl_run_ops_async(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);

LmtlRecorded* lmtl_record_ops(
    LmtlDevice* dev,
    const LmtlOp* ops,
    size_t n_ops,
    char* err_out,
    size_t err_cap
);
int lmtl_submit_streaming(LmtlDevice* dev, LmtlRecorded* const* recs, size_t count, char* err_out, size_t err_cap);
int lmtl_submit_recorded(
    LmtlDevice* dev,
    LmtlRecorded* rec,
    double* out_secs,
    char* err_out,
    size_t err_cap
);
int lmtl_submit_recorded_async(
    LmtlDevice* dev,
    LmtlRecorded* rec,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);
int lmtl_submit_recorded_pair(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    double* out_secs,
    char* err_out,
    size_t err_cap
);
int lmtl_submit_recorded_triple(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    LmtlRecorded* rec_c,
    double* out_secs,
    char* err_out,
    size_t err_cap
);
// Steps `[first, first + count)` of a recording; `barrier`: the first waits for the runs before it.
typedef struct {
    LmtlRecorded* rec;
    uint32_t first;
    uint32_t count;
    uint32_t barrier;
} LmtlRun;
uint32_t lmtl_recorded_steps(LmtlRecorded* rec);
// Encode the runs in order into one command buffer. With `out_ticket` it returns at once, for `lmtl_wait_cmd`.
int lmtl_submit_runs(
    LmtlDevice* dev,
    const LmtlRun* runs,
    size_t n_runs,
    double* out_secs,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);
// Submit `pre_runs`, queue a shared-event wait (`*out_gate_val`), and submit `post_runs` back-to-back on the
// GPU queue without draining between them. Caller MUST call `lmtl_submit_runs_gated_finish` even on error
// so `post_runs` never stalls and concurrent submitters resume cleanly.
int lmtl_submit_runs_gated_start(
    LmtlDevice* dev,
    const LmtlRun* pre_runs,
    size_t n_pre,
    const LmtlRun* post_runs,
    size_t n_post,
    uint64_t* out_gate_val,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);
int lmtl_submit_runs_gated_finish(
    LmtlDevice* dev,
    uint64_t gate_val,
    uint64_t ticket,
    double* out_secs,
    char* err_out,
    size_t err_cap
);
void lmtl_submit_runs_gated_signal(
    LmtlDevice* dev,
    uint64_t gate_val
);
int lmtl_submit_recorded_pair_async(
    LmtlDevice* dev,
    LmtlRecorded* rec_a,
    LmtlRecorded* rec_b,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);
int lmtl_wait_cmd(
    LmtlDevice* dev,
    uint64_t ticket,
    double* out_secs,
    char* err_out,
    size_t err_cap
);
int lmtl_settle_async(
    LmtlDevice* dev,
    char* err_out,
    size_t err_cap
);
void lmtl_recorded_destroy(LmtlDevice* dev, LmtlRecorded* rec);

LmtlIoFile* lmtl_io_open(LmtlDevice* dev, const char* path, char* err_out, size_t err_cap);
int lmtl_io_submit(
    LmtlIoFile* io,
    LmtlBuf* dst_buf,
    const LmtlIoReadOp* ops,
    size_t n_ops,
    uint64_t* out_ticket,
    char* err_out,
    size_t err_cap
);
int lmtl_io_is_ready(LmtlIoFile* io, uint64_t ticket);
int lmtl_io_wait(LmtlIoFile* io, uint64_t ticket, char* err_out, size_t err_cap);
void lmtl_io_destroy(LmtlIoFile* io);

#ifdef __cplusplus
}
#endif
