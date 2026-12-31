#pragma once
#include <stdint.h>
#include <stddef.h>
#include "metal_rt.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LaneProgram LaneProgram;
typedef struct LaneBinding LaneBinding;
typedef struct LaneHandoff LaneHandoff;

// Returns 1 if AppleNeuralEngine private interface matches all expected selectors and is ready,
// 0 otherwise (fills reason_out if non-null).
int lane_available(char* reason_out, size_t reason_cap);

// Creates a 64-byte row-aligned, 16 KiB page-aligned IOSurface for int8 (is_fp16=0) or fp16 (is_fp16=1).
// Returns an IOSurfaceRef (caller releases with lane_surface_destroy).
void* lane_surface_create(
    uint32_t rows,
    uint32_t width,
    uint32_t is_fp16,
    uint32_t* out_stride_bytes,
    uint64_t* out_alloc_bytes,
    char* err_out,
    size_t err_cap
);
void lane_surface_destroy(void* iosurface_ref);

// Compiles (or loads cached) a MIL program + weights blob via _ANEClient.
LaneProgram* lane_program_create(
    const char* mil_text,
    size_t mil_len,
    const uint8_t* weights_blob,
    size_t weights_len,
    char* err_out,
    size_t err_cap
);
void lane_program_destroy(LaneProgram* prog);

// Query compiled procedure metadata.
int lane_program_procedure(LaneProgram* prog, const char* fn_name, uint32_t* out_proc_idx);
int lane_program_input_count(LaneProgram* prog, uint32_t proc_idx);
const char* lane_program_input_name(LaneProgram* prog, uint32_t proc_idx, uint32_t arg_idx);

// Pre-binds IOSurface inputs & single IOSurface output to a procedure.
LaneBinding* lane_binding_create(
    LaneProgram* prog,
    uint32_t proc_idx,
    void* const* input_surfaces,
    uint32_t n_inputs,
    void* output_surface,
    char* err_out,
    size_t err_cap
);
void lane_binding_destroy(LaneBinding* bind);

// Shared-event handoff with per-job watchdog timer and fail-safe retirement.
// Supports 2 independent monotonic event lanes (`lane` = 0 or 1) for 2-chunk interleaved ANE FFN.
LaneHandoff* lane_handoff_create(LmtlDevice* dev, uint32_t timeout_ms, char* err_out, size_t err_cap);
void lane_handoff_destroy(LaneHandoff* h);
LmtlEvent* lane_handoff_event(LaneHandoff* h);
LmtlEvent* lane_handoff_event_lane(LaneHandoff* h, uint32_t lane);
uint64_t lane_handoff_next(LaneHandoff* h);
uint64_t lane_handoff_next_lane(LaneHandoff* h, uint32_t lane);
int lane_handoff_enqueue(
    LaneHandoff* h,
    LaneProgram* prog,
    LaneBinding* bind,
    uint64_t wait_val,
    uint64_t signal_val,
    char* err_out,
    size_t err_cap
);
int lane_handoff_enqueue_lane(
    LaneHandoff* h,
    uint32_t lane,
    LaneProgram* prog,
    LaneBinding* bind,
    uint64_t wait_val,
    uint64_t signal_val,
    char* err_out,
    size_t err_cap
);
int lane_handoff_finish(LaneHandoff* h, double* out_total_ms, char* err_out, size_t err_cap);
void lane_handoff_retire(LaneHandoff* h, const char* reason);
int lane_handoff_retired(LaneHandoff* h);

#ifdef __cplusplus
}
#endif
