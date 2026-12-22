# Linux Vulkan MoE Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run oversized Qwen3.x and Qwen4 MoE GGUFs at their original quantization on Linux UMA, with bounded expert storage, safe SSD/GPU overlap and a measured B390 fast path.

**Architecture:** One model-layer decision selects the layout, optional features and a cache partitioned by format and layer. The existing streamer owns slot readiness and orders work; Vulkan owns imported allocations, four persistent readers and fence-backed submissions. Land correctness and buffered operation first; enable automatic direct reads only after hardware acceptance.

**Tech Stack:** Rust 2024, existing `ash` 0.38, `libc`, `std` threads, Vulkan compute, Linux cgroup v2, Cargo locked builds, Python standard library for hardware checks.

**Spec:** [Approved Linux UMA design](../specs/2026-12-22-linux-vulkan-moe-streaming-design.md) at `c7abb04`; read it before execution. Baseline product code: `c30cd85`.

## Global Constraints

- Linux integrated Vulkan, TP=1, `qwen35moe` and `qwen4exp` only. First direct-read target: Intel Arc B390, 30.88 GiB RAM, 23.16 GiB heap, 4095 MiB descriptor range. Query limits, never hard-code these capacities.
- No new dependency, privileged configuration, global cache drops, shader/descriptor ABI changes, new public controls, CUDA, Metal or discrete-GPU feature work. Preserve existing non-target behavior and build configurations.
- Preserve `.qsc`, `.moe.qsc`, `.moe.prof`, default bias `0`, HTTP headers, explicit context/slots and existing draft support. Never delete a model cache, silently repack a valid layout, or change quantization to make it fit.
- `--moe-stream auto|on|off`: `off` wins; positive cache overrides force streaming under `auto`. MiB caps pool bytes, not process RAM. Preserve `LUNATIC_MOE_DIRECT_GGUF=1` as a creation choice, not an `O_DIRECT` switch.
- Work in dependency order. Below, paths are repository-relative; braces denote each named file. Run commands from the checkout root. Use `cargo test --locked --release -j 4` (abbreviated `ct`, define `ct() { cargo test --locked --release -j 4 "$@"; }`). Run each named test before implementation; when introducing an API, use a compiling failing assertion before filling in its body. Repeat the indicated suite after the change. Commit only the named files, not local models, logs or unrelated changes.

## Review Focus

1. A nested service hits its parent's RAM ceiling after sidecar construction: reject or shrink **automatic** capacity, never count swap or charge the trunk twice (tasks 4–5).
2. A compact shard short-reads or a bundled worker fails after reserving slots: no ready bit, hung wait or stale result on the next request (tasks 6–8).
3. A demand batch needs every slot while predictions are pending, including in a split format class: no false hit, starvation or descriptor overflow (tasks 3, 6).
4. A third prefill chunk reuses stage A, or a request exits between submit and wait: no GPU/CPU overwrite or free while in use (task 9).
5. File replacement or an unsupported import/direct read occurs after selection: use the same file's buffered data or fail, never mix generations (tasks 2, 7–8).

---

### Task 1: Make Intel execution observable

**Files:** `crates/{kernels/tests/moe_strided_slots,model/tests/moe_streaming_parity,serve/tests/moe_streaming_http,serve/src/lib}.rs`.

**Interfaces:** Keep `Engine::backend_summary(&self) -> String` and `Engine::moe_stream_stats`; use `Qwen35Gpu::supports_prefill` and equivalent kernel-level cooperative shape/subgroup checks where the model crate is unavailable. Reuse this gate for later tasks:

```sh
stream_tests() {
  ct --no-fail-fast -p kernels --test moe_strided_slots -p model --test moe_streaming_parity \
     -p serve --test moe_streaming_http -- --nocapture --test-threads=1
}
```

- [ ] **Red:** Replace AMD-only test guards with supported XMX/WMMA prerequisites, preserving Metal. Print device, shape and exercised branches or an explicit skip reason. In `live_http_moe_streaming_headers_and_sigterm_profile_persistence` assert both `eng.moe_stream_stats().is_some()` and `eng.backend_summary().contains("moe-stream")`. Run `stream_tests`; expect active stats but missing Linux label. No GPU or skipped XMX is not a green gate.
- [ ] **Implement:** Append `moe-stream` for active Qwen graphs in the non-macOS Vulkan summary, retaining existing draft labels. Leave logical counter semantics and HTTP payloads untouched.
- [ ] **Green:** `stream_tests` must execute both toy models, grouped prefill, HTTP 200, both MoE headers, SIGTERM flush and no spurious v1 sidecar. Record actual matrix shape.
- [ ] **Commit:** `test(moe): exercise Intel streaming and report active Vulkan mode`.

### Task 2: Plan the exact v2 layout without writing it

**Files:** `crates/sidecar/src/{lib,read,write}.rs`, `crates/sidecar/tests/moe_bundles.rs`.

**Interfaces:** Extract `plan_moe_streaming(g: &Gguf, align: u64, opts: &MoeBundleOpts) -> Result<MoeLayout>` from `build_moe_streaming`; expose `header: SidecarHeader`, `file_bytes: u64`, `peak_scratch_bytes: u64`. Keep layer names/private write state internal. Provide `Sidecar::inspect(path: &Path) -> Result<Sidecar>` with the same validation as `open` but no `WILLNEED`, and `Sidecar::file(&self) -> &File` for the mapped inode.

- [ ] **Red:** `moe_layout_matches_build` checks `assert!(!out.exists())` after planning, then `assert_eq!(plan.file_bytes, metadata.len())` and compares bundle offsets/strides and scale lengths against the existing byte oracle for pinned, inline, fused and compact cases. `failed_build_keeps_previous_file` asserts old contents and no leftover temp after injected failure. Test malformed bounds and a pathname replaced after inspection (`file()` still reads the original). Run `ct -p sidecar`.
- [ ] **Implement:** Share checked header/offset computation with the writer; validate permutation, nonzero strides, projection lengths and compact shard ranges before use. Include peak simultaneous split buffers/slab in scratch. Use a unique create-new sibling temp with cleanup guard. For new Linux bundled temps on Btrfs only, best-effort set `FS_NOCOMP_FL` preserving other flags before writing. Complete the existing fingerprint/header and sync **before** atomic rename; never reopen the published path to finish writing. Keep existing public writer signature.
- [ ] **Green:** `ct -p sidecar`; confirm old v1/v2 fixtures and raw expert bytes still pass. Check the Btrfs attribute on a disposable new bundle, not the source GGUF.
- [ ] **Commit:** `refactor(sidecar): share checked MoE layout planning and atomic publication`.

### Task 3: Partition a global expert budget without changing shaders

**Files:** Create `crates/model/src/moe_stream/plan.rs`; modify `crates/model/src/moe_stream.rs`, `crates/model/tests/moe_streaming_parity.rs`.

**Interfaces:** `plan_pools(layers: &[ExpertBundleGroup], top_k: u32, width: u32, budget: PoolBudget, limits: PoolLimits) -> Result<PoolPlan>`; `PoolBudget::{Bytes(u64), SlotsPerClass(u32), Minimum}`; `PoolLimits` contains descriptor range, allocation limit and alignment in bytes. `PoolPlan` records `groups` (class key, physical layers, slots), `layer_to_group`, `pool_bytes`, `stage_slots`, `stage_bytes` per stage, and `minimum_bytes` excluding stages.

- [ ] **Red:** `moe_pool_boundaries` uses 40 × 256 Q8 experts, 3 MiB stride: `assert_eq!(p512.pool_bytes, 510 << 20); assert_eq!(p8192.groups.len(), 2); assert_eq!(p8196.groups.len(), 3);` at 4095 MiB range with 16 KiB alignment (1,365 slots per group). Check every layer once, each binding in range, mixed strides, 65,535 IDs, tiny fake limits, uneven tails and per-class overrides. For 16 experts, top-4 × width 4 require 16 slots; assert 15 fails and 16 succeeds. Run `ct -p model --lib moe_pool`.
- [ ] **Implement:** Group by the existing `(bundle_stride, sub_offs)` key. Reserve the maximum distinct step per group, distribute remaining bytes proportionally by routed bytes with deterministic whole-slot remainders. Increase balanced layer partitions only as needed; recompute minima, group caps and aligned bytes until feasible. A layer's entire expert set need not fit, its mandatory active step must. Cap at the tighter of descriptor, allocation, shader arithmetic and local ID limits. Size both ~32 MiB stages independently of the pool, with at least one legal bundle per stage. Reject impossible plans before allocation.
- [ ] **Integrate:** Use the plan for Linux UMA `ModelMoeStreamer::new` instead of unbounded per-key buffers. Preserve `layer_to_class` as the physical-layer → group map for bindings, stats, residency and warm selection. Keep an 8-slot M=1 eviction case separate from the Qwen4 width-4 profile sequence with 16 slots; explicitly force staged prefill in the latter. Do not weaken the 14 accepted-token or logits assertions. Isolate environment overrides between test processes.
- [ ] **Green:** `ct -p model --lib moe_pool && stream_tests`. Check worst-case distinct IDs, actual eviction, group-local warm hits and global counters.
- [ ] **Commit:** `feat(moe): bound and partition UMA pools by physical layer`.

### Task 4: Select one feasible Linux UMA configuration

**Files:** Create `crates/model/src/moe_stream/linux.rs`; modify `crates/model/src/moe_stream{,/plan}.rs`, `crates/model/src/{qwen4,qwen4_gpu,qwen35_gpu}.rs`, `crates/vk/src/device.rs`. Test in these modules.

**Interfaces:** `Gpu::remaining_local_budget(&self) -> Option<u64>`; `linux::available_bytes() -> Option<u64>`; `plan_load(g: &Gguf, gpu: &Gpu, request: &LoadRequest) -> Result<LoadPlan>` delegates to pure `select_load(input: &LoadInputs) -> Result<LoadPlan>`. `LoadRequest` carries mode, pool override, context, slots, verification width, PLE and optional feature choices (`Disabled`, `Auto`, `Required` with resolved paths where applicable). `LoadPlan` carries resident/streaming choice, existing or new v2 options, optional `PoolPlan`, selected features and omissions, budget breakdown and `prefer_direct: bool`. No dependencies on CLI or serve.

- [ ] **Red:** `moe_linux_headroom` tests a fixture hierarchy with an unlimited leaf and finite parent, clean versus dirty/shmem cache, `Some(0)` versus missing, and post-build free memory. `moe_linux_selection` asserts resident fit, forced-fit buffered, over-budget B390 bundled direct candidate, compact buffered, `off` rejection, invalid/overflow overrides and insufficient minimum. `moe_linux_layout` checks an existing pinned-scale layout is refused unchanged if it cannot fit, but a fresh inline layout can fit; test insufficient temporary space for both formats. Test progressive history → automatic draft → sibling projector omission; `assert!(explicit_projector_shortfall.is_err())`. Include sharded Qwen4 PLE and tied vs untied embeddings. Run `ct -p model --lib moe_linux`.
- [ ] **Implement signals:** Resolve `/proc/self/cgroup` against the cgroup2 mount/root in `/proc/self/mountinfo`. For each finite ancestor use `limit.saturating_sub(current.saturating_sub(clean_credit))`, bounding credit by both inactive file pages and file minus shmem, dirty and writeback. Without cache statistics credit zero. Min with `MemAvailable`, selected local heap and, if supported, `heapBudget - heapUsage` for that heap. Use bytes with checked conversion. Start with a reserve of `max(512 MiB, 5% of limiting headroom)` separate from modeled scratch; validate and document against task 10.
- [ ] **Implement policy:** Reuse model geometry and actual KV/state/history calculations, account for offloaded PLE cache, host embeddings once, draft/projector, both stages, pinned scales and pending scratch. Compare build and run peaks, not their sum. Inspect existing v2 first; otherwise use task 2 to cost pinned/inline/compact variants, including temp space, retaining current low-disk and explicit layout rules. Never re-layout a valid cache. Use task 3 for viable minimum and actual bytes. Preserve requested features, reject unsupported combinations; reduce only automatic extras in approved order. Choose direct candidate only for oversized bundled integrated Intel B390 (local PCI `8086:b082`, confirm Vulkan identity), subject to tasks 7 and 10.
- [ ] **Green:** `ct -p model --lib moe_linux && ct -p vk --lib`; show equal measured and fixture headroom under a nested `systemd-run --user --scope` limit within sampling variation. No file creation during planning.
- [ ] **Commit:** `feat(model): plan Linux UMA residency and optional features from available memory`.

### Task 5: Use that decision in every supported entry point

**Files:** `crates/model/src/{moe_stream,moe_stream/linux,qwen4_gpu,qwen35_gpu}.rs`, `crates/serve/src/lib.rs`, `crates/cli/src/{main,budget,probe,catalog,bin/perf_qwen4}.rs`, `crates/cli/tests/budget.rs`, `crates/serve/tests/moe_streaming_http.rs`.

**Interfaces:** `open_planned_sidecar(g: &Gguf, plan: &LoadPlan) -> Result<Sidecar>`; `LoadPlan::recheck(&mut self, remaining: u64, pending_non_pool: u64) -> Result<()>`. Share sibling resolution with `info` via `serve::plan_vulkan_moe(g: &Gguf, gpu: &Gpu, request: &LoadRequest) -> Result<LoadPlan>`. Keep existing public constructors; add planned variants taking the same arguments plus `&LoadPlan` and pass the budget down to `ModelMoeStreamer` without setting process-global flags.

- [ ] **Red:** `intel_uma_streaming_estimate` expects `FitStatus::StreamingMoe` for eligible oversized Q8 on integrated Intel only, not discrete Arc, dense or CUDA. `moe_entrypoint_agreement` checks same-input selection and `assert!(!gguf_path.with_extension("qsc").exists())` on streaming, no sidecar on refusal, `info` omissions and `/v1/models` vision accuracy. Run `ct -p lunatic-local --lib --test budget && stream_tests`.
- [ ] **Implement:** Parse overrides strictly, preserve explicit vs automatic `--n-draft`, `--no-draft`, `--mmproj` and `--no-mmproj`. Defer target v1/v2 creation until backend selection in `Engine::open_with_all_opts`; ensure library callers can build the chosen sidecar. Keep mixed-build CUDA and non-target prebuild behavior. `info` performs the same dry run even when the old `b.warn` is false. Use identical policy in Vulkan `perf_qwen4` without HTTP-only features. Label `probe` estimates and bound integrated MoE rows using current headroom; update existing catalog notes, not supported model IDs.
- [ ] **Enforce:** Prevent rediscovery of omitted drafts/projectors. Cap Qwen4 bank growth and Qwen35 history by the selected budget, not the mapped file length. After building and before pool allocation recheck only still-pending bytes, shrinking only automatic surplus or failing with required/available bytes and suggested flags. Log actual bytes, groups, layout and mode. Verify no double count of trunk already allocated: `moe_recheck` with 4 GiB remaining after trunk and 1 GiB pending non-pool must cap a previously larger automatic pool at 3 GiB before slot rounding, not charge trunk again. The same 4 GiB explicit pool must fail.
- [ ] **Green:** Repeat red commands; `cargo check --locked -p lunatic-local --no-default-features --features cpu` and `cargo build --release --locked --bin lunatic-local --bin perf_qwen4`. Check resident, streaming and refusal without side effects from `info`.
- [ ] **Commit:** `feat(serve): share Linux MoE selection with info, probe and perf_qwen4`.

### Task 6: Make reservations, completions and shutdown safe before adding concurrency

**Files:** `crates/moe-cache/src/pool.rs`, `crates/model/src/{moe_stream,qwen4_gpu,qwen35_gpu,qwen4_prefill,qwen35_prefill}.rs`, `crates/model/tests/moe_streaming_parity.rs`.

**Interfaces:** Keep `resolve_layer_guarded` and `DecodeM1Plan`; associate each pending fill with group, slot, owner and reservation generation. Change `wait_io_ticket(&mut self, tk: MoeIoTicket) -> Result<()>` to finalize pool reservations only on success; `drain_stage_inflight(&mut self) -> Result<()>`, `shutdown(&mut self) -> Result<()>` are exhaustive and idempotent. Profile flush drains but does not close a live engine.

- [ ] **Red:** `guarded_batch_is_atomic` requests two distinct misses with one eligible victim; `assert!(result.is_err()); assert_eq!(pool.lookup_only(layer, first), None);` check old owners too. `moe_pending` cases: duplicate demand joins pending prediction, stale completion rejected, maximum-width demand while prefetching, truncated compact shard, early drop and repeated shutdown. Run `ct -p moe-cache && ct -p model --lib moe_pending`.
- [ ] **Implement:** Preflight distinct victims without mutating the cache. Reserve demand capacity per group, skip over-budget predictions and retry demand after writers finish, not partial allocation. Publish residency only after successful waits, including `submit_pool_misses_async`, warm-up and partial gate/up. Keep mask writes on the model thread at GPU-safe boundaries. Validate compact shard/offset arithmetic; propagate `SlotProjGroup` failures to all waiters rather than ignoring `exec_direct_tasks_aligned`. A failed state must never satisfy a numeric ready comparison.
- [ ] **Drain:** Preserve the first error while reaping every flight, including local stage tickets on early return. Poison unusable state until reload. Stop and join compact workers on errors, partial construction and teardown. Ensure both models release the streamer before `keep`, including constructor failure paths. Propagate drain failures at both prefill callers; don't count rejected verification tokens.
- [ ] **Green:** Repeat red commands and `stream_tests`; exercise cancellation during pending reads with a bounded timeout. Verify no false ready bit, orphan worker or changed profile semantics.
- [ ] **Commit:** `fix(moe): make fills transactional and drain readers before releasing slots`.

### Task 7: Import only compatible host storage

**Files:** `crates/vk/src/{device,pipe}.rs`, `crates/vk/tests/probe.rs`, `crates/kernels/tests/moe_strided_slots.rs`.

**Interfaces:** `Gpu::alloc_imported_expert(&self, size: u64) -> Result<Buf>`; an owned, aligned backing retained by parent, subviews and I/O leases. Keep ordinary `alloc`, `alloc_readback` and borrowed import distinct. `Buf::is_imported_expert(&self) -> bool` identifies eligible destinations.

- [ ] **Red:** `imported_expert_reuse` writes different patterns twice into one allocation and verifies every word via GPU compute/readback, including the last word. Negative control: mutate one word and assert mismatch. Unit-test unsupported extensions, incompatible memory masks, dedicated-only requirements, rounding overflow and failed bind cleanup. Run `ct -p vk --lib` and `ct -p vk --test probe imported_expert_reuse -- --ignored --nocapture`.
- [ ] **Implement:** Enable `VK_EXT_external_memory_host` conditionally. Check external storage usage, importable flags, allocation requirements and compatible host-pointer bits intersected with coherent, visible memory; satisfy dedicated requirements or fall back. Use stable anonymous pages aligned to both Vulkan and filesystem needs. Own cleanup through failure and after GPU memory release; never call `unmap_memory` on an imported host pointer. Count actual allocated bytes once. No changes to unrelated buffers' hot path.
- [ ] **Green:** Repeat red commands on B390; verify fallback separately and run `ct -p kernels --test moe_strided_slots -- --nocapture`.
- [ ] **Commit:** `feat(vk): own aligned coherent host imports for expert buffers`.

### Task 8: Bounded four-reader bundle I/O

**Files:** Create `crates/vk/src/expert_io.rs`; modify `crates/vk/src/{lib,device,pipe}.rs`, `crates/model/src/moe_stream.rs`, `crates/moe-cache/src/lib.rs`, `crates/kernels/tests/moe_strided_slots.rs`.

**Interfaces:** `Gpu::open_bundle_io(&self, file: &File, direct: bool) -> Result<GpuExpertIo>`; retain existing `submit_reads`, `is_ready`, `wait` and synchronous zero-ticket convention. Add `GpuExpertIo::shutdown(&mut self) -> Result<()>`. Use existing `LbaIoOp` and `GpuIoTicket`, not a second I/O trait.

- [ ] **Red:** `expert_io` unit tests cover priority under saturation, overlap within/across batches and subviews, invalid ranges, interruption, truncation, unsupported direct reads after a partial transfer, worker failure, duplicate waits and join on drop. `cold_bundle_import` asserts GPU bytes equal independent file reads and `assert_eq!(resident_pages_after, 0)` for a verified cold, uncompressed disposable Btrfs file. Run `ct -p vk --lib expert_io` and `ct -p kernels --test moe_strided_slots cold_bundle_import -- --ignored --nocapture` on a disk-backed temp directory; ordinary mapped reads are the negative control.
- [ ] **Implement:** Four persistent workers for the direct fast path only. Reopen the inspected inode via `/proc/self/fd` with `O_DIRECT`, retain a buffered handle and check identity. Use bounded urgent/prediction queues, monotonic tickets and range leases tied to backing ownership. Block producers only on worker-released capacity; chunk prewarm into bounded windows, reap completed tickets and promote a queued prediction on demand. Split batches not individual experts; merge only checked, doubly contiguous spans. No raw outstanding mutable slices accessible through safe APIs: enforce exclusive access or isolate the unsafe contract at the streamer boundary.
- [ ] **Fallback:** On incompatible open/import/alignment or unsupported direct read, log once and retry the entire affected range buffered on the same inode. Do not hide EOF or genuine I/O errors. Finish or fail every ticket even on panic, cancellation or partial spawn. Select normal allocations and synchronous reads for incompatible devices. Hook the plan to pool and stage creation together; keep the automatic direct allowlist closed until task 10, testing the candidate via internal test configuration. Correct the obsolete `READ_FIXED` comment.
- [ ] **Green:** Repeat red commands and `stream_tests`; check page residency separately from throughput and validate the unsupported path without requiring a direct-capable disk on CI.
- [ ] **Commit:** `feat(vk): stream expert bundles with bounded priority pread workers`.

### Task 9: Overlap actual Vulkan work with reads

**Files:** `crates/vk/src/{lib,device,pipe}.rs`, `crates/vk/tests/probe.rs`, `crates/model/src/{moe_stream,qwen4_gpu,qwen35_gpu,qwen4_prefill,qwen35_prefill}.rs`, `crates/model/tests/moe_streaming_parity.rs`.

**Interfaces:** Preserve `submit_recorded_async(&self, rec: &RecordedCmd) -> Result<GpuCmdTicket>`, `run_items_async(&self, items: &[Item]) -> Result<GpuCmdTicket>`, `wait_cmd(&self, ticket: GpuCmdTicket) -> Result<f64>`. Add a scoped pending-work guard in the streamed execution path to wait on all exits.

- [ ] **Red:** `stream_fence_reuse` verifies distinct nonzero tickets, `assert!(gpu.wait_cmd(retired).is_err())` after fence recycling, transient command lifetime and readback visibility. `moe_stage_wrap` forces ≥3 chunks with a delayed consumer; assert `finish_gpu_A < start_refill_A` and `start_read_B < finish_gpu_A` using ordered events, not timing thresholds. Test a failed submit and cancellation after submit. Run `ct -p vk --test probe stream_fence_reuse -- --nocapture` and `ct -p model --test moe_streaming_parity -- --nocapture --test-threads=1`.
- [ ] **Implement:** Issue real queue submissions using reusable fences and generation-checked ticket slots. Retain recorded/transient command ownership until retirement; prevent resubmitting a pending command. Wait/reset only the selected fence, including initial bridges, verify branches and streamed prefill tails currently calling synchronous helpers. Preserve inter-command compute/transfer dependencies and host readback barriers. No `queue_wait_idle` in the streaming loop. Keep unrelated submissions unchanged.
- [ ] **Order:** Track the GPU reader of each stage and the shared tile table. Launch hit work during reads; wait before rewriting IDs, masks or the table. Issue the next stage read only after its own previous GPU consumer finishes. Retire shared tickets exactly once. Drain commands before model resources on every exit. Keep Qwen4's verify and Qwen35's pipelined verify semantics distinct.
- [ ] **Green:** Repeat red commands and `stream_tests`. Check an actual delayed-read overlap trace, forced staging, warm profiles and resident parity. Cover segmented sequential parity `<1e-3`, existing stricter tolerances, exact reversal, immutable prefixes across sub-batches, empty prefix/suffix, singleton, context overflow and subsequent shared/broken-prefix chat. Exercise both engines with `LUNATIC_MOE_FORCE_FULL_PF=1` and a fixture large enough to reuse both stages. Preserve frame clearing and sequential fallback.
- [ ] **Commit:** `feat(vk): overlap streamed MoE computation and I/O with guarded fences`.

### Task 10: Qualify the B390 default and publish limits

**Files:** Create `scripts/bench_moe_b390.py`; update `crates/model/src/moe_stream/linux.rs`, `README.md`, `docs/BENCHMARKS.md`.

**Interfaces:** `python3 scripts/bench_moe_b390.py --baseline PATH --candidate PATH --model GGUF --cache-mb N --runs 3` compares production builds on one layout. Reuse the repository's loopback benchmark conventions and Python standard library. Accept `--self-test` and `--auto` (omit force/cache flags). Do not depend on ignored spike artifacts in CI.

- [ ] **Red:** `--self-test` must reject mismatched completions, a missing streaming header, a skipped mandatory case and an unsafe requested budget. Test the candidate with the intended B390 allowlist locally before committing the default. Compare with unmodified `c30cd85` and the new buffered build to distinguish path effects.
- [ ] **Measure:** Build release binaries, run `--version`, `probe --ctx 1024 --json` and `info` with matching flags before serving. For each eligible run start one loopback server, poll `/v1/models`, compare greedy text and token counts, then SIGTERM and check exit. Use `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0` per 512 MiB server; `--ctx 1024 --slots 1 --no-draft --no-mmproj --no-moe-profile`, temperature 0 and reasoning off. Capture process and cgroup peaks, DRM residency, OOM/swap, host swap deltas, physical reads, logical counters, TTFT and post-first-token rate. Cold and repeated warm trials must use identical output and cache state; evict only disposable test-file pages, never global caches. Report first build separately.
- [ ] **Matrix:** Use Qwen3.6-35B Q8_0 and Qwen4 Mix-33G in separate compact/bundled directories. Locally `target/b390-stream.ZOl99q/{stock,bundle,mix}` and `models/Qwen3.6-35B-Q8` may be reused if valid; otherwise use isolated fixtures. Verify actual sidecar layout, not the creation variable. For the 512 MiB baseline compare two capital-city prompts (Paris/Tokyo), then `Explain why the sky looks blue in three sentences.` capped at 32 output tokens. Run automatic selection and 4096/8192/12288/16384 MiB sweeps in appropriately sized scopes, only when safe. Never run stock with a pool exceeding its descriptor range; compare larger candidate caches to the known-safe 512 MiB stock output, not stock throughput at an invalid size. Require one real >4 GiB partitioned pool with multiple groups, or mark qualification blocked. Log unsafe skips, never force allocation. Qwen4 Mix is not Qwen4 Q8.
- [ ] **Decide:** Compare medians and spread across at least three matched cold and warm runs. Block on wrong output, hangs, unsafe reuse, OOM, test-scope swap or unverified overlap. Investigate regressions; retain buffered default if warm latency regresses outside noise without reducing memory pressure. Otherwise enable only validated oversized B390 bundled loads, rerun acceptance with the final build and document reproducible results, omissions, disk/traffic trade-offs and limits.
- [ ] **Final gates:** `cargo test --locked -j 4`, `stream_tests`, `cargo check --workspace --tests --locked --features vulkan`, `git diff --check`; on macOS `cargo check --workspace --tests --locked --features metal`. Report unavailable hardware, failures and skipped branches separately. No claim of broader GPU validation.
- [ ] **Commit:** `perf(moe): qualify Linux B390 streaming policy and document measured limits`.
