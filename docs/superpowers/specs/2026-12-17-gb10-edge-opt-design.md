# NVIDIA DGX Spark (`GB10`, `sm_121a`) Physical-Edge CUDA Optimization Design

## Intent & Why

Baseline `feat/gb10-cuda` matches `origin/pr-46` bit-for-bit across all 4 CUDA model families on NVIDIA DGX Spark (`GB10`, `48 SMs`, `121.7 GiB` unified LPDDR5x @ `~243–273 GB/s`), reaching 62–81% of physical DRAM bandwidth on plain `M=1` decode. Pushing GB10 to its physical silicon ceiling requires eliminating the four remaining CPU/DRAM bottlenecks exposed by live hardware profiling:

1. **Containerized cgroup v2 UMA starvation:** Docker/Vast.ai containers set a numeric `/sys/fs/cgroup/memory.max` (e.g. `116.8 GiB`), causing `parse_unbounded_cgroup_v2` to fall back to `cuMemGetInfo` `MemFree` (`~4–14 GiB` once checkpoints fill Linux page cache) and over-allocating if a container limit is smaller than host `MemFree`.
2. **CPU `mmap` staging of Qwen4's `20.5B` Engram PLE table:** `Qwen4Cuda` hashes and gathers `16 × 128` PLE rows on the CPU every round (`fill_ple_host_seq`) and calls `stream.synchronize()` between prefill chunks, causing cold page-fault stalls (`93.8 → 174.7 tok/s`) despite `~80 GiB` of idle unified RAM on GB10.
3. **Inkling-2 `T > 0` fallback to `M=1` + `800 KB/tok` `DtoH` logits copy & static-only DFlash2 shortlist:** `InklingCuda` disables `DSpark` and `Inco DFlash2` whenever `temperature > 0` (`101.5 → 44.4 tok/s`) and never feeds prompt/generated tokens into `InklingDraft::DFlash2`'s `4,096`-row dynamic shortlist.
4. **Unscreened `475 MB` `Flint` `Q6_K` LM head & `M=1`-only CUDA decode on `Qwen3.5/3.6` and `Flint`:** `FlintCuda` reads the full `Q6_K` `output.weight` every step instead of `Q6KP` 4-bit upper-bound screening, and neither `Qwen35Cuda` (when `nextn == 0`) nor `FlintCuda` wires `model::burst_draft::{ShadowBurstDrafter, SpecGovernor}` or OpenAI `"prediction"` `BurstEdit` multi-token verification on CUDA.

## Goals, Non-Goals & Constraints

- **Goals:** Maximize single-user (`c=1`) `T >= 0` serving throughput, cold-start consistency, and containerized UMA budget accuracy across Qwen4, Inkling-2, Qwen3.5/3.6, and Flint on `GB10` (`sm_121a`) without any loss of mathematical exactness (`100%` greedy and seeded-sampling parity vs `M=1`).
- **Non-Goals / Anti-Goals:** No approximate/lossy kernel shortcuts by default, no new external dependencies, no edits to `crates/vk/*`, `crates/model/src/sample.rs`, or `.github/workflows/release.yml`, and no CUDA vision/video bloat.
- **Constraints:** Zero `cuBLAS`/`NCCL`/`libcudart` linkage; `0` `ptxas` stack spills on new hot kernels; `0` `compute-sanitizer` errors; Vast.ai `GB10` instance destroyed immediately after verification and A/B benchmarks are retrieved.

## Approaches Considered

1. **Selected — Multi-token arithmetic intensity + UMA device-resident PLE + `Q6KP` head screening + cgroup v2 reclaimable headroom:** Attacks the four measured 1.2×–2.5× bottlenecks directly using existing `ink2_sample_rows_f32`, `QscLinear::enable_q6kp_screen`, and `model::burst_draft` primitives plus one small `q4_ple_ngram_gather_dev` kernel.
2. **Rejected — Micro-tuning `M=1` NVFP4/IQ4_XS GEMV warps only:** Already at 62–81% of GB10's `243.3 GB/s` measured DRAM ceiling; cannot exceed `<1.25×` even at 100% theoretical bus saturation.
3. **Rejected — Requiring external neural draft checkpoints for `Qwen3.6` and `Flint`:** Adds multi-GB downloads and fails when users pass standalone GGUFs, whereas `Q6KP` + `ShadowBurstDrafter` / `"prediction"` `BurstEdit` requires zero extra files.

## Design Summary

1. **Cgroup v2 Reclaimable-Cache Headroom (`crates/cuda/src/host.rs`, `crates/cuda/src/runtime.rs`):** Add `cgroup_v2_available_memory(cgroup_text, root) -> Option<usize>` walking every ancestor cgroup directory; numeric `memory.max` levels contribute `max - (memory.current - (inactive_file + slab_reclaimable))` (failing closed to `None` if `memory.current` is missing). On integrated `Sm::Sm121a`, `Context::memory_for_slots()` returns `min(total, MemAvailable, cgroup_avail)`, safely capping small containers while unlocking `100+ GiB` in full-machine containers with heavy page cache.
2. **Qwen4 Sharded Device PLE Gather & `"prediction"` Suffix Seeding (`crates/cuda/cu/qwen4_hc_ple.cu`, `crates/cuda/src/{params.rs, qwen4_weights.rs, qwen4_runner.rs}`):** When `memory_for_slots() >= ple_bytes + 16 GiB` (`!LUNATIC_NO_DEVICE_PLE`), upload PLE shards into per-shard `DeviceBuffer`s (zero temporary repacking peak) and gather `[m, 2048]` BF16 rows on GPU via `q4_ple_ngram_gather_dev` (preserving exact `eos_token_id` history resets and FP8 LUT scaling, removing CPU `mmap` faults and inter-chunk prefill `stream.synchronize()`). Seed `SuffixTree` with `prediction_tokens` when provided by `serve`.
3. **Inkling-2 `T > 0` Seeded GPU Speculative Verification & Dynamic DFlash2 Shortlist (`crates/cuda/src/runner.rs`, `crates/cli/src/bin/perf_inkling.rs`):** Feed prompt and accepted tokens into `InklingDraft::DFlash2::note_tokens_async`. Add position-seeded on-GPU `ink2_sample_rows_f32` target sampling (`sample_seed(seed, out_idx)`) for both `M=1` and `w <= 16` `DSpark`/`DFlash2` verification rounds so `T > 0` runs at speculative speed with bit-exact parity against seeded `M=1`.
4. **Flint `Q6KP` Screened LM Head + Qwen3.5/3.6 & Flint `ShadowBurstDrafter` (`M <= 4`) (`crates/cuda/src/{flint.rs, qwen35.rs, engine.rs}`, `crates/serve/src/lib.rs`):** Enable `enable_q6kp_screen` + `launch_q6kp_screened_argmax` (`m <= 4`) in `FlintCuda`. Enable `Q35_STATE_SLOTS` on `TP=1` `Qwen35Cuda` even without MTP, add `FlintCuda::verify_batch` (`m in 2..=4` with 3-slot SWA-513 ring save/restore on rejection), and drive greedy `M <= 4` verification from `ShadowBurstDrafter` + `SpecGovernor` (including OpenAI `"prediction"` `BurstEdit` & JSON/diff shadow views plumbed through `serve`).
