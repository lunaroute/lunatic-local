# Apple Silicon Native Metal 4 Backend (`M1–M4` `simdgroup_matrix` / `M5+` `NAX`): Architecture & Benchmark Memorial

## Overview

This document memorializes the architecture, kernel design decisions, negative Apple AGX silicon findings, and verified head-to-head competitor benchmarks on a 10-core Apple M4 (`MTLGPUFamilyApple9`, 16 GiB UMA, `96.4 GB/s` measured streaming DRAM ceiling, `3.584 TFLOPS/s` FP32/FP16 matrix ceiling, macOS 26.6.2) for `lunatic-local`'s native **Metal 4** backend across all supported architectures (`qwen35`, `qwen4exp`, `inkling2_loop`, `flint`, `mmproj` ViT vision, Prompt-Lookup `--lookup`, and `DFlash + Weaver` 2-branch block-diffusion speculative decoding).

---

## 1. Key Architectural Breakthroughs (What Won on Apple Silicon Metal 4)

### 1.1 Native Metal 4 Runtime Behind `crates/vk` (`crates/vk/objc/{metal_rt.h,metal_rt.mm}`, `crates/vk/src/metal.rs`)
- Implemented a native Objective-C++ **Metal 4** runtime (`MTL4CommandQueue`, `MTL4CommandBuffer`, `MTL4CommandAllocator`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLResidencySet`, and opt-in `MTLIndirectCommandBuffer` via `LUNATIC_ICB=1`) matching `vk::{Gpu, Buf, Pipe, Item, RecordedCmd}` on `target_os = "macos"` so all GPU engines share one unified graph layer without MoltenVK translation overhead.
- **Zero-Copy Windowed `.qsc` Imports + Working-Set-Gated Residency**:
  - Enforced 16 KiB Apple VM page alignment (`MAP_SHARED` + `F_RDAHEAD`) in `crates/sidecar/src/{read,write}.rs`.
  - Imported `.qsc` `codes` and `params` slices directly via `newBufferWithBytesNoCopy:` in `<= 4 GiB` page-aligned windows (bypassing Metal's `maxBufferLength = 8.88 GiB` cap on 16 GiB Macs) and gated `MTLResidencySet` wiring on `recommendedMaxWorkingSetSize` so cold MoE experts page cleanly without wired-memory thrashing.
- **Pre-Recorded Static Decode Command Buffers (`RecordedCmd`)**:
  - Pre-records the entire `436`-dispatch `M=1` token graph with intra-pass `MTL4VisibilityOptionNone` compute-to-compute barriers (`0.22 us/dispatch` submission + execution floor across 1,200 chained dispatches).

### 1.2 27 Hand-Written Apple Silicon MSL Shaders (`crates/vk/metal_shaders/`)
- Replaced SPIRV-Cross translation of desktop Vulkan subgroup/CoopMat shaders with 27 native MSL shaders compiled offline/at build time via `xcrun metal -std=metal4.0` (with runtime MSL fallback and M5+ `MetalPerformancePrimitives` `mpp::tensor_ops::matmul2d` NAX dispatch hooks).
- **Universal Bank-Conflict-Free `SB_STRIDE = 17` Shared `half2` Activation Cache (`gemv_l4t.metal`, `gemv_kq.metal`, `gemv_iq3.metal`)**:
  - `threadgroup half2 sh_af[128 * 17]` (`gcd(17, 32) == 1`, `< 10.7 KiB` SLM -> **3 staggered WGs/core** on M4) supports arbitrary `K` (including `ffn_down` `K = 9,216`) and `M = 1..8`, reaching **`96.2 GB/s` (`99.8%` of M4's physical `96.4 GB/s` streaming ceiling)** end-to-end on `Qwen3.5-4B-IQ4_XS`.
- **Decode Graph Fusion (`508 -> 436` dispatches/token)**:
  - `ADD_RMS_NORM_QUANT` (`op = 23`), `M1_ATTN_PREP_KV` (`op = 31`: single-dispatch `UNSPLIT + Q_NORM + K_NORM + partial RoPE + KV_APPEND`), `CONV_AB` (`op = 32`: fused GDN `CONV + ALPHA_BETA`), `ATTEND_SIGMUL_QUANT` (`op = 3`: fused `hd = 256` online-softmax output + `sigmoid(gate)` + in-register Q8 quant), and 4-way row-split `deltarule.metal` (`128` WGs across 10 GPU cores), cutting small-op overhead to **`3.0–3.2 ms/tok`**.

### 1.3 Hardware `simdgroup_matrix` Prefill & Zero-Copy Fused `ffn_gate + ffn_up` (`qwen4_mm.metal`, `qwen4_gdn_chunk.metal`, `attn.metal`)
- **`STRIDE_H = 32` (`8,192 B` exact SLM = 4 staggered WGs/core = 16 simdgroups/core)** on `64×64` tiles with vectorized `half2` `fma` weight dequantization, `simdgroup_float8x8` accumulation, and direct zero-SLM `simdgroup_half8x8` interior tile stores (`OUT_MODE == 1`), sustaining **`3.30 TFLOPS/s` (`92.2%` of M4's physical `3.584 TFLOPS/s` clock roof)** end-to-end across 32 layers (`431.01 tok/s` `pp512` on `IQ4_XS`).
- **Zero-Copy Adjacent `.qsc` `ffn_gate + ffn_up` Fusion**: Imports adjacent `ffn_gate` + `ffn_up` `.qsc` streams as a single `18,432 × 2,560` `NoCopy` buffer with strided `PF_SWIGLU_F16`, eliminating 32 kernel launches and `83 MB` of redundant `x_f16` reads per 512-token prefill.
- **Parallel Chunked GDN (`qwen4_gdn_chunk.metal`) + Causal GQA `simdgroup_matrix` FlashAttention (`ATTEND_PREFILL = 2`)**: Bank-conflict-free `C = 32, C_PAD = 33` `(I + A)^{-1}` triangular solver with aliased `sh_scratch` (`26.2 KiB` SLM) and `BQ = 32, BKV = 16, HD = 256` FlashAttention.

### 1.4 3-Tier Speculative Verifier + Native Metal 4 `DFlash + Weaver` Block Diffusion (`crates/model/{qwen35_prefill.rs,dflash_gpu.rs}`)
- **3-Tier Adaptive Verifier (`[n <= 4, n <= 8, n <= 16]`)**:
  - Tier 0 (`n <= 4`): `BM = 4, BN = 4` superblock-coalesced (`256`-weight = `128 B` cache line per 32-lane warp, `2.0 KiB` SLM = `15` WGs/core).
  - Tiers 1 & 2 (`n <= 8`, `n <= 16`): `BM = 32, BN = 8/16, BK = 64, STRIDE_H = 66` (`gcd(33, 32) == 1`, `6.2 KiB` SLM = **4 staggered WGs/core**) with fused 2-sub-block `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_XS` unpacks (`1` `uint2` load unpacks both low and high nibbles = `64` weights!) and **low-VGPR (`<= 28` VGPRs) software-pipelined `k_next` register prefetch** overlapped with 8 K-steps of `simdgroup_multiply_accumulate`.
  - In-register 4-way split `deltarule.metal` `batch_mode` (`save_snap` on first read, `from_snap` 2-barrier parallel replay on partial accept) eliminates `193 MB/step` of `48.3 MB` `Item::Copy` traffic and `qwen4_gdn_chunk` replay overhead.
- **Native Metal 4 `DFlash + Weaver` 2-Branch Tree Speculative Decoder (`DFlashGpu`)**:
  - Zero-barrier GPU target-residual tap packing (`PF_PACK_TAP_F16` at layers `[2, 6, 10, 14, 18, 22, 26, 30]`), 6-layer block-diffusion drafter (`causal` SWA-4096 on layers `0..4` + bidirectional full attention on layer `5`, matching `z-lab/dflash/model.py:404` and achieving higher acceptance than `llama.cpp`), and single-pass `FP16`-logit online-softmax `(top1, p1, top2, p2)` `PF_BATCH_ARGMAX`.
  - **Zero-Cost 2-Branch `Weaver` Tree Verification**: Truncates low-confidence tail guesses (`--p-min 0.26`) to vacate slots inside the *same* `<= 4` / `<= 8` / `<= 16` verify tier for the highest-`p2` top-2 alternate branch across GDN `conv1d`, `deltarule` (zero-VGPR `st4` state swap at `parent_b`), RoPE, and FlashAttention (`7.76 tok/step`, up to `8` Weaver alt-branch hits per generation).
  - **Lossless `57K` LaTeX/Code/BPE Draft LM-Head Shortlist + `512`-Slot Dynamic GPU-to-GPU Ring Overlay + 2-Submit Overlapped Pipeline**: Cuts draft LM-head DRAM traffic by **4.3×** while preserving 100% lossless full-248K target verification, and fuses `[restore_accepted_tree || shortlist_sync || dflash.inject] -> dflash.draft_block` into one Metal 4 command buffer (`inj = 0.00 ms` exposed), reaching **`119.29–120.15 tok/s`**.

### 1.5 Phase 2 (`v0.4.2`): `ReplaySSM`, FP16 GDN State, Unified `Qwen35MetalEngine` Serving, `ShadowBurstDrafter`, `T > 0` Exact Speculative Sampling & `HybridPrefixCache`
- **Zero-Snapshot `ReplaySSM` Read-Only Verify + FP16 GDN Recurrent State Storage (`deltarule.metal`, `qwen4_gdn_chunk.metal`, `elementwise.metal`, `gpu.rs`, `gpu_prefill.rs`)**:
  - `verify_batch_tree` runs `deltarule.metal` with `read_only` (`0x2000_0000`) and holds the Weaver `parent_b` fork `b0..b3` in registers (`0` DRAM writes to `state` or `snap_gdn`, deleting the `48.3 MB` `i_bak_ssm` buffer completely).
  - Post-verify commit runs `PF_GDN_AB_CONV` (`pc.a1 = 3`, `state_only`) + `deltarule.metal` (`0x1000_0000`, `commit_only`) + `DFlash.inject` in a **single 1-barrier concurrent wave** because `conv_spec_bufs` already holds post-conv QKV.
  - Persistent GDN state is stored in **FP16 (`half4` / `simdgroup_half8x8`) with 100% FP32 register math** (`LUNATIC_GDN_F32=1` opt-out), saving **`-72.5 MB` UMA RAM** on `Qwen3.5-4B` (`-226 MB` on `27B`), pushing CLI `DFlash + Weaver` to **`120.15 tok/s`** while matching FP32 `/v1/systemone` calibrated probabilities to **`2e-5` (5 decimal places)**.
  - Fixed a 16-bit `n_tok == 512` bitmask wrap in `attn.metal` `ATTEND_PREFILL` when `l_main == 0` (`(pc.pos >> 16u)` vs `& 0xFFu`).
- **Unified Metal 4 HTTP Serving Engine (`crates/model/src/qwen35_metal.rs`, `crates/serve/src/{lib,http}.rs`)**:
  - Routed macOS `qwen35` in `lunatic-local serve` to `Qwen35MetalEngine` (auto-discovering sibling `*dflash*.gguf` drafters, reporting `"metal4 (dflash+weaver+burst)"` / `"metal4 (burst-lookup)"`, and appending `<think>\n</think>\n\n` on `reasoning_effort = "none"`).
- **`ShadowBurstDrafter` + OpenAI `"prediction"` + Ratio-of-Sums `SpecGovernor` (`crates/model/src/burst_draft.rs`)**:
  - Intrusive O(1) 3-gram hash index (`65,536` buckets) with a **distance-weighted Warm Forward Cursor** (`+16 + (512 - dist)/32` bonus within `512` tokens) so multi-hunk code edits re-lock onto the immediate next unchanged line over distant duplicate boilerplate.
  - Automatic **JSON-escaped (`\"`, `\n`, `\\`) and `+`-prefixed unified-diff shadow tokenizations** isolated by `u32::MAX` sentinels so `write_file` JSON tool calls match raw unescaped prompt code (`101.13 tok/s` e2e HTTP), fused with `DFlash` via HyperQwen's `NSTRONG / AGREE` rule (pure chain on lookup overrides while still injecting accepted taps into `DFlash` KV), and gated in `--no-draft` mode by a **Ratio-of-Sums `SpecGovernor`** (`sum(ms) / sum(tokens)`, `108.93 tok/s` e2e HTTP with `0 MB` draft model).
- **Exact Leviathan/Chen Speculative Rejection Sampling at `temperature > 0` (`crates/model/src/sample.rs`)**:
  - Reads `N <= 16` FP16 verify-logit rows directly from unified shared memory (`logits_spec_f16_row`, `0` host copies) and applies `accept_or_resample_f16` (`min(1, p/q)` + residual `norm(max(p - q, 0))`, verified across 40,000 Monte Carlo trials at `TVD < 0.015`), doubling `T = 0.7` HTTP serving throughput (`34.5 -> 54.5–71.4 tok/s`).
- **Multi-Entry `HybridPrefixCache` (`<= 256 MiB` LRU) + UMA Residency Protections (`qwen35_metal.rs`, `gguf/src/lib.rs`, `serve/src/lib.rs`)**:
  - Snapshots `(tokens, FP16 GDN state, conv_state, full-attn KV, DFlash 6-layer KV, optional final_logits)` at 512-token anchors, pre-`<think>` `<|im_start|>assistant\n` boundaries, prompt ends, and post-generation assistant turn ends (`94.5%` prefix hit on multi-turn agent Turn 2; **`233×–3,791×` faster** warm `/v1/systemone`).
  - Added automatic `madvise(..., MADV_RANDOM)` on `per_layer_token_embd.weight` (Qwen4 PLE) in `Gguf::open`, and **lazy on-first-image `mmproj` registration** (`0 MB` UMA residency on text-only workloads until the first image request arrives).
- **Complete 23-Format Qwen4 Coverage, Multi-Shard Split GGUFs, External `mtp-*.gguf` & M1–M5 Portability (`v0.4.3`)**:
  - Extended `Canonical` / `.qsc` (`CANONICALS[0..23]`, preserving `0..17` binary compatibility) with `Q4_0`, `Q4_1`, `Q5_1`, `IQ1_S`, and `IQ1_M` (`IQ1S_GRID[2048]`), and extended `gemv_id_misc.{metal,comp}`, `qwen4_mm.metal`, and `qwen4_moe_mm.metal` so **all 23 canonical formats** (including mixed `Q4_K`+`Q6_K`, `IQ1_*`..`IQ3_*`, `Q4_0`, and unquantized `BF16`/`F16` 3D routed experts) run natively in both `M=1..8` decode/verify and hardware `simdgroup_matrix` prefill on Apple Silicon.
  - Fixed quantized Layer-1 `ple_key`/`ple_value` decode (`elementwise::QUANT` -> `i_ple_q8`) and `BF16` Hyper-Connection up-projection decode (`Q4_OP_HC_LO_SILU_Q` emitting `i_lo_f32`, raising `M=1` vs `simdgroup_matrix` prefill cosine to **`0.999973`**).
  - Added multi-shard split trunk merging (`-00001-of-0000N.gguf` without duplicating secondary-shard `per_layer_token_embd.weight` into `.qsc`) and automatic sibling/`MTP/` `mtp-*.gguf` discovery.
  - Verified M1 (`MTLGPUFamilyApple7`, `MTLLanguageVersion3_1`, portable bitwise `BF16` with zero native `bfloat` types) through M5 (`MTLGPUFamilyApple10`, `MTLLanguageVersion4_0`, `cT.is_valid_element(i)` in opt-in `LUNATIC_ENABLE_NAX=1` `mpp::tensor_ops::matmul2d`) compilation via `Metal.framework`.

### 1.6 Phase 3: Native Metal 4 Qwen4 `DFlash 2` Block-8 Speculative Decoding, Single-Slot FP16 `ReplaySSM`, Unread Final-Layer Prefill Skip, PLE Dedup/Prefetch & `ds4` UMA Residency Manager
- **Native Metal 4 & Vulkan Qwen4 `DFlash 2` Block-8 Engine (`crates/model/src/qwen4_dflash2_gpu.rs`, `qwen4_ops.{metal,comp}`)**:
  - Auto-discovers sibling or `MTP/dflash-Qwen4-*.gguf` (`general.architecture = "dflash"`, `block_size = 8`, `target_layers = [20, 24, 28, 32, 36]`, `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`, `sliding_window = 2048`), automatically skips loading 1-token `blk.40` MTP (`-1.0 GiB` UMA), and captures target `attn_hc` taps directly into `F16` via `Q4_OP_PACK_TAP_F16` during both `simdgroup_matrix` prefill and `M = 1..8` decode/verify.
  - Pre-records single-submit `cmd_commit_small` (`1..=8` accepted tokens) and `cmd_propose` (`Q4_OP_DF2_INIT_BLOCK` -> 5 layers of `Q4_OP_DF2_CONV` + `Q4_OP_DF2_ATTN_PREP` + `Q4_OP_DF2_ATTN_RING` + `Q4_OP_DF2_SWIGLU_F16` -> `49,152`-row dynamic UMA `lm_head` shortlist (`45,056` static + `4,096` dynamic ring) + `selector_hidden` -> `Q4_OP_DF2_TOPK16`), followed by a `< 15 µs` CPU low-rank bilinear Markov path walk over host-resident `selector_predecessor` / `selector_successor` codebooks (`0 MB` wired GPU memory).
- **Single-Slot FP16 `ReplaySSM` + Shape-Routed `M ∈ {1, 2, 4, 8}` Verify + `ShadowBurstDrafter` + `T > 0` Rejection Sampling on `Qwen4Gpu` (`crates/model/src/qwen4_gpu.rs`)**:
  - Stores all 30 GDN `[128 × 128]` recurrent state matrices in finite-clamped (`[-65504, 65504]`) FP16 with 100% FP32 register math (`60 -> 30 MiB/slot`, `cos = 0.999933–0.999973`) and replaces the `m_cap + 1 = 9`-slot speculative state ring with zero-write read-only verification (`0x2000_0000 | n`) + `< 0.3 ms` pre-recorded `cmd_replay_ssm` state-only commit (`0x5000_0000 | n_kept`), saving **`382 MiB` of UMA RAM** across live state and `PrefixSlot` checkpoints (which also snapshot/restore `DFlash 2`'s `10 MiB` KV rings in `~100 µs`).
  - Unifies `DFlash 2`, `ShadowBurstDrafter` (`BurstEdit` + OpenAI `"prediction"` + JSON/diff shadow views + Ratio-of-Sums `SpecGovernor`), and exact `temperature > 0` Leviathan/Chen rejection sampling (`accept_or_resample_f32`) in `Qwen4Gpu::generate_stream_spec`.
- **Unread Final-Layer (`blk.39`) Middle-Chunk Prefill Skip + PLE Chunk Dedup/Prefetch + `ds4` `MTLResidencySet` Working-Set Manager**:
  - Reorders the final trunk QSA block in `Qwen4Prefill` so `K`/`V`/`idx_k` + KV/indexer cache append finish at `last_layer_kv_done_idx` before `w_q`/FA2/`w_out`/256-expert MoE, allowing middle prefill chunks (`off + chunk_n < prompt.len()`) to skip the unread final-layer tail bit-identically (`cos = 0.999973`).
  - Deduplicates repeated Layer-1 PLE n-gram row gathers within each prefill chunk (`copy_within` in L1 for `>= 64` rows), overlaps next-chunk NVMe `ple.start_prefetch` behind GPU compute, and warns on `exFAT`/`MSDOS` filesystems via `fstatfs`.
  - Slices `.qsc` sidecars exceeding `75%` of `recommendedMaxWorkingSetSize` into `256 MiB` `NoCopy` windows and manages `MTLResidencySet` membership via decayed-hotness working-set eviction (`64 MiB` safety margin below `recommended_ws`) so oversubscribed 35B MoE checkpoints avoid macOS wired-page thrashing.

---

## 2. Negative Apple AGX Silicon Experiments (Measured & Reverted)

| Experiment | Measured Impact on 10-Core Apple M4 | Root Cause on Apple AGX (`Apple9`) |
|---|---|---|
| `simdgroup_half8x8` FP16 accumulation (`F16_ACC = 1`) in `qwen4_mm.metal` | **`~247 tok/s` vs `431 tok/s` `pp512` (`1.74×` slower)** | Apple M4 matrix units execute `simdgroup_float8x8` FP32 accumulate natively at full throughput while `half8x8` accumulation incurs extra conversion/issue penalties; converting to `half8x8` solely at `simdgroup_store` (`OUT_MODE = 1`) captures the 2× DRAM savings at full `3.30 TFLOPS/s` |
| Software-pipelined register prefetch on `64×64, WG=128` (`RM8=4, CN8=4`) | `pp512`: `1,204.5 ms -> 1,231.3 ms` (`-9 tok/s`) | `16` `float8x8` tiles (`32` acc VGPRs + `16` operand VGPRs) + `20` prefetch VGPRs = `68 > 64` VGPRs/thread, crossing M4's `24,576`-VGPR/core threshold (`384 * 64`) and dropping occupancy from `3` WGs/core to `2` WGs/core (whereas on `32×16` `RM8=2, CN8=1` = `4` acc VGPRs, prefetch stayed `< 28` VGPRs at `4` WGs/core and won!) |
| `WG = 512` (`16` simdgroups, `1` WG/head) in `qwen4_gdn_chunk.metal` | `2,869 us/layer -> 4,112 us/layer` | `512` threads × `> 48` VGPRs exceeded `24,576` VGPRs/core and spilled registers, whereas `WG = 256` (`gy = 2`) had zero spills |
| `C = 16` (`12.6 KiB` SLM = `2` WGs/core, `4` `band_j` passes) in `qwen4_gdn_chunk.metal` | `2,869 us/layer -> 3,179 us/layer` | `W * S_T + Q * S_T` (`O(N * D^2)`) dominates GDN; `C = 16` required 4 `sh_s16` passes per 16 tokens vs 2 `sh_s32` passes per 32 tokens (`4×` more shared-memory roundtrips) |
| `simd_shuffle(lut_lane, nibble)` for `IQ4NL_MM[16]` in `qwen4_mm.metal` | `pp512`: `425.9 -> 379.9 tok/s` | AGX constant cache broadcasts small `constant half[16]` tables on the LSU port without stalling the ALU/shuffle execution pipe |
| Unpadded `STRIDE_H = 64` at `BK = 64` | `8`-way shared-memory bank conflict on transposed `simdgroup_load(mb, ..., true)` | `64` halfs = `128 B` = exact `32` 4-byte banks (`gcd(32, 32) = 32`); padding to `STRIDE_H = 66` (`33` banks, `gcd(33, 32) = 1`, `6,336 B <= 8,192 B`) eliminated bank conflicts while keeping `4` WGs/core |
| Dynamic runtime loop `for (t = 0; t < n_tok; ++t) acc[t] += ...` on `float acc[16]` | `verify`: `72 ms -> 289 ms` (`4×` slower) | Indexing a `thread` array by a runtime bound spilled `acc[16]` to device stack memory; `#pragma unroll for (t = 0; t < BN; ++t)` kept accumulators in VGPRs |
| Chopping full-tier DFlash v1 tail drafts (`15 -> 13`) using marginal `prod(p1)` survival | `CODE_256`: `95.35 -> 88.15 tok/s` (`46 -> 49` steps) | DFlash v1 predicts slots independently in parallel (unconditional marginals, not Markov conditionals), so `prod(p1)` severely underestimates joint survival of correlated syntax tokens; keeping all `p1 >= p_min` tokens and only placing Weaver branches in free tier slack preserved `95.35 tok/s` |
| In-place 2-bit `qh` interval screen on tied `Q6_K` `token_embd` (`predict-confirm-kill`) | `0%` vocabulary pruning (`±45` logit bound vs `~25` logit spread) | Unlike `Q8_0` `hi4` (`±7.5 / 127 = 5.9%` of scale), `Q6_K`'s 2-bit `qh` leaves `ql in [0, 15]` (`±7.5 / 32 = 23.4%` of scale); spending `256 MiB` UMA on `HybridPrefixCache` instead of a `+350 MB` 4-bit screen copy yielded `3.7×–3,791×` serving speedups |

---

## 3. Verified 10-Core Apple M4 Competitor Benchmarks (`Qwen3.5-4B`)

### 3.1 `pp512` Prompt Prefill & Plain `M=1` Decode (`436` dispatches/tok)

| Checkpoint | `lunatic-local` (Metal 4) | `llama.cpp` (Metal) | `Ollama 0.40.21` | `mistral.rs v0.9.5` | `mlx-lm 0.32.2` *(safetensors)* |
|---|---|---|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` (`pp512` / `tg`) | **`425.6 tok/s`** / **`33.91–34.81 tok/s`** | `392.7` / `32.25` | `312.0` / `31.86` | `358.4` / `30.60` | — |
| `Qwen3.5-4B-IQ4_XS.gguf` (`pp512` / `tg`) | **`430.5–431.0 tok/s`** / **`37.35–39.02 tok/s`** (`96.2 GB/s`, `99.8%` ceiling) | `406.9` / `35.73` | `368.9` / `35.50` | *(unsupported)* | `428.6` / `38.88` *(MLX-4bit)* |
| `Qwen3.5-4B-UD-IQ3_XXS.gguf` (`pp512` / `tg`) | **`418.4–418.6 tok/s`** / **`41.15–43.25 tok/s`** | `408.4` / `38.06` | `357.5` / `37.66` | *(unsupported)* | `430.5` / `47.41` *(MLX-3bit, 3-bit emb)* |

### 3.2 Lossless Speculative Decoding (`--lookup` & Native Metal 4 `DFlash + Weaver`)

| Workload | `lunatic-local` (Metal 4, GGUF) | `llama.cpp` (`llama-lookup` / `llama-cli -md`) | `uzu 0.7.7` *(mirai-m:4)* |
|---|---|---|---|
| **Code Refactor (`--lookup`, `IQ4_XS` / `Q4_K_M`, 96 tok)** | **`114.3–142.8 tok/s`** / **`106.6–119.8 tok/s`** *(up to `209.0 tok/s` burst)* | `99.1–103.5` / `76.1–88.2 tok/s` | — |
| **Open-Ended Math (`--dflash` + Weaver, 256 tok)** | **`117.87–120.15 tok/s`** (`IQ4_XS`, `7.76 tok/step`, `-72.5 MB` RAM) / **`104.61 tok/s`** (`Q4_K_M`) | `67.1–67.8 tok/s` *(+77%)* | `108.8–113.1 tok/s` *(uzu 0.7.11 fails on macOS 26)* |
| **Open-Ended Python Code (`--dflash` + Weaver, 256 / 512 tok)** | **`94.23–95.35 tok/s`** (`IQ4_XS` 256t) / **`98.85 tok/s`** (`Q4_K_M` 512t) | `67.1 tok/s` *(+42–47%)* | — |
| **Reasoning `<think>` (`--dflash` + Weaver, 128 / 256 tok)** | **`94.90 tok/s`** / **`59.64 tok/s`** | `67.8 tok/s` / `55.2 tok/s` | — |

### 3.3 Live HTTP Serving (`POST /v1/chat/completions` & `POST /v1/systemone`, End-to-End Wall-Clock incl. Prefill)

#### Competitor HTTP Server Head-to-Head (`Qwen3.5-4B` on 10-Core Apple M4)

| Workload (End-to-End HTTP) | `lunatic-local serve` *(Metal 4, `IQ4_XS`)* | `llama-server` *(b12977, `IQ4_XS` + `-md DFlash`)* | `mlx_lm.server` *(0.32.2, `MLX-4bit`)* |
|---|---|---|---|
| **Open-Ended Math (`T = 0`, 192 / 256 tok)** | **`95.48` / `109.48 tok/s`** | `61.12 tok/s` | `30.02 tok/s` |
| **Sampled Code (`T = 0.7, top_p = 0.95`, 192 / 256 tok)** | **`54.48` / `71.40 tok/s`** | `55.07 tok/s` | `29.51 tok/s` |
| **Code Refactor (`BurstEdit` + `prediction`, 200 tok)** | **`105.82–114.96 tok/s`** *(`108.93` w/ `--no-draft`)* | `61.12 tok/s` | `32.89 tok/s` |
| **JSON `write_file` Tool Call (Shadow-View Escape, 212 tok)** | **`101.13 tok/s`** | `~61.1 tok/s` | `~32.9 tok/s` |
| **`POST /v1/systemone` (3-Question Enterprise Ticket)** | **`1,504.8 ms` cold / `5.62–6.96 ms` warm** | *(unsupported)* | *(unsupported)* |

#### `v0.4.1 -> v0.4.2` Per-Checkpoint HTTP Speed Bump (`Qwen3.5-4B`, 192–200 tok End-to-End)

| Checkpoint | Greedy `T = 0` (`v0.4.1 -> v0.4.2`) | Sampled `T = 0.7` (`v0.4.1 -> v0.4.2`) | Code Edit (`v0.4.1 -> v0.4.2`) | `/v1/systemone` Warm (`v0.4.1 -> v0.4.2`) |
|---|---|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` | `31.69 ->` **`78.84 tok/s` (`2.49×`)** | `31.57 ->` **`58.25 tok/s` (`1.85×`)** | `29.73 ->` **`104.73 tok/s` (`3.52×`)** | `1,838.0 ->` **`5.62 ms` (`327×`)** |
| `Qwen3.5-4B-IQ4_XS.gguf` | `34.82 ->` **`95.48 tok/s` (`2.74×`)** | `34.50 ->` **`54.48 tok/s` (`1.58×`)** | `32.19 ->` **`105.82 tok/s` (`3.29×`)** | `1,827.6 ->` **`6.96 ms` (`263×`)** |
| `Qwen3.5-4B-UD-IQ3_XXS.gguf` | `22.38 ->` **`75.36 tok/s` (`3.37×`)** | `26.64 ->` **`64.62 tok/s` (`2.43×`)** | `8.60 ->` **`99.91 tok/s` (`11.62×`)** | `25,137.7 ->` **`6.63 ms` (`3,791×`)** |

---

## 4. Accuracy & Verification Gates
- `cargo test --workspace`: **100% passing (`0` failures, `0` library warnings)** across `quant`, `sidecar`, `gguf`, `tokenizer`, `vk`, `kernels` (`qwen4_mm`, `qwen4_gdn_chunk`, `flint_ops`, `inkling_ops`, `metal_m4_bench`), `model`, `serve`, and `lunatic-local`.
- **100% bit-for-bit lossless greedy parity** verified between plain `M=1` decode, `pp512` prefill, `--lookup`, and `DFlash + Weaver` 2-branch tree speculative decoding against upstream `llama.cpp`.
