# MoE NVMe Expert Streaming & Persistent Routing Profile Design

**Date:** 2026-12-21  
**Primary Target:** macOS Apple Silicon (`aarch64-apple-darwin`, Metal 4 & Metal 3, 16 GiB – 512 GiB UMA)  
**Cross-Platform Targets:** Linux `x86_64` — AMD Strix / RDNA 3.5 UMA Vulkan, Intel Xe2/Xe3 (UMA & Discrete Arc B-series) Vulkan, and NVIDIA CUDA (`sm_86` Ampere / `sm_120a` Blackwell, `TP=1|2`).

---

## 1. Goal & Scope

Enable `lunatic-local` to run sparse Mixture-of-Experts (MoE) models whose total weight footprint exceeds physical RAM / GPU working set (`recommendedMaxWorkingSetSize` on macOS UMA, `DEVICE_LOCAL` heap on Vulkan, or GDDR VRAM + host RAM on CUDA) with minimal decode/prefill throughput loss, bit-exact greedy parity by default, and instant warm restarts:

1. **Always-Pinned Trunk & Routers:** Keep embeddings, norms, token mixers (Attention / GDN / Mamba-2 / DSA / GDP), shared experts (`ffn_*_shexp`), LM head, KV/recurrent caches, and **all layer routing gates (`ffn_gate_inp.weight` + router biases)** permanently wired in GPU memory.
2. **Model-Aware Co-Activated NVMe Streaming (`.qsc` v2):** Repack routed experts on disk so **one expert miss = one contiguous 16 KiB-aligned NVMe DMA read** directly into a pre-wired, fixed-address GPU **Expert Slot Pool** with zero CPU scatter copies and zero OS page-cache (`UBC`) swap pressure.
3. **Dual-Mode Execution (Decode Slot Pool vs. Prefill Sequential Layer Double-Buffer):** Dynamically switch per layer between cached expert slot lookup + cross-layer lookahead DMA (decode & speculative verify) and scan-resistant `ping`/`pong` full-layer sequential streaming (large-batch prefill / wide `eval_logits_batch`).
4. **Persistent Routing Telemetry (`<model>.moe.prof`):** Track live per-`(layer, expert)` decode/prefill usage, router probability mass, decayed recency (`EMA`), and next-MoE-layer co-activations; flush atomically at periodic intervals, on `SIGINT`/`SIGTERM` server shutdown, and on engine `Drop`; and LBA-sort prewarm the hottest expert mix at startup so token #1 begins at steady-state hit rate.
5. **85%+ Shared Cross-Platform Core:** Implement layout, profiling, cache eviction (`W-TinyLFU` + cost-weighted `GDSF`), lookahead scheduling, and prefill crossover once in pure Rust, specializing only `SlotMemory` and `AsyncExpertIo` per OS/GPU backend.

### Non-Goals (Phase 1)
- Streaming dense-only models whose non-MoE trunk + minimum KV cache alone exceed physical wired memory (`Glimmer` Metal 3 streaming in `crates/model/src/glimmer.rs` remains separate).
- Lossy expert dropping by default (approximate tail-expert skipping is strictly opt-in via `--moe-skip-miss-eps`).

---

## 2. Why Naive `mmap` Fails on Modern GPU Paths

1. **Metal 4 Address-Based Residency (`crates/vk/objc/metal_rt.mm:433`):** `lunatic-local`’s Metal 4 path binds raw 64-bit `gpuAddress` pointers in `MTL4ArgumentTable` backed by `MTLResidencySet`. Compute dispatches cannot demand-fault uncommitted SSD pages, and exceeding `recommendedMaxWorkingSetSize` causes `flush_residency_locked()` to drop residency or fail `ensure_imports_resident()`.
2. **macOS Unified Buffer Cache (UBC) Thrashing (`crates/model/src/qwen4.rs:549`):** Demand-paging a 25–200 GiB `mmap` without `F_NOCACHE` fills XNU’s file cache, evicting wired Metal buffers / KV state into macOS compressed swap.
3. **Scattered `.qsc` v1 Expert Layout (`crates/sidecar/src/write.rs:102`):** `.qsc` v1 places all `STREAM_CODES` in the first half of the file and all `STREAM_PARAMS` gigabytes away in the second half across separate 3D tensors (`ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps`). Fetching **one** expert `(l, e)` requires **6 disjoint random NVMe reads** (including unaligned `16–64 KiB` scale slices), wasting `60–75%` of SSD bandwidth.

---

## 3. Storage Layer: `.qsc` v2 Model-Aware Expert Bundles (`crates/sidecar`)

### 3.1 File Alignment & Backwards Compatibility
- Bump `crates/sidecar/src/header.rs` to support reading both `VERSION = 1` (existing dense & small models; never invalidated) and `VERSION = 2` (emitted automatically when building sidecars for MoE architectures or consolidated `NemoChonk` directories).
- Universal bundle alignment: **`BUNDLE_ALIGN = 16_384` bytes (`16 KiB`)**, and internal sub-stream alignment: **`SUB_ALIGN = 256` bytes**.
  - `16 KiB` is an exact multiple of macOS `16 KiB` VM pages (`newBufferWithBytesNoCopy`), APFS `4 KiB` blocks (`F_NOCACHE` / `MTLIOCommandQueue`), and Linux `4 KiB` pages / NVMe logical blocks (`io_uring` + `O_DIRECT`).
  - `256 B` satisfies Metal buffer offset alignment, Vulkan `minStorageBufferOffsetAlignment` across AMD/Intel/NVIDIA, and CUDA 16-byte `uint4` vector loads.

### 3.2 Canonical Per-Expert Bundle Record
In `.qsc` v2, non-expert trunk tensors remain in the standard `[codes | params]` region at the front of the file (imported zero-copy and permanently wired). Routed MoE tensors (`*.ffn_{gate,up,gate_up,down}_exps.weight` or `NemoChonk` `experts_w1`/`w2`) are stored in monotonic layer order (`blk.0 .. blk.{L-1}`) as **`ExpertBundleGroup`s**, where expert `disk_slot = disk_order[l][eid]` occupies one contiguous `bundle_stride`-byte slab (`bundle_stride = align_up(raw_bundle_bytes, 16_384)`):

```text
Offset within slot/bundle (256-byte aligned sub-offsets, total padded to 16 KiB `bundle_stride`):
  +0             : w13_codes   (fused `[gate_e ; up_e]` codes if SwiGLU & same Canonical; `up_e` if 2-proj ReLU²/LatentMoE; `gate_e` if mixed-quant)
  +off_up_c      : up_codes    (present ONLY when SwiGLU `gate_exps.canon != up_exps.canon`; 0 len otherwise)
  +off_dn_c      : down_codes  (`down_e` codes)
  +off_w13_p     : w13_params  (omitted when `params_pinned == true`)
  +off_up_p      : up_params   (omitted when `params_pinned == true` or fused)
  +off_dn_p      : down_params (omitted when `params_pinned == true`)
```

```rust
#[derive(Clone, Debug)]
pub struct ExpertBundleGroup {
    pub layer_idx: u32,
    pub n_experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub kind: BundleProjKind,     // FusedGateUpDown | SplitGateUpDown | TwoProjUpDown
    pub w13_canon: Canonical,
    pub up_canon: Canonical,      // == w13_canon unless SplitGateUpDown
    pub dn_canon: Canonical,
    pub params_pinned: bool,      // true => all scales live in trunk pinned region!
    pub file_off: u64,            // 16 KiB aligned start of expert 0
    pub bundle_stride: u64,       // 16 KiB aligned byte stride per expert
    pub sub_offs: [u32; 6],       // 256 B aligned [w13_c, up_c, dn_c, w13_p, up_p, dn_p]
    pub sub_lens: [u32; 6],
    pub pinned_params_offs: [u64; 3], // file offsets in pinned trunk region when `params_pinned`
    pub disk_order: Vec<u16>,     // logical `eid` -> physical `disk_idx` (`0..E`, identity by default)
}
```

**Unified Zero-Copy Property:** Because each expert bundle on disk has the **exact same `bundle_stride` and `sub_offs` as a slot in the GPU `ExpertSlotPool`**, `.qsc` v2 serves **both** regimes from a single file:
- **Abundant RAM (e.g. 128 GiB Mac running 20 GiB Qwen4):** `newBufferWithBytesNoCopy` imports the entire `n_experts * bundle_stride` group directly (`slot_id == disk_order[eid]`, zero copies, zero extra files).
- **Constrained RAM (e.g. 16–36 GiB Mac):** `MTLIOCommandQueue` / `F_NOCACHE` `pread` / `io_uring` `O_DIRECT` DMAs `bundle_stride` bytes from `file_off + disk_idx * bundle_stride` straight into `pool_buf + slot_id * bundle_stride` in **one single contiguous transfer**.

### 3.3 Model- & Format-Specific Layout Rules

| Model Family | Codebase Engine | Model-Specific `.qsc` v2 & Memory Rules |
|---|---|---|
| **`Qwen4` (`qwen4exp`)** | `Qwen4Gpu`, `Qwen4Cuda` | Fuse `ffn_gate_exps` + `ffn_up_exps` into `[gate_e ; up_e]` whenever formats match (matches `qsc_cuda.rs:2589` and halves Metal/Vulkan MoE dispatches from 2 to 1). Batch-fetch all 40 layers of external Engram PLE rows **before Layer 0** so tiny 2–4 KiB PLE `pread`s never contend with 1.5 MiB expert DMAs. |
| **`Qwen3.5 / 3.6 / 3.8 MoE` (`qwen35moe`)** | `Qwen35Gpu`, `CudaEngine` | Normalize both pre-fused `ffn_gate_up_exps.weight` (`qwen35_gpu.rs:1549`) and split `ffn_gate_exps` + `ffn_up_exps` into identical `FusedGateUpDown` bundles. Convert rare `F32` experts to `BF16` at `.qsc` build time instead of runtime load. |
| **`Nemotron 3 / 3.5 Hybrid` (`nemotron_h_moe`)** | `NemotronHGpu`, `NemotronHRunner` | `TwoProjUpDown` (`up_exps`, `down_exps` ReLU² — no `gate_exps`). Permanently pin `ffn_{up,down}_exps.scale`, `exp_probs_b.bias`, and dense `ffn_latent_{down,up}.weight` in trunk RAM. Target `next_moe_layer[l]` across interleaved Mamba-2 / Attention blocks (`2–3×` wider prefetch window). |
| **`Mistral 5 Nano` (`nemochonk`)** | `NemoChonkMetal`, `NemoChonkCuda` | Build `<nemochonk_dir>/lunatic-experts.qsc` once from the 19 `consolidated-*.safetensors` shards (`nemochonk/weights.rs`), collapsing 512 scattered `MXFP4` expert tensors/layer into `16 KiB`-aligned `[w1_e \| w2_e]` bundles (`~128–288 KiB`) while pinning all `1×32` `UE8M0` scales + `gate_and_down` + `routed_expert_up_proj` in wired RAM. Force coalesced `QD >= 16` batch reads. |
| **`RecursiveSI Flint` (`flint`)** | `FlintGpu`, `CudaEngine` | Layers `0..n_dense` (`flint_gpu.rs:675`) are 100% dense: launch early lookahead prefetch for `blk.{n_dense}` right after `blk.0` to hide first-MoE-layer SSD latency completely. |
| **`Inkling-2-Mini` (`inkling2_loop`)** | `InklingGpu`, `CudaEngine` | Share physical expert slots across loop iterations (`0..n_phys`), while indexing `<model>.moe.prof` hotness and lookahead predictors by `(loop_iter, phys_layer)` so loop pass `k+1` prefetches its distinct routing distribution accurately. |

#### Format-Aware "Pin Scales vs. Bundle Scales" Rule
At `.qsc` v2 build/load time, compute total expert `STREAM_PARAMS` bytes across all layers:
- For compact-scale formats (**`IQ2_XXS`, `IQ3_XXS`, `NVFP4`, `MXFP4`, `Q8_0`, `IQ4_NL`, `IQ4_XS`** where `params <= 6%` of expert bytes, typically `96–450 MiB` total) **or** whenever `free_wired_budget >= 4 * total_expert_params`: set `params_pinned = true` and wire all expert `params` permanently. Only `STREAM_CODES` streams from disk—eliminating scale I/O and keeping `codes` close to exact powers-of-two multiples of `16 KiB`.
- For scale-heavy formats (`Q4_K`, `Q5_K`, `Q6_K`, `IQ3_S`, `~1.5–2.2 GiB` total params) on tight 16 GiB hosts: keep `params_pinned = false` so scales stream inside each expert bundle.

---

## 4. Strided GPU Expert Slot Pool & Zero-Copy Shader Indexing

### 4.1 4-Line 64-Bit Byte-Stride Generalization (All 23 `.qsc` Formats)
In `crates/vk/{metal_shaders,shaders}/gemv_id_misc.{metal,comp}` (and `gemm_misc_moe`, `gemm_nvfp4_moe`, `qwen4_moe_mm`, `nemotron_h_moe_mm`, plus CUDA `qsc_gemv.cu`), add two `u32` fields to push constants (`exp_c_bytes`, `exp_p_bytes`):

```metal
// At top of main0 after resolving `eid` (physical slot_id in streaming mode, logical eid in full-resident mode):
device const uchar* codes_b  = reinterpret_cast<device const uchar*>(codes)  + ulong(eid) * ulong(pc.exp_c_bytes);
device const uchar* params_b = reinterpret_cast<device const uchar*>(params) + ulong(eid) * ulong(pc.exp_p_bytes);
codes  = reinterpret_cast<device const uint*>(codes_b);
params = reinterpret_cast<device const uint*>(params_b);
// Inside all 23 format branches, `total_row` simplifies from `eid * pc.n_rows + row` to `row`!
```
*(In Vulkan SPIR-V GLSL where SSBOs are `uint[]` arrays, `256 B` sub-offset alignment guarantees `(pc.exp_c_bytes & 15) == 0` and `(pc.exp_p_bytes & 15) == 0`, so `uint c_exp_u32 = eid * (pc.exp_c_bytes >> 2u)` and byte helper `uint64_t p_exp_b = uint64_t(eid) * uint64_t(pc.exp_p_bytes)` preserve identical alignment and prevent 32-bit `uint` overflow on `> 4 GiB` pools.)*

- When `params_pinned == true` for layer `l`: bind `params` to `pinned_params_subview[l]`, pass `exp_p_bytes = row_p_bytes * n_rows`, and encode `(phys_slot_id | (logical_eid << 16))` in `ids` (`uint slot_id = raw_id & 0xFFFFu; uint param_id = (pc.pinned_params != 0u) ? (raw_id >> 16u) : slot_id;`) so `codes` indexes the dynamic slot pool (`<= 65,535` slots) while `params` indexes the static pinned table (`0..E-1`) with **zero scale copies**!

### 4.2 Format-Class Cross-Layer Shared Slot Pool
Instead of partitioning fixed `S` slots per layer (which starves high-entropy middle layers and wastes RAM on sharp early/late layers):
- Group all MoE layers sharing identical `PoolClassKey = (bundle_stride, sub_offs)` into a **single shared `MTLBuffer` / `VkBuffer` / `CUdeviceptr`** (`1` pool for uniform quants; `2–3` pools proportionally sized by class byte share for mixed `UD-*` quants).
- Reserve a small transient lock ring of `2 * M_verify_max * K` pin-protected slots so the currently executing layer `l` and in-flight lookahead layer `next_moe[l]` can never evict each other's active experts.
- Every slot buffer is allocated and registered in `MTLResidencySet` **once at engine load**—**zero `MTLResidencySet` mutations or descriptor rebinds during inference**.

---

## 5. Execution Pipeline, Lookahead Prefetch & Prefill Crossover

### 5.1 Startup 30 ms NVMe Micro-Probe
At engine startup (when `total_model_bytes > usable_gpu_working_set`), perform a 30 ms read-only `F_NOCACHE` / `O_DIRECT` probe on `.qsc` measuring:
- `bw_seq_gbps` (`4 × 4 MiB` sequential reads),
- `bw_rand_qd1_gbps` (`16 × bundle_stride` single-flight reads),
- `bw_rand_qd16_gbps` (`32 × bundle_stride` LBA-sorted `QD=16` batch).

Auto-configure from measured physics:
- **Lookahead Horizon `H_moe`:** `1` MoE layer ahead if `bw_rand_qd16_gbps >= 5.0`, `2` MoE layers ahead on slower `1–4 GB/s` SSDs.
- **macOS I/O Dispatch Threshold:** Direct `F_NOCACHE` `pread` when `n_misses == 1` (`~45 µs` syscall latency vs `~75 µs` `MTLIOCommandBuffer` setup); coalesced `MTLIOCommandQueue` hardware DMA batch when `n_misses >= 2` or for async background lookahead.

### 5.2 Fused Bridge Decode / Verify Schedule (`L` Commits Instead of `2L`)
Record `L + 1` static bridge command segments so router readback and MoE slot resolution happen across layer boundaries without doubling command-buffer commits:

```text
cmd_prolog:
  Embed + [Qwen4: batch-fetch all 40 PLE rows] + Mixer(0) + [Router(0) || SharedExp(0) || LookaheadRouter(next_moe[0])]

cmd_bridge[l]  (for MoE layer l, advancing into l_next):
  1. MoE_Compute(l) + MoE_Combine(l)                 [reads `i_exp_ids[l]` populated with physical slot_ids]
  2. Any intervening Dense / Mamba-2 / Attn blocks between l and l_next
  3. Mixer(l_next) + [Router(l_next) || SharedExp(l_next) || LookaheadRouter(next_moe[l_next])]
```

**Per-Bridge Host Loop (`< 5 µs` overhead on cache hits):**
1. Wait on `MTLSharedEvent` / `CUevent` for `cmd_bridge[l-1]` (`wait_shared_event` user-space spin in `metal_rt.mm:326`).
2. Read `router_top_k[l]` (actual top-`K` + weights) and `lookahead_top_k[next_moe[l]]` from shared memory (`<= 128 B`):
   - **Step A (Kick Async Lookahead First):** Filter `lookahead_top_k` (+ top-2 co-activation hints from `moe.prof` if confidence `< 0.6`) against `slot_table`, allocate victim slots via `W-TinyLFU/GDSF`, **sort misses by ascending LBA** (merging adjacent LBAs into single contiguous spans), and submit non-blocking DMA (`MTLIOCommandQueue` / `io_uring`).
   - **Step B (Resolve Current Layer `l`):** Lookup `router_top_k[l]` in `slot_table`. Wait on any in-flight lookahead ticket covering `(l, eid)`; if any unpredicted miss remains, execute synchronous LBA-sorted read.
   - **Step C (Write Physical Slot IDs & Commit):** Write `phys_slot_id` (or `dedup` descriptor for `M ∈ 2..16`) into `i_exp_ids[l]`, record stats for accepted tokens, and commit `cmd_bridge[l]`.

### 5.3 Speculative Decoding Governance in Streaming Mode
- **`BurstEdit` / Prompt-Lookup:** Always active (`0` extra weight memory, highest acceptance rate, amortizes each NVMe read across `4–8` tokens).
- **`DFlash-2`:** Automatically disable wide 16-node draft trees (`LUNATIC_GLIMMER_TREE=0` equivalent) when streaming is active; clamp to linear chain **`M = 4..8`** so rejected low-probability tree branches never pull cold tail experts from SSD.
- **Built-in MoE `MTP` (`Qwen4`, `NemoChonk`, `Nemotron-H`):** Mask the MTP drafter's router logits with `-inf` for non-resident experts (`LUNATIC_MOE_EXACT_MTP=1` opts out). Drafting runs at **100% cache hit (`0` SSD reads)** while target verification remains **100% lossless and exact**.

### 5.4 Dynamic Per-Layer Prefill & `eval_logits_batch` Crossover
For prefill chunks or `/v1/decisions` & `/v1/systemone` segmented `eval_logits_batch` sub-batches (`M > 1`):
1. Run `Mixer(l) + Router(l)` for all `M` tokens and count unique missing experts `N_miss(l)`.
2. Evaluate exact runtime I/O time inequality:
   $$\frac{N_{\text{miss}}(l) \cdot \text{bundle\_stride}(l)}{\text{BW}_{\text{rand}}(\min(N_{\text{miss}}, 16))} > \frac{E \cdot \text{bundle\_stride}(l)}{\text{BW}_{\text{seq}}}$$
3. **Below crossover:** Fetch only the `N_miss(l)` bundles into the transient scratch ring (**do not admit bulk prefill misses into the protected decode SLRU segment** unless seen across multiple windows).
4. **Above crossover:** Stream the entire `E * bundle_stride` layer sequentially into double-buffered `ping`/`pong` layer staging buffers (overlapping `Layer(l+1)` sequential NVMe read with `Layer(l)` grouped WMMA/NAX/IMMA MoE GEMM) while leaving the warm decode `ExpertSlotPool` **100% untouched**!
5. **Segmented `eval_logits_batch` Compliance:** Preserves all 7 `AGENTS.md` Section 5 invariants (`frame[4..8]` zeroing, SWA ring disjointness, tile-shape caps `<= 512` / `<= 511` / `<= 383`, read-only prefix KV/recurrent state).

---

## 6. Cache Admission & Eviction Policy: Warm-Started `W-TinyLFU` + `GDSF`

Pure LRU collapses when `N_slots` approaches `2..3 × L × K`, while static frequency profiles lose up to `37%` hit rate on domain shifts (e.g., switching from Rust coding to French translation). Each format-class `ExpertSlotPool` implements:

1. **Segmented Residency (`20%` Window / `80%` Protected):**
   - New misses enter the Window segment; a second hit promotes them to Protected.
   - A compact `4-bit` Count-Min Sketch (`64 KiB`, halved every `8,192` tokens) gates admission from Window eviction into Protected (`W-TinyLFU`).
2. **Cost-Weighted `GDSF` Victim Score (for mixed-quant `UD-*` checkpoints):**
   $$\text{keep\_score}(l, e) = \bigl(\text{sketch\_freq}(l, e) + \alpha \cdot \text{ema\_hotness}(l, e)\bigr) \times \bigl(0.5 + \text{router\_mass\_ema}(l, e)\bigr) \times \text{bundle\_kib}(l)$$
   Prioritizes both high-probability primary experts and byte-heavy (`Q5_K`/`Q6_K`) experts that cost more NVMe milliseconds on a miss.

---

## 7. Persistent Routing Telemetry & Warm-Start Profile (`<model>.moe.prof`)

### 7.1 Path Resolution
- Single GGUF `/dir/Foo-Q4_K_M.gguf` -> `/dir/Foo-Q4_K_M.gguf.moe.prof`
- Multi-shard GGUF `/dir/Foo-00001-of-00003.gguf` -> `/dir/Foo-00001-of-00003.gguf.moe.prof`
- Consolidated directory `/dir/NemoChonk-Nano-95B` -> `/dir/NemoChonk-Nano-95B/lunatic.moe.prof`
- Override / Read-Only Fallback: `--moe-profile <path>` or `$LUNATIC_MOE_PROFILE_DIR/<hparams_fp_hex>.moe.prof` (automatically used if `open(W_OK)` on the model directory returns `EROFS` / `EACCES`).

### 7.2 Binary Format (`LMOEPROF` v1 — ~240–400 KiB, `< 0.5 ms` Save/Load)
```rust
#[repr(C)]
pub struct MoeProfileHeader {
    pub magic: [u8; 8],              // *b"LMOEPROF"
    pub version: u32,                // 1
    pub flags: u32,                  // bit 0: has_coact_top4, bit 1: looped_phys_layers
    pub hparams_fp: [u8; 32],        // SidecarHeader::hparams_fp (validates arch dims, NOT quant!)
    pub n_logical_layers: u32,       // L (or n_loops * n_phys for Inkling-2)
    pub max_experts: u32,            // E
    pub top_k: u32,                  // K
    pub reserved: u32,
    pub total_decode_tokens: u64,    // exact accepted decode/verify tokens observed
    pub total_prefill_tokens: u64,
    pub updated_unix_ms: u64,
    pub header_crc32c: u32,
    pub body_crc32c: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ExpertStatRecord {        // 24 bytes * (L * E) -> 245,760 B for 40x256
    pub decode_hits: u64,            // accepted decode tokens ONLY (rejected spec drafts excluded!)
    pub prefill_hits: u64,           // tracked separately so 64K prompts don't skew decode mix
    pub ema_hotness: f32,            // macro EMA (half-life = 32,768 decode tokens)
    pub router_mass_ema: f32,        // EMA of router softmax weight w_{l,e}
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CoactTop4 {               // Optional: 16 bytes * (L * E) -> 163,840 B
    pub next_eid: [u16; 4],          // top-4 co-activated experts in `next_moe_layer[l]`
    pub count_q16: [u16; 4],         // decayed conditional co-activation counts
}
```

### 7.3 Budget- & Quant-Independent Warm Start at Load Time
1. Validate `magic`, `version`, `hparams_fp`, `n_logical_layers`, `max_experts`, and `body_crc32c` (on mismatch or corruption, log a warning and start cold without failing model load).
2. Compute warm score per expert:
   $$W(l, e) = \bigl(0.75 \cdot \text{ema\_hotness}(l, e) + 0.20 \cdot \text{norm\_decode\_freq}(l, e) + 0.05 \cdot \text{norm\_prefill\_freq}(l, e)\bigr) \times \text{bundle\_kib}(l)$$
3. Select the top `N_slots` experts for **this run's actual memory budget** (works seamlessly even if `--ctx`, `--slots`, quantization, or host RAM changed since the last run!).
4. **Sort all `N_slots` selected `(file_off, slot_id)` pairs by ascending LBA** and issue sequential multi-MB batch reads (`8 GiB` prewarms in **`~0.6–0.9 s`** on Apple Silicon internal NVMe), seeding both `slot_table` and the `W-TinyLFU` sketch before serving `/v1/models`.

### 7.4 Three Guaranteed Save Triggers (Zero Inference Stalls)
1. **Periodic Dirty-Gated Background Checkpoint:** Every `LUNATIC_MOE_SAVE_TOKENS` (default `4,096` accepted decode tokens) or `LUNATIC_MOE_SAVE_SECS` (default `300 s`) when `dirty_tokens > 0`, snapshot the `~400 KiB` Vec in `< 30 µs` and spawn a background writer: write `<prof>.tmp.<pid>` -> `File::sync_all()` -> `std::fs::rename(&tmp, &prof)`.
2. **Graceful `SIGINT` / `SIGTERM` Shutdown in `crates/serve/src/http.rs`:**
   - Replace the infinite `loop { listener.accept().await? }` in `serve_with_opts` (`http.rs:284`) with `tokio::select!` listening on `tokio::signal::ctrl_c()` and `tokio::signal::unix::signal(SignalKind::terminate())`.
   - On signal, stop accepting new connections, cancel/drain active generation (`CancelOnDrop`), call `engine.flush_moe_profile()`, and drop `SharedEngine` cleanly.
3. **`impl Drop for ExpertStreamer`:** Synchronous atomic flush if `dirty_tokens > 0` (covering `lunatic-local run`, `perf_*` benchmarks, and embedded Rust callers; atomic `dirty_tokens.swap(0)` prevents double-writing after `serve` shutdown).

---

## 8. Platform I/O & Memory Backend Matrix

```rust
pub trait SlotMemory: Send + Sync {
    fn pool_buf(&self) -> &Buf; // or CUdeviceptr wrapper on CUDA
    fn slot_host_ptr(&self, slot_id: u32) -> Option<*mut u8>;
    fn total_slots(&self) -> u32;
    fn bundle_stride(&self) -> usize;
}

pub trait AsyncExpertIo: Send + Sync {
    /// Submit LBA-sorted `(disk_offset, dst_slot_id, byte_len)` transfers.
    fn submit_batch(&self, ops: &[(u64, u32, usize)], high_priority: bool) -> Result<IoTicket>;
    fn is_ready(&self, ticket: IoTicket) -> bool;
    fn wait(&self, ticket: IoTicket) -> Result<()>;
}
```

### 8.1 macOS Apple Silicon (`crates/vk/objc/metal_rt.mm` + `crates/vk/src/metal.rs`)
- **Memory Budget Calculation:**
  $$\text{PoolBudget} = \text{recommendedMaxWorkingSetSize} - \text{PinnedTrunk} - \text{KVAndState} - \text{PrefillPingPong} - 256\text{ MiB}$$
- **Fast Path 1 (`n_ops == 1` sync miss): Uncached `F_NOCACHE` + `F_RDAHEAD=0` `PreadPool`:**
  - Generalizes `PreadPool` in `crates/model/src/qwen4.rs:777`, calling `pread(fd, slot_host_ptr, bundle_stride, disk_off)` directly into the wired `MTLResourceStorageModeShared` slot pointer (`0` bounce copies, `0` UBC page allocations, `~45 µs` latency, plus APFS/exFAT check).
- **Fast Path 2 (`n_ops >= 2` or lookahead prefetch): Native `MTLIOCommandQueue` + `MTLSharedEvent`:**
  - New C FFI in `metal_rt.mm`: `lmtl_io_open(dev, path)`, `lmtl_io_submit(dev, file, dst_buf, ops_ptr, n_ops) -> uint64_t ticket`, `lmtl_io_wait(dev, ticket)`.
  - Uses `MTLIOCommandQueueTypeConcurrent` (`MTLIOPriorityHigh`) + `MTLIOFileHandle` + `MTLSharedEvent` so Apple’s ANS2/ANS3 NVMe DMA controller streams coalesced LBA spans directly into `MTLBuffer`s while GPU compute shaders execute on `MTL4CommandQueue` / `MTLCommandQueue`.

### 8.2 Linux Extension (`crates/expert-io` Linux drivers)
1. **AMD Strix Halo / RDNA 3.5 & Intel Lunar/Panther Lake (UMA Vulkan):**
   - Allocate `VkBuffer` slot pool in `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` UMA memory (or import `posix_memalign(16384)` slabs via `VK_EXT_external_memory_host`, `crates/vk/src/device.rs:484`).
   - Register the mapped slot pool once with `io_uring_register_buffers` and submit LBA-sorted `IORING_OP_READ_FIXED` on an `O_DIRECT` fd—**zero CPU copies from NVMe straight into GPU-executable unified RAM**, paired with the Linux NVMe APST PS0 keepalive (`qwen4.rs:782`).
2. **Intel Arc (`B580`/`B390`) & AMD RDNA Discrete Vulkan (3-Tier):**
   - **Tier 1:** `DEVICE_LOCAL` VRAM `ExpertSlotPool`.
   - **Tier 2:** `HOST_VISIBLE` pinned RAM **Exclusive Victim Cache** (experts evicted from Tier 1 spill to Tier 2 RAM; hits in Tier 2 avoid SSD I/O completely and copy over PCIe Gen4/5 at `25–56 GB/s`!).
   - **Tier 3:** NVMe `.qsc` v2 via `io_uring` `O_DIRECT` -> Tier 2 staging -> async Vulkan `VK_QUEUE_TRANSFER_BIT` copy (or direct ReBAR `DEVICE_LOCAL | HOST_VISIBLE` memcpy for single `M=1` misses).
3. **NVIDIA CUDA (`sm_86` / `sm_120a`, `TP=1|2`, 3-Tier):**
   - **Tier 1:** `cuMemAlloc` VRAM `ExpertSlotPool` (for `TP=2`, `.qsc` v2 stores or slices per-rank `[local_inter, hidden]` sub-bundles so Rank 0 and Rank 1 stream their half-experts independently in lockstep!).
   - **Tier 2:** `cuMemHostAlloc` pinned host RAM exclusive victim cache + dedicated non-blocking `CUstream h2d_stream` synchronized with compute via `cuEventRecord` / `cuStreamWaitEvent`.
   - **Tier 3:** `io_uring` `O_DIRECT` into `cuMemHostAlloc` by default; optional runtime `dlopen("libcufile.so")` (**GPUDirect Storage**) for direct P2P NVMe -> VRAM DMA when `nvidia-fs` is present.

---

## 9. CLI, `info`, `probe`, `catalog` & Telemetry UX

Per the `AGENTS.md` Catalog & Probe Parity rule:
- **`lunatic-local info <model>`:** When `total_bytes > gpu_working_set` **and** `pinned_trunk + kv_state + min_moe_pool <= gpu_working_set`, report **runnable via MoE NVMe Streaming** with exact breakdown:
  `pinned trunk GiB | KV/state GiB | wired expert cache GiB (X.X% of experts, N slots) | streamed from NVMe GiB`.
- **`lunatic-local probe` & `catalog` (`crates/cli/src/{probe.rs,catalog.rs}`):** Add `"streaming_moe": true` and `min_streaming_ram_gb` metadata on MoE presets so 16–64 GiB Macs and 8–24 GiB Linux GPUs surface runnable streamed MoE models (`Qwen4-35B-A3B`, `Qwen3.5-35B-A3B`, `Nemotron-3.5-30B-A3B`, `Nemotron-3.5-Super-120B-A12B`, `NemoChonk-Nano-95B-A7B`).
- **CLI Flags & Env Overrides:**
  - `--moe-stream auto|on|off` (`LUNATIC_MOE_STREAM`, default `auto`: zero overhead when full model fits; activates automatically when full import would exceed working set)
  - `--moe-cache-mb <MiB>` (`LUNATIC_MOE_CACHE_MB`: override auto working-set slot budget, handy for testing streaming on large-RAM machines!)
  - `--moe-profile <path>` / `--no-moe-profile` (`LUNATIC_MOE_PROFILE`)
  - `--moe-skip-miss-eps <f32>` (default `0.0` = bit-exact)
  - `lunatic-local repack <model.gguf> --profile <model.moe.prof>` (optional offline LBA hot/co-activation clustering)
- **HTTP Response Headers:** Add `X-Lunatic-MoE-Hit-Rate` (e.g. `0.874`) and `X-Lunatic-MoE-Read-MiB` on `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` when MoE streaming is active.

---

## 10. Phased Implementation Plan & Verification Criteria

### Phase 1: `.qsc` v2 Bundled Sidecar + `<model>.moe.prof` + macOS Metal Streaming (`Qwen4` & `Qwen3.5-MoE`)
1. `crates/sidecar`: Add `.qsc` v2 `ExpertBundleGroup` writer/reader (keeping v1 100% intact) + format-aware `params_pinned` selection.
2. `crates/moe-cache` (new pure-Rust crate): `ExpertSlotPool` policy (`W-TinyLFU` + `GDSF`), LBA batch coalescer, `MoeProfile` load/prewarm/atomic-save, and 30 ms NVMe micro-probe.
3. `crates/vk`: Add `MTLIOCommandQueue` + `F_NOCACHE` `PreadPool` FFI in `metal_rt.mm` and `exp_c_bytes`/`exp_p_bytes` push-constant stride support in `gemv_id_misc.{metal,comp}` + `qwen4_moe_mm.{metal,comp}` + `gemm_misc_moe.{metal,comp}` + `gemm_nvfp4_moe.{metal,comp}`.
4. `crates/model`: Wire `Qwen4Gpu` (with upfront 40-layer PLE batch fetch) and `Qwen35Gpu` to `cmd_bridge[l]` slot streaming + `ping`/`pong` prefill crossover.
5. `crates/serve` & `crates/cli`: Add `SIGINT`/`SIGTERM` graceful shutdown in `http.rs`, `Drop` flush, and `info`/`probe`/`catalog` streaming memory reporting.

### Phase 2: Cross-Layer Lookahead + Additional MoE Families (`Nemotron-H`, `Flint`, `Inkling-2`, `NemoChonk`)
1. Embed `LookaheadRouter(next_moe[l])` inside `cmd_bridge[l]` + cache-restricted `0`-I/O MTP drafting + linear-chain `DFlash-2` cap.
2. Extend `.qsc` v2 / slot streaming to `NemotronHGpu`, `FlintGpu`, `InklingGpu`, and `NemoChonkMetal` consolidated safetensors repacker + `lunatic-local repack --profile`.

### Phase 3: Linux `io_uring` + `O_DIRECT` & 3-Tier Discrete GPU Backends
1. Implement `IoUringExpertIo` for Linux UMA Vulkan (AMD Strix / Intel Xe zero-copy `IORING_OP_READ_FIXED`).
2. Add Tier-2 host pinned RAM exclusive victim cache for Discrete Vulkan (Intel Arc / AMD dGPU) and NVIDIA CUDA (`TP=1|2` + optional `dlopen("libcufile.so")` GDS).

### Verification Gates
1. **Bit-Exact Greedy & Batch Parity:** With `--moe-cache-mb 1024` forced on an MoE checkpoint (`< 25%` expert residency), greedy decode (`M=1`), `DFlash-2` / `BurstEdit` verify (`M=4..8`), chunked prefill (`M=512`), and all 5 `eval_logits_batch` invariants (sequential parity `< 1e-3`, order invariance `0.000000`, prefix immutability, edge cases, chat interleaving) must match the `100%`-resident baseline **token-for-token and within `< 1e-5` logit diff**.
2. **Zero Resident-Mode Regression:** When `--moe-stream auto` detects the full model fits in working set, `newBufferWithBytesNoCopy` runs the single-commit static `RecordedCmd` path at `100.0%` of baseline `tok/s`.
3. **Profile Persistence & Crash Safety:** Kill `serve` via `SIGTERM`, verify `<model>.moe.prof` passes CRC32C validation, restart `serve`, and confirm cold Turn-1 hit rate jumps immediately to warm steady-state (`+20–35%` Turn-1 `tok/s`) with `0 B` swap growth on a 16 GiB Mac (`vm_stat` `swapouts == 0`).
