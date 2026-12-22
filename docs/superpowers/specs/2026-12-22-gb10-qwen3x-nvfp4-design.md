# Qwen 3.x Family (`Qwen3.5` / `Qwen3.6` / `Qwen3.8`) & `NVFP4` Optimization on NVIDIA DGX Spark (`GB10`) + `N1X` Probe/Catalog — Design

**Date:** 2026-12-22  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `P4242` · `NVIDIA GB10`, `sm_121a`, 48 SMs, 20 ARM64 cores, 121.7 GiB unified LPDDR5x @ `233.5 GB/s` measured 48-SM streaming read, CUDA 13.0) + NVIDIA `N1X / N1` Blackwell UMA laptops (`sm_121a`, `16–128 GiB`) and discrete CUDA GPUs (`sm_120a`, `sm_86`)

---

## 1. Intent & Why

Bring the **Qwen 3.x hybrid Gated-DeltaNet + Gated-GQA family** (`Qwen3.5` `0.8B / 2B / 4B / 9B / 27B / 35B-A3B / 122B-A10B`, `Qwen3.6` `27B / 35B-A3B`, and `Qwen3.8` `27B`, plus `Qwen3.8-Flash-Next` `qwen4exp` catalog/NVFP4 alignment) up to the same out-of-the-box standard Qwen4-35B-A3B achieved in PR #155 on NVIDIA DGX Spark (`GB10`):

1. **First-class `NVFP4` support across both official Hugging Face checkpoints and GGUFs:** Serve official NVIDIA ModelOpt (`nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`, `nvidia/Qwen3.6-27B-NVFP4`, `nvidia/Qwen3.5-122B-A10B-NVFP4`) and Unsloth `compressed-tensors` (`unsloth/Qwen3.{6,8}-*-NVFP4`) directories **as well as** `ggml-org` / community `NVFP4` GGUFs (`ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf`, `michaelw9999/Qwen3.6-35B-A3B-NVFP4-MTP-GGUF`, etc.) through one unified `.qsc`-backed `Qwen35Cuda` engine with native Blackwell `16×64` `FP4` MMA tile repacking.
2. **Near-roofline GB10 decode & speculative throughput (`T = 0` and `T > 0`):** Eliminate unscreened 248k-vocab LM-head reads (`Q8P` + `M = 1..16` `Q6KP`/`Q8P` verify screening), keep `DFlash` / `DFlash-2` (`B <= 16`) and inline/external `MTP` active at `temperature > 0` via deterministic on-GPU row sampling, unlock routed-MoE inline `MTP` and external `mtp-*.gguf` auto-discovery, wire `"prediction"` `BurstEdit` + suffix extension into `DFlash`, and use page-cache-aware GB10 UMA headroom.
3. **Accurate `probe` & `catalog` hardware/quant intelligence:** Explicitly identify and highlight **NVIDIA DGX Spark (`GB10`)** (and OEM GB10 workstations), detect NVIDIA's laptop/client sibling **`N1X / N1`** (`16–128 GiB` UMA `sm_121a`), and expose the exact runnable quantizations (`NVFP4`, `UD-IQ2_M`, `UD-IQ3_XXS`, `IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`) across the full Qwen 3.x lineup.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Full `NVFP4` & Modern `ggml-org` Support in `.qsc` / `Qwen35Cuda` (and `Qwen4Cuda` GGUF `.scale`):**
   - Fold companion `<tensor>.scale` (`weight_scale_2` F32 scalars & `[n_expert]` per-expert F32 vectors; checking both `<stem>.scale` where `.weight` is replaced by `.scale` and `<name>.scale`) across all dense, attention, GDN, shared-expert, routed-expert, output-head, MTP, and `NVFP4` `token_embd.weight` tensors in `Qwen35Cuda` (and GGUF `.scale` in `Qwen4Cuda`).
   - Guard row-merged projections (`[attn_qkv; attn_gate]`, `[ssm_beta; ssm_alpha]`, `[ffn_gate; ffn_up]`) so two tensors are only merged when their `.scale` scalars match (`None == None` or `|a - b| <= 1e-12`).
   - Support `ggml-org`'s pre-fused GDN tensors (`blk.{il}.attn_qkv_gate.weight` and `blk.{il}.ssm_beta_alpha.weight`) in `Qwen35Config`, `qwen35_cpu_step`, and `Qwen35Cuda`.
   - Support `GGML_TYPE_F8_E4M3` (`ggml_type = 43`, 1 byte/elem, emitted by `ggml-org` in `Qwen3.8-27B-NVFP4.gguf` and `Qwen3.8-Flash-Next-NVFP4-*.gguf` for attention/GDN projections) in `crates/gguf` and `crates/sidecar`, converting `F8_E4M3 * optional_scale` into `Canonical::Q8` (`Q8_0` 32-element blocks, `1.0625 B/elem`) at `.qsc` build time so all existing `IMMA.16832` / `dp4a` `Q8_0` kernels run at peak bandwidth with zero new shader formats.
   - Enable `enable_nvfp4_rep_sm120` (`16×64` hardware `FP4` MMA tile repacking) across all eligible `Qwen35Weights` `QscLinear` matrices on `sm_120a`/`sm_121a`.
2. **Direct HF `NVFP4` Safetensors Directory Importer (`nvidia/*-NVFP4` ModelOpt & `unsloth/*-NVFP4` `compressed-tensors`):**
   - Accept HF `qwen3_5` and `qwen3_5_moe` checkpoint directories directly in `lunatic-local info <dir>`, `lunatic-local serve <dir>`, and `perf_qwen35 --model <dir>`.
   - Build and reuse an atomic checkpoint-local `.qsc` + companion metadata cache inside `<dir>` (or fallback cache dir when `<dir>` is read-only), packing HF `NVFP4` (`U8` nibbles + `F8_E4M3` 16-elem scales + `weight_scale_2` / `1.0 / weight_global_scale`) losslessly into `Canonical::Nvfp4`, `F8_E4M3` projections into `Canonical::Q8` (`Q8_0`), and `BF16`/`F16`/`F32` projections/norms/embeddings into `Qwen35Cuda`'s exact runtime layout (including `mtp.*`).
3. **GB10 `Qwen35Cuda` Kernel, Speculative & UMA Optimizations:**
   - **`M = 1..16` `Q6KP` & `Q8P` Screened 248k-Vocab LM Head:** Enable `Q8P` alongside `Q6KP`, use screened argmax across `M = 1`, `MTP` (`run_mtp_step` + `verify_batch`), and `DFlash` (`verify_dflash` `m <= 16`), and retain an unpacked `dflash_w_out` when `DFlash` is attached on `Q6KP` or `nvfp4_rep_sm120` heads with `>= 1 GiB` reclaimable memory free.
   - **On-GPU `T > 0` Sampling & Speculative Verification:** Use deterministic position-seeded `ink2_sample_rows_f32` (`inkling_sample_seed(seed, emitted_idx)`) for `TP=1` `M=1` sampled decode, `DFlash` (`m <= 16`), and `MTP` (`m = 2`), eliminating host `1 MB/tok` logits copies and keeping speculative acceleration active at `temperature > 0`.
   - **Routed-MoE Inline `MTP` + External `mtp-*.gguf` Auto-Discovery:** Support routed-MoE FFNs inside `DevQ35Mtp` (`qwen35moe` checkpoints with embedded `blk.{n_layer}.nextn.*` or HF `mtp.*`) and auto-discover sibling / `MTP/` external `mtp-*.gguf` drafters when the trunk file has `nextn_layers == 0`.
   - **`DFlash` + `"prediction"` `BurstEdit` / Suffix Extension (`M <= 16`) & GB10 UMA Headroom:** Combine `Q4SuffixTable` / `"prediction"` shadow views with `Qwen35Cuda` `DFlash` (`0 ms` verbatim `M <= 16` bursts on `>= 6`-token suffix matches + suffix extension of shorter `DFlash` blocks), use `Context::memory_for_slots()` on integrated `Sm121a`, and scale `Qwen35Cuda` prefill `chunk` up to `2048` when `>= 6 GiB` reclaimable memory remains.
4. **`probe` & `catalog` Upgrades (DGX Spark `GB10` Highlighting, `N1X / N1` Detection & Qwen 3.x Quant Matrix):**
   - Detect board identity on Linux via DMI (`/sys/devices/virtual/dmi/id/{sys_vendor,product_name,product_version,board_name}`) and `/proc/device-tree/model`, highlighting **NVIDIA DGX Spark** (`NVIDIA_DGX_Spark` / `P4242`) and OEM GB10 systems (`ASUS Ascent GX10`, `Lenovo ThinkStation PGX`, `HP ZGX Nano`, `Dell Pro Max GB10`, plus `JMJWOA` early-firmware GB10 GPUs).
   - Add **`nvidia-n1x`** (`NVIDIA N1X / N1 Laptop & AI PC · sm_121a`) to `catalog.rs` and `probe.rs` so `sm_121a` client/laptop configs (`16 / 32 / 64 / 128 GiB` UMA, `N1X`/`N1` GPU/CPU/DMI strings or sub-96 GiB / sub-48 SM integrated `sm_121a` devices) are accurately classified and budgeted against resident CUDA memory (keeping `FitStatus::StreamingMoe` restricted to Metal/Vulkan targets until CUDA `.moe.qsc` streaming exists so `runnable: true` remains strictly truthful).
   - Expand `catalog.rs` Qwen 3.x entries (`qwen35-4b`, `qwen35-9b`, `qwen35-27b`, `qwen36-35b-a3b`, new **`qwen35-122b-a10b`**, and corrected **`qwen38-flash-next`** `arch: "qwen4exp"`) with accurate `NVFP4`, `UD-IQ2_M`, `UD-IQ3_XXS`, `IQ4_XS`, `Q4_K_M`, `Q6_K`, and `Q8_0` profiles and GB10/N1X notes.
5. **Live GB10 Multi-Model Benchmark Sweep & Documentation:**
   - Benchmark the Qwen 3.x matrix live on `sparky1` across HF `NVFP4`, GGUF `NVFP4`, and GGUF `IQ4_XS`/`Q4_K_M`/`Q8_0` (`Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B`, and single-box `nvidia/Qwen3.5-122B-A10B-NVFP4`) with `DFlash` / `DFlash-2` and `MTP` (`T=0`, `T=0.6`, `pp4096`, `BurstEdit`, prefix cache), and publish `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md` + `docs/BENCHMARKS.md` & `README.md` updates.

### Non-Goals
- Multi-slot (`--slots > 1`) continuous batching inside `Qwen35Cuda` (kept single-slot `--slots 1` per Approach 1).
- Uncalibrated runtime BF16 → `NVFP4` round-to-nearest quantization of unquantized BF16 HF checkpoints (`Qwen35Cuda` HF directory import targets pre-quantized `NVFP4` / `FP8` / `BF16` tensors without inventing lossy runtime 4-bit RTN).
- Modifying Metal (`.metal`) or Vulkan (`.comp`) shaders.
- Supporting HF safetensors `DFlash` drafter directories on `Qwen35Cuda` when GGUF `dflash-*.gguf` drafters already cover `4B`, `9B`, `27B`, and `35B-A3B` (and HF `NVFP4` checkpoints include embedded `mtp.*` + can attach `--draft <dflash.gguf>`!). *(Builder call — noted below.)*

### Anti-Goals
- Approximate or lossy LM-head argmax screening (`Q6KP` and `Q8P` bounds must remain 100% mathematically sound and bit-exact with unscreened greedy argmax across `m = 1..16`).
- `ptxas` register/stack spills on any `sm_121a` decode or verify kernel.
- Regressing discrete `sm_120a` / `sm_86` throughput or tight-VRAM (`16–24 GiB`) discrete GPU memory safety.
- Adding external C++/Python runtime dependencies (`cuBLAS`, `NCCL`, `libcudart`, `torch`, or `llama-quantize`).

---

## 3. Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills on `sm_121a`, and `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda` must compile cleanly.
- `100%` greedy and seeded (`T=0.6, top_k=20, top_p=0.95`) speculative token parity (`DFlash` & `MTP` vs `M=1`) on `Qwen35Cuda`.
- Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in strict lockstep (`AGENTS.md` Catalog & Probe Parity invariant).

---

## 4. Approaches Considered

1. **Selected — Approach 1: Unified `Qwen35Cuda` (`.qsc`) for All GGUF Quants (`NVFP4` + `IQ2..Q8_0`) + Direct HF `NVFP4` Safetensors Import**
   - Fixes and accelerates `NVFP4` in `.qsc`/`Qwen35Cuda` (`.scale` folding, `F8_E4M3` -> `Q8_0` sidecar import, `enable_nvfp4_rep_sm120`), adds a lossless HF `NVFP4` (`modelopt` + `compressed-tensors`) → cached `.qsc` importer so `lunatic-local serve <hf_nvfp4_dir>` runs directly through `Qwen35Cuda`, and lands `M = 1..16` `Q6KP`/`Q8P` verify screening, on-GPU `T > 0` `DFlash`/`MTP` sampling, MoE/external `MTP`, and `BurstEdit` once for both HF and GGUF checkpoints.
2. **Rejected — Approach 2: GGUF-Only `.qsc` Engine**
   - Misses direct loading of official `nvidia/Qwen3.6-35B-A3B-NVFP4` (2.45M downloads) and `nvidia/Qwen3.5-122B-A10B-NVFP4` where `ggml-org` does not publish an official `NVFP4.gguf`.
3. **Rejected — Approach 3: Separate Multi-Slot HF Runner (`Qwen35HfRunner`) + Separate GGUF Pass**
   - Duplicates ~5,000 lines of GDN, GQA, MoE, `DFlash`, `MTP`, and prefix-cache machinery across two Qwen 3.x CUDA engines solely for `--slots > 1` batching.

---

## 5. Architecture & Detailed Design

### 5.1 GGUF `NVFP4`, `F8_E4M3` & `ggml-org` Schema Support (`crates/gguf`, `crates/sidecar`, `crates/model`, `crates/cuda`)

1. **`GGML_TYPE_F8_E4M3` (`id = 43`) in `gguf` & `sidecar`:**
   - Add `GgufType::F8E4m3` (`id = 43`, `block_elems = 1`, `block_bytes = 1`, `name = "F8_E4M3"`) in `crates/gguf/src/types.rs`.
   - In `crates/sidecar/src/write.rs`, convert `GgufType::F8E4m3` tensors (require `cols % 32 == 0`; fall back to `Canonical::Bf16` if `cols % 32 != 0`) into `Canonical::Q8` (`Q8_0` 32-element blocks), multiplying by any companion `<stem>.scale` F32 scalar during conversion so `Q8_0` F16 block scales carry the exact scaled value (`0` runtime overhead, `1.0625 B/elem`). Record a flag or omit/neutralize the consumed scalar scale so `Qwen35Cuda`/`Qwen4Cuda` does not double-apply `<stem>.scale` on converted `F8E4m3 -> Q8` tensors (specifically: only apply companion `.scale` in `Qwen35Cuda`/`Qwen4Cuda` when the source GGUF tensor type is `GgufType::Nvfp4`!).
2. **Per-Tensor & Per-Expert `NVFP4` `.scale` Folding + Scale-Aware Fusion:**
   - Add `read_nvfp4_scalar_scale(g, weight_name)` and `read_nvfp4_expert_scales(g, weight_name, n_expert)` (checking `weight_name.strip_suffix(".weight").map(|s| format!("{s}.scale"))` then `format!("{weight_name}.scale")`, active when the GGUF tensor has `ty == Some(GgufType::Nvfp4)`).
   - Apply scalar `.scale` in `gguf_2d_bf16` (for `NVFP4` `token_embd.weight`), `QscLinear::upload_*`, and per-expert `[n_expert]` `.scale` in `QscMoeExperts::upload` / `upload_split_gate_up` across both `Qwen35Cuda` and `Qwen4Cuda` GGUF loaders.
   - Only merge `[attn_qkv; attn_gate]`, `[ssm_beta; ssm_alpha]`, or `[ffn_gate; ffn_up]` via `upload_merged_*` when their scalar scales match; otherwise keep `Split` (each carrying its own `tensor_scale`).
3. **Pre-Fused `ggml-org` GDN Tensors (`attn_qkv_gate.weight`, `ssm_beta_alpha.weight`):**
   - When `blk.{il}.attn_qkv_gate.weight` (`[n_embd, conv_dim + val_dim]`) or `blk.{il}.ssm_beta_alpha.weight` (`[n_embd, 2 * dt_rank]`) is present instead of split tensors, load it directly into `DevQ35GdnQkvz::Fused` / `DevQ35GdnBa::Fused` (`TP=1` `upload_full`, `TP=2` `upload_row_ranges` with `[q_range, k_range, v_ranges..., z_ranges...]` and `[beta_ranges..., alpha_ranges...]`), and support the same fallback in `model::qwen35::qwen35_cpu_step` and `cli::budget`.
4. **Blackwell `NVFP4` `16×64` MMA Tile Repack (`enable_nvfp4_rep_sm120`):**
   - Call `enable_nvfp4_rep_sm120` on all `Qwen35Weights` `QscLinear` projections (trunk GDN, FullAttn, Dense/Shared FFN, Router, Output Head, and MTP) in `Qwen35Cuda::finish_open` (automatically no-ops on non-`Sm120a`/`Sm121a` or unaligned dimensions).

### 5.2 Direct HF `NVFP4` Safetensors Importer (`crates/cuda/src/qwen35_hf.rs`)

1. **Supported Schemas (`model_type` in `["qwen3_5", "qwen3_5_moe", "qwen3_5_text", "qwen3_5_moe_text"]`):**
   - Parse `config.json` (reading `text_config` if nested, else top-level) + `Safetensors::open_dir(dir)` (handling both `model.language_model.*` multimodal prefix and `model.*` text-only prefix, plus top-level `lm_head.*` and `mtp.*`).
   - Support both quantization producers in the same checkpoint:
     - **NVIDIA `modelopt` (`nvidia/*-NVFP4`):** `NVFP4` linear has `.weight` (`U8 [N, K/2]`), `.weight_scale` (`F8_E4M3 [N, K/16]`), `.weight_scale_2` (`F32` scalar -> `global_scale = weight_scale_2`). `FP8` linear has `.weight` (`F8_E4M3 [N, K]`) and `.weight_scale` (`F32` scalar `[]`/`[1]`).
     - **`compressed-tensors` (`unsloth/*-NVFP4`, `RedHatAI/*-NVFP4`):** `NVFP4` linear has `.weight_packed` (`U8 [N, K/2]`), `.weight_scale` (`F8_E4M3 [N, K/16]`), `.weight_global_scale` (`F32 [1]` -> `global_scale = 1.0 / weight_global_scale`). `FP8` linear has `.weight` (`F8_E4M3 [N, K]`) and `.weight_scale` (`BF16`/`F32` `[N, 1]` per-channel or `[1]` scalar, or `[N/128, K/128]` block scale).
     - **Unquantized `BF16` / `F16` / `F32` tensors:**
       - Keep small sensitive control projections (`in_proj_a`, `in_proj_b`, `mlp.gate` router, `shared_expert_gate`, norms, `embed_tokens`) in exact `BF16` / `F32`.
       - Pack large unquantized `BF16` `mtp.fc` / `mtp.layers.0.*` linear & 3D `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` weights — and any unquantized `BF16` `lm_head.weight` — into **`Canonical::Q8` (`Q8_0`) by default** (with `--bf16` / `LUNATIC_HF_BF16=1` opt-out using a separate `-bf16` cache tag), cutting `mtp.*` DRAM traffic in half (`535 MB -> 284 MB` on 27B dense MTP; `1.61 GB -> 0.85 GB` on 35B MoE MTP), activating fast `qsc_moe_*_q8_m1` / `o1_*_lpt` kernels on MoE MTP, and ensuring `Q8P` screening activates even if a checkpoint leaves `lm_head` in `BF16` (note: `nvidia/*-NVFP4` already quantizes `lm_head` to `NVFP4`, and `unsloth/*-NVFP4` quantizes `lm_head` to `F8_E4M3 -> Q8_0 -> Q8P`).
2. **Exact Layout & Head Permutations into Cached `.qsc` + Metadata Sidecar:**
   - **Cache files *(Builder call)*:** Write `.lunatic-qwen35-v1.qsc` (standard `Sidecar` format, 4096-byte aligned, zero-copy `mmap`) plus `.lunatic-qwen35-v1.gguf` (a tiny metadata-only + 1D norms/scales/embed GGUF header/blob, `< 1.1 GiB` for 35B / `< 2.6 GiB` for 27B — OR keep `embed_tokens.weight` read directly / converted once so `Qwen35Cuda::open_on_device(&g, &sc, ...)` and `open_tp2` run with **zero** duplicate engine codepaths!). If `<dir>` is not writable or `LUNATIC_QSC_CACHE_DIR` is set, place cache files in `LUNATIC_QSC_CACHE_DIR`. Fingerprint against every `.safetensors` + `config.json` `(len, mtime_ns)` so stale caches rebuild automatically; clean up `.tmp` atomically on write.
   - **`NVFP4` nibble permutation (100% bit-exact, zero requantization):** For each 64-element block (`4 × 16` elements), copy the 4 `UE4M3` bytes (`s0..s3`, masking `& 0x7F`) into `STREAM_PARAMS` (`4B`), and permute each 16-element group's 8 packed bytes `p[0..8]` (`p[k] = e_{2k} | (e_{2k+1} << 4)`) into GGML/QSC split-8 `q[0..8]` (`q[j] = e_j | (e_{j+8} << 4)`) in `STREAM_CODES` (`32B`), storing `global_scale` in `<stem>.scale` (`[1]` F32 or `[n_expert]` F32 for stacked 3D `ffn_{gate,up,down}_exps.weight`).
   - **`FP8` (`F8_E4M3`) -> `Canonical::Q8` (`Q8_0`):** Dequantize each 32-element row block `v_i = e4m3_to_f32(b_i) * scale(row, col)` and pack into `Q8_0` (`f16` `d = max_abs / 127.0`, `qs[i] = round(v_i / d)`), consuming `weight_scale` cleanly.
   - **GDN V-head permutation (`hk = hv / rep` -> `hk = hv % nk`, `rep = nv / nk`):** Permute V-head slices (`hv_hf = hk * rep + r` -> `hv_gguf = r * nk + hk`) across `in_proj_qkv` (the `V` rows `[2*kd .. 2*kd + vd]`), `conv1d.weight` (`V` rows), `in_proj_z` (all `nv` head blocks of 128 rows), `in_proj_b` (`nv` rows), `in_proj_a` (`nv` rows), `dt_bias` (`nv` scalars), `A_log` (`nv` scalars, converted to `ssm_a = -exp(A_log)`), and `out_proj` (`nv` column blocks of `128` columns — note `128` is an exact multiple of `64` (`NVFP4` block size) and `32` (`Q8_0` block size), so even `NVFP4` or `Q8_0` `out_proj` permutes at exact block boundaries without touching quantized values!).
   - **RMSNorm convention:** Pre-fold `1.0 + w` (in F64 -> F32) on `input_layernorm`, `post_attention_layernorm`, `self_attn.{q,k}_norm`, final `norm`, `mtp.pre_fc_norm_{embedding,hidden}`, `mtp.layers.0.{input_layernorm,post_attention_layernorm}`, `mtp.layers.0.self_attn.{q,k}_norm`, and `mtp.norm`; keep `linear_attn.norm` unshifted (`w`).
   - **CLI & Serve Routing:** Detect `qwen3_5` / `qwen3_5_moe` HF directories in `lunatic-local info` (`cli/src/budget.rs`), `lunatic-local serve` (`serve/src/lib.rs`, using `Tokenizer::from_hf_dir(dir)` and auto-discovering sibling `--draft <dflash.gguf>` if present), `CudaEngine::open_auto` / `open_qwen35`, and `perf_qwen35 --model <dir>`.

### 5.3 `Qwen35Cuda` Kernel, Speculative & GB10 UMA Optimizations (`crates/cuda/src/qwen35.rs`, `engine.rs`)

1. **`M = 1..16` `Q6KP` & `Q8P` Screened LM Head (`w_output` + `dflash_w_out`):**
   - In `Qwen35Cuda::finish_open` (`tp_size == 1` and `tp_size == 2` where aligned): try `enable_q6kp_screen`, else `enable_q8p_screen` on `weights.w_output`. Size `d_q6kp_xabs` and `d_q6kp_meta` for up to `16` rows (`16 * (e / 16) * 4` and `16 * 32`, `< 20 KiB`).
   - Use screened greedy argmax (`launch_q6kp_screened_argmax` / `launch_q8p_screened_argmax`) in `launch_trunk_body_ex` for `head_m <= 16` whenever `head != Head::LastLogits` (covering `M=1`, `MTP` `m=2..4`, and `DFlash` `m=2..16`!) AND in `run_mtp_step` (`m=1` MTP draft head!).
   - In `attach_dflash`: instead of unconditionally destroying `Q6KP` on `w_output`, check reclaimable free memory (`Context::memory_for_slots()` on integrated `Sm121a`, `mem_info()` on discrete). When `tp_ep.is_none()` and `eff_free >= 1 GiB` and `(w_output.is_q6kp() || w_output.nvfp4_rep_sm120)`, keep `w_output` repacked/screened for fast greedy verify and allocate an unpacked canonical `dflash_w_out: Option<QscLinear>` for `DFlashCuda::ensure_shortlist_tokens_async` (and `T > 0` full-logit projection when `w_output.is_q6kp()`). On `< 1 GiB` tight-VRAM discrete cards, fall back to reloading unpacked `w_output` as before.
2. **On-GPU `T > 0` Sampling & Speculative Verification (`DFlash` `B <= 16` & `MTP`):**
   - Allocate tiny device sampling buffers (`d_sample_toks` `[16] u32`, `d_sample_Aux` if needed by `ink2_sample_rows_f32`) in `Qwen35Scratch`.
   - For `TP=1` with `temp > 0`:
     - **`M=1` decode & prefill first token:** Project `Head::LastLogits` (`m = 1`) and launch `ink2_sample_rows_f32` on GPU with `inkling_sample_seed(seed, emitted_idx)`, reading back 4 bytes (`u32`) instead of `1 MB` `Vec<f32>`.
     - **`DFlash` (`B <= 16`) at `T > 0`:** Run `DFlashCuda::propose_block` (greedy point-mass draft proposals `q(x) = 1[x == draft_j]`, which is already CUDA-graphed in `dflash.rs` from Round 2!), verify all `m = 1 + d_use` rows with `Head::AllLogits` (computing `[m, vocab]` F32 logits in `df.d_logits`), and draw `m` target samples in parallel on GPU via `ink2_sample_rows_f32` with per-position deterministic seeds `inkling_sample_seed(seed, emitted + j)`. Accept longest prefix `0..n_acc` where `sampled[j] == batch[j + 1]`, emit `bonus = sampled[n_acc]` (exact point-mass Leviathan/Chen rejection sampling — `100%` identical distribution and **bit-for-bit identical token sequence** to seeded `M=1`!), and replay/swap GDN state identically to greedy `DFlash`.
     - **`MTP` (`m = 2`) at `T > 0`:** Same exact point-mass verification on `batch = [cur_tok, draft_tok]` (`Head::AllLogits` `m = 2` -> `ink2_sample_rows_f32` with position-seeded draws -> `100%` bit-exact with seeded `M=1`!).
   - Add `--sampled` and `--verify-mtp-parity` flags to `perf_qwen35` to verify `100%` greedy and `T = 0.6, top_k = 20, top_p = 0.95` token parity across `DFlash` and `MTP` vs `M=1`.
3. **Routed-MoE Inline `MTP` + External `mtp-*.gguf` Auto-Discovery:**
   - Extend `DevQ35Mtp` FFN from dense-only `(w_gu, w_down)` to `routed: Option<DevQ35Routed>` + shared/dense `(w_gu, w_down)` (reusing the exact same `DevQ35Routed::upload` and `fl_moe_shexp_combine` execution as trunk layers!). Remove `routed.is_none()` from `has_mtp`.
   - When a trunk GGUF has `has_mtp == false` and `load_mtp == true`, auto-discover external `mtp-*.gguf` / `*mtp*.gguf` in `./` or `./MTP/` (matching `n_embd`, e.g., `ggml-org/Qwen3.8-27B-GGUF/mtp-Qwen3.8-27B-Q8_0.gguf` or `mtp-Qwen3.6-35B-A3B-Q8_0.gguf`), build/open its `.qsc` sidecar automatically, and load `blk.{n_layer}.*` (or `blk.0.*`) MTP tensors into `DevQ35Mtp`.
4. **`DFlash` + `"prediction"` `BurstEdit` / Suffix Extension (`M <= 16`) & GB10 UMA Tuning:**
   - Seed `Q4SuffixTable` (`model::suffix::SuffixTable` / `ShadowBurstDrafter`) from prompt history + `prediction_tokens` + `shadow_views` inside `Qwen35Cuda::generate_stream_with_burst` even when `self.dflash.is_some()`:
     - If `ShadowBurstDrafter` / suffix lookup finds a high-confidence match (`>= 6` tokens, up to `max_b = 16`), skip `DFlashCuda::propose_block` (`0 ms` draft!) and verify up to `16` tokens directly via `verify_dflash` (`m <= 16`).
     - Otherwise run `DFlashCuda::propose_block` (`B <= 16`) and, when `d_use < 16`, extend the proposal tail up to `16` tokens from the suffix table.
   - Use `Context::memory_for_slots()` on integrated `Sm121a` in `Qwen35Cuda` for `free_after_weights`, `default_qwen35_kv_q8` (treating `>= 80 GiB` UMA as lossless `FP16` KV up to `128K`, already true when `total_vram >= 80 GiB`), `n_prefix_slots` (`4` GPU prefix slots on GB10), and auto-scaling `eff_chunk` up to `2048` when `tp_ep.is_none()` and `eff_free >= 6 GiB` (lifting `Qwen35Cuda`'s previous `clamp(16, 1024)` ceiling to `clamp(16, 2048)` when `eff_free >= 6 GiB`).

### 5.4 `probe` & `catalog` Upgrades (`crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`)

1. **Board-Aware `DGX Spark (GB10)` Highlighting & `NVIDIA N1X / N1` Detection (`probe.rs`):**
   - Read Linux board strings (trimmed, non-empty) from `/sys/devices/virtual/dmi/id/{sys_vendor,product_name,product_version,board_name}` and `/proc/device-tree/model` into an optional `HostInfo::board_model: Option<String>` (rendered in human `probe` output as `System: NVIDIA DGX Spark (P4242)` and in `--json` as `"host": { ..., "system": ... }`).
   - Classify `cc == Some((12, 1))` (`sm_121a`) devices via a pure, unit-tested helper `classify_sm121_target(gpu_name, board_str, cpu_model, sms, ram_total_gib) -> (&'static str, Option<String>)`:
     - **`"nvidia-n1x"`:** Matched when `gpu_name`, `board_str`, or `cpu_model` contains `"N1X"` or standalone `"N1"` (e.g. `"NVIDIA N1X"`, `"NVIDIA N1"`), OR when `gpu_name` does **not** contain `"GB10"` / `"JMJWOA"` and `board_str` does **not** match known GB10 systems (`DGX`, `Spark`, `P4242`, `GX10`, `PGX`, `ZGX`) AND `(ram_total_gib < 96.0 || sms.is_some_and(|s| s < 48))`.
     - **`"nvidia-dgx-spark"`:** Matched on `NVIDIA GB10` / `JMJWOA` / `NVIDIA_DGX_Spark` (`P4242`) / OEM GB10 workstations (`ASUS Ascent GX10`, `Lenovo ThinkStation PGX`, `HP ZGX Nano`, `Dell Pro Max GB10`) and 96+ GiB 48-SM `sm_121a` systems. When `NVIDIA_DGX_Spark` / `P4242` (or OEM GB10 board) is detected, surface an explicit highlight note in `probe` (e.g., `"NVIDIA DGX Spark (GB10 · sm_121a, 48 SMs, 128 GB UMA): native FP4/FP8 MMA, lossless FP16 KV up to 128K, auto GPU 20.5B PLE on Qwen4"`).
   - Keep `FitStatus::StreamingMoe` restricted to `"apple-silicon"` and `"amd-rdna-apu"` (do **not** enable `StreamingMoe` on `"nvidia-n1x"` while `BackendKind::Cuda` lacks `.moe.qsc` NVMe streaming, preserving the `AGENTS.md` invariant that every `runnable: true` row loads cleanly in `serve`).
2. **New `nvidia-n1x` Target & Complete Qwen 3.x Quantization Matrix (`catalog.rs`):**
   - Add `HardwareTarget { id: "nvidia-n1x", name: "NVIDIA N1X / N1 Laptop & AI PC (Blackwell UMA · sm_121a)", os: "Linux ARM64", backend: BackendKind::Cuda, memory_model: MemoryModel::Unified, tp_modes: &[1], ... }` and include `"nvidia-n1x"` in `ALL_HW`, `ALL_HW_PLUS_CPU`, `CUDA_HW`, `BLACKWELL_HW`, `BLACKWELL_AND_APPLE_HW`, `GLIMMER_MULTI_QUANT_HW`, `HY_MT3_HW`, and `UMA_AND_LARGE_HW`.
   - Update Qwen 3.x `MODELS` entries with exact weights & hardware support:
     - **`qwen38-flash-next` (`Qwen3.8-Flash-Next`):** Fix `arch` from `"qwen35moe"` to **`"qwen4exp"`**, `params: "180B MoE (6B active)"`, and list `UD-IQ2_XS` (`54.5 GiB` trunk + compact Engram PLE — fits 128 GiB GB10!), `UD-IQ3_XXS` (`68.0 GiB`), `IQ4_XS` (`96.0 GiB`), `NVFP4` (`78.9 GiB` trunk / `128.6 GiB` w/ PLE), and `Q8_0` (`124.6 GiB` trunk).
     - **`qwen35-122b-a10b` (`Qwen3.5-122B-A10B`, `qwen35moe`, *new entry*):** `122B MoE (10B active)`, listing **`NVFP4` (`77.7 GiB`, `nvidia/Qwen3.5-122B-A10B-NVFP4` + inline MTP — recommended single-box 128 GiB DGX Spark / RTX PRO 6000 fit!)**, `UD-IQ2_M` (`41.5 GiB`), `UD-IQ3_XXS` (`48.5 GiB`), `IQ4_XS` (`63.5 GiB`), `Q4_K_M` (`71.0 GiB`), and `Q8_0` (`124.0 GiB`).
     - **`qwen36-35b-a3b` (`Qwen3.5 / 3.6-35B-A3B`, `qwen35moe`):** Add **`NVFP4` (`21.8 GiB`, `nvidia/Qwen3.6-35B-A3B-NVFP4` / `unsloth/Qwen3.6-35B-A3B-NVFP4` / `NVFP4-MTP-GGUF`, `CUDA_HW`, `recommended: true`)**, **`UD-IQ2_M` (`11.9 GiB`)**, and **`UD-IQ3_XXS` (`14.1 GiB`)** alongside `IQ4_XS` (`18.2 GiB`), `Q4_K_M` (`20.5 GiB`), `Q6_K` (`27.6 GiB`), `Q8_0` (`36.9 GiB`), updating features to reflect `NVFP4`, inline/external `MTP`, `DFlash` (`B=16`), `T>=0` speculative sampling, and `BurstEdit`.
     - **`qwen35-27b` (`Qwen3.5 / 3.6 / 3.8-27B`, `qwen35`):** Update `NVFP4` (`19.0 GiB`, `nvidia/Qwen3.8-27B-NVFP4` & `ggml-org/Qwen3.8-27B-GGUF:NVFP4`), add `UD-IQ2_XS` (`7.6 GiB`) and `UD-IQ3_XXS` (`10.9 GiB`) for 16 GiB N1/N1X & laptops, alongside `IQ4_XS` (`14.4 GiB`), `Q4_K_M` (`16.6 GiB`), `Q6_K` (`22.0 GiB`), `Q8_0` (`28.6 GiB`), and note `DFlash-2` (`dflash-Qwen3.8-27B`) + `mtp-Qwen3.8-27B`.
     - **`qwen35-9b` (`Qwen3.5-9B`, `qwen35`) & `qwen35-4b` (`Qwen3.5-4B`, `qwen35`):** Add `NVFP4` (`CUDA_HW`: `5.4 GiB` on `9B`, `2.6 GiB` on `4B`) alongside `IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`, noting `DFlash` / `DFlash-2` (`B=16`) + external `mtp-*` on CUDA.

### 5.5 Live GB10 Verification & Benchmark Plan (`sparky1`)

1. **Automated Unit & GPU Parity Suite (`sparky1`, `sm_121a`):**
   - Synthetic + real-tensor unit tests covering:
     - GGUF `NVFP4` `.scale` (scalar + per-expert `[n_expert]`) + `F8_E4M3` (`id=43` -> `Q8_0`) + `attn_qkv_gate` / `ssm_beta_alpha` against F32 oracle.
     - HF `NVFP4` (`modelopt` `weight_scale_2` & `compressed-tensors` `1 / weight_global_scale` + GDN V-head `hv / rep -> hv % nk` permutation + `(1 + w)` vs unshifted `linear_attn.norm` + dense & MoE `mtp.*`) bit-for-bit on `NVFP4`/control tensors (and `cos > 0.9999` on `FP8`/`BF16 -> Q8_0` packed projections, plus exact `--bf16` mode parity) against direct F32 reference evaluation.
     - `Qwen35Cuda` `Q6KP` & `Q8P` `m = 1..16` screened vs unscreened exact argmax parity, `T = 0` & `T = 0.6` `DFlash` and `MTP` exact token parity vs `M = 1`, MoE inline `MTP` + external `mtp-*.gguf` parity, and `probe` / `catalog` `DGX Spark (GB10)` vs `NVIDIA N1X / N1` classification tests.
   - `nvcc -arch=sm_121a -Xptxas=-v` spill check (`0` stack spills) and `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check`.
2. **Live Multi-Model Benchmark Matrix on `sparky1` (`ctx = 32,768`, `256` output tokens):**
   - **`Qwen3.5-4B`:** `ggml-org/Qwen3.5-4B-GGUF` (`Q4_K_M` / `Q8_0` + `mtp-Q8_0`) & `unsloth/Qwen3.5-4B-GGUF` (`UD-IQ4_XS`) + `DFlash` (`B=16`) (`M=1`, `MTP`, `DFlash` `T=0` & `T=0.6`).
   - **`Qwen3.5-9B`:** `unsloth/Qwen3.5-9B-GGUF` (`UD-IQ4_XS`, `Q8_0`) & `NVFP4` + `DFlash` (`B=16`).
   - **`Qwen3.8-27B` (dense 64L):** Official **`nvidia/Qwen3.8-27B-NVFP4`** (HF dir, inline `MTP` + `dflash-Qwen3.8-27B-Q8_0.gguf`), official **`ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf`**, `unsloth/Qwen3.8-27B-GGUF:UD-IQ4_XS.gguf`, and `Q8_0.gguf` + `dflash-Qwen3.8-27B-{Q4_0,Q8_0}.gguf` & `mtp-Qwen3.8-27B-Q8_0.gguf`.
   - **`Qwen3.6-35B-A3B` (MoE 40L):** Official **`nvidia/Qwen3.6-35B-A3B-NVFP4`** (HF dir, inline MoE `MTP` + `dflash-Qwen3.6-35B-A3B-Q8_0.gguf`), `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` (`UD-IQ2_M`, `UD-IQ4_XS`, `UD-Q4_K_M`, `Q8_0` w/ inline MoE `MTP` + `DFlash` `B=16`), plus live HTTP `T=0.6`, `"prediction"` `BurstEdit`, 2-turn prefix cache, and native tool calling.
   - **`Qwen3.5-122B-A10B` (large MoE single-box showcase on 128 GB GB10):** Official **`nvidia/Qwen3.5-122B-A10B-NVFP4`** (`~77.7 GiB`, inline MoE `MTP`, `pp4096` + `M=1` + `MTP` `T=0` & `T=0.6` on a single DGX Spark!).
   - Record all results + physical `233.5 GB/s` LPDDR5x byte-accounting roofline table in `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`, `docs/BENCHMARKS.md`, and `README.md`.

---

## 6. Builder Calls & What's Left to the Builder

- **Builder Calls Made in This Spec:**
  1. **HF `NVFP4` cache format:** Cache HF `qwen3_5` / `qwen3_5_moe` safetensors directories as `.lunatic-qwen35-v1.qsc` + `.lunatic-qwen35-v1.gguf` (metadata + 1D norms/scales/embeddings) so `Qwen35Cuda`, `info`, and `serve` share 100% of the `.qsc` execution path without duplicating loader structs.
  2. **`F8_E4M3` handling in `.qsc`:** Convert `F8_E4M3` (`ggml_type = 43` in `ggml-org` `NVFP4.gguf` and `F8_E4M3` attention/GDN layers in HF `NVFP4`) to `Canonical::Q8` (`Q8_0`, folding `weight_scale` into F16 block scales, with `Canonical::Bf16` fallback only if `cols % 32 != 0`) rather than adding a 24th canonical shader format across Metal/Vulkan/CUDA.
  3. **`DFlash` drafters with HF `NVFP4` directories:** Keep `DFlashCuda` GGUF-based (`--draft dflash-*.gguf` or sibling auto-discovery inside/next to `<hf_dir>`), while loading embedded `mtp.*` directly from the HF `NVFP4` directory out of the box.
  4. **Dedicated `"nvidia-n1x"` catalog target (resident UMA fit only):** Add `"nvidia-n1x"` alongside `"nvidia-dgx-spark"` so `lunatic-local catalog --hardware nvidia-n1x` works standalone and `lunatic-local probe` cleanly distinguishes 128 GB DGX Spark (`GB10` / `P4242` / OEM GB10) from 16–128 GB `N1X / N1` laptops, while keeping `FitStatus::StreamingMoe` disabled on CUDA targets until CUDA `.moe.qsc` streaming exists so `runnable: true` never over-promises.
  5. **HF `BF16` `mtp.*` & unquantized `lm_head` -> `Q8_0` by default (`--bf16` opt-out):** Official `nvidia/*-NVFP4` and `unsloth/*-NVFP4` checkpoints leave `mtp.*` (`0.54–4.5 GiB`, including 3D `mtp.layers.0.mlp.experts`) in `BF16`. Importing large `mtp.*` linear/expert weights (and any unquantized `BF16` `lm_head`) as `Canonical::Q8` by default halves MTP draft DRAM traffic, activates fast `Q8_0` MoE `_m1` / `LPT` and `Q8P` kernels, and keeps small routers / `in_proj_{a,b}` / norms lossless.
- **Left to the Builder:**
  - Exact helper module split (`crates/cuda/src/qwen35_hf.rs` vs `crates/model` shared config parser) and internal cache header struct layout.
  - Exact confidence threshold `p_min` tuning for `B=16` `DFlash` vs `B=8` `DFlash-2` on GB10 if empirical `sparky1` A/B shows a faster default.
