# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Physical-Edge `NVFP4`, Multi-Quant & Full `DFlash-2` / Tree / Sampled Optimization on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Design

**Date:** 2026-12-22  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `P4242` · `NVIDIA GB10`, `sm_121a`, `48` SMs, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / `233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read, CUDA `13.0`) + NVIDIA `N1X / N1` (`sm_121a`) and discrete CUDA GPUs (`sm_120a`, `sm_86`)

---

## 1. Intent & Why

Bring **Meta Muse Glimmer 1.5 30B** (`muse-glimmer`, 52 dense layers: 39 `SWA-2048` interleaved-RoPE + 13 Global `NoPE` + Gated `16:1` GQA `32Q / 2KV × hd 128`, `H = 6656`, `FFN = 19968`, `vocab = 202,048`, `1M` context) and its 5-layer `2.8B` non-causal block-16 **`DFlash-2`** multi-token drafter up to the physical LPDDR5x bandwidth and 48-SM Blackwell Tensor-Core ceiling on **NVIDIA DGX Spark (`GB10`)**:

1. **Direct Hugging Face `NVFP4` & `DFlash-2` Safetensors + Full GGUF Coverage:** Load Meta's official ModelOpt safetensors directories (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` target + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` / `Muse-Glimmer-1.5-30B-assistant` / `z-lab/Muse-Glimmer-30B-DFlash2` drafters) directly into cached `.qsc` sidecars alongside all GGUF target & `DFlash-2` quantizations (`NVFP4`, `INT4-Q4_K`, `UD-IQ2_M`, `UD-IQ4_XS`, `Q4_K_M`, `Q8_0`, `BF16`, and cross-quant target × drafter pairings).
2. **Eliminate the Four GB10 UMA & Speculative Bottlenecks:**
   - Fix `cuMemGetInfo` (`MemFree`) page-cache starvation in `GlimmerCuda` and `GlimmerDFlash2Cuda` via `Context::memory_for_slots()`, unlocking automatic lossless `FP16` Global KV up to `512K` (`Q8_0` fallback at `1M`), `DFlash-2` tree verification, device-resident `2.51 GiB` BF16 `token_embd`, and `8` SWA+`DFlash-2` GPU prefix banks on 128 GB UMA.
   - Fix `Df2QscShortlist` bailout on `Q6KP`-repacked `Q6_K` LM heads (`UD-IQ2_M`, `UD-IQ4_XS`, `Q4_K_M`) and wire `M = 1..32` `Q6KP` / `Q8P` 4-bit screened greedy argmax into `GlimmerCuda`.
   - Eliminate the `12.92 MiB/round` (`16 × 202,048 × 4 B`) `T > 0` host logit readback + CPU scan via position-seeded on-GPU `gl_logit_softcap_scale` + `ink2_sample_rows_f32` speculative rejection sampling.
   - Retune 48-SM `sm_121a` `W4A4` / `W4A16` / `MXFP8` / GQA Split-K, widen the GB10 `DFlash-2` shortlist (`102,400` rows), fuse `propose_tree -> verify_tree` on GPU (`0` mid-round CPU sync), add exact 15-step `16×16` Viterbi DP for linear `DFlash-2`, and evaluate parity-checked `32`-node best-first tree verification (`M = 32` `uint32_t` ancestor masks) on 48-SM GB10 where a single target weight stream costs `~65–75 ms`.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Direct HF `NVFP4` & `DFlash-2` Safetensors Importer (`crates/cuda/src/glimmer_hf.rs`):**
   - Support official HF target checkpoints (`architectures: ["MuseGlimmerForConditionalGeneration"]` / `model_type: "muse_glimmer"` or `"muse_glimmer_text"`, e.g. `meta-models/Muse-Glimmer-1.5-30B-NVFP4`) in `lunatic-local info <dir>`, `lunatic-local serve <dir>`, `CudaEngine`, and `perf_glimmer --model <dir>`.
   - Support official HF `DFlash-2` drafter checkpoints (`architectures: ["DFlash2DraftModel"]`, both ModelOpt `W4A16_NVFP4` `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` and `BF16` `meta-models/Muse-Glimmer-1.5-30B-assistant` / `z-lab/Muse-Glimmer-30B-DFlash2`) via `--draft <dir>` / `--dflash <dir>` and automatic sibling/child directory discovery (`./dflash*`, `./*assistant*`, `../*assistant*`, `../*DFlash2*`), converting BF16 drafter linears to `Q8_0` by default (`--bf16` / `LUNATIC_HF_BF16=1` opt-out) while keeping `candidate_selector.{predecessor,successor}_codebook` in exact `BF16` and `base_kernel` / norms in `F32`.
   - Convert once into atomic cached `.lunatic-glimmer-v1.qsc` + `.lunatic-glimmer-v1.gguf` (and `.lunatic-glimmer-dflash2-v1[-bf16].{qsc,gguf}` for HF drafters), reusingcheckpoint-local or `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME` / `/tmp` fallback paths keyed by SHA-256 over `config.json` + `*.safetensors` `(name, len, mtime_ns)`.
2. **GB10 UMA Memory Budgeting & Placement (`crates/cuda/src/glimmer.rs`, `glimmer_dflash2.rs`, `glimmer_q4k.rs`):**
   - Replace raw `ctx.mem_info()` free-memory checks with `ctx.memory_for_slots()` (cgroup-v2 + `MemAvailable` reclaimable page-cache aware on integrated `Sm121a`) for `auto_fp16_fits`, `n_prefix_slots` (`8` slots on GB10), `should_prefer_device_embed` (`2.51 GiB` BF16 `token_embd` in device/UMA memory instead of fragmented host-mapped fallback), `unpacked_df2_w_out` retention, and `Df2QscShortlist` sizing.
   - Default `Df2QscShortlist` to **`102,400` rows** (`98,304` static + `4,096` dynamic ring) on `Sm121a` with `>= 48 GiB` budget (`LUNATIC_DFLASH2_VOCAB` override preserved), maximizing draft hit rate when target rejections cost `~70 ms`.
3. **All Multi-Token (`DFlash-2` / Tree / Viterbi / Sampled / Screened Head / `BurstEdit`) Modes:**
   - **`Q6KP` & `Q8P` Screened `202,048`-Vocab Target Head + Unpacked `DFlash-2` Shortlist Source:** Enable `enable_q6kp_screen` / `enable_q8p_screen` on `w_output` in `GlimmerCuda`, apply `logit_scale` + monotonic `softcap` compatibility (since `softcap * tanh(x * logit_scale / softcap)` is strictly monotonic increasing for `logit_scale > 0, softcap > 0`, raw `argmax_v (w_v · x)` is **100% mathematically identical** to softcapped argmax!), use `launch_q6kp_screened_argmax` / `launch_q8p_screened_argmax` for greedy `M = 1..32` decode & verify on `Q6_K` / `Q8_0` heads, and retain an unpacked `df2_w_output` (`QscLinear::upload_full(..., false)`) whenever `w_output` is `Q6KP`/`Q8P` and `eff_free >= 1 GiB` so `Df2QscShortlist` always activates on `UD-IQ2_M`, `UD-IQ4_XS`, `Q4_K_M`, and `Q8_0` GGUFs!
   - **Zero-Sync GPU-Pipelined Tree Proposal + Verification (`16`-node & `32`-node Best-First Trees):** Extend `gl_df2_selector_tree` to emit up to `32` tree nodes (`1` anchor + up to `31` proposals across the 15-step × top-16 candidate lattice, `uint32_t` ancestor bitmasks `fr[3..3 + tree_m]` written directly into target `d_tokens` + `d_frame` on GPU with **zero** mid-round host sync!). Support `LUNATIC_GLIMMER_TREE=0|1|16|32` (benchmarking `16`-node vs `32`-node on live `sparky1` and defaulting GB10 `Sm121a` to the faster mode that preserves `24/24` `glimmer_quality.py` & `--gpu-parity`).
   - **Exact 15-Step `16×16` Viterbi DP Selector for Linear `DFlash-2`:** Replace myopic 1-step greedy walk in `gl_df2_selector_walk` with exact 15-step `16×16` Viterbi dynamic programming (`backptr[15][16]`, preloading `[16, 256]` predecessor vectors per step in 1 CTA of 256 threads; `LUNATIC_GLIMMER_VITERBI=0` reverts to greedy walk) for `--n-draft 1..15` / `LUNATIC_GLIMMER_TREE=0` and `T > 0` linear speculative proposals.
   - **On-GPU `T > 0` Seeded Speculative Verification (`0` MB/round Logit DtoH):** Keep `DFlash-2` (GPU-pipelined Viterbi block-16) and `SuffixDrafter` / `BurstEdit` active at `temperature > 0` on `TP = 1`: apply in-place `logit_scale` + `softcap * tanhf(...)` on GPU (`gl_logit_softcap_only`), sample `m` rows in parallel on GPU via `ink2_sample_rows_f32` with position-seeded `inkling_sample_seed(seed, emitted_idx + j)`, read back only `m × 4` bytes (`u32` sampled IDs + proposed `block`), and accept exact point-mass prefix + bonus token (`100%` bit-exact with seeded `M = 1`!).
   - **`SuffixDrafter` + `BurstEdit` (`"prediction"`) Tail Extension & Segmented `eval_logits_batch`:** Keep dual-view `BurstEdit` (`M <= 32`) active, extend partial `DFlash-2` linear proposals with suffix matches when confident, and implement Prefix-reusing `eval_logits_batch` on `CudaGraph::Glimmer` for `/v1/systemone` and `/v1/decisions`.
4. **48-SM `sm_121a` Kernel & Split-K Roofline Tuning (`crates/cuda/src/{qsc_cuda.rs, glimmer.rs, glimmer_dflash2.rs}`, `crates/cuda/cu/glimmer_ops.cu`):**
   - Fix `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` Split-K selection for `< 128`-SM Blackwell (`48`-SM GB10): previously `gn128 = ceil(rows / 128)` only received `2 * sm_count` wave-filling Split-K when `sm_count >= 128`, leaving 48-SM GB10 with `sk = 1` on `w_qkvg` (`68` CTAs = `1.42` uneven waves, 28 SMs idle in wave 2!) and `w_o` (`52` CTAs = `1.08` waves, 44 SMs idle in wave 2!). Using wave-aware `gn128` Split-K across all `has_nvfp4_hw()` SMs fills all 48 SMs evenly.
   - Tune `select_decode_split_k` (`M = 1` and `M = 16..32` `wide_q256` Global & SWA GQA-16 Split-K) and `GlimmerDFlash2Cuda` `df2_sk` (`nkv = 8` -> `6 × 8 = 48` or `12 × 8 = 96` exact waves on 48 SMs instead of hardcoded `clamp(20, 24)` = `160` CTAs = `3.33` uneven waves!) for `sm_count = 48`.
   - Optimize `M = 1` `NVFP4` & `.qsc` GEMV streaming loads and `Q8_0` Global KV prefill (`1M` context path) with `0` `ptxas` stack spills on `sm_121a`.
5. **Catalog, Probe, Live `sparky1` Multi-Model Benchmark Matrix & Recipe:**
   - Update `crates/cli/src/{catalog.rs, probe.rs, budget.rs}` so `lunatic-local info <hf_glimmer_dir>`, `catalog --hardware nvidia-dgx-spark`, and `probe` accurately reflect HF & GGUF `NVFP4` + multi-quant Muse Glimmer 1.5 on DGX Spark and N1X.
   - Run full verification + Roofline & head-to-head benchmark sweep live on `sparky1` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant`, `unsloth/Muse-Glimmer-1.5-30B-GGUF` `NVFP4` / `UD-IQ2_M` / `UD-IQ4_XS` / `Q8_0`, `meta-models` `INT4-Q4_K`, cross-quant `DFlash-2` drafters, `T = 0` & `T = 0.6`, linear vs Viterbi vs 16-tree vs 32-tree, `128..131K` + `1M` context, `BurstEdit`, 2-turn `32K` prefix cache, `/v1/decisions`, recipient reasoning) and publish `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` + `docs/BENCHMARKS.md`.

### Non-Goals
- Multimodal vision encoder (`model.vision_tower.*` / `mmproj`) on Glimmer — kept text-only (`vision: false`), ignoring vision tensors during HF import just like `qwen35_hf.rs`.
- Multi-slot (`--slots > 1`) continuous batching inside `GlimmerCuda` (single-slot `--slots 1` with 8-bank GPU prefix cache).
- Modifying Metal (`.metal`) or Vulkan (`.comp`) shaders.

### Anti-Goals
- Any `cuBLAS`, `NCCL`, `libcudart`, Python, or PyTorch runtime dependency (`dlopen("libcuda.so.1")` only).
- Any `ptxas` stack frame or register spills (`0 bytes stack frame, 0 spill stores, 0 spill loads` required across `glimmer_ops.cu`, `qsc_gemv.cu`, `qsc_gemm_imma.cu`, `dflash_ops.cu` on `-arch=sm_121a`).
- Approximate/tuned-on-test-prompt hacks such as `LUNATIC_GLIMMER_TREE_PRED_SCALE != 1.0` or non-monotonic head shortcuts that break greedy argmax soundness or `T > 0` seeded parity.
- Regressing RTX PRO 6000 / RTX 5090 (`sm_120a`, `170–188` SMs) or RTX 3090 (`sm_86`) behavior.

---

## 3. Constraints

- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass cleanly.
- `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v` on modified `.cu` files must report `0` spill stores / `0` spill loads.
- All GPU unit/integration tests on `sparky1` must run with `-- --test-threads=1` (2 hardware compute queues on integrated `GB10`).
- Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep.

---

## 4. Approaches Considered

1. **Selected — Approach 1: Unified `.qsc`-Backed `GlimmerCuda` + `GlimmerDFlash2Cuda` with Direct HF `NVFP4`/`DFlash-2` Safetensors Importer & 48-SM GB10 Silicon/Tree/Sampled Pipeline**
   - Converts HF `MuseGlimmerForConditionalGeneration` (`NVFP4` / `BF16`) and HF `DFlash2DraftModel` (`NVFP4` / `BF16`) directories once into cached `.qsc` + metadata `.gguf` files (sharing 100% of `GlimmerCuda` + `GlimmerDFlash2Cuda` with GGUFs), fixes UMA `memory_for_slots()`, unlocks `Q6KP`/`Q8P` + unpacked shortlist on `UD-IQ*`/`Q4_K`/`Q8_0` GGUFs, fuses zero-sync GPU `16`/`32`-node tree verify + exact `16×16` Viterbi linear walk + on-GPU `T > 0` speculative sampling, and tunes Split-K waves for 48-SM `sm_121a`.
   - *Why it wins:* Zero engine duplication; every kernel, tree, Viterbi, `T > 0`, and UMA optimization accelerates **both** official Meta HF `NVFP4` checkpoints and all 23 `.qsc` GGUF quantizations simultaneously.
2. **Rejected — Approach 2: Separate Standalone HF Safetensors Runner for Glimmer**
   - *Trade-off:* Duplicates ~4,500 lines of fused QK-norm/RoPE, hybrid SWA/Global KV, CUDA Graphs, DFlash-2 dynamic convolutions, and prefix-cache slots with no kernel speed benefit over cached `.qsc` + `enable_nvfp4_rep_sm120`.
3. **Rejected — Approach 3: GGUF-Only Tuning Without HF Directory Import or `Q6KP`/Shortlist/Sampled Fixes**
   - *Trade-off:* Leaves official `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` unusable without external conversion tools, leaves `UD-IQ2_M`/`UD-IQ4_XS` stuck scanning 202k draft head rows without a shortlist, and leaves `T > 0` bottlenecked on `12.92 MiB/round` host logit copies.

---

## 5. Detailed Design

### 5.1 Direct HF `NVFP4` & `DFlash-2` Safetensors Importer (`crates/cuda/src/glimmer_hf.rs`)

1. **Detection & Budget Inspection:**
   - `is_glimmer_hf_dir(dir: &Path) -> bool`: true when `dir/config.json` has `model_type` (top-level or `text_config.model_type`) in `["muse_glimmer", "muse_glimmer_text"]` or `architectures` containing `"MuseGlimmerForConditionalGeneration"`.
   - `is_glimmer_dflash2_hf_dir(dir: &Path) -> bool`: true when `dir/config.json` has `architectures` containing `"DFlash2DraftModel"` and `dflash_config.selector_rank` is present.
   - `glimmer_hf_budget(dir: &Path, ctx: u32, slots: u32) -> Result<GlimmerHfBudget>`: header-only byte accounting for `lunatic-local info <dir>` without reading shard payloads.
2. **Exact Byte-Verified Target Conversion (`MuseGlimmerForConditionalGeneration` -> `.lunatic-glimmer-v1.{qsc,gguf}`):**
   - **Tensor prefix:** Strip `model.language_model.` (if multimodal package) or `model.` (if text-only), ignoring `model.vision_tower.*`, `model.vision_adapter.*`, and `model.vision_projection.*`.
   - **Norms (`F32` in metadata `.gguf`):**
     - `input_layernorm.weight` -> `blk.{l}.attn_norm.weight` with **`1.0 + w` pre-folded in `f64 -> f32`** (verified against `Muse-Glimmer-1.5-30B-NVFP4.gguf`: HF `-0.410156` -> GGUF `0.589844`).
     - `post_attention_layernorm.weight` -> `blk.{l}.post_attention_norm.weight` (`1.0 + w`).
     - `pre_feedforward_layernorm.weight` -> `blk.{l}.ffn_norm.weight` (`1.0 + w`).
     - `post_feedforward_layernorm.weight` -> `blk.{l}.post_ffw_norm.weight` (`1.0 + w`).
     - Final `norm.weight` -> `output_norm.weight` (`1.0 + w`).
     - Synthesize `blk.{l}.attn_q_norm.weight = [qk_scale_factor; head_dim]` (`[3.87f32; 128]`) and `blk.{l}.attn_k_norm.weight = [1.0f32; head_dim]` (`[1.0f32; 128]`) when `self_attn.{q,k}_norm.weight` are absent (if present, fold accordingly).
   - **Interleaved RoPE Row Permutation on Target `q_proj` & `k_proj` (all 52 layers):**
     - Within every `head_dim = 128` head (`32` Q heads, `2` KV heads), permute rows from HF NeoX `[half0(0..64), half1(64..128)]` to GGUF interleaved `[0, 64, 1, 65, ..., 63, 127]` (`dst_row_in_head = 2 * i` from `src_row = i`, `dst_row_in_head = 2 * i + 1` from `src_row = 64 + i`). Since permutation is purely across **output rows** (not columns!), every `NVFP4` (`[N, K/2]` + `[N, K/16]`) or `BF16` row is permuted **losslessly without touching any quantized nibbles or block scales**!
   - **`NVFP4` Nibble Split-8 Packing & `.scale` (`weight_scale_2`):**
     - Convert ModelOpt `U8 [N, K/2]` + `F8_E4M3 [N, K/16]` into `Canonical::Nvfp4` (`4` `UE4M3` scale bytes `& 0x7F` in `STREAM_PARAMS`, `32` split-8 nibble bytes `q[j] = e_j | (e_{j+8} << 4)` in `STREAM_CODES`) and write scalar `weight_scale_2` (`> 0` finite check!) as `<gguf_stem>.scale` (`F32 [1]`) in `.lunatic-glimmer-v1.gguf`.
     - For `embed_tokens` (`NVFP4` or `BF16`), dequantize (applying `weight_scale` × `weight_scale_2` when `NVFP4`) into `BF16 [vocab, H]` `token_embd.weight` in `.lunatic-glimmer-v1.gguf` (so `GlimmerWeights::load` maps it directly with zero extra dequant pass).
     - Populate minimal tokenizer metadata in `.lunatic-glimmer-v1.gguf` OR load `Tokenizer::from_hf_dir(dir)` directly in `serve` / `perf_glimmer` (and embed `tokenizer.ggml.tokens` strings from `tokenizer.json` into `.lunatic-glimmer-v1.gguf` so `Df2QscShortlist`'s `ascii_mask` scoring works identically on HF and GGUF checkpoints!).
3. **Exact Byte-Verified `DFlash-2` HF Conversion (`DFlash2DraftModel` -> `.lunatic-glimmer-dflash2-v1[-bf16].{qsc,gguf}`):**
   - **Norms & Convs (`model_type: "qwen3"` — unshifted `w`, NO `1 + w`!):**
     - `hidden_norm.weight` -> `enc.output_norm.weight` (`w` F32), `norm.weight` -> `output_norm.weight` (`w` F32).
     - `layers.{l}.input_layernorm.weight` -> `blk.{l}.attn_norm.weight` (`w` F32), `layers.{l}.post_attention_layernorm.weight` -> `blk.{l}.ffn_norm.weight` (`w` F32).
     - `layers.{l}.self_attn.{q,k}_norm.weight` -> `blk.{l}.attn_{q,k}_norm.weight` (`w` F32).
     - `layers.{l}.{attention,mlp}_conv.base_kernel` (`BF16 [2, 2, H]`) -> `blk.{l}.{attn,ffn}_conv_base` (`F32 [H, 2, 2]`, same flat `[2 * 2 * H]` memory order verified against `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`!).
   - **No Row Permutation on `DFlash-2` `q_proj` / `k_proj`:** Verified directly against `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (`gl_df2_kv_commit` and `gl_df2_q_prep` use NeoX `half_d = 64` RoPE!).
   - **Projections & Selector:**
     - `fc`, `self_attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj`: pack ModelOpt `NVFP4` into `Canonical::Nvfp4` + `.scale`; for unquantized `BF16` checkpoints (`Muse-Glimmer-1.5-30B-assistant`, `z-lab/Muse-Glimmer-30B-DFlash2`), quantize those large linears to `Canonical::Q8` (`Q8_0`) by default (`--bf16` / `LUNATIC_HF_BF16=1` keeps `Canonical::Bf16`).
     - Keep `attention_conv.kernel_projection.weight` (`blk.{l}.attn_conv_proj.weight`), `mlp_conv.kernel_projection.weight` (`blk.{l}.ffn_conv_proj.weight`), and `candidate_selector.hidden_projection.weight` (`selector_hidden.weight`) in `Canonical::Bf16`, and write `candidate_selector.{predecessor,successor}_codebook` (`BF16 [vocab, 256]`) as `selector_{predecessor,successor}.weight` (`BF16`) in `.gguf`.
     - Map 0-based `dflash_config.target_layer_ids` (`[1, 13, 25, 37, 49]`) to 1-based `dflash.target_layers = [2, 14, 26, 38, 50]`, `dflash.logit_scale` from `dflash_config.output_multiplier` (defaulting to target `logit_scale` `0.196116135` when omitted, as in `meta-models/*-assistant`!), and `dflash.final_logit_softcapping` (defaulting to target `20.0` when omitted!). *(Critical finding: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/config.json` omits `output_multiplier` and `final_logit_softcapping` from `dflash_config` because `muse-inference` inherits them from the target model's `lm_head`, whereas `GlimmerDFlash2Config::from_gguf` defaulted missing metadata to `1.0` and `0.0`! Even in `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` we saw `dflash.logit_scale` was NOT in GGUF KV metadata!Wait — look back at our `dflash-nvfp4` GGUF KV dump above: `dflash.logit_scale` and `dflash.final_logit_softcapping` ARE MISSING FROM `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` TOO, SO `GlimmerDFlash2Config::from_gguf` WAS USING `logit_scale = 1.0` AND `softcap = 0.0` INSTEAD OF TARGET `0.19611613` AND `20.0`, FEEDING `5.1×` UNSCALED LOGITS INTO THE MARKOV SELECTOR `top_vals + dot`!!)*

   - **CLI `--bf16` & Unquantized `BF16` HF Checkpoints *(Builder call)*:** Relax the CLI `--bf16` guard in `crates/cli/src/main.rs` so `--bf16` is accepted on Muse Glimmer checkpoints (while continuing to reject `--kv-fp8` and `--kv-bf16`). For unquantized `BF16` HF targets (e.g. `meta-models/Muse-Glimmer-1.5-30B`) as well as `BF16` HF `DFlash-2` drafters, `glimmer_hf.rs` converts large 2D linear matrices to `Canonical::Q8` (`Q8_0`, `.lunatic-glimmer-v1.qsc` / `.lunatic-glimmer-dflash2-v1.qsc`) by default and keeps `Canonical::Bf16` (`.lunatic-glimmer-v1-bf16.qsc` / `.lunatic-glimmer-dflash2-v1-bf16.qsc`) when `--bf16` or `LUNATIC_HF_BF16=1` is set.

### 5.2 Critical DFlash-2 Selector Scale Calibration Discovery & Fix (`crates/cuda/src/glimmer_dflash2.rs`)

Look at what the GGUF header dump of `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` and comparison against Metal (`crates/model/src/glimmer.rs:1037`) revealed:
- In `GlimmerDFlash2Cuda`, `lm_head` projects `d_blk_xn` against **target `output.weight`**, whose raw dot products must be scaled by target `logit_scale = 0.196116135` and softcapped at `20.0` before adding the rank-256 Markov transition bilinear `dot(pred * h_proj, succ)` (`top_vals + dot` in `gl_df2_selector_walk` / `gl_df2_selector_tree`!). Metal's `Draft::build` already inherits `head_params` (`scale = 0.196116135`, `cap = 20.0`) directly from the target model.
- However, `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` only writes `dflash.*` keys from `Muse-Glimmer-1.5-30B-assistant/config.json` — it **omits** `dflash.logit_scale` and `dflash.final_logit_softcapping`!
- `GlimmerDFlash2Config::from_gguf` fell back to `.unwrap_or(1.0)` and `.unwrap_or(0.0)` instead of inheriting `g_tgt`'s `muse-glimmer.logit_scale` (`0.196116135`) and `muse-glimmer.final_logit_softcapping` (`20.0`), multiplying `top_vals` by **`5.10×`** relative to the trained Markov transition `dot` (which is why `gl_df2_selector_tree` previously needed `inv_temp = 0.5` to damp down `5.1×` oversized `s_scores`)!
- **Fix *(Builder call)*:** Pass `g_tgt: Option<&Gguf>` into `GlimmerDFlash2Config::from_gguf(dg, g_tgt, target_vocab)`, inheriting `muse-glimmer.logit_scale` (`0.196116135`) and `muse-glimmer.final_logit_softcapping` (`20.0`) whenever `dflash.logit_scale` / `dflash.final_logit_softcapping` are absent (with `LUNATIC_DF2_LOGIT_SCALE` and `LUNATIC_DF2_SOFTCAP` overrides preserved). Adjust the default tree inverse temperature on properly scaled logits (`1.5..2.5` vs `0.5` when unscaled, verified A/B on live `sparky1` so `tok/rnd` strictly improves over the unscaled `(1.0, 0.0, tree_temp=0.5)` baseline across both `sm_121a` and `sm_120a`).

### 5.3 GB10 UMA Budgeting, `Q6KP`/`Q8P` Screened Head & Unpacked Shortlist (`glimmer.rs`, `glimmer_dflash2.rs`)

1. **UMA `memory_for_slots()` Everywhere in Glimmer:**
   - Add helper `eff_mem_info(ctx: &Context) -> (usize, usize)` returning `(ctx.memory_for_slots(), total)` on integrated `Sm121a` (tracking allocated buffers accurately after weights/KV) and `ctx.mem_info()` on discrete GPUs.
   - Update `runtime::should_prefer_device_embed` (or `GlimmerWeights::load`) so integrated `Sm121a` with `>= 64 GiB` `memory_for_slots()` places `embed_w` (`2.51 GiB` BF16) in `DeviceBuffer` (avoiding host-mapped page-table translation scatter across 202k rows).
   - `auto_fp16_fits` and `n_prefix_slots` use `eff_free`, guaranteeing `FP16` Global KV up to `512K` (`Q8_0` at `1M`) and `8` SWA+`DFlash-2` prefix banks on 128 GB GB10 even when 100 GiB of checkpoints sit in Linux page cache.
2. **`M = 1..32` `Q6KP` & `Q8P` Screened Argmax + Unpacked `df2_w_output`:**
   - In `GlimmerWeights::load` (when `local.n == 1`): call `w_output.enable_q6kp_screen(ctx)` / `w_output.enable_q8p_screen(ctx, kernels, stream)` (automatically activates when `output.weight` is `Q6_K` or `Q8_0`; no-op on `NVFP4`/`BF16`).
   - When `draft_gguf.is_some()` and `(w_output.is_q6kp() || w_output.is_q8p())` and `eff_free >= 1 GiB`, also load `df2_w_output = Some(QscLinear::upload_full(ctx, sc, "output.weight", out_sc, false)?)` (unpacked canonical codes+params) so `Df2QscShortlist::try_build` builds the `102,400`-row shortlist cleanly instead of returning `None`! (Once the shortlist is built, only the `4,096`-row dynamic ring ever copies single rows from `df2_w_output`.)
   - Allocate tiny `d_q6kp_xabs` (`16 * (H / 16) * 4` = `26.6 KiB`) and `d_q6kp_meta` (`16 * 32` = `512 B`) in `GlimmerScratch`, and ensure `need_q8` on the final `output_norm` (`gl_postnorm_res_tap_prenorm_q8` on `il == n_layer - 1`) is `true` whenever `(self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p()) && matches!(head, GlimmerHeadMode::ArgmaxM1 | GlimmerHeadMode::VerifyArgmaxAll)`. Because `f(z) = softcap * tanh(z * logit_scale / softcap)` is strictly monotonically increasing for `logit_scale > 0, softcap > 0` (and tie-breaks by lowest token ID identically), greedy `M = 1` (`Head::ArgmaxM1`) and `M = 2..32` (`Head::VerifyArgmaxAll`) on `Q6KP`/`Q8P` heads dispatch `launch_q6kp_screened_argmax` / `launch_q8p_screened_argmax` directly into `d_next_ids` — chunking `17 <= M <= 32` into two back-to-back `<= 16`-row launches (`m0 = 16`, `m1 = m - 16`, advancing `x_q8`, `x_ds`, and `d_next_ids` byte offsets; `0` new screen kernels, `0` spill risk, `100%` CUDA-Graph capturable!).

### 5.4 Zero-Sync GPU Tree (`16` & `32` Nodes), Exact `16×16` Viterbi DP & On-GPU `T > 0` Sampling

1. **Precomputed `[15, 16, 16]` Markov Transition Table + Zero-Sync GPU-Pipelined `16`/`32`-Node Best-First Tree (`gl_df2_transitions`, `gl_df2_selector_tree`, `glimmer.rs`, `glimmer_dflash2.rs`):**
   - Add a small `gl_df2_transitions` kernel (`grid = [16, steps - 1, 1]`, `block = [256, 1, 1]`) precomputing all `(steps - 1) × 16 × 16` rank-256 bilinear Markov transition scores `<pred[top_i[s-1, p]] * h_proj[s], succ[top_i[s, k]]>` into `d_trans` (`15 × 256 × 4 B = 15 KiB`), plus the `16` anchor-to-step-0 scores `<pred[anchor] * h_proj[0], succ[top_i[0, k]]>`. This single `15 KiB` precomputed table feeds **both** the exact `16×16` Viterbi DP and the `16`/`32`-node best-first tree walk!
   - Generalize `gl_df2_selector_tree` (`2` frontier slots per thread across `256` threads = `512` frontier edges, covering up to `32` expanded parents × `16` children, with exact `pred_scale = 1.0`) to accept `tree_nodes` (`16` or `32`, where node `0` is anchor and nodes `1..tree_nodes` are selected best-first):
     - Each `uint32_t` ancestor bitmask `anc_mask[0..32]` fits all `32` nodes (`bit i` = node `i`, `0 <= i < 32`)!
     - Write proposed tokens directly into `d_out_block[0..tree_nodes]`, parent indices into `d_tree_parents[0..tree_nodes]`, and target verify frame words `fr[0] = pos0`, `fr[1] = tree_nodes`, `fr[2] = 1`, `fr[3..3 + tree_nodes] = anc_mask[0..tree_nodes]` into `d_tree_frame` (`140 B`), copied async on GPU into target `d_tokens` and `d_frame`!
     - Capture both `propose16_tree_graph` / `propose32_tree_graph` and target `graph_verify16` / `graph_verify32` so an entire greedy tree round (`propose_tree` + `verify_tree`) launches back-to-back on `self.stream` with **one** `stream.synchronize()` at the end of the round (`0` mid-round host sync!).
   - Ensure `gl_qk_norm_rope_kv` and `gl_attn_gqa16_tc_part` support `tree_m <= 32` (`fr[3..3 + m]` `uint32_t` ancestor masks, logical depth `__popc(mask) - 1` for RoPE, and `gx = 2` `16`-token tiles `[0..16)` and `[16..32)` per KV head when `m = 32`), and `compact_tree_path` compacts up to `16` accepted path tokens (`max depth <= 1 + 15 = 16`) from physical slots `[0..32)`.
   - **Parity & Quality Gate *(Builder call)*:** `--gpu-parity` tests both `16/16` (`M = 16`) and `32/32` (`M = 32`) block verify vs sequential `M = 1` argmax parity on fixed blocks, and `scripts/glimmer_quality.py` checks `24/24` short-reply parity (longer generations may differ on near-tie GEMM reductions, matching `AGENTS.md`). Benchmark `16`-node vs `32`-node tree on live `sparky1` (`LUNATIC_GLIMMER_TREE=0|16|32`), selecting the faster quality-verified default on 48-SM `Sm121a` while keeping discrete `Sm120a` (`>= 128` SMs) on `16`-node unless opted into `32`.
2. **Exact 15-Step `16×16` Viterbi DP (`gl_df2_selector_viterbi`):**
   - For linear `DFlash-2` (`LUNATIC_GLIMMER_TREE=0`, `--n-draft < 15`, and `T > 0` sampled drafting): consume the precomputed `d_trans` table from `gl_df2_transitions` in 1 CTA (`gl_df2_selector_viterbi`, `block = [32, 1, 1]` or `[256, 1, 1]`) to compute exact 15-step Viterbi DP `dp[s, k] = top_v[s, k] + max_p (dp[s-1, p] + trans[s, p, k])` and backtrack `backptr[1..steps][16]` into `out_block[1..=steps]` (`LUNATIC_GLIMMER_VITERBI=0` reverts to 1-step greedy walk). Runtime on 1 GB10 SM: `< 15 µs`!
3. **On-GPU `T > 0` Seeded Speculative Sampling (`glimmer.rs`, `glimmer_ops.cu`):**
   - On `TP = 1`, unify **both** `M = 1` (`--no-draft`) and speculative (`DFlash-2` / `SuffixDrafter`) `T > 0` sampling on `ink2_sample_rows_f32` (`crates/cuda/cu/inkling2_mtp.cu`) with deterministic stateless position seeds `inkling_sample_seed(seed, emitted_idx)` (`TP = 2` retains `sample_host_logits`).
   - Add `GlimmerHeadMode::AllLogitsScaled` (calling `gl_logit_softcap_argmax` with `apply_in_place = 2` / `num_parts = 0` to apply `logit_scale` + `softcap * tanhf(...)` in-place across `[m, vocab]` `d_logits` without running the argmax reduction).
   - Allocate `d_sample_out` (`[32] u32`) and `d_sample_aux` scratch required by `ink2_sample_rows_f32` in `GlimmerScratch`.
   - When `sample` (`temp > 0`) is active on `TP = 1`:
     - **Single-token / first-token sample:** Run `GlimmerHeadMode::LastLogits` -> `ink2_sample_rows_f32` (`1` row, `inkling_sample_seed(seed, emitted_idx)`) -> read `4` bytes (`0` `808 KB` host copy!).
     - **Speculative round (`SuffixDrafter` `M <= 32` or GPU-pipelined Viterbi `DFlash-2` `M <= 16`):** Enqueue proposal directly on GPU (`enqueue_propose_block` for `DFlash-2`!), verify all `m` tokens with `GlimmerHeadMode::AllLogitsScaled` -> launch `ink2_sample_rows_f32` across all `m` rows (`row_idx = 0..m`, `base_pos = emitted_idx`) -> **one** `stream.synchronize()`, read `m × 4` bytes of `sampled_ids` + `proposed_block`, accept longest prefix where `sampled_ids[j] == block[j + 1]`, and take `bonus = sampled_ids[n_acc]`!
     - **Parity Criterion *(Builder call)*:** On wide-margin synthetic/toy checkpoints (`crates/cuda/tests/`), assert `100%` exact seeded token parity between `M = 1` and `DFlash-2` at `T = 0.6`; on real 30B weights (`perf_glimmer --verify-spec-parity --sampled`), report measured exact-token counts before any `M = 16` vs `M = 1` FP reduction boundary flip (matching `Qwen35Cuda` `DFlash-2` in `AGENTS.md`).

### 5.5 48-SM `sm_121a` Split-K & Kernel Roofline Tuning (`qsc_cuda.rs`, `glimmer.rs`, `glimmer_dflash2.rs`)

1. **Wave-Aware `W4A16` & `W4A4` Small-M Split-K on 48-SM Blackwell (`qsc_cuda.rs:1508, 1609`):**
   - For `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (`gn128 = ceil(rows / 128)`): on `sm_count < 128` (`48` SMs on GB10), `w_qkvg` (`8704` rows -> `gn128 = 68`) and `w_o` (`6656` rows -> `gn128 = 52`) currently get `want_sk = 1` (`68` CTAs on `48` SMs = `1.42` waves -> 58% of wave 2 sits idle; `52` CTAs on `48` SMs = `1.08` waves -> **92% of wave 2 sits idle!**), and `lm_head` (`202,048` rows -> `gn128 = 1579`) gets `sk = 1`.
   - Use `(2 * sm_count).div_ceil(gn128)` (targeting `>= 2 * sm_count = 96` CTAs, e.g. `sk = 2` -> `136` CTAs on `w_qkvg`, `sk = 2` -> `104` CTAs on `w_o`, and `sk = 4` -> `128` CTAs on `DFlash-2` `w_o` `gn128 = 32` / `w_qkv` `gn128 = 48`!) across all `has_nvfp4_hw()` devices.
2. **48-SM Target GQA-16 & `DFlash-2` GQA-4 Attention Split-K (`glimmer.rs:1365`, `glimmer_dflash2.rs:1227`):**
   - In `GlimmerCuda::select_decode_split_k` (`nkv = 2`): on `sm_count < 128` (`48` SMs), scale `M = 1` Global Split-K to `(sm_count / nkv) = 24` (`2 × 24 = 48` CTAs = exact 1 full wave on GB10, vs `16` = `32` CTAs leaving 16 SMs idle!), SWA Split-K to `8` (`16` CTAs at `M = 1`, `48` CTAs at `wide_q256`), and `wide_q256` (`M = 9..16`, `gx = 1`) Global Split-K to `(sm_count / nkv) = 24` (`48` CTAs = exact 1 wave, vs hardcoded `8` = `16` CTAs leaving **2/3 of GB10's SMs idle** during `M = 16` tree verification!).
   - In `GlimmerDFlash2Cuda` (`nkv = 8`): replace `.clamp(20, 24)` (`160` CTAs on `48` SMs = `3.33` uneven waves) with wave-aligned `((sm_count as usize * 2) / nkv).clamp(6, 24)` -> `12` splits × `8` KV heads = **`96` CTAs = exact `2.0` waves on 48-SM GB10** (while keeping `21..23` on `170..188`-SM discrete Blackwell).
3. **Ephemeral Prefix-Slot `eval_logits_batch` for `/v1/systemone` & `/v1/decisions` (`serve/src/lib.rs`, `glimmer.rs`) *(Builder call — sequential suffix evaluation over exact cached prefix)*:**
   - Implement `prime_prefix_with_policy(&mut self, prefix: &[u32], ephemeral: bool)` and `eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]])` on `GlimmerCuda` (`CudaGraph::Glimmer`) using the exact-prefix `PrefixSlot` restore + sequential suffix pattern (no segmented `glimmer_ops.cu` prefill kernel modifications needed!):
     - Evaluate `prefix` once and snapshot SWA KV + `DFlash-2` rings into an ephemeral/reserved `PrefixSlot` (so `/v1/decisions` and `/v1/systemone` never evict warm chat conversation banks when `prefix_slots.len() >= 2`).
     - For each suffix `q` (`0..Q`), reject empty suffixes (`Err("empty suffix in eval_logits_batch")`), restore the exact `prefix` SWA snapshot (`< 0.8 ms` `DtoD` of `163.5 MiB` on GB10, keeping Global KV `[0..prefix.len())` intact in-place and truncating `gpu_kv_tokens`/`tok_hist` to `prefix.len()`), and evaluate only `suffixes[q]`, guaranteeing `0.000000` reverse-order logit delta (`BAT = 100.0`) by construction.
4. **Catalog & Probe Alignment *(Builder call)*:**
   - Preserve existing `muse-glimmer-1.5-30b` quant names and TP rules in `crates/cli/src/{catalog.rs, probe.rs}` so all existing `probe.rs` tests remain valid; update the `"NVFP4"` notes to document both `unsloth/Muse-Glimmer-1.5-30B-GGUF` and direct HF `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`+ -NVFP4-assistant`) support on `nvidia-dgx-spark`, `nvidia-n1x`, and `nvidia-blackwell`.

### 5.6 Builder Calls Settled in This Spec

1. **Tokenizer loading for HF directories:** Load `Tokenizer::from_hf_dir(dir)` directly for runtime chat/template encoding while embedding the vocab token string table (`0..vocab_size`) into `.lunatic-glimmer-v1.gguf` so `Df2QscShortlist`'s `ascii_mask` heuristic works identically across HF directories and GGUF files.
2. **HF `DFlash-2` auto-discovery order:** Check explicit `--draft`/`--dflash` (file or HF dir) -> `LUNATIC_GLIMMER_DFLASH` -> `<model_dir>/dflash*`, `<model_dir>/*assistant*`, `<parent>/*NVFP4-assistant*`, `<parent>/*assistant*`, `<parent>/dflash*` (matching `hidden_size == cfg.n_embd`), preferring `NVFP4` drafters with `NVFP4` targets when multiple exist.
3. **Default tree width (`16` vs `32`) on GB10:** Implement both `16` and `32` in `gl_df2_selector_tree` + `verify_tree_greedy`; pick the default on `Sm121a` purely from measured A/B median `tok/s` + `24/24` `glimmer_quality.py` verification on `sparky1` (exposing `LUNATIC_GLIMMER_TREE=0|16|32` for deterministic A/B benchmarking).
4. **Perf harness (`perf_glimmer`):** Extend `perf_glimmer` to accept HF directories (`--model <hf_dir>`, `--dflash <hf_dir|gguf>`), `--sampled` (`T = 0.6, top_k = 64, top_p = 0.95`), `--verify-spec-parity` (greedy & sampled `DFlash-2` vs `M = 1`), `--prefix-test`, and `--niah <len>` so every claim in `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` is reproducible with one CLI binary.
