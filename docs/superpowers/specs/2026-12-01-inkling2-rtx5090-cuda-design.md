# Inkling 2 Mini Native 4-Bit (`sm_120a` CUDA) Support on RTX 5090 (`lunatic-local`)

**Date:** 2026-12-01  
**Status:** Approved

## 1. Intent & Why

`lunatic-local` currently runs Inkling 2 Mini (`inkling2_loop`, 26.1B total / ~3–5.4B active MoE, 24 physical layers / 48 logical visits) only through its UMA Vulkan backend (`crates/vk`, GGUF + `.qsc` sidecar), tuned for Intel Panther Lake iGPUs (~36.8 tok/s with DSpark).

We want first-class **NVIDIA RTX 5090 (`sm_120a` consumer Blackwell, 32 GB GDDR7 @ 1,792 GB/s)** support in `lunatic-local`, starting with **Thinking Machines' native 4-bit checkpoint** (`thinkingmachines/Inkling-2-Mini`: native `NVFP4` routed experts in L0–19, `MXFP8` routed experts in L20–23, `BF16` dense weights, plus native 8-token `mtp.safetensors` DSpark drafter), and benchmarking both speed and accuracy head-to-head against latest upstream `llama.cpp` CUDA (`sm_120`) on a rented fast US RTX 5090 once local compilation and parity tests are green.

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Feature-gated native `sm_120a` CUDA backend (`crates/cuda`, `--features cuda`):**
   - Port a lean, single-slot slice of the proven `sm_120a` CUDA kernels and runtime from `../lunatic-latest/lunatic` (`inkling2_moe_sm120.cu`, `inkling2_attn.cu`, `inkling2_norm_res.cu`, `inkling2_sconv.cu`, `inkling2_mtp.cu`) into `lunatic-local`.
   - Execute L0–19 experts on hardware `OMMA.SF.16864` (`m16n8k64` `e2m1` NVFP4 + `ue4m3` scales + `fouroversix_mae` hardware PTX activation quantizer) and L20–23 experts on hardware `QMMA.SF.16832` (`m16n8k32` `e4m3` MXFP8 + `ue8m0` scales), with `HMMA.16816` BF16 FlashAttention-2 prefill, GQA-3 Split-KV decode/verify, cuBLAS/W8A16 FP8 linear projections, and CUDA Graph capture for both plain (`m = 1`) and 8-token DSpark (`bs = 8`) decode.
2. **Direct native safetensors + HF tokenizer loading:**
   - Load Thinking Machines' untouched checkpoint directory (`config.json`, `hf_quant_config.json`, `model-00001-of-00001.safetensors`, optional `mtp.safetensors`, `tokenizer.json`) directly via mmap with zero GGUF re-quantization or `.qsc` sidecar step.
   - Extend `crates/tokenizer` (`Tokenizer::from_hf_dir`) to parse `tokenizer.json` + `config.json` into the existing pure-Rust `PRE_GPT4O` byte-level BPE tokenizer (~60 LOC, zero C++/onig dependencies).
3. **32 GB RTX 5090 VRAM fit (~20.5 GiB resident at 32K context):**
   - Skip uploading the 642 MB `visual.*` ViT weights in this text-first phase; allocate static contiguous SWA ring (`160 MiB`) + global KV (`32 KiB/tok`, e.g. `1.0 GiB` @ `ctx = 32,768`) + bounded chunked-prefill work buffers (`--chunk 2048` or `4096`, `< 0.9 GiB`), leaving `> 10 GiB` headroom on a 32 GB RTX 5090 (supporting up to `128K–256K` context).
4. **Full local verification before renting hardware:**
   - Compile real `sm_120a` cubins locally with `/usr/local/cuda-13.1/bin/nvcc` (`V13.1.115`) alongside `sm_75` fallback cubins, and pass synthetic `toy_ckpt` CPU-vs-GPU parity + lossless `bs = 8` DSpark rollback tests on this machine's local Turing T400 (`sm_75`) before renting any cloud GPU.
   - Keep default `cargo test --workspace` (Vulkan, no `--features cuda`) 100% green and untouched, and ensure the CUDA runtime path never loads `libvulkan.so.1` so headless CUDA containers work out of the box.
5. **Head-to-head RTX 5090 benchmark & PPL comparison vs latest `llama.cpp`:**
   - Rent a fast US RTX 5090 via `vastai`, benchmark `lunatic-local` (plain `m = 1` + 8-token DSpark, plus BF16 vs W8A16 FP8 unembed/MTP ablation) against latest upstream `llama.cpp` CUDA (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`, `ggml-org/Inkling-2-Mini-GGUF:NVFP4` plain + `dspark-Inkling-2-Mini-Q8_0.gguf`) on `pp512`, `pp4096`, `tg128`, `tg512`, VRAM, and PPL (`pos = 0..1400` crossing SWA-1024), record results in `README.md`, and immediately destroy the rented instance.

### Non-Goals (Phase 1)
- 23-layer ViT multimodal image input (`visual.*` tensors exist in the checkpoint and inventory skips/ignores them cleanly; text-only first).
- Multi-slot concurrent batching, CUDA VMM 2 MiB page pools, `PrefixCache`, `lt-sched`, or multi-GPU TP/EP (`lunatic-local` is a single-slot local server/CLI).
- Datacenter `sm_100a`/`sm_103a` `tcgen05` kernels (`inkling2_moe_tc.cu` is B200/B300-only; RTX 5090 is `sm_120a`).
- GGUF loading on the CUDA path (`Vulkan` continues to serve `.gguf` models; `CUDA` loads native HF safetensors directories).

### Anti-Goals
- Permanently upcasting NVFP4 or MXFP8 expert weights to BF16 in VRAM (blows 32 GB RTX 5090 VRAM to >50 GB).
- Leaving any rented Vast.ai GPU instance running after benchmarks complete.
- Breaking default builds on machines without CUDA installed.

## 3. Constraints

- **Hardware ceiling:** 1× NVIDIA RTX 5090 (`sm_120a`, compute capability `12.0`, 32 GB GDDR7, 1,792 GB/s, 96 MiB L2). Peak VRAM across weights + MTP + KV + scratch + cuBLAS + CUDA Graphs must stay comfortably below `31.0 GiB` (`~20.5 GiB` at `ctx = 32,768`).
- **CUDA toolchain & driver compatibility:** Local machine has `/usr/local/cuda-13.1/bin/nvcc` (`V13.1.115`) and a T400 (`sm_75`). `cudarc` uses `dynamic-loading` (`cuda-13000`); the rented Vast.ai RTX 5090 host/container must have a CUDA 13-compatible driver (`>= 580`) and CUDA 13 runtime (`libcublas.so.13`), or build directly on the rented host's native CUDA toolkit if it runs CUDA 12.8/12.9.
- **Faithful native weights:** `model-00001-of-00001.safetensors` L0–19 NVFP4 and L20–23 MXFP8 expert blocks/scales are uploaded verbatim. Optional row-wise E4M3 FP8 quantization (`INK_FP8_UNEMBED`, `INK_FP8_MTP`) applies only if enabled and verified lossless on PPL/greedy parity.

## 4. Approaches Considered

1. **Approach A *(Chosen)* — Lean single-slot `sm_120a` CUDA runner over native safetensors (`thinkingmachines/Inkling-2-Mini` + `mtp.safetensors`):**
   - Reuses battle-tested `sm_120a` block-scaled Tensor Core kernels (`OMMA.SF.16864` NVFP4 + `QMMA.SF.16832` MXFP8 + `HMMA.16816` FA2 + 8-token DSpark + CUDA Graphs) stripped down to single-slot local serving. Preserves 100% of Thinking Machines' native mixed-precision checkpoint, fits in ~20.5 GiB on 32 GB RTX 5090, and validates locally on `sm_75` before cloud rental.
2. **Approach B *(Rejected)* — GGUF-only `sm_120a` CUDA runner (`Inkling-2-Mini-NVFP4.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`):**
   - Drops native `MXFP8` L20–23 experts, `BF16`/FP8 Tensor Core prefill, and native 8-token `mtp.safetensors` DSpark (`n_draft = 3` cap in GGUF), while requiring brand-new `Q8_0` CUDA Tensor Core GEMM kernels.
3. **Approach C *(Rejected for Phase 1)* — Approach A + on-load `Inkling-2-Mini-NVFP4.gguf` adapter:**
   - Adds ~200 LOC of GGUF-to-CUDA loader code not needed to ship and benchmark native 4-bit support first.

## 5. Architecture & Component Design

### 5.1 Workspace & Feature Gating
```
crates/
  cuda/        [NEW] CUDA driver/stream/graph/cuBLAS wrappers, nvcc build.rs + cu/*.cu,
                     safetensors mmap reader, CPU toy oracle, single-slot InklingCuda + MtpCuda
  tokenizer/   [MOD] Add Tokenizer::from_hf_dir(&Path) reading tokenizer.json + config.json
  model/       [MOD] Gate `vk`/`kernels` GPU modules behind `default = ["vulkan"]` so pure-CUDA
                     hosts without `glslc` compile `SampleCfg`/pure types cleanly
  serve/       [MOD] Features `default = ["vulkan"]`, `cuda`; Engine holds Backend::Vulkan | Backend::Cuda
  cli/         [MOD] Features `default = ["vulkan"]`, `cuda`; wire directory checkpoints into
                     `lunatic-local serve` and `perf_inkling`
```
- Building with default features (`cargo build` / `cargo test --workspace` on Vulkan dev boxes with `glslc`) compiles zero CUDA crates and preserves existing behavior 100%.
- Building with `--no-default-features --features cuda` compiles `lunatic-local` and `perf_inkling` on CUDA-only hosts (including this machine and headless Vast.ai containers) with **zero `glslc` or `libvulkan` build/runtime dependency**; `--features vulkan,cuda` enables both backends together when both toolchains are installed.
- `crates/cuda/build.rs` compiles `cu/*.cu` into `$OUT_DIR/cubins/*.cubin` for `CUDA_SM` (default `sm_120a`) using `NVCC` (probing `/usr/local/cuda-13.1/bin/nvcc`, then `/usr/local/cuda/bin/nvcc`, then `nvcc`), and optionally compiles `$OUT_DIR/cubins-extra/*.cubin` when `CUDA_EXTRA_ARCH` (e.g. `sm_75`) is set.

### 5.2 CUDA Kernels (`crates/cuda/cu/`)
Ported directly from `../lunatic-latest/lunatic/crates/lf-kernels/cu/` (excluding `sm_100a`-only `inkling2_moe_tc.cu` and `inkling2_vision.cu`):
- `common.cuh` & `inkling2_common.cuh`: C argument structs (`#[repr(C)]` mirrored in `crates/cuda/src/params.rs`) + E2M1/E4M3/BF16/PDL helpers.
- `inkling2_moe_sm120.cu`: fused `ink2_moe_prep_fused` (dynamic `fouroversix_mae` NVFP4 / MXFP8 activation quantizer + BF16 router GEMV + top-8 + expert offsets), `OMMA.SF.16864` NVFP4 grouped `w13` (fused SiTU/SwiGLU softcap) & `w2` (`L0–19`), `QMMA.SF.16832` MXFP8 grouped `w13` & `w2` (`L20–23`), and `#else` `sm_75` warp-shuffle software emulation.
- `inkling2_attn.cu`: `cp.async` `HMMA.16816` BF16 FlashAttention-2 prefill (`ink2_gqa_prefill_tc`) with exact relative log-distance bias (`d_rel = 16`), Q/R L2 clipping (`tau` log-scaling past `8192`), per-token attention sink, and sigmoid output gate; plus `ink2_gqa_decode_g3_splitk` (`m = 1`) and `ink2_gqa_verify_tc_splitk` (`bs = 8` verify).
- `inkling2_norm_res.cu`: `ink2_embed_Lookup`, `ink2_attn_res_dual_norm_cat`, `ink2_attn_prep_fused`, vectorized loop controllers (`ink2_ctrl_down_batched`, `ink2_ctrl_up_batched`), row-wise E4M3 FP8 quantizer + W8A16 Tensor Core GEMM (`ink2_w8a16_gemm_tc`), `ink2_softcap_logits`, and 2-stage greedy/sampled token selection.
- `inkling2_sconv.cu`: `ink2_sconv_2d_fwd`, `ink2_moe_combine_sconv_2d`, and `ink2_sconv_commit` (exact ShortConv rollback on partial draft acceptance).
- `inkling2_mtp.cu`: 3-layer DSpark block-diffusion drafter (`block_size = 8`, target taps at visits `[5, 23, 41, 48]`, `mix_rmsnorm`, 3 dense Q8/BF16/FP8 layers, fused 7-step `markov_head` RNN + folded `lm_head` vocab scorer).

### 5.3 Single-Slot `InklingCuda` Runner (`crates/cuda/src/runner.rs` & `mtp.rs`)
Strips all multi-slot / VMM / PrefixCache / scheduler machinery down to clean single-sequence methods matching `InklingGpu`'s ergonomics in `lunatic-local`:
- `InklingCuda::open(ckpt_dir: &Path, ctx: usize, chunk: usize, load_mtp: bool) -> Result<Self>`:
  - Parses `config.json` + `hf_quant_config.json`, mmaps `model*.safetensors` (supporting both single-file `model-00001-of-00001.safetensors` and sharded `model.safetensors.index.json`), validates LLM tensor shapes/dtypes, uploads LLM weights (packing `[wq; wr; gate; sink; wk; wv]` per layer as in `weights.rs`; skipping `model.visual.*`), and optionally loads `mtp.safetensors` (`bs = 8`).
  - Allocates one static slot: `160 MiB` SWA KV ring (`[40, 1024, 8, 128]` K & V in BF16), `ctx * 32 KiB` global KV (`[8, ctx, 8, 128]` K & V in BF16, default `ctx = 32768` on CUDA CLI if unspecified or honoring `--ctx`), `48`-visit ShortConv state + `bs = 8` verify conv arena, and `chunk`-sized scratch buffers (`default chunk = 2048` or `4096`).
  - Pre-captures two single-slot CUDA Graphs on warmup/first call:
    1. `graph_decode_m1`: 1-token plain decode (`m = 1`) updating device-resident `[pos]` scalar in-place before replay.
    2. `graph_verify_bs8` + `graph_mtp_draft`: 8-token DSpark target verification + 8-token DSpark draft proposal.
- Execution API:
  - `reset(&mut self) -> Result<()>` (zeros conv state & resets `pos = 0`).
  - `prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32>` (processes prompt in `<= chunk` slices via `ink2_gqa_prefill_tc`, computing tail logits + next token and seeding MTP KV/taps when DSpark is active).
  - `step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)>` (teacher-forced evaluation returning `(argmax, softcapped_f32_logits[..200058])` for `--ppl` and parity tests).
  - `generate_stream(&mut self, ids: &[u32], max_new: usize, sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<CudaSpecStats>`:
    - Uses `bs = 8` DSpark speculative verify+draft when `mtp` is loaded (greedy exact verification for `temp <= 0.0`, rejection/Gumbel verification or `m = 1` sampled step for `temp > 0.0`), or `m = 1` CUDA-graphed decode when `--no-draft` is passed.

### 5.4 CLI, HTTP Server & Benchmark Integration
- `crates/tokenizer`: `Tokenizer::from_hf_dir(dir)` loads `<dir>/tokenizer.json` + `<dir>/config.json` (`eos_token_id`, plus `<|end_message|>` `200010` stop handling already in `serve`).
- `crates/serve`: `Engine::open_with_draft(model_path, draft_path, n_draft, ctx)` checks `model_path.is_dir()`:
  - When `is_dir()` under `--features cuda`, opens `Tokenizer::from_hf_dir(model_path)` and `InklingCuda::open(model_path, ctx, 4096, use_mtp)` without touching `gguf`, `sidecar`, or `vk::Gpu`.
  - Without `--features cuda`, passing a directory returns a clear error instructing to build with `--features cuda`.
- `crates/cli`:
  - `lunatic-local serve <path> [--no-draft] [--port N] [--ctx N]` supports both `.gguf` and HF checkpoint directories (fixing `main.rs`'s positional parser so boolean `--no-draft` does not consume the next positional arg, and also treating `--n-draft 0` as plain `m = 1`).
  - `perf_inkling` accepts `--model <path>` (default `models/Inkling-2-Mini-UD-IQ4_XS.gguf`, or HF directory `/path/to/Inkling-2-Mini` under `--features cuda`), `--no-draft`, `--ctx <N>`, `--chunk <N>`, `--pp <N>`, `--iters <N>`, and `--ppl <file>`.

## 6. Verification & RTX 5090 Benchmark Plan

### Phase A — Local Verification (T400 `sm_75` + `/usr/local/cuda-13.1/bin/nvcc`, $0 cloud cost)
1. `cargo test --workspace` (default Vulkan build, no `cuda` feature) passes cleanly.
2. `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release --features cuda --workspace`:
   - Compiles all `sm_120a` Blackwell cubins cleanly (catching any PTX/register/struct mismatch locally).
   - Runs `toy_ckpt` (`inkling2_loop`, NVFP4 + MXFP8 + 2-pass core loop + 3-layer MTP) on the local T400 (`sm_75` fallback):
     - Teacher-forced GPU logits match pure-Rust CPU oracle (`top-1 = 100%`, max abs diff `< 0.05`).
     - `bs = 8` DSpark speculative decode produces **bit-identical** greedy tokens to plain `m = 1` decode across multi-round partial acceptances & ShortConv rollbacks.
     - `Tokenizer::from_hf_dir` matches expected token IDs on Inkling chat templates, contractions, numbers, and `<|end_message|>` specials.

### Phase B — Rented US RTX 5090 Test & `llama.cpp` Comparison (`vastai`)
1. Search Vast.ai (`vastai search offers`) for a verified US single-RTX-5090 host (`gpu_name=RTX_5090 num_gpus=1 geolocation=US inet_down>=1000 disk_space>=120`), rent on-demand, run preflight (`nvidia-smi`, CC `12.0`, PCIe BW, GDDR7 clocks), and stage `lunatic-local`.
2. Download on fast US link (`hf download`):
   - `thinkingmachines/Inkling-2-Mini` (`~20.1 GB`, for `lunatic-local`).
   - `ggml-org/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-NVFP4.gguf`, `17.6 GB`) + `unsloth/Inkling-2-Mini-GGUF` (`dspark-Inkling-2-Mini-Q8_0.gguf`, `481 MiB`, for `llama.cpp`).
3. Build clean upstream `llama.cpp` `HEAD` (`cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release`).
4. Run head-to-head matrix (with thermal/clock stabilization between runs):
   - **Accuracy & PPL:**
     - `perf_inkling --model /models/Inkling-2-Mini --ppl README.md` (`pos = 0..1400`, crossing `pos = 1024` SWA boundary) + plain-vs-DSpark 5-prompt greedy parity (~500 tokens).
     - `llama-perplexity -m /models/Inkling-2-Mini-NVFP4.gguf -f README.md -ngl 99 -fa 1` for PPL reference.
   - **Throughput (`pp512`, `pp4096`, `tg128`, `tg512`, VRAM GiB):**
     - `lunatic-local` plain (`m = 1`, CUDA Graph, `--no-draft`).
     - `lunatic-local` + native 8-token DSpark (`bs = 8`, CUDA Graph; compare BF16 vs `INK_FP8_UNEMBED=1 INK_FP8_MTP=1` and keep the faster lossless default).
     - `llama.cpp` CUDA plain (`llama-bench` / `llama-cli -ngl 99 -fa 1` on `Inkling-2-Mini-NVFP4.gguf`).
     - `llama.cpp` CUDA + DSpark (`llama-speculative` / `llama-server --draft-max 3 -md dspark-Inkling-2-Mini-Q8_0.gguf`).
   - **HTTP Serving Smoke:** `lunatic-local serve /models/Inkling-2-Mini --port 8080` verified on `/v1/chat/completions` and `/v1/messages` (streaming SSE).
5. Harvest benchmark logs locally, **destroy the Vast.ai instance immediately (`vastai destroy instance <id>`) and verify zero active instances (`vastai show instances`)**, then update `README.md` with the RTX 5090 results.

## 7. Builder Calls & Open Details Left to Implementation

- **Builder calls settled in this spec:**
  - *Single-slot static KV instead of CUDA VMM:* On a single-user local CLI/server with 32 GB VRAM and ~18.2 GiB weights, a static contiguous global KV allocation (`1.0 GiB` @ `32K` ctx, `4.0 GiB` @ `128K` ctx) eliminates ~600 LOC of VMM page-table management with zero performance downside.
  - *Skip 642 MB ViT upload in Phase 1:* Keeps startup under ~3s and saves 642 MB VRAM while focusing on native 4-bit text + DSpark vs `llama.cpp`.
  - *Pure-Rust `Tokenizer::from_hf_dir`:* Reuses `crates/tokenizer`'s `PRE_GPT4O` regex and byte-level BPE merger rather than pulling in HuggingFace's `tokenizers`/`onig` C++ dependency tree.
  - *`SampleCfg` parity:* Wire `model::sample::SampleCfg` so HTTP `/v1/chat/completions` and `/v1/messages` support both `temperature == 0` (8-token DSpark greedy) and `temperature > 0` seamlessly.
- **Left to builder during implementation:**
  - Exact internal module split inside `crates/cuda/src/` (`driver/memory/stream/graph/cublas` vs `safetensors/weights/runner/mtp`), provided the public surface stays minimal (`InklingCuda`, `CudaSpecStats`).
  - Whether `perf_inkling` lives as `perf_inkling` or also exposes `lunatic-local bench <ckpt_dir>` (keeping `perf_inkling --model <path>` is required; adding `bench` support is optional).
