# Inkling 2 Mini RTX 5090 (`sm_120a` CUDA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a feature-gated native `sm_120a` Blackwell CUDA backend (`crates/cuda`) to `lunatic-local` that loads Thinking Machines' native 4-bit `thinkingmachines/Inkling-2-Mini` checkpoint (`NVFP4` L0–19 experts + `MXFP8` L20–23 experts + `BF16`/FP8 dense + 8-token `mtp.safetensors` DSpark), verifies locally via `sm_75` emulation on the T400, and benchmarks head-to-head against latest upstream `llama.cpp` CUDA (`sm_120`) on a rented US RTX 5090.

**Architecture:** Port the proven `sm_120a` CUDA kernels (`inkling2_{moe_sm120,attn,norm_res,sconv,mtp}.cu`) and single-slot forward/MTP graph from `../lunatic-latest/lunatic` into a standalone `crates/cuda` crate with static 32 GB-friendly KV/scratch buffers and CUDA Graph capture (`m = 1` decode + `bs = 8` DSpark verify/draft). Extend `crates/tokenizer` with a pure-Rust `Tokenizer::from_hf_dir` loader, split `serve::Engine` into `Backend::Vulkan` vs `Backend::Cuda` (never initializing Vulkan on CUDA runs), wire HF checkpoint directories into `lunatic-local serve` and `perf_inkling`, verify locally on `sm_75` + `sm_120a` cubins, and execute the RTX 5090 accuracy/speed comparison on Vast.ai.

**Tech Stack:** Rust (`crates/{cuda,tokenizer,serve,cli}`), CUDA 13.1 (`nvcc` `sm_120a` + `sm_75` cubins, `cudarc 0.19.10` dynamic driver + cuBLAS), HuggingFace safetensors (`memmap2`), Vast.ai CLI (`vastai`), upstream `llama.cpp` CUDA (`-DCMAKE_CUDA_ARCHITECTURES=120`).

**Spec:** `docs/superpowers/specs/2026-12-01-inkling2-rtx5090-cuda-design.md`

## Global Constraints

- Default workspace builds (`default = ["vulkan"]`, without `cuda`) compile zero CUDA cubins, require neither `nvcc` nor `libcuda.so.1`, and preserve existing Vulkan behavior untouched.
- Pure-CUDA builds (`--no-default-features --features cuda`) skip `vk`/`kernels` (`glslc`) at build time and `libvulkan.so.1` at runtime so CUDA-only machines (`sb1` and headless Vast.ai containers) build and run cleanly; `--features vulkan,cuda` supports both together.
- Peak VRAM on RTX 5090 (`32 GB` GDDR7, `~31.3 GiB` usable) must stay `< 22 GiB` at `ctx = 32,768, chunk = 4096` (skipping `model.visual.*` upload in Phase 1; keeping L0–19 `NVFP4` and L20–23 `MXFP8` weights in native quantized form).
- `bs = 8` DSpark greedy decoding must produce **bit-identical** token sequences to unspeculated `m = 1` decoding across partial acceptances and ShortConv rollbacks.
- Rent the US RTX 5090 **only after** all local `sm_120a` cubin compilation and `sm_75` GPU parity tests pass, and **destroy the Vast.ai instance immediately** after harvesting results (`vastai show instances` verified empty).

## Review Focus

- **HF `tokenizer.json` merge schema variants (`"a b"` strings vs `["a", "b"]` pairs) & Inkling specials:** HuggingFace BPE files emit merges in either format; `Tokenizer::from_hf_dir` must parse both, keep `ignore_merges = true` for `PRE_GPT4O`, and tokenize `<|message_user|><|content_text|>...<|end_message|>` identically to GGUF. Pinned in Task 1.
- **Truncated / out-of-bounds safetensors headers & `model.visual.*` presence:** `Safetensors::open_dir` must reject malformed JSON headers or tensor `[start, end)` offsets past file EOF cleanly (`Err`, never UB slice), and `InklingWeights::load` must ignore `model.visual.*` tensors even when `config.json` includes `vision_config`. Pinned in Task 2 & Task 3.
- **SWA ring wrap + context capacity overflow (`pos + len > ctx`):** Crossing `sliding_window_size` (`64` in toy, `1024` in Mini) must wrap SWA KV cleanly while global KV advances linearly, and exceeding `ctx` must return `Err` before launching any GPU write. Pinned in Task 3.
- **0-accepted / partial-accepted / all-accepted `bs = 8` DSpark rounds & `max_new`/`ctx` tail clamp:** ShortConv caches across all 48 visits must commit exact accepted slot state (`1..=8`), MTP KV/RNN taps `[5, 23, 41, 48]` must advance by `accepted` tokens only, and remaining tokens `< 8` near `max_new` or `ctx` must truncate/clamp cleanly without overrunning buffers. Pinned in Task 4.
- **CLI boolean `--no-draft` flag & directory path without `--features cuda`:** `lunatic-local serve --no-draft <dir>` must not swallow `<dir>` as `--no-draft`'s value, and passing a directory to a non-CUDA build must fail with an explicit `"rebuild with --features cuda"` message instead of a GGUF header error. Pinned in Task 5.

---

## File Map

- Modify: `Cargo.toml` — add workspace deps `cudarc`, `serde`, `serde_json`.
- Modify: `crates/tokenizer/Cargo.toml`, `crates/tokenizer/src/lib.rs`, `crates/tokenizer/tests/parity.rs` — add `Tokenizer::from_hf_dir(&Path)`.
- Create: `crates/cuda/Cargo.toml`, `crates/cuda/build.rs` — optional `cuda` feature (`dep:cudarc`) + parallel `nvcc` cubin compiler (`CUDA_SM` default `sm_120a`, optional `CUDA_EXTRA_ARCH` e.g. `sm_75`).
- Create: `crates/cuda/cu/{common.cuh, params.h, inkling2_common.cuh, inkling2_moe_sm120.cu, inkling2_attn.cu, inkling2_norm_res.cu, inkling2_sconv.cu, inkling2_mtp.cu}` — `sm_120a` + `sm_75`-fallback CUDA kernels ported from `../lunatic-latest/lunatic/crates/lf-kernels/cu/`.
- Create: `crates/cuda/src/{lib.rs, config.rs, safetensors.rs, toy_ckpt.rs, runtime.rs, cublas.rs, params.rs, weights.rs, runner.rs, mtp.rs}` — config/safetensors reader, toy checkpoint writer, CUDA driver/stream/graph/cuBLAS wrappers, single-slot `InklingCuda` + 8-token `MtpCuda` speculative runner.
- Create: `crates/cuda/tests/{kernels_smoke.rs, oracle.rs, runner_parity.rs, mtp_spec.rs}` — safetensors bounds tests, C-vs-Rust param layout + `sm_120a`/`sm_75` kernel smoke test, CPU-vs-GPU looped forward parity, and lossless `bs = 8` DSpark parity tests on local T400 (`sm_75`).
- Modify: `crates/model/Cargo.toml`, `crates/model/src/lib.rs` — gate `vk`/`kernels` GPU modules (`gpu`, `inkling_gpu`, `dspark_gpu`) behind `default = ["vulkan"]` so `model::sample::SampleCfg` + CPU modules build without `glslc` under `--no-default-features`.
- Modify: `crates/serve/Cargo.toml`, `crates/serve/src/lib.rs`, `crates/serve/tests/pure.rs` — `default = ["vulkan"]` + optional `cuda` feature, `Backend::Vulkan | Backend::Cuda` split, HTTP streaming test on `toy_ckpt`.
- Modify: `crates/cli/Cargo.toml`, `crates/cli/src/main.rs`, `crates/cli/src/bin/perf_inkling.rs`, `README.md` — `default = ["vulkan"]` + optional `cuda` feature, `--no-draft` boolean flag fix, `perf_inkling --model <dir>` benchmark/PPL modes, RTX 5090 vs `llama.cpp` benchmark report.

---

### Task 1: Pure-Rust `Tokenizer::from_hf_dir` (`crates/tokenizer`)

**Files:**
- Modify: `Cargo.toml`
- Modify: `crates/tokenizer/Cargo.toml`
- Modify: `crates/tokenizer/src/lib.rs`
- Modify: `crates/tokenizer/tests/parity.rs`

**Interfaces:**
- Produces: `Tokenizer::from_hf_dir(dir: &std::path::Path) -> anyhow::Result<Self>` in `crates/tokenizer/src/lib.rs`.

- [ ] **Step 1: Write failing tests in `crates/tokenizer/tests/parity.rs`**

Add two unit tests using `tempfile::tempdir()`:
1. `hf_dir_parses_string_and_array_merges_and_specials`: writes a minimal Inkling-shaped `tokenizer.json` (`model.vocab`, `model.merges` tested once as `["Ġ t", "Ġt h"]` strings and once as `[["Ġ", "t"], ["Ġt", "h"]]` pairs, `model.ignore_merges = true`, `added_tokens` containing `<|message_user|>` `200007`, `<|content_text|>` `200015`, `<|end_message|>` `200010`, `<|content_model_end_sampling|>` `200006`) + `config.json` (`{"eos_token_id": 200006, "model_type": "inkling2_loop"}`), calls `Tokenizer::from_hf_dir(dir.path())`, and asserts:
   - `tok.bos() == None` and `tok.eos() == 200006`
   - `tok.encode("<|message_user|><|content_text|> the<|end_message|>")` produces exact expected IDs with specials isolated and `ignore_merges` honored
   - `tok.decode(&ids)` round-trips UTF-8 text accurately.
2. `hf_dir_missing_tokenizer_json_errors`: empty dir returns `Err`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p tokenizer`
Expected: FAIL (`Tokenizer::from_hf_dir` not found).

- [ ] **Step 3: Implement `Tokenizer::from_hf_dir` in `crates/tokenizer/src/lib.rs`**

Add `serde = { version = "1", features = ["derive"] }` and `serde_json = "1"` to `[workspace.dependencies]` in root `Cargo.toml`, wire `serde_json.workspace = true` in `crates/tokenizer/Cargo.toml`, and implement `Tokenizer::from_hf_dir(dir: &Path) -> Result<Self>`:
- Parse `<dir>/tokenizer.json` (`model.vocab: Map<String, u64>`, `model.merges`: accept either `Value::String("l r")` split at first space after byte 0 or `Value::Array([l, r])`, `added_tokens`: insert into `id_of`/`tok_text` and register entries with `special == true && content.len() > 2` in `specials` sorted longest-first).
- Read optional `<dir>/config.json` for `eos_token_id` (supporting scalar u64 or first element of array) and `model_type`. Select `(PRE_GPT4O, true, None)` when `model_type` starts with `"inkling2"` or `id_of.contains_key("<|end_message|>")` (fallback `eos = 200006`), else `(PRE_QWEN35, model.ignore_merges.unwrap_or(false), bos)`.

- [ ] **Step 4: Run tokenizer tests**

Run: `cargo test -p tokenizer`
Expected: PASS (all existing GGUF parity tests + 2 new `hf_dir` tests green).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml Cargo.lock crates/tokenizer/Cargo.toml crates/tokenizer/src/lib.rs crates/tokenizer/tests/parity.rs
git commit -m "feat(tokenizer): add pure-Rust Tokenizer::from_hf_dir for Inkling 2 safetensors"
```

---

### Task 2: `crates/cuda` Runtime, `sm_120a`/`sm_75` Cubin Build, Safetensors Reader & Toy Checkpoint

**Files:**
- Modify: `Cargo.toml`
- Create: `crates/cuda/Cargo.toml`
- Create: `crates/cuda/build.rs`
- Create: `crates/cuda/cu/{common.cuh, params.h, inkling2_common.cuh, inkling2_moe_sm120.cu, inkling2_attn.cu, inkling2_norm_res.cu, inkling2_sconv.cu, inkling2_mtp.cu}`
- Create: `crates/cuda/src/{lib.rs, config.rs, safetensors.rs, toy_ckpt.rs, runtime.rs, cublas.rs, params.rs}`
- Create: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces (always available, even without `--features cuda`):
  - `cuda::config::{Inkling2Config, Inkling2TextConfig, Inkling2LoopConfig, Inkling2MtpConfig, Inkling2QuantConfig, ExpertPrecision}` (`Inkling2Config::load(dir: &Path) -> Result<Self>`, `Inkling2QuantConfig::load_optional(dir: &Path, n_layers: usize) -> Result<Option<Self>>`).
  - `cuda::safetensors::{Safetensors, Dtype, TensorView}` (`Safetensors::open_dir(dir: &Path) -> Result<Self>`, `Safetensors::open_file(path: &Path) -> Result<Self>`, `has(&self, name: &str) -> bool`, `get(&self, name: &str, dtype: Dtype, shape: &[usize]) -> Result<&[u8]>`).
  - `cuda::toy_ckpt::{toy_inkling2_config, write_toy_checkpoint(dir: &Path, looped: bool, with_mtp: bool) -> Result<Inkling2Config>}` (`6` layers: `L0..4` NVFP4 + `L4..6` MXFP8, `hidden=256`, `head_dim=128`, `sliding_window_size=64`, optional 2-pass loop & 3-layer MTP).
- Produces (behind `#[cfg(feature = "cuda")]`):
  - `cuda::runtime::{Sm, Context, Stream, DeviceBuffer, Graph, GraphExec, LaunchConfig, Kernels}` + `cuda::cublas::Blas` + `cuda::params::*` (`#[repr(C)]` kernel arg structs).

- [ ] **Step 1: Scaffold `crates/cuda` and write failing safetensors + CUDA kernel smoke tests in `crates/cuda/tests/kernels_smoke.rs`**

Add `cudarc = { version = "0.19.10", default-features = false, features = ["driver", "dynamic-loading", "cuda-13000", "cublas", "std"] }` and `serde`/`serde_json` to root `Cargo.toml`. Create `crates/cuda/Cargo.toml` with `[features] default = []`, `cuda = ["dep:cudarc"]`.  
Write `crates/cuda/tests/kernels_smoke.rs` with:
1. Always-on unit tests:
   - `toy_checkpoint_roundtrips_and_validates_shapes`: writes `toy_ckpt` (`looped = true, with_mtp = true`), opens `Safetensors::open_dir` + `Safetensors::open_file("mtp.safetensors")`, asserts NVFP4 `blocks`/`scales` and MXFP8 `blocks`/`scales` shapes/dtypes.
   - `safetensors_rejects_truncated_and_oob_offsets`: crafts a safetensors file whose JSON `data_offsets` exceed file length and asserts `Safetensors::open_file` returns `Err` (no panic/UB).
2. `#[cfg(feature = "cuda")]` GPU tests:
   - `cubins_compile_for_sm120a_and_load_all_ink2_kernels_on_device`: asserts `cuda::BUILD_SM == "sm_120a"`, opens device `0`, loads `Kernels::new(&ctx, sm)` (selecting `CUBINS` on `sm_120a` or `CUBINS_EXTRA` on `sm_75`), verifies all required `ink2_*` entrypoints resolve, runs `ink2_rmsnorm` + `ink2_moe_prep_fused` + `ink2_nvfp4_w13_swiglu_sm120` + `ink2_mxfp8_w13_swiglu_sm120` + `Graph` capture/replay on synthetic small buffers, and asserts finite non-zero output matching reference math.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p cuda`
Expected: FAIL (unimplemented modules).

- [ ] **Step 3: Port `cu/*.cu`, `build.rs`, `safetensors.rs`, `config.rs`, `toy_ckpt.rs`, `runtime.rs`, `cublas.rs`, and `params.rs`**

- Copy & trim `common.cuh` (removing DeepSeek-only `params_core.h` dependency so only `stdint.h`/`cuda_fp16.h`/`cuda_bf16.h`/`float.h` are needed), `inkling2_common.cuh`, `inkling2_moe_sm120.cu`, `inkling2_attn.cu`, `inkling2_norm_res.cu`, `inkling2_sconv.cu`, and `inkling2_mtp.cu` from `../lunatic-latest/lunatic/crates/lf-kernels/cu/`.
- Implement `crates/cuda/build.rs`: no-op when `CARGO_FEATURE_CUDA` is unset; when set, locate `NVCC` (`$NVCC`, `/usr/local/cuda-13.1/bin/nvcc`, `/usr/local/cuda/bin/nvcc`, `nvcc`), compile all 5 `.cu` files in parallel for `CUDA_SM` (default `sm_120a`) into `CUBINS` and, if `CUDA_EXTRA_ARCH` is non-empty, into `CUBINS_EXTRA`.
- Implement bounds-checked `safetensors.rs` (single-shard `model.safetensors` / `model-00001-of-00001.safetensors` + sharded `model.safetensors.index.json`), `config.rs` & `toy_ckpt.rs` (ported from `lf-model::inkling2`, omitting vision patches/tensors or making vision optional), and `#[cfg(feature = "cuda")]` `runtime.rs` (`Context`, `Stream`, `DeviceBuffer`, `Graph`/`GraphExec`, `Kernels`), `cublas.rs` (`Blas`), and `params.rs` (`inkling2_params.rs`).

- [ ] **Step 4: Verify both pure-Rust (no-CUDA) tests and `sm_120a` + `sm_75` CUDA test suite**

Run:
1. `cargo test -p gguf -p quant -p sidecar -p tokenizer -p cuda` (pure-Rust crates without `nvcc` or `glslc`)
2. `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p cuda --features cuda -- --nocapture`
Expected: PASS — all 5 `.cu` files compile cleanly for **both** `sm_120a` (Blackwell PTX `OMMA.SF.16864` / `QMMA.SF.16832`) and `sm_75`, and `kernels_smoke` passes on the local T400.

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml Cargo.lock crates/cuda
git commit -m "feat(cuda): add sm_120a/sm_75 Inkling 2 CUDA kernels, runtime, and safetensors loader"
```

---

### Task 3: Single-Slot `InklingCuda` Forward Pass + CPU Oracle Parity (`crates/cuda`)

**Files:**
- Create: `crates/cuda/src/weights.rs`
- Create: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/lib.rs`
- Create: `crates/cuda/tests/oracle.rs`
- Create: `crates/cuda/tests/runner_parity.rs`

**Interfaces:**
- Consumes: `cuda::{config::*, safetensors::*, runtime::*, cublas::Blas, params::*}`.
- Produces (behind `#[cfg(feature = "cuda")]`):
  - `pub struct CudaSampleCfg { pub temp: f32, pub top_k: usize, pub top_p: f32, pub min_p: f32 }`
  - `pub struct CudaSpecStats { pub drafted: usize, pub accepted: usize, pub rounds: usize, pub prefill_secs: f64, pub draft_secs: f64, pub verify_secs: f64 }`
  - `impl InklingCuda`:
    - `pub fn open(ckpt_dir: &Path, ctx: usize, chunk: usize, load_mtp: bool) -> Result<Self>`
    - `pub fn vram_used_bytes(&self) -> usize`
    - `pub fn has_mtp(&self) -> bool`
    - `pub fn reset(&mut self) -> Result<()>`
    - `pub fn prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32>`
    - `pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32>`
    - `pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)>`

- [ ] **Step 1: Write CPU toy oracle (`tests/oracle.rs`) and failing GPU parity tests (`tests/runner_parity.rs`)**

Port the text-only CPU reference (`lf-oracle::inkling2::{mod,attn,moe,norm_res,sconv}`) into test module `crates/cuda/tests/oracle.rs`, then write `crates/cuda/tests/runner_parity.rs` (`#![cfg(feature = "cuda")]`):
1. `toy_looped_prefill_decode_and_swa_wrap_match_cpu_oracle`:
   - Generates `toy_ckpt` (`looped = true, with_mtp = false`, `sliding_window_size = 64`, also writes a dummy `model.visual.dummy` tensor + `vision_config` in `config.json` to prove `visual.*` is ignored cleanly).
   - Runs prompt of `70` tokens (chunked at `chunk = 16`, crossing `sliding_window_size = 64` SWA ring wrap + `log_scaling_n_floor = 64` `tau` boundary!) + `6` single-token decode steps (`step_m1` CUDA-graphed and `step_logits`).
   - Asserts `100%` top-1 token match and max logit abs diff `< 0.05` against `oracle.rs` at prefill tail (`pos = 69`) and across post-wrap decode steps (`pos = 70..75`).
2. `ctx_overflow_returns_err_before_gpu_write`: opens `InklingCuda` with `ctx = 16`, calls `prefill` with `17` tokens (and `step_m1` at `pos = 16`), asserts both return `Err`.

- [ ] **Step 2: Run test to verify failure**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p cuda --features cuda --test runner_parity`
Expected: FAIL (`InklingCuda` not implemented).

- [ ] **Step 3: Implement `weights.rs` and single-slot `runner.rs` (48-visit prefill + CUDA-graphed `m = 1` decode)**

Port `weights.rs` and single-slot forward execution from `../lunatic-latest/lunatic/crates/lf-engine/src/inkling2/{weights.rs,forward.rs}`:
- Ignore `model.visual.*` tensors during inventory/upload; support `INK_FP8_UNEMBED=1` (`LinearWeight::from_bf16_maybe_fp8` on `unembed`, default `false` until benchmarked on 5090).
- Allocate one static slot: `SWA` KV ring `[40, swa_cap, 8, 128]` K & V (`BF16`), global KV `[8, ctx, 8, 128]` K & V (`BF16`), `48`-visit ShortConv state `[48, ...]` + `bs = 8` verify conv snapshots, device scalar `d_pos: DeviceBuffer` (`i32`), and `chunk`-bounded work buffers (`chunk = chunk.clamp(16, 4096)`).
- Guard `pos + tokens <= self.ctx` on every entry point; capture single-slot `graph_decode_m1: Option<GraphExec>` updating `d_tokens[0]` and `d_pos[0]` asynchronously on `self.stream` before `exec.launch(&self.stream)`.

- [ ] **Step 4: Run `runner_parity` on local T400 (`sm_75`)**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p cuda --features cuda --test runner_parity -- --nocapture`
Expected: PASS (`top-1 = 100%`, max abs diff `< 0.05` across `pos = 69..75`, `ctx` overflow cleanly rejected).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda
git commit -m "feat(cuda): implement single-slot 48-visit InklingCuda runner with CUDA graph decode"
```

---

### Task 4: 8-Token Native DSpark (`mtp.safetensors`) + Speculative Verify/Rollback (`crates/cuda`)

**Files:**
- Create: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/lib.rs`
- Create: `crates/cuda/tests/mtp_spec.rs`

**Interfaces:**
- Produces (on `InklingCuda` behind `#[cfg(feature = "cuda")]`):
  - `pub fn generate_stream(&mut self, ids: &[u32], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, CudaSpecStats)>`

- [ ] **Step 1: Write failing DSpark speculative parity & edge-case tests in `crates/cuda/tests/mtp_spec.rs`**

Write `crates/cuda/tests/mtp_spec.rs` (`#![cfg(feature = "cuda")]`) on `toy_ckpt` (`looped = true, with_mtp = true`):
1. `dspark_bs8_greedy_is_bit_identical_to_plain_m1`:
   - Runs `generate_stream` for `max_new = 45` greedy tokens (`sample = None`, purposely non-multiple of `bs = 8`!) on both `load_mtp = false` (`m = 1`) and `load_mtp = true` (`bs = 8` DSpark with CUDA Graphs), asserting `spec_tokens == plain_tokens` (`45/45` exact token match) and `stats.rounds > 0`.
   - Repeats with `INK_FP8_MTP=1 INK_FP8_UNEMBED=1` and asserts exact match to a plain `INK_FP8_UNEMBED=1` run.
2. `dspark_clamps_cleanly_near_ctx_limit_and_sink_early_stop`:
   - Tests `ctx = prompt.len() + 11` with `max_new = 11` (forcing the second `bs = 8` round to clamp/fall back near `ctx` without OOB) and tests `sink` returning `false` after 5 tokens (early stop mid-draft-block).

- [ ] **Step 2: Run test to verify failure**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p cuda --features cuda --test mtp_spec`
Expected: FAIL (`mtp` / `generate_stream` not implemented).

- [ ] **Step 3: Implement `mtp.rs` and `bs = 8` speculative verify/rollback in `runner.rs`**

Port single-slot 3-layer DSpark (`block_size = 8`, `markov_rank = 256`, target taps `[5, 23, 41, 48]` / toy proportional taps, `INK_FP8_MTP` support, CUDA Graph capture for `bs = 8` draft + `bs = 8` target verify) from `../lunatic-latest/lunatic/crates/lf-engine/src/inkling2/{mtp.rs,forward.rs}`:
- On prompt `prefill(..., capture_taps = true)`, inject prompt taps into MTP KV and initialize `f_rnn` from the last prompt token.
- Each speculative round (while `pos + 8 <= ctx` and greedy `temp <= 0.0`):
  1. Propose `[anchor, d_1..d_7]` (`8` tokens) via `MtpCuda::propose_bs8`.
  2. Run `verify_bs8` on target `InklingCuda` writing per-visit `8`-row ShortConv snapshots + KV at `pos..pos+8` + target taps `[0..8]` + greedy target tokens `t_0..t_7`.
  3. Count `k` (`0..=7`) matching drafts (`d_{i} == t_{i-1}` for `i = 1..=7`), emit `accepted = k + 1` tokens (`t_0..=t_k`, stopping immediately if `generated.len() == max_new` or `!sink(tok)`), commit ShortConv state at row `k` via `ink2_sconv_commit`, inject target taps `[0..accepted]` into MTP KV, advance `pos += accepted`, and set `anchor = t_k`.
- When `pos + 8 > ctx`, `!has_mtp()`, or `temp > 0.0` (`SampleCfg` active): step via `m = 1` (`step_m1` for greedy, or `step_logits` + host top-k/top-p/min-p sampling matching `crates/model/src/sample.rs`).

- [ ] **Step 4: Run `mtp_spec` and all `cuda` tests on local T400**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p cuda --features cuda -- --nocapture`
Expected: PASS (`45/45` exact token parity, `ctx` boundary clamp & early `sink` stop clean).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda
git commit -m "feat(cuda): add 8-token DSpark MTP speculative decode and ShortConv rollback"
```

---

### Task 5: Wire `Backend::Cuda` + `vulkan`/`cuda` Features into `model`, `serve`, `cli`, and `perf_inkling`

**Files:**
- Modify: `crates/model/Cargo.toml`
- Modify: `crates/model/src/lib.rs`
- Modify: `crates/serve/Cargo.toml`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/tests/pure.rs`
- Modify: `crates/cli/Cargo.toml`
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/bin/perf_inkling.rs`

**Interfaces:**
- Consumes: `Tokenizer::from_hf_dir`, `cuda::{InklingCuda, CudaSampleCfg, CudaSpecStats}`.
- Produces:
  - `serve::Engine::open_with_draft(model: &Path, draft_path: Option<&Path>, n_draft: usize, ctx: u32) -> Result<Self>` supporting `.gguf` (`#[cfg(feature = "vulkan")] Backend::Vulkan`) and HF checkpoint directory (`#[cfg(feature = "cuda")] Backend::Cuda`; `n_draft == 0` disables MTP).
  - CLI flags: `lunatic-local serve <model.gguf | ckpt_dir> [--no-draft] [--n-draft N] [--port N] [--ctx N]` and `perf_inkling [--model <path>] [--no-draft] [--ctx N] [--chunk N] [--pp N] [--iters N] [--ppl <file>]`.

- [ ] **Step 1: Add tests in `crates/serve/tests/pure.rs` and CLI arg parser test**

Add tests in `crates/serve/tests/pure.rs`:
1. `#[cfg(not(feature = "cuda"))] dir_model_without_cuda_feature_gives_clear_error`: passes `tempdir()` to `serve::Engine::open`, asserts error message contains `"--features cuda"`.
2. `#[cfg(feature = "cuda")] cuda_toy_engine_serves_greedy_and_sampled_tokens_without_vulkan`: writes `toy_ckpt(dir, true, true)`, opens `Engine::open(dir.path(), 512)`, runs `chat_tokens` with `sample = None` (DSpark greedy) and `sample = Some((&SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.05 }, 42))`, and asserts exact token counts and stop handling.
Also add a small unit test in `crates/cli/src/lib.rs` pinning boolean `--no-draft` positional parsing (`["serve", "--no-draft", "/models/Inkling-2-Mini", "--port", "8080"]` -> positional `["serve", "/models/Inkling-2-Mini"]`).

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test -p serve -p lunatic-local --no-default-features`
Expected: FAIL (`vulkan` feature gate, `Backend::Cuda`, and `--no-draft` parser not yet implemented).

- [ ] **Step 3: Feature-gate `vulkan` (`default = ["vulkan"]`) and wire `Backend::Cuda` across `model`, `serve`, and `cli`**

- `crates/model/Cargo.toml` & `src/lib.rs`: make `vk` and `kernels` optional behind `default = ["vulkan"]`; gate `pub mod gpu; pub mod inkling_gpu; pub mod dspark_gpu;` with `#[cfg(feature = "vulkan")]` so `model::{Config, sample::SampleCfg, inkling::InklingConfig}` compile without `glslc`.
- `crates/serve/Cargo.toml` & `src/lib.rs`: `default = ["vulkan"]`, `vulkan = ["dep:vk", "model/vulkan"]`, `cuda = ["dep:cuda", "cuda/cuda"]`; split `pub enum Backend` into `#[cfg(feature = "vulkan")] Vulkan { g, sc, gpu, graph }` and `#[cfg(feature = "cuda")] Cuda(cuda::InklingCuda)`. When `model.is_dir()` under `cuda`, load `Tokenizer::from_hf_dir(model)` + `cuda::InklingCuda::open(model, ctx as usize, 4096, n_draft > 0)`, register `<|end_message|>` stop token, and never touch Vulkan.
- `crates/cli/Cargo.toml`, `src/main.rs`, `src/bin/perf_inkling.rs`: `default = ["vulkan"]`, `vulkan = ["dep:vk", "dep:kernels", "model/vulkan", "serve/vulkan"]`, `cuda = ["serve/cuda", "dep:cuda", "cuda/cuda"]`; add `parse_positional` handling boolean `--no-draft` (`n_draft = 0`, default `ctx = 32768` on directory models when `--ctx` omitted); wire `perf_inkling --model <dir>` for `--ppl`, `--pp`, and `--iters`.

- [ ] **Step 4: Run full local verification matrix (pure no-GPU build, CUDA `sm_120a`+`sm_75` test suite, and `sm_120a` release binaries)**

Run:
1. `cargo test -p gguf -p quant -p sidecar -p tokenizer -p model -p serve -p lunatic-local --no-default-features`
2. `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p tokenizer -p cuda -p serve -p lunatic-local --no-default-features --features cuda -- --nocapture`
3. `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a cargo build --release --no-default-features --features cuda --bins`
Expected: PASS — all tests pass in both modes without needing `glslc`, and release `lunatic-local` + `perf_inkling` binaries build cleanly with `sm_120a` Blackwell cubins embedded.

- [ ] **Step 5: Commit**

```bash
git add crates/model crates/serve crates/cli
git commit -m "feat(serve,cli): wire Backend::Cuda and HF safetensors into lunatic-local and perf_inkling"
```

---

### Task 6: Rented US RTX 5090 (`sm_120a`) Bring-Up, `llama.cpp` Benchmark & Teardown

**Files:**
- Modify: `crates/cuda/src/runner.rs` (only if `INK_FP8_UNEMBED` / `INK_FP8_MTP` wins lossless speed + PPL on RTX 5090 and should be the default)
- Modify: `README.md`

**Interfaces:**
- Consumes: release binaries `target/release/lunatic-local` & `target/release/perf_inkling` (`CUDA_SM=sm_120a`), `vastai` CLI.
- Produces: verified RTX 5090 accuracy + `llama.cpp` comparison benchmark tables in `README.md`, with 0 active Vast.ai instances left running.

- [ ] **Step 1: Rent a fast US single-RTX-5090 on Vast.ai and run preflight**

Search offers:
`~/.local/bin/vastai search offers 'gpu_name=RTX_5090 num_gpus=1 geolocation=US inet_down>=1000 disk_space>=120 verified=true reliability>0.98 cuda_max_good>=13.0' -o 'dph'`
Create 1 on-demand instance with a CUDA 13.0/13.1 image (`nvidia/cuda:13.0.0-devel-ubuntu24.04` or `13.1.0-devel-ubuntu24.04`, `--disk 130`), wait for SSH ready, verify `nvidia-smi` (`NVIDIA GeForce RTX 5090`, CC `12.0`, `32768 MiB`, driver `>= 580`), and `rsync` the prebuilt `lunatic-local` + `perf_inkling` binaries (plus `README.md` for `--ppl README.md`).

- [ ] **Step 2: Download checkpoints & build clean upstream `llama.cpp` CUDA (`sm_120`)**

On the rented RTX 5090 (using `hf_transfer` / parallel `hf download` over US 1+ Gbps link):
1. Download `thinkingmachines/Inkling-2-Mini` (`config.json`, `hf_quant_config.json`, `tokenizer.json`, `model-00001-of-00001.safetensors`, `mtp.safetensors`) to `/workspace/models/Inkling-2-Mini`.
2. Download `ggml-org/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-NVFP4.gguf`) and `unsloth/Inkling-2-Mini-GGUF` (`dspark-Inkling-2-Mini-Q8_0.gguf`) to `/workspace/models/`.
3. Clone `https://github.com/ggml-org/llama.cpp` (`--depth 1`, record exact `git rev-parse --short HEAD`) and build CUDA `sm_120`:
   `cmake -B build-cuda -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_BUILD_TYPE=Release && cmake --build build-cuda -j --target llama-bench llama-cli llama-completion llama-speculative llama-server llama-perplexity`

- [ ] **Step 3: Run accuracy, SWA-wrap PPL, and HTTP serving verification on RTX 5090**

1. `perf_inkling --model /workspace/models/Inkling-2-Mini --ppl README.md` (`pos = 0..1400`, crossing `pos = 1024` SWA ring wrap; verify `overall PPL ~ 3.4–3.5` and `post-1400 DSpark continuation match: true`).
2. 5-prompt (~500 tokens) greedy parity check (`plain m=1` vs `8-token DSpark` bit-for-bit identity, plus BF16 vs `INK_FP8_UNEMBED=1 INK_FP8_MTP=1` PPL/parity check).
3. Upstream `llama.cpp` PPL baseline: `./build-cuda/bin/llama-perplexity -m /workspace/models/Inkling-2-Mini-NVFP4.gguf -f README.md -ngl 99 -fa 1`.
4. `lunatic-local serve /workspace/models/Inkling-2-Mini --port 8080 --ctx 32768`: verify `/v1/chat/completions` (`temperature: 0.0`) and `/v1/messages` (`stream: true`) return coherent answers (`17 * 23 = 391`, Python binary search).

- [ ] **Step 4: Run head-to-head RTX 5090 throughput benchmarks (`lunatic-local` vs `llama.cpp` CUDA `sm_120`)**

Measure after warmup with GPU clock/temp logged (`nvidia-smi` between runs):
1. `lunatic-local` (`thinkingmachines/Inkling-2-Mini` native `NVFP4 + MXFP8 + BF16/FP8`):
   - Plain `m = 1` (`--no-draft`): `pp512`, `pp4096`, `tg128`, `tg512`, VRAM GiB.
   - Native 8-token DSpark (`mtp.safetensors`, `bs = 8`): `pp512`, `pp4096`, `tg128`, `tg512`, acceptance %, tok/round, VRAM GiB (comparing BF16 vs `INK_FP8_UNEMBED=1 INK_FP8_MTP=1`).
2. `llama.cpp` CUDA `sm_120` (`Inkling-2-Mini-NVFP4.gguf`):
   - `llama-bench -m /workspace/models/Inkling-2-Mini-NVFP4.gguf -ngl 99 -fa 1 -p 512,4096 -n 128,512` (plain CUDA `sm_120`) + `llama-completion` on the identical chat prompt.
   - `llama-completion` / `llama-speculative` with `-md /workspace/models/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 3 -ngl 99 -ngld 99 -fa 1 --temp 0 -n 128` (and `512`).

- [ ] **Step 5: Destroy Vast.ai instance immediately, update `README.md`, and commit**

1. Copy benchmark logs locally, then immediately run:
   `~/.local/bin/vastai destroy instance <INSTANCE_ID> && ~/.local/bin/vastai show instances`
   Verify **zero** active Vast instances remain!
2. If `INK_FP8_UNEMBED` / `INK_FP8_MTP` improved `tg` on RTX 5090 with lossless PPL, flip its default in `crates/cuda/src/runner.rs` and re-run local `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --release -p tokenizer -p cuda -p serve -p lunatic-local --no-default-features --features cuda`.
3. Update `README.md` Hardware Targets (`NVIDIA GPUs (Blackwell sm_120a — RTX 5090) | CUDA (native) | Supported`), Quick Start CUDA example, and a new **Benchmarks (NVIDIA GeForce RTX 5090 — 32 GB GDDR7, `sm_120a`)** + PPL comparison section against upstream `llama.cpp`.
4. Commit:

```bash
git add README.md crates/cuda
git commit -m "docs,perf(cuda): record RTX 5090 sm_120a Inkling 2 Mini benchmarks vs llama.cpp"
```
