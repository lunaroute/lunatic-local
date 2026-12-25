# Dory 2.0 4B CUDA engine for GB10 — design

## Intent

Run NVIDIA's Dory 2.0 4B on the GB10 (`sm_121a`) through a native zero-`cuBLAS`
CUDA engine, reading **both** the official BF16 GGUF and the NVFP4 HF directory
(the `Canonical::Nvfp4` + `<stem>.scale` cache built by `crates/model/src/dory2_hf.rs`),
with per-request `num_loops`, so `lunatic-local serve <dory2 checkpoint>` works on
the GB10 for chat and for `/v1/decisions` + `/v1/systemone`.

Today Dory 2 has exactly one engine, the Metal one
(`crates/model/src/dory2_gpu.rs`, gated `cfg(all(feature = "vulkan", target_os = "macos"))`
in `crates/model/src/lib.rs:16`). Nothing under `crates/cuda` knows `dory2`, which
is why Dory 2 is the one model family on the GB10 unsupported list.

The engine is written for `sm_121a` (48 SMs, integrated 128 GiB LPDDR5x, versioned
repack path for `Canonical::Nvfp4`) but every Dory-specific kernel is plain FMA
CUDA with no arch-only instruction, and every matmul is a `QscLinear`, so
`sm_86` / `sm_120a` later need only launch-config tuning and a catalog entry.

## Goals

- `lunatic-local serve <dory2 BF16 gguf>` and `serve <dory2 NVFP4 hf dir>` (and
  the `--bf16` HF cache) on NVIDIA CUDA, `TP=1`, one slot, `per_loop` KV.
- Per-request `num_loops` (1..=`dory2.num_loops`), same semantics as Metal.
- `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, streaming, greedy and
  sampled, `eval_logits_batch` for `/v1/decisions` + `/v1/systemone`
  (segmented batching, all invariants of `AGENTS.md` section 5).
- Prefix reuse: prompt-end and chunk anchors, same behaviour as Metal
  (`restore_prefix_or_reset`, `prime_prefix(.., allow_exact)`).
- Measured numbers on this GB10 at `K = 1..4` (prefill tok/s, `M=1` decode tok/s,
  TTFT) next to the existing Metal numbers in `AGENTS.md`.

## Non-goals

- `last_loop` cache mode (Metal refuses it too: `DORY2_LAST_LOOP_UNSUPPORTED`).
- BurstEdit / `ShadowBurstDrafter` speculative verification (`dory2_gpu.rs:1622`).
- `--slots > 1`, tensor parallelism, vision, a drafter.
- On-load re-quantization (`--quant q8_0 | q4_1` on a BF16 GGUF). CUDA v1 reads
  the sidecar formats the cache holds: `Nvfp4`, `Q8`, `Bf16`.
- Other NVIDIA targets in the catalog (`sm_86`, `sm_120a`, `N1X`): the code is
  written to take them, nothing is tuned or claimed for them.

## Anti-goals

- Editing a shared kernel (`crates/kernels`, `crates/cuda/cu/flint_ops.cu`,
  `qsc_*.cu`) to fit Dory. Shared kernels are used as-is; Dory-specific work goes
  in `crates/cuda/cu/dory2_ops.cu`.
- Duplicating quant decode or the NVFP4 repack that `QscLinear` already owns.
- A second copy of the `dory2.*` config, conditioning tables or CPU oracle: those
  are `crates/model/src/dory2.rs` and are reused.

## Constraints found in the code

- `QscLinear` (`crates/cuda/src/qsc_cuda.rs`) is the generic weight container:
  `upload_full(ctx, sc, name, scalar_scale, dontneed)` (line 684),
  `upload_merged_rows(ctx, sc, parts, cols, scalar_scale, dontneed)` (line 725,
  returns `Ok(None)` when the parts disagree on `Canonical`), and
  `enable_nvfp4_rep_sm120` (line 269) for the `Canonical::Nvfp4` sm_120/sm_121
  repack. It dispatches `Canonical::Nvfp4` (`qsc_gemm_imma32_nvfp4_*`,
  `qsc_gemm_hmma_bf16_nvfp4_128x128`, `qsc_gemv_*_m1_sk`), `Canonical::Q8`
  (`qsc_gemv_q8_m1_cs`, `qsc_gemm_imma32_*`) and `Canonical::Bf16`
  (`qsc_gemm_hmma_bf16_bf16_128x128`, `qsc_gemv_bf16_m1_sk`).- The template engine is `crates/cuda/src/hunyuan.rs` (1.4k lines, dense 1.8B):
  `QscLinear` weights, `FlintAttnArgs` attention, `launch_proj` M=1 GEMV kernel
  choice, `launch_prequant_ex` for `m > 1`, CUDA-graph capture for `M=1`,
  `eval_logits_batch`, `generate_stream`, one scratch struct.
- `flint_ops.cu`'s attention prologue `fl_qk_norm_rope_kv` (`flint_ops.cu:302`)
  **always** applies a per-head RMSNorm with `qk_norms` weights. Dory 2 attention
  has no Q/K norm (and no RoPE), so the shared attention kernels cannot be reused
  as-is: Dory gets its own attention kernels. RoPE is gated (`bit 17`), the norm
  is not.
- `crates/cuda/build.rs` compiles every `cu/*.cu` by glob (line 267), so a new
  `dory2_ops.cu` needs no build.rs edit.
- The model, its tensor names/shapes and the conditioning math are specified in
  `docs/superpowers/specs/2026-12-24-dory2-metal-design.md` sections "The model",
  "Forward pass", "Attention layer", "DeltaProduct layer" and "State under
  looping". `Dory2Config::from_gguf`, `Dory2CondTables::build`, `dory2_memory_bytes`
  and `Dory2Cpu` live in `crates/model/src/dory2.rs`.
- For the NVFP4 cache, per-tensor global scales live in GGUF F32 `<stem>.scale`
  tensors; the MXFP8 tensors were converted to `Canonical::Q8`; `BF16` stays BF16.
  The CUDA helpers for this already exist: `cuda::qwen35::read_nvfp4_scalar_scale`
  (returns `Some` only when the GGUF tensor type is `Nvfp4`, which the cache sets)
  and `cuda::qwen35::scales_match` (`pub(crate)`, the merge precondition), both at
  `crates/cuda/src/qwen35.rs:221-265`. `MatW`-style sidecar entries are the
  matrices `dory2_gpu.rs` passes to `MatW::upload` — the same set `QscLinear` must
  upload, except that `state_update.weight` and `loop_adapter_{down,up}.weight`
  are also sidecar tensors (`dory2_hf.rs`'s list is authoritative).
- GB10 facts (`docs/BENCHMARKS.md`, AGENTS.md): 48 SMs, 233.5 GB/s measured
  streaming read, integrated UMA (`cuMemGetInfo` omits reclaimable cache —
  `crates/cuda/src/runtime.rs:227`), 2 hardware compute queues (so CUDA tests run
  `-- --test-threads=1`), 0 `ptxas` stack spills is a hard rule.
- `serve` already knows Dory 2 as a dialect: `ModelDialect::Dory2`
  (`crates/serve/src/lib.rs:476`), the chat template and tool-call parser
  (`crates/serve/src/dory2_chat.rs`), `loop_limits`/`loop_state`/`set_request_loops`
  (lines 3451-3485, Metal arm only today), and the `ModelGraph::Dory2` arms.
  `CudaGraph` (`serve/src/lib.rs:45`) is where the new variant goes.
- Portable pieces currently trapped in the macOS-only `dory2_gpu.rs` that the CUDA
  engine needs: `CondOffK`/`LoopOff`/`LayerOff` (lines 859-875) with
  `build_cond_table` (line 1020), `Dory2Opts` (line 378) and `DORY2_DEFAULT_CHUNK`.
  Moving them into `dory2.rs` and re-exporting from `dory2_gpu.rs`
  (`pub(crate) use crate::dory2::{…}`) leaves the Metal engine untouched — that file
  is not compiled on Linux, so the move keeps the names and only changes imports.
- `Dory2Cpu` reads its weights from the GGUF payload and accepts only `F32`/`F16`/`BF16`
  (`WType::of`, `dory2.rs:637`); an HF cache GGUF carries matrices header-only in the
  sidecar, so `Dory2Cpu` cannot open a cache directly. The oracle for a cache has to be
  built (see Verification 1).

## Approaches

1. **`QscLinear` port (chosen).** New `crates/cuda/src/dory2.rs` +
   `crates/cuda/cu/dory2_ops.cu`. Every projection is a `QscLinear`; fused groups
   use `QscLinear::upload_merged_rows` per contiguous same-(canonical, scale) run;
   Dory-specific kernels for DeltaProduct, the seam, elementwise ops and attention.
   Measured decode gaps get a fused kernel only if they are worth it.
2. **Fused Dory-specific GEMM/GEMV from day one** (mirroring `dory2.metal` OP
   12/13/15/16/17). Rejected: duplicates the 24-format quant decode and screened
   argmax that `qsc_*` owns, and has to be re-verified per format.
3. **A generic rank-k DeltaProduct block in shared kernels.** Rejected: no second
   consumer, and it edits kernels other models' parity tests pin.

## Design

### 1. Files

| Piece | Location |
|---|---|
| Config, conditioning tables, CPU oracle, toy writers | `crates/model/src/dory2.rs` (exists; add `Dory2Quant::Native`) |
| HF dir → cache pairs | `crates/model/src/dory2_hf.rs` (exists) |
| CUDA engine | `crates/cuda/src/dory2.rs` (new) |
| Dory kernels | `crates/cuda/cu/dory2_ops.cu` (new) |
| Kernel arg structs | `crates/cuda/src/params.rs` (add `Dory2*Args`) |
| Module export | `crates/cuda/src/lib.rs` (`pub mod dory2;` under `#[cfg(feature = "cuda")]`) |
| Serve wiring | `crates/serve/src/lib.rs` (`CudaGraph::Dory2`, CUDA `open_impl` branch, loop state, prompt hints) |
| Catalog / probe / info | `crates/cli/src/catalog.rs`, `probe.rs`, `main.rs` |
| Tests | `crates/cuda/tests/dory2_cuda.rs` (toy parity), `crates/cuda/tests/dory2_real.rs` (`#[ignore]`, real weights) |
| Docs | `AGENTS.md`, `README.md`, `recipes/dory2-4b/dory2-4b-dgx-spark.md` (new) |

`Dory2Quant::Native` is added in `crates/model/src/dory2.rs` in this work (parse
spelling `native`, `name()`, the `dory2_memory_bytes_quant` arm). The portable pieces
`CondOffK`/`LoopOff`/`LayerOff`, `build_cond_table`, `Dory2Opts` and
`DORY2_DEFAULT_CHUNK` move from `dory2_gpu.rs` into `dory2.rs` and are re-exported
there, so the Metal file changes only its imports; nothing else in the Metal engine
is touched.

### 2. Weight loading

`Dory2Cuda` holds `Dory2Weights` built from `(Gguf, Sidecar)`:

- One `QscLinear` per projection group: Gdp `[v|k|q|z|a|b]` ordered so the leading
  `conv_dim` columns match `ssm_conv1d.weight` (the same order as
  `dory2_gpu.rs:1278`), attention `[q|k|v]`, `attn_output`, `ffn_up`, `ffn_down`,
  `loop_adapter_down`, `loop_adapter_up`, `state_update.weight`, `output.weight`.
- A group is split into **maximal contiguous runs** whose sidecar entries share
  `(canonical, scalar_scale)` — the NVFP4 allocation is per tensor and mixed inside
  a layer — and each run is uploaded through `QscLinear::upload_merged_rows`; a run
  whose parts cannot merge falls back to one `QscLinear` each (`Ok(None)` path).
- `scalar_scale` comes from `companion_scales(g, name, ty)` (`dory2.rs`), so
  `output.scale`, `state_update.scale`, `blk.N.attn_q.scale` etc. resolve the same
  way the Metal engine resolves them.
- Every `Canonical::Nvfp4` weight gets `enable_nvfp4_rep_sm120` when the device is
  sm_120a/sm_121a (the repack path `qwen4_runner.rs`/`qwen35.rs` use).
- Non-matrix tensors (`token_embd` BF16, norms F32, `ssm_a`, `ssm_dt.bias`,
  biases, `ssm_conv1d`, `state_alpha`, the conditioning set) come from the GGUF via
  `tensor_f32` / `gguf_f32`, as in `hunyuan.rs`.
- Formats accepted: `Nvfp4` (native or `--bf16` HF cache when it is `Bf16`),
  `Q8`, `Bf16`. `Dory2Quant::Native` = "take each tensor's sidecar format";
  `Dory2Quant::Bf16` = the `--bf16` HF cache. `q8_0`/`q4_1` are an error naming the
  two allowed choices for a directory and the two caches; the BF16 GGUF needs no
  flag (`Bf16`).
- `loop_conditioning` is computed on the CPU in f32 at load for every `K` in
  `1..=4` and every `k` through the existing `Dory2CondTables::build(g, cfg)` +
  engine-side table (the Metal `build_cond_table`), uploaded once as f32 buffers.
  The GPU never evaluates the conditioning MLP.

### 3. Kernels (`crates/cuda/cu/dory2_ops.cu`)

Plain FMA kernels, f32 accumulation; no `__CUDA_ARCH__` dependence. One arg struct
each in `params.rs`. A `Dory2ElemArgs`-style `(op, n, m, flags, ptrs…)` switch for
the small elementwise ops, following `flint_ops.cu`'s `FL_OP_*` pattern.

- **Prefill/prologue**: RMSNorm (f32 in/out, weight applied directly) with optional
  cond (`x * (1 + Gamma) + Beta`) fused; residual add; the loop-seam state update
  (`beta = sigmoid(StateUpdate(x_loop)) * softplus(state_alpha)`, `s_new`, exit
  gate) as three elementwise ops; `ReLU²`; embedding gather; final norm.
- **DeltaProduct**: `conv` (causal depthwise k=4 over `conv_dim` + SiLU, reading
  the 3-vector history buffer and writing it forward), `prep` (L2-normalise each
  64-wide key/query head, `g = ssm_a ⊙ softplus(a + dt_bias)`, `β = sigmoid(b)`),
  `recur` (per value head `S` 64×32, `S = exp(g)·S` once per token, 3 Householder
  steps `u = Sᵀk_j`, `S += k_j ⊗ β_j(v_j − u)`, read `o = (1/8) Sᵀq`), `gate_norm`
  (`o ⊙ silu(z)` then RMSNorm over 8 groups of 384 × `ssm_norm`).
- **Attention** (Dory's own; see "why not `flint_ops`" above): GQA 24Q / 8KV × 128,
  scale `1/√128`, causal, f16 KV pool, no RoPE, no Q/K norm, no sinks. Decode
  `M=1` split-K over KV with a reduction; prefill `M>1` tiled causal; a batched
  variant for `eval_logits_batch` segments. `KV` slot addressing uses a 64-bit
  offset (`(slot * ctx + pos) * 2 * n_kv * head_dim` f16) so a 262,144-token,
  15-cache pool (16 GiB) cannot wrap.
- **Fused windows**: nothing else. `M=1` decode runs a `RecordedCmd`-style fixed
  launch list per `K` (the Metal engine's `RecordedCmd` and `hunyuan.rs`'s
  `graph_m1` pattern): one CUDA graph per loop count `K = 1..=max_loops`.
- `ReLU²`-sparse `ffn_down` is **not** in v1 (it needs the transposed weight copy
  the Metal engine keeps; the cache's `ffn_down` is `Nvfp4`/`Q8`/`Bf16` in its
  stored layout). Recorded as a later optimisation if the measurement justifies it.

### 4. Engine API (`crates/cuda/src/dory2.rs`)

```rust
pub struct Dory2Cuda {
    cfg: Dory2Config,
    quant: Dory2Quant,
    weights: Dory2Weights,        // QscLinear + f32 vectors + cond tables + conv
    scratch: Dory2Scratch,        // f32 hidden, projections, attn, gdp buffers
    kv: DeviceBuffer,             // f16 KV pool: attn_caches(max_loops) x ctx x 2 x n_kv x hd
    gdp: Vec<GdpStateBufs>,       // gdp_instances(max_loops) x (history + S)
    loops: usize,                 // current lane's K
    anchors: Vec<Anchor>,         // up to DORY2_ANCHOR_RING, like dory2_gpu.rs
    stream: Stream, kernels: Kernels,
    graph_m1: Vec<Option<GraphExec>>, // per loop count
    last_prefix_report: PrefixReport,
}
```

Methods, mirroring `Dory2Gpu` (so the `serve` arms are mechanical) and
`HunyuanCuda` (so the CUDA conventions match):

`open_on_device(dev, g, sc, opts) -> Result<Self>`, `loops()`, `default_loops()`,
`max_loops()`, `set_loops(n)`, `quant()`, `backend_summary()` (e.g.
`"cuda (dory2/native, K=2, max 4)"`), `slot_ctx_cap()`, `reset_state()`,
`set_prompt_hints(hints)`, `last_prefix_report()`, `reusable_prefix_len(ids)`,
`prime_prefix(prefix, allow_exact) -> Result<usize>`,
`eval_logits(ids) -> Result<(Vec<f32>, usize)>`,
`eval_logits_batch(prefix, suffixes) -> Result<(Vec<Vec<f32>>, usize)>`,
`generate_stream(ids, max_new, sample, sink)`,
`prefill(ids) -> Result<Vec<f32>>`, `step(tok) -> Result<Vec<f32>>`.

Loop lane semantics (same as Metal): one target lane; a request with a different
`K` resets the lane and reprocesses the prompt; prefix reuse is within a lane; the
`per_loop` KV has `3 + 3·K` caches and the DeltaProduct state `12 + 11·K`
instances.

`eval_logits_batch` mirrors `Dory2Gpu::eval_logits_batch` (`dory2_gpu.rs:1811-1834`):
prime/extend the prefix once, then for each suffix take the anchor, restore it and
run `prefix ++ suffix` in sequence, returning `reused + (Q - 1) * prefix.len()`.
No packed sub-batch (a packed batch over a looped recurrent model would need
segment-aware `conv`/`prep`/`recur`/`gate_norm`/seam kernels and moves `QscLinear`
off its `M=1` path). Each suffix therefore runs the same code path as one
`eval_logits(prefix ++ suffix)` call: reverse-order results are bit-identical
(`0.00000000`), the prefix state is read-only between suffixes, and there is no
crossing of dispatch thresholds. A packed segmented batch is a later optimisation,
not in v1.

### 5. Serve, CLI, catalog

- `CudaGraph::Dory2(Box<cuda::Dory2Cuda>)`; arms in every `CudaGraph` method
  (`reset`, `slot_ctx_cap`, `backend_summary`, `eval_logits`, `eval_logits_batch`,
  `generate_stream*`, `prime_prefix`, `set_prompt_hints`, `is_decision_only`) plus
  `ModelDialect::Dory2`, `loop_state`, `set_request_loops` and `prompt_cache_key`
  plumbing.
- CUDA `open_impl` branch: for a GGUF with `arch == "dory2"` and for a directory
  where `dory2_hf::is_dory2_hf_dir(model)` (HF dir → `open_or_build_dory2_hf_cache`
  with the quant table below, `Tokenizer::from_hf_dir`). Tokenizer for the GGUF
  stays `Tokenizer::from_gguf`. `extra_stops = cfg.eos_ids`.
- Quant table for CUDA (one function `dory2_quant(bf16, lookup, is_dir)`):
  directory unset → `Native`, `--bf16` / `--quant bf16` → `Bf16` cache,
  `--quant native` → `Native`, `q8_0|q4_1` → error naming `--bf16` and `native`;
  BF16 GGUF → `Bf16` (no flag needed, `q8_0|q4_1` rejected on CUDA).
- Catalog (`crates/cli/src/catalog.rs`): `dory2-4b` gains `nvidia-dgx-spark` on
  both quant rows (NVFP4 mixed 3.29 GiB, BF16 7.68 GiB) beside `apple-silicon`;
  `dory2-4b`'s `features` text and `probe.rs`'s target matching stay in lockstep
  (`AGENTS.md` maintainer note). `info` on the CUDA build reports the same figures
  as the Metal build (`estimate_dory2_hf_budget` is backend-neutral).
- Docs: an `AGENTS.md` Dory section paragraph for the CUDA/GB10 engine with measured
  numbers and caveats (no BurstEdit, no `last_loop`, 1 slot, `per_loop` only,
  BF16 GGUF + NVFP4 cache inputs), a new
  `recipes/dory2-4b/dory2-4b-dgx-spark.md`.

### 6. Memory on the GB10

At `--ctx 32768`, `max_loops = 4`: weights ≈ 3.3 GiB (NVFP4 cache) + KV
`15 × 32768 × 4096 B = 2.0 GiB` + GDP state `56 × 0.92 MB ≈ 52 MB` + scratch
(a few hundred MB at chunk 512) — comfortable inside 128 GiB UMA; at
`--ctx 262144` the KV alone is 16 GiB. `info` is reused unchanged.

### 7. Extending to other NVIDIA cards later

- Kernel launches take `sm_count` from `Device` (split-K for decode attention and
  prefill heuristics), and `is_integrated`/`sm` are read through the existing
  `Device`/`Context` API (`runtime.rs`), not hardcoded; GB10-specific choices are
  guarded by `kernels.sm == Sm::Sm121a` the way other engines do.
- Weights are `QscLinear`, which already has `sm_86`/`sm_120a`/`sm_121a` kernel
  tables, so a second card needs no kernel work — only tuning and a catalog row.
- No arch-only instruction in `dory2_ops.cu` (no FP4/TMA/WGMMA): plain FMA, f16
  KV, f32 accumulate, so `sm_86` compiles and runs the same source.
- Not in v1: `TP=2`, multi-slot; the engine is `TP=1` like `hunyuan.rs`.

## Verification

1. **Toy parity (default suite, on GPU).** The oracle is `Dory2Cpu` on a test-only
   F32 GGUF whose matrices are the cache's own sidecar entries decoded independently
   (`quant::dequant_row` for `Nvfp4`/`Q8`, times the `<stem>.scale` value; F32 payloads
   written to the GGUF), plus the non-matrix tensors copied from the toy HF dir — add
   `write_toy_dory2_oracle_gguf(from_dir, to_path)` to `dory2.rs` for that.
   `crates/cuda/tests/dory2_cuda.rs` then builds the toy HF dir from
   `dory2::write_toy_dory2_hf_dir` (width 128 / FF 256, NVFP4 + MXFP8 + BF16 tensors,
   layer-0 Gdp group split across formats), the toy BF16 GGUF from
   `write_toy_dory2_gguf`, and that F32 oracle GGUF, and asserts:
   - `eval_logits` on the native cache and on the BF16 GGUF matches the `Dory2Cpu`
     oracle at `K = 1..=4`: **argmax equal** and max abs logit diff under a bound the
     test states from measurement (the `QscLinear` M=1 GEMV accumulates in f32 and
     should land near `1e-3`; GEMM paths round operands to f16/bf16, so multi-token
     batches use the Metal suite's `BATCH_TOL`-style bound and same batch partition);
   - native cache vs BF16 cache on the same toy: argmax equal, max abs diff reported
     as the quantization-error figure (looser bound, stated in the test);
   - chunked prefill then decode, `set_loops` across `K`, `reset_state`;
   - `eval_logits_batch` (prefix-restore loop): each suffix's logits equal the
     sequential `eval_logits(prefix ++ suffix)` bit-exactly, reverse order
     `0.00000000`, prefix state unchanged between suffixes, `Q = 0/1`, empty prefix,
     oversize suffix, post-batch chat decode;
   - anchors: a restored anchor gives the same logits as a cold start.
2. **ptxas.** `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu
   -Xptxas=-v crates/cuda/cu/dory2_ops.cu` shows **0 stack spills** (GB10 rule).
3. **Tests on GB10.** `-- --test-threads=1` (2 compute queues), `LUNATIC_REQUIRE_GPU=1`
   so a missing GPU fails rather than skipping.
4. **Real model (`#[ignore]`).** `DORY2_GGUF` + `DORY2_NVFP4_DIR`:
   `crates/cuda/tests/dory2_real.rs` runs the llama.cpp fixture
   (`crates/model/tests/fixtures/dory2_llama_parity.json`) teacher-forced at `K = 2`
   and `4` with the existing near-tie margin rule, and compares NVFP4-cache tokens
   against the BF16 GGUF; reports match counts.
5. **Serve.** `crates/serve/tests/dory2_cuda_serve.rs` (`#![cfg(feature = "cuda")]`):
   toy dir + toy GGUF behind `Engine::open_with_all_opts`, `/v1/models`, one chat
   turn with `num_loops` 1..4, `/v1/decisions` (`Q = 4`) and `/v1/systemone`,
   the 400 for an out-of-range `num_loops`, `--quant q8_0` on a dir erroring.
6. **Measured numbers** at `K = 1..4`, `ctx 32768`: prefill tok/s, `M=1` decode
   tok/s (plain), TTFT cold/warm, on BF16 GGUF and the NVFP4 cache, recorded in
   `AGENTS.md` and the recipe next to the Metal figures.

## Delivery

Three pull requests, each independently green on the GB10:

1. **Kernels + engine core** (files above; `Dory2Quant::Native`; toy parity,
   ptxas, segmented-batch invariants) — `Dory2Cuda` usable from a test binary.
2. **Serve + CLI**: `CudaGraph::Dory2`, CUDA `open_impl` branch (GGUF + HF dir),
   loop state, prompt hints, catalog/probe/info, live serve test.
3. **Real-model parity + perf**: `#[ignore]` fixtures, measured numbers, `AGENTS.md`,
   `recipes/dory2-4b/dory2-4b-dgx-spark.md`.

## Left to the builder

- Kernel-by-kernel port details from `dory2_gpu.rs`/`dory2.metal` (buffer layout,
  launch geometry, `LUNATIC_ENABLE_NAX`-style switches are Metal-only and not
  ported).
- The attention kernel shapes: decode split-K factor on 48 SMs, prefill tile size,
  and whether prefill attention uses an f16 HMMA path or plain FMA on `sm_121a`.
- Whether `ffn_down` ReLU²-sparsity or a fused 6-way GDP projection is worth a
  later kernel, after measuring `M=1` decode.
- The `Dory2Quant::Native` variant's exact placement in `dory2.rs` (shared with the
  pending Metal task) and the `dory2_memory_bytes_quant` arm.
- Exact catalog notes/weights for the `nvidia-dgx-spark` rows and the `probe`
  parity test update.
