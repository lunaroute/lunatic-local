# Neutrino-2 CUDA (RTX 3090 `sm_86`, `TP=1` / `TP=2`) Implementation Plan

> **For agentic workers:** use checkbox steps. Spec:
> `docs/superpowers/specs/2026-12-28-neutrino-cuda-rtx3090-design.md`.

**Status:** implemented (`113` tok/s `TP=1`, `121` tok/s `TP=2` on RTX 3090; see `recipes/neutrino-2/neutrino-2-rtx3090.md`).

**Goal:** run Neutrino-2 on 1× and 2× RTX 3090 through `lunatic-local serve` / `perf_neutrino` /
`info` / `probe` / `catalog`, greedy + sampled, FP16 KV, optional EAGLE3 draft, prefix checkpoints,
optimized for bandwidth on Ampere, and remove the "Apple Silicon only" gap from `docs/RTX3090.md`.

## Global constraints

- `0` `ptxas` spills for `crates/cuda/cu/neutrino_ops.cu` on `-arch=sm_86`, `sm_120a`, `sm_121a`.
- `CUDA_ARCHS=sm_86,sm_120a,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.
- Kernel ABI: every struct in `crates/cuda/src/params.rs` matches a `static_assert` in `neutrino_ops.cu`.
- Fused packed expert payloads only on CUDA (`LUNATIC_NEUTRINO_FUSED=0` is refused with a clear error).
- No new dependencies. One sequence slot, FP16 KV, context `1..=131_072`, `--tp 1|2` only.
- Metal (`model::neutrino::metal`) is left untouched (macOS build cannot be tested here).
- `serve` Rust keywords / clippy: no warnings in the touched crates.

## Tasks

### Task 1: Shared host module (`model::neutrino`)

- `crates/model/src/neutrino.rs`: add `pub fn open_draft(path) -> Result<Directory>`, and a portable
  `pub mod host` with `D`, `BATCH`, `CHECKPOINT_ROWS`, `ROUTES`, `CONV_ROWS`, `VOCAB`, `WINNERS`,
  `STRIDE`, `HIST`, `WIDTH(S)`, `route_groups`, `small_route_groups`, `trellis_code`,
  `validate_experts`, `validate_perm`, `Loader` (bytes/floats/book), `Embeddings` (`load`, `get`),
  and `working_set_cuda(ctx, draft, tp) -> Result<usize>`.
- Unit tests for the host helpers (no GPU): header parse, expert span validation, perm validation,
  embedding tier bounds, `route_groups` bounds. **Done when** `cargo test -p model --lib neutrino::host`
  passes.

### Task 2: CUDA kernels (`crates/cuda/cu/neutrino_ops.cu`) + arg structs

Write and compile (nvcc only) kernel-by-kernel with the arg structs in `params.rs`:
1. `neu_expand`, `neu_expert_gu_decode`, `neu_expert_dn_decode` (fused pack decode, residual combine),
   `neu_expert_gu_prefill`, `neu_expert_dn_prefill` (`mma.sync.m16n8k16`), `neu_route`,
   `neu_link_routes`, `neu_gather`.
2. `neu_attn_proj` (NF4 + NF5 inline + eora_B + fused UpdateKv), `neu_attn_decode` +
   `neu_attn_reduce`, `neu_attn_prefill`, `neu_o_proj`, `neu_eora_o_correct`.
3. `neu_depth`, `neu_rotate`, `neu_rotate_output`, `neu_normalize_pair`, `neu_gate_low`,
   `neu_message_gate`, `neu_dense`, `neu_dense_float`, `neu_correction`, `neu_residual`, `neu_copy`,
   `neu_nf4`, `neu_nf3`, `neu_tail`, `neu_unpermute`.
4. Draft kernels (`neu_tap`, `neu_fuse`, `neu_draft_*`, `neu_restore`).

**Verify:** `nvcc -arch=sm_86 -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v neutrino_ops.cu`
(zero spills), and `crates/cuda/tests/neutrino_cuda.rs` kernel tests (scalar references).

### Task 3: `NeutrinoCuda` TP=1 engine (`crates/cuda/src/neutrino.rs`)

- Loader/uploader mirroring `metal.rs::Builder` (weights, `ebook`/`vbook` half LUTs, `head.meta`).
- Visit op list (`48` visits), head ops, `Embeddings` staging, `pos` device cursor.
- `open` (ctx, optional draft), `reset`, `prompt`/`prefill` (chunked, checkpoints), `forward`,
  `scores`, `eval_logits`, `step_logits`, `generate` (sampled + greedy), `reusable_prefix`,
  `next_base`, `last_prefix`, `has_draft`, `pos`, `ctx`.
- Decode CUDA graph capture (body + head); prefill direct launches.
- **Tests:** synthetic tiny checkpoint (generated on the fly) vs CPU scalar reference; real-checkpoint
  ignored tests.

### Task 4: EAGLE3 draft (TP=1)

- `build_draft` port: tap norms, fuse, 3 draft layers, context KV (windows 1024/8192/1024), step KV,
  draft head (`head.t1` NF4 + `head.t0` 58 rows), `DraftPick` winners.
- `speculate` port (WIDTHS 3/5/10, confidence/streak policy, verify graphs, `Restore` on reject).
- Tests: verification accept/reject/rollback = greedy baseline on synthetic + real checkpoint.

### Task 5: `TP=2`

- `NeutrinoTp2` in `neutrino.rs` + `NeutrinoTpComm` (ring inboxes, push kernel + CE D2H pull path).
- Attention head-triple sharding (6-head KV layout, column-parallel `o_proj` partials, exchange A),
  expert-parallel MoE (64/128 experts per rank, local route lists, exchange B), replicated dense/draft.
- `open` selects `TP=2` from `--tp 2 --devices a,b`; single-rank fallback when `--tp 1`.
- Tests: toy TP=2 vs TP=1 logits (`< 1e-3`), real-checkpoint ignored parity + bench.

### Task 6: Serve / CLI / catalog / probe / perf

- `CudaGraph::Neutrino` arms in `crates/serve/src/lib.rs`; open in the CUDA `model.is_dir()` branch
  before the safetensors fallthrough (`neutrino-2-mac.weights` present); `is_inkling()` includes
  `tok.is_neutrino()` on CUDA; tokenizer checks (`vocab 200058`, `eos 200006`); chat rendering already
  handled by `inkling_chat::render_simple(.., tok.is_neutrino())`; prompt hints (`next_base`), prefix
  report.
- `cli` `info` + `serve` flag validation for the CUDA backend (`--tp 1|2`, `--devices`, one slot, FP16
  KV, `--ctx 1..=131072`, draft auto-discovery, `--n-draft` only 0; `--pp` refused).
- `catalog.rs`: `neutrino-2` hardware ids include CUDA targets, `supports_tp: true`, CUDA notes,
  TP=2 memory estimate branch (`estimate_mem_gib`), FV51 `weights_gib` split (dense replicated,
  experts 1/2, KV 6/8 heads at TP=2).
- `probe.rs`: TP=1/2 rows on `nvidia-ampere` (and other CUDA targets), 3090 tests (fits at TP=1 with
  ctx 8192/32768, TP=2 at 32K, 8 GB rejection only for apple).
- `perf_neutrino.rs`: CUDA path (`--tp`, `--draft`, `--ctx`, replay JSONL stdin like the Metal tool).

### Task 7: Docs

- `recipes/neutrino-2/neutrino-2-rtx3090.md` (download, TP=1/TP=2 commands, numbers, env vars).
- `docs/RTX3090.md` (move Neutrino-2 from §2 to §4, update §6 backlog, add measurement section).
- `AGENTS.md` (Neutrino-2 section: CUDA engine, TP=1|2, env vars, tests, recipe link).
- `docs/BENCHMARKS.md`, `README.md` tables.
