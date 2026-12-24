# Dory 2.0 4B Metal — core engine (PR 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `lunatic-local serve` runs NVIDIA Dory 2.0 4B (BF16 GGUF) on Apple Silicon Metal at 1–4 loops in `per_loop` cache mode, with chat, tool calls, per-request loop count, and catalog/probe/info entries, checked against NVIDIA's llama.cpp build.

**Architecture:** A new `dory2` engine: config and a plain-CPU f32 reference in `crates/model/src/dory2.rs`, a Metal engine in `dory2_gpu.rs` with engine-private kernels in `dory2.metal`, wired into `serve` as a new `ModelGraph::Dory2` variant and a new `ModelDialect::Dory2`. All loop-conditioning values are precomputed on the CPU at load. State lives in a "lane" (KV caches plus DeltaProduct states for every layer visit) with snapshot anchors for prefix reuse.

**Tech Stack:** Rust workspace (`crates/model`, `serve`, `cli`, `tokenizer`, `gguf`, `sidecar`, `vk`), Metal Shading Language compiled at runtime, Python 3 standard library for the fixture recorder.

**Spec:** `docs/superpowers/specs/2026-12-24-dory2-metal-design.md`. Read it first; the forward-pass maths, tensor table and state sizes are there and are not repeated here. This plan covers the spec's PR 1 only. `last_loop` mode (PR 2) and loop-draft (PR 3) get their own plans.

## Global Constraints

- Metal only. Do not edit any file under `crates/vk/metal_shaders/` or `crates/vk/shaders/`; where a shared kernel does not fit, add a private one to `crates/model/src/dory2.metal`.
- Do not change the behaviour of any other engine. Every edit to `crates/serve/src/lib.rs` and `http.rs` is an added arm or an added field.
- Weights stay BF16 as stored. Activations, DeltaProduct state and conditioning are f32.
- Loop count range 1–4. Server default 2 (`LUNATIC_DORY_LOOPS`), maximum `LUNATIC_DORY_MAX_LOOPS` (default 4). Cache mode `LUNATIC_DORY_KV_MODE`, only `per_loop` accepted in this PR; `last_loop` returns a load error saying it is not yet supported.
- RMSNorm eps `1e-5`; L2-normalise eps `1e-6` added to the sum of squares; stop tokens ids `2` and `11`.
- Tests that need the real model are `#[ignore]` and read its path from `DORY2_GGUF`. Tests that need a GPU skip when none is present, as `crates/model/src/nemochonk/tests.rs:15-17` does.
- Reference build: `~/.local/share/lunatic-dory/llama.cpp-dory/build/bin/llama-server` (commit `c7a2009584dce855eb7dece379010e89f1ceb521`). Model: `~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`. Neither is committed.
- Test commands: `cargo test --release --locked --features metal -p <crate> <filter>`. When running the whole Metal suite add `-- --skip sampled_m2_matches_screened_and_standalone_q6kp` (a known hang on this machine).
- The GPU is shared. Before any real-model test check that no other test binary or `llama-server` is running; never report timings taken while the machine is busy.
- Commit after every task. No AI attribution in commit messages. Never commit weights, fixtures larger than 200 KB, or anything under `~/.local/share/lunatic-dory/`.
- Before Task 1: `git fetch origin && git rebase origin/main` on `dory2-metal`.

## Review Focus

1. A request with `num_loops` of `0`, `5`, `"2"` or `2.5` gets HTTP 400 naming the allowed range; it never reaches the engine. (Task 10)
2. A conversation whose second request uses a different loop count from the first gives the same answer as a cold start at that loop count, not an answer built on the first request's cached state. (Task 7)
3. A prompt longer than the server's context returns the server's existing context-overflow error, and the lane is usable afterwards. (Task 7)
4. Malformed tool-call markup from the model (missing `</function>`, unknown function name) is returned as assistant text, not a 500 and not a half-parsed call. (Task 9)
5. A GGUF whose `dory2.layer_pattern` length differs from `dory2.block_count`, or whose block counts do not sum to it, fails at load with a message naming the key. (Task 3)

---

### Task 1: Reference recorder and fixtures

**Files:**
- Create: `tools/dory2_reference/record.py`, `tools/dory2_reference/README.md`
- Create: `tools/dory2_reference/corpus.txt` (tokenizer corpus, one case per line)
- Create: `crates/model/tests/fixtures/dory2_llama_parity.json`
- Create: `crates/tokenizer/tests/fixtures/dory2_tokenizer_parity.json`
- Create: `crates/serve/tests/fixtures/dory2_chat_template.json`

**Interfaces:**
- Produces `dory2_llama_parity.json`: `{"reference_commit", "cases": [{"name", "loops", "kv_mode", "batch_boundaries": [usize], "prompt_tokens": [u32], "generated": [u32], "chosen_logprob": [f32], "top": [[{"id": u32, "logprob": f32}; 5]]}]}`. `batch_boundaries` are the token offsets at which the reference started a new prompt batch (first element `0`).
- Produces `dory2_tokenizer_parity.json`: `{"cases": [{"text", "parse_special": bool, "tokens": [u32]}]}`.
- Produces `dory2_chat_template.json`: `{"cases": [{"name", "request": <OpenAI chat body>, "prompt": "<rendered string>"}]}`.

- [ ] **Step 1: Write `record.py`.** Standard library only. `record.py --server <path> --model <path> --out-dir <repo root>`. For each loop count 1–4 it starts `llama-server` on `127.0.0.1:18099` with `-ngl 999 --ctx-size 2048 --parallel 1 -b 512 -ub 512 --ctx-checkpoints 0 --no-context-shift --jinja --override-kv "dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:per_loop"`, waits for `/health`, and stops it afterwards. Per loop count it records three cases through `/completion` with `temperature 0`, `n_probs 5`, `cache_prompt false`, `n_predict 48`: a raw prompt (`"The capital of France is"`), a chat prompt with thinking off, and a chat prompt of at least 600 tokens (so the prompt spans two 512-token batches). Prompt tokens come from `/tokenize`; chat prompts are rendered through `/apply-template` first and sent as raw prompts. Tokenizer cases come from `/tokenize` over `corpus.txt`. Chat-template cases come from `/apply-template` for: no system message; system message; thinking off (`chat_template_kwargs.enable_thinking=false`); `medium_effort=true`; two-turn history with assistant `reasoning_content`; one tool defined; an assistant tool call followed by two tool results.
- [ ] **Step 2: Write `corpus.txt`** with at least 40 lines covering: digits and long numbers, mixed case, CJK, emoji, accented Latin, Rust and Python snippets, runs of spaces and newlines, URLs, and each of `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` both alone and inside text.
- [ ] **Step 3: Run it.** `python3 tools/dory2_reference/record.py --server ~/.local/share/lunatic-dory/llama.cpp-dory/build/bin/llama-server --model ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --out-dir .` Expected: three JSON files; 12 parity cases; `pgrep -fl llama-server` prints nothing afterwards.
- [ ] **Step 4: Verify the recorded batch boundaries.** For the long case, confirm from the server log that prompt batches started at the offsets written to `batch_boundaries`. If `llama-server` split anywhere else, record what it did, not what was asked for.
- [ ] **Step 5: Write `README.md`**: how to build the reference at the pinned commit (the cmake line with `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF`), how to run the recorder, and what each fixture holds.
- [ ] **Step 6: Commit** `test(dory2): reference recorder and llama.cpp fixtures`.

### Task 2: Tokenizer parity

**Files:**
- Create: `crates/tokenizer/tests/dory2_parity.rs`
- Modify (only if the test fails): `crates/tokenizer/src/lib.rs`

**Interfaces:**
- Consumes: `dory2_tokenizer_parity.json` (Task 1); `tokenizer::Tokenizer::from_gguf(&gguf::Gguf)`, `encode`, `encode_ordinary`.
- Produces: `Tokenizer::from_gguf` on the Dory GGUF gives llama.cpp's ids. Later tasks rely on that and nothing else.

- [ ] **Step 1: Write the test** `dory2_tokenizer_matches_llama_cpp` (`#[ignore]`, `DORY2_GGUF`): for every case, `encode` (when `parse_special`) or `encode_ordinary` equals `tokens`; on failure print the text and both id lists. Also assert `decode(tokens)` returns the text.
- [ ] **Step 2: Run it.** `DORY2_GGUF=… cargo test --release --locked -p tokenizer --test dory2_parity -- --ignored --nocapture`
- [ ] **Step 3: If it passes,** commit and stop. **If it fails,** add a merge-list BPE path: when `general.architecture == "dory2"`, rank pairs by their index in `tokenizer.ggml.merges` (as `llama-vocab.cpp` does) and honour `ignore_merges` (a pre-token that is itself in the vocabulary is emitted whole). No other architecture's path changes; add a unit test built with the existing `build_tok_gguf` helper showing a non-Dory Tekken GGUF tokenises as before.
- [ ] **Step 4: Run the test again;** expected PASS. Run `cargo test --release --locked -p tokenizer`; expected all pass.
- [ ] **Step 5: Commit** `test(tokenizer): Dory 2.0 parity with llama.cpp`.

### Task 3: Config

**Files:**
- Create: `crates/model/src/dory2.rs`
- Modify: `crates/model/src/lib.rs` (add `pub mod dory2;`)
- Test: unit tests in `dory2.rs`; `crates/model/tests/dory2_real.rs` (ignored)

**Interfaces:**
- Produces:
  ```rust
  pub enum Dory2LayerKind { Gdp, Attn, Mlp }
  pub enum Dory2KvMode { PerLoop, LastLoop }
  pub struct Dory2Config {
      pub n_embd: usize, pub n_vocab: usize, pub n_ctx_train: usize, pub n_ff: usize,
      pub n_head: usize, pub n_head_kv: usize, pub head_dim: usize, pub rms_eps: f32,
      pub layers: Vec<Dory2LayerKind>,           // physical, len = block_count
      pub n_input: usize, pub n_recurrent: usize, pub n_output: usize,
      pub max_loops: usize,                       // dory2.num_loops in the file
      pub cond_dim: usize, pub cond_max_loops: usize, pub adapter_rank: usize,
      pub input_mixing: bool,
      pub gdp_householder: usize, pub gdp_key_heads: usize, pub gdp_key_dim: usize,
      pub gdp_val_heads: usize, pub gdp_val_dim: usize, pub gdp_conv_kernel: usize,
      pub eos_ids: Vec<u32>,
  }
  pub fn is_dory2_gguf(g: &gguf::Gguf) -> bool;
  impl Dory2Config {
      pub fn from_gguf(g: &gguf::Gguf) -> anyhow::Result<Self>;
      pub fn conv_dim(&self) -> usize;                 // m*val + (m+1)*key
      pub fn gdp_instances(&self, loops: usize) -> usize;      // 12 + 11*loops for the real model
      pub fn attn_caches(&self, loops: usize) -> usize;        // 3 + 3*loops (per_loop)
      /// Visit order for `loops`: (physical layer, loop index or None, visit slot).
      pub fn schedule(&self, loops: usize) -> Vec<Dory2Visit>;
  }
  pub struct Dory2Visit { pub layer: usize, pub loop_idx: Option<usize>, pub slot: usize }
  ```
  `slot` is unique per visit and is the index of that visit's cache or state among visits of the same kind.

- [ ] **Step 1: Write failing unit tests** on a hand-built metadata map: the real pattern `M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-` with counts 14/24/14 gives 23 `Gdp`, 6 `Attn`, 23 `Mlp`; `gdp_instances(k) == 12 + 11*k` and `attn_caches(k) == 3 + 3*k` for k in 1..=4; `schedule(4).len() == 124`; `conv_dim() == 11264`. Error tests (Review Focus 5): pattern length ≠ `block_count`; counts not summing to `block_count`; an unknown pattern character; `householder_count > 16`; each error message contains the offending key name.
- [ ] **Step 2: Run;** expected FAIL (module missing).
- [ ] **Step 3: Implement** `from_gguf` from the keys in the spec's reference list (`dory2.*`), `is_dory2_gguf` as `general.architecture == "dory2"`.
- [ ] **Step 4: Run;** expected PASS. Add ignored test `dory2_real_config` asserting the real file gives `n_embd 3072`, `n_vocab 131072`, `max_loops 4`, `eos_ids` containing 2 and 11, and 774 tensors.
- [ ] **Step 5: Commit** `feat(dory2): config from GGUF`.

### Task 4: CPU reference forward and toy GGUF

**Files:**
- Modify: `crates/model/src/dory2.rs`
- Test: `crates/model/tests/dory2_cpu.rs`, `crates/model/tests/dory2_real.rs`

**Interfaces:**
- Consumes: `Dory2Config`, `schedule` (Task 3); fixtures (Task 1).
- Produces:
  ```rust
  /// Tiny synthetic checkpoint with the real layer pattern: n_embd 48, vocab 64, n_ff 96,
  /// 6 heads / 2 kv heads / head_dim 8, GDP 2 key heads x 8, 6 value heads x 8 (m = 3),
  /// cond_dim 16, adapter_rank 8, blocks 14/24/14, BF16 matrices, F32 vectors, seeded RNG.
  pub fn write_toy_dory2_gguf(path: &std::path::Path, seed: u64) -> anyhow::Result<Dory2Config>;
  pub struct Dory2CondTables { /* per loops K in 1..=max: per (visit) gamma, beta, gate, adapter_gate;
                                  per loop entry_gamma, entry_beta, input_mix, exit_gate */ }
  impl Dory2CondTables { pub fn build(g: &gguf::Gguf, cfg: &Dory2Config) -> anyhow::Result<Self>; }
  pub struct Dory2Cpu { /* weights dequantised to f32, cond tables */ }
  pub struct Dory2CpuState { /* loops, per-visit KV and GDP state, n_tokens */ }
  impl Dory2Cpu {
      pub fn open(g: &gguf::Gguf) -> anyhow::Result<Self>;
      pub fn new_state(&self, loops: usize) -> Dory2CpuState;
      /// Feed `ids` as one batch; returns logits [ids.len()][n_vocab].
      pub fn eval(&self, st: &mut Dory2CpuState, ids: &[u32]) -> anyhow::Result<Vec<Vec<f32>>>;
  }
  pub fn cpu_gdp_step(cfg: &Dory2Config, w: &GdpWeightsF32, y: &[f32],
                      conv_tail: &mut [f32], state: &mut [f32], out: &mut [f32]);
  ```
  The toy model keeps the real value-head to key-head ratio check general: value head `h` uses key head `h / (val_heads / key_heads)`.

- [ ] **Step 1: Write failing tests** in `dory2_cpu.rs` on the toy model:
  - `batch_equals_token_by_token`: for K in 1..=4, logits from `eval(all 20 tokens)` equal logits from 20 single-token `eval` calls, max abs diff ≤ 1e-4.
  - `loops_change_output`: logits at K=1 and K=2 differ by more than 1e-3 somewhere (guards against the loop being a no-op).
  - `gdp_step_matches_naive`: `cpu_gdp_step` equals a second, deliberately naive implementation written in the test from the spec's nine steps (dense matrices, no reuse of library helpers), max abs diff ≤ 1e-5 over 8 consecutive tokens.
  - `loop0_has_no_entry_norm`: zeroing `loop_entry_norm.weight` in a toy file leaves K=1 logits unchanged and changes K=2 logits.
  - `exit_gate_prior`: in a toy file with `loop_exit_gate` weight and bias zeroed, K=1 logits are unchanged when `loop_exit_gate.bias` is then set to any constant in a second file where the constant is 0, and change when it is 0.5 (the gate is `1 + linear` at loop 0, a plain linear with no sigmoid).
  - `output_block_uses_progress_one`: `Dory2CondTables` output-block vector for K equals the recurrent vector of loop K−1.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement** the toy writer, `Dory2CondTables::build` (f32, softplus as `x > 20 ? x : ln_1p(exp(x))`), and `Dory2Cpu` exactly per the spec's "Forward pass", "Attention layer" and "DeltaProduct layer" sections. Reuse `nemotron_h::rmsnorm_slice` if its formula is `x * rsqrt(mean(x²)+eps) * w`; otherwise write a private one.
- [ ] **Step 4: Run;** expected PASS.
- [ ] **Step 5: Add ignored test** `dory2_cpu_matches_llama` in `dory2_real.rs`: for the raw-prompt case at each K, feed `prompt_tokens` then each `generated` token (teacher forcing); at every step the argmax equals `generated[i]` unless the fixture's top two log-probabilities differ by less than `NEAR_TIE = 0.05`; `|logprob − chosen_logprob| ≤ 0.05`. Print exact-match and near-tie counts. Run it: `DORY2_GGUF=… cargo test --release --locked -p model --test dory2_real dory2_cpu_matches_llama -- --ignored --nocapture`. Expected PASS. A failure here means the maths in the spec is wrong: stop, find the divergent layer by comparing against `~/.local/share/lunatic-dory/llama.cpp-dory/src/models/dory2.cpp`, fix the code and the spec together.
- [ ] **Step 6: Commit** `feat(dory2): CPU reference forward and toy checkpoint`.

### Task 5: Metal DeltaProduct kernels

**Files:**
- Create: `crates/model/src/dory2.metal`, `crates/model/src/dory2_gpu.rs` (kernel plumbing only in this task)
- Modify: `crates/model/src/lib.rs`
- Test: `crates/model/tests/dory2_kernels.rs`

**Interfaces:**
- Consumes: `cpu_gdp_step`, toy writer (Task 4).
- Produces, in `dory2.metal`, selected by `#define OP n` as `nemochonk.metal` does, with every dimension passed in the frame struct (no hard-coded head sizes):
  - `OP 1` conv: causal depthwise kernel-4 over `conv_dim` channels with SiLU, reading and updating a 3-row tail.
  - `OP 2` prep: split, L2-normalise key and query heads, compute `exp(g)` and `β`.
  - `OP 3` recurrence: loops over `num_tokens` inside the kernel; state `[val_heads][key_dim][val_dim]` f32; optional checkpoint write after each token into `ckpt[token]`.
  - `OP 4` gated grouped RMSNorm (`o ⊙ silu(z)`, groups of `val_heads/key_heads * val_dim`).
  - `pub(crate) struct Dory2Kernels` with `fn new(gpu: &Gpu) -> Result<Self>` and one method per op taking buffers and a frame.
  - `pub(crate) struct GdpStateBufs { state, conv_tail, ckpt_state, ckpt_conv }` allocated per visit slot.

- [ ] **Step 1: Write failing tests** (skip without a GPU): for the toy shapes and for the real shapes (8×64 key, 96×32 value, random f32 inputs — no model needed), run OP 1–4 over 1 token and over 7 tokens and compare with `cpu_gdp_step`; max abs diff ≤ 1e-4. `checkpoint_restores`: run 5 tokens with checkpoints, restore checkpoint 2, run tokens 3–4 again, state equals the first run's.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement** the four ops and `Dory2Kernels`, compiled through `gpu.native_pipe` as `nemochonk/mod.rs:124-147` does.
- [ ] **Step 4: Run;** expected PASS.
- [ ] **Step 5: Commit** `feat(dory2): Metal DeltaProduct kernels`.

### Task 6: Metal engine forward

**Files:**
- Modify: `crates/model/src/dory2_gpu.rs`, `crates/model/src/dory2.metal`
- Test: `crates/model/tests/dory2_gpu.rs`

**Interfaces:**
- Consumes: Tasks 3–5; the `.qsc` sidecar (`sidecar` crate) as other GGUF engines use it.
- Produces:
  ```rust
  pub struct Dory2Opts { pub ctx: usize, pub loops: usize, pub max_loops: usize,
                         pub kv_mode: Dory2KvMode, pub chunk: usize }
  pub struct Dory2Gpu { /* … */ }
  impl Dory2Gpu {
      pub fn new(gpu: &Gpu, g: &gguf::Gguf, qsc: &sidecar::Sidecar, opts: Dory2Opts) -> Result<Self>;
      pub fn loops(&self) -> usize;
      /// Reset the lane and switch loop count. Errors if loops == 0 or > max_loops.
      pub fn set_loops(&mut self, gpu: &Gpu, loops: usize) -> Result<()>;
      pub fn reset(&mut self, gpu: &Gpu) -> Result<()>;
      pub fn n_tokens(&self) -> usize;
      /// Feed tokens at the lane's current end; returns logits of the last token.
      pub fn prefill(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>>;
      /// Like prefill but with explicit batch boundaries (offsets into ids, first = 0).
      pub fn prefill_partitioned(&mut self, gpu: &Gpu, ids: &[u32], bounds: &[usize]) -> Result<Vec<f32>>;
      pub fn step(&mut self, gpu: &Gpu, tok: u32) -> Result<Vec<f32>>;
      pub fn memory_bytes(cfg: &Dory2Config, opts: &Dory2Opts) -> u64;
  }
  ```
  New private ops in `dory2.metal`: layer conditioning (scale/shift, adapter, output gate — applied from the precomputed `Dory2CondTables` uploaded once), loop seam (entry norm+conditioning, input mixing, state update, exit gate), `relu²` on f32. `Dory2KvMode::LastLoop` returns `Err("last_loop cache mode is not supported yet")`.

- [ ] **Step 1: Decide kernel reuse by test, not by reading.** Write `shared_kernels_fit` in `dory2_gpu.rs` tests: the shared BF16 matrix multiply in f32-activation mode (`crates/kernels/src/qwen4.rs:826-833`) and the shared attention kernel (`nemotron_h_attn.metal`) each give the CPU result on toy shapes and on one real-shaped random case (3072→12288; 24/8 heads × 128), max abs diff ≤ 1e-3. Where one fails, add a private op to `dory2.metal` and point the test at it. Record which were reused in the module header comment.
- [ ] **Step 2: Write failing tests** on the toy model, for K in 1..=4: `gpu_matches_cpu_prefill` (20 tokens, last-token logits, max abs diff ≤ 1e-2 and same argmax); `gpu_matches_cpu_chunked` (`chunk = 4`, then 6 `step` calls, each step's logits vs CPU); `set_loops_resets` (`prefill` at K=2, `set_loops(3)`, `n_tokens() == 0`, and prefill result equals a fresh engine's at K=3); `max_loops_enforced` (`set_loops(5)` and `max_loops = 2` then `set_loops(3)` both error); `last_loop_rejected`.
- [ ] **Step 3: Run;** expected FAIL.
- [ ] **Step 4: Implement** weight upload, cond-table upload, lane buffers sized for `max_loops` at `ctx`, and the forward in the spec's order using `schedule(loops)`. Matrix multiplies are batched over the chunk; DeltaProduct runs token-serial inside OP 3.
- [ ] **Step 5: Run;** expected PASS.
- [ ] **Step 6: Commit** `feat(dory2): Metal engine forward at 1-4 loops`.

### Task 7: Anchors, prefix reuse, generation, batch evaluation

**Files:**
- Modify: `crates/model/src/dory2_gpu.rs`
- Test: `crates/model/tests/dory2_gpu.rs`, `crates/model/tests/all_engines_batch_parity.rs`

**Interfaces:**
- Consumes: Task 6; `model::sample::SampleCfg`; `prefix_cache::PrefixReport`.
- Produces (signatures mirror `NemotronHGpu` at `nemotron_h_gpu.rs:2518, 2996, 3369, 3664` so the server arms are alike):
  ```rust
  impl Dory2Gpu {
      pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32], allow_exact: bool) -> Result<usize>;
      pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)>;   // (logits, reused tokens)
      pub fn eval_logits_batch(&mut self, gpu: &Gpu, prefix: &[u32], suffixes: &[Vec<u32>]) -> Result<Vec<Vec<f32>>>;
      pub fn generate_stream(&mut self, gpu: &Gpu, ids: &[u32], max_new: usize, sample: &SampleCfg,
                             anchor_at: Option<usize>, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize>;
      pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize;
      pub fn last_prefix_report(&self) -> PrefixReport;
      pub fn num_slots(&self) -> usize;          // 1
  }
  ```
  An anchor is `(token position, token history up to it, a copy of every GDP visit's state and conv tail)`. Ring of 8. Anchors are taken at `anchor_at` (the server passes the offset of the final assistant header) and at the end of `prime_prefix`. Restore = copy states back and truncate every KV cache and the token history to the position. `eval_logits`/`generate_stream` reuse an anchor only when its length is strictly less than `ids.len()`; `prime_prefix` and `eval_logits_batch` allow an exact match (`AGENTS.md` invariant 4). Generation stops on ids 2 and 11.

- [ ] **Step 1: Write failing tests** on the toy model: `anchor_restore_equals_cold` (prefill 30 tokens with an anchor at 20, then `eval_logits` on the first 20 plus 5 different tokens: logits equal a fresh engine's, max abs diff ≤ 1e-5, and reused == 20); `no_anchor_means_cold` (a prompt sharing 10 tokens with history but no anchor there: reused == 0, result equals fresh); `loop_change_is_cold` (Review Focus 2: prefill at K=2, `set_loops(4)`, `eval_logits` same ids: reused == 0, equals fresh K=4); `overflow_recovers` (Review Focus 3: `ids.len() > ctx` errors, and a following in-range `eval_logits` equals fresh); `stops_on_eos` (a toy logit bias forcing id 11: `generate_stream` returns after emitting it); `empty_suffix_rejected` (`Err` containing `empty suffix in eval_logits_batch`).
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement** anchors, the five methods, and `eval_logits_batch` as the sequential fallback (prime the prefix once, then for each suffix restore the prefix anchor and prefill the suffix).
- [ ] **Step 4: Add the engine to `all_engines_batch_parity.rs`** using the toy GGUF, covering the five invariants listed at `AGENTS.md:577-584`.
- [ ] **Step 5: Run** `cargo test --release --locked --features metal -p model dory2` and the batch-parity test; expected PASS.
- [ ] **Step 6: Commit** `feat(dory2): anchors, prefix reuse, generation and batch evaluation`.

### Task 8: Real-model parity on Metal

**Files:**
- Modify: `crates/model/tests/dory2_real.rs`

**Interfaces:**
- Consumes: `prefill_partitioned`, `step` (Task 6); `dory2_llama_parity.json` (Task 1).

- [ ] **Step 1: Write ignored test** `dory2_metal_matches_llama`: for all 12 cases, `set_loops(case.loops)`, `prefill_partitioned(prompt_tokens, batch_boundaries)`, then teacher-force `generated`. Same acceptance rule and constants as `dory2_cpu_matches_llama` (`NEAR_TIE = 0.05`, log-probability tolerance 0.05); print per case the exact-match count, near-tie count and worst log-probability error.
- [ ] **Step 2: Run** with the GPU otherwise idle: `DORY2_GGUF=… cargo test --release --locked --features metal -p model --test dory2_real dory2_metal_matches_llama -- --ignored --nocapture --test-threads=1`. Expected PASS on all 12.
- [ ] **Step 3: If the tolerance is exceeded,** do not widen it first. Bisect by layer: dump per-layer hidden states from `Dory2Cpu` and the Metal engine for the failing prompt and fix the first layer whose difference exceeds 1e-2. Widen a constant only when the difference is shown to be accumulation-order rounding, and say so next to the constant.
- [ ] **Step 4: Commit** `test(dory2): Metal engine parity with llama.cpp at 1-4 loops`.

### Task 9: Chat dialect

**Files:**
- Create: `crates/serve/src/dory2_chat.rs`
- Modify: `crates/serve/src/lib.rs` (`ModelDialect::Dory2`; `model_dialect()` near line 2555; `render_for_model_effort` near line 3047), `crates/serve/src/http.rs` (streaming driver near line 2576; `prepare_prompt` dialect match near 1944; effort levels near 516)
- Test: unit tests in `dory2_chat.rs`; `crates/serve/tests/dory2_chat_template.rs`

**Interfaces:**
- Consumes: `dory2_chat_template.json` (Task 1).
- Produces:
  ```rust
  pub struct Dory2RenderOpts { pub enable_thinking: bool, pub medium_effort: bool,
                               pub truncate_history_thinking: bool }
  /// Returns the prompt string and the byte offset where the final assistant header starts.
  pub fn render_dory2_chat(messages: &[ChatMsg], tools: &[ToolDef], opts: &Dory2RenderOpts) -> (String, usize);
  /// Parses `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
  /// Returns None for anything that is not a complete, well-formed call to a declared function.
  pub fn parse_dory2_tool_call(markup: &str, tools: &[ToolDef]) -> Option<ParsedToolCall>;
  ```
  Use the server's existing message, tool and parsed-call types (as `qwen4_chat.rs` does); the names above stand for them. If `qwen4_chat::parse_tool_call_markup` (`qwen4_chat.rs:788`) accepts exactly this markup, call it from `parse_dory2_tool_call` instead of writing a second parser. `reasoning_effort` `none`/`off` → `enable_thinking = false`; `low`/`medium` → `medium_effort = true`; anything else → thinking on.

- [ ] **Step 1: Write the failing golden test** `dory2_render_matches_reference`: for every case in `dory2_chat_template.json`, `render_dory2_chat` output equals `prompt` byte for byte.
- [ ] **Step 2: Write failing parser tests:** a one-parameter call; a multi-line parameter value; two calls in one message; and Review Focus 4 — missing `</function>`, missing `</tool_call>`, and an undeclared function name each return `None`.
- [ ] **Step 3: Write failing dialect tests:** an engine opened on the toy Dory GGUF built with tokenizer `pre = pixtral` reports `ModelDialect::Dory2` from `model_dialect()`, and `render_for_model_effort` output starts with `<|im_start|>system\n` (not a Mistral `[INST]`).
- [ ] **Step 4: Run;** expected FAIL.
- [ ] **Step 5: Implement** the renderer by mirroring `chat_template.jinja` (fetch it from the BF16 repo into a scratch directory to read; do not commit it), the parser, and the three dialect checks — each tests the architecture before `tok.is_tekken()`. Wire the streaming tool-call state machine the way the Qwen4 dialect is wired.
- [ ] **Step 6: Run** `cargo test --release --locked --features metal -p serve dory2`; expected PASS. Run the full `serve` tests; expected no other test changes result.
- [ ] **Step 7: Commit** `feat(serve): Dory 2.0 chat dialect and tool calls`.

### Task 10: Server wiring and per-request loop count

**Files:**
- Modify: `crates/serve/src/lib.rs` (`ModelGraph::Dory2(Box<model::dory2_gpu::Dory2Gpu>)` under `#[cfg(target_os = "macos")]`; `Engine::open_impl` arch branch in the GGUF/Metal section; every match site that has a `NemotronH` arm; `GenReq`/`QueuedGenReq`), `crates/serve/src/http.rs` (`prepare_prompt`, `PreparedPrompt`, the `/v1/responses` key list near 4024, `/v1/models` advertisement near 600)
- Test: `crates/serve/tests/dory2_serve.rs`

**Interfaces:**
- Consumes: Tasks 6, 7, 9.
- Produces: optional `num_loops: Option<u8>` on `PreparedPrompt` and `QueuedGenReq`, parsed from top-level `num_loops` or `vllm_xargs.num_loops`; before generation the Dory arm calls `set_loops` only when the value differs from `loops()`. Environment: `LUNATIC_DORY_LOOPS` (default 2), `LUNATIC_DORY_MAX_LOOPS` (default 4), `LUNATIC_DORY_KV_MODE` (default `per_loop`). `backend_summary` names loops, max loops and cache mode. The server passes the renderer's assistant-header offset, converted to a token index, as `anchor_at`.

- [ ] **Step 1: Write failing tests** against a server started in-process on the toy GGUF (follow an existing in-process serve test): `chat_round_trip` (200, non-empty content); `num_loops_changes_engine` (request with `num_loops: 3`, then engine `loops() == 3`); `vllm_alias` (`vllm_xargs.num_loops: 1`); Review Focus 1 — `num_loops` of `0`, `5`, `"2"`, `2.5` each return 400 whose message contains `1` and the configured maximum; `num_loops_above_max` with `LUNATIC_DORY_MAX_LOOPS=2` and `num_loops: 3` → 400; `other_engines_ignore_num_loops` (an existing toy engine with `num_loops: 3` → 200); `thinking_off` (`enable_thinking: false` renders `<think></think>` in the prompt handed to the engine).
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement.** For default sampling: if the server has a per-model default mechanism, use temperature 1.0 and top-p 0.95 for this dialect; if it has none, leave request handling unchanged (the recipe documents the recommended values).
- [ ] **Step 4: Run** `cargo test --release --locked --features metal -p serve`; expected PASS. Run `cargo check --workspace --tests --locked --features metal`; expected clean.
- [ ] **Step 5: Commit** `feat(serve): serve Dory 2.0 with per-request loop count`.

### Task 11: Catalog, probe, info, docs, live check

**Files:**
- Modify: `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/main.rs` (`info`), `AGENTS.md`, `README.md`
- Create: `recipes/dory2-4b/dory2-4b-apple-silicon.md`
- Test: existing catalog/probe tests plus `dory2_catalog_entry`

**Interfaces:**
- Consumes: `Dory2Gpu::memory_bytes`, `Dory2Config`.

- [ ] **Step 1: Write failing tests:** `catalog` lists a model with arch `dory2`, quantisation `BF16`, an Apple Silicon Metal target; `probe` on a simulated 64 GB Apple Silicon machine marks it runnable and on an 8 GB one does not; `info` on the toy GGUF prints loops, max loops, cache mode and a memory figure equal to `memory_bytes`.
- [ ] **Step 2: Implement** the `ModelSpec` (use the Nemotron-3-Nano-4B entry at `catalog.rs:1077-1090` as the template), the probe fit, and the `info` arm. State in the entry's notes: "Tested on Apple M4 Max, macOS 26."
- [ ] **Step 3: Run** `cargo test --release --locked --features metal -p cli`; expected PASS.
- [ ] **Step 4: Live check on the real model,** GPU otherwise idle. `cargo build --release --locked --features metal`, then `./target/release/lunatic-local serve ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --port 18100`. With `curl` against `127.0.0.1:18100`: a chat request (thinking on) returns reasoning and an answer; the same with `enable_thinking: false` returns no reasoning; a request with one tool defined and a prompt that needs it returns a `tool_calls` entry with valid JSON arguments, and sending the tool result back returns a final answer; `num_loops: 1` and `num_loops: 4` both succeed; `num_loops: 9` returns 400. Stop the server. Keep the transcripts for the PR text; do not commit them.
- [ ] **Step 5: Measure,** only when the machine is idle: prefill and decode tokens per second at K = 1, 2, 3, 4 for a 600-token prompt and 128 generated tokens, three runs each, alternating with `llama-server` on the same prompts. Put the table in the recipe, labelled measured, with the commit hash and date.
- [ ] **Step 6: Write the docs:** `AGENTS.md` section (what it is, env vars, `num_loops`, memory at default and full context), README model list line, and the recipe (download, serve command, loop-count guidance from the model card, recommended sampling, licence OpenMDW-1.1, known limits: Metal only, one slot, `per_loop` only).
- [ ] **Step 7: Run the full gate:** `cargo test --workspace --locked --features metal -- --skip sampled_m2_matches_screened_and_standalone_q6kp` and `cargo check --release --locked --features metal --bins`. Read the output; expected no failures.
- [ ] **Step 8: Commit** `feat(cli): catalog, probe and docs for Dory 2.0 4B`.

After Task 11: one whole-branch review, one fix round, then `git fetch origin && git rebase origin/main`, re-run Step 7, and stop. Opening the pull request waits for Nat.
