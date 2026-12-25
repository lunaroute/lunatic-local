# Dory 2.0 4B Metal — core engine (PR 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `lunatic-local serve` runs NVIDIA Dory 2.0 4B (BF16 GGUF) on Apple Silicon Metal at 1–4 loops in `per_loop` cache mode, with chat, tool calls, per-request loop count, and catalog/probe/info entries, checked against NVIDIA's llama.cpp build.

**Architecture:** A new `dory2` engine: config and a plain-CPU f32 reference in `crates/model/src/dory2.rs`, a Metal engine in `dory2_gpu.rs` that reuses the shared multiply and attention kernels and adds engine-private kernels in `dory2.metal`, wired into `serve` as `ModelGraph::Dory2` and `ModelDialect::Dory2`. Loop-conditioning values are precomputed on the CPU at load. State lives in a "lane" (KV caches plus DeltaProduct states for every layer visit) with snapshot anchors for prefix reuse, placed from the server's existing prompt hints.

**Tech Stack:** Rust workspace (`crates/model`, `serve`, `cli` (package name `lunatic-local`), `tokenizer`, `gguf`, `sidecar`, `kernels`, `vk`, `prefix-cache`), Metal Shading Language compiled at runtime, Python 3 standard library for the fixture recorder.

**Spec:** `docs/superpowers/specs/2026-12-24-dory2-metal-design.md`. Read it first; the forward-pass maths, tensor table and state sizes are there and are not repeated here. This plan covers the spec's PR 1 only. `last_loop` mode (PR 2) and loop-draft (PR 3) get their own plans.

## Global Constraints

- Metal only. Never edit a file under `crates/vk/metal_shaders/` or `crates/vk/shaders/`. New kernels go in `crates/model/src/dory2.metal`.
- Do not change the behaviour of any other engine or dialect. Existing tests in `serve`, `tokenizer` and `model` keep passing unmodified.
- Weights stay BF16 as stored. Hidden states, DeltaProduct state and conditioning are f32 buffers; KV is f16.
- Loop count range 1–4. Server default 2 (`LUNATIC_DORY_LOOPS`), maximum `LUNATIC_DORY_MAX_LOOPS` (default 4). `LUNATIC_DORY_KV_MODE` accepts only `per_loop` in this PR; `last_loop` is a load error saying it is not yet supported. A request without `num_loops` runs at the server default.
- RMSNorm eps `1e-5`; L2-normalise eps `1e-6` added to the sum of squares; stop tokens ids `2` and `11`; no beginning-of-sequence token.
- The engine rejects at load: `n_embd`, `n_ff`, the adapter rank or any other multiply input width not a multiple of 32; attention head size not a multiple of 16.
- Toy model dimensions, used by every default-suite test: `n_embd 96`, `n_ff 192`, vocab 288, attention 6 query / 2 KV heads × 16, DeltaProduct 3 steps, 2 key heads × 8, 24 value heads × 4, conv kernel 4 (`conv_dim 352`), cond dim 16, adapter rank 32, blocks 14/24/14 with the real layer pattern, file `max_loops 4`, matrices BF16, vectors F32.
- Tests that need the real model are `#[ignore]` and read its path from `DORY2_GGUF`. Tests that need a GPU skip when none is present (`crates/model/src/nemochonk/tests.rs` shows the pattern). Tests build their own sidecar with `sidecar::build(&gguf, &path.with_extension("qsc"), 16384)`.
- Reference build: `~/.local/share/lunatic-dory/llama.cpp-dory/build/bin/llama-server` (commit `c7a2009584dce855eb7dece379010e89f1ceb521`). Model: `~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`. Neither is committed.
- Test commands: `cargo test --release --locked --features metal -p <package> <filter>`. For the whole suite add `-- --skip sampled_m2_matches_screened_and_standalone_q6kp` (a known hang on this machine).
- The GPU is shared. Before any real-model test check that no other test binary or `llama-server` is running. Never report timings taken while the machine is busy.
- Line numbers in this plan were read at upstream `e74bf18`; find each site by the symbol named beside it.
- Commit after every task. No AI attribution in commit messages. Never commit weights or any fixture over 200 KB.

## Review Focus

1. A request with `num_loops` of `0`, `5`, `"2"` or `2.5` gets HTTP 400 naming the allowed range; it never reaches the engine. (Task 11)
2. A request without `num_loops` after one with `num_loops: 4` runs at the server default, and gives the same answer as a cold start at the default. (Tasks 8, 11)
3. Text supplied by a user or a tool result that contains `<|im_end|>`, `<tool_call>` or `</think>` is tokenised as plain text: it cannot end the turn or open a tool call. (Task 10)
4. A tool-call block that does not parse (missing `</function>`, unterminated `<parameter=`) is dropped: no 500, no call with a lost argument, no markup in the content, on streaming and buffered responses alike. (Task 10)
5. A GGUF whose `dory2.layer_pattern` length differs from `dory2.block_count`, whose block counts do not sum to it, or whose widths break the multiple-of-32 / multiple-of-16 rules, fails at load with a message naming the key. (Task 3)

---

### Task 0: Rebase and baseline

- [ ] **Step 1:** `git fetch origin && git rebase origin/main` on `dory2-metal`.
- [ ] **Step 2:** With the machine otherwise idle, run `cargo test --workspace --locked --features metal -- --skip sampled_m2_matches_screened_and_standalone_q6kp`. Record every failing test name in the branch's first commit message body of Task 1 ("Baseline failures at <commit>: …" or "none"). Later failures are judged against this list.

### Task 1: Reference recorder and fixtures

**Files:**
- Create: `tools/dory2_reference/record.py`, `tools/dory2_reference/README.md`, `tools/dory2_reference/corpus.jsonl`
- Create: `crates/model/tests/fixtures/dory2_llama_parity.json`
- Create: `crates/tokenizer/tests/fixtures/dory2_tokenizer_parity.json`
- Create: `crates/serve/tests/fixtures/dory2_chat_template.json`

**Interfaces:**
- Produces `dory2_llama_parity.json`: `{"reference_commit", "server_flags", "cases": [{"name", "loops", "kv_mode", "batch_boundaries": [usize], "prompt_tokens": [u32], "generated": [u32], "chosen_logprob": [f32], "top": [[{"id": u32, "logprob": f32}; 5]]}]}`. `batch_boundaries` are the token offsets at which the reference started each prompt batch (first element `0`). When generation ended on the stop token, `generated` ends with `11`.
- Produces `dory2_tokenizer_parity.json`: `{"cases": [{"text", "special": [u32], "plain": [u32]}]}` (`special` = `parse_special: true`, `plain` = `false`).
- Produces `dory2_chat_template.json`: `{"cases": [{"name", "request": <OpenAI chat body>, "prompt": "<rendered string>", "prompt_tokens": [u32]}]}`.

- [ ] **Step 1: Write `record.py`.** Standard library only. `record.py --server <path> --model <path> --out-dir <repo root>`. For each loop count 1–4 it starts `llama-server` on `127.0.0.1:18099` with `-ngl 999 --ctx-size 4096 --parallel 1 -b 512 -ub 512 --ctx-checkpoints 0 --no-context-shift --jinja --no-reasoning-preserve --override-kv "dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:per_loop"`, waits for `/health`, and stops it with SIGTERM afterwards.
  - Parity cases, three per loop count, through `/completion` with `temperature 0`, `n_probs 5`, `cache_prompt false`, `n_predict 48`, `stream true`, `return_progress true`: (a) raw `"The capital of France is"`; (b) a chat prompt with thinking on asking for a three-sentence explanation (so generation runs the full 48 tokens); (c) a chat prompt of at least 880 tokens. `batch_boundaries` come from the `prompt_progress.processed` values of the stream events. Prompt tokens come from `/tokenize` with `parse_special: true` sent explicitly; chat prompts are rendered through `/apply-template` first.
  - Tokenizer cases: every line of `corpus.jsonl` through `/tokenize` twice, with `parse_special` `true` and `false` sent explicitly.
  - Chat-template cases through `/apply-template`, each also tokenised: no system message; system message; `chat_template_kwargs.enable_thinking=false`; `medium_effort=true`; two-turn history whose assistant turn has `reasoning_content`; one tool defined; an assistant tool call followed by two tool results; an assistant tool-call turn carrying reasoning followed by a new user message; a tool result whose text contains `<|im_end|>`. Every tool in a fixture has a `description` and no extra keys such as `strict` (the server rewrites requests that lack them before rendering).
- [ ] **Step 2: Write `corpus.jsonl`** (`{"text": …}` per line, at least 80 lines): digits and long numbers, mixed case, CJK, emoji, accented Latin, Rust/Python/JSON snippets, runs of 1–16 spaces, tabs, newlines, repeated characters (`aaaa`, `====`), URLs, and each of `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>` alone and as `a<marker>b`. No decimal digits from Unicode 16 or later (the reference's character table predates them).
- [ ] **Step 3: Run it** with the GPU otherwise idle. Expected: three JSON files; 12 parity cases; for case (c) `batch_boundaries == [0, 512]`; `pgrep -fl llama-server` prints nothing afterwards.
- [ ] **Step 4: Check repeatability.** Run the recorder a second time into a scratch directory and `cmp` the three files against the first run. Expected: identical.
- [ ] **Step 5: Write `README.md`**: how to build the reference at the pinned commit (cmake with `-DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF`, target `llama-server`), how to run the recorder, what each fixture holds, and why `--no-reasoning-preserve` and `--ctx-checkpoints 0` are set.
- [ ] **Step 6: Commit** `test(dory2): reference recorder and llama.cpp fixtures`.

### Task 2: Tokenizer parity and the Dory flag

**Files:**
- Create: `crates/tokenizer/tests/dory2_parity.rs`
- Modify: `crates/tokenizer/src/lib.rs`

**Interfaces:**
- Consumes: `dory2_tokenizer_parity.json`; `Tokenizer::from_gguf`, `encode`, `encode_ordinary`, `decode`, `tokenize_protocol_segment`, `special_id`.
- Produces: `Tokenizer::is_dory2(&self) -> bool`, set in `from_gguf` when `general.architecture == "dory2"` (as `is_qwen35` is set) and `false` in the other constructors; `qwen_tool_call_ids()` returns the `<tool_call>` / `</tool_call>` ids (14, 15) when `is_dory2`.

- [ ] **Step 1: Write the ignored test** `dory2_tokenizer_matches_llama_cpp` (`DORY2_GGUF`): for every case `encode(text) == special`; for cases whose text contains none of the six markers `<think>` `</think>` `<tool_call>` `</tool_call>` `<tool_response>` `</tool_response>`, `encode_ordinary(text) == plain`; for cases that do contain one, `encode_ordinary(text)` contains no id in `12..=17`; `decode(special) == text`. Also assert `tokenize_protocol_segment` gives the single id for each of the eight markers, `is_dory2()` is true, `qwen_tool_call_ids() == Some((14, 15))` (match the method's actual return shape), and `bos()` is `None`.
- [ ] **Step 2: Run;** expected FAIL on `is_dory2` only. If any `encode` case fails, stop and report: a scratch probe measured 0 such differences in 457,150 fragments, so a failure means the fixture or the test is wrong.
- [ ] **Step 3: Implement** the flag and the `qwen_tool_call_ids` admission. Add a unit test that a non-Dory Tekken GGUF still reports `is_dory2() == false` and `qwen_tool_call_ids() == None`.
- [ ] **Step 4: Run** the ignored test and `cargo test --release --locked -p tokenizer`; expected PASS.
- [ ] **Step 5: Commit** `feat(tokenizer): recognise Dory 2.0 and check parity with llama.cpp`.

### Task 3: Config

**Files:**
- Create: `crates/model/src/dory2.rs`
- Modify: `crates/model/src/lib.rs` (add `pub mod dory2;`)
- Test: `crates/model/tests/dory2_config.rs`; `crates/model/tests/dory2_real.rs` (ignored)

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
  pub struct Dory2Visit { pub layer: usize, pub loop_idx: Option<usize>, pub slot: usize }
  pub fn is_dory2_gguf(g: &gguf::Gguf) -> bool;
  impl Dory2Config {
      pub fn from_gguf(g: &gguf::Gguf) -> anyhow::Result<Self>;
      pub fn conv_dim(&self) -> usize;                    // m*val_heads*val_dim + (m+1)*key_heads*key_dim
      pub fn gdp_instances(&self, loops: usize) -> usize;
      pub fn attn_caches(&self, loops: usize) -> usize;   // per_loop
      pub fn schedule(&self, loops: usize) -> Vec<Dory2Visit>;
  }
  ```
  Config tests write a metadata-only GGUF file with a helper local to the test file (follow `build_dense_gguf` in `crates/model/tests/nemotron_h.rs`), taking a list of key overrides.
  `slot` is unique among visits of the same kind. Keys read: `dory2.block_count`, `context_length`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.key_length`, `attention.layer_norm_rms_epsilon`, `dory2.input_layer_count`, `dory2.recurrent_layer_count`, `dory2.output_layer_count`, `dory2.num_loops`, `dory2.layer_pattern`, `dory2.loop_conditioning.hidden_size`, `dory2.loop_conditioning.max_loops`, `dory2.loop_adapter_rank`, `dory2.loop_input_mixing`, `dory2.ssm.conv_kernel`, `dory2.ssm.state_size` (key dim), `dory2.ssm.time_step_rank` (value heads), `dory2.ssm.group_count` (key heads), `dory2.ssm.inner_size` (value heads × value dim), `dory2.ssm.householder_count`. `gguf::Meta` cannot be built in memory, so config tests write a file.

- [ ] **Step 1: Write failing tests** on a metadata GGUF with the real values: 23 `Gdp`, 6 `Attn`, 23 `Mlp`; `gdp_instances(k) == 12 + 11*k` and `attn_caches(k) == 3 + 3*k` for k in 1..=4; `schedule(4).len() == 124`; `conv_dim() == 11264`. Error tests (Review Focus 5), each asserting the message contains the offending key: pattern length ≠ `block_count`; counts not summing to `block_count`; an unknown pattern character; `householder_count > 16`; `embedding_length` 48; `attention.key_length` 8; `loop_adapter_rank` 8.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run;** expected PASS. Add ignored test `dory2_real_config`: the real file gives `n_embd 3072`, `n_vocab 131072`, `max_loops 4`, `eos_ids` containing 2 and 11, and 774 tensors.
- [ ] **Step 5: Commit** `feat(dory2): config from GGUF`.

### Task 4: Shared-kernel fit

**Files:**
- Create: `crates/model/tests/dory2_shared_kernels.rs`

**Interfaces:**
- Consumes: the shared batched multiply (`kernels::qwen4`, BF16 weights with f32 activation buffers, builder near `crates/kernels/src/qwen4.rs:826`), the shared matrix-vector op `Q4_OP_GEMV_BF16`, the shared attention and KV-write kernels (`kernels::nemotron_h`, `nemotron_h_attn.metal`). `crates/model/src/nemochonk/mod.rs` (near lines 29, 120, 583) shows an engine with a private Metal file calling the shared kernels on the same `Gpu` and buffers.
- Produces: a recorded decision, in the test file's header comment, of which shared kernels the engine uses for prefill and decode, with the measured worst error for each.

- [ ] **Step 1: Write the tests** (skip without a GPU), each comparing against a plain f32 CPU loop on seeded random data:
  - `gemv_exact`: matrix-vector at 3072→{96, 288, 512, 1024, 1536, 3072, 9216, 12288}, 12288→3072, 3072→256, 256→3072 and toy 96→{16, 24, 48, 72, 96, 192, 288}; max abs diff ≤ 1e-4 relative to output rms.
  - `gemm_prefill`: batched multiply at the same shapes with batch 1, 3, 4, 64 and 512; record max abs diff relative to output rms; assert ≤ 2e-3. Inputs for the 12288-wide case are squares of non-negative values (as after `relu²`).
  - `attention_fits`: 24/8 heads × 128 and toy 6/2 × 16, causal, no positions, two caches addressed by layer slot, decode (1 token) and prefill (7 tokens) against a CPU attention; max abs diff ≤ 2e-3.
  - `gemm_overflow`: an input of 70,000.0 produces a non-finite or wrong result (documents the 16-bit operand limit the private `relu²` must clamp to).
- [ ] **Step 2: Run** with the GPU otherwise idle. Expected: `gemv_exact`, `attention_fits`, `gemm_overflow` pass; `gemm_prefill` passes or reports its figure.
- [ ] **Step 3: Record the decision.** If `gemm_prefill` passes, prefill uses the shared batched multiply, pending Task 5 Step 6. If it fails at any real shape, Task 7 adds a private batched multiply with f32 operands to `dory2.metal`; write that in the header comment.
- [ ] **Step 4: Commit** `test(dory2): shared Metal kernels at Dory shapes`.

### Task 5: CPU reference forward and toy GGUF

**Files:**
- Modify: `crates/model/src/dory2.rs`
- Test: `crates/model/tests/dory2_cpu.rs`, `crates/model/tests/dory2_real.rs`

**Interfaces:**
- Consumes: `Dory2Config`, `schedule` (Task 3); fixtures (Task 1).
- Produces:
  ```rust
  pub struct Dory2ToyOpts { pub seed: u64, pub logit_bias: Option<(u32, f32)> }   // bias one output row
  /// Synthetic checkpoint with the Global Constraints' toy dimensions and a tokenizer:
  /// ids 0-11 control (2 = </s>, 10 = <|im_start|>, 11 = <|im_end|>), 12-17 the six
  /// think/tool markers as user-defined, then 256 byte tokens, padded to 288;
  /// tokenizer.ggml.model = gpt2, pre = pixtral, general.architecture = dory2.
  pub fn write_toy_dory2_gguf(path: &Path, opts: &Dory2ToyOpts) -> anyhow::Result<Dory2Config>;
  pub struct Dory2CondTables { /* per K in 1..=max_loops: per visit gamma, beta, gate, adapter_gate;
                                  per loop entry_gamma, entry_beta, input_mix, exit_gate */ }
  impl Dory2CondTables { pub fn build(g: &gguf::Gguf, cfg: &Dory2Config) -> anyhow::Result<Self>; }
  pub struct Dory2Cpu { /* weights kept BF16 and widened per row; cond tables */ }
  pub struct Dory2CpuState { /* loops, per-visit KV and GDP state, n_tokens */ }
  pub struct Dory2CpuOpts { pub half_operands_in_batches: bool }   // mimic the shared prefill multiply
  impl Dory2Cpu {
      pub fn open(g: &gguf::Gguf, opts: Dory2CpuOpts) -> anyhow::Result<Self>;
      pub fn new_state(&self, loops: usize) -> Dory2CpuState;
      /// Feed `ids` as one batch; returns logits [ids.len()][n_vocab].
      pub fn eval(&self, st: &mut Dory2CpuState, ids: &[u32]) -> anyhow::Result<Vec<Vec<f32>>>;
  }
  pub fn cpu_gdp_step(cfg: &Dory2Config, w: &GdpWeightsF32, y: &[f32],
                      conv_tail: &mut [f32], state: &mut [f32], out: &mut [f32]);
  ```
  With `half_operands_in_batches`, every matrix multiply in an `eval` call of more than one token rounds weights and activations to f16 before multiplying and accumulates in f32; single-token calls stay exact.

- [ ] **Step 1: Write failing tests** in `dory2_cpu.rs` on the toy model:
  - `batch_equals_token_by_token`: for K in 1..=4, logits from `eval(all 20 tokens)` equal logits from 20 single-token calls, max abs diff ≤ 1e-4.
  - `loops_change_output`: logits at K=1 and K=2 differ by more than 1e-3 somewhere.
  - `gdp_step_matches_naive`: `cpu_gdp_step` equals a deliberately naive implementation written in the test from the spec's nine steps, max abs diff ≤ 1e-5 over 8 consecutive tokens.
  - `loop0_has_no_entry_norm`: zeroing `loop_entry_norm.weight` leaves K=1 logits unchanged and changes K=2 logits.
  - `exit_gate_is_one_plus_linear_at_loop0`: with `loop_exit_gate.weight` zeroed and `.bias` all `-1.0` (gate 0), K=1 logits do not change when a recurrent-block MLP weight is perturbed; with bias `0.0` (gate 1) the same perturbation changes them.
  - `output_block_uses_progress_one`: the output-block conditioning for K equals the recurrent conditioning of loop K−1.
  - `toy_tokenizer_round_trips`: `Tokenizer::from_gguf` on the toy file encodes and decodes `"Hello <think>x</think>"` and reports `is_dory2()`.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement** the toy writer, `Dory2CondTables::build` (f32; softplus as `x > 20 ? x : ln_1p(exp(x))`), and `Dory2Cpu` per the spec's "Forward pass", "Attention layer" and "DeltaProduct layer". Multiplies use threads over output rows (the real model is about 4 billion parameters).
- [ ] **Step 4: Run;** expected PASS.
- [ ] **Step 5: Add ignored test** `dory2_cpu_matches_llama` in `dory2_real.rs`: for the raw-prompt case at each K, replay `batch_boundaries` for the prompt, then teacher-force each `generated` token. At every step the argmax equals `generated[i]` unless the fixture's top two log-probabilities differ by less than `NEAR_TIE`; `|logprob − chosen_logprob| ≤ LOGPROB_TOL`. Start with `NEAR_TIE = 0.05`, `LOGPROB_TOL = 0.05`; print exact-match count, near-tie count and worst error. Run it. Expected PASS. A failure means the maths in the spec is wrong: find the first divergent layer against `~/.local/share/lunatic-dory/llama.cpp-dory/src/models/dory2.cpp`, fix the code and the spec together. After it passes, set both constants to four times the worst observed error (not below 0.005) and say so beside them.
- [ ] **Step 6: Decide prefill precision.** Add ignored test `dory2_cpu_half_prefill_within_tolerance`: the same test with `half_operands_in_batches: true`, on the raw case and the 880-token chat case, K = 1 and 4. If it passes with the constants from Step 5, prefill keeps the shared batched multiply. If it fails, Task 7 uses a private f32 batched multiply; record the result in `dory2_shared_kernels.rs`'s header comment.
- [ ] **Step 7: Commit** `feat(dory2): CPU reference forward and toy checkpoint`.

### Task 6: Metal DeltaProduct kernels

**Files:**
- Create: `crates/model/src/dory2.metal`, `crates/model/src/dory2_gpu.rs` (kernel plumbing only)
- Modify: `crates/model/src/lib.rs`
- Test: unit tests inside `dory2_gpu.rs` (`#[cfg(test)] mod kernel_tests`)

**Interfaces:**
- Consumes: `cpu_gdp_step`, toy writer (Task 5).
- Produces, in `dory2.metal`, selected by `#define OP n` as `nemochonk.metal` does, every dimension passed in the frame struct:
  - `OP 1` conv: causal depthwise kernel-4 over `conv_dim` channels with SiLU, reading and updating a 3-row tail of pre-convolution vectors.
  - `OP 2` prep: split, L2-normalise key and query heads, compute `exp(g)` and `β`.
  - `OP 3` recurrence: loops over `num_tokens` inside the kernel; state `[val_heads][key_dim][val_dim]` f32; value head `h` uses key head `h / (val_heads / key_heads)`.
  - `OP 4` gated grouped RMSNorm (`o ⊙ silu(z)`, groups of `val_heads / key_heads * val_dim`).
  - `pub(crate) struct Dory2Kernels` with `fn new(gpu: &Gpu) -> Result<Self>` and one method per op.
  - `pub(crate) struct GdpStateBufs { state, conv_tail }` per visit slot, with `fn snapshot_into(&self, gpu, dst: &GdpStateBufs)` and `fn restore_from(&self, gpu, src: &GdpStateBufs)`.

- [ ] **Step 1: Write failing tests** (skip without a GPU): for the toy shapes and the real shapes (8×64 keys, 96×32 values, random f32 inputs), run OP 1–4 over 1 token and over 7 tokens and compare with `cpu_gdp_step`; max abs diff ≤ 1e-4. `snapshot_restores`: run 5 tokens, snapshot after token 2, run to 5, restore, run tokens 3–5 again; final state equals the first run's exactly.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement,** compiling through `gpu.native_pipe` as `nemochonk/mod.rs` `compile_op_mpp` does.
- [ ] **Step 4: Run;** expected PASS.
- [ ] **Step 5: Commit** `feat(dory2): Metal DeltaProduct kernels`.

### Task 7: Metal engine forward

**Files:**
- Modify: `crates/model/src/dory2_gpu.rs`, `crates/model/src/dory2.metal`
- Test: `crates/model/tests/dory2_gpu.rs`

**Interfaces:**
- Consumes: Tasks 3–6 and the decisions recorded in `dory2_shared_kernels.rs`.
- Produces:
  ```rust
  pub struct Dory2Opts { pub ctx: usize, pub loops: usize, pub max_loops: usize,
                         pub kv_mode: Dory2KvMode, pub chunk: usize }
  impl Dory2Opts {
      /// Loop settings from `Dory2LoopSettings::from_lookup`, plus ctx and the default chunk.
      pub fn from_lookup(ctx: usize, file_max_loops: usize,
                         lookup: &dyn Fn(&str) -> Option<String>) -> anyhow::Result<Self>;
  }
  pub struct Dory2Gpu { /* … */ }
  impl Dory2Gpu {
      pub fn new(gpu: &Gpu, g: &gguf::Gguf, qsc: &sidecar::Sidecar, opts: Dory2Opts) -> Result<Self>;
      pub fn loops(&self) -> usize;
      pub fn default_loops(&self) -> usize;
      pub fn max_loops(&self) -> usize;
      /// Switch loop count. A change resets the lane (and its anchors); same value is a no-op.
      pub fn set_loops(&mut self, gpu: &Gpu, loops: usize) -> Result<()>;
      pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()>;
      pub fn n_tokens(&self) -> usize;
      pub fn prefill(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<Vec<f32>>;     // logits of last token
      pub fn prefill_partitioned(&mut self, gpu: &Gpu, ids: &[u32], bounds: &[usize]) -> Result<Vec<f32>>;
      pub fn step(&mut self, gpu: &Gpu, tok: u32) -> Result<Vec<f32>>;
  }
  /// Cross-platform (not behind cfg(target_os)): used by `info` and the catalog.
  pub fn dory2_memory_bytes(cfg: &Dory2Config, ctx: usize, max_loops: usize) -> u64;   // in dory2.rs
  /// Cross-platform, in dory2.rs: reads LUNATIC_DORY_LOOPS / _MAX_LOOPS / _KV_MODE through
  /// `lookup` and validates ranges; the engine and `info` both call it.
  pub struct Dory2LoopSettings { pub loops: usize, pub max_loops: usize, pub kv_mode: Dory2KvMode }
  impl Dory2LoopSettings {
      pub fn from_lookup(file_max_loops: usize, lookup: &dyn Fn(&str) -> Option<String>) -> anyhow::Result<Self>;
  }
  ```
  New private ops in `dory2.metal`: f32 RMSNorm; layer conditioning (scale/shift, adapter, output gate, from uploaded `Dory2CondTables`); loop seam (entry norm and conditioning, input mixing, state update, exit gate); `relu²` on f32 with output clamped to 65,504. `Dory2KvMode::LastLoop` returns `Err("last_loop cache mode is not supported yet")`. Lane buffers are sized for `max_loops` at `ctx`.

- [ ] **Step 1: Write failing tests** on the toy model, for K in 1..=4: `gpu_matches_cpu_decode` (20 single `step` calls; each step's logits vs CPU, max abs diff ≤ 1e-3, same argmax); `gpu_matches_cpu_prefill` (20 tokens in one batch, compared with a `Dory2Cpu` opened with `half_operands_in_batches` matching the prefill multiply chosen in Tasks 4–5; ≤ 3e-2, because a 1e-6 change to one norm weight moves the half-mode reference itself by up to 1.05e-2 on the toy; same argmax); `gpu_matches_cpu_chunked` (`chunk = 4`, then 6 steps); `set_loops_resets` (`prefill` at K=2, `set_loops(3)`, `n_tokens() == 0`, result equals a fresh engine's at K=3); `set_loops_same_is_noop` (`n_tokens()` unchanged); `max_loops_enforced` (`set_loops(0)`, `set_loops(5)`, and `max_loops = 2` then `set_loops(3)` all error); `last_loop_rejected`; `loop_settings_from_lookup` in `dory2.rs`, which runs on every platform (defaults 2 / 4 / per_loop; `LUNATIC_DORY_LOOPS=3`; errors for `0`, `5`, loops above max, and `last_loop`), and `opts_from_lookup` for what `Dory2Opts` adds (ctx, chunk).
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement** weight upload through the sidecar, cond-table upload, lane buffers, and the forward in the spec's order using `schedule(loops)`. Prefill batches the multiplies over the chunk; DeltaProduct runs token-serial inside OP 3; decode uses the matrix-vector op.
- [ ] **Step 4: Run;** expected PASS.
- [ ] **Step 5: Commit** `feat(dory2): Metal engine forward at 1-4 loops`.

### Task 8: Anchors, prefix reuse, generation, batch evaluation

**Files:**
- Modify: `crates/model/src/dory2_gpu.rs`
- Test: `crates/model/tests/dory2_gpu.rs`, `crates/model/tests/all_engines_batch_parity.rs`

**Interfaces:**
- Consumes: Task 7; `model::sample::SampleCfg`; `prefix_cache::{PromptHints, PrefixReport}` and `PromptHints::plan_prefill_anchors` (see its use in `crates/model/src/qwen35_metal.rs` `prefill_suffix_and_cache`).
- Produces (the last four signatures match `NemotronHGpu`'s):
  ```rust
  impl Dory2Gpu {
      pub fn set_prompt_hints(&mut self, hints: PromptHints);
      pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32], allow_exact: bool) -> Result<usize>;
      pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)>;
      pub fn eval_logits_batch(&mut self, gpu: &Gpu, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)>;
      pub fn generate_stream(&mut self, gpu: &Gpu, ids: &[u32], max_new: usize,
                             sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<(usize, usize)>;
      pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize;
      pub fn last_prefix_report(&self) -> PrefixReport;
      pub fn num_slots(&self) -> usize;          // 1
  }
  ```
  An anchor is `(token position, the token history up to it, a snapshot of every DeltaProduct visit's state and conv tail)`. Prefill cuts its chunks at the hint targets (`base_end`, each breakpoint, `pre_gen_end`) and takes an anchor at each; `prime_prefix` takes one at its end. Ring of 8; the `base_end` anchor is pinned, others evicted oldest first. Restore copies the snapshot back and truncates every KV cache and the token history. `eval_logits` and `generate_stream` reuse an anchor only when its length is strictly less than `ids.len()`; `prime_prefix` and `eval_logits_batch` allow an exact match (`AGENTS.md` section 5, invariant 4). Generation stops on ids 2 and 11.

- [ ] **Step 1: Write failing tests** on the toy model:
  - `anchor_restore_equals_cold`: hints with a breakpoint at 20; prefill 30 tokens; `eval_logits` on the first 20 plus 5 different tokens; reused == 20; logits equal a fresh engine's that prefilled with the same partition (`[0, 20]`), max abs diff ≤ 1e-5, and equal an unpartitioned fresh run within 1e-3.
  - `no_anchor_means_cold`: a prompt sharing 10 tokens with history but no anchor there; reused == 0.
  - `base_anchor_is_pinned`: after 10 further prompts with distinct breakpoints, a prompt sharing only the `base_end` prefix still reuses it.
  - `loop_change_is_cold` (Review Focus 2): prefill at K=4, `set_loops(2)`, `eval_logits` same ids; reused == 0; equals fresh K=2.
  - `overflow_recovers`: `ids.len() > ctx` errors, and a following in-range `eval_logits` equals fresh.
  - `stops_on_eos`: a toy file with `logit_bias` on id 11; `generate_stream` returns after emitting it. Same for id 2.
  - `empty_suffix_rejected`: `Err` containing `empty suffix in eval_logits_batch`.
- [ ] **Step 2: Run;** expected FAIL.
- [ ] **Step 3: Implement.** `eval_logits_batch` is the sequential fallback: prime the prefix once, then for each suffix restore the prefix anchor and prefill the suffix.
- [ ] **Step 4: Add the engine to `all_engines_batch_parity.rs`** on the toy GGUF, covering the five verification invariants in `AGENTS.md` section 5.
- [ ] **Step 5: Run** `cargo test --release --locked --features metal -p model dory2` and the batch-parity test; expected PASS.
- [ ] **Step 6: Commit** `feat(dory2): anchors, prefix reuse, generation and batch evaluation`.

### Task 9: Real-model parity on Metal

**Files:**
- Modify: `crates/model/tests/dory2_real.rs`

- [ ] **Step 1: Write ignored test** `dory2_metal_matches_llama`: for all 12 cases, `set_loops(case.loops)`, `prefill_partitioned(prompt_tokens, batch_boundaries)`, then teacher-force `generated`. Acceptance, with the constants from `dory2_cpu_matches_llama`:
  - every case: the top token equals the fixture's at every step, except where the fixture's top two differ by less than `NEAR_TIE`;
  - `raw` cases (prompt of 5 tokens, which the reference processes in exact f32): chosen-token log-probability within `LOGPROB_TOL` of the fixture;
  - `chat_thinking` and `chat_long` cases: chosen-token log-probability within `LOGPROB_TOL` of `Dory2Cpu` opened with `half_operands_in_batches: true` and fed the same partition. The reference rounds activations to bfloat16 in batched multiplies on both its Metal and CPU backends, so its log-probabilities for prompts over 8 tokens sit 0.006–0.019 from exact arithmetic (measured in Task 5) and cannot serve as a tight bound.
  Print per case the exact-match count, near-tie count and worst log-probability error against both the fixture and the CPU reference.
- [ ] **Step 2: Run** with the GPU otherwise idle, `--test-threads=1`. Expected PASS on all 12.
- [ ] **Step 3: If the tolerance is exceeded,** bisect by layer: dump per-layer hidden states from `Dory2Cpu` and the Metal engine for the failing prompt and fix the first layer whose difference exceeds 1e-2. If the cause is the shared prefill multiply's 16-bit operands, add the private f32 batched multiply and switch prefill to it. Widen a constant only when the difference is shown to be accumulation-order rounding, and say so beside it.
- [ ] **Step 4: Commit** `test(dory2): Metal engine parity with llama.cpp at 1-4 loops`.

### Task 10: Chat dialect

**Files:**
- Create: `crates/serve/src/dory2_chat.rs`
- Modify: `crates/serve/src/lib.rs` (`ModelDialect::Dory2`; `model_dialect` and `render_for_model_effort`, each testing the architecture before `tok.is_tekken()`; `split_prompt_with_images_tokens`), `crates/serve/src/http.rs` (`SrvCtx::new` `supports_tools`; `reasoning_effort_levels_for`; a new early branch in `prepare_prompt` beside the Qwen 3.x tools branch; `enqueue_prepared` `split_reasoning`; `drive_openai_chat_stream_inner`: `is_mistral` false for Dory and one parser choice for the closed-block and end-of-stream sites), `crates/serve/src/decisions.rs` (`format_shared_prefix`, `format_assistant_anchor`)
- Test: unit tests in `dory2_chat.rs`; `crates/serve/tests/dory2_chat_template.rs`

**Interfaces:**
- Consumes: `dory2_chat_template.json`; `Tokenizer::is_dory2`, `qwen_tool_call_ids`, `tokenize_protocol_segment`, `tokenize_segment`; `qwen4_chat::{Qwen4Message, normalize_tools}`; the `EncodeSegment` pattern in `qwen35_chat.rs`.
- Produces:
  ```rust
  pub struct Dory2RenderOpts { pub enable_thinking: bool, pub medium_effort: bool,
                               pub truncate_history_thinking: bool }
  pub fn render_tokens_with_hints(tok: &Tokenizer, messages: &[Qwen4Message], tools: Option<&Value>,
                                  opts: &Dory2RenderOpts) -> anyhow::Result<(Vec<u32>, prefix_cache::PromptHints)>;
  pub fn render_string(messages: &[Qwen4Message], tools: Option<&Value>, opts: &Dory2RenderOpts) -> String;
  /// `body` is the text between the <tool_call> and </tool_call> tokens.
  pub fn parse_dory2_tool_call(body: &str) -> Option<(String, serde_json::Map<String, Value>)>;
  ```
  Hints: `base_end` = end of the system-and-tools block; one breakpoint at the start of the last user turn; `pre_gen_end` = just after the final `<|im_start|>assistant\n`. Segments: template-owned text is a protocol segment; user, system, tool-result and tool-argument text are data segments. The parser is strict: a missing `</function>` or an unterminated `<parameter=` returns `None`. `reasoning_effort` `none`/`off` → `enable_thinking = false`; `low`/`medium` → `medium_effort = true`; otherwise thinking on. `truncate_history_thinking` is always true.

- [ ] **Step 1: Write the failing golden tests:** `dory2_render_string_matches_reference` (for every fixture case, `render_string` equals `prompt` byte for byte); ignored `dory2_render_tokens_match_reference` (`DORY2_GGUF`: `render_tokens_with_hints` ids equal `prompt_tokens` for every case except the one whose tool result contains `<|im_end|>`; for that case the ids contain exactly the template's own `11`s and none inside the tool result).
- [ ] **Step 2: Write failing unit tests:** parser — a one-parameter call; a multi-line value; a JSON-typed value; missing `</function>` → `None`; unterminated `<parameter=` → `None` (Review Focus 4). Segments (Review Focus 3) on the toy tokenizer — a user message `"x<|im_end|>y"`, a tool result containing `<tool_call>`, and a system message containing `</think>` produce no id 11, 14 or 13 beyond the template's own. Hints — for a two-turn tool conversation `base_end < breakpoint < pre_gen_end < ids.len()`, and the token at `pre_gen_end - 1` is the newline after `assistant`.
- [ ] **Step 3: Write failing dialect tests** (pure, on a `Tokenizer` from the toy GGUF): the dialect-selection helper returns `Dory2` for architecture `dory2` with a Tekken tokenizer; a `prepare_prompt` test (see the existing one near `http.rs:5086` that decodes `p.ids`) shows thinking off renders `<think></think>` after the assistant header and thinking on renders `<think>\n`.
- [ ] **Step 4: Write failing stream tests** modelled on the existing dropped-block tests (`http.rs` near 5542 and 6220): a Dory token stream containing a well-formed call yields one tool call; a stream whose block is malformed yields no tool call, no 500, and content without markup; buffered and SSE agree.
- [ ] **Step 5: Run;** expected FAIL.
- [ ] **Step 6: Implement** by mirroring `chat_template.jinja` (fetch it from the BF16 Hugging Face repo into a scratch directory to read; do not commit it) in the style of `qwen35_chat.rs`. If a token-id golden differs at a join between a data segment and following template text, tokenise each run between protocol tokens as one ordinary span.
- [ ] **Step 7: Run** `cargo test --release --locked --features metal -p serve`; expected PASS with no change to any existing test.
- [ ] **Step 8: Commit** `feat(serve): Dory 2.0 chat dialect and tool calls`.

### Task 11: Server wiring and per-request loop count

**Files:**
- Modify: `crates/serve/src/lib.rs` — `ModelGraph::Dory2(Box<model::dory2_gpu::Dory2Gpu>)` under `#[cfg(target_os = "macos")]`; `open_impl` architecture branch (reads options with `Dory2Opts::from_lookup(ctx, cfg.max_loops, &|k| std::env::var(k).ok())`; second stop id); arms in `backend_summary`, `has_draft`, `trained_ctx_len`, `eval_logits_mm`, `chat_tokens_mm`, `prime_prefix`, `prime_prefix_ephemeral`, `eval_logits`, `eval_logits_batch`, `set_prompt_hints`, `last_prefix_report`, `reusable_prefix_len`, `chat_tokens_inner`; `QueuedGenReq.num_loops`; `drain_generation_queue`
- Modify: `crates/serve/src/http.rs` — `request_num_loops`; `enqueue_prepared`; `completions`, `chat_completions`, `responses_openai`, `messages`; `/v1/models` advertisement
- Modify: `crates/serve/src/decisions.rs` — `evaluate_decisions`
- Modify: `crates/cli/src/proxy/registry.rs` — a `"dory2"` arm beside the other architectures
- Test: unit tests in `http.rs`; `crates/serve/tests/dory2_serve.rs` (one test in its own binary)

**Interfaces:**
- Consumes: Tasks 7, 8, 10.
- Produces:
  ```rust
  impl Engine {
      pub fn loop_limits(&self) -> Option<(u8, u8)>;                     // (default, max); None unless Dory
      pub fn set_request_loops(&mut self, n: Option<u8>) -> Result<()>;  // None = server default; no-op unless Dory
  }
  pub struct QueuedGenReq { /* … */ pub num_loops: Option<u8> }
  fn request_num_loops(limits: Option<(u8, u8)>, v: &Value) -> Result<Option<u8>, (StatusCode, String)>;
  ```
  `request_num_loops` returns `Ok(None)` when `limits` is `None` or the field is absent; reads top-level `num_loops`, else `vllm_xargs.num_loops`; otherwise requires a JSON integer in `1..=max` and the error message names `1` and the maximum. Handlers call it on the original request body and pass the result to `enqueue_prepared`. `drain_generation_queue` calls `set_request_loops(item.num_loops)` before `reusable_prefix_len` is read; `evaluate_decisions` calls `set_request_loops(None)` where it resets prompt hints. The `set_prompt_hints`, `last_prefix_report` and `reusable_prefix_len` arms forward to the engine (as the Flint arms do), not the ignore-and-default behaviour of the Nemotron-H arms. `prime_prefix*` must have an explicit Dory arm: their fallthrough returns `Ok(0)` silently.

- [ ] **Step 1: Write failing pure tests** of `request_num_loops` (Review Focus 1): absent → `None`; `num_loops: 3` → `Some(3)`; `vllm_xargs.num_loops: 1` → `Some(1)`; `0`, `5`, `"2"`, `2.5` → 400 with `1` and `4` in the message; limits `(2, 2)` with `3` → 400; limits `None` with `num_loops: 3` → `Ok(None)`.
- [ ] **Step 2: Write the failing in-process server test** `dory2_live_http` modelled on `crates/serve/tests/pure.rs` `issue27_live_http_qwen4_messages_and_tcp_disconnect_cancels_generation` (build toy GGUF with a `logit_bias`, build its sidecar, `Engine::open`, `serve::http::serve_with_opts`, end with `abort()`; skip without a GPU). One server, these requests in order, asserting on the response and on the engine's `loops()` read through the shared engine handle: chat with `reasoning_effort: "none"` → 200, non-empty content; `num_loops: 4` → 200, `loops() == 4`; a request without `num_loops` → 200, `loops() == 2` (Review Focus 2); `num_loops: 9` → 400; `/v1/decisions` with two questions → 200, `loops() == 2`; `/v1/messages` and `/v1/responses` each with `num_loops: 1` → 200, `loops() == 1`.
- [ ] **Step 3: Run;** expected FAIL.
- [ ] **Step 4: Implement.** Default sampling: if the server has a per-dialect default, use temperature 1.0 and top-p 0.95 for Dory; if it has none, leave request handling unchanged.
- [ ] **Step 5: Run** `cargo test --release --locked --features metal -p serve` and `cargo check --workspace --tests --locked --features metal`; expected PASS and clean.
- [ ] **Step 6: Commit** `feat(serve): serve Dory 2.0 with per-request loop count`.

### Task 12: Catalog, probe, info, docs, live check

**Files:**
- Modify: `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/main.rs` (`info`), `AGENTS.md`, `README.md`
- Create: `recipes/dory2-4b/dory2-4b-apple-silicon.md`

**Interfaces:**
- Consumes: `dory2_memory_bytes`, `Dory2Config`.

- [ ] **Step 1: Write failing tests** (package `lunatic-local`): `catalog` lists a model with arch `dory2`, quantisation `BF16`, an Apple Silicon Metal target; `probe` on a simulated 64 GB Apple Silicon machine marks it runnable and on an 8 GB one does not; `info` on the toy GGUF prints loops, max loops, cache mode and a memory figure equal to `dory2_memory_bytes`.
- [ ] **Step 2: Implement** the `ModelSpec` (use the Nemotron-3-Nano-4B entry as the template), the probe fit, and the `info` arm. The entry's notes say: "Tested on Apple M4 Max, macOS 26."
- [ ] **Step 3: Run** `cargo test --release --locked --features metal -p lunatic-local`; expected PASS.
- [ ] **Step 4: Live check on the real model,** GPU otherwise idle. `cargo build --release --locked --features metal`, then `./target/release/lunatic-local serve ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --port 18100`. With `curl`: a chat request (thinking on) returns reasoning and an answer; the same with `enable_thinking: false` returns no reasoning; a request with one tool defined and a prompt that needs it returns a `tool_calls` entry with valid JSON arguments, and sending the tool result back returns a final answer; a second turn of the same conversation reports reused prefix tokens in its usage; `num_loops: 1` and `num_loops: 4` both succeed; `num_loops: 9` returns 400. Stop the server. Keep the transcripts for the PR text; do not commit them.
- [ ] **Step 5: Measure,** only when the machine is idle: prefill and decode tokens per second at K = 1, 2, 3, 4 for the 880-token prompt and 128 generated tokens, three runs each, alternating with `llama-server` on the same prompts. Put the table in the recipe, labelled measured, with the commit hash and date.
- [ ] **Step 6: Write the docs:** `AGENTS.md` section (what it is, environment variables, `num_loops`, memory at default and full context), README model list line, and the recipe (download, serve command, loop-count guidance from the model card, recommended sampling, licence OpenMDW-1.1, known limits: Metal only, one slot, `per_loop` only, malformed tool calls are dropped).
- [ ] **Step 7: Run the full gate:** `cargo test --workspace --locked --features metal -- --skip sampled_m2_matches_screened_and_standalone_q6kp` and `cargo check --release --locked --features metal --bins`. Read the output; expected no failures beyond the Task 0 baseline list.
- [ ] **Step 8: Commit** `feat(cli): catalog, probe and docs for Dory 2.0 4B`.

After Task 12: one whole-branch review, one fix round, then `git fetch origin && git rebase origin/main`, re-run Step 7, and stop. Opening the pull request waits for Nat. The Linux CI job (features `vulkan,cuda`) cannot be compiled on this Mac; a first push to the fork's own PR shows whether the `cfg` gating holds.
