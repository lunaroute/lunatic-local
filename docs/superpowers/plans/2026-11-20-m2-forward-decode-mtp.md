# M2 — Forward Pass, Decode, and MTP: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A decode loop that emits the same tokens as llama.cpp at temperature 0 (logit-level parity where measurable), at or above 6.11 tok/s plain, then MTP speculative decoding toward ≥10 tok/s (llama.cpp: 9.56).

**Architecture added:** `crates/model` — config, block graph, CPU forward reference, then GPU orchestration over the existing `kernels`/`vk` stack. The GGUF/sidecar/kernels crates are done and frozen as the weight path.

**Spec:** `docs/superpowers/specs/2026-11-19-local-qwen-server-design.md` (M2, M2.5, M5 sections)

**Reference implementation:** `llama.cpp/src/models/qwen35.cpp` (block graphs, MTP graph),
`llama.cpp/src/models/delta-net-base.cpp` (deltarule + snapshot cache),
`llama.cpp/ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_gated_delta_net_one_chunk` (exact math).

## Model facts (measured from the GGUF)

- arch `qwen35`: 65 blocks. Recurrent (GDN) where `(i+1) % 4 != 0` → blocks 3,7,…,63 are
  full attention (16) + block 64 = MTP (attention-only, `nextn.*`).
- hidden 5120, vocab 248320, n_ff 17408, eps 1e-6 (from `qwen35.attention.layer_norm_rms_epsilon`).
- Full attention: 24 heads / 4 KV heads, head dim 256, rope 64 dims (`rope.dimension_count`),
  `rope_sections` 4 entries, QK-norm per head, Q-gate (qkv outputs 2×256 per head: q|gate interleaved), sigmoid gate on attention output.
- GDN: inner 6144, state 128, k-heads 16, v-heads 48 (= dt_rank), conv kernel 4 over 10240 ch
  (q 2048 | k 2048 | v 6144), beta=sigmoid(ssm_beta·x), a=softplus(ssm_alpha·x + dt)·ssm_a,
  L2-group-norm on q/k, gated RMSNorm on output (z = silu(attn_gate·x)), ssm_out 6144→5120.
- Deltarule per (v-head, token): `S ← exp(g)·S; δ = β·(v − Sᵀk); S ← S + k⊗δ; o = (Sᵀq)/√Sᵥ`.
  State stored **transposed**: `s_out[j·S+i] = S[i][j]`. Per-block state 48×128×128 f32 = 3 MiB;
  all 48 GDN blocks = 144 MiB per slot (matches the design doc's 151 MiB/step/slot).
- MTP (blk.64): `eh_proj` [2·5120→5120] over `‖RMS(e, enorm), RMS(h, hnorm)` where h = trunk's
  final hidden state (`t_h_nextn`) and e = emb(draft token); then a standard attention block
  (own KV) with Q-gate, FFN, norm (shared_head_norm = output_norm), LM head (shared with `output.weight`).
  Its own `t_h_nextn` chains drafts: draft n+1 uses MTP h from draft n.

## Global Constraints

- Weights never change values; all reads via the existing sidecar + `kernels` GEMV.
- The CPU reference in `crates/model` is the parity oracle for every GPU kernel; llama.cpp is
  the end-to-end oracle (greedy tokens at temp 0; logprobs within 5e-2).
- Tests run without the 27B model; hardware tests are `#[ignore]`d.
- Every GPU kernel gets a CPU-ref parity test with recorded tolerance before use in the graph.
- Benchmarks compare warm GPU only (clock ramp: cold ≈ 42 GB/s, warm ≈ 100 GB/s).

## Oracle setup (once, before Task 4)

- `llama-server` on the model with `--spec-draft-n-max 0`, temperature 0, fixed prompts;
  `/tokenize` for token ids; `/v1/completions` with `logprobs` for top-token probabilities.
- Record fixtures under `crates/model/tests/fixtures/` (JSON) so tests are reproducible
  without the server running: prompt tokens, generated token ids, per-position logprobs.

---

### Task 1: `crates/model` — config and block inventory

**Files:**
- Create: `crates/model/Cargo.toml`, `crates/model/src/lib.rs`, `crates/model/src/config.rs`, `crates/model/src/blocks.rs`
- Test: `crates/model/tests/config.rs`

**Steps:**
- [ ] `Config::from_gguf(&Meta)` with all hparams above; unknown arch → error naming it.
- [x] `BlockKind` enum { Gdn, Attn, Mtp }; `blocks()` → Vec<BlockKind> by `(i+1)%4` and `nextn` naming.
- [x] `TensorMap`: every expected tensor name per block kind with dims; validate against the GGUF:
  866 tensors all accounted for, no orphans, no missing; error lists up to 5 offenders.
- [x] Test (no model needed): a small synthetic GGUF with 3 blocks (2 GDN + 1 attn) + nextn.
- [x] Test `#[ignore]` on the real model: 48 GDN, 16 attn, 1 MTP; all 866 mapped.

### Task 2: CPU forward — GDN block

**Files:**
- Create: `crates/model/src/cpu.rs` (dequant helpers + block math)
- Test: `crates/model/tests/gdn_block.rs`

**Steps:**
- [x] `dequant_full(canonical, tensor_bytes) -> Vec<f32>` (reuse `quant::dequant_row`).
- [x] GDN forward per ggml: qkv/z projections (f32 matvec), beta/alpha/gate chain, conv state
  shift + conv1d + silu, L2-group-norm (eps, grouped over head_k_dim), deltarule exactly as
  `ggml_compute_forward_gated_delta_net_one_chunk` (scalar g path), gated RMSNorm, ssm_out.
- [x] Unit tests with hand-checkable sizes: deltarule on a 2×2 state with known decay,
  beta, k, v verified by hand; conv1d on a known impulse; gate chain values.
- [x] Property test: state update with beta=0 leaves state·exp(g) and o = Sᵀq/√Sᵥ.

### Task 3: CPU forward — attention block + FFN + head

**Files:**
- Extend: `crates/model/src/cpu.rs`
- Test: `crates/model/tests/attn_block.rs`

**Steps:**
- [ ] Fused-qkv split with the q|gate interleave (2×256 per head), Q/K RMSNorm per head,
  partial RoPE with `rope_sections` (match ggml's section handling; assert 64 rope dims of 256),
  KV append, causal SDPA with GQA (24 Q / 4 KV), sigmoid gate, wo.
- [ ] FFN: silu(gate)·up → down.
- [ ] RMSNorm, output head, embedding lookup.
- [ ] Unit tests: RoPE hand-check (cos/sin on even/odd pairs), GQA mapping head→kv_head,
  causal masking, norm values.

### Task 4: CPU full decode + llama.cpp parity fixtures

**Files:**
- Create: `crates/model/src/forward.rs` (decode step driver), `crates/model/tests/fixtures/` (recorded)
- Test: `crates/model/tests/llama_parity.rs` (`#[ignore]`, needs model)

**Steps:**
- [ ] `CpuModel::new(gguf)` (dequant all weights once — ~26 GB f32 at full precision; use f16
  storage if RAM-constrained) + `step(token, pos) -> logits`.
- [ ] Fixtures: record llama-server output for 3 prompts (short, 2k, 8k) × 64 greedy tokens
  + top-5 logprobs at each position. Store as JSON.
- [ ] Test: same prompts → **identical greedy token ids** (logprobs within 5e-2).
  Near-ties: report the divergence position, fail only if ids diverge.
- [ ] This is the accuracy gate for everything downstream. Do not start GPU work until green.

### Task 5: GPU elementwise + norm kernels

**Files:**
- Create: `crates/vk/shaders/elementwise.comp` (dispatched by op id), `crates/kernels/src/elementwise.rs`
- Test: `crates/kernels/tests/elementwise.rs` (CPU parity per op)

**Steps:**
- [ ] Ops: rms_norm, silu, sigmoid, softplus, mul, add, l2_group_norm, rope (partial, sections),
  gqa_softmax (online-softmax over KV for decode), concat_eh.
- [ ] One shader, push-constant op id, spec-free; buffers in/out.
- [ ] Parity vs `cpu.rs` per op at tol 2e-3 (f32 elementwise exact where possible).

### Task 6: GPU deltarule kernel

**Files:**
- Create: `crates/vk/shaders/deltarule.comp`, `crates/kernels/src/deltarule.rs`
- Test: `crates/kernels/tests/deltarule.rs` (parity vs `cpu.rs` GDN state math; `#[ignore]` needs GPU)

**Steps:**
- [ ] Persistent state buffer: 48 blocks × 3 MiB, plus conv state 48 × (3×10240×4 B).
- [ ] Kernel: one workgroup per v-head per block dispatch (48×48 = 2304 workgroups), S_v=128
  lanes; the transposed layout keeps column access contiguous (port exactly).
- [ ] K=1 now; snapshot slots land with MTP (Task 12) — reserve the buffer layout for it.
- [ ] Parity: 100 random tokens through CPU vs GPU state + output, tol 1e-4 relative.

### Task 7: GPU conv1d + attention decode kernels

**Files:**
- Create: `crates/vk/shaders/conv1d.comp`, `crates/vk/shaders/attn_decode.comp`, wiring in `kernels`
- Test: `crates/kernels/tests/conv_attn.rs`

**Steps:**
- [ ] conv state shift (10240 ch, 3-deep ring) + conv1d(4) + silu.
- [ ] KV cache: 17 attn blocks × ctx 8192 × 4 KV-heads × 256 × 2 (K,V) × f16 = 544 MiB bound.
- [ ] attn decode: per (Q-head) dot K over seq, online softmax, ·V, then gate·wo via GEMV.
- [ ] Parity vs `cpu.rs` at tol 1e-3 relative per block output.

### Task 8: GPU decode graph + first tok/s

**Files:**
- Create: `crates/model/src/gpu.rs` (Resident set for all 200 matvecs + elementwise chain), `crates/cli/src/main.rs` (`qwen decode` subcommand)
- Test: `crates/model/tests/gpu_decode.rs` (`#[ignore]`)

**Steps:**
- [ ] Upload all tensors (chunked, reuse bench machinery), prebuild every pipeline once.
- [ ] Per token: ONE `run_many` submission chaining GEMV → elementwise → deltarule → attn →
  … → logits; read logits; assert greedy token equals CPU ref for 8 tokens; then measure.
- [ ] Measure tok/s at 8k ctx (KV filled with junk for the timing run only).
- [ ] Gate: ≥ 5.5 tok/s end-to-end (matvec floor 6.11 minus state/attention tax), else profile
  before proceeding.

### Task 9: Sampling + `qwen decode` CLI parity run

**Files:**
- Create: `crates/model/src/sample.rs`, extend `qwen decode`
- Test: parity fixtures from Task 4 replayed on GPU (`#[ignore]`)

**Steps:**
- [ ] Greedy, temperature, top-k, top-p (CPU over 248320 logits — measure; GPU argmax only if
  it shows up in the profile).
- [ ] CLI: `qwen decode <model> --prompt-tokens ids.json --max 64 --temp 0` prints tokens + tok/s.
- [ ] Test: 3 fixtures × 64 tokens, identical ids.

### Task 10: M2.5 — batched prefill (verify-class GEMM)

**Files:**
- Create: `crates/vk/shaders/gemm_f16.comp` (dequant→f16 staged weights, batch B≤8), `kernels` wiring
- Test: `crates/kernels/tests/gemm.rs`

**Steps:**
- [ ] MVP: batch 1–8 (verify batches are ≤4 drafts + 1); dequant block to f16 in LDS, mad-per-column.
  Full prefill speed (≥150 t/s @8k) is a later plan; this task needs correctness + ≥ matvec-rate at B=1.
- [ ] Parity vs `gemv_ref_f32` per element at B=1; vs itself at B=8.
- [ ] MTP verify uses this: trunk over (n_accepted_drafts) tokens in one weight sweep.

### Task 11: MTP — draft graph + state rollback

**Files:**
- Create: `crates/model/src/mtp.rs`, `crates/vk/shaders/state_snap.comp` (or a copy op via `vk`)
- Extend: `crates/model/src/gpu.rs`
- Test: `crates/model/tests/mtp.rs` (`#[ignore]`)

**Steps:**
- [ ] MTP layer GPU graph (Task 5/7 kernels cover its ops; eh_proj GEMV; shared head).
- [ ] Draft chain: h from trunk (or previous MTP h), emb(draft), up to n=3 drafts; own KV at
  draft positions — positions must match what verification will assign.
- [ ] Verify: trunk batch (Task 10) over the drafts; accept longest prefix; logits of the
  first rejected position become the corrected token.
- [ ] Rollback: KV truncation (head counters only); SSM snapshot/restore: 144 MiB per slot,
  K = n_drafts slots, GPU-side copy at ~100 GB/s (~1.5 ms/step — measure the real cost).
- [ ] Correctness gate: same greedy tokens as plain decode over 3 fixtures (speculative
  decoding is exact by construction — divergence is a bug).
- [ ] Measure: tok/s with `--spec-draft-n-max 3`, sweep n ∈ {1,2,3}, accept-rate printed.
  Gate: ≥ 8 tok/s before tuning; target ≥ 10 (llama.cpp: 9.56).

### Task 12: close the loop — docs, ledger, benchmarks

- [ ] README decode + MTP sections with measured numbers.
- [ ] Ledger: every ruling, every measured variant.
- [ ] Leave the workspace green: `cargo test --workspace`.
