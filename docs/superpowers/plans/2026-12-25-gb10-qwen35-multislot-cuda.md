# GB10 `Qwen35Cuda` Multi-Slot Batching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** make `Qwen35Cuda` (Qwen 3.5/3.6/3.8 dense + MoE GGUF and HF cache, `TP = 1`) serve `--slots 2..16` concurrent requests on GB10 through `serve`'s existing CUDA continuous batcher, without touching the single-slot (`--slots 1`) fast path.

**Architecture:** a separate batched arena (own KV, GDN conv/state, `n_slots`) beside the untouched c=1 arena; per-row `row_slot`/`row_pos` pointers and a `kv_slot_stride` in `Q4QsaArgs`/`Q4GdnArgs` let one batched GEMM wave decode `B` independent rows through the existing decode split-K attention and the fused GDN m1 kernels; a slot-aware prefill writes each prompt into its own slot serially.

**Tech Stack:** Rust (`crates/cuda/src/qwen35.rs`, `engine.rs`, `params.rs`, `crates/serve/src/lib.rs`) and CUDA C++ (`crates/cuda/cu/qwen4_ops.cu`), no external libraries.

**Spec:** `docs/superpowers/specs/2026-12-25-gb10-qwen35-multislot-cuda-design.md` (rev 2; P0 measurements included in §6)

## Global Constraints

- `0` `ptxas` stack spills for `crates/cuda/cu/qwen4_ops.cu` on `-arch=sm_121a`:
  `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/qwen4_ops.cu`
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` passes.
- Struct layout: every field appended to `Q4GdnArgs` (152 → 176 B) and `Q4QsaArgs` (216 → 240 B) in `crates/cuda/src/params.rs` must match `crates/cuda/cu/qwen4_ops.cu` `static_assert`s.
- `--slots 1` (default) behaves byte-identically: `n_batch_slots == 0` allocates no batched buffers and every existing call passes `row_slot = row_pos = 0`, `kv_slot_stride = 0`.
- Batched waves never touch c=1 state: `d_kv_cache`, `d_conv_state`, `d_gdn_state`, `tok_hist`, `live_slot`, `gpu_kv_tokens`, `prefix_slots`, `dflash`, MTP KV.
- `MAX_BATCH_ROWS = 64`; batched attention `split_k` is clamped to `Q35_SPLIT_K` (16) when `m > 4`.
- No new dependencies. `LUNATIC_SLOTS` is the slot-count env var (same as Inkling/Glimmer/`cli --slots`); ignored for `TP = 2`.
- The batched-wave head never writes through `Q35DFlashState` buffers (`d_logits`/`d_am_*`/`d_argmax` there are `max_b` rows).

## Review Focus

1. A lone greedy request arriving **after** a batched wave on a `--slots 8` server must still get the c=1 prefix-anchor hit and keep its draft (DFlash/MTP) — the batched arena must not have clobbered them.
2. `LUNATIC_SLOTS > 1` on a `TP = 2` pair must be ignored (no batched buffers, `num_slots()` stays 1) and must not perturb `open_tp2`.
3. A `Q6_K` / `Q8_0` `lm_head` (`Q6KP`/`Q8P` screening enabled) at `B > 4` and `B > 16`, both greedy and sampled, must not hit the `m <= 4` repacked-matrix assertion and must match the `m = 1` argmax.
4. A batched wave mixing greedy (`None`) and sampled (`Some`) rows, with a stop token or `max_new` retiring one slot mid-wave, then reusing that slot for a new request — no leaked KV/state, no wrong tokens.
5. `--slots N` that does not fit (KV/slot × N) fails at load with a message naming the numbers, not an OOM mid-allocation.

---

### Task 1: Per-row slot/pos ABI and attention kernels

**Files:**
- Modify: `crates/cuda/src/params.rs` (`Q4GdnArgs`, `Q4QsaArgs` + size asserts)
- Modify: `crates/cuda/cu/qwen4_ops.cu` (struct defs, `static_assert`s, 4 kernels)

**Interfaces:**
- Produces on both `Q4GdnArgs` and `Q4QsaArgs`: `pub row_slot: DPtr`, `pub row_pos: DPtr`, `pub kv_slot_stride: i64`.
  `row_slot == 0` / `row_pos == 0` ⇒ use `frame[1]` / `frame[0] + row` (existing behaviour). `kv_slot_stride` is in `u32` elements; `0` ⇒ existing KV layout.
- Kernel rule (`Q4QsaArgs` kernels): `uint32_t sl = a.row_slot ? (uint32_t)__ldg(a.row_slot + row) : a.frame[1]; uint32_t pos = a.row_pos ? (uint32_t)__ldg(a.row_pos + row) : a.frame[0] + (uint32_t)row;` and KV base gets `+ (int64_t)sl * a.kv_slot_stride`.

- [ ] **Step 1: Add the three fields to `Q4GdnArgs` and `Q4QsaArgs` in `crates/cuda/src/params.rs`** (at the end of each struct, after `eps` / `kq_scale`), and change the asserts to `size_of::<Q4GdnArgs>() == 176` and `size_of::<Q4QsaArgs>() == 240`.
- [ ] **Step 2: Mirror the fields in the CUDA structs in `crates/cuda/cu/qwen4_ops.cu`** (`struct Q4GdnArgs` ~line 59, `struct Q4QsaArgs` ~line 85): `const int32_t* row_slot; const int32_t* row_pos; int64_t kv_slot_stride;` and update `static_assert(sizeof(Q4GdnArgs) == 176, ...)` / `static_assert(sizeof(Q4QsaArgs) == 240, ...)` (~lines 162–163).
- [ ] **Step 3: Edit `q4_qsa_prep` (~line 3506)** so `row = (int)blockIdx.y`, picks `sl`/`pos` as above, and adds `(int64_t)sl * a.kv_slot_stride` to both KV store bases (the `!kv_q8` and `kv_q8` branches).
- [ ] **Step 4: Edit `q4_qsa_decode_gqa_part_v3_impl` (~line 5421) and `q4_qsa_attn_splitk_part` (~line 4129)** so `m = (int)blockIdx.z` picks `sl`/`pos` and adds `(int64_t)sl * a.kv_slot_stride` to `k_base` and `v_base`. The causal bound is already `pos` (`seq_len = pos + 1`); no other change.
- [ ] **Step 5: Edit `q4_qsa_prefill_tc`** (single sequence) to add `(int64_t)a.frame[1] * a.kv_slot_stride` to its KV base.
- [ ] **Step 6: Verify**
  - `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` passes.
  - `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/qwen4_ops.cu 2>&1 | grep -E "spill|Used"` shows `0` spill stores/loads.
  - `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_nvfp4_and_spec gguf_nvfp4_and_f8e4m3_scales_match_cpu_oracle` passes (zero-valued fields preserve behaviour).
- [ ] **Step 7: Commit** `git add -A crates/cuda/src/params.rs crates/cuda/cu/qwen4_ops.cu && git commit -m "cuda(qwen4_ops): per-row row_slot/row_pos/kv_slot_stride for QSA kernels"`

---

### Task 2: Batched arena, `num_slots` / `reset_seq_slot`, slot-aware prefill

**Files:**
- Modify: `crates/cuda/src/qwen35.rs`
- Modify: `crates/cuda/src/engine.rs`
- Create: `crates/cuda/tests/qwen35_multislot.rs`

**Interfaces:**
- Consumes: Task 1's `row_slot`/`row_pos`/`kv_slot_stride`.
- Produces (all `pub` on `Qwen35Cuda`):
  - `const MAX_BATCH_ROWS: usize = 64;` module constant.
  - `fn num_slots(&self) -> usize` — `n_batch_slots.max(1)`.
  - `fn slot_ctx_cap(&self) -> usize` — `self.ctx_cap`.
  - `fn reset_seq_slot(&mut self, slot: usize) -> Result<()>` — zero that batched slot's conv + GDN state (`d_conv_batch` / `d_gdn_batch` at `slot * conv_slot_bytes`, `slot * gdn_slot_bytes`); `ensure!(slot < n_batch_slots)`.
  - `fn prefill_ragged_slots(&mut self, reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)]) -> Result<Vec<u32>>` — per request: run `prefill_batched_slot(slot, ids)` (greedy) or `prefill_batched_slot_logits(slot, ids)` + `sample_logits_rows_gpu(d_logits, 1, cfg, seed, 0)`.
  - `fn step_batched_slots(&mut self, slot_ids: &[usize], toks: &[u32], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>` — bail `"not implemented"` in this task; Task 3 fills it.
  - `enum Q35Arena { C1, Batch }`; `launch_trunk_body_ex(..., arena: Q35Arena)` (new last parameter; all 8 existing call sites pass `Q35Arena::C1`).
    Inside: `let (conv_ptr, gdn_ptr, kv_ptr) = match arena { C1 => (self.d_conv_state.ptr(), self.d_gdn_state.ptr(), self.d_kv_cache.ptr()), Batch => (self.d_conv_batch.as_ref().unwrap().ptr(), self.d_gdn_batch.as_ref().unwrap().ptr(), self.d_kv_batch.as_ref().unwrap().ptr()) };` and `let kv_slot_stride = if arena == Q35Arena::Batch { self.kv_slot_stride_batch } else { 0 };` set on the FullAttn `Q4QsaArgs`.
  - `fn write_frame_slot(&self, pos0: usize, slot: usize, commit_ring: u32) -> Result<()>` — writes 8 words `[pos0, slot, self.n_state_slots, commit_ring, 0, 0, 0, 0]` (1D RoPE; zeroed tail words keep stale M-RoPE state from an earlier multimodal request out of batched rows).
  - `fn parse_batch_slots(tp: bool, raw: Option<&str>) -> usize` — `0` when `tp`; else `raw.parse::<usize>()` clamped to `2..=MAX_BATCH_ROWS`, `0` for `1`/unset/unparsable (caller logs when `raw` was set but ignored because `tp`).
- Fields added to `Qwen35Cuda`: `n_batch_slots: usize` (0 when off), `kv_slot_stride_batch: i64`, `d_conv_batch: Option<DeviceBuffer>`, `d_gdn_batch: Option<DeviceBuffer>`, `d_kv_batch: Option<DeviceBuffer>`.
- `engine.rs`: `CudaEngine::num_slots()` gains `Self::Qwen35Tp1 { runner, .. } => runner.num_slots()`; `reset_seq_slot` gains `Self::Qwen35Tp1 { runner, .. } => runner.reset_seq_slot(slot)` (**must** replace the current `_ => self.reset()` fallthrough for this arm); `prefill_ragged_slots` and `step_batched_slots` gain the `Self::Qwen35Tp1 { runner, .. }` arms.

- [ ] **Step 1: Write the failing test** `crates/cuda/tests/qwen35_multislot.rs`:

```rust
//! Copy `put_u32`/`put_u64`/`put_str`/`put_kv_*`/`gen_f32`/`TensorDef`/`write_gguf` and
//! `build_dense_qwen35_toy` + `EnvGuard` from `crates/cuda/tests/qwen35_nvfp4_and_spec.rs`
//! (lines 13–125, 382–406, 2342–2588); integration tests cannot share private helpers.
mod common;
use anyhow::Result;
use cuda::runtime::{init, Device};

fn gpu_ready(req: bool) -> bool { /* same body as t3_gpu_ready */ }

#[test]
fn prefill_ragged_two_slots_matches_c1_first_token() -> Result<()> {
    if !gpu_ready(true) { return Ok(()); }
    let tmp = tempfile::tempdir()?;
    let path = tmp.path().join("toy.gguf");
    build_dense_qwen35_toy(&path, 512, 0)?; // F32 head, vocab 512
    let g = gguf::Gguf::open(&path)?;
    let sc_path = path.with_extension("qsc");
    sidecar::build(&g, &sc_path, 4096)?;
    let sc = sidecar::Sidecar::open(&sc_path)?;

    let prompt_a: Vec<u32> = (0..17).map(|i| (3 + i * 7) % 512).collect();
    let prompt_b: Vec<u32> = (0..40).map(|i| (11 + i * 5) % 512).collect();

    // c=1 reference first token for each prompt
    let mut refs = Vec::new();
    for p in [&prompt_a, &prompt_b] {
        let _one = EnvGuard::unset("LUNATIC_SLOTS");
        let mut e = Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(&path))?;
        let mut out = Vec::new();
        e.generate_stream(p, 1, None, &mut |t| { out.push(t); true })?;
        refs.push(out[0]);
    }

    let _two = EnvGuard::set("LUNATIC_SLOTS", "2");
    let mut eng = Qwen35Cuda::open_on_device_with_path(Device::get(0)?, &g, &sc, 512, 32, false, Some(&path))?;
    assert_eq!(eng.num_slots(), 2);
    let got = eng.prefill_ragged_slots(&[(0, prompt_a.as_slice(), None), (1, prompt_b.as_slice(), None)])?;
    assert_eq!(got, refs, "slot 0 and slot 1 first tokens must equal the c=1 first tokens");
    Ok(())
}
```

- [ ] **Step 2: Run it** — `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_multislot prefill_ragged_two_slots -- --nocapture`. Expected: FAIL (`num_slots` / `prefill_ragged_slots` do not exist compile-error; that is the starting state).
- [ ] **Step 3: Parse `LUNATIC_SLOTS` in `open_on_device_with_path`** after `let has_mtp = ...`:
  `let n_batch_slots = if tp_ep.is_some() { 0 } else { std::env::var("LUNATIC_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v >= 2).map(|v| v.min(MAX_BATCH_ROWS)).unwrap_or(0) };`
  When `n_batch_slots > 0`: allocate `d_conv_batch` (`conv_slot_bytes * n_batch_slots`), `d_gdn_batch` (`gdn_slot_bytes * n_batch_slots`), `d_kv_batch` (`kv_bytes * n_batch_slots`), zero them, and set `kv_slot_stride_batch = (kv_bytes / 4) as i64`. Log one line: `eprintln!("Qwen35 CUDA: multi-slot arena {n_batch_slots} slot(s), KV stride {kv_slot_stride_batch} u32")`.
- [ ] **Step 4: Add `Q35Arena`, the arena selector inside `launch_trunk_body_ex`, `write_frame_slot`, `prefill_batched_slot`, `prefill_ragged_slots`, `num_slots`, `slot_ctx_cap`, `reset_seq_slot`, and the `step_batched_slots` stub** in `qwen35.rs`; update all `launch_trunk_body_ex` / `launch_trunk_body_inner` / `launch_trunk_body` call sites to pass `Q35Arena::C1`.
  `prefill_batched_slot(slot, ids)`: `self.ctx.bind()?`; loop `off` over `ids` in `self.chunk`-sized pieces; write `d_tokens`, `write_frame_slot(off, slot, 0)`, `launch_trunk_body_ex(m, if is_last { Head::LastArgmax } else { Head::Skip }, false, false, false, false, Q35Arena::Batch)`; on the last chunk read `d_argmax[0]`; no `tok_hist` / `gpu_kv_tokens` / prefix / MTP / DFlash updates.
- [ ] **Step 5: Add the `engine.rs` arms** (num_slots, reset_seq_slot, prefill_ragged_slots, step_batched_slots).
- [ ] **Step 6: Run the test** — Expected: PASS. Then run `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_nvfp4_and_spec gguf_nvfp4_and_f8e4m3` to confirm c=1 is unchanged.
- [ ] **Step 7: Commit** `git add crates/cuda/src/qwen35.rs crates/cuda/src/engine.rs crates/cuda/tests/qwen35_multislot.rs && git commit -m "feat(cuda,qwen35): batched arena, num_slots, slot-aware prefill"`

---

### Task 3: Batched decode — per-row GDN m1, `Head::AllArgmax`, buffers, per-row sampler, chunked screened head

**Files:**
- Modify: `crates/cuda/cu/qwen4_ops.cu` (`q4_gdn_prep_m1`, `q4_gdn_state_norm_gate_m1`)
- Modify: `crates/cuda/src/qwen35.rs` (`MAX_BATCH_ROWS` scratch, `step_batched_slots`, head dispatch, GDN/attention dispatch, `sample_logits_rows_per_row`)
- Test: `crates/cuda/tests/qwen35_multislot.rs`

**Interfaces:**
- `Qwen35Scratch::allocate(...)` sizes (keep `max_rows = eff_chunk` for everything else):
  `d_logits: MAX_BATCH_ROWS * local_vocab * 4`, `d_am_vals`/`d_am_idxs`: `MAX_BATCH_ROWS * 64 * 4`, `d_argmax`: `MAX_BATCH_ROWS * 4`,
  `d_row_sample_temps`: `MAX_BATCH_ROWS * 16`, `d_row_sample_seeds`: `MAX_BATCH_ROWS * 8`, `d_row_sample_out`: `MAX_BATCH_ROWS * 4`,
  `d_part_o`: `max(max_rows.min(4) * Q35_MAX_SPLIT_K, MAX_BATCH_ROWS * Q35_SPLIT_K) * nh * hd * 4`,
  `d_part_ml`: `max(max_rows.min(4) * Q35_MAX_SPLIT_K, MAX_BATCH_ROWS * Q35_SPLIT_K) * nh * 8`.
  Add `d_row_slot: DeviceBuffer` (`MAX_BATCH_ROWS * 4`) and `d_row_pos: DeviceBuffer` (`MAX_BATCH_ROWS * 4`).
- `fn sample_logits_rows_per_row(&self, logits_ptr: u64, samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>`: rows `None` use params `[0.0, 1.0, 0.0, 1.0]` (greedy inside `ink2_sample_rows_f32`); rows `Some((cfg, seed))` use `[cfg.temp, cfg.top_p, cfg.min_p, clamp_gpu_sample_top_k_f32(cfg.top_k)]` and their own seed. `ensure!(samples.len() <= MAX_BATCH_ROWS)`.
- `enum Head { Skip, LastArgmax, VerifyAll, LastLogits, AllLogits, AllArgmax }`; `head_m = match head { VerifyAll | AllLogits | AllArgmax => m, _ => 1 }`.
- Batched GDN dispatch: `if m == 1 || batched { q4_gdn_prep_m1 (grid [(2*nk+nv+1), m, 1]) + q4_gdn_state_norm_gate_m1 (grid [nv, m, 1]) } else { existing m>1 path }`.
- Batched attention dispatch: `if !batched && m > 4 { q4_qsa_prefill_tc } else if gqa_rep <= 8 { q4_qsa_decode_gqa_part_v3 with sk = min(attn_split_k, 128/(nkv*m).max(1)) when batched } else { q4_qsa_attn_splitk_part … }`; reduce kernel unchanged (`grid [nh, m, 1]`).
- `step_batched_slots`: write `d_row_slot` (from `slot_ids`), `d_row_pos` (from `positions`), `d_tokens` (from `toks`), `write_frame_slot(0, 0, 0)` (so `frame[2] = n_state_slots` and the tail words are zero); `head = if samples.iter().all(Option::is_none) { Head::AllArgmax } else { Head::AllLogits }`; `launch_trunk_body_ex(b, head, false, false, false, false, Q35Arena::Batch)`; greedy → `d_argmax[..b]`, else `sample_logits_rows_per_row(d_logits.ptr(), samples)`. Validate `b <= n_batch_slots`, `b <= MAX_BATCH_ROWS`, `positions[i] < ctx_cap`, `slot_ids[i] < n_batch_slots`, and duplicate-free `slot_ids`.

- [ ] **Step 1: Add the failing tests** to `crates/cuda/tests/qwen35_multislot.rs`:
  - `batched_decode_matches_c1_greedy`: toy `build_dense_qwen35_toy(&path, 512, 0)`; three prompt lengths `[7, 33, 120]` (crossing `chunk = 32`); open `--slots 4`; `prefill_ragged_slots` for slots 0/1/2, then for 16 steps `step_batched_slots(&[0,1,2], &toks, &pos, &[None;3])`; assert the emitted sequence per slot equals the c=1 reference collected with `let mut out = Vec::new(); eng.generate_stream(prompt, 17, None, &mut |t| { out.push(t); true })?;` token-for-token (the toy logits have wide margins; if a near-tie flip appears in practice, compare step-0 greedy tokens and document the step where they diverge in the test comment — do not loosen to "same length").
  - `batched_decode_permutation_invariance`: the same three slots, but prefill in order `[2,0,1]` and step in order `[1,2,0]`; assert the per-slot token sequences are identical to the first test (`0` differences).
  - `slot_reset_and_reuse`: after one wave, `reset_seq_slot(1)`, prefill slot 1 with a new prompt, run 4 steps; assert it equals a fresh c=1 run of that prompt.
  - `mixed_greedy_and_sampled_rows`: `samples = [None, Some((CudaSampleCfg { temp: 0.8, top_k: 20, top_p: 0.95, min_p: 0.0 }, 42)), None]`; run 8 steps twice from the same seeds — identical outputs (deterministic); the greedy rows equal the same wave run with the sampled row given `temp: 0.0` (both take the `Head::AllLogits` path, so this compares like with like).
  - `c1_prefix_and_draft_survive_batched_wave`: open the toy (`build_dense_qwen35_toy(&path, 512, 0)`) with `LUNATIC_SLOTS=4`, `attach_dflash` (see `build_dflash_toy` in `qwen35_nvfp4_and_spec.rs`), run one batched wave (prefill slots 0/1, 4 `step_batched_slots`), then call `generate_stream(prompt, 4, None, …)` twice with an extended prompt; assert the run succeeds, the second call's output is valid and `eng.last_prefix_hit > 0`.
  - `screened_q8p_and_q6kp_batched_head_matches_m1`: for `(8u32, "LUNATIC_NO_Q8P", "q8p")` and `(14u32, "LUNATIC_NO_Q6KP", "q6kp")` build `build_dense_qwen35_toy(&path, 16384, out_ty)` (see `qwen35_q8p_and_q6kp_m1_to_m16_exact_argmax_parity` for the exact setup and env guards) and `--slots 20`; prefill 20 distinct prompts (short, the state keeps its single-slot semantics), then one `step_batched_slots` over all 20 slots (crosses the 16-row screen chunk) and assert every greedy token equals the c=1 `step_m1` argmax for that prompt. Also run one all-sampled 8-row wave (exercises `Head::AllLogits` on the repacked `Q6KP` head, i.e. the `m <= 4` chunking).
- [ ] **Step 2: Run them** — Expected: FAIL (`step_batched_slots` returns `"not implemented"`).
- [ ] **Step 3: Edit `q4_gdn_prep_m1` (~line 2541)**: `int row = (int)blockIdx.y; uint32_t sl = a.row_slot ? (uint32_t)__ldg(a.row_slot + row) : a.frame[1];`; guard becomes `if (wg > n_heads_tot || !(a.m == 1 || a.row_slot != nullptr) || (a.d_state & 0xFFFF) != 128) return;`; per-row offsets: `ba + row*(2*nv)`, `gb + row*(2*nv)`, `qkvz + row*qk_row` (where `qk_row = split_qkvz ? nv*128 : conv_dim`), `qkv_silu + row*conv_dim`; `snap` offset uses `sl`.
- [ ] **Step 4: Edit `q4_gdn_state_norm_gate_m1` (~line 2594)**: same `row`/`sl`; `qkv4`/`v_head`/`qkvz` (gate read) offset by the row (`conv_dim` / `nv*128`), `gb` by `2*nv`, `base4` uses `sl`, `out_bf16`/`out_q8`/`out_ds` by `row` (`value_dim*2`, `value_dim`, `(value_dim/16)*8` bytes).
- [ ] **Step 5: Implement the scratch growth, `Head::AllArgmax`, chunked heads, dispatch, and `step_batched_slots`** in `qwen35.rs`:
  - `use_df_buf = !batched && …`.
  - Screened greedy: when `batched && head_m > 16`, loop `done` in steps of 16 with `m = cm = min(16, head_m - done)`, offsets `q8 + done*e`, `ds + done*(e/16)*8`, `xabs + done*(e/16)*4`, `upper + done*local_vocab*4`, `meta + done*32`, `argmax + done*4` (TP branch not reachable on batched).
  - `Head::AllLogits` with `w_output.is_q6kp()` and `head_m > 4`: loop `done` in steps of 4 through the same `head_w.launch_prequant(..., m = cm, ...)` with `bf/q8/ds/logits` offset by `done` rows.
  - `step_batched_slots` as in Interfaces.
  - Batched `split_k` clamp: `let sk = if batched && m > 4 { (128 / (nkv * m)).clamp(1, Q35_SPLIT_K) } else { self.attn_split_k };`
- [ ] **Step 6: Run the task's tests** — `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_multislot -- --nocapture`; all PASS. Then `nvcc … -Xptxas=-v` shows `0` spills and the 3-arch check passes.
- [ ] **Step 7: Commit** `git add crates/cuda/src/qwen35.rs crates/cuda/cu/qwen4_ops.cu crates/cuda/tests/qwen35_multislot.rs && git commit -m "feat(cuda,qwen35): batched decode with per-row GDN/head and chunked screened argmax"`

---

### Task 4: `serve` capability, `TP = 2` gate, load-time fit check, `info` accounting

**Files:**
- Modify: `crates/cuda/src/qwen35.rs` (fit check + `pub fn batched_sampling_with_draft(&self) -> bool`)
- Modify: `crates/cuda/src/engine.rs` (`CudaEngine::batched_sampling_with_draft`), `crates/serve/src/lib.rs` (`CudaGraph::batched_sampling_with_draft`, `front_is_sampled_cuda` condition)
- Modify: `crates/cuda/src/qwen35_hf.rs` (info state × slots), `crates/cli/src/budget.rs` (Qwen35 GGUF state accounting)

**Interfaces:**
- `Qwen35Cuda::batched_sampling_with_draft(&self) -> bool { self.n_batch_slots > 0 }` — plumbed `CudaEngine → CudaGraph → ServeEngine::batched_sampling_with_draft()`.
- `serve/src/lib.rs:5270` `sampled_cuda` condition becomes `&& (!eng.has_draft() || eng.batched_sampling_with_draft())`.
- Fit check in `open_on_device_with_path`, before allocating the batched arena: `let need = n_batch_slots as usize * (kv_bytes + conv_slot_bytes + gdn_slot_bytes); let avail = q35_effective_free(&ctx, sm, dev); ensure!(avail > need + 2 * (1usize << 30), "LUNATIC_SLOTS={n_batch_slots} at ctx {ctx_aligned} needs {need} B of batched KV/state, only {avail} B free")`.
- `info`: HF `state_bytes = slots * (conv_per + gdn_per)`; GGUF `state_gib = max(slots, 5) * state_per_slot` for arch `qwen35`/`qwen35moe`.

- [ ] **Step 1: Write the failing tests**
  - `crates/cuda/tests/qwen35_multislot.rs::slots_that_do_not_fit_fail_at_load`: with `LUNATIC_SLOTS=64` and `--ctx` such that `need > avail` on the toy? (toy weights are tiny and GB10 has 128 GiB, so force it by `LUNATIC_SLOTS=64` and `ctx = 512`: that fits). Instead unit-test the arithmetic: extract `fn batch_arena_bytes(n_slots, kv_bytes, conv_slot_bytes, gdn_slot_bytes) -> usize` and assert the `ensure!` message contains both numbers when called with a fake `avail` (`fn fit_check` helper taking `avail`)? Simpler: make the check a free function `fn ensure_batch_fits(n_batch_slots: usize, ctx_aligned: usize, need: usize, avail: usize) -> Result<()>` and test it directly in `qwen35.rs` `#[cfg(test)] mod tests` with `need = 10 << 30, avail = 1 << 30` asserting the error text names both.
  - `crates/cuda/src/qwen35.rs` (append to the existing `#[cfg(test)] mod tests` at line ~4484): `parse_batch_slots(1, "8") == 0` (TP=2 ignores `LUNATIC_SLOTS`), `parse_batch_slots(0, "16") == 16`, `parse_batch_slots(0, "1") == 0`, `parse_batch_slots(0, "999") == 64`.
  - `crates/serve/tests/pure.rs`: `cuda_batched_sampling_with_draft_is_allowed_for_slots_gt_1` — assert `ServeEngine`-level helper: a `CudaGraph`-free check is not possible without a GPU, so test the `sampled_cuda` predicate through a small `fn cuda_sampled_needs_batch(has_draft: bool, batched_sampling_with_draft: bool) -> bool` extracted in `serve/src/lib.rs` (returns `!has_draft || batched_sampling_with_draft`) with `(true, true) → true`, `(true, false) → false`, `(false, false) → true`.
- [ ] **Step 2: Run them** — Expected: FAIL (`ensure_batch_fits` / `cuda_sampled_needs_batch` not defined).
- [ ] **Step 3: Implement** the helpers, the fit check, the capability plumbing, and the `info` fixes. Document `LUNATIC_SLOTS` is ignored for `TP = 2` with `eprintln!` once when it is set and `tp_ep.is_some()`.
- [ ] **Step 4: Run** `cargo test --locked --no-default-features --features cuda -p cuda --lib ensure_batch_fits` and `cargo test --locked -p serve --test pure cuda_sampled_needs_batch` — PASS.
- [ ] **Step 5: Commit** `git add -A && git commit -m "feat(serve,cuda,qwen35): sampled batching with a draft, TP=2 slot gate, fit check, info accounting"`

---

### Task 5: Live GB10 measurement and docs

**Files:**
- Modify: `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`

- [ ] **Step 1: Serve `ggml-org-Qwen3.6-35B-A3B`** (Qwen35 MoE `UD-IQ4_XS`, the recommended GGUF) with `--slots 16 --ctx 32768 --no-draft` and run the P0 sweep script (`/tmp/p0_sweep.py` in the session, or `scripts/bench_hy_mt3.py --port 8080 --concurrency 16`) at `C = 1,2,4,8,16`, `temperature: 0`, `max_tokens: 128`. Record aggregate `tok/s`, per-stream `tok/s`, and mean TTFT.
- [ ] **Step 2: Repeat with `Qwen3.5-122B-A10B-NVFP4`** (exercises `q4_qsa_attn_splitk_part`, `gqa_rep > 8`) at `--slots 8 --ctx 32768`.
- [ ] **Step 3: c=1 regression under `--slots 16`:** one lone request, then a 2-request wave, then a lone turn-2 request on the same conversation — verify `X-Lunatic-Prefix-Status: hit` and a draft-assisted speed matching `--slots 1`.
- [ ] **Step 4: Update docs and catalog/probe in lockstep** (slots note on `qwen35`/`qwen35moe`: single-slot on Metal/Vulkan, `--slots 1..16` on CUDA `TP=1`), including the serial-prefill TTFT caveat from the spec's P0 section.
- [ ] **Step 5: Commit** `git add -A && git commit -m "docs(gb10): Qwen35Cuda multi-slot measurements and catalog/probe slots notes"`

---

## Deferred (do not implement in this plan)

- Per-bucket CUDA graphs (`B ∈ {2,4,8,16,32,64}`) and slots > 16 — measure Task 5 first; P0 showed 32/64 pay at short context only.
- Batched MTP/DFlash speculation; batched prefix anchors; `eval_logits_batch` on `Qwen35Cuda`; paged KV; `qwen4exp` (`Qwen4Cuda`) multi-slot.
