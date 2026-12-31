# macOS Multi-Slot Concurrent Serving (`--slots 2..=8`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable `--slots 2..=8` concurrent greedy decode on macOS Apple Silicon (M1–M5+) for `qwen35`, `qwen35moe`, and `qwen4exp`, reusing the shared host multislot runtime (`Qwen35Gpu`, `Qwen4Gpu`, `serve::drive_batched_slots`) while keeping M5+ Qwen4 `lanes` intact for `--slots 2..=4`.

**Architecture:** Port the `Q4_RMODE_MULTISLOT` (`frame[6] & 0x04000000`) frame protocol (`frame[13..16]` per-slot strides, `frame[16 + m]` per-row position, `frame[24 + m]` per-row slot) from the Vulkan `.comp` shaders into the four Metal `.metal` counterparts. Unlock `n_conc_slots` on macOS in `Qwen35Gpu` and `Qwen4Gpu` (falling back from M5+ `lanes` when `lanes == 0` or `slots > lanes::MAX_LANES`, and disabling stateful NAX verify kernels when `n_conc_slots > 0`), route dense `qwen35 --slots > 1` to `Qwen35Gpu` in `serve`, and update `budget`, `catalog`, `probe`, and `AGENTS.md`.

**Tech Stack:** Rust, Metal Shading Language (`crates/vk/metal_shaders/*.metal`), `crates/kernels`, `crates/model`, `crates/serve`, `crates/cli`.

**Spec:** `docs/superpowers/specs/2026-12-30-macos-multislot-design.md`

## Global Constraints

- Preserve macOS Metal `KV_FMT == 2` (NVFP4 KV) support in `qwen4_qsa.metal` and `qwen4_qsa_dec_xmx.metal`.
- Preserve M5+ Qwen4 `lanes` behavior for `--slots 2..=4` when `lanes` fits (sampled + DFlash-2, resident experts, no MTP).
- Keep Linux Vulkan and CUDA behavior unchanged.
- Do not add external dependencies; keep changes minimal and follow existing shader/engine conventions.

## Review Focus

- **NVFP4 KV (`KV_FMT == 2`) with multislot on macOS Metal:** `qwen4_qsa.metal` and `qwen4_qsa_dec_xmx.metal` compute `kv_layer = slot * frame[13] + layer * ctx` and `head_u32` differently for `KV_FMT == 0 / 1 / 2`; a missing stride adjustment in `KV_FMT == 2` would corrupt long-context (`> 8K`) macOS Qwen4 multislot KV. Covered by Task 1 Step 5 (`KV_FMT == 2` test in `crates/kernels/tests/qwen4_multislot.rs`).
- **M5+ stateful NAX verify kernels during `n_conc_slots > 0`:** On M5+ with `--slots 5..=8` or `--slots 2..=8` + MTP, `qwen4_state_steps.rs` would dispatch read-only `pipe_q4_gdn_verify_nax_opt` / `pipe_q4_qsa_dec_nax_m` / NAX indexer score unless `StateShape::nax_rows` is zeroed when `n_conc_slots > 0`. Covered by Task 2 Step 4.
- **Dense `qwen35` on macOS with `--slots 1` vs `--slots > 1`:** `--slots 1` must stay on `Qwen35MetalEngine` (preserving existing Metal 4 DFlash/BurstEdit behavior); `--slots > 1` must route to `Qwen35Gpu` and advertise `num_slots() > 1`. Covered by Task 3 Step 3.
- **Qwen4 `auto_banks` interaction when `n_conc_slots > 0`:** `crates/serve/src/lib.rs` must not enable history banks when `q4.n_conc_slots() > 0`, and must still enable them when `slots == 1` or when M5+ `lanes` is active. Covered by Task 3 Step 3.
- **`m_lim` inactive rows (`rows < BATCH_M`) in Metal multislot shaders:** When a wave decodes `B < 8` active slots in an `M = 8` recorded graph, inactive rows `m >= m_lim` must not write to slot 0's KV, index pool, raw ring, GDN state, or PLE conv state. Covered by Task 1 (`qwen4_multislot.rs` tests inactive-row isolation) and Task 2 (`qwen_multislot_metal.rs` tests `B = 2` inside an `M = 8` graph).

---

### Task 1: Port `Q4_RMODE_MULTISLOT` to the 4 Metal Shaders & Verify Kernel Parity

**Files:**
- Modify: `crates/vk/metal_shaders/qwen4_ops.metal`
- Modify: `crates/vk/metal_shaders/qwen4_gdn.metal`
- Modify: `crates/vk/metal_shaders/qwen4_qsa.metal`
- Modify: `crates/vk/metal_shaders/qwen4_qsa_dec_xmx.metal`
- Test: `crates/kernels/tests/qwen4_multislot.rs`

**Interfaces:**
- Consumes: `Q4_RMODE_MULTISLOT = 0x04000000u` frame ABI (`frame[6] = Q4_RMODE_MULTISLOT | m_lim`, `frame[13] = kv_stride`, `frame[14] = pool_stride`, `frame[15] = raw_stride`, `frame[16 + m] = pos_m`, `frame[24 + m] = slot_m`) already defined in `crates/vk/shaders/qwen4_{ops,gdn,qsa,qsa_dec_xmx}.comp`.
- Produces: Identical multislot semantics on macOS Metal for `pipe_q4_op` (`Q4_OP_GDN_CONV_SILU`, `Q4_OP_PLE_CONV_ADD`), `pipe_q4_gdn`, `pipe_q4_qsa` / `pipe_q4_qsa_kv` (`QSA_OP_PREP`, `QSA_OP_IDX_PREP`, `QSA_OP_IDX_SCORE`, `QSA_OP_IDX_TOPK`, `QSA_OP_ATTN_GATE_Q`, `QSA_OP_ATTN_GATE_WHT_Q`), and `pipe_q4_qsa_dec_xmx` (OP 0, OP 1, OP 2), across `KV_FMT` 0 (`F16`), 1 (`Q8`), and 2 (`NVFP4`).

- [ ] **Step 1: Run existing kernel parity test on macOS to verify it currently fails**

Run: `cargo test --release --locked --features metal -p kernels --test qwen4_multislot -- --test-threads=1`
Expected: FAIL on macOS Metal (multislot ops currently ignore `frame[6] & 0x04000000` and diverge from single-sequence runs).

- [ ] **Step 2: Port `Q4_RMODE_MULTISLOT` into `qwen4_ops.metal` and `qwen4_gdn.metal`**

Define `constant uint Q4_RMODE_MULTISLOT = 0x04000000u;` and `constant uint Q4_MS_SLOT_OFF = 24u;` in `qwen4_ops.metal` (matching `qwen4_ops.comp`).
- In `qwen4_ops.metal` `Q4_OP_GDN_CONV_SILU` (OP 4) and `Q4_OP_PLE_CONV_ADD` (OP 7): add the `if ((rmode & Q4_RMODE_MULTISLOT) != 0u)` early-return branch that updates each active row `m < m_lim` in-place from its own state slot `frame[24u + m] * pc.a1 + so` and leaves inactive rows untouched.
- In `qwen4_gdn.metal`: add the `if ((rmode & 0x04000000u) != 0u)` branch inside the `r` loop that reads/updates `fr[24u + m] * snap_stride4 + r_off4` in-place for each `m < m_lim` (handling both `st_f16` and `f32` states, and `!state_only` output write), mirroring `qwen4_gdn.comp:99-127`.

- [ ] **Step 3: Port `Q4_RMODE_MULTISLOT` into `qwen4_qsa.metal` and `qwen4_qsa_dec_xmx.metal`**

Define `Q4_RMODE_MULTISLOT = 0x04000000u`, `Q4_MS_POS_OFF = 16u`, `Q4_MS_SLOT_OFF = 24u` in both shaders (matching `qwen4_qsa.comp` and `qwen4_qsa_dec_xmx.comp`).
- In `qwen4_qsa.metal`:
  - `QSA_OP_PREP`: guard `ms && tok_m >= m_lim`, read `pos = fr[16 + tok_m]` for RoPE and write KV at `kv_layer = fr[24 + tok_m] * fr[13] + pc.layer * pc.ctx` (works identically for `KV_FMT == 0`, `1`, and `2`).
  - `QSA_OP_IDX_PREP`: guard `ms && tok_m >= m_lim`, read `pos = fr[16 + tok_m]`, offset `raw_layer` by `fr[24 + tok_m] * fr[15]` and `pool_layer` by `fr[24 + tok_m] * fr[14]`.
  - `QSA_OP_IDX_SCORE`: for each active `m < m_lim`, use `pos = fr[16 + m]` and `pool_layer = fr[24 + m] * fr[14] + pc.layer * max_pool`.
  - `QSA_OP_IDX_TOPK`: guard `ms && tok_m >= m_lim`, use `pos = fr[16 + tok_m]`.
  - `QSA_OP_ATTN_GATE_Q` / `QSA_OP_ATTN_GATE_WHT_Q`: guard `ms && tok_m >= m_lim`, use `pos = fr[16 + tok_m]` and `kv_layer = fr[24 + tok_m] * fr[13] + pc.layer * pc.ctx` (preserving `KV_FMT == 0/1/2`).
- In `qwen4_qsa_dec_xmx.metal`:
  - OP 0: guard `ms && tok_m >= m_lim`, read `pos = fr[16 + tok_m]` and `kv_layer = fr[24 + tok_m] * fr[13] + pc.layer * pc.ctx` (preserving `KV_FMT == 0/1/2`).
  - OP 1 & OP 2 (WHT): guard `ms && tok_m >= m_lim` early return.

- [ ] **Step 4: Add macOS `KV_FMT == 2` (NVFP4 KV) multislot parity test to `crates/kernels/tests/qwen4_multislot.rs`**

Add a `#[cfg(target_os = "macos")] #[test] fn multislot_qsa_nvfp4_kv_matches_single_sequence_runs()` test that exercises `QSA_OP_PREP` + `QSA_OP_ATTN_GATE_Q` + `pipe_q4_qsa_dec_xmx` with `Qwen4KvFmt::Nvfp4` across 2 independent slots at different positions (plus an inactive row) and asserts exact parity (`max_diff < 1e-4`) against per-row single-sequence runs. Update the file's top doc comment to note Metal + Vulkan support.

- [ ] **Step 5: Run `qwen4_multislot` kernel tests on macOS Metal**

Run: `cargo test --release --locked --features metal -p kernels --test qwen4_multislot -- --test-threads=1`
Expected: PASS (all existing tests + new NVFP4 KV test pass).

- [ ] **Step 6: Commit**

```bash
git add crates/vk/metal_shaders/qwen4_ops.metal crates/vk/metal_shaders/qwen4_gdn.metal crates/vk/metal_shaders/qwen4_qsa.metal crates/vk/metal_shaders/qwen4_qsa_dec_xmx.metal crates/kernels/tests/qwen4_multislot.rs
git commit -m "metal: port Q4_RMODE_MULTISLOT to Qwen4/Qwen3.5 Metal shaders"
```

---

### Task 2: Enable `n_conc_slots` on macOS in `Qwen35Gpu` & `Qwen4Gpu` + End-to-End Parity Tests

**Files:**
- Modify: `crates/model/src/qwen35_gpu.rs`
- Modify: `crates/model/src/qwen4_gpu.rs`
- Create: `crates/model/tests/qwen_multislot_metal.rs`

**Interfaces:**
- Consumes: Task 1 Metal multislot shaders.
- Produces:
  - `Qwen35Gpu::n_conc_slots(&self) -> usize` returning `slots_env.min(8)` on macOS when `LUNATIC_SLOTS > 1`.
  - `Qwen4Gpu::n_conc_slots(&self) -> usize` returning `slots.min(8)` on macOS when `slots > 1` and `lanes == 0` (i.e. M1–M4, or M5+ when `slots > lanes::MAX_LANES`, MTP active, or NVMe streaming active), while keeping `lanes > 0, n_conc_slots == 0` on M5+ when `2..=4` lanes fit.

- [ ] **Step 1: Write failing macOS end-to-end multislot parity tests in `crates/model/tests/qwen_multislot_metal.rs`**

Gate with `#![cfg(all(feature = "vulkan", target_os = "macos"))]`. Build tiny synthetic `Q8_0` GGUFs (following `crates/model/tests/qwen4_batch_parity.rs` helpers) and write 3 tests:
1. `qwen35_dense_and_moe_multislot_matches_single_slot`: opens `Qwen35Gpu` with `LUNATIC_SLOTS=4`, runs `prefill_ragged_slots` + 4 steps of `step_decode_slots` for 2 distinct prompts (`B = 2` inside `M = 8` graph) and 4 prompts, verifies generated tokens match `LUNATIC_SLOTS=1` single-slot greedy decode, verifies `batched_slot_hint` prefix reuse on Turn 2, and verifies batched `save_kv_snapshot`/`restore_kv_snapshot` round-trip.
2. `qwen4_multislot_matches_single_slot_and_preserves_lanes`: opens `Qwen4Gpu` with `slots = 4, lanes = 0` (simulating M1–M4 / non-lanes fallback), verifies `n_conc_slots() == 4`, runs `prefill_ragged_slots` + 4 steps of `step_decode_slots` for 2 prompts at different lengths, verifies exact token parity against single-slot `Qwen4Gpu`, and verifies `batched_slot_hint` Turn-2 prefix reuse.
3. `qwen4_slots_above_max_lanes_uses_conc_slots`: opens `Qwen4Gpu` with `slots = 6, lanes = 6`, verifies `max_lanes() == 0 && n_conc_slots() == 6`.

- [ ] **Step 2: Run the new test file to verify it fails**

Run: `cargo test --release --locked --features metal -p model --test qwen_multislot_metal -- --test-threads=1`
Expected: FAIL (`n_conc_slots() == 0` on macOS).

- [ ] **Step 3: Unlock `n_conc_slots` in `crates/model/src/qwen35_gpu.rs`**

At `crates/model/src/qwen35_gpu.rs:1866`, change:
`let n_conc_slots = if slots_env > 1 && !cfg!(target_os = "macos") { slots_env.min(8) } else { 0 };`
to:
`let n_conc_slots = if slots_env > 1 { slots_env.min(8) } else { 0 };`
Update adjacent comments that say "Linux Vulkan only".

- [ ] **Step 4: Unlock `n_conc_slots` with M5+ `lanes` priority and NAX state guard in `crates/model/src/qwen4_gpu.rs`**

In `Qwen4Gpu::new_inner` (around lines 3136–3190):
1. Compute `lanes` (macOS only) **before** `n_conc_slots`, adding `&& slots <= lanes::MAX_LANES` to `ok` so `--slots 2..=4` on M5+ uses `lanes` when it fits, while `--slots 5..=8` on M5+ or any `--slots 2..=8` where `lanes` does not fit (M1–M4, MTP, NVMe streaming) yields `lanes = 0`.
2. Compute `let n_conc_slots = if slots > 1 && lanes == 0 { slots.min(8) } else { 0 };` (on non-macOS `lanes` is 0).
3. When constructing `state_shape` (`StateShape`), set `nax_rows: if n_conc_slots > 0 { 0 } else { qctx.nax_rows }` so M5+ multislot never dispatches the read-only NAX GDN/QSA verify kernels while keeping NAX matmuls active.
4. Update adjacent comments that say "Linux Vulkan only".

- [ ] **Step 5: Run `qwen_multislot_metal` and existing `qwen4_batch_parity` tests**

Run: `cargo test --release --locked --features metal -p model --test qwen_multislot_metal --test qwen4_batch_parity -- --test-threads=1`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add crates/model/src/qwen35_gpu.rs crates/model/src/qwen4_gpu.rs crates/model/tests/qwen_multislot_metal.rs
git commit -m "model: enable --slots 2..=8 concurrent decode on macOS for Qwen3.5 and Qwen4"
```

---

### Task 3: Server Routing for Dense `qwen35 --slots > 1` & Qwen4 `auto_banks`

**Files:**
- Modify: `crates/serve/src/lib.rs`

**Interfaces:**
- Consumes: `Qwen35Gpu::n_conc_slots()`, `Qwen4Gpu::n_conc_slots()`, `Qwen4Gpu::max_lanes()`.
- Produces: `serve` routes dense `qwen35` with `--slots > 1` to `ModelGraph::Qwen35` (multislot) on macOS while keeping `--slots 1` on `ModelGraph::Qwen35Metal`, and skips `q4.enable_auto_history_banks` when `q4.n_conc_slots() > 0`.

- [ ] **Step 1: Update `crates/serve/src/lib.rs` routing & `auto_banks`**

1. At line 3521: change
   `} else if cfg!(target_os = "macos") && arch == "qwen35" {`
   to:
   `} else if cfg!(target_os = "macos") && arch == "qwen35" && slots_est <= 1 {`
2. At line 3308: change
   `let auto_banks = slots == 1 || cfg!(target_os = "macos");`
   to:
   `let auto_banks = slots == 1 || (cfg!(target_os = "macos") && q4.n_conc_slots() == 0);`
3. At line 3302 (calling `Qwen4Gpu::new_with_lanes`): pass `if slots > 1 && slots <= model::qwen4_gpu::lanes::MAX_LANES { slots } else { 0 }` for the `lanes` parameter so `--slots 5..=8` cleanly selects `n_conc_slots`.
4. Add a unit test in `crates/serve/src/lib.rs` (or `crates/serve/src/lanes_tests.rs`) verifying `drive_batched_slots` + `auto_banks` guard behavior when `n_conc_slots > 1`.

- [ ] **Step 2: Run `serve` unit tests**

Run: `cargo test --release --locked --features metal -p serve --lib -- --test-threads=1`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add crates/serve/src/lib.rs
git commit -m "serve: route macOS dense qwen35 --slots > 1 to Qwen35Gpu and guard Qwen4 auto_banks"
```

---

### Task 4: Update `budget.rs`, `catalog.rs`, `probe.rs`, and `AGENTS.md`

**Files:**
- Modify: `crates/cli/src/budget.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: macOS `--slots 1..=8` support for `qwen35`, `qwen35moe`, and `qwen4exp`.
- Produces: Accurate memory estimates (`lunatic-local info`), `probe --slots N` fit rows and hints, `catalog` feature strings, and updated `AGENTS.md` macOS limitations.

- [ ] **Step 1: Update `crates/cli/src/budget.rs`**

1. At line 707 (`qwen35` / `qwen35moe` non-CUDA multislot): remove `&& !cfg!(target_os = "macos")` so macOS `info --slots N` (`N > 1`) accounts for `conc + 1` KV/state regions + `conc` per-slot prefix snapshot copies.
2. At lines 480 & 517 (`qwen4exp` non-CUDA multislot): on macOS when `slots > 1` and not M5+ `lanes` (i.e. `apple_family < 10 || slots > 4`), account for `conc + 1` KV/state regions + `conc` per-slot snapshot copies matching `Qwen4Gpu`. Keep the M5+ `lanes` estimate (`metal_multi`) for `apple_family >= 10 && (2..=4).contains(&slots)`.

- [ ] **Step 2: Update `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs`**

1. In `crates/cli/src/catalog.rs`: update `features` strings for `qwen4-35b-a3b`, `qwen38-flash-next`, `qwen35-122b-a10b`, `qwen36-35b-a3b`, `qwen35-27b`, `qwen35-9b`, `qwen35-4b` to note Apple Silicon Metal `--slots 2..=8` concurrent greedy decode (and Qwen4 M5+ `--slots 2..=4` sampled lanes).
2. In `crates/cli/src/probe.rs`:
   - Allow `apple-silicon` up to `slots <= 8` for `qwen35`, `qwen35moe`, and `qwen4exp` in `evaluate_fit` (lines 303–324), keeping `muse-glimmer` at `1..=4` on `apple-silicon`.
   - Emit the Metal `--slots 2..=8` concurrent greedy decode hint for `apple-silicon` on `qwen35`, `qwen35moe`, and `qwen4exp` (alongside the M5+ lanes note for `qwen4exp`).
   - Update `qwen35_dgx_spark_multislot_1_to_64_probe_and_catalog_parity` (lines 2538–2560) and add a test `apple_silicon_qwen35_and_qwen4_multislot_1_to_8` verifying `slots = 2, 4, 8` are offered on `apple-silicon` and `slots = 9` is rejected.

- [ ] **Step 3: Update `AGENTS.md`**

Update the "macOS (Apple Silicon) limitations" bullet on `--slots` to reflect that Qwen3.5/3.6/3.8 and Qwen4 now support `--slots 2..=8` concurrent greedy decode on all Apple Silicon Macs (M1–M5+), with Qwen4 on M5+ retaining `lanes` for `--slots 2..=4` (sampled + DFlash-2).

- [ ] **Step 4: Run CLI tests and workspace check**

Run:
- `cargo test --release --locked --features metal -p lunatic-local --lib`
- `cargo check --workspace --tests --locked --features metal`
Expected: PASS with 0 errors.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/budget.rs crates/cli/src/catalog.rs crates/cli/src/probe.rs AGENTS.md
git commit -m "cli: reflect macOS --slots 2..=8 multislot in budget, catalog, probe, and AGENTS.md"
```
