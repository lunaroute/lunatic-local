# macOS Multi-Slot Concurrent Serving (`--slots 2..=8`) — Short Design

## Intent & Goal

Bring macOS (Apple Silicon Metal) to parity with Linux Vulkan for `--slots 2..=8` concurrent greedy decode across the Qwen 3.5 / 3.6 / 3.8 (`qwen35`, `qwen35moe`) and Qwen 4 (`qwen4exp`) families on all Apple Silicon generations (M1–M5+), instead of silently clamping `--slots > 1` to single-slot.

## Current State & Constraints

- **Already shared with Linux Vulkan:** The entire Rust host-side multislot runtime (`prefill_ragged_slots`, `step_decode_slots`, `batched_slot_hint`, per-slot prefix snapshots, `serve`'s `drive_batched_slots` scheduler, and batched KV snapshots) already exists in `Qwen35Gpu`, `Qwen4Gpu`, and `crates/serve/src/lib.rs`.
- **What blocks macOS today:**
  1. `qwen35_gpu.rs` and `qwen4_gpu.rs` hard-code `n_conc_slots = 0` on `target_os = "macos"` because the four Metal shader copies (`qwen4_ops.metal`, `qwen4_gdn.metal`, `qwen4_qsa.metal`, `qwen4_qsa_dec_xmx.metal`) do not yet handle `Q4_RMODE_MULTISLOT` (`frame[6] & 0x04000000`).
  2. `crates/serve/src/lib.rs` routes dense `qwen35` on macOS unconditionally to `Qwen35MetalEngine` (single-slot) instead of `Qwen35Gpu`.
  3. On M5+, `qwen4_state_steps.rs` dispatches read-only NAX verify kernels (`pipe_q4_gdn_verify_nax_opt`, `pipe_q4_qsa_dec_nax_m`, NAX indexer score) when `StateShape::nax(gpu, m)` is true; those do not implement multislot state slots.
- **Non-goals:**
  - Sampled (`temperature > 0`) multislot on M1–M4 or Qwen3.5 (stays single-slot / `c = 1`, matching Linux Vulkan; M5+ Qwen4 keeps `lanes` for `--slots 2..=4` sampled + DFlash-2).
  - Expanding `Glimmer` beyond `--slots 1..=4` or adding `--slots > 1` to `Qwen35MetalEngine` / `Hunyuan`.
- **Platform constraints:**
  - Must preserve macOS Metal's `KV_FMT == 2` (NVFP4 KV) support in `qwen4_qsa.metal` and `qwen4_qsa_dec_xmx.metal`.
  - Must keep Linux Vulkan and CUDA behavior unchanged.

## Approaches Considered

1. **Port `Q4_RMODE_MULTISLOT` to the 4 Metal shaders + route dense `qwen35 --slots > 1` to `Qwen35Gpu` (chosen):** Reuses the battle-tested `Qwen35Gpu` / `Qwen4Gpu` / `serve` multislot stack with minimal new code, works across M1–M5+, and keeps M5+ Qwen4 `lanes` intact for `--slots 2..=4`.
2. **Build a separate Metal-only `lanes`-style scheduler for Qwen3.5 and M1–M4 Qwen4:** Duplicates the host scheduler and requires per-model Metal shaders for M1–M4; rejected as unnecessary bloat.
3. **Add multislot directly to `Qwen35MetalEngine`:** Much larger shader/host rewrite for dense `qwen35` alone; rejected because `Qwen35Gpu` already runs dense `qwen35` with multislot.

## Design

1. **Metal shaders (`crates/vk/metal_shaders/`):**
   - Port `Q4_RMODE_MULTISLOT` (`0x04000000u`) with `Q4_MS_POS_OFF = 16u`, `Q4_MS_SLOT_OFF = 24u`, and per-slot strides `frame[13..16]` (`kv_stride`, `pool_stride`, `raw_stride`) from the `.comp` counterparts into:
     - `qwen4_ops.metal` (`Q4_OP_GDN_CONV_SILU`, `Q4_OP_PLE_CONV_ADD`)
     - `qwen4_gdn.metal` (in-place per-row state update at `frame[24 + m]`)
     - `qwen4_qsa.metal` (`QSA_OP_PREP`, `QSA_OP_IDX_PREP`, `QSA_OP_IDX_SCORE`, `QSA_OP_IDX_TOPK`, `QSA_OP_ATTN_GATE_Q` / `WHT_Q`, preserving `KV_FMT == 0/1/2`)
     - `qwen4_qsa_dec_xmx.metal` (OP 0 & OP 1 `tok_m >= m_lim` guard, per-row `pos_m` and `slot_m * fr[13]`, preserving `KV_FMT == 0/1/2`)
2. **Model engines (`crates/model/src/`):**
   - `qwen35_gpu.rs`: Remove `!cfg!(target_os = "macos")` from `n_conc_slots` so `slots_env > 1` allocates `slots_env.min(8)` concurrent slots + region 0 scratch on macOS.
   - `qwen4_gpu.rs`: Evaluate M5+ `lanes` before `n_conc_slots` (only when `slots <= lanes::MAX_LANES`); when `lanes == 0 && slots > 1`, enable `n_conc_slots = slots.min(8)` (covers M1–M4, M5+ with MTP/streaming, and `--slots 5..=8` on M5+). When `n_conc_slots > 0`, disable `StateShape`'s `nax_rows` so stateful ops stay on the multislot shaders while dense/MoE/HC-mix matmuls still use NAX.
3. **Server routing (`crates/serve/src/lib.rs`):**
   - Route dense `qwen35` on macOS to `Qwen35MetalEngine` only when `slots_est <= 1`; when `slots_est > 1`, fall through to `Qwen35Gpu`.
   - Gate Qwen4 `auto_banks` on `slots == 1 || (cfg!(target_os = "macos") && q4.n_conc_slots() == 0)` (no history banks in multislot mode).
4. **Budget, Catalog, Probe & Docs:**
   - `crates/cli/src/budget.rs`: Include `conc + 1` regions + per-slot snapshot state on macOS for `qwen35`/`qwen35moe` (`slots > 1`) and `qwen4exp` when using `n_conc_slots`.
   - `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, and `AGENTS.md`: Advertise Apple Silicon `--slots 1..=8` greedy concurrent decode for `qwen35`, `qwen35moe`, and `qwen4exp` (noting M5+ `lanes` for Qwen4 `--slots 2..=4`), and update unit tests.
5. **Verification:**
   - Run `crates/kernels/tests/qwen4_multislot.rs` on macOS Metal (including `KV_FMT == 2` NVFP4 KV coverage).
   - Add/run end-to-end multislot vs single-slot exact greedy parity tests on macOS Metal for `Qwen35Gpu` and `Qwen4Gpu`, plus `cargo test -p lunatic-local` for `budget`/`probe`/`catalog`.
