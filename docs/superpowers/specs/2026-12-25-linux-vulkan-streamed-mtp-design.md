# Linux Vulkan Streamed MoE with Native MTP (`qwen4exp` / `qwen35moe`)

**Date:** 2026-12-25  
**Hardware (live validation):** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (`1002:150e`, `gfx1150`, RDNA 3.5, 16 CUs, 60.43 GiB UMA, RADV `STRIX1`, Vulkan 1.4.363), Linux.  
**Extends:** [AMD Strix Linux MoE streaming](2026-12-22-amd-strix-linux-moe-streaming.md).

---

## 1. Summary

Native MTP speculative decoding (`blk.N.nextn.*` + the MTP layer's attention/FFN) now works with NVMe MoE expert streaming on Linux Vulkan for `qwen4exp` (Qwen4/Qwen3.8) and `qwen35moe` (Qwen3.5/3.6/3.8 MoE). Previously the planner rejected `r.mtp`, Qwen4/Qwen35 disabled MTP whenever the sidecar had bundles, and the Qwen4 streaming prefill graph omitted the MTP KV/hidden-state steps.

- **Planner (`crates/model/src/moe_stream/linux.rs`):** `MTP is unavailable with MoE streaming` is removed. `geometry` already budgeted the MTP KV layer and Qwen35 verify state slots; the MTP state/draft feature bytes are part of the normal load budget. Automatic MTP is still omitted when the working set does not fit (recorded in `LoadPlan::omissions`), and `--n-draft 1` requires it.
- **Sidecar layout (`crates/sidecar/src/write.rs`, `crates/model/src/moe_stream.rs`):** the NEXTN/MTP layer's expert weights are kept resident in the `.moe.qsc` header instead of being bundled with the streamed trunk layers. `split_gguf_moe_bytes` classifies that layer as trunk so the planner bills it as resident. Stale `.moe.qsc` files that still bundle the MTP layer are detected (bundle count / planned layout mismatch) and rebuilt automatically.
- **Qwen4 (`crates/model/src/qwen4_gpu.rs`, `crates/model/src/qwen4_prefill.rs`):** MTP loads with a streaming sidecar; `load_block` only stubs expert projections when the tensor is absent from the sidecar header, so the resident MTP block keeps real expert weights. The streaming chunk graph now appends `mtp_steps` (MTP hidden/KV updates) when `with_mtp` and mode is full.
- **Qwen3.x MoE (`crates/model/src/qwen35_gpu.rs`):** `has_mtp` no longer excludes streaming; MTP FFN experts load from the sidecar header when present (resident MTP layer), while trunk layers keep stubs + streamed pools. The existing `generate_stream_mtp` streaming branch (`submit_streamed_trunk(gpu, 2)`) and `mtp_steps` streaming prefill path are now reachable.

## 2. Memory model

- The MTP layer's non-expert weights were already resident in `.moe.qsc`; its expert weights now move from the expert bundles to the sidecar header (e.g. Qwen4-35B-A3B `non-pool` rises from ~4,152 MiB to ~4,680 MiB with the 528 MiB MTP Q5_K experts resident).
- MTP KV/state and verify workspace remain covered by `geometry` (`attn + 1` for the MTP attention layer; Qwen35 `width.clamp(2,4) + 1` state slots) and the `draft` feature bytes (`128 MiB` Qwen4 / `256 MiB` Qwen35 MoE).
- For Qwen35 MoE MTP the streaming pool planner uses `width = 2`, so `plan_pools` requires `top_k * 2` slots per class at minimum; tight budgets fall back to automatic MTP omission or fail if `--n-draft` is explicit.

## 3. Verification

Automated tests on Radeon 890M (`--features vulkan`):

- `cargo test --locked --no-default-features --features vulkan -p model --test moe_streaming_parity -- --test-threads=1` — **9 passed**, including:
  - `resident_mtp_geometry`: streaming plan keeps MTP when it fits; oversized automatic MTP falls back to a no-draft plan with an omission.
  - `moe_plan_keeps_mtp_layer_experts_resident`: `plan_moe_streaming` excludes MTP layer bundles and leaves `blk.2.ffn_down_exps.weight` in the header; `split_gguf_moe_bytes` counts it as trunk.
  - `qwen35_moe_streaming_mtp_parity`: toy `qwen35moe` + MTP with streamed experts produces the same greedy tokens as plain `M=1`.
- `cargo test --locked -p sidecar` — **8 passed**.
- `cargo test --locked --no-default-features --features vulkan -p lunatic-local --lib` — **126 passed**.

Live validation (`Qwen4-35B-A3B-UD-IQ4_XS`, 36-token prompt, `temperature=0`, `reasoning_effort=none`, `--ctx 1024 --moe-stream on --moe-cache-mb 2048`):

- Compact streaming sidecar, `LUNATIC_LOG_SPEC=1 --n-draft 1`: `spec drafted=12 accepted=12 rounds=12`; generated text matched `--no-draft` exactly. 48-token run: `2,064 ms` with MTP vs `2,766 ms` `--no-draft`.
- Bundled sidecar inside a 10 GiB `systemd-run` scope (TTM bundle, four `O_DIRECT` readers): `spec drafted=12 accepted=12 rounds=12`; output matched `--no-draft`.
- Automatic MTP (no explicit `--n-draft`) on the bundled sidecar also ran MTP (`drafted=12 accepted=12`).
- Stale pre-change bundled sidecar (41 bundles including the MTP layer) was rebuilt automatically to the new layout (40 streamed groups, MTP experts resident in header).

Real `qwen35moe` MTP checkpoint (`unsloth/Qwen3.6-35B-A3B-MTP-GGUF` `Qwen3.6-35B-A3B-UD-IQ2_M.gguf`, 25-token prompt, `--ctx 1024 --moe-cache-mb 2048 --moe-stream on`, 10 GiB scope, compact sidecar):

- `--n-draft 1`: `non-pool 3,095 MiB` vs `2,773 MiB` with `--no-draft` (322 MiB resident MTP addition); 16/16 rounds `spec mtp proposed=1 accepted=1`; 32-token output matched `--no-draft` exactly; `1,551 ms` vs `1,653 ms` total.
- Automatic MTP (no `--n-draft`): planned and active; 16/16 accepted rounds; matched `--no-draft`; `1,300 ms` total.

**Remaining speculative combinations (Radeon 890M, 10 GiB scope):**

- Qwen4 bundled `O_DIRECT` with `--n-draft 2`: greedy, `T = 0.6` sampled (`seed=42`), and `"prediction"` requests all completed with MTP active (`spec drafted/accepted` 20/14, 20/14, 21/20 respectively) and prefix-cache hits on the follow-ups.
- Qwen3.6-35B-A3B-MTP bundled `O_DIRECT` (sidecar rebuilt without `LUNATIC_MOE_DIRECT_GGUF`): 16/16 `spec mtp proposed=1 accepted=1` rounds and the same 32-token output as compact/`--no-draft`.
- Qwen3.6 `LUNATIC_SPEC_AUTO=1` with streaming: first request `spec auto mode=Plain`, second/third requests selected `Mtp` (accepted drafts; prefix cache hit on request 3). No errors.

**Three-trial medians (Radeon 890M, 10 GiB scope, 48 output tokens, greedy):** Qwen4 `UD-IQ4_XS` 2,766 → 2,040 ms total (20.9 → 30.6 decode tok/s) compact and 4,866 → 3,984 ms (13.1 → 17.3) bundled `O_DIRECT`; Qwen3.6 `UD-IQ2_M` 2,148 → 1,635 ms (28.6 → 41.6) compact and 3,113 → 2,575 ms (22.0 → 29.5) bundled; all MTP cells accepted 24/24 rounds per trial. Full table: `docs/BENCHMARKS.md`.

Still not measured: Qwen3.5-35B-A3B-MTP / 122B-A10B variants and external `mtp-*.gguf` under a trunk without an inline MTP block (the local Qwen4 checkpoint has inline MTP, so external-MTP selection is covered only by the planner/external-file code path).

**Summary diagnostics:** `LoadPlan::summary` marks an active planned MTP with `+mtp` (e.g. `moe-stream bundled+mtp`), and `Engine::backend_summary` prints `vulkan (moe-stream+mtp)` / `vulkan (qwen35moe+moe-stream+mtp)` when MTP is active; omission under pressure is reported in the plan omissions.

**Multi-turn prefix cache + MTP + streaming (Radeon 890M):**

- Qwen3.6-35B-A3B-MTP `UD-IQ2_M` (compact sidecar, 10 GiB scope): turn 2 reported `cached_tokens=20`, ran MTP (`spec mtp proposed=1 accepted=1`) and returned the same answer as `--no-draft`.
- Qwen4-35B-A3B `UD-IQ4_XS` bundled `O_DIRECT` (10 GiB scope): single-slot turn 2 reported `cached_tokens=36`, `spec drafted=1 accepted=1`, parity with `--no-draft`; with `--slots 2`, A → B → A follow-up restored `cached_tokens=34` and accepted the MTP draft.


## 4. Files changed

- `crates/model/src/moe_stream/linux.rs` — allow `mtp`, stale sidecar rebuild, planned-header validation, omission text.
- `crates/model/src/moe_stream.rs` — `split_gguf_moe_bytes` excludes NEXTN/MTP layer from routed bytes.
- `crates/sidecar/src/write.rs` — `plan_moe_streaming` keeps NEXTN/MTP expert tensors resident.
- `crates/model/src/qwen4_gpu.rs` — streaming MTP load and resident-expert lookup for `load_block`.
- `crates/model/src/qwen4_prefill.rs` — include `mtp_steps` in the streaming chunk graph.
- `crates/model/src/qwen35_gpu.rs` — enable streaming MTP and resident-expert lookup for MTP FFN.
- `crates/model/tests/moe_streaming_parity.rs` — planner/sidecar/Qwen35 streaming MTP tests.
- Docs: `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`, Qwen4/Qwen35 Arc and Qwen4 RDNA 3.5 recipes.
