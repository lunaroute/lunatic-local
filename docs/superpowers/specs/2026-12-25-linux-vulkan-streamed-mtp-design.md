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

Not covered live: a real MTP-enabled Qwen3.x MoE checkpoint (`Qwen3.5-35B-A3B-MTP` / `Qwen3.6-35B-A3B` with inline MTP) was not available locally; that path is covered by the toy `qwen35_moe_streaming_mtp_parity` test and the shared planner/sidecar tests. Real-checkpoint Qwen35 MoE MTP memory sizing and acceptance remain to be measured on a Strix host.

## 4. Files changed

- `crates/model/src/moe_stream/linux.rs` — allow `mtp`, stale sidecar rebuild, planned-header validation, omission text.
- `crates/model/src/moe_stream.rs` — `split_gguf_moe_bytes` excludes NEXTN/MTP layer from routed bytes.
- `crates/sidecar/src/write.rs` — `plan_moe_streaming` keeps NEXTN/MTP expert tensors resident.
- `crates/model/src/qwen4_gpu.rs` — streaming MTP load and resident-expert lookup for `load_block`.
- `crates/model/src/qwen4_prefill.rs` — include `mtp_steps` in the streaming chunk graph.
- `crates/model/src/qwen35_gpu.rs` — enable streaming MTP and resident-expert lookup for MTP FFN.
- `crates/model/tests/moe_streaming_parity.rs` — planner/sidecar/Qwen35 streaming MTP tests.
- Docs: `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`, Qwen4/Qwen35 Arc and Qwen4 RDNA 3.5 recipes.
