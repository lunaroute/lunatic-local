# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) GGUF, 24-Format `MXFP4` `.qsc` & Shortcut-MoE NVMe Expert Streaming on Apple Silicon

**Date:** 2026-12-22
**Target Architecture:** `general.architecture = "nemochonk"` (`Mistral 5 Nano`, `95.2B` total / `6.7B` active, 40 blocks: 32 GDP 3-Householder recurrent + 8 DSA `fp8_ds_mla` sparse MQA, 28 Latent-MoE `512×10` Shortcut-MoE layers, Tekken v15 `262,144` vocab)
**Hardware Validated:** Apple M4 Mac Mini (`16.0 GiB` UMA, `11.84 GiB` Metal 4 working set, internal NVMe SSD), scaling to `32–512 GiB` Apple Silicon Macs.

---

## 1. Key Architectural Decisions

1. **Extend `NemoChonkMetal` Natively (`crates/model/src/nemochonk/`)**:
   - Reuses the existing GDP 3-Householder recurrent kernels (`OP 13..16`), `fp8_ds_mla` DSA sparse top-2048 indexer & MQA kernels (`OP 17..21, 30`), 16-slot `NemoPrefixRing` (`[/THINK]` snapback + pre-`[THINK][/THINK]` multi-turn checkpointing), `NemoSuffixTable` (`"prediction"` `BurstEdit`), and `Backend::Vulkan { graph: ModelGraph::NemoChonk }` HTTP surfaces (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`).

2. **24-Format `.qsc` Sidecar with `Canonical::Mxfp4` (`GgufType::Mxfp4`, type `39`)**:
   - Added `Canonical::Mxfp4` (`32` elements/block: `1 B` `E8M0` exponent scale in `STREAM_PARAMS` + `16 B` `E2M1` nibbles in `STREAM_CODES`, with `pin_all_params` alignment guard for 1-byte parameter strides) in lockstep across `quant`, `sidecar`, `moe_stream` (`split_fixed_params_codes::<1, 16>`), `kernels`, and all Metal (`.metal`) + Vulkan (`.comp`) shaders (`gemv`, `gemv_id_misc`, `qwen4_mm`, `qwen4_moe_mm`, `nemotron_h_moe_mm`).
   - Added trailing-`1` dimension trimming for 4D GGUF routed expert tensors (`[768, 4096, 512, 1]` and `[4096, 768, 512, 1]`, mapped as `BundleProjKind::TwoProjUpDown`).

3. **Zero-Wired-VRAM `token_embd.weight` + Compact Trunk-Only `.moe.qsc`**:
   - Keeps `token_embd.weight` (`262,144 × 3,072`, `~0.42–0.80 GiB`) demand-paged on host via `HostEmbTable` (`MADV_RANDOM` when streaming) and dequantizes only active token IDs into `ws.host_emb_bf16` (`OP 1` / `OP 5` `vocab_size == 0` host-staged mode).
   - `.moe.qsc` writes only the `~2.78–3.35 GiB` non-expert trunk while `DirectGgufPool` (`QD = 8` priority work-stealing `16 KiB`-aligned `F_NOCACHE` `pread` workers) streams routed experts directly from the `.gguf` file — avoiding a duplicate 22+ GiB sidecar copy and preventing macOS unified-memory page-cache thrashing (`0` OS swapouts).

4. **Exact GGUF Conversion & Tekken v15 Invariants**:
   - **Tekken v15 (`tokenizer.ggml.pre = "tekken-num3"`)**: Uses `PRE_TEKKEN_NUM3`, keeps control tokens (`token_type >= 3`) out of ordinary BPE lookup tables while preserving raw control strings (`[INST]`, `[/INST]`, `[THINK]`, `[/THINK]`, `[MODEL_SETTINGS]`, `[TOOL_CALLS]`), and ignores redundant GGUF `tokenizer.ggml.merges` in favor of exact Tiktoken rank-by-id BPE (`id = 1000 + rank`).
   - **Pre-activated Hyper-Connections (`OP 2`, `flags & 16u`)**: GGUF `hc_*_read`, `hc_*_write`, and `3×3` `hc_*_mix` tensors store pre-computed `F32` `sigmoid(read)`, `2 * sigmoid(write)`, and `diag(1 - max_forget * sigmoid(-ret))`.
   - **GDP `u_major` & `beta` (`OP 14` & `OP 15`)**: GGUF stores `attn_k`, `attn_v`, `ssm_beta`, and `ssm_conv1d` K/V slices in update-major `[u=0..3, h=0..24, dim]` order, `ssm_a.weight` as pre-negated `-exp(A_log)` (with optional `ssm.decay_min` clamp), and `beta = sigmoid(ssm_beta @ x)` (`1.0 * sigmoid`, matching `llama.cpp` `nemochonk.cpp`).
   - **Multi-Token `F32` & Small-Row Trunk Projections**: All `m > 4` prefill projections (regardless of row count or `F32` output type, including `ffn_gate_inp` `[512]` and `indexer.proj` `[4]`) and `m in 2..=4` `F32` verify projections dispatch `pipe_q4_mm_acc` (`qwen4_mm.metal`) rather than `M = 1`-only `gemv_generic_pipe`.

5. **Overlapped Shortcut-MoE NVMe Streaming (`StreamRecordedM1`) & Full-Resident Scaling**:
   - Exploits Mistral 5 Nano's Shortcut-MoE (`x_shortcut` read directly from pre-mixer wide residual streams) to run the exact 512-expert top-10 router at the start of every MoE block and overlap `[Ready Hit Experts + Entire GDP/DSA Mixer + Shared Expert]` on the GPU concurrently with `DirectGgufPool` NVMe DMA of missed experts (`wait_slots_gate_up_ready` pipelines Stage-1 `up + relu2` while `down` finishes reading).
   - Pre-records per-layer Metal 4 bridge command buffers (`StreamRecordedM1`: `prolog_to_moe0`, `bridge_allhit`, `phase_c_hit`, `phase_c_nohit`, `miss_up_relu`, `bridge_post_miss`, `tail_*`) for `M = 1` streaming decode.
   - On `>= 48 GiB` Apple Silicon where the full GGUF fits the Metal working set (`should_stream_moe_gguf == false`), `NemoChonkMetal` zero-copy imports all 3D expert tensors from `<model>.qsc`, captures full-step `RecordedCmd` graphs, and auto-discovers inline or sibling `mtp-*.gguf` depth-3 speculative decoding.

---

## 2. Measured Benchmarks on 16 GiB Apple M4 Mac Mini

Host: **Apple M4 Mac Mini (`16.0 GiB` UMA, `11.84 GiB` Metal 4 working set, internal Apple NVMe SSD, macOS 26.6.2)**, `--ctx 8192 --chunk 512`, `kv=fp8_ds_mla`:

| Checkpoint (`Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF`) | Quality (`KL` / `GSM8K`) | Disk (`.gguf` + `.moe.qsc`) | Pinned Trunk + Wired Pool | Total Metal Alloc | Warm Load | `PP128` / `PP512` | Warm `TG64` / `TG128` | Live HTTP SSE (`serve`) | Swapouts |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `26.8G-DMix-IQ2_XXS.gguf` | `0.127` / `95.0%` | `24.92` + `2.78 GiB` | `2.78` + `6.78 GiB` (`4,444` slots = `31.0%`) | `10.10 GiB` | `4.07 s` | `46.6` / `105.5 tok/s` | `13.5` (`90.7%` hit) / `11.4 tok/s` (`84.4%` hit) | `8.0–9.8+ tok/s` | `0` |
| `30.7G-DMix-Q2_K.gguf` *(48 GB Mac tier)* | `0.0924` / `96.5%` | `28.21` + `3.35 GiB` | `3.35` + `6.21 GiB` (`3,617` slots = `25.2%`) | `10.10 GiB` | `3.67 s` | `35.5` / `88.0 tok/s` | `11.7` / `10.5 tok/s` (`81.4%` hit) | `6.2–8.5 tok/s` | `0` |
