# Nemotron 3.5 Transcribe 30B-A4B on Apple Silicon Metal — Optimization Pass (2026-12-26)

## Intent

Push Apple Silicon Metal performance of `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` across all three GPU stages — 52L `NemotronHGpu` `IQ4_NL` decode/MTP verify (~48% of wall time), 52L `NemotronHGpu` prefill (~44%), and 63L `PeeGpu` audio encoder (~7%) — using a strict **measure-first** approach on Apple M4 (`macOS 26`, Metal 4), keeping only changes that show measurable speedups on exact 30B shapes while preserving bit/numerical parity and `BAT = 100.0`.

## Approaches

1. **Measure-first Metal kernel & dispatch optimization across all three stages (chosen):**
   - Add an `#[ignore]` M4 microbenchmark suite covering exact 30B shapes: full 63-layer PEE (`126f` / `322f`), `IQ4_NL` dense & MoE `M=1` / `M=4` decode + BF16 LM head (`131072×2688`), and `IQ4_NL` dense & grouped MoE prefill (`196` / `392` tokens).
   - Optimize each stage against measured baseline timings and keep only verified wins:
     - **Bucket 1 — LLM `IQ4_NL` decode & MTP verify:** enable `Canonical::Iq4Nl` in `misc_two_rows` (`nemotron_h_gpu.rs:305,514`), add K-tiled SLM caching for `IQ4_NL` (`FMT == 1u`) in `gemv_id_misc.metal` when `M >= 2` spills `K_WORDS_HALF`/`K_WORDS_I8` (`K = 2688 / 3712 / 4096` at `M = 4`), and test BF16 LM head bandwidth (`Q4_OP_GEMV_BF16`) at `M = 1` & `M = 4`.
     - **Bucket 2 — LLM prefill (`qwen4_mm.metal` + `nemotron_h_moe_mm.metal`):** benchmark `mm_tile` candidates (`64×64` direct MPP vs `64×128` / `128×64` / `128×128`, including extending `USE_DIRECT_MPP` if faster), and optimize `nemotron_h_moe_mm.metal` (`IQ4_NL` `pair_tab` `half2` unpack, bank-conflict-free `STRIDE_H = 36`, and Metal 4 `HAS_MPP_MATMUL` / M5 NAX path matching `qwen4_moe_mm.metal`).
     - **Bucket 3 — 63L PEE encoder:** benchmark `pee_mm_layout()` tile sizes on `126f` & `322f`, vectorize `nemotron_pee_ops.metal` (`half4`/`float4`), and evaluate `pee_attn_d128.metal` & PEE fusion/tile wins on the full 63L exact-shape encoder.
2. **PEE-only tuning:** rejected because PEE is ~7% of total transcribe latency while 92%+ is in `NemotronHGpu`.
3. **Lossy weight re-quantization / algorithmic shortcuts (e.g. approximate LM head or skipping layers):** rejected; all changes must keep exact greedy parity and `BAT = 100.0`.

## Constraints & Verification

- Keep `BAT = 100.0` (`eval_logits_batch` invariants in `nemotron_h.rs`), exact `MTP == plain` greedy parity, `nemotron_pee_ops` (7/7), `nemotron_transcribe_gpu` (4/4), `nemotron_h` (7/7), `gemv_id_misc_all_formats`, and `qwen4_mm` / `qwen4_mm_nax` tests green.
- Every kept optimization must show a measured speedup on this Apple M4 (`macOS 26.6.2`); revert anything flat or slower.
- Keep Linux Vulkan GLSL validation (`cargo check --workspace --tests --locked --features metal`) green.
