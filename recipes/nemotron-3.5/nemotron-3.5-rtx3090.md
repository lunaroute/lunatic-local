# NVIDIA Nemotron 3 / 3.5 Hybrid & Nemotron-3.5-Decision-8B on `1×` RTX 3090 (`sm_86`, Zero `cuBLAS`)

100% native zero-`cuBLAS` / zero-`NCCL` CUDA (`sm_86` + `sm_120a`) inference for the complete NVIDIA Nemotron 3 / 3.5 model family in `lunatic-local`:

- **`NemotronHCuda`** (`crates/cuda/src/nemotron_h.rs` + `crates/cuda/cu/nemotron_h.cu`): Full `nemotron_h` (dense) and `nemotron_h_moe` (MoE + LatentMoE) hybrid Mamba-2 + NoPE GQA + `ReLU²` FFN/MoE runtime with:
  - **Tensor-Core `BF16` Chunked SSD Mamba-2 Prefill (`L = 64`, `N = 128`, `P ∈ {64, 80}`):** 3-kernel `HMMA.16816.F32.BF16` Structured State Space Duality (`nh_ssd_chunk_states_bf16`, `nh_ssd_state_pass_f32`, `nh_ssd_chunk_output_{p64,p80}_bf16`) matching FP32 sequential scan at `cos = 0.999999` with full FP32 exponent dynamic range (`E8M7`, zero overflow), `STACK:0 LOCAL:0`, and `0` `racecheck` hazards (`+43%` prefill throughput on Nano-4B!).
  - **4-Bank Rollbackable Mamba-2 Ring + Full CUDA Graphs:** Zero-copy `O(1)` bank commit/rollback for `M = 1..4` decode & verification across both inline (`blk.*.nextn.*`) and external (`--mtp`) Multi-Token Prediction heads plus lossless `ShadowBurst` suffix drafting.
  - **Causal NoPE Tensor-Core FlashAttention-2 + Split-K FlashDecoding:** `nh_attn_nope_prefill_tc_d128` (`BQ = 64, BK = 32`, supporting 2-span segmented suffix batching for `eval_logits_batch`) and `nh_attn_nope_decode_{part,reduce_q8}` for `M = 1..4`.
  - **Specialized `Q5_0` & `IQ4_NL` CUDA Kernels:** Branchless SWAR `qsc_q5_0_pack4` / `qsc_q5_0_sub32`, `qsc_gemv_{q5_0,iq4nl}_2r_m{2,3,4}_pf`, `qsc_gemm_imma32_q5_0_128x128`, 32-row/CTA `nh_moe_up_relu2_*_m1`, and bit-aligned 8-lane `qsc_moe_w2_*_{m1_8l,o1_8l_lpt}` across all 23 GGUF quant formats.
  - **2-Slot GPU Prefix Cache & Segmented `eval_logits_batch`:** Single-sweep multi-question scoring sharing one prefix checkpoint (`dst_mode = 4` read-only Mamba-2 state) for `/v1/decisions` and `/v1/systemone`.
- **`NemotronDecisionCuda`** (`crates/cuda/src/nemotron_decision.rs` + `crates/cuda/cu/nemotron_decision.cu`): Dedicated 34-layer `mistral3` bidirectional encoder (`Nemotron-3.5-Decision-8B`) with:
  - **Bit-Exact Batch-Invariance (`BAT_diff = 0.0000000` from `Q = 1` to `Q = 16`):** `QscLinear::launch_prequant_bat_invariant` enforces strictly `(N, K)`-only deterministic Split-K reduction (`qsc_splitk_reduce_f32`) independent of batch size `M`.
  - **Bidirectional Multi-Segment Tensor-Core FlashAttention-2 (`nd_seg_fa_hmma_d128`, `BQ = 64, BK = 32, D = 128`):** Zero cross-segment attention leakage + fused YaRN Normal RoPE with Llama-4 logarithmic Q scaling (`nd_rope_qk_f16`).
  - **Decision-Only HTTP Surface:** Advertises `surfaces: ["decisions", "systemone"]` on `/v1/models` and serves `/v1/decisions` & `/v1/systemone` natively in `lunatic-local serve`.

---

## Hardware & Environment

- **GPU:** `1× NVIDIA GeForce RTX 3090` (`sm_86`, 24 GiB GDDR6X, 936 GB/s, PCIe Gen4 x16, GPU 2)
- **Driver / Toolkit:** NVIDIA `620.70.10`, CUDA `13.5`, zero `libcublas` / zero `libnccl` / zero linked `libcuda` (`dlopen("libcuda.so.1")`)
- **Verification:** `compute-sanitizer --tool racecheck` **0 hazards**, `cuobjdump -res-usage` **`STACK:0 LOCAL:0`** on all hot kernels, CPU F32 oracle parity verified on all 3 model architectures.

---

## Verified Benchmarks (`1×` RTX 3090 `sm_86`)

### 1. Nemotron 3 / 3.5 Hybrid LLMs (`perf_nemotron`)

| Model & Quant | Arch / Layers | VRAM | Load | `pp512` (t/s) | `pp2048` (t/s) | `tg128` Plain `M=1` | `tg128` Spec (MTP + Burst) | CPU Oracle Parity (`n=8`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Nemotron-3.5-Lightning-30B-A3B** (`IQ4_XS` + inline `Q4_0` MTP) | `nemotron_h_moe` 52L (23M / 6A / 23E, 128E top-6) | **18.23 GiB** (`17.51` no-MTP) | **5.5 s** | **3,883.4 t/s** (`131.8 ms`) | **3,863.7 t/s** (`530.1 ms`) | **242.74 t/s** (`4.12 ms/tok`) | **309–373 t/s** (real chat/code/JSON, `72–82%` acc) / **510.72 t/s** (`1.96 ms/tok` echo) | Trunk `cos=0.998994` (`top1=1050/1050`); Ext `Q8_0` MTP `cos=0.998316` (`top1=1043/1043`) |
| **Nemotron-3.5-Lightning-30B-A3B** (`IQ4_XS` + ext `--mtp Q8_0`) | `nemotron_h_moe` 52L + external `Q8_0` MTP | **18.85 GiB** | **5.6 s** | **3,813.0 t/s** (`134.3 ms`) | — | **242.74 t/s** | **309.4 / 328.4 / 371.5 t/s** (math / Python / JSON) / **510.72 t/s** echo | External `Q8_0` MTP `cos=0.998316` (`top1=1043/1043`) |
| **Nemotron-3.5-Transcribe-30B-A4B** (`IQ4_NL` + inline MTP) | `nemotron_h_moe` 52L (23M / 6A / 23E, `Q8_0` dense) | **19.11 GiB** | **6.0 s** | **3,807.1 t/s** (`134.5 ms`) | **3,825.4 t/s** (`535.4 ms`) | **196.40 t/s** (`5.09 ms/tok`) | **280.6–330.3 t/s** (`1.43–1.69×`, **3/3 exact 128/128**!) / **464.52 t/s** echo | Trunk `cos=0.999999` (`top1=1050/1050`); Inline MTP `cos=0.999998` (`top1=1294/1294`) |
| **Nemotron-3-Nano-4B** (`Q4_K_M`, `Q5_0`+`Q4_K`+`Q6_K`) | `nemotron_h` 42L (21M / 4A / 17D, `P=80`) | **3.40 GiB** | **2.1 s** | **8,313.9 t/s** (`61.6 ms`) | **8,082.0 t/s** (`253.4 ms`) | **243.8–250.2 t/s** (`4.00 ms/tok`) | **456.56 t/s** (`2.19 ms/tok`, ShadowBurst) | Trunk `cos=0.999850` (`top1=1050/1050`); Segmented `eval_logits_batch` `cos=0.999860` |

**Optimization progression (`Nemotron-3-Nano-4B` `Q4_K_M` on `1×` RTX 3090):**
- Initial baseline (generic `Q5_0` fallback + sequential FP32 SSM scan): `pp512 = 3,030.0 t/s` (`169.0 ms`), `tg128 = 165.4 t/s`.
- + Branchless SWAR `Q5_0` `qsc_gemv_q5_0_m1` & `qsc_gemm_imma32_q5_0_128x128`: `pp512 = 5,681.3 t/s` (`+87.5%`), `tg128 = 223.8 t/s` (`+35.3%`).
- + Tensor-Core `BF16` Chunked SSD (`nh_ssd_*_bf16`) + `qsc_gemv_q5_0_2r_m{2,3,4}_pf`: **`pp512 = 8,313.9 t/s` (`2.74×` total speedup)**, **`tg128 = 243.8–250.2 t/s` plain / `456.6 t/s` ShadowBurst**!

### 2. Nemotron-3.5-Decision-8B (`Q4_K_M`, Live `lunatic-local serve` `/v1/decisions` & `/v1/systemone`)

- **Ampere Lossless `BF16` `HMMA.16816` (`sm_86`/`sm_89`):** When VRAM headroom permits (`bf16_bytes + 2 GiB < free_vram`; `LUNATIC_NO_ND_BF16=1` / `LUNATIC_NO_DECIDER_BF16=1` opts out to `QscLinear` `Q4_K_M` at `4.61 GiB`), `NemotronDecisionCuda` dequantizes weights once at load into lossless `BF16` (`14.06 GiB` VRAM, `7.2 s` load) and dispatches 3-stage XOR-swizzled `cp.async` `pplx_gemm_hmma_bf16_{64x128,128x128_gm2,128x128}` (`2 CTAs/SM`, `0` spills, `split_k = 1`, zero `qsc_splitk_reduce_f32` overhead) with fused `pplx_res_add_rmsnorm_bf16` and final-layer `prune_last`.
- **CPU F32 Oracle Parity (`real_nemotron_decision_8b_cuda_vs_cpu_and_bat_invariance`):** `logits[0..16] cos = 0.999996`, `max_err = 0.0246` (vs `0.999960` / `0.0566` on `Q4_K_M` `IMMA32`), exact top choice match, and **`BAT = 0.00000000`** across `Q = 1..N`.
- **Opt-in `LUNATIC_ND_W8A8=1` (`7.2 GiB` VRAM):** Folded-norm `W8A8` `IMMA.16832` (`BAT = 0.00000000`) runs `1Q 30.2 ms`, `3Q 61.5 ms`, `Q=8 709.7 ms` (`2.74×` vs baseline), `Q=4 1,957.2 ms` (`2.43×`), `state_sees_no_questions` `Q=8 161.6 ms`, with `cos = 0.9974` vs CPU FP32 oracle (kept opt-in so the default stays lossless `cos = 0.999996`).
- **Live HTTP `/v1/systemone` & `/v1/decisions` Medians (`1×` RTX 3090, `BF16 HMMA` vs `Q4_K_M` `IMMA32`):**

| Workload | `Q4_K_M` `IMMA32` (`LUNATIC_NO_ND_BF16=1`) | **Lossless `BF16 HMMA`** | `state_sees_no_questions` (`BF16 HMMA`) | `BAT` vs `Q=1` |
|---|---:|---:|---:|---:|
| `1Q` short `noul` | `58.73 ms` | **`54.36 ms`** | `55.34 ms` | **`0.00000000`** |
| `3Q` ticket (`noul`+`choice`+`score`) | `136.46 ms` | **`102.20 ms`** (`1.34×`) | **`90.20 ms`** | **`0.00000000`** |
| `/v1/decisions` 2Q PR check | `92.97 ms` | **`90.12 ms`** | **`87.33 ms`** | **`0.00000000`** |
| `Q=8` `noul` (~570-tok ticket, ~5.3K tok) | `1,946.18 ms` | **`1,304.56 ms`** (`1.49×`) | **`283.41 ms`** | **`0.00000000`** |
| `Q=4` `noul` (long state, ~13K tok) | `4,763.47 ms` | **`3,343.30 ms`** (`1.42×`) | **`880.11 ms`** | **`0.00000000`** |

### 3. Live End-to-End HTTP Serving Summary (`lunatic-local serve`, `1×` RTX 3090)

| Model | `/v1/chat/completions` (32 tok) | `/v1/messages` (24 tok) | `/v1/decisions` (2 Qs, warm) | `/v1/systemone` (2 Qs) |
|---|---:|---:|---:|---:|
| **Nemotron-3.5-Lightning-30B-A3B (`IQ4_XS`)** | **128.2 ms** | **102.7 ms** | **129.0 ms** (`dup=0.983`, `refund=0.998`) | Supported |
| **Nemotron-3-Nano-4B (`Q4_K_M`)** | **124.8 ms** | **99.0 ms** | **31.4 ms** (`128` cached tok, `refund=0.998`) | Supported |
| **Nemotron-3.5-Decision-8B (`Q4_K_M`)** | *(decision-only)* | *(decision-only)* | **89.9 ms** (`dup=0.999`, `refund=0.999`) | **86.3 ms** (`Paris=0.999`) |

---

## Quick Start

```bash
# Build native dual-arch (sm_120a + sm_86) zero-cuBLAS CUDA binaries
cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_nemotron

# 1. Benchmark Nemotron-3.5-Lightning-30B-A3B (with inline or external MTP)
./target/release/perf_nemotron \
  --model /path/to/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf \
  --device 0 --pp 512 --n-gen 128

# 2. Serve Nemotron-3.5-Lightning-30B-A3B or Nemotron-3-Nano-4B (OpenAI + Anthropic + Decisions)
./target/release/lunatic-local serve /path/to/NVIDIA-Nemotron3-Nano-4B-Q4_K_M.gguf --port 8080

# 3. Serve Nemotron-3.5-Decision-8B (/v1/decisions + /v1/systemone, BAT-invariant)
./target/release/lunatic-local serve /path/to/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf --port 8081

# 4. Run CUDA kernel & SSD parity tests (skips gracefully without GPU in CI)
cargo test --release -p cuda --no-default-features --features cuda --test nemotron_cuda_parity -- --test-threads=1
```

### Runtime Environment Toggles

| Variable | Effect |
|---|---|
| `NH_NO_SSD=1` | Bypass Tensor-Core `BF16` Chunked SSD prefill and use FP32 sequential scan (for A/B debugging) |
| `NH_NO_GRAPH=1` | Disable CUDA Graph capture on `NemotronHCuda` decode/verify/MTP loops |
| `LUNATIC_CUDA_DEVICE=N` | Select CUDA GPU ordinal `N` for tests & CLI |
