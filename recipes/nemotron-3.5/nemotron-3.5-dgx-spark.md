# NVIDIA Nemotron 3.5 Hybrid (`nemotron_h_moe`, NVFP4) on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA)

Native zero-`cuBLAS` CUDA inference for **NVIDIA Nemotron-3.5-Lightning-30B-A3B** (`ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF`, `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf` + `mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf`, 52L hybrid: 23 Mamba-2 SSD + 6 NoPE GQA + 23 ReLU² MoE 128E top-6) on **NVIDIA DGX Spark (`GB10`)** (`sm_121a`, 48 SMs, 128 GB unified LPDDR5x).

## Hardware & Build

- **Host:** `1× NVIDIA GB10` (`aarch64-unknown-linux-gnu`, `sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills in `qsc_gemm_imma.cu`).
- **Build:**
  ```bash
  cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_nemotron
  ```

## Download & Serve

```bash
hf download ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF \
  --include "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf" \
  --include "mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf" \
  --local-dir models/Nemotron-3.5-Lightning-30B-A3B-NVFP4

./target/release/lunatic-local serve \
  models/Nemotron-3.5-Lightning-30B-A3B-NVFP4/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf \
  --ctx 32768 --port 8080
```

## Measured Benchmarks (`1× NVIDIA GB10`, `TP=1`, zero env flags)

| Workload | Before GB10 Tuning | Tuned (`sm_121a`) | Gain | Notes |
|---|---:|---:|---:|---|
| **`pp512`** | `1,948.5 tok/s` (`262.8 ms`) | **`2,837.1 tok/s`** (`180.5 ms`) | **`+46%`** | `21.5 GiB` UMA (w/ Q8_0 MTP) |
| **`pp4096`** (`--no-mtp`) | `1,975.9 tok/s` (`2,073 ms`) | **`4,713–4,738 tok/s`** (`865–869 ms`) | **`2.40×` (+140%)** | `BM=128` `nh_moe_up_relu2_nvfp4_sm120` + `qsc_moe_w2_nvfp4_sm120` |
| **`pp32768`** (`--no-mtp`) | — | **`4,473–4,493 tok/s`** (`7.29–7.33 s`) | — | Linear Mamba-2 SSD holds 95% of 4K prefill rate at 32K (`18.9 GiB` UMA) |
| **`tg128 @ 4K` plain** (`--no-mtp`) | `54.27 tok/s` (`18.43 ms/tok`) | **`58.45 tok/s`** (`17.11 ms/tok`) | **`+8%`** | GQA-shared vectorized `nh_attn_nope_decode_gqa_part_d128` (`NH_SPLIT_K=24`) |
| **`tg32 @ 32K` plain** (`--no-mtp`) | `32.65 tok/s` (`30.62 ms/tok`) | **`51.69 tok/s`** (`19.35 ms/tok`) | **`+58%`** | `16×` less KV DRAM traffic + `32×` fewer barriers (`-11.3 ms/tok`!) |
| **`tg128` MTP-Q8_0 + Burst** (math / code / JSON) | `88.5 / 93.7 / 106.4 tok/s` | **`86.7–90.7 / 92.0–92.8 / 106.6–107.6 tok/s`** | **`1.5–1.81×` vs plain** | **128/128 × 3 exact greedy parity** (`148.8 tok/s` echo) |

## Key `sm_121a` Optimizations

- **`BM = 128` ungated `ReLU²` NVFP4 MoE prefill (`nh_moe_up_relu2_nvfp4_sm120`):** Replaces the scalar DP4A `nt_moe_up_relu2_nvfp4_batch` (`20.5 ms/layer`) with a `256`-thread `OMMA.SF.16864` Tensor-Core kernel (`98` regs, `0` spills) reading pre-quantized `x_nvfp4` staged in unused `d_moe_part` (`0` extra VRAM).
- **`BM = 128` `w2` NVFP4 MoE prefill (`qsc_quant_mid_q8_to_nvfp4_sm120` + `qsc_moe_w2_nvfp4_sm120`):** Replaces `qsc_moe_w2_nvfp4_hmma` (`12.4 ms/layer`) with the in-place per-`pid` NVFP4 pre-quantizer (extended to `inter <= 4096`, covering both 30B Lightning `1856` and 120B Super `2688`) + `BM = 128` `qsc_moe_w2_nvfp4_sm120`. `LUNATIC_NO_SM120_NVFP4=1` opts out.
- **GQA-shared vectorized Split-K NoPE decode attention (`nh_attn_nope_decode_gqa_part_d128`, `NH_SPLIT_K = 24`):** Stages 16 keys of K/V once per KV head via `uint4` loads (1 barrier / 16 keys) and reduces all `gqa <= 16` Q heads in warp registers — `16×` less KV traffic and `32×` fewer barriers, lifting `32K` decode from `32.65` to **`51.69 tok/s` (`+58%`)** and `4K` decode from `54.27` to **`58.45 tok/s` (`+8%`)**.
- **Pre-repacked `NVFP4` dense linears + `d_splitk` scratch:** `enable_nvfp4_rep_sm120` repacks every NVFP4 dense projection in trunk and MTP layers (`w_sh_up`, `w_sh_dn`, `w_lat_down`, `w_lat_up`, etc.).
- **UMA memory accounting (`Context::memory_for_slots()`):** Keeps the 2 GPU prefix slots active on GB10 even when Linux page cache is warm, and reports true UMA residency.

## Verification Commands

```bash
./target/release/perf_nemotron --model models/Nemotron-3.5-Lightning-30B-A3B-NVFP4/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf --ctx 8192 --pp 4096 --n-gen 128 --no-mtp
./target/release/perf_nemotron --model models/Nemotron-3.5-Lightning-30B-A3B-NVFP4/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4.gguf --mtp models/Nemotron-3.5-Lightning-30B-A3B-NVFP4/mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q8_0.gguf --ctx 8192 --pp 512 --n-gen 128 --verify-mtp-parity
cargo test --release --locked --no-default-features --features cuda -p cuda --test nemotron_cuda_parity --test qsc_parity -- --test-threads=1
```

---

## Nemotron-3.5-Decision-8B-NVFP4 (`mistral3` bidirectional encoder) on DGX Spark (`GB10`)

`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (34L `E=4096, 32H/8KV×128D`, mixed `NVFP4` + `F8_E4M3 → Q8_0`, 256 labels) runs through `cuda::NemotronDecisionCuda` (`crates/cuda/src/nemotron_decision.rs` + `crates/cuda/cu/nemotron_decision.cu`):

- **Blackwell `QMMA.SF.16832` (`MXFP8`) on all 204 projections:** at load, `Q8_0` weights repack via `enable_mxfp8_q8_sm120` and `NVFP4` weights pre-unpack once via `enable_nvfp4_mxfp8_sm120` (`14.9 GiB` VRAM, `LUNATIC_NO_ND_MXFP8=1` opts out). Fixed `split_k = 1` across every projection preserves exact **`BAT = 0.00000000`** batch invariance (`Q = 1` vs `Q = 3` and `Q = 1` vs `Q = 8` measured bit-for-bit identical).
- **Fused BF16 / MXFP8 pipeline & `prune_last`:** shares `pplx_embed_lookup`, `pplx_res_add_rmsnorm_mxfp8` (with BF16 intra-forward `d_h`, `LUNATIC_NO_BF16_H=1` opt-out), fused `[2*n_ff, e]` `w_gate_up` + `pplx_swiglu_bf16_mxfp8`, BF16 `d_sub`/`d_q`/`d_k`/`d_v`, direct BF16 `nd_seg_fa_hmma_d128`, and final-layer readout pruning (`LUNATIC_NO_ND_PRUNE_LAST=1` opt-out).

Measured over loopback HTTP `/v1/systemone` on `1× NVIDIA GB10`:

| Workload | Before (`IMMA32` Split-K) | Tuned (`MXFP8` + `BF16 d_h` + `prune_last`) | `state_sees_no_questions` | Gain (default) |
|---|---:|---:|---:|---:|
| `1Q` short `noul` (141 tok) | `124.8 ms` | **`48.6 ms`** | **`48.0 ms`** | **`2.57×`** |
| `3Q` ticket (560 / 362 tok) | `360.1 ms` | **`81.9 ms`** | **`57.1 ms`** | **`4.40×`** |
| `Q=8` over 570t state (5,264 / 1,211 tok) | `3,302.3 ms` (`1,594 tok/s`) | **`675.7 ms` (`7,791 tok/s`)** | **`177.7 ms`** | **`4.89×`** |
| `Q=4` over 3Kt state (13,036 / 3,499 tok) | `13,429.1 ms` (`970 tok/s`) | **`1,876.6 ms` (`6,947 tok/s`)** | **`522.4 ms`** | **`7.16×`** |
| `BAT(1 vs 3)` & `BAT(1 vs 8)` | `0.00000000` | **`0.00000000`** | **`0.00000000`** | exact |
