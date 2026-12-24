# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on multi-GPU RTX 3090 (Ampere)

`NemoChonkCuda` supports **TP=1** (96 GB RTX PRO 6000 `sm_120a` / DGX Spark) and **TP=2 / TP=4** (Ampere `sm_86` RTX 3090 / A6000 and Blackwell). The native consolidated HF directory is ~`51.9 GiB` of weights, so on 24 GB cards use **4× RTX 3090 at `--tp 4`** (~15–17 GiB/card). 2× RTX 3090 does not have enough VRAM for the consolidated checkpoint; use 2× A6000 (48 GB) or 2× RTX 5090 (32 GB) for `--tp 2`. GGUF Shortcut-MoE streaming checkpoints remain Apple Silicon Metal only.

Design & attribution: [`docs/superpowers/specs/2026-12-24-nemochonk-tp4-rtx3090-design.md`](../../docs/superpowers/specs/2026-12-24-nemochonk-tp4-rtx3090-design.md).

## 1. Build

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  -p lunatic-local --bin lunatic-local --bin perf_nemochonk
```

Use `CUDA_SM=sm_120a` for Blackwell multi-GPU builds (the default dual-target build also embeds `sm_86`).

## 2. Memory Check & Launch (4× RTX 3090, `TP=4`)

```bash
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --tp 4
./target/release/lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 --port 8080 --ctx 32768 --chunk 1024 --tp 4 --devices 0,1,2,3
```

For 2× A6000 / 2× RTX 5090 use `--tp 2 --devices 0,1` (and a context/chunk that fits each card). The TP split:
- GDP attention heads, DSA query heads, dense/shared FFN and MoE `moe_expert_hidden_dim` are tensor-parallel across ranks (expert `w1` rows / `w2` packed columns split).
- MQA KV/indexer caches (`1` KV head), `tok_embeddings`, `lm_head`, router `gate_and_down`, `routed_expert_up_proj` and MTP fusion remain replicated so every rank computes identical tokens/logits; no host token broadcast is needed.
- All sublayer reductions use exact BF16 AllReduce rings (no NCCL); each rank's GEMM partial is BF16 before reduction, so TP logits differ slightly from TP=1 (standard BF16 TP rounding).

## 3. Direct Benchmark / Parity

```bash
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 32768 --chunk 1024 --tp 4 --devices 0,1,2,3 \
  --pp 1024 --n-gen 64 --verify-parity
```

`--verify-parity` compares greedy depth-3 MTP output against plain `M=1` on the same TP group (tokens match under TP; MTP vs plain parity is exact for a fixed TP configuration).

## 3.1 Speed tuning & precision knobs

- **Vocabulary-parallel LM head (TP default):** each rank stores and scans `1/n_ranks` of the `262,144 x 3072` `output.weight` rows and the ranks exchange per-row `(best logit, token)` packets (`tp{2,4}_vocab_argmax_reduce`; sampled rows use the exact distributed top-k sampler). Saves ~0.6 GiB/rank and ~0.8 ms per decode step vs the replicated head. `eval_logits` (decision surfaces) gathers the slices through the coordinator.
- **Sharded shared experts + fused AllReduce (TP default):** the shared FFN is split across ranks and its partial is reduced together with the routed latent in ONE `[m, dim + latent]` AllReduce for decode/verify rows (`m <= 64`, zero-copy at `m = 1`) or two separate collectives for wide prefill rows. `LUNATIC_NEMO_TP_REPLICATE_SHARED=1` keeps the shared experts replicated instead (~3% faster prefill, ~7% slower decode, +0.5 GiB/rank).
- **Sequence-sharded DSA indexer + cross-rank top-k (TP, Ampere):** for decode/verify rows each rank scores only its `1/n_ranks` slice of the FP8 index cache (`nc_dsa_indexer_scores_u16_h4`, one 128-key tile shared across up to 4 query rows), runs an exact radix top-K in the gather kernel (ties by ascending index) and all ranks merge the sorted lists into the identical global top-2048 with a merge-path kernel (`LUNATIC_NO_DSA_SHARD=1` reverts to the replicated 64-SM histogram pipeline). Verify time at 128K: `13.8 -> 9.1 ms`; at 1M: `21.4 -> 10.2 ms`.
- **1024-thread wide-residual kernel (`nc_wide_write_read_rmsnorm_w`, `dim <= 4096`):** the single-CTA decode row was latency-bound at ~24 us per launch; 4x the threads cut it to ~9 us (73 launches/step).
- **BF16 `m = 1` GEMV (`ink2_bf16_gemv_m1`) for the router `gate_and_down`:** ~2x the bandwidth of the padded 16-row HMMA tile.
- **MXFP8 warp GEMV (`nc_mxfp8_gemv_rows`) for high split-K projections:** matrices whose 128-row HMMA tile needs `>= 8` split-K planes (shared `w2`, DSA `wo`, `k = 1024`) stream through a one-row-per-warp GEMV with SIMD `E4M3x2 -> F16x2` conversion instead (`LUNATIC_NO_NCGEMV=1` reverts).
- **Local-head TC DSA MQA (default):** TP2/TP4 split DSA Q heads and pad local heads to the 16-row BF16 Tensor-Core kernel; long-context decode uses 32 split-K CTAs (`LUNATIC_NO_MQA_SPLITK=1` / `LUNATIC_SCALAR_MQA=1` opt out).
- **`GDP` recurrence (`nc_gdp_h3_recur_s32`, TP):** low-latency 32-way V-sliced 8-register-state kernel (also the fastest prefill variant at TP4 with 6 local heads).
- **Large-prefill AllReduce DMA (default):** payloads `>= 65,536` elements use the Copy-Engine DMA bulk path; small decode/verify payloads stay on exact single-CTA BF16 DirectPush. `LUNATIC_NEMO_TP_PUSH=1` forces exact BF16 push everywhere (32K cold prefill `1,730` vs `2,428 tok/s`).
- `serve` defaults TP chunks to `4096` (`ctx <= 64K`), `2048` (`<= 128K`) and `1024` above; `perf_nemochonk` defaults to `2048` when `--tp > 1`.

## 4. Measured TP=4 on 4× RTX 3090 (PCIe, no P2P), MTP depth-3, `fp8_ds_mla` KV

Decode after this round (previous build in parentheses):

| Metric | 4K ctx | 128K active | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|
| Plain `M=1` decode | **210–213 tok/s** (138) | **152–158 tok/s** (107) | — | — | — |
| MTP decode (`tok/s`, 1.4–2.0 tok/verify) | 205 | **147–168** (142) | **177** (142) | **151** (116) | **150** (109) |
| MTP verify time per round | 7.4 ms (11) | **9.1–9.4 ms** (13.8) | 10.0 | 9.3 | **10.2 ms** (21.4) |
| Warm append-hit TTFT | — | 61–75 ms (87) | 75 | 93 | **110 ms** (120) |

Cold prefill (`--agentic-bench`, chunk 2048): 16K **2,539 tok/s**, 32K **2,489**, 64K **2,218**, 128K **1,935 tok/s** (unchanged from the previous build; replicate the shared experts for ~+3%).

Active-context run: `14.4 GiB` weights/rank, `22.6 / 23.6 GiB` VRAM at `--ctx 1048576`.
