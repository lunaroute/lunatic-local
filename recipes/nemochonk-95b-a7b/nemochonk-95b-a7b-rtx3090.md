# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on multi-GPU RTX 3090 (Ampere)

`NemoChonkCuda` supports **TP=1** (96 GB RTX PRO 6000 `sm_120a` / DGX Spark) and **TP=2 / TP=4** (Ampere `sm_86` RTX 3090 / A6000 and Blackwell). The native consolidated HF directory is ~`51.9 GiB` of weights, so on 24 GB cards use **4× RTX 3090 at `--tp 4`** (~15–17 GiB/card). 2× RTX 3090 does not have enough VRAM for the consolidated checkpoint; use 2× A6000 (48 GB) or 2× RTX 5090 (32 GB) for `--tp 2`, or the GGUF quants below (~13–20 GiB/card on 2× RTX 3090). GGUF checkpoints run resident from their `.qsc` sidecar on CUDA (`--tp 1|2|4`, section 5); only NVMe expert streaming (`.moe.qsc` / `.moe.prof`) stays Apple Silicon Metal + integrated-Vulkan UMA.

Design & attribution: [`docs/superpowers/specs/2026-12-24-nemochonk-tp4-rtx3090-design.md`](../../docs/superpowers/specs/2026-12-24-nemochonk-tp4-rtx3090-design.md) (TP=2/4 engine), [`docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md`](../../docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md) (short/long-context measurements + sharded DSA top-K fix), [`docs/superpowers/specs/2026-12-25-nemochonk-gguf-cuda-rtx3090-design.md`](../../docs/superpowers/specs/2026-12-25-nemochonk-gguf-cuda-rtx3090-design.md) (CUDA GGUF).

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

## 4.1 Re-measured short & long context on 4× RTX 3090 (2026-12-25)

Host: `4× NVIDIA GeForce RTX 3090` (`24 GB`, `sm_86`, `936 GB/s`, `NODE` PCIe topology, no P2P/NVLink),
AMD EPYC 7262, driver `620.70.10`, CUDA `13.5`, `fp8_ds_mla` KV, checkpoint
`mistralai/NemoChonk-Nano-95B-A7B-Preview` (consolidated `59.0 GiB`, `13.91 GiB` weights/rank plain /
`14.36 GiB` with MTP, load `31–36 s`). Commands: `perf_nemochonk --tp 4 --devices 0,1,2,3` with
`--pp 1024|4096`, `--agentic-bench 16384,32768,131072 --n-gen 64`, `--maxctx-bench 131072,...,1048576 --n-gen 128`.

**Short context (`--ctx 8192 --chunk 1024`):**

| Workload | Result |
|---|---|
| Prefill `pp1024` | **`2,582 tok/s`** (`0.40 s`) |
| Prefill `pp4096` | **`2,662 tok/s`** (`1.54 s`) |
| Plain `M=1` decode (`tg128`, 4.7 ms/tok) | **`212.0 tok/s`** |
| MTP depth-3 decode (`tg128`, `1.49 tok/verify`) | **`219.5 tok/s`** |

**Long context (`--chunk 2048`, real full prefill, `--agentic-bench`):**

| ctx | Cold prefill | Cold TTFT | Decode plain (`--no-draft`) | Decode MTP depth-3 | Warm append-hit TTFT | Branch-hit TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| `16384` | `2,530 tok/s` | `6.48 s` | `170.2 tok/s` | `163.3 tok/s` (`1.68 tok/verify`) | `77 ms` (`84×`) | `135 ms` |
| `32768` | `2,489 tok/s` | `13.17 s` | `172.0 tok/s` | `158.3 tok/s` (`1.38 tok/verify`) | `83 ms` (`158×`) | `147 ms` |
| `131072` | `1,934 tok/s` (plain `2,065`) | `67.8 s` (`63.5 s`) | `167.3 tok/s` | `159.2 tok/s` (`1.55 tok/verify`) | `98 ms` (`692×`) | `202 ms` |

**Very long active context (`--ctx 1048576 --chunk 1024`, synthetic seeded state, 29-token append):**

| active ctx | Append-hit TTFT (MTP / plain) | Decode MTP depth-3 | Decode plain |
|---:|---:|---:|---:|
| `131072` | `77 ms` / `72 ms` | `181.1 tok/s` (`1.94 tok/verify`) | `168.8 tok/s` |
| `262144` | `75 ms` / `70 ms` | `188.3 tok/s` (`2.07 tok/verify`) | `159.1 tok/s` |
| `524288` | `93 ms` / `86 ms` | `149.5 tok/s` (`1.62 tok/verify`) | `143.4 tok/s` |
| `1048576` | `112 ms` / `103 ms` | `137.7 tok/s` (`1.97 tok/verify`) | `111.2 tok/s` |

VRAM: `14.90 GiB`/card at 8K, `15.91` at 128K (chunk 2048), `21.78` (MTP) / `20.20` (plain) at 1M
(24 GB cards, `23.58 GiB` heap). Long-context retrieval verified: `--niah 16384` and `--niah 131072`
both **PASS** (see section 4.2 for the sharded DSA top-K fix that made 128K retrieval work).
Full method, evidence and invariants: [`docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md`](../../docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md).


### 4.2 TP sharded DSA top-K: causal `valid_len` from the device position

The TP sequence-sharded DSA indexer top-K (`nc_dsa_topk_gather` + `nc_dsa_topk_merge`, active for
`m <= 4` decode/verify rows and `seq_cap >= 8192`) had two bugs in the causal length of each rank's
shard:

1. `valid_len` was `base_pos + 1 - key_offset` unclamped, so at long contexts the radix scan read
   past the rank's local shard (`len` keys) and past `dsa_scores_local`, selecting garbage keys
   (this produced an `illegal address` once workspace layout shifted).
2. `valid_len` was computed on the host and baked into the CUDA-graph-captured `M=1` decode step, so
   every graph replay reused the capture-time value instead of the current position.

`NcDsaTopkGatherArgs` now carries `pos_ptr` (device position) + `shard_len`, and the kernel computes
`valid_len = clamp(pos + 1 - key_offset + r, 0, shard_len)` — graph-replay safe and bounded.
`--niah 131072` passes with the sharded path enabled (it previously only passed with
`LUNATIC_NO_DSA_SHARD=1`). Regression tests: `crates/cuda/tests/dsa_shard_exchange.rs` (4-GPU
gather/merge exchange with the device-position replay path) and
`nemochonk_kernels::dsa_indexer_u16_h4_shard_slice_matches_full_range`.

## 5. GGUF quants on RTX 3090 (`--tp 2` / `--tp 4`)

The `nemochonk` GGUF quants (`Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF`: `DMix-IQ2_XXS`,
`DMix-Q2_K`, `UD-Q2_K_XL`, `UD-IQ3_XXS`, `MXFP4_MOE`) load as **resident `.qsc`** canonical weights on
CUDA — all 23 canonical relayout formats (`IQ2_XXS`, `IQ2_S`, `IQ2_XS`, `Q2_K`, `Q3_K`, `Q4_K`,
`Q4_1`, `Q4_0`, `Q5_K`, `Q5_0`, `Q5_1`, `Q6_K`, `Q8_0`, `IQ3_*`, `IQ4_*`, `IQ1_*`, `NVFP4`,
`MXFP4`, `BF16`/`F16`/`F32`).

| Quant | Weights | Fits |
|---|---:|---|
| `DMix-IQ2_XXS` (`26.8G-DMix-IQ2_XXS.gguf`) | 24.9 GiB | 1× 24 GB (tight) / **2× 3090 `--tp 2`** |
| `DMix-Q2_K` | 28.2 GiB | **2× 3090 `--tp 2`** |
| `UD-Q2_K_XL` | 35.7 GiB | **2× 3090 `--tp 2`** (tight at 8K) |
| `UD-IQ3_XXS` | 38.5 GiB | 2× 3090 `--tp 2` / **4× 3090 `--tp 4`** |
| `MXFP4_MOE` | 49.7 GiB | **4× 3090 `--tp 4`** |

```bash
# First load builds the resident `.qsc` sidecar next to the GGUF (expect ~weights size on disk);
# `info` performs the same build and prints the per-card estimate.
./target/release/lunatic-local info models/NemoChonk-26.8G-DMix-IQ2_XXS.gguf --ctx 32768 --tp 2
./target/release/lunatic-local serve models/NemoChonk-26.8G-DMix-IQ2_XXS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 32768 --tp 2 --devices 0,1
```

### 5.1 How the GGUF layout maps onto the CUDA kernels

- **Pre-activated hyper-connections:** GGUF stores `hc_*_read` / `hc_*_write` as F32
  `sigmoid(read)` / `2*sigmoid(write)` and `hc_*_mix` as a full `3x3` matrix
  (`1 - max_forget*sigmoid(-ret)` on the diagonal). `nc_wide_write_read_rmsnorm(_w)` takes
  `NcWideResArgs.flags = 1|2|4` (pre-activated, F32 buffers, full 3x3 mix) so the update is
  `stream_s' = sum_k mix[s][k]*stream_k + write[s]*update` — exactly the GGUF/llama.cpp math.
- **GDP linear attention:** GGUF `attn_k` / `attn_v` / `ssm_beta` / `ssm_conv1d` are update-major
  (`[u, h, dim]`), `ssm_a.weight` is pre-negated `-exp(A_log)` F32 and `beta = sigmoid(...)`. The
  `nc_gdp_prep_tokens` / `nc_gdp_h3_recur_*` kernels take `flags = 3` (u-major + F32 params) and
  `decay_min` (`nemochonk.ssm.decay_min`), and the `.qsc` GDP projections are uploaded in the same
  u-major order (per-head row ranges for `TP >= 2`).
- **Routed experts:** `ffn_up_exps` / `ffn_down_exps` are flattened 3D `.qsc` tensors sharded on
  `moe_expert_hidden_dim`; the flow mirrors `nemotron_h` — `nt_router_matmul_f32` (F32
  `ffn_gate_inp`) -> `nh_moe_router_topk` (`sigmoid + exp_probs_b.bias`, top-10, normalised,
  `* expert_weights_scale`) -> `ffn_latent_down` -> `qsc_quant_x_q8_1_16` ->
  clamped-`ReLU^2` up (`nh_moe_up_relu2c_*_m1` / `nt_moe_up_relu2c_*_batch`, `clamp_scale = 16`) ->
  `qsc_moe_w2_*` down -> `nc_moe_reduce_rmsnorm`.
- **Stacked projections with mixed formats** (GDP `[q|k|v|gate|alpha|beta]`, DSA `[q|k|v]`, indexer
  `[wk|weights_proj]`): each GGUF tensor becomes its own `QscLinear` (`NemoLinear::QscMulti`) whose
  BF16 output row block is packed by `nc_pack_bf16_rows`.
- **LM head:** vocabulary-parallel row slice of `output.weight` (or the tied `token_embd.weight`),
  F32 logits through `QscLinear` (`mode = 1`) + `q4_argmax_stage1/2` (TP: `tp{2,4}_vocab_argmax_reduce`).

### 5.2 Differences vs the consolidated HF checkpoint

- No MXFP8/MXFP4 native path: activations are quantized to `q8_0` per 16 elements for every `.qsc`
  projection, so logits differ from the f32 CPU oracle by ~1e-3 relative (greedy tokens match).
- `.qsc` weights are resident in VRAM (no NVMe expert streaming on CUDA); `LUNATIC_SLOTS > 1` is rejected.
- External `--draft` / sibling `mtp-*.gguf` depth-3 drafters are loaded when present (the inline
  `blk.{n_trunk}.nextn.*` block is used automatically); drafts are verified by the trunk.

### 5.3 Tests

```bash
CUDA_SM=sm_86 cargo test --release --locked --no-default-features --features cuda \
  -p cuda --test nemochonk_gguf_parity -- --test-threads=1
```

Covers `eval_logits` vs the CPU GGUF reference (pre-activated hyper-connections, update-major GDP,
clamped-`ReLU^2` experts, `MXFP4` / `IQ2_*` / `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` sidecars), greedy
decode parity, prefix-cache extension and `TP=2` vs `TP=1` logits on the synthetic
`write_toy_nemochonk_gguf` / `write_toy_nemochonk_gguf_tp` checkpoints. Real-weight RTX 3090 numbers
for the `DMix-*` quants are still to be measured.
