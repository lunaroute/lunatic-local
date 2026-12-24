# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Tensor-Parallel CUDA on 4× RTX 3090 — Design & Benchmarks

**Date:** 2026-12-24
**Architecture:** `nemochonk` native consolidated checkpoint (`consolidated-00001..00004.safetensors` + `params.json` + Tekken v15 `tekken.json`), 40 folded blocks (32 GDP 3-Householder linear attention + 8 DSA `fp8_ds_mla` sparse MQA with a 132 B FP8 indexer, 4 dense FFNs, 28 Latent Shortcut-MoE `512 x 10` layers), depth-3 `mtp_layers.0` drafter.
**Hardware:** 4× NVIDIA GeForce RTX 3090 (24 GB, `sm_86`, 936 GB/s), AMD EPYC 7262 host, `NODE` PCIe topology (no P2P BAR, no NVLink), zero `cuBLAS` / zero `NCCL` (`dlopen("libcuda.so.1")`).

---

## 1. Why TP=4

The MXFP8/MXFP4 trunk is `51.9 GiB` (46.2 GiB of routed MXFP4 experts, 1.5 GiB token embeddings, 0.77 GiB LM head); a single 24 GB card cannot hold it. TP=2 needs `27.3 GiB`/card (2× A6000 or 2× RTX 5090 fit), while TP=4 fits in `13.9 GiB`/card, leaving room for `1M` context (`6.3 GiB` KV/indexer at `1,048,576` tokens → `22.6/23.6 GiB` total).

## 2. Sharding (`crates/cuda/src/nemochonk_tp.rs::NemoTpShard`)

| Tensor | Layout |
|---|---|
| GDP `wq/wk/wv/wo_gate/w_decay/w_beta` + `q/k/v_conv1d`, `A_log`, `dt_bias`, `o_norm`, `wo` | head-sharded (6 local heads/rank); recurrent + conv state local; `wo` row-parallel + AllReduce |
| DSA `wq` (16 heads → 4/rank) | head-sharded; `wk/wv` (1 MQA head) + indexer + KV/indexer caches replicated (identical on every rank) |
| Dense FFN / shared experts `w1`,`w2` | column/row sharded |
| Routed experts `w1` rows / `w2` packed columns | `moe_expert_hidden_dim` sharded (1024 local) |
| `tok_embeddings`, router `gate + routed_expert_down_proj`, `routed_expert_up_proj`, MTP fusion, norms/connections | replicated |
| `output` LM head | **vocabulary-parallel**: `[rank*V/n, (rank+1)*V/n)` rows (`V = 262,144`) |

TP=1 remains the RTX PRO 6000 / DGX Spark path (`sm_120a`/`sm_121a`).

## 3. Collectives (`Tp2Comm` / `Tp4Comm`, host-mapped posted-write rings, 4 slots)

- Mixer `wo` (GDP/DSA), dense FFN, latent MoE: exact BF16 push (`tp4_push_sum_bf16_fast` / `tp2_push_sum_bf16_fast`) for decode/verify payloads; large prefill payloads (`>= 65,536` elements) use the Copy-Engine DMA bulk path (`HostDmaFp8`, reduce-scatter + all-gather for TP4).
- **Fused shared+latent AllReduce** (`m <= 64` rows): the shared-expert partial `[m, dim]` and routed latent `[m, latent]` are reduced together in one `[m, dim + latent]` collective (zero-copy at `m = 1`, `nc_moe_fused_pack` otherwise); prefill rows use two separate collectives.
- **Vocabulary exchange** (`sync_idx` range `200..204`): `tp{2,4}_vocab_argmax_reduce` for greedy (`(best logit, token)` packets, `_pad == 2` fast path over the fused per-tile argmax stage), `tp{2,4}_sample_reduce` for sampled rows (exact distributed top-k / top-p / min-p).
- **DSA top-K exchange**: each rank's `nc_dsa_topk_gather` posts its sorted `(ord16 desc, idx asc)` top-K list into its ring slot (one release/acquire), `nc_dsa_topk_merge` merge-paths all ranks' lists into the identical global top-2048.
- Ring discipline: DSA layers consume two `sync_idx` (gather, then `wo` AllReduce); `syncs_per_step >= 2 * blocks + 16` (256 in practice).

## 4. Kernels added or specialized (`crates/cuda/cu/nemochonk_ops.cu`)

| Kernel | Purpose |
|---|---|
| `nc_dsa_indexer_scores_u16_h4` | Ampere 4-head FP8 indexer: one 128-key shared tile per CTA scored for up to 4 query rows; `_pad` carries the sequence-shard key offset |
| `nc_dsa_topk_gather` | exact 16-bit radix top-K (high/low byte histograms, ordered tie placement) + bitonic sort + posted-write exchange, replaces the 4-kernel 64-SM histogram pipeline for decode/verify |
| `nc_dsa_topk_merge` | merge-path union of the ranks' sorted lists (64 KiB dynamic smem at TP4) |
| `nc_gdp_h3_recur_s32` | 32-way V-sliced GDP recurrence for TP (6 local heads) |
| `nc_wide_write_read_rmsnorm_w` | 1024-thread wide-residual kernel (`dim <= 4096`): single-CTA decode rows were latency-bound at ~24 µs, now ~9 µs |
| `nc_rmsnorm_bf16` | post-AllReduce latent RMSNorm |
| `nc_moe_fused_pack` | pack/unpack `[m, dim]` + `[m, latent]` into/out of the fused AllReduce row |
| `nc_mxfp8_gemv_rows` | MXFP8 warp GEMV for `m <= 4` rows, used for projections whose HMMA tile needs `>= 8` split-K planes |
| `nc_moe_reduce_rmsnorm` (`norm_w == 0`) | pre-norm latent reduce under TP |
| `nc_dsa_sparse_mqa_tc16` (local heads) | TC MQA pads `1..16` local heads; TP decode uses 32 split-K CTAs |

Reuse: `tp_comm.cu` AllReduce/vocab kernels, `ink2_bf16_gemv_m1` for BF16 `m = 1` rows (`gate_and_down`), `tp2_push_sum_bf16` family.

## 5. Host-side (`NemoChonkTp`, `NemoChonkEngine`)

Ranks `1..n-1` run the same command loop in worker threads (`Reset`, `Generate`, `EvalLogits`, `PrimePrefix`, `SeedSynthetic`); rank 0 publishes a per-token continue/stop verdict (`TpTokenGate`) so early sink stops never desync the collectives. `eval_logits` (decision surfaces) gathers the vocabulary slices through the coordinator; decode never gathers. `serve` accepts `--tp 1|2|4` for NemoChonk with TP chunk defaults `4096 / 2048 / 1024` by context; `info` and `catalog`/`probe` model the sharded weights (`replicated_weight_frac = 0.035`) and vocab-parallel head.

## 6. Benchmarks (4× RTX 3090, TP=4, MTP depth-3, `fp8_ds_mla` KV, driver `620.70.10`, CUDA `13.5`)

| Metric | 4K | 128K active | 256K | 512K | 1M | Before this work |
|---|---:|---:|---:|---:|---:|---:|
| Plain `M=1` decode | **`212 t/s`** | **`152–158 t/s`** | — | — | — | `138` / `107` |
| MTP decode (`1.4–2.0 tok/verify`) | `205 t/s` | `147–168 t/s` | **`177`** | **`151`** | **`134–150`** | `142` / `116` / `109` |
| MTP verify round | `7.4 ms` | `9.1–9.9 ms` | `10.0` | `9.3` | `9.5–10.2 ms` | `13.8` / `21.4` (1M) |
| Warm append-hit TTFT | — | `61–77 ms` | `75` | `93` | `110–117 ms` | `88` / `86` / `104` / `120` |
| Cold prefill (`16K/32K/64K/128K`) | `2,539` / `2,489` / `2,218` / `1,935 tok/s` | | | | | `2,470` / `2,428` / `2,174` / `1,903` |
| Weights / VRAM @1M ctx | `14.4 GiB` / `22.6 of 23.6 GiB` per card | | | | | `15.5` / `22.6` |

MTP `tok/s` depends on the prompt's acceptance (`1.1–2.0 tok/verify` on agentic code-review prompts); per-verify latency is the stable comparison.

Attribution of the decode gains (plain `M=1`, 4K ctx): vocabulary-parallel LM head `138 → 162`; fused shared-expert AllReduce + overlap `→ 174`; sharded DSA + exact top-K merge (128K: `107 → 137` plain); 1024-thread wide residual `→ 208`; BF16 GEMV + MXFP8 warp GEMV `→ 212`.

## 7. Verification

- `crates/cuda/tests/nemochonk_parity.rs`: TP2/TP4 prefill logits vs TP=1/CPU (cosine `>= 0.9995`), prefix-cache extension, plain vs MTP greedy parity under TP, `prime_prefix`, early sink stop, bulk-DMA prefill smoke (300-token prompt), distributed sampled decoding (reproducible, seed-varied), sharded DSA first decode token vs replicated top-K.
- `crates/cuda/tests/nemochonk_kernels.rs`: `dsa_topk_merge_selects_exact_global_topk_from_sorted_rank_lists` (TP2 and TP4 layouts vs CPU reference), `dsa_topk_gather_radix_select_is_exact_and_tie_ordered` (random coarse scores with boundary ties), kernel-presence check for every build target.
- Real checkpoint: `perf_nemochonk --verify-parity` 100% MTP-vs-plain parity; `serve` chat/completions produce correct Mistral-template reasoning and answers at TP=4; SIGTERM shuts the group down in ~1 s.

## 8. Knobs

`LUNATIC_NEMO_TP_REPLICATE_SHARED=1`, `LUNATIC_NO_DSA_SHARD=1`, `LUNATIC_NEMO_TP_PUSH=1`, `LUNATIC_NO_NCGEMV=1`, `LUNATIC_NO_AMP_INDEXER=1`, `LUNATIC_NO_MQA_SPLITK=1`, `LUNATIC_SCALAR_MQA=1`, `LUNATIC_TP_BULK=push`, `LUNATIC_TP_DMA_BF16=1`, `LUNATIC_NO_CUDA_GRAPH=1`.

## 9. Remaining headroom

Decode is ~40% MXFP8 weight streaming (near the `~1.5 GB/token` floor), ~15% AllReduce latency (~72 collectives x ~11 µs) and ~15% routed-expert GEMV. The next structural step is expert parallelism (each rank holds 128 whole experts with an all-to-all dispatch instead of the latent AllReduce), followed by fused AllReduce + wide-residual kernels and prefetching the next block's projections during collectives.
