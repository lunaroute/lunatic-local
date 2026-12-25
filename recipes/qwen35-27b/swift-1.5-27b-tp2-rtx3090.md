# Swift 1.5 Qwen3.8-27B (`qwen35`) on NVIDIA RTX 3090 (`2× 24 GB` PCIe `TP=2`) — Long-Context Decode, MTP Donor GGUFs & Multi-Turn Cache

[`ukisai/Swift-1.5-Qwen3.8-27b`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b) is a reasoning-efficient derivative of Qwen3.8-27B
(`general.architecture = qwen35`: 64 layers = 48 Gated DeltaNet + 16 Gated Full-Attention `24Q/4KV × 256` RoPE-64, `n_embd = 5120`,
`n_ff = 17408`, `vocab = 248,320`). It runs unchanged on the native `Qwen35Cuda` engine (`crates/cuda/src/qwen35.rs`) at `TP=1` or `TP=2`,
and the same holds for every other `qwen35` / `qwen35moe` checkpoint (Qwen3.5 / 3.6 / 3.8 dense & MoE). This recipe records what the
2-card PCIe path delivers after the long-context decode attention, batched MTP priming and prefix-cache fixes below, and how to
pair a plain GGUF with an MTP donor.

## Hardware & Build

- **Host:** AMD EPYC 7262, 8× NVIDIA GeForce RTX 3090 (`CC 8.6`, 24 GB GDDR6X), PCIe Gen4 `NODE` topology (no NVLink, no P2P BAR
  → `HostMappedPush` transport). Driver `620.70.10`, CUDA `13.5`.
- **Build:**
  ```bash
  CUDA_SM=sm_86 cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_qwen35
  ```

## Checkpoints

| Quant | Repo | Size | MTP block |
|---|---|---:|---|
| `Swift-1.5-Qwen3.8-27B-Q8_0.gguf` | `ukisai/Swift-1.5-Qwen3.8-27B-GGUF` | `29.05 GB` | **no** (plain GGUFs carry no `nextn`) |
| `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` | `ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF` | `12.12 GB` | inline `blk.64.nextn.*` (mixed `IQ3_S` / `IQ4_XS` / `IQ3_XXS` / `Q4_K` / `IQ2_*` / `Q2_K`) |
| `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S.gguf` | same | `11.77 GB` | no |
| `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S` / `IQ4_XS` / `Q4_K_M` / `Q5_K_M` / `Q6_K` … | `ukisai/Swift-1.5-Qwen3.8-27B-GGUF` | `8.9–24 GB` | no |

The GSQ-RCO repo also ships `-mtp.gguf` twins for `IQ2_XS`, `IQ2_S`, `IQ3_XXS` and `IQ3_S` (MTP tensors are ~`350 MB` of each file).

## Pairing a plain GGUF with an MTP donor (`scripts/extract_mtp_gguf.py`)

MTP (`--n-draft 1`, exact 1-draft verified decode, `64/64` greedy parity on every tested prompt) is `1.5–1.7×` faster than plain `M=1`
decode on this model, but only the GSQ-RCO repo ships the `blk.64.nextn.*` tensors. `Qwen35Cuda` auto-discovers a sibling
`mtp*.gguf` / `*mtp*.gguf` (or one under `MTP/`) whose `blk.N.nextn.eh_proj.weight` is `[2n_embd, n_embd]`
(`discover_qwen35_external_mtp`), so a donor can sit beside any quant of the same base model. Because the `-mtp.gguf` companions
are `9–12 GB` and only the `nextn` block is needed, `scripts/extract_mtp_gguf.py` streams just those tensors out of the remote
file over HTTP range requests and writes a standalone GGUF:

```bash
python3 scripts/extract_mtp_gguf.py \
  --url "https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF/resolve/main/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf" \
  --out models/Swift-1.5-27B-Q8_0/mtp-Swift-1.5-Qwen3.8-27B-IQ3_S.gguf --block 64
# 15 MTP tensors, 348.5 MB -> 359.4 MB file
./target/release/lunatic-local serve models/Swift-1.5-27B-Q8_0/Swift-1.5-Qwen3.8-27B-Q8_0.gguf --tp 2 --devices 0,1 --ctx 32768 --port 8080
# serving ... qwen35 mtp n_draft=1
```

The donor is quantized independently of the trunk (here `IQ3_S` nextn weights under a `Q8_0` trunk); MTP drafts are verified by the
trunk, so this changes speed, not outputs.

## Serving Commands

```bash
# 2× RTX 3090, 128K context, FP16 KV (Q8_0 KV auto-engages above 8K ctx on 24 GB cards and is ~10–20% slower here)
Q35_KV_Q8=0 ./target/release/lunatic-local serve models/Swift-1.5-27B-Q8_0/Swift-1.5-Qwen3.8-27B-Q8_0.gguf \
  --tp 2 --devices 0,1 --ctx 131072 --port 8080
```

- `Q35_KV_Q8=0|1` overrides the KV format. On 2× 24 GB FP16 KV is faster in both prefill (`+13–25%`) and decode (`+10–20%`) and
  still fits at `128K` (`18.8 GiB / card` for Q8_0).
- `LUNATIC_Q35_SPLIT_K=<1..64>` pins the dense decode-attention Split-K (default: `16` below `16K` ctx, then `128 / n_kv`).
- `LUNATIC_Q35_QSA_OLD=1` restores the pre-fix `q4_qsa_decode_gqa_part` decode attention (A/B only).
- `LUNATIC_Q35_MTP_SERIAL=1` restores per-token MTP KV priming during prefill (A/B only; MoE `nextn` blocks always use it).
- `LUNATIC_Q35_PREFIX_SLOTS=<n>` pins the GPU prefix anchor count (default `4` on `>= 40 GiB`, otherwise `1–4` from free VRAM).
- `perf_qwen35 --chat-cache-test --prompt-len N` reproduces the multi-turn `serve` sequence
  (restore → generate → save → restore) and prints the reusable / restored token counts.

## Measured Benchmarks (Swift 1.5 27B `Q8_0` + `IQ3_S` MTP donor, `2× RTX 3090` `TP=2`, FP16 KV, MTP `n_draft=1`)

| `--ctx` / prompt | prefill (t/s) | decode (t/s) | ms/tok | VRAM / card | before this pass |
|---:|---|---:|---:|---:|---|
| `4K` / `19 tok` | — | **`78.9`** (`1.73 tok/rnd`, `73.0%`) | `12.7` | `14.9 GiB` | `52.9` plain |
| `32K` / `4,096 tok` | **`2,339`** (`q8_0` KV) | `48.97` (plain) | `20.4` | `14.8 GiB` | — |
| `32K` / `28,672 tok` | **`1,853`** | **`78.2`** (`100%`, `2.00 tok/rnd`) | `12.8` | `15.9 GiB` | `36.5` plain |
| `64K` / `61,440 tok` | **`1,446`** | **`68.4`** (`100%`) | `14.6` | `16.9 GiB` | `43.1` plain |
| `128K` / `126,976 tok` | **`999`** | **`54.3`** (`100%`) | `18.4` | `19.1 GiB` | `17.4` plain |
| `128K` NIAH (`124,881 tok`) | `1,008` | `53.4` | — | `19.1 GiB` | **PASS** (`"AMBER-QUARTZ-94812"`) |
| `32K` prefix cache (`28,711 tok` turn 2) | cached TTFT **`170 ms`** vs `15.6 s` cold (`91.5×`) | — | — | — | `99.9%` hit |

Plain `M=1` decode (no donor) on the same Q8_0 file: `52.9` (`4K`) / `47.9` (`28K`) / `43.1` (`60K`) / `36.1` (`124K`) t/s after the
attention fix; before it the long-context figures were `36.5` / `23.1` / `17.4` t/s (`Q8_0` KV: `33.1` / `23.1` / `14.3`).

Live `/v1/chat/completions` on a `14K`-token document (`Q8_0` + donor, `--ctx 32768`): cold turn **`9.3 s`**; follow-up turn in the
same conversation **`2.3 s`** (`13,312` of `14,043` prompt tokens served from the GPU prefix cache, `~64 tok/s` end-to-end including
TTFT); a new conversation reusing the same document **`1.0 s`**.

Other quants of the same model scale with per-rank weight bytes: `GSQ-RCO-IQ3_S-mtp` (`5.3 GB/rank`) reaches `125–134 tok/s` MTP
greedy on the three `--verify-mtp-parity` prompts (`87 t/s` plain), `TP=1` MTP `83.7 tok/s`.

## What Changed (CUDA `qwen35` engine, all `qwen35` / `qwen35moe` checkpoints)

1. **Long-context decode attention** (`crates/cuda/src/qwen35.rs`): the dense decode / MTP-draft attention now runs
   `q4_qsa_decode_gqa_part_v3` (double-buffered KV tiles, one barrier per 4-token tile, 4-token tile softmax) and scales the
   Split-K to ~`128` CTAs once `ctx >= 16K` (`64` at `n_kv = 2` on `TP=2`, `32` at `n_kv = 4` on `TP=1`). Before, `16` splits
   at `TP=2` left `32` CTAs on an 82-SM GPU and the attention alone cost `8.9 ms` of a `28 ms` token at `28K` context.
   Decode at `124K` context: `17.4 → 36.1 tok/s` (Qwen3.5-27B `IQ4_XS`: `48.9 → 71.6 tok/s` at `28K`).
2. **Compact-IQ verify GEMVs** (`crates/cuda/cu/qsc_gemv.cu`, `qsc_common.cuh`, `crates/cuda/src/qsc_cuda.rs`): the 2-row-per-warp
   `L2::256B` prefetch GEMV family (`qsc_gemv_*_2r_m{1..4}_pf`) now covers `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS` and
   `Q2_K` (`M = 1..4`), so MTP / burst verification of mixed-precision checkpoints no longer falls back to the 1-row `*_m4`
   kernels. On `GSQ-RCO-IQ3_S-mtp` at `TP=2` the `M = 2` verify dropped `18.5 → 15.6 ms` and MTP greedy decode rose
   `110 → 125 tok/s`; `TP=1` MTP `65.7 → 83.7 tok/s`. `qsc_gemv_2r_m1_to_m4_parity_for_compact_iq_formats` checks the new
   kernels against the CPU reference.
3. **Batched MTP KV priming** (`prime_mtp_kv_batch`): prefill with MTP used to run the `nextn` block serially per prompt token
   with a host sync (and a TP coupling) each — `993 t/s` at `28K` instead of `1,853`. The whole chunk is now primed in one pass
   (batched `q4_mtp_prep_q8`, `eh_proj` GEMM, chunked causal attention, multi-row fused TP=2 AllReduce + norm) with bit-identical
   outputs and the same draft acceptance as the serial path. Routed (MoE) `nextn` blocks keep the serial loop.
4. **Prefix cache on `TP=2` MTP conversations**: the post-generation anchor is now saved MTP-valid (the deferred boundary pair
   is primed before the snapshot), and the anchor count is sized from the VRAM left after weights (`3–4` on 2× 24 GB at Q8_0)
   so the interior-chunk anchor survives alongside the prompt-end anchor. Previously every MTP conversation turn on `TP=2`
   re-prefilled from cold.

## Verification

```bash
CUDA_SM=sm_86 cargo test --release --no-default-features --features cuda -p cuda --test tp2_qwen35_parity --test mtp_spec
CUDA_SM=sm_86 cargo test --release --no-default-features --features cuda -p cuda --test qsc_parity qsc_gemv_2r_m1_to_m4_parity_for_compact_iq_formats
./target/release/perf_qwen35 --model <gguf> --tp 2 --devices 0,1 --ctx 4096 --iters 64 --verify-mtp-parity   # 64/64 × 3 prompts
./target/release/perf_qwen35 --model <gguf> --tp 2 --devices 0,1 --ctx 131072 --niah --prompt-len 131072 --iters 32
./target/release/perf_qwen35 --model <gguf> --tp 2 --devices 0,1 --ctx 32768 --prefix-test --prompt-len 28672
```

Where the remaining time goes at `28K` context (`M = 1`, Q8_0, per token): `qsc_gemv_q8_m1_cs` ×288 over `13.8 GB/rank` of
weights `15.6 ms` (~`886 GB/s` per rank, ~`95%` of the 3090's peak — bandwidth-bound), `tp2_push_sum_bf16_fast` ×128
`2.0 ms`, decode attention + reduce `2.3 ms`, `qsc_q8p_screen_m1` LM head `0.4 ms`. Prefill per `1,024`-token chunk at `28K`:
`qsc_gemm_imma32_q8_128x128` ×528 `246 ms`, `q4_qsa_prefill_tc` ×16 `128 ms` (grows `O(n²)` with context), FP8 DMA AllReduce
pack / unpack / wait `107 ms`. See [`recipes/qwen35-27b/qwen35-27b-rtx3090.md`](qwen35-27b-rtx3090.md) for the `1× 3090` and
Qwen3.5-27B `IQ4_XS` reference tables.
