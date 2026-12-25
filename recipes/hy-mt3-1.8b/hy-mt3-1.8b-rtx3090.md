# Tencent Hy-MT3-1.8B (`hunyuan-dense`) on NVIDIA RTX 3090 (`sm_86`, TP=1)

Native zero-`cuBLAS` / zero-`NCCL` CUDA translation for **Tencent Hy-MT3-1.8B** (`tencent/Hy-MT3-1.8B-GGUF`, `Hy-MT3-1.8B-Q4_K_M.gguf` / `Hy-MT3-1.8B-Q8_0.gguf`) on **NVIDIA GeForce RTX 3090** (`sm_86`, 24 GB GDDR6X). The 1.8B dense model fits a single card comfortably with huge context headroom; `TP` is fixed at `1` (`--tp > 1` is rejected).

## Model facts

- 32 dense pre-norm layers, hidden `2048`, FFN `6144`, GQA-4 (`16 Q / 4 KV × hd 128`), per-head Q/K RMSNorm, full-128 NeoX RoPE (`rope.freq_base = 11158840`), no attention sinks, SwiGLU FFN, tied `token_embd` LM head (`output.weight` absent), vocab `120,818`.
- Tensor names: `blk.{i}.attn_norm.weight`, `blk.{i}.attn_q/k/v.weight`, `blk.{i}.attn_q_norm/k_norm.weight`, `blk.{i}.attn_output.weight`, **`blk.{i}.ffn_norm.weight`** (Hunyuan names it `ffn_norm`, not Qwen3.5's `post_attention_norm`), `blk.{i}.ffn_gate/up/down.weight`.
- CUDA engine: `crates/cuda/src/hunyuan.rs`. Reuses the dual-arch `flint_ops.cu` + `qsc_*` kernels (all 23 `.qsc` formats via `QscLinear`) plus three Hunyuan-specific kernels added to `flint_ops.cu`:
  - `hy_res_add_rmsnorm_q8` — one-pass fused residual-add + RMSNorm + `Q8_1_16` quantize (8 elems/thread, loads `h`, `sub_in`, `norm_w` once; no second global read).
  - `hy_attn_reduce_sink_q8` — split-parallel Split-K attention reduce over 32-dim chunks (`grid = [n_head*4, M]`, 4 warps each merging 1/4 of the partials), used for all `m`.
  - `fl_attn_prefill_tc` / `fl_attn_decode_gqa8_part` / `fl_attn_splitk_part` (shared), with the sink logit fixed at `-1e30` (exact "no sink").
- M=1 projection kernels: `qsc_gemv_q4k_m1_sk` / `qsc_gemv_q6k_m1_sk` (1 row/warp, `split_k=1`) and `qsc_gemv_q8_m1_cs` (2 rows/warp + streaming `ld.global.cs.L2::256B` weight loads) — ~2–4 % faster DRAM stream than the generic 2-row `*_m1` kernel on all shapes (`HY_M1_GEMV=default` reverts).
- Greedy `lm_head` argmax is screened: `Q6_K` heads are repacked to planar `Q6KP` (`enable_q6kp_screen`), `Q8_0` heads to a 4-bit `hi4` nibble buffer plus exact rescore (`enable_q8p_screen`); both return bit-exact argmax off the full-precision weights (`LUNATIC_NO_Q6KP=1` / `LUNATIC_NO_Q8P=1` revert).
- Adaptive attention Split-K: `32` for `pos < 1024`, `64` above (graph slots keyed per split-K).
- Embedding table is uploaded to VRAM (472 MiB bf16) when ≥4 GiB is free (host-mapped PCIe reads cost ~8 µs/token); `HY_HOST_EMBED=1` forces pinned host memory.
- Prefill uses `launch_prequant_ex` with a 32 MiB split-K partial-plane scratch so small prompts (128–512 tokens) saturate all 82 SMs.
- KV cache: `HY_KV_Q8=1` selects `Q8_0` KV (halves KV memory, slightly different numerics); `HY_NO_GRAPH=1` / `LUNATIC_NO_GRAPH` disables CUDA-graph replay for M=1 decode; `LUNATIC_NO_BURST=1` disables `BurstEdit` predicted-output drafting.

## Build

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_hy
```

`sm_86` + `sm_120a` cubins are embedded by default. On an `sm_86` host, `CUDA_SM=sm_86` builds only the 3090 image and is faster to compile.

## Download

```bash
hf download tencent/Hy-MT3-1.8B-GGUF --include "Hy-MT3-1.8B-Q4_K_M.gguf" --local-dir models/Hy-MT3-1.8B
```

## Run

```bash
./lunatic-local info models/Hy-MT3-1.8B/Hy-MT3-1.8B-Q4_K_M.gguf --ctx 32768 --slots 1
./lunatic-local serve models/Hy-MT3-1.8B/Hy-MT3-1.8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 --ctx 32768
```

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "default",
  "temperature": 0.0,
  "max_tokens": 256,
  "messages": [{"role": "user", "content": "将以下文本翻译成英语：\n深度学习是人工智能的一个重要分支。"}]
}'
```

Output: `Deep learning is an important branch of artificial intelligence.`

Send a single user message with the translation instruction, target language and source text. Do not supply role tokens, a vision projector or a draft model. The first run builds the sibling `.qsc` sidecar.

## Benchmarks (RTX 3090 24 GB, Q4_K_M, `kv=f16`, sm clock 1935 MHz)

`perf_hy` harness (cargo bin in `crates/cli`):

```bash
./perf_hy --iters 192 --prompt-len 183 --no-burst          # decode (plain M=1 greedy)
./perf_hy --iters 128 --prompt-len 183                      # + BurstEdit prompt-lookup drafting
./perf_hy --prefill --prompt-len 512 --ctx 16384            # prefill throughput
./perf_hy --ctx-sweep --ctx 16384 --no-burst                # prefill/decode vs context
./perf_hy --niah --prompt-len 4096 --ctx 8192 --iters 16    # 4K needle-in-a-haystack
./perf_hy --prefix-test --prompt-len 1024 --ctx 4096        # prefix cache TTFT
./perf_hy --parity                                          # prefill vs M=1 decode logits
```

Measured on one RTX 3090 (median of 3 runs):

| Workload | Result |
|---|---:|
| Decode, plain M=1 greedy (`183`-token prompt, 192 out) | **453 tok/s** (`2.21 ms/tok`) |
| Decode, `BurstEdit` / prompt-lookup drafting (repetitive prompt) | **~1005–1019 tok/s** (`~1.0 ms/tok`) |
| End-to-end HTTP (cached prompt, 192 out tokens) | ~618 tok/s (earlier server run; ~0.31 s incl. HTTP) |
| Prefill `pp64` / `pp128` / `pp256` / `pp512` | 5.5k / 9.8k / 12.5k / 16.3k tok/s |
| Prefill `pp2048` / `pp8192` | 14.6k / 10.3k tok/s |
| Decode at `pp 256 / 1024 / 2048 / 4096 / 8192` | 444 / 407 / 400 / 360 / 299 tok/s |
| NIAH, 3964 tokens | pass (`AMBER-QUARTZ-94812`), 12.3k tok/s prefill, 288 tok/s decode |
| Prefix cache (1037-token prompt) | 99.4 % hit, **7.8× TTFT** (81.1 ms → 10.4 ms) |
| VRAM | 2.4 GiB (Q4_K_M + 472 MiB device embed + F16 KV @ 8K); 2.9 GiB @ 16K ctx |
| Load (sidecar cached) | ~1.3–2.6 s |

### Per-kernel decode budget (nsys, M=1, `pos≈183`, per token)

| Kernel | µs/layer | ×32 layers | share |
|---|---:|---:|---:|
| `qsc_gemv_q4k_m1_sk` (gate+up, 12288×2048) | 18.5 | 591 | 27 % |
| `qsc_gemv_q8_m1_cs` ×2 (qkv 3072×2048, wo 2048×2048) | 17.2 | 549 | 25 % |
| `qsc_gemv_q6k_m1_sk` (down 2048×6144) | 14.4 | 459 | 21 % |
| `hy_res_add_rmsnorm_q8` ×2 | 5.9 | 188 | 8 % |
| `qsc_q6kp_screen_m1` + seed/rescore (head screening, once/token) | — | 185 | 8 % |
| `fl_attn_decode_gqa8_part` + `hy_attn_reduce_sink_q8` | 5.7 | 181 | 8 % |
| `fl_swiglu_q8` + `fl_qk_norm_rope_kv` | 6.0 | 191 | 9 % |

(Kernel medians sum slightly above the 2.21 ms wall clock because PDL overlaps kernel prologues with the previous kernel's tail.) Effective weight-stream bandwidth: the `*_gemv_*_m1_{sk,cs}` kernels run at ~880 GB/s marginal + ~2 µs fixed per launch (peak 936 GB/s; the head screen kernel reaches 865 GB/s).

Optimizations applied on top of the first working engine (365 → 453 tok/s plain decode, +24 %):

1. `hy_res_add_rmsnorm_q8` single-pass norm (was `fl_res_add_rmsnorm_q8` 2-pass: 7.7 µs → 2.7 µs/call, −320 µs/token).
2. `hy_attn_reduce_sink_q8` chunked split-parallel reduce (8.4 µs → 3.0 µs/call, −97 µs/token; with 4× blocks).
3. Device-resident bf16 embed table (8.2 µs → 4.0 µs/token; also fixes host-mapped PCIe latency).
4. `qsc_gemv_*_m1_sk` (1 row/warp) for Q4_K/Q6_K M=1 projections and `qsc_gemv_q8_m1_cs` (2 rows/warp + `ld.global.cs.L2::256B` streaming loads) for Q8_0 ones (~+2–4 % DRAM stream each).
5. Prefill split-K scratch (`launch_prequant_ex`, 32 MiB): pp128 5.9k → 9.8k tok/s, pp256 11.2k → 12.5k tok/s.
6. Adaptive attention Split-K (32 → 64 at `pos ≥ 1024`): long-context decode 33 → 22 µs/layer at 4K.
7. `Q8P` screened `Q8_0` greedy `lm_head` argmax (see the Q8_0 section; −130 µs/token).

## Q8_0 (`Hy-MT3-1.8B-Q8_0.gguf`, 1.91 GB)

The Q8_0 checkpoint (all `Q8_0` + F32 norms, `token_embd` is `Q8_0`) runs through the same engine: 1.77 GiB weights, 2.9 GiB VRAM @ 8K (3.4 GiB @ 16K). All compute goes through `qsc_gemm_imma32_q8_128x128` / `qsc_gemm_imma32_q8_m16_tc` (prefill), `qsc_gemv_q8_m1_cs` (M=1 projections, 2 rows/warp + `ld.global.cs.L2::256B`) and the `Q8P` screened `lm_head` argmax.

| Workload | Q4_K_M | Q8_0 |
|---|---:|---:|
| Decode plain M=1 (183-tok prompt, 192 out) | 453 tok/s (2.21 ms/tok) | **360 tok/s** (2.78 ms/tok) |
| Decode + BurstEdit/prompt-lookup | 1019 tok/s | **932 tok/s** |
| Prefill pp256 / pp512 / pp2048 / pp4096 | 12.5k / 16.3k / 14.6k / — tok/s | **15.8k / 19.1k / 16.5k / 14.3k tok/s** |
| Decode at `pp 64 / 256 / 512 / 1024 / 2048 / 4096` | — | 365 / 362 / 350 / 330 / 326 / 300 tok/s |
| NIAH 4K | pass, 12.3k tok/s pf | pass, 13.7k tok/s pf, 281 tok/s dec |
| Prefix cache (1037-tok) | 99.4 % hit, 7.5× TTFT | 99.4 % hit, 6.8× TTFT |
| `perf_hy --parity` | cos 0.99975 | cos 0.99979 |
| VRAM @ 8K / 16K | 2.4 / 2.9 GiB | 2.9 / 3.4 GiB |

### Q8_0 decode optimizations (341 → 360 tok/s, +6 %)

1. `qsc_gemv_q8_m1_cs` — 2-row/warp `Q8_0` GEMV with streaming `ld.global.cs.L2::256B` weight loads (`qsc_ldcs_l2_256_u4`); evict-first L2 hints keep the activation row and KV cache resident across layers. Default M=1 kernel for all `Q8_0` projections (`HY_M1_GEMV=default` reverts to the generic dispatch). 338 → 345 tok/s.
2. `Q8P` screened greedy `lm_head` (`enable_q8p_screen` / `launch_q8p_screened_argmax`): one-time GPU repack of `Q8_0` codes into a 4-bit high-nibble `hi4` buffer (`rows × cols / 2` = 124 MB) plus the existing `f16` scales. The screen kernel (`qsc_q8p_screen_m1`, 2 rows/warp) reads only `hi4` + scales (`53 %` of `Q8_0` bytes) and computes a sound interval `[c - m, c + m]` per row:
   `q = 16·n − 128 + lo4` (n ∈ 0..15, lo4 ∈ 0..15) ⇒ center `16·dp4a(n, x) − 120.5·Σx` with margin `7.5·Σ|x|` (reusing `qsc_q6kp_xmeta`'s `1.50015·dx·asum` × 5, plus `1.001` relative FP32 slack). `qsc_q8p_seed` / `qsc_q8p_rescore` then rescore only the rows whose upper bound beats the current threshold **bit-exactly off the original `Q8_0` codes + `f16` scales**, and `qsc_q6kp_finalize` unpacks the winner. `lm_head` 300 µs → ~170 µs/token; 345 → 360 tok/s. `LUNATIC_NO_Q8P=1` disables it.
3. `qsc_repack_q8_to_q8p` / `qsc_q8p_screen_m1` / `qsc_q8p_seed` / `qsc_q8p_rescore` live in `crates/cuda/cu/qsc_gemv.cu`; the `Q8P` bound soundness + exact-argmax parity test is `crates/cuda/tests/hunyuan_q8p_parity.rs` (asserts `upper[r] ≥ exact[r]` for all 16 384 rows across 6 activation scales).

### Per-kernel Q8_0 decode budget (nsys, M=1, `pos≈183`, per token)

| Kernel | µs/call | calls | µs/token | share |
|---|---:|---:|---:|---:|
| `qsc_gemv_q8_m1_cs` (qkv, wo, gate+up, down) | 17.4 avg | 128 | 2230 | 80 % |
| `Q8P` head: `qsc_q8p_screen_m1` + `rescore` + `seed` + `finalize` + `qsc_q6kp_xmeta` | — | 5 | 193 | 7 % |
| `hy_res_add_rmsnorm_q8` | 2.5 | 64 | 160 | 6 % |
| `fl_attn_decode_gqa8_part` + `hy_attn_reduce_sink_q8` | 2.6 + 3.1 | 64 | 181 | 6 % |
| `fl_swiglu_q8` + `fl_qk_norm_rope_kv` | 2.9 + 3.0 | 64 | 188 | 7 % |

(`qsc_q8p_screen_m1` alone is 161 µs for ~140 MB of `hi4` + scales ≈ 870 GB/s; the exact rescore reads only the ~8 % of rows still inside the interval bound and costs 25 µs.)

Notes:
- Decode is DRAM-bound: Q8_0 streams 1.77 GiB of weights per token vs 1.25 GiB for Q4_K_M → ~25 % slower decode. The projections alone run at ~880 GB/s marginal (`qsc_gemv_q8_m1_cs`) with ~2 µs fixed per kernel launch, so the 2.78 ms is close to the practical ceiling (weights-only floor at 936 GB/s is 2.03 ms).
- Prefill is *faster* on Q8_0 (all projections use the same `imma32_q8` GEMM, no mixed Q4_K/Q6_K kernels).
- Experiments that did **not** help (reverted): 4-row/warp `qsc_gemv_q8_m1_4row`, Split-K for narrow `wo`/`down` (`sk = 2/4/8`), 1-row/warp `qsc_gemv_q8_m1_sk` for projections (353–357 vs 359 tok/s).
- Translation quality vs Q4_K_M on 8 test prompts: 3 identical outputs, 5 minor wording differences (e.g. "scheduled for this Friday" vs "scheduled"; "as clear as a mirror" retained in both). No accuracy failure in either.
- Practical verdict on a 24 GB RTX 3090: memory is never the constraint (both fit with >20 GiB free), so Q8_0 is only warranted if you want the near-lossless quant; Q4_K_M gives +25 % decode for negligible quality cost, and Q8 is slightly ahead for prefill-heavy workloads or BurstEdit editing.

## Benchmarks (NVIDIA RTX PRO 6000 Blackwell Workstation Edition 96 GB, `sm_120a`, 600 W)

Measured with zero env flags on `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`1,792 GB/s` GDDR7, `188` SMs @ `3,090 MHz` max, `600.00 W`):

| Workload (`600 W` `RTX PRO 6000`) | `Q4_K_M` (`2.39 GiB` @ `8K`) | `Q8_0` (`2.99 GiB` @ `8K`) | vs RTX 3090 (`sm_86`) |
|---|---:|---:|---|
| Decode, plain `M=1` greedy (`70`-tok ZH→EN / `183`-tok, `192` out) | **`764.1 / 753.1 tok/s`** (`1.31 ms/tok`, `1,027 GB/s`) | **`608.7 / 595.4 tok/s`** (`1.64 ms/tok`, `1,159 GB/s`) | **`1.69×`** (`453 / 360 tok/s`) |
| Decode, `BurstEdit` / prompt-lookup (`183`-tok prompt, `192` out) | **`2,001.2 tok/s`** (`0.50 ms/tok`) | **`1,836.3 tok/s`** (`0.54 ms/tok`) | **`1.96–1.97×`** (`1,019 / 932 tok/s`) |
| Prefill `pp256 / pp512 / pp2048 / pp4096 / pp8192` | **`31.3k / 37.2k / 30.3k / 23.8k / 16.7k tok/s`** | **`36.2k / 42.8k / 34.0k / 26.1k / 17.8k tok/s`** | **`2.24–2.28×` `pp512`** (`16.3k / 19.1k`) |
| Decode across context `pp 64 / 512 / 2048 / 4096 / 8192` | `766.5 / 720.6 / 643.2 / 575.2 / 475.5 tok/s` | `610.7 / 571.6 / 520.7 / 477.7 / 406.7 tok/s` | `1.59–1.73×` across all depths |
| 4K NIAH (`3,964` tok) & Prefix Cache (`1,037` tok, `99.4%` hit) | **PASS**, `23.6k` pf / `599.1` dec · `7.1 ms` TTFT (`5.5×`) | **PASS**, `25.8k` pf / `522.0` dec · `7.3 ms` TTFT (`4.6×`) | `cos(pf, dec) = 0.99982 / 0.99973` |
| End-to-end HTTP (`/v1/chat/completions`, ZH→EN / EN→ZH / EN→DE Burst) | **`702.5 / 697.4 / 1,460.9 tok/s`** (`95 / 62 / 175 ms`) | **`571.7 / 566.0 / 1,225.1 tok/s`** (`117 / 71 / 209 ms`) | `0.83 / 1.22 s` cached load |

## Verification

```bash
# 23-format CPU-oracle parity (prefill vs M=1 decode vs pure-Rust F32 oracle, tied + untied head)
cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_parity

# Q8P screened lm_head bound soundness + exact greedy-argmax parity (16 384-row synthetic Q8_0 head)
cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_q8p_parity

# Micro-benchmarks of the Hy-MT3 kernels (norms, attention split-K table, gemv variants)
cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_micro -- --ignored --nocapture

# Real-model translation, prefix-cache and batch parity (after serving once to build the sidecar)
HY_MT3_GGUF=/path/to/Hy-MT3-1.8B-Q4_K_M.gguf \
  cargo test --release --locked --no-default-features --features cuda -p serve --lib hunyuan_cuda_translation -- --ignored
```

Unit/manual checks in `perf_hy --parity` show `cos(prefill, decode) = 0.99975` and matching argmax; `--parity` also exercises the prefill/decode path switch.


## Verified on RTX 4090 (`sm_89`)

`perf_hy` on the same host layout: `Q4_K_M` **527.6 tok/s** plain M=1 decode (`1.90 ms/tok`), **1,469.5 tok/s** with `BurstEdit`, `pp512` **35.0k tok/s**, 4K NIAH pass (`22.8k` prefill / `499.6 tok/s` decode), prefix cache `99.4 %` hit and `5.4×` TTFT (`39.9 → 7.4 ms`), `--parity` cos `0.999723`, `2.39 GiB` VRAM @ 8K; `Q8_0` **416.3 tok/s** plain (`2.40 ms/tok`), **1,201.4 tok/s** `BurstEdit`, `pp512` **33.6k tok/s**, NIAH pass (`23.6k` / `386.2 tok/s`), prefix `5.1×`, cos `0.999763`, `3.00 GiB` VRAM. `hunyuan_parity` 2/2 and `hunyuan_q8p_parity` 1/1 pass on `sm_89`. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
