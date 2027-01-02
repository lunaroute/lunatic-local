# lunatic-local — Hardware Benchmarks, Model Notes & Tuning Reference

Detailed per-GPU benchmark tables, Apple Silicon model notes (Hy-MT3-1.8B, Muse Glimmer 1.5, NemoChonk-95B-A7B, Qwen3-TTS-12Hz, Caramel-2, Nemotron-3-Diarization), accuracy/perplexity validation against upstream `llama.cpp`, and CUDA/Vulkan environment tuning knobs.

> Back to [README.md](../README.md) · Per-model serving guides: [recipes/](../recipes/) · Agent guide: [AGENTS.md](../AGENTS.md)

---

## Apple Silicon Model Notes (Hy-MT3-1.8B, Muse Glimmer 1.5, NemoChonk-95B-A7B, Qwen3-TTS-12Hz, Caramel-2 & Nemotron-3-Diarization)

### Hy-MT3-1.8B translation on Apple Silicon

Use Tencent's [official GGUF](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF) (`hunyuan-dense`, Q4_K_M or Q8_0) with the Metal build (it also runs on Vulkan: see [Hy-MT3 throughput on AMD RDNA 3.5](#hy-mt3-throughput-on-amd-rdna-35-vulkan)). This is a text translation model, not an audio translation endpoint. The server adds Hunyuan role tokens automatically; put the target language and source text in the user message. For repeated translations, keep the instruction and glossary identical and put changing text last. Metal reuses the matching token prefix from the preceding translation; check `usage.prompt_tokens_details.cached_tokens` to see the hit.

```bash
model=Hy-MT3-1.8B-Q4_K_M.gguf
curl -fL "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/$model" -o "$model"
./target/release/lunatic-local info "$model" --ctx 4096
./target/release/lunatic-local serve "$model" --ctx 4096 --host 127.0.0.1 --port 8080
```

In another terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"default", "temperature":0, "max_tokens":128,
  "messages":[{"role":"user","content":"Translate the following text into French. Note that you should only output the translated result without any additional explanation:\n\nThe weather is beautiful today."}]
}'
```

**Concurrent translations (opt-in, Metal):** start the server with `LUNATIC_HY_BATCH=16` to group up to 16 simultaneous greedy requests. Use `temperature: 0` and set a realistic `max_tokens` on each request. Prompt tokens plus reserved output tokens across the group must fit within `--ctx`; otherwise the scheduler takes a smaller group or runs one request normally. This shares the existing KV allocation, not `--slots`. Metal packs prompts into groups of up to 512 tokens, then each decode step shares matrix reads across active translations. In groups of at least three requests with a common prefix of 16 or more tokens, the server can prefill that prefix once and share its read-only KV rows. Put identical instructions and glossaries first. Long prompts still support chunked prefill. Short rows finish independently. Sharing within a batch does not count as a cross-request prompt cache hit.

This mode trades individual latency for aggregate throughput. Batched FP16 matrix operations can produce different wording from single-request quantized matrix-vector operations. Leave the variable unset (default) for the original single-request behavior. Compare both modes with `python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --runs 3`: the reported rate includes HTTP, queueing and prefill, with output fingerprints in input order. Add `--same-target` to benchmark translations with a shared French instruction.

For a repeatable decode benchmark, leave the server running and run `python3 scripts/bench_hy_mt3.py --port 8080 --quant Q4_K_M --long`. It checks prompt cache hits and reports median warm throughput plus output fingerprints. This measures generation, not cold prompt processing.

To compare with the machine's sustained bandwidth, run `cargo test -p kernels --release --locked --test metal_m4_bench metal4_zero_copy_sidecar_and_bandwidth_benchmarks -- --nocapture` separately on an idle GPU. Pass the reported GPU streaming GB/s to the Python script as `--stream-gbs NUMBER`. Effective bandwidth counts one read of each matrix and each unique FP16 KV row per decode step for the selected official quantization. It is a workload estimate, not measured DRAM traffic or a hard speed limit.

#### Hy-MT3 throughput on Apple M4

Apple M4 (10 GPU cores, 16 GB unified memory), Metal 4 release build, official Q4_K_M, `--ctx 4096`, `LUNATIC_HY_BATCH=16`. Each burst sent 16 concurrent greedy requests capped at 40 output tokens each. Results are median **aggregate output tokens/s** over three timed bursts after one warm-up, including HTTP, queueing and prefill.

| Workload | Batched decode, separate prefills | Batched decode and packed prefills | Gain |
|---|---:|---:|---:|
| Eight target languages | 204.17 | 241.11 | 18.1% |
| Shared French instruction | 203.70 | 278.31 | 36.6% |

The baseline already batched decode. All 32 output fingerprints matched between these two builds. This comparison does not imply identical wording between batched and single-request inference. For a **single** warm request with batching disabled, the same machine measured 66.86 decode tokens/s at 80 prompt tokens and 55.27 at 3,545 prompt tokens (five-run medians, cached first token excluded).

#### Hy-MT3 throughput on Intel Arc B390 (Vulkan)

[Q4_K_M measurements and reproduction](../recipes/hy-mt3-1.8b/hy-mt3-1.8b-arc-b390.md) at `--ctx 4096`: cached, seeded single-request sampling improved from 54.65 to 66.48 tok/s at 80 input tokens and from 49.31 to 58.83 tok/s at 1,785. The CPU reads a full vocabulary row for sampling, but only token IDs for greedy translation. No greedy or batch speedup claimed. On Intel Xe (`coop_mat_i8_xmx`) prefill routes the `Q8_0` attention weights through `gemm_kq_xmx` FORMAT 0 (bit-identical to dp4a `gemm_q8`; kernel A/B 1.4–3.3× on `2048×2048×512` across paired runs) with the 128-token tile and token-tile-major grid, and `ffn_down` `Q6_K` through the masked-activation `gemm_kq_q6k_xmx.comp` (two mma per 32-block for the per-16-element scales; `LUNATIC_Q6K_XMX=0` opts out; kernel A/B 1.4–3.2× on `2048×6144×512`, rel diff `9.4e-7`): fresh 429-token prompt 171–172 → **119–120 ms** (**1.43×**), 1,661-token prompt 675–676 → **460–461 ms** (**1.47×**), French output byte-identical, `hunyuan_vulkan_translation` passes (`cos 0.999748`).

#### Hy-MT3 throughput on AMD RDNA 3.5 (Vulkan)

The same checkpoints run on Linux Vulkan through `HunyuanGpu` (`crates/model/src/hunyuan_gpu.rs`; step-by-step recipe: [`recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md`](../recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md)):
- **Single-stream `M = 1` decode**: pre-recorded static `RecordedCmd`, fused cross-layer
  `FL_OP_RES_ADD_RMSNORM_Q`, 2-heads/WG `FL_OP_QK_NORM_ROPE_KV`, `hunyuan_attn.comp` GQA-4 split-K
  (one F16 KV row read shared across all four query heads, `LOG2E` + `exp2`, and fused Wave32 `Q8_0`
  quantization in the split-K merge epilogue), `pipe_kq_single` stride specialization on `Q6_K`
  `ffn_down`, and **`Q6KP` exact bit-plane screened LM head** (`0` extra VRAM, `100%` bit-exact
  greedy argmax).
- **Batched prefill (`HY_PF_CHUNK = 512`) & segmented `eval_logits_batch`**: RDNA3 `16×16×16`
  `s8×s8→s32` **INT8 WMMA** (`gemm_q8_wmma` + `gemm_kq_wmma`) + `flint_attn_wmma` `OP 2` Causal
  FlashAttention-2 (with universal 23-format `qwen4_mm` FP16 WMMA/XMX fallback).
- **Concurrent translation batching (`LUNATIC_HY_BATCH=16`)**: identical contract to Metal — shared
  instruction/glossary prefixes (`>= 16` tokens across `>= 3` requests) prefill once at `[0..shared)`,
  remaining prompt suffixes pack into `<= 512`-token INT8 WMMA groups, and lockstep `B = 1..16`
  decode shares one zero-SLM `M = B` `gemv_{q8,kq}` weight sweep + batched `Q6KP` across active rows
  with immediate per-row channel close on retirement.

Measured on **AMD Ryzen AI 9 HX 370 w/ Radeon 890M** (`gfx1150`, 16 CUs, `79.10 GB/s` streaming read
ceiling), RADV `STRIX1` Mesa `1.4.363`, official `Hy-MT3-1.8B-Q4_K_M.gguf`, `--ctx 4096`:

```bash
# 1. Per-depth cold TTFT/prefill + decode (same harness as Qwen/Flint/Glimmer):
python3 scripts/rdna_bench.py Hy-MT3-1.8B-Q4_K_M.gguf --depths 128,512,2048 --tokens 48 --runs 2 --task count

# 2. Single-stream warm decode (5-run medians, cached first token excluded):
./target/release/lunatic-local serve Hy-MT3-1.8B-Q4_K_M.gguf --ctx 4096 --host 127.0.0.1 --port 8080
python3 scripts/bench_hy_mt3.py --port 8080 --quant Q4_K_M --stream-gbs 79.1 --runs 5 --long

# 3. 16-stream concurrent translation bursts (including HTTP, queueing & prefill):
LUNATIC_HY_BATCH=16 ./target/release/lunatic-local serve Hy-MT3-1.8B-Q4_K_M.gguf --ctx 4096 --host 127.0.0.1 --port 8080
python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --runs 3
python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --same-target --runs 3
```

| Prompt tokens (`rdna_bench`, 2-run mean) | Cold TTFT | Cold Prefill | Decode (`rdna_bench`) |
|---:|---:|---:|---:|
| 98 | **87.6 ms** | **1,119 tok/s** | **53.81 tok/s** |
| 482 | **266.6 ms** | **1,808 tok/s** *(1,815 best)* | **52.48 tok/s** |
| 2,018 | **1,194.7 ms** | **1,689 tok/s** *(1,707 best)* | **49.69 tok/s** |

| Warm decode (`bench_hy_mt3 --long`, 5-run median) | Rate | Effective BW | % of `79.1 GB/s` ceiling | Output fingerprint |
|---|---:|---:|---:|---|
| 80 prompt tokens (`40` out) | **54.38 tok/s** | **73.4 GB/s** | **92.8%** | `172c7708d71fb592` |
| 465 prompt tokens (`40` out) | **53.61 tok/s** | **73.7 GB/s** | **93.2%** | `87eb6b5dc102d58e` |
| 1,785 prompt tokens (`40` out) | **49.88 tok/s** | **72.9 GB/s** | **92.1%** | `87eb6b5dc102d58e` |
| 3,545 prompt tokens (`40` out) | **46.64 tok/s** | **73.5 GB/s** | **93.0%** | `32bc2ed4399812c7` |

| Concurrent bursts (`LUNATIC_HY_BATCH=16`, 3-run median incl. HTTP & prefill) | Radeon 890M (`79.1 GB/s` ceiling) | Apple M4 ref (`96.4 GB/s` ceiling) |
|---|---:|---:|
| Eight target languages (`16 × 40` out) | **286.08 aggregate tok/s** | 241.11 aggregate tok/s |
| Shared French instruction (`--same-target`, `16 × 40` out) | **300.50 aggregate tok/s** | 278.31 aggregate tok/s |

Segmented `/v1/decisions` (three questions, 297 input tokens) completes in **200.0 ms** cold and
**105.4 ms** warm (`67` cached tokens).

**Optimization ladder on Radeon 890M (`gfx1150`)** (every stage gated by `hunyuan_vulkan_translation`):

| Stage | TTFT @ 482 | Prefill @ 2,018 | Decode @ 2,018 | Warm @ 465 | `c=16` (`--same-target`) |
|---|---:|---:|---:|---:|---:|
| 1. 3-lane `GpuDecode`, scalar `attn.comp` | 6,042 ms | 52 tok/s | 25.06 tok/s | 38.59 tok/s | — |
| 2. + GQA-4 split-K attention & 8-lane `gemv_q8` sweeps | 2,037 ms | 205 tok/s | 42.11 tok/s | 44.86 tok/s | — |
| 3. `HunyuanGpu`: static `RecordedCmd` + `Q6KP` + FP16 WMMA prefill | 350.5 ms | 1,350 tok/s | 50.28 tok/s | 52.81 tok/s | 84.86 tok/s |
| 4. + RDNA3 **INT8 WMMA** prefill + zero-SLM `M=B` batched decode | **265.6 ms** | **1,707 tok/s** | **49.85 tok/s** | **53.61 tok/s** | **300.50 tok/s** |

### Muse Glimmer 1.5 30B on Apple Silicon

The experimental **native Metal** decoder reads Meta's [official Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (14.61 GiB) or [AtomicChat's IQ2_XS (8.12 GiB), Q3_K_M (12.74 GiB), and Q8_0 (27.58 GiB) checkpoints](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF) directly. No external inference process, conversion, or `.qsc` copy is required. On a 16 GiB Mac use IQ2_XS: it mixes IQ2_XS projections, Q2_K embeddings and down projections, Q4_K values and a Q5_K head. Heavier checkpoints require 32 GiB+ Macs or may page/fail to load. Check `info` against your Metal working set.

**Quantization coverage:** Glimmer reads single-file GGUF matrices in IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_K through Q6_K, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, F16, BF16 and F32. Norm vectors must be F32. Names such as IQ2_M and Q4_K_M describe mixtures; the loader chooses a kernel per tensor. This does not change the required DFlash-2 assistant layout.

IQ2_XS, Q3_K_M, official Q4_K, and full-quant Q8_0 have been validated as full 30B targets here. Other profiles in `catalog` and `probe` are memory estimates, not verified checkpoint compatibility or throughput. The projection tests compare all 20 formats to CPU dequantization. The `--extended` fixture below rotates the 14 additional formats through a reduced-width 52-layer model and compares logits with NumPy.

```bash
model=models/glimmer/Muse-Glimmer-1.5-30B-IQ2_XS.gguf
lunatic-local probe --all --ctx 8192
lunatic-local info "$model" --ctx 8192
lunatic-local bench "$model" --pp 512 --n-gen 64 --iters 3
lunatic-local serve "$model" --ctx 8192 --port 8080
```

This path supports one text slot, direct-answer chat, greedy & `temperature > 0` DFlash-2 speculation, and segmented multi-question decision scoring (`/v1/decisions` and `/v1/systemone`, packing up to 32 suffixes per sub-batch). It uses dynamic prefill chunks (up to 256 tokens when resident on Metal 4; 64 tokens on 16 GiB / streaming Macs), recorded Metal 4 command buffers (`prefill_chunk`, `decode`, `verify`, `propose`), and FP16 KV (39 local 2048-token windows, 13 global layers) or opt-in `--kv-q8` (`LUNATIC_GLIMMER_KV_Q8=1`, 272 B/head, 46.9% KV RAM reduction), plus `mmproj*.gguf` vision (see [Glimmer 1.5 vision on Apple Silicon Metal](#glimmer-15-vision-on-apple-silicon-metal)), serve-side `reasoning_effort` / `to=user` recipient rendering, and native ATEM tool calling (single and parallel tool calls, multi-turn `tool` replay with KV prefix-cache hints, Tier 2 `tool_choice`, and incremental SSE tool-argument streaming across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages` on Metal, CUDA, and Vulkan). AtomicChat Q3_K_M passed two short greedy chat smoke tests on a 16 GiB M4; official Q4_K (`14.61 GiB`) and full-quant Q8_0 (`27.58 GiB`) passed full graph, DFlash-2 parity, and HTTP/CLI benchmark validation on a 128 GiB M4 Max (below).

On a 16 GiB M4, Q3_K_M exceeds the recommended Metal working set. `serve` and `bench` automatically use a separate Metal 3 queue with an 11,392 MiB residency cap at 512 context on this machine. The decoder prioritizes the output head for residency and spreads nonresident layers across four-layer passes. It queues at most two passes at once so Metal can prepare the next pass while the GPU runs the current one. Larger Macs keep Metal 4 when the graph fits. Leave `LUNATIC_METAL4` and `LUNATIC_GPU_WS_MB` unset for automatic selection. Closing memory-heavy apps helps; paging can still dominate, particularly on the first request.

```bash
model=models/glimmer/Muse-Glimmer-1.5-30B-Q3_K_M.gguf
./target/release/lunatic-local bench "$model" --pp 64 --n-gen 16 --iters 3
./target/release/lunatic-local serve "$model" --ctx 512 --slots 1 --port 8080
```

On the M4 the warmed benchmark above measured 48.65–48.99 prompt tok/s and 6.10–6.31 greedy decode tok/s without a draft model. Median decode improved from 5.03 to 6.16 tok/s versus the previous native implementation. In a 512-context HTTP run, a 64-token greedy reply took 11.32 s instead of 14.44 s with identical text. Repeating a 64-token prompt (63 cached) took 0.17 s to first token. The cache only rewinds when all required local attention keys are still live. These are single-machine observations, not comparisons to Meta's runtime.

#### Glimmer DFlash-2, `ShadowBurstDrafter` & Multi-Bank KV Cache (Metal)

`lunatic-local serve` automatically discovers a sibling `./dflash-Muse-Glimmer-*.gguf` or `./dflash/dflash-Muse-Glimmer-*.gguf` (such as Meta's [Q4_K assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf) or any of the 20 GGML quantizations; ~1.89 GiB including scratch for `Q4_K`) whenever `--n-draft > 0`, falling back gracefully to `--no-draft` if the combined target + assistant footprint exceeds the recommended Metal working set (or pass `--draft <path>` / `--no-draft` explicitly). Set `reasoning_effort: "none"` for direct-answer chat.

- **Markov-L2 Ranked Shortlist + Calibrated Best-First Tree (`Tree-8`/`Tree-16`/`Tree-32`, Default ON) & Viterbi Fallback:** On tight-UMA Macs, `propose_head` builds a ranked vocabulary shortlist sorted by trained rank-256 Markov selector L2 energy (`||pred||² + ||succ||²`: `65,536` rows on `< 22 GiB` heap, `98,304` rows on `22–48 GiB`, or zero-copy full `202,048` vocab on `>= 48 GiB` heap; override via `LUNATIC_DFLASH_VOCAB`), augmented with a 512-slot GPU-blitted dynamic prompt/output token ring (restored cleanly on `reset()`). By default, candidate selection builds a calibrated best-first tree (`build_calibrated_tree`, matching vLLM PR #78331 & GB10 CUDA) over the FP32 `15×16×16` transition lattice (`LUNATIC_GLIMMER_TREE=auto|0|8|16|32`, `LUNATIC_GLIMMER_TREE_TEMP` `inv_temp` default `0.65` or `LUNATIC_GLIMMER_TREE_TAU`, `LUNATIC_GLIMMER_TREE_BETA0`/`BETA_DEEP`/`GAMMA` default `1.0`), verifies it in one Metal pass via `f.flags == 2u` logical-depth `OP 17`/`OP 3` attention (`FP16` and `--kv-q8` KV) + `OP 9` logical-depth draft NeoX RoPE, walks greedy or lossless RNG-exact `T > 0` sampled paths on CPU, and compacts non-identity accepted paths in ascending depth order across all 52 target + 5 draft KV buffers (`0` copies on identity paths). Best-first prefix optimality preserves M4/M5 cost-line `N = 16 -> N = 8` truncation using `sum(node_probs)` (`LUNATIC_GLIMMER_DYN_VERIFY=0` disables; `LUNATIC_GLIMMER_TREE=0` reverts to the 15-step `16×16` Viterbi linear chain).
- **Default Timed `DraftPacer` + `ShadowBurstDrafter` (`BurstEdit`, with or without DFlash-2):** Timed cost-per-token pacing across prose, code, and structured tasks is active by default when `--n-draft` is not pinned (`LUNATIC_GLIMMER_PROSE=0` restricts neural drafting to repeated output structure). `ShadowBurstDrafter` (raw prompt + generated history + automatic JSON/diff shadow views + OpenAI `prediction`) proposes `N = 8..64` copy bursts verified via GPU `op 11` argmax — **including under `--no-draft`** with zero assistant memory overhead (`LUNATIC_SUFFIX=0` disables automatic shadow/prompt lookup).
- **4–6 Grow-on-Demand SWA + Global KV History Banks (`--slots 1`):** `serve` automatically allocates 4–6 grow-on-demand 512-row GPU KV banks (52-layer target SWA/Global KV + 5-layer DFlash-2 KV + exact-prompt `saved_logits` for zero-dispatch exact-repeat hits), checking live Metal 4 residency before allocating extra banks.
- **Greedy & Positive-Temperature (`T > 0`) Verification:** Greedy (`temperature: 0`) and positive-temperature (`temperature > 0`, single-draw coupling over target top-K/top-P/min-P preserving fixed-seed RNG parity) verify proposals in a causal batch. With `--kv-q8` and positive temperature, verification uses per-row reductions and the Metal output head to avoid amplifying KV rounding differences. `LUNATIC_DFLASH_PROFILE=1` logs round timings and proposal sources.

```bash
model=models/glimmer/Muse-Glimmer-1.5-30B-IQ2_XS.gguf
./target/release/lunatic-local info "$model" --ctx 4096
./target/release/lunatic-local bench "$model" --no-draft --pp 64 --n-gen 24 --iters 3
# Auto-discovers sibling dflash-Muse-Glimmer-*.gguf & enables 4-6 GPU KV history banks:
./target/release/lunatic-local serve "$model" --ctx 4096 --slots 1 --port 8080
```

#### Glimmer 1.5 vision on Apple Silicon Metal

`serve` auto-discovers a sibling `mmproj*.gguf` (or takes `--mmproj <path>`; `--no-mmproj` disables it) and registers it lazily: `0` UMA until the first image request, then the 50L `E = 1536, 16H × 96D` ViT runs on the native `vit_ops.metal` port, with the `d_head 96` windowed attention in `VIT_OP_ATTN_BIDIR_F16` op 2 using the `pc.a3` / `pc.b4` window bounds. Synthetic-checkpoint FP32-oracle parity `cos=0.99997`; real-checkpoint 50L encode on a 16 GiB M4 takes `3.17 s` at 448×448 (256 tokens), and the 4-layer real-shape bench measures `37.7 / 260.6 / 605.8 / 1809.2 ms` at 224×224 / 448×448 / 784×560 / 1120×840.

Limits on Metal: the ViT GEMMs carry F16 activations — `LUNATIC_VISION_Q8=8` (W8A8 int8 on `gemm_kq_wmma`) needs AMD RDNA int8 WMMA and the `128×64` Wave32 WMMA prefill (`use_vit_wmma`) is Linux-only, so the default keeps Q8_0-sourced weights and `LUNATIC_VISION_Q8=0` selects exact F16. DFlash-2 is skipped for image prompts (the drafter embeds by token id); draft-free `BurstEdit` still drafts, and image rows enter the prefix history as a per-row FNV-1a digest. A projector that does not fit the Metal 4 residency set fails once, latches off and leaves text serving intact (`LUNATIC_METAL4=0` is the escape hatch). Qwen4, Qwen3.5 and Inkling `mmproj` vision shares this encoder and the same lazy registration.

**16 GiB Apple M4 (`Muse-Glimmer-1.5-30B-IQ2_XS` + auto-discovered `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K`, Metal 4):** Both models fit inside the `11.84 GiB` Metal working set (`~11.0 GiB` total). Without drafting, plain `M=1` greedy decode reaches `9.01–9.22 tok/s` (`~76 GB/s` effective non-embedding weight rate). Leave drafting off for `Q3_K_M` on 16 GiB Macs (auto-discovery automatically skips the assistant when exceeding the working set).

Measured streaming HTTP `/v1/chat/completions` (`temperature: 0.0`, `reasoning_effort: "none"`, `--ctx 4096 --slots 1`) before vs. after auto-discovery, Viterbi DP + `65,536` Markov-L2 shortlist, `ShadowBurstDrafter`, and 4-bank SWA/Global KV caching:

| `Muse-Glimmer-1.5-30B-IQ2_XS` Workload (`16 GiB M4`) | Previous Default `serve` | Optimized Default `serve` | Speedup |
|---|---:|---:|---:|
| **Counting (`64–128` tok decode)** | `9.01 tok/s` *(22.88 w/ explicit `--draft`)* | **`28.89 tok/s`** *(auto DFlash-2 + Viterbi)* | **`3.21×`** *(+26.3% vs old `--draft`)* |
| **Python LRU Cache (`128` tok decode)** | `8.87 tok/s` *(with `--n-draft 15`)* | **`9.80–11.79 tok/s`** *(timed `DraftPacer`)* | **`+10.5%..+32.9%`** |
| **JSON Config Edit (`BurstEdit` decode)** | `8.91 tok/s` *(30.6 w/ explicit `--draft`)* | **`33.52 tok/s`** (**`39.78 tok/s`** w/ `--no-draft`!) | **`3.76×–4.47×`** |
| **Copy Numbered Ticket Lines (`128` tok)** | `9.12 tok/s` *(no draft)* | **`36.56+ tok/s`** | **`4.01×`** |
| **Rotated 3-Prompt Warm TTFT (`Count → LRU → JSON`)** | `1,170 / 1,326 / 1,053 ms` *(partial 1-slot)* | **`2.39 / 2.39 / 2.92 ms`** *(`100%` 4-bank hit)* | **`360×–555×` faster** |

#### Apple M4 Max (128 GiB) — Official Q4_K & Full-Quant Q8_0 Validation

Measured on Apple M4 Max (128 GiB unified memory, Metal 4 release build, pre-allocated Metal 4 residency). Baseline (`A`) vs optimized (`B`) interleaved `A1-B1-B2-A2` medians:

| Checkpoint | Weights | `pp512` (tok/s, A → B) | `pp2048` (tok/s, A → B) | Greedy `tg128` (tok/s) | DFlash-2 Counting (tok/s) | `glimmer_quality.py` |
|---|---:|---:|---:|---:|---:|---:|
| Official `INT4-Q4_K` | 14.61 GiB | 166.85 → 212.59 (+27.4%, rested) | 143.53 → 166.59 (+16.1%, rested peak 209.6) | 23.26 → 23.74 (+2.1%, rested) | 76.52 adaptive / 100.12 accel | 19/24 (`math 5/6, logic 4/6, code 4/6, extr 6/6`) |
| AtomicChat `Q8_0` | 27.58 GiB | 142.80 → 161.47 (+13.1%) | 141.13 → 170.55 (+20.8%) | 13.63 → 15.52 (+13.9%) | 53.99 adaptive / 57.40 accel | 19/24 (`math 6/6, logic 3/6, code 4/6, extr 6/6`) |

Additional M4 Max feature measurements on official `INT4-Q4_K`:
- **Positive-temperature DFlash-2 (`temperature: 0.6, top_p: 0.95`):** Counting accelerated from `19.77` (`--no-draft`) to `84.78 tok/s` (`4.29x`) with full `7/7`, `11/11`, and `15/15` accepted proposal rounds; prose (`LUNATIC_GLIMMER_PROSE=1`) measured `21.49` vs `20.86 tok/s`.
- **`Q8_0` KV cache (`--kv-q8` at `--ctx 16384`):** Estimated KV footprint dropped from `0.28 GiB` to `0.15 GiB` (`272 / 512` B/head, −46.9%), `--pp 2048 --n-gen 64` held `189.5–191.0` pp / `21.33–21.43` tg tok/s, and `glimmer_quality.py` matched FP16 on **24 / 24** replies and finish reasons (`19 / 24` accuracy).
- **`/v1/systemone` segmented decision batching (~1,500-token prefix, interleaved `A1-B1-B2-A2`):** These timings predate the parity fix. The current implementation groups suffixes by their standalone projection kernel and scores suffixes crossing a prefill chunk or tile split sequentially. Rebenchmark mixed lengths before relying on these speedups.
  - *Cold document prefix* (one-time ~1,500-token prefill included): `Q = 8` yes/no questions dropped from `11,508.7 ms` to `9,230.1 ms` (**1.25x**, max prob delta `1e-6`, `0.0` reverse-order delta); `Q = 16` dropped from `13,571.4 ms` to `10,726.1 ms` (**1.27x**, max delta `1.07e-4`, `0.0` reverse-order delta).
  - *Warm cached prefix* (isolating batched question suffix scoring): `Q = 8` dropped from `1,921.5 ms` to `1,381.2 ms` (**1.39x**, max delta `2e-6`, `0.0` reverse-order delta); `Q = 16` dropped from `3,815.3 ms` to `2,745.7 ms` (**1.39x**, max delta `3.5e-5`, `0.0` reverse-order delta).

### NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) on Apple Silicon

Native Metal 4 / Metal 3 backend (`NemoChonkMetal`) supporting both:
1. **GGUF across all 24 `.qsc` formats (including `MXFP4`, `16–512 GiB` UMA):** Full-resident zero-copy `.qsc` + optional `mtp-*.gguf` depth-3 speculative decoding on **`>= 48 GiB`** Macs, and automatic zero-swapout **Shortcut-MoE NVMe expert streaming** (`.moe.qsc` trunk + `DirectGgufPool` `F_NOCACHE` `pread` + `.moe.prof` + demand-paged `token_embd.weight`) on **`16–36 GiB`** Macs. Because Shortcut-MoE reads `x_shortcut` (`hc_moe_read` + `ffn_pre_exp_norm`) directly from pre-mixer streams, `NemoChonkMetal` runs the exact 512-expert router at block start and overlaps `[Ready Cache-Hit Experts + GDP/DSA Mixer + Shared Expert]` on the GPU with async NVMe DMA of missed experts (`StreamRecordedM1` Metal 4 command segments).
2. **Native Mistral Consolidated Safetensors (`>= 96 GiB` UMA):** Reads Mistral's 7 consolidated files directly (no conversion step), using MXFP4 routed experts, MXFP8 dense projections, `fp8_ds_mla` sparse KV cache, built-in depth-3 MTP speculative decoding, strip-mined prefill (`chunk=512`), and Metal 4 `RecordedCmd` replay. See the [Apple Silicon recipe](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-apple-silicon.md) for build and serving instructions.

Measured directly on **10-core Apple M4 (16.0 GiB UMA, `11.84 GiB` Metal working set, macOS 26.6.2, Metal 4)** via Shortcut-MoE NVMe expert streaming (`--ctx 8192 --chunk 512`, `kv=fp8_ds_mla`, `0` OS swapouts):

| Checkpoint (`95.2B` total / `6.7B` active) | Disk (`.gguf` + `.moe.qsc`) | Pinned Trunk + Wired Pool | Warm Load | `PP128` / `PP512` | Warm `TG64` / `TG128` (`perf_nemochonk`) | HTTP `serve` SSE | Swapouts |
|---|---|---|---|---:|---:|---:|---:|
| **`26.8G-DMix-IQ2_XXS.gguf`** (`KL 0.127`) | `24.92` + `2.78 GiB` | `2.78 GiB` + `6.78 GiB` (`4,444` slots = `31.0%`) | **`4.07 s`** | `46.6` / **`105.5 tok/s`** | **`13.5`** (`90.7%` hit) / **`11.4 tok/s`** (`84.4%` hit) | `8.0–9.8+ tok/s` | **`0`** |
| **`30.7G-DMix-Q2_K.gguf`** *(48 GB Mac tier, `KL 0.0924`)* | `28.21` + `3.35 GiB` | `3.35 GiB` + `6.21 GiB` (`3,617` slots = `25.2%`) | **`3.67 s`** | `35.5` / **`88.0 tok/s`** | **`11.7`** / **`10.5 tok/s`** (`81.4%` hit) | `6.2–8.5 tok/s` | **`0`** |

Community report (issue #239, `@gutelius`) on **Apple M2 Ultra (`Apple8`, 60-core GPU, 192 GiB UMA, macOS 26.7.4, `v0.7.1`)** running full-resident **`ggml-org` `MXFP4` GGUF + sibling `mtp-*-MXFP4.gguf`** (`51.02 GiB` / `161.28 GiB` working set, `kv=fp8_ds_mla`, `w=gguf-qsc`, greedy, `--reasoning-effort none`, `max_tokens=256`):

| Config (`M2 Ultra`, `MXFP4` GGUF) | 623-tok decode | 17.7K-tok decode | 623-tok prefill | 17.7K-tok prefill |
|---|---:|---:|---:|---:|
| Defaults (`--chunk 512`, MTP d3) | `34.9 tok/s` | `27.3 tok/s` | `1,977 ms` | `62.5 s` |
| **`--chunk 1024`** (MTP d3 / `--n-draft 2`) | `35.7` / **`37.2 tok/s`** | `26.6` / **`27.0 tok/s`** | **`1,639`** / `1,631 ms` | **`53.0 s`** |
| `--chunk 1024`, `--no-draft` | `26.9 tok/s` | `17.3 tok/s` | `1,564 ms` | `50.1 s` |

- **`--chunk 1024`** (Metal ceiling, now default for full-resident Metal while NVMe streaming keeps `512`) cuts prefill time **~15–17%** (**~18–21% faster**) vs `v0.7.1`'s default `512`; MTP d2/d3 delivers **+33–58%** decode over `--no-draft`; `3/3` NIAH pass at `8,251` (`24.3 s`), `32,713` (`97.8 s`), and `65,361` (`198.1 s`) tokens (`~330 tok/s`); `12/12` greedy MTP d3 vs `--no-draft` parity. See the [Apple Silicon recipe](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-apple-silicon.md#6-full-resident-gguf-benchmarks-on-192-gib-apple-m2-ultra-community-report-issue-239) for the full ablation table.

Measured directly on **Apple M4 Max (128 GiB UMA, macOS 27.2)** on native consolidated safetensors, `--chunk 512`, `recorded=true`, `kv=fp8_ds_mla`, `w=mxfp4+mxfp8`:

| Benchmark | Result | Notes |
|---|---:|---|
| Model load | **19.60–25.29 s** | `36.08 s` on cold 64K NIAH; `weights=51.93 GiB`, `total_alloc=52.89 GiB` @ 32K ctx / `53.51 GiB` @ 128K ctx (`info`: `53.52 GiB`) |
| `pp512` prefill | **701.9 tok/s** | median of 3 (`729.33 / 730.62 / 729.48 ms`), 3.45× vs `chunk=128` baseline (`203.4 tok/s`) |
| `pp2048` prefill | **597.9 tok/s** | median of 3 (`3,425.35 / 3,426.32 / 3,425.42 ms`) |
| `pp4096` prefill | **535.7 tok/s** | median of 3 (`7,578.52 / 7,646.16 / 7,958.87 ms`, peak `540.5 tok/s`) |
| `tg256` adaptive MTP | **39.9 tok/s** | median of 3 (`39.9 / 39.9 / 40.2`), `1.74 tok/verify` (`108/197`, `146` rounds), `draft=4.99 ms/rnd`, `verify=38.72 ms/rnd` (+10.2% vs plain) |
| `tg256` plain `M=1` | **36.2 tok/s** | 100% token-exact 256-token SHA-256 parity (`a10b7f683ca09f96...`) across `recorded`, `plain M=1`, `NO_RECORD=1`, `MPP=0`, and `MPP=1` |
| Agentic warm TTFT (4K → 64K) | **204.3–217.5 ms** | `99.7–100.0%` prefix-cache hit (`38.1×` @ 4K, `165.3×` @ 16K, `342.1×` @ 32K, `753.3×` @ 64K; cold `402.8 tok/s` / `162.6 s` @ 64K) |
| NIAH `32,768` / `65,536` tokens | **exact pass** | `"73918426"` recalled verbatim (`71.0 s` TTFT @ 32K, `141.3 s` TTFT @ 64K, `--ctx 131072`) |

Hardware note: Metal 4 MPP paths in `OP 10`/`OP 12` follow the `SUB_M=16, SUB_N=16` and `(N, M)` coordinate conventions for Apple10 (M5 NAX), but M5 hardware has not been benchmarked here.

Configuration notes: the Metal loader validates the checkpoint profile before allocating (`head_dim == 256` when FP8 DSA KV cache is enabled, one MoE MTP layer, FP8 indexer and latent RMSNorm enabled) and honors `moe.shortcut_moe_pos1` and `dsa.fp8_kv_cache` when disabled. `--slots` must be `1` for NemoChonk; `info` honors `--chunk` and reports the full workspace budget (`53.52 GiB` at `--ctx 131072 --chunk 512`, matching the measured `53.51 GiB` runtime allocation).

### Qwen3-TTS-12Hz Text-to-Speech (`0.6B` & `1.7B`) on Apple Silicon

First native Text-to-Speech model family in `lunatic-local` (`crates/lunatic-tts`, `lunatic-local speak`, `lunatic-local serve <tts_dir>` → `POST /v1/audio/speech`, `perf_tts`). Loads standard Hugging Face BF16/F16/F32 safetensors checkpoints (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`, `0.6B-CustomVoice`, `1.7B-CustomVoice`) with atomic `.ttsc` (`LTTS\x01`) packed weight caching, GPU FP32 text projection (`OP 23`), speaker + language Talker KV prefix caching, single-submit 15-step Code Predictor → Talker embedding chaining (`OP 21` + `OP 7` + `OP 24`), and race-free streaming 12 Hz vocoder convolutions (`SWA=72`, 24 kHz mono output).

Measured on **Apple M4 Max (Metal 4 & Metal 3)**, `Q8_0` Talker/CP + `F16` Vocoder, 3 runs, warm `.ttsc`, `--chunk-frames 4`, verified end-to-end with `cohere-transcribe-2.0-nano` round-trip transcription (`eos=3/3`, `prefix_hit=9.0`):

| Engine / Checkpoint | Median TTFA | `prep` | `prefill` | RTF | Speed (`12.5 Hz` frames/s) | Notes |
|---|---:|---:|---:|---:|---:|---|
| `mlx-audio` `0.6B-Base-bf16` *(ref)* | `89.8 ms` | — | — | `0.223` | `56.0 fps` (`4.48× RT`) | 160 tok reference, no EOS stop |
| **`lunatic-local` `0.6B-Base` (Metal 4)** | **`71.1 ms`** | **`1.2 ms`** | `17.2 ms` | **`0.209`** | **`59.9 fps` (`4.80× RT`)** | Metal 3 (`LUNATIC_METAL4=0`): `70.6 ms` TTFA, `0.207` RTF (`60.3 fps`) |
| **`lunatic-local` `0.6B-CustomVoice` (`ryan`, Metal 4)** | **`66.6 ms`** | **`0.9 ms`** | `16.1 ms` | **`0.199`** | **`62.7 fps` (`5.02× RT`)** | Metal 3 (`LUNATIC_METAL4=0`): `76.0 ms` TTFA, `0.228` RTF (`54.8 fps`) |
| **`lunatic-local` `1.7B-Base` (Metal 4)** | **`101.9 ms`** | **`1.1 ms`** | `38.7 ms` | **`0.249`** | **`50.2 fps` (`4.02× RT`)** | Metal 3 (`LUNATIC_METAL4=0`): `107.7 ms` TTFA, `0.264` RTF (`47.4 fps`) |

### Caramel-2 Text-to-Speech (`1.1B`, 48 kHz) on Intel Arc Xe3 Vulkan (Arc B390)

The Linux `gpu` build runs Caramel-2 through the Vulkan engine `model::caramel_vk` (`crates/model/src/caramel_vk/`): `caramel_vk.comp` (core ops), `caramel_voc.comp` (vocoder ops, no shared memory), and on Intel GPUs `caramel_xmx.comp` (`Linear` on `8×16×16` F16 cooperative matrices — 32×32 tile, BK = 32 double-buffered, WG = 128 = 8 SIMD16 subgroups, BF16 weights + F32 activations rounded to F16 in shared, FP32 accumulate; exact FP32 GEMV for `M ≤ 4` so the FSQ `round()` after the m = 1 backbone decode stays exact; `LUNATIC_CARAMEL_XMX=0` selects the FP32 SIMD path). The 2.20 GB `model.safetensors` is uploaded once (no sidecar), 6 fixed bindings, arena offsets 4-float aligned for vec4 reads. Verified with `naklecha/caramel-2` on **Intel Core Ultra X7 358H / Arc B390 (ANV, 23.16 GiB heap)**, `lunatic-local speak models/caramel-2 "Hey there, this is Caramel speaking on the Intel Arc." --voice caramel-2-female --tone happy` (default 8-thread CPU):

| Config | Audio | Engine time | RTF (RTFx) | prep / LM / flow / vocoder |
|---|---:|---:|---:|---|
| `steps=7, best_of=1` | 4.16 s (104 frames) | **1.84–1.91 s** | **0.44–0.46 (2.2–2.3×)** | 30–36 / 484–496 / 959–1,023 / 199–206 ms |
| `steps=16, best_of=1` | 3.52 s (88 frames) | 2.83 s | 0.80 (1.24×) | 40 / 409 / 2,055 / 171 ms |
| `steps=16, best_of=4` | 3.84 s (96 frames) | 7.53 s | 1.96 (0.51×) | 37 / 667 / 5,745 / 812 ms |

- **CPU FP32 oracle on the same host:** 2.56 s audio in 18.2 s (RTF 7.1, 0.14× RT) → Vulkan is **~9.7× faster at `steps=7, best_of=1`**.
- **A/B** (`steps=7, best_of=1`, 4.16 s audio): PR #357 F32 SIMD engine `3.46 s` (RTF 0.83) → vectorized Linear (vec4 BF16 weight loads via a `vec4` binding, BK=32 double-buffered tile, `m = 1` GEMV with 16-lane shuffle reduce), vocoder module split (282 → 200 ms) and the new subgroup attention (flow attn 1.14 → 0.245 ms/step) `2.78 s` (RTF 0.67) → **XMX `1.84 s`**, i.e. **`1.51×`** over the FP32 SIMD path.
- **Kernel bench** (`caramel2_vk_kernels::linear_bench`, 100 iters, cached weights, m = 22): `k=1024 n=4096` 0.197 → **0.159 ms** (1,164 GF/s), `k=1024 n=2048` 0.139 → **0.076**, `k=4096 n=1024` 0.418 → **0.234**, `k=2048 n=1024` 0.131 → **0.115**; m = 88 `1024×4096` 0.809 → **0.353 ms** (2.3×).
- **Parity:** prefill `lm_h` / `res_h` rel-rms `6.71e-3` / `5.55e-3` vs the MLX BF16 fixture (unchanged); Linear rel-rms `~2.1e-4` on the F16 XMX path (`~2e-7` on the exact FP32 `M ≤ 4` path); generated patch 0 `1.73e-4` / patch 1 `4.44e-3` vs the CPU oracle; batched-vs-single `<= 6.1e-3`; attention `2.6e-7`; vocoder **116.9 dB SNR** vs the MLX fixture, stream == buffered `0.0`; greedy deterministic across calls; exact Cohere Transcribe round-trip ("Hey there, this is Caramel speaking on the Intel Arc."); HTTP `serve` WAV + streamed PCM verified.
- **Shape:** the flow decoder's GEMMs read `416 MB` of weights per step and now run at ~75 % of the iGPU's DRAM ceiling; the `m = 1` backbone GEMV is already at ~100 GB/s (the ceiling). Tests: `caramel2_vk_kernels` (7 kernel parity tests vs CPU loops; Linear `m = 1, 4, 8, 11, 22, 44, 88`), `caramel2_vk` (8 engine tests incl. streaming).

### Caramel-2 Text-to-Speech (`1.1B`, 48 kHz) on Apple Silicon

Native Apple Silicon Metal flow-matching TTS engine for `naklecha/caramel-2` (`crates/model/src/caramel/`, `crates/model/src/caramel_gpu/`, `crates/model/src/caramel.metal`, exposed through `lunatic-local speak`, `lunatic-local serve <caramel_dir>`, and `lunatic-tts`). Loads BF16 safetensors zero-copy via `mmap` (no sidecar), keeps an FP32 residual stream with packed FP16 activations for `M > 4` into zero-staging Metal 4 `mpp::tensor_ops::matmul2d` (`device bfloat × device half -> float`, fused `QkvProj`, fused `GateUpSwiglu` `BM=32`, single-template `o_f16`/`down_f16` `BM=32`, active on Apple9 M4 and Apple10+ M5 NAX; `LUNATIC_ENABLE_NAX=0` selects the Metal 3 `simdgroup_matrix` fallback), single-submit-per-patch flow recording, GPU-batched `best_of` candidate scoring + −16 LUFS mastering (with optional `ffmpeg` Opus round-trip), and a native Metal streaming vocoder (125.2 dB SNR vs MLX, bit-exact stream vs buffered). Recipe: [`recipes/caramel-2/caramel-2-apple-silicon.md`](../recipes/caramel-2/caramel-2-apple-silicon.md).

Measured on **Apple M4 (10-core, 16 GiB, macOS 26.6.2)** (`lunatic-local speak models/caramel-2 --stdin-jsonl`):

| Mode / Prompt | Audio | `lunatic-local` (Metal 4 MPP) | RTF / Speed | MLX `caramel.py` |
|---|---:|---:|---:|---:|
| `--best-of 1 --steps 7` ("Hey, um... I'm Caramel. This is actually my voice.") | 4.00 s | **1.57 s** | **0.39 (2.54× RT)** | — |
| `--best-of 1 --steps 16` ("Wait, hold on... you actually got the apartment?") | 2.72 s | **2.12 s** | **0.78 (1.28× RT)** | 3.12 s (RTF 1.08) |
| `--best-of 1 --steps 16` ("Hey, um... I'm Caramel. This is actually my voice.") | 3.52 s | **2.69 s** | **0.77 (1.31× RT)** | 4.81 s (RTF 1.07) |
| `--best-of 4 --steps 16` ("Wait, hold on... you actually got the apartment?") | 2.24 s | **4.50 s** | **2.01** | — |
| Metal vocoder alone (`take0_patches.npy`) | 2.72 s | **55.6 ms** | **0.020 (49× RT)** | 125.2 dB SNR |

In a simultaneous 4-model `lunatic-local proxy` dubbing group ([`recipes/proxy/apple-silicon-m4-16gb-dubbing.yaml`](../recipes/proxy/apple-silicon-m4-16gb-dubbing.yaml): `Cohere Transcribe 2.0 Nano` `q4_1` + `Nemotron-3-Diarization` + `Hy-MT3-1.8B` `Q4_K_M` + `Caramel-2`) on the same 16 GiB M4, a 30.13 s 2-speaker 4-turn French dialogue dubbed into 29.60 s of 2-speaker 48 kHz English speech (`steps=16, best_of=1`) in **23.46 s total** (`590 ms` ASR+diarization, `1,926 ms` Hy-MT3, `20,945 ms` Caramel-2 for 27.20 s speech at RTF 0.77; `404 ms` English round-trip ASR+diarization recovered both speakers and all 4 turns verbatim).

#### Measure single-stream Glimmer on M5 Max

Use the same target and assistant for all trials. Run on an idle, plugged-in Mac with no other model servers. The script starts and stops each loopback server, warms it up, then measures **prose and counting separately**. It compares plain greedy, adaptive DFlash-2, and an experimental configuration with both matrix acceleration and timed drafting. Pass `--baseline /path/to/v0.5.10/lunatic-local` to use an older binary for the plain run.

```bash
cargo build --release --locked --features metal --bin lunatic-local
python3 scripts/bench_glimmer_metal.py \
  /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  /path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --trials 3 --tokens 128 --quality --output /tmp/glimmer-results
```

The report shows median time to first visible content and approximate decode rate (completion tokens minus one, divided by time from first content to stream completion). Prefix caches can be warm; per-trial JSON includes the cached token count. A changed reply hash, finish reason or token count fails the comparison. `--quality` also checks the 24 short replies and finish reasons. Check the logs for accepted proposals and verification times. Counting results do **not** predict prose speed.

To configure experimental options when running `serve`:

- With a DFlash-2 drafter, Qwen4 on macOS times its decode steps once per build, macOS version, model, context size and `LUNATIC_*`/`QWEN4_*` settings, and saves them in `~/Library/Caches/lunatic-local/qwen4-step-costs.txt`. They decide how many drafts to verify, never what is accepted, and with fixed costs the same greedy request makes the same decisions. `LUNATIC_SPEC_COSTS=refresh` times again (do so if the first load ran on a busy Mac); `LUNATIC_SPEC_COSTS=15,2.7,19,24.5,33` fixes the milliseconds of a plain step, a draft, and verifying 2, 4 and 8 tokens (ten numbers: T = 0, then T > 0). `LUNATIC_LOG_SPEC=1` prints them, and a `lunatic: decode` line per request that accounts for every step.
- `LUNATIC_ENABLE_NAX=0` opts out of Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator operations on `Apple10+` M5/M6+ Macs (NAX is enabled by default on `Apple10+` with macOS 26+). It selects the M1–M4 kernel variants for comparison; the ones that call `matmul2d` themselves (MoE and `64×64` dense prefill) still run on the accelerators. `LUNATIC_GLIMMER_MPP=0` opts out of Metal Performance Primitives on Metal 4 Macs (MPP is enabled by default on Metal 4, with automatic one-time fallback to SIMD if an MPP pipeline fails to compile); both keep FP32 inputs and accumulation, and different floating-point reduction orders can change close predictions.
- `LUNATIC_GLIMMER_KV_Q8=1` (or `--kv-q8`) enables `Q8_0` KV cache compression (272 B/head instead of 512 B/head FP16).
- `LUNATIC_GLIMMER_PROSE=0` restricts DFlash-2 drafting (when `--n-draft` is not pinned) to repeated output structure instead of the default timed cost-per-token `DraftPacer`. `LUNATIC_VERIFY_ROWS=all` disables dynamic `N = 16 → 8` margin truncation, `LUNATIC_DFLASH_VOCAB=<N>` overrides the Markov-L2 shortlist size (`0` = full `202,048` vocab), and `LUNATIC_DFLASH_PROFILE=1` logs round timings.

#### Check Glimmer quality

[AtomicChat's published neutral evaluation](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-GGUF/blob/main/results.json) reports perplexity 3.746 for IQ2_XS versus 3.132 for Q3_K_M and top-1 agreement with the reference of 81.42% versus 91.64% (16 chunks, 2,048 tokens each). These are publisher measurements, not local accuracy scores.

To check a running local server, run `python3 scripts/glimmer_quality.py /tmp/plain.json` without drafting, restart with `--draft`, then run `python3 scripts/glimmer_quality.py /tmp/adaptive.json --compare /tmp/plain.json`. The 24 short direct-answer prompts score normalized exact matches, including answer format, and separately compare raw replies and finish reasons. This is a small regression set, not a substitute for evaluating your actual tasks.

#### Reproduce Glimmer Metal checks without downloading weights

To isolate Q4_K performance on an idle Mac, run the following probe. It times both directions of the 6,656 × 19,968 feed-forward projections with synthetic weights. Compare `N=1` for greedy decode, `N=8/16` for short speculative blocks, and `N=32/64` for longer batches. Each result is the median of nine warmed samples of five dispatches each. GB/s counts encoded weight bytes per second, not measured DRAM traffic or end-to-end generation speed.

```bash
cargo test --release --locked --features metal -p model --lib q4_k_projection_bench -- --ignored --nocapture
cargo test --release --locked --features metal -p model --lib glimmer::tests::tree_micro_bench -- --ignored --nocapture
```

Measured **Apple M4 (10-core, 16 GiB UMA, macOS 26, Metal 4)** calibrated DFlash-2 tree component microbenchmark (`tree_micro_bench`, real 30B `32H / 2KV / D=128` shapes at `pos0 = 2048`, `window = 2048`, 52-layer single recorded command; end-to-end real-checkpoint Mac tok/s with calibrated tree vs Viterbi is unmeasured on this host without a local 30B GGUF):

| Stage (`tree_micro_bench`, Apple M4 Metal 4) | `N = 8` | `N = 16` | `N = 32` | Notes |
|---|---:|---:|---:|---|
| CPU `build_calibrated_tree` (`15×16×16` lattice) | `9.34 µs` | `10.20 µs` | `14.55 µs` | Runs on host UMA readback |
| 52L `OP 17` Tree vs `OP 17` / `OP 18` Linear (`FP16` KV) | `18.40` vs `18.71` / `21.70 ms` | `32.34` vs `32.93` / `36.32 ms` | `62.39` vs `63.47` / `65.52 ms` | Zero tree attention overhead (`-11%` vs `OP 18` @ `N=16`) |
| 52L `OP 17` Tree vs `OP 17` / `OP 18` Linear (`Q8_0` KV) | `21.53` vs `21.95` / `23.93 ms` | `38.05` vs `38.84` / `40.66 ms` | `73.88` vs `75.32` / `73.87 ms` | Parity verified vs dense FP32 ref (`OP 3` & `OP 17`) |
| 52L Target + 5L Draft KV Compact (`emitted = 4 / 8 / 16`) | `0.736 ms` (`171` copies) | `1.380 ms` (`399` copies) | `2.752 ms` (`855` copies) | Worst-case non-identity path (`0.000 ms` on identity) |

The optional fixture generator requires Python `gguf` and `numpy`. It writes a reduced-width 52-layer graph with synthetic weights and reference logits, not a chat model.

```bash
d=$(mktemp -d)
python3 scripts/glimmer_reference.py "$d" --extended  # alternatively --iq2, --mixed, or no flag for Q4_K
GLIMMER_GGUF="$d/fixture.gguf" GLIMMER_REFERENCE="$d/logits.f32" \
  cargo test --locked --features metal -p model --lib glimmer:: -- \
    --include-ignored --test-threads=1 --nocapture
```

#### Head-to-head against muse-inference

Run one server at a time on the **same Mac**. Use the Glimmer 1.5 INT4 target with matched context, sampling and a single client. Keep Meta's optimized Metal kernels enabled. Set `--concurrency 1` on Meta's server and `--slots 1` here. Record the builds and flags, including whether Meta's server uses DFlash. Chat templates differ, so check the prompt counts.

```bash
# With muse-inference serving on 8000:
python3 scripts/compare_glimmer.py record /tmp/meta.json --port 8000
# Stop Meta's server, then launch lunatic-local on 8080:
python3 scripts/compare_glimmer.py record /tmp/local.json --port 8080
python3 scripts/compare_glimmer.py compare /tmp/meta.json /tmp/local.json
```

This measures warmed, single-request end-to-end tokens/s including prefill and HTTP, not pure decode. It reports median paired speedup only for tasks where every pair has identical visible text, finish reason and token counts. `null` means inspect the recorded responses, not a speed win. Repeat in reverse order to check thermal effects. These scripts do not establish model quality or peak hardware throughput.


### Nemotron-3-Diarization (speaker diarisation) on Apple Silicon Metal

`nvidia/Nemotron-3-Diarization` labels who spoke when, up to 8 speakers, over whole recordings of any length (offline mode: 340-frame chunks, 40 frames of look-ahead, 264-frame speaker cache). It does not transcribe. `lunatic-local diarize` writes RTTM or JSON, and `transcribe --diarizer` / `serve --diarizer` attach its speakers to Cohere Transcribe 2.0 or Nemotron 3.5 ASR words. Runs on Apple Silicon Metal ([Apple Silicon recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-apple-silicon.md)), [AMD RDNA 3.5 Vulkan](#nemotron-3-diarization-on-amd-rdna-35-radeon-890m), [Intel Arc Vulkan](#nemotron-3-diarization-on-arc-b390), NVIDIA Ampere CUDA ([RTX 3090 recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-rtx3090.md)), NVIDIA Blackwell CUDA ([Blackwell CUDA recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-blackwell.md)) and NVIDIA DGX Spark (`sm_121a`, [DGX Spark recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md)).

All figures below are **measured** on an Apple M4 Max (64 GB, `hw.memsize` 68,719,476,736 B) with `lunatic-local` built `--release --features metal`. Each states the commit it was measured on, named as it is on this branch (based on lunatic-local `c30cd85`); `2916c7d` is the diariser as submitted. The `2916c7d` speed row and the timings, memory, DER and parity that follow it were measured on `2916c7d` on `c30cd85`, in one session with nothing else on the GPU. The other speed rows and the step profile were measured during tuning, on earlier lunatic-local bases.

**Speed** (`perf_diar --runs 3 --warmup 1`, median, 99.7 min Lisp talk, 5983.4 s, 16 kHz mono WAV). Each row was measured in its own session, and the same binary's speed differs by up to about a third between sessions, so compare figures within a row, not across rows:

| commit | change | total | RTFx |
|---|---|---:|---:|
| `21737e1` | first complete engine (mel, embed, 220 encoder steps, speaker cache) | 5.21 s | 1149 |
| `ca33fdb` | each chunk's log-mel is computed during the previous step | 5.98 s (6.22 s before, medians of the 10 pairs outside two contention spikes; faster in 11 of all 12 alternating pairs, the slower one being a spike pair, 6.05 s vs 9.22 s) | |
| `513e615` | split-K `o_proj` and `fc2`, partials added by the next LayerNorm | 4.55 s (4.93 s before; 13 of 14 gated pairs faster, median 7 %) | |
| `513e615` | alternated with `21737e1` in one pair with the GPU otherwise idle | 4.39 s (5.27 s for `21737e1` in that pair) | 1364 (1134) |
| `2916c7d` | the diariser as submitted (no diariser change since `513e615`), on `c30cd85`; median of ten `perf_diar` runs (5.68 to 6.38 s) | **6.11 s** | **979** |

- Reference: PyTorch f16 (`tools/diar_reference/run_reference.py --device mps --dtype f16`, features plus model) on the same GPU and file, alternated with `perf_diar` at `2916c7d` in three pairs: 7.84, 6.57 and 6.54 s against 6.02, 5.80 and 6.01 s. The port was faster in every pair, by 9 to 30 %. In two earlier sessions the same diariser code took 4.60 s (PyTorch 5.63 s) and 5.62 s (PyTorch 6.79 and 7.29 s).
- `c30cd85` changes the shared `qwen4_mm` GEMM's shared-memory tile padding, which the diariser's GEMMs use. Alternated with the same diariser code on the previous base (`ecf2582`) in seven pairs, the median difference was +26 ms (0.4 %), and `2916c7d` was faster in 3 of the 7: no difference within the noise.
- `lunatic-local diarize` on the same file at `2916c7d`: 5.21 and 5.16 s total, 5.11 and 5.06 s of it in the encoder steps (1149x and 1160x real time).
- Noise: during tuning the GPU was shared with a running Qwen4 server and other work. The same binary run against itself differed by -10.9 to +14.0 % in paired runs, so a single pair resolves nothing under about 15 %. Only changes that were faster in nearly every alternating pair were kept. In the `2916c7d` session `profile_step` gave a whole step of 25.2 to 29.0 ms on both bases (attention 7.6 to 8.1 ms), against 19.47 ms in a quiet session: the session, not the code, sets the speed.
- Step profile at `513e615` (`profile_step`, a 684-frame step, GPU idle, whole step 19.20 ms, down from 21.55 ms at `21737e1`; 19.47 ms at `2916c7d`): attention 5.03 ms (26.2 %), `fc2` 3.97 ms (20.7 %), `fc1` 3.92 ms (20.4 %), `qkv` 3.21 ms (16.7 %), `o_proj` 1.27 ms (6.7 %), LayerNorm 0.73 ms (3.8 %), RoPE split 0.33 ms (1.7 %), GELU 0.18 ms (0.9 %).
- Tried and not kept (no gain over the whole file beyond noise, or slower): smaller GEMM tiles (32x16), a 32-query-row attention kernel, f16 accumulation.
- **Open tuning candidate: attention.** At about 26 % of a step it is the largest single kind. A new kernel (for example 64-key blocks with fewer barriers and rescales) is estimated, not measured, to give 3-5 % and has not been built. The GEMMs already fill their last wave of threadgroups; a faster GEMM would mean changing the shared `qwen4_mm` kernel.

**Memory** (99.7 min file, `lunatic-local diarize` at `2916c7d`):

| measure | value |
|---|---:|
| maximum resident set size (`/usr/bin/time -l`) | 846,921,728 B (about 847 MB) |
| macOS peak memory footprint (counts GPU-mapped memory) | 1,229,980,992 B (about 1.23 GB) |

Weights are 189.7 MiB resident on the GPU (207.6 MiB with step scratch), plus 2 KiB of embeddings per 80 ms encoder frame (about 88 MiB, 92 MB, per hour of audio). With Cohere Transcribe 2.0 Full loaded beside it for `transcribe --diarizer`, the ASR engine holds 4117.8 MiB and the diariser 207.6 MiB.

**Accuracy** (measured on `2916c7d` unless noted):

- AMI, 6 meetings (EN2002b, ES2004b, ES2004c, IS1009a, TS3003a, TS3003b), forced-alignment reference RTTMs, 0 s collar, overlap scored, 7763.5 s of speech scored. Pooled DER **8.44 %** (miss 3.98, false alarm 3.45, confusion 1.02), the same as at `513e615`; 8.47 % at `21737e1`. The Transformers reference run on the same six meetings scores 8.46 %. The model card's 9.25 % is over all AMI test meetings, a different and larger set.
  - Per meeting: EN2002b 12.48 %, ES2004b 6.42 %, ES2004c 5.57 %, IS1009a 19.23 %, TS3003a 8.93 %, TS3003b 5.65 %. Speed 1211-1272x real time.
- Step parity against the f32 CPU reference (teacher-forced, every 10 ms row after sigmoid; bound 0.02), worst absolute probability difference: 0.0012 on a 10 s memo, 0.0018 on a 2 min clip, 0.0128 on EN2002b, 0.0016 on a 27.2 s clip with an odd length. PyTorch f16 measured 0.0154-0.0181 in the earlier validation run.
- Free-running frame agreement with the reference at threshold 0.5: 0.99971 on the 2 min clip, 0.99749 on EN2002b (bound 0.98).
- Word speaker labels from `transcribe --diarizer` (Cohere Transcribe 2.0 Full), compared with AssemblyAI's labels on three long recordings at `21737e1`: Lisp 99.77 %, Agentics 98.91 %, Distributed Databases 99.18 % (AssemblyAI speakers B and C treated as one). The Transformers reference gives 99.79 %, 98.89 % and 99.19 %. Every 10-minute window was at least 98.59 %.
- Single speaker: a 31 s memo and a 62.5 min talk each give exactly one speaker.
- Long audio at `513e615`: 598,342 probability rows for 95,734,784 samples (samples / 160), 2 speakers, 1841 segments.

### Voice ID (SpeechBrain ECAPA-TDNN speaker embeddings) on Apple Silicon CPU

`lunatic-local` Voice ID (`ecapa_tdnn_speaker`) runs 80-bin SpeechBrain fbank + FP32 ECAPA-TDNN + `mean_var_norm_emb` with 192-dimensional unit embeddings and stateless open-set cosine matching; the CPU engine is the portable backend; the GPU engines are NVIDIA CUDA ([x86 CPU and RTX 3090](#voice-id-speechbrain-ecapa-tdnn-speaker-embeddings-on-x86-cpu-and-nvidia-rtx-3090-cuda-sm_86)), Linux Vulkan ([AMD RDNA 3.5](#voice-id-speechbrain-ecapa-tdnn-speaker-embeddings-on-amd-rdna-35-vulkan-radeon-890m)) and Apple Silicon Metal ([Metal](#voice-id-speechbrain-ecapa-tdnn-speaker-embeddings-on-apple-silicon-metal)), all reproducing the CPU embedding to cosine `1.0`. All figures below are **measured** on an Apple M4 (10 cores, 16 GiB unified memory, macOS 26.6.2 `25G83`), `perf_voice_id` from commit `7893c68` (engine unchanged from `a1e41cf`), built `cargo build --release --locked --no-default-features --features cpu`. Checkpoint: `speechbrain/spkrec-ecapa-voxceleb` revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` exported by `tools/voice_id_reference/export_ecapa.py` (`model.safetensors` 83,246,892 bytes, SHA-256 `1e730b868567dc6b6cddb5c842112797ee27cc005d1609f4a6889523b62aa826`, compatibility key `ecapa_tdnn_speaker:v1:192:1e730b868567dc6b`; uncalibrated — no `operating_point`).

**Embedding latency and memory** (`perf_voice_id --model <spk_dir> --wav <wav> --runs 3 --warmup 1`, median of 3 runs after 1 warmup; the 1.5 s fixture row used `--runs 5` on the SpeechBrain golden `audio.wav`; the other clips are generated harmonic/syllable 16 kHz mono WAVs, so this measures engine cost, not dataset accuracy):

| clip duration | measured `speech_ms` | embedding median | RTFx | peak RSS |
|---:|---:|---:|---:|---:|
| 1.50 s (SpeechBrain golden fixture) | 1000 | **340.8 ms** (min 340.1, max 345.5) | **4.4×** | 170.7 MB |
| 1.50 s (synthetic) | 1220 | 344.7 ms | 4.4× | 170.7 MB |
| 5.00 s | 4300 | 1056.0 ms | 4.7× | 170.6 MB |
| 15.00 s | 12900 | 3166.3 ms | 4.7× | 240.5 MB |
| 30.00 s (the engine's single-pass window) | 25800 | 6389.7 ms | 4.7× | 405.5 MB |

Cold load (file read + SHA-256 verification + safetensors parse) was **141.7–184.2 ms** across these runs. RSS grows with clip length (30 s clip: 405.5 MB).

**Candidate matching** (`SpeakerRecognizer::match_embedding`, single 192-d query against synthetic 192-d unit candidates, median of 3, `--gallery-sizes 10,50,100,1000`):

| gallery candidates | median latency | matches/s |
|---:|---:|---:|
| 10 | 0.0049 ms | ~205,000 |
| 50 | 0.0223 ms | ~44,900 |
| 100 | 0.0443 ms | ~22,600 |
| 1,000 | 0.4410 ms | ~2,270 |

(Per-clip medians across the five clips were 0.0045–0.0049 ms, 0.0222–0.0297 ms, 0.0442–0.0541 ms and 0.4406–0.4695 ms at 10 / 50 / 100 / 1,000 candidates.)

**Parity against upstream SpeechBrain** on the golden fixture (`perf_voice_id --parity <ref_dir>`, and `VOICE_ID_REF_DIR=<ref_dir> cargo test --release --locked --no-default-features -p model --lib speechbrain_reference_parity -- --ignored --nocapture`): fbank max |diff| **3.43e-5**, embedding max |diff| **6.71e-7**, cosine **1.000000** (`PASS`; bounds 1e-4 / 0.99999).

```bash
# Build and measure.
cargo build --release --locked --no-default-features --features cpu --bin perf_voice_id --bin lunatic-local
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav \
  --runs 3 --warmup 1 --parity /tmp/voice-id-ref
# add --json for a machine-readable report
```

**Milestone D dataset calibration (completed):** Evaluated with `tools/voice_id_reference/eval_voice_id.py` against Radeon 890M Vulkan `serve models/ecapa-tdnn-voxceleb` (`model_key = ecapa_tdnn_speaker:v1:192:e980bb75f097ab8e`, `cosine = 1.0` vs CPU/CUDA/Metal) and `lunatic-local diarize` on **LibriSpeech** (`dev-clean` + `dev-other` + `test-clean` + `test-other`, 146 speakers, 11,089 utterances) and **AMI Meeting Corpus** (12 held-out meetings `IS1009b-d`, `ES2004b-d`, `TS3003b-d`, `EN2002b-d`, 47 diarized speaker tracks, enrolled from session `a`, `N = 50` gallery with 34 LibriSpeech distractors). Locked `OPERATING_POINT` in `tools/voice_id_reference/export_ecapa.py`: `{"accept_threshold": 0.50, "ambiguity_margin": 0.10, "min_speech_ms": 1000, "overlap_threshold": 0.3}`. At that operating point: 1:1 EER **`0.830%`** (3-clip centroid vs `0.945%` max-sample) / `1.342%` (1-clip); open-set 1:N at **`N = 50`**: **`94.32%` recall / `0.679%` false-ID / `0.000%` wrong-ID** (3-clip) and **`87.72%` recall / `0.368%` false-ID / `0.000%` wrong-ID** (1-clip), with `95.5%` probe coverage; at `N = 100` an override of `accept_threshold = 0.55` yields `91.81%` recall / `0.229%` false-ID (3-clip); on AMI diarized attribution (`N = 50`, `overlap_threshold = 0.3`), **47/47 (`100.0%`) accuracy** (3-clip) / **44/47 (`93.62%`)** (1-clip) with **0/47 (`0.00%`)** leave-one-team-out unknown false-ID. Full curves and commands: [recipes/voice-id/README.md](../recipes/voice-id/README.md#6-calibration-milestone-d).

### Voice ID (SpeechBrain ECAPA-TDNN speaker embeddings) on x86 CPU and NVIDIA RTX 3090 CUDA (`sm_86`)

Same engine family and checkpoint as the Apple Silicon section above, measured on an AMD EPYC 7262 host (8 cores / 16 threads) and one RTX 3090 (driver `620.70.10`, CUDA 13.5). `perf_voice_id` (synthetic syllable-modulated 16 kHz clips, median of 3–5 runs after 1 warm-up). The CUDA engine (`cuda::EcapaCuda`: GPU SpeechBrain fbank + FP32 ECAPA-TDNN, zero cuBLAS) reproduces the CPU engine to `cosine 1.00000000` / max `|diff|` `<= 7.6e-6` on the real checkpoint (`VOICE_ID_DIR=<spk_dir> cargo test --release --no-default-features --features cuda -p cuda --test voice_id_cuda -- --ignored --nocapture`).

| clip duration | speech_ms | CPU (8-core x86) | RTF | **RTX 3090 CUDA** | **RTF** | speed-up | Apple M4 CPU (reference) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.50 s | 720 | 603 ms | 2.5 | **9.0 ms** | **167** | 67x | 340.8 ms |
| 5.00 s | 3320 | 1,881 ms | 2.7 | **10.5 ms** | **476** | 179x | 1,056 ms |
| 15.00 s | 12,900 | 7,204 ms | 2.1 | **15.3 ms** | **980** | 471x | 3,166 ms |
| 30.00 s | 21,320 | 16,098 ms | 1.9 | **23 ms** | **1,300** | 700x | 6,390 ms |
| 45.00 s (two 15 s windows) | — | 20,911 ms | 2.2 | **41 ms** | **1,100** | 507x | — |

The CPU column includes the CPU SpeechBrain fbank (36.7 ms at 5 s, 220 ms at 30 s), which the CUDA path also moves on-chip (`vi_fbank_db` + `vi_fbank_norm`); the network forward alone is ~20 ms for a 30 s clip (~150 kernel launches; `vi_gemm` ~4.3 TFLOPS FP32 on the tiled 128x128x8 kernel). Device memory ~340 MiB; cold load 0.35 s after the CUDA context exists (1.38 s including context creation). Candidate matching is unchanged (CPU, `10` / `50` / `100` / `1,000` candidates: `0.010` / `0.051` / `0.103` / `1.03` ms on this host).

**Optimized CUDA Engine on NVIDIA RTX 4090 (`sm_89` running `sm_86` cubin, 128 SMs, AMD EPYC 7742 host):** Double-buffered TF32 Tensor-Core GEMMs (`vi_gemm_tf32_{32x32,64x64,128x128}` via `mma.m16n8k8`, `0` `ptxas` spills across `sm_86`/`sm_120a`/`sm_121a`, `LUNATIC_VOICE_ID_FP32=1` opt-out), fused `bias + ReLU + BN + Tanh` epilogues (eliminating 28 `vi_post` passes), algebraic ASP global-context factorization (`-3×` `asp_tdnn` FLOPs, `-108.5 MiB` VRAM: `338.8 → 230.3 MiB`), warp-per-row `N=1` `vi_gemv` (`fc` `0.909 → 0.013 ms`, `se` `0.536 → 0.036 ms`), coalesced `[n_fft, 208]` fbank + direct channel-major output (`fbank` @ 30 s `2.40 → 0.30 ms`), fused `im2col + add` + direct Res2Net writes, pinned `HostMappedBuffer` I/O, zero-copy 16 kHz `embed_pcm`, `Mutex` thread safety (32 concurrent HTTP `/v1/audio/embeddings` across 8 clients: `max_diff = 0.0`, **`301.2 req/s`**), and bounded LRU CUDA Graph capture (`LUNATIC_VOICE_ID_NO_GRAPH=1` opt-out):

| clip | RTX 4090 Baseline | **RTX 4090 Optimized (TF32 + Graph)** | **RTFx** | Speedup vs Base | Speedup vs CPU | Cosine / `max\|diff\|` vs CPU |
|---|---:|---:|---:|---:|---:|---|
| 1.50 s (`T=151`) | `6.3 ms` (`238×`) | **`1.2 ms`** (`1.17 ms` GPU) | **`1,286×`** | **`5.25×`** | `380×` | `0.99999875` / `3.29e-4` |
| 5.00 s (`T=501`) | `6.8 ms` (`730×`) | **`1.8 ms`** (`1.67 ms` GPU) | **`2,776×`** | **`3.78×`** | `1,142×` | `0.99999982` / `1.25e-4` |
| 15.00 s (`T=1501`) | `9.4 ms` (`1,593×`) | **`3.3 ms`** (`2.81 ms` GPU) | **`4,545×`** | **`2.85×`** | `2,639×` | `0.99999976` / `1.97e-4` |
| 30.00 s (`T=3001`) | `13.5 ms` (`2,226×`) | **`4.9 ms`** (`3.84 ms` GPU) | **`6,070×`** | **`2.76×`** | `3,770×` | `0.99999982` / `1.32e-4` |
| 45.00 s (3× 15 s) | `26.2 ms` (`1,720×`) | **`9.9 ms`** | **`4,533×`** | **`2.65×`** | `2,598×` | `0.99999988` / `9.09e-5` |
| Diarized 7-spk (`97.6 s` demo) | `53.0 ms` `voice_id_ms` | **`16.8–18.0 ms`** `voice_id_ms` | — | **`3.0×`** | — | `7/7` speakers `cos ≥ 0.99999978` |

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_voice_id
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 7 --warmup 2 --profile [--device cpu]
./target/release/lunatic-local embed-voice models/ecapa-tdnn-voxceleb clip16k.wav --device 0 --json
```

### Voice ID (SpeechBrain ECAPA-TDNN speaker embeddings) on AMD RDNA 3.5 Vulkan (Radeon 890M)

The Linux Vulkan engine (`model::speaker_embedding::EcapaVk`: GPU SpeechBrain fbank + FP32 ECAPA-TDNN in two shader modules over a single arena buffer, no tensor cores, no cooperative matrix) reproduces the CPU engine to **`cosine 1.00000000`** on both the synthetic checkpoint (network max `|diff|` `4.3e-7`, fbank max `|diff|` `5.4e-4`) and the **real pinned `speechbrain/spkrec-ecapa-voxceleb` export** (all 23 layer taps `max_abs <= 1.91e-4`, `cosine 1.00000000` across `1 s`–`45 s`); candidate profiles enrolled on CPU, CUDA, Metal, or Vulkan carry over unchanged.

Measured on **AMD Ryzen AI 9 HX 370 (Zen 5) / Radeon 890M (RADV STRIX1)** with the real exported checkpoint (`model.safetensors` `83,250,532` bytes, `268.6 MiB` GPU arena, cold load `139.6–170.1 ms` Vulkan / `71.8 ms` CPU):

| clip | **Radeon 890M Vulkan** | **RTFx** | Zen 5 CPU (`--device cpu`) | Speedup vs CPU | Cosine vs CPU |
|---:|---:|---:|---:|---:|---:|
| 1 s | **9.0 ms** *(6.7 ms warm)* | **111×** *(150×)* | 229.5 ms | **25×** *(34×)* | `1.00000000` |
| 5 s | **15.4 ms** | **325×** | 950.8 ms | **62×** | `1.00000000` |
| 11.00 s (`jfk.wav`, `perf_voice_id` median 5 runs) | **29.6 ms** (`397.9 MB` RSS) | **371.3×** | 2,161.0 ms (`5.1×`) | **73×** | `1.00000000` |
| 15 s | **36.6 ms** | **410×** | 2,945.5 ms | **80×** | `1.00000000` |
| 30 s | **67.9 ms** | **442×** | 6,014.5 ms | **89×** | `1.00000000` |
| 45 s (two 15 s windows) | **110.9 ms** | **406×** | 8,767.1 ms | **79×** | `1.00000000` |

- **Gallery matching (`perf_voice_id` on `jfk.wav`, Vulkan)**: `0.0156 / 0.0788 / 0.0600 / 0.6025 ms` at `10 / 50 / 100 / 1,000` candidates (`~1,660 matches/s` at 1,000).
- **Full Strix Point triple stack (`serve models/tinyasr --diarizer models/nemotron-3-diarization --speaker-model models/ecapa-tdnn-voxceleb`)**: 22.84 s 2-speaker clip (`verbose_json`, `diarize=true`, `identify_speakers=true`, `return_speaker_embeddings=true`, `accept_threshold=0.35`, `ambiguity_margin=0.05`) completed in **`276.4 ms` wall (`82.6× RT` end-to-end)**: TinyASR Zen 5 CPU `194.0 ms`, Vulkan diarizer `27.4 ms`, Vulkan Voice ID `45.9 ms`, matching both speakers (`A -> jfk`, `B -> caller_en`) and returning both 192-d embeddings.

Arena 268.6 MiB (weights repacked into 16-wide k blocks at load, fbank tables, scratch and a 32 MiB split-K partials region). The network is GEMM-bound: the FP32 tiled GEMM (`128 x 64` rows x frames per 128-thread workgroup, 16-deep k-step, fused bias / ReLU / folded-BatchNorm / tanh epilogue, activations gathered in the loader) sustains ~2 TFLOPS on this part, and the `3072 x 3072` MFA projection alone is ~35% of the FLOPs.

```bash
cargo test --release --locked -p model --test voice_id_vk -- --nocapture                     # parity on the synthetic tiny checkpoint
VOICE_ID_DIR=/path/to/ecapa-tdnn-voxceleb cargo test --release --locked -p model --test voice_id_vk -- --ignored --nocapture   # real-checkpoint parity + latency
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 3 --warmup 1      # backend=vulkan
```

### Voice ID (SpeechBrain ECAPA-TDNN speaker embeddings) on Intel Arc Xe3 Vulkan (Arc B390)

The same `model::speaker_embedding::EcapaVk` kernels run on Intel Arc through ANV (`backend=vulkan`, `268.6 MiB` GPU arena, cold load `207–241 ms`, `363–380 MB` peak RSS), with the **64-row GEMM tile** (`vi_gemm_tile`: vendor `0x8086` → `64×64`, 32 accumulators/thread; the default `128×64` tile spills on Intel Xe's 128-GRF file — 30 s network `609 → 45 ms`, 1 s `39 → 7.6 ms`). Real pinned `speechbrain/spkrec-ecapa-voxceleb` export (`233` tensors, `model_key ecapa_tdnn_speaker:v1:192:e980bb75f097ab8e`) on **Intel Core Ultra X7 358H / Arc B390** (`perf_voice_id` medians, `--device cpu` = this host's x86 CPU):

| clip | **Arc B390 Vulkan** | **RTFx** | x86 CPU | Speedup vs CPU | Cosine vs CPU |
|---:|---:|---:|---:|---:|---:|
| 1 s | **7.0 ms** | 144× | ~270 ms | ~38× | `1.00000000` |
| 1.5 s | **7.7 ms** | 194× | 333–340 ms | ~44× | `1.00000000` |
| 5 s | **9.6 ms** | 522× | 1,481–1,494 ms | ~155× | `1.00000000` |
| 11 s `jfk.wav` | **17.9 ms** (`380 MB` RSS, 1,000-candidate gallery `0.49 ms`) | 616× | 3,296 ms | 184× | `1.00000000` |
| 15 s | **23.0 ms** | 651× | 4,843–4,952 ms | ~211× | `1.00000000` |
| 30 s | **45.7 ms** | 657× | 10,941–11,049 ms | ~240× | `1.00000000` |
| 45 s | **58.0 ms** | 638× | 14,449–14,621 ms | ~250× | `1.00000000` |

- Medians of 5 runs after 2 warmups (`perf_voice_id --runs 5 --warmup 2`, cold load `234–239 ms`). The fbank frontend reads the cos/sin tables transposed as `[n_fft][n_bins]` (bin-consecutive coalesced loads), handles `VI_NF = 8` frames per workgroup, and drops the dB shared tile (frame max reads the just-written global rows) so shared stays 25.6 KiB: 30 s stage profile **fbank 16.9 → 4.5 ms**, net unchanged (`44.2` vs `44.4 ms`), total `61.1 → 48.9 ms` (`614×` RT). A 2× unroll of the DFT `s` loop was neutral (`4.5 → 4.8 ms`) and reverted.
- Worst layer tap `fc` `max_abs 1.77e-4` (Radeon `<= 1.91e-4`), others `<= 1.1e-4`; synthetic `voice_id_vk` tests pass (tiny fbank `max_abs 1.68e-4`, embedding `4.17e-7`); on par with / faster at 11–45 s than Radeon 890M (`29.6 ms` jfk, `67.9 ms` @ 30 s).
- HTTP warm `/v1/audio/embeddings` (measured before the fbank change; the fbank change trims ~1–12 ms more): 1.5 s 7.5 ms, 5 s 17 ms, 11 s 34 ms, 15 s 40 ms, 30 s 84 ms; `/v1/audio/voiceprints/identify` matched `(jfk)` with thresholds, `400 model_uncalibrated` without; triple stack (`serve models/tinyasr --diarizer models/nemotron-3-diarization --speaker-model <spk_dir>`) diarised `identify_speakers=true` → `speaker_identities [{A, matched, jfk}]` + 192-d embedding, `0.16–0.22 s` wall. Stage profile (`ecapa_vk_stage_profile`): 30 s `fbank 4.5 ms / net 44.4 ms` (`48.9 ms`, `614×` RT; was `fbank 15.1 / net 45.3 ms`).

### Voice ID (SpeechBrain ECAPA-TDNN speaker embeddings) on Apple Silicon Metal

The same `model::speaker_embedding::EcapaVk` engine runs on Apple Silicon through the Metal shim (`metal` feature, the default macOS build). The fbank ops (`8, 9`, `voice_id_fbank.comp`) are transpiled to MSL (25.6 KiB of static threadgroup memory, inside Metal's 32 KiB limit); the network ops (`0..=7`) are a **native Metal port** (`crates/vk/metal_shaders/voice_id_ops.metal`, same arena layout, `PcVi` push-constant ABI and op numbering as `voice_id_ops.comp`), because an Apple GPU gives a thread ~64 FP32 registers before spilling: the Vulkan GEMM tile (16 rows x 4 frames = 64 accumulators per thread) ran at **0.23 TFLOPS** on an M4 (455 ms for the 30 s network pass), the native 8 x 4 = 32-accumulator tile (`VI_GEMM_BN = 64` on macOS) at **1.7 TFLOPS** (57% of the 2.96 TFLOPS raw FP32 FMA ceiling; `simdgroup_float8x8` FP32 was slower at 0.73 TFLOPS). Math ops in the native shader use `precise::` — Metal's fast-math `tanh(x)` returns `0` for `x >= 44` and `NaN` for `x > ~44.4` (it evaluates `exp(2x)`) and produced `NaN` on real-shape activations. `perf_voice_id --json` reports `backend: "metal"`; `SpeakerEmbeddingEngine::load` picks it automatically, and `--device cpu` still forces the CPU engine.

Measured on **Apple M4 (10-core GPU, 16 GiB unified memory, macOS 26.6.2)** with `cargo test --release --locked --features metal -p model --test voice_id_vk -- --nocapture`: reproduces the CPU engine to `cosine 1.00000000` on the model crate's synthetic tiny checkpoint (1 s / 2 s / 7 s clips: network max `|diff|` `2.6e-7`–`4.9e-7`, fbank max `|diff|` `2.0e-4`–`4.7e-4`, every intermediate tap within `2.1e-5`, 32 s windowed cosine `1.00000000`; on the published shapes every tap within `2.1e-4`). Shape-equivalent latency (`ecapa_vk_real_shape_latency`, `#[ignore]`: a synthetic checkpoint with the published shapes — `channels [1024, 1024, 1024, 1024, 3072]`, `res2net_scale 8`, `attention_channels 128`, `embedding_dim 192` — and random weights; the real export was not present on this host, so these are shape-equivalent timings, not real-checkpoint numbers):

| clip | engine time | RT (real time) | host CPU engine | notes |
|---:|---:|---:|---:|---|
| 1 s | **6.5 ms** | 154x | 241 ms | split-K on the GEMMs (few tiles at this length) |
| 5 s | **15.2 ms** | 328x | 1.09 s | |
| 15 s | **41 ms** | 369x | 3.23 s | |
| 30 s | **78 ms** | 386x | 6.49 s | one pass (was 455 ms with the transpiled shader) |
| 45 s | **122 ms** | 368x | 9.79 s | two 15 s windows, averaged and re-normalized |

Real-checkpoint latency was **not measured** on this host (the pinned `speechbrain/spkrec-ecapa-voxceleb` export was not present); run the ignored real-checkpoint test and `perf_voice_id` above with `--device 0` to record it.

```bash
cargo test --locked --features metal -p model --test voice_id_vk -- --nocapture                           # parity on the synthetic tiny checkpoint
cargo test --release --locked --features metal -p model --test voice_id_vk ecapa_vk_real_shape_latency -- --ignored --nocapture  # shape-equivalent latency
VOICE_ID_DIR=/path/to/ecapa-tdnn-voxceleb cargo test --release --locked --features metal -p model --test voice_id_vk -- --ignored --nocapture
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 3 --warmup 1    # backend=metal (device 0)
```

### Nemotron-3-Diarization (speaker diarisation) on NVIDIA Blackwell CUDA (`sm_120a`)

Measured on Ubuntu 24.04 (`--release --no-default-features --features cuda`, `CUDA_SM=sm_120a`, commit `d5fe6de`) across **RTX PRO 6000 Workstation Edition** (96 GB, 188 SMs, 600 W), **RTX 5090** (32 GB, 170 SMs, 500 W), and **RTX 5060 Ti** (16 GB, 36 SMs, 150 W). Uses zero-`cuBLAS` Tensor-Core HMMA GEMMs (`asr_gemm_hmma_f16`), FlashAttention-2 with optional last-frame key masking, `im2col` + HMMA sub-pixel upsampling, per-shape CUDA Graph capture, and overlapped per-chunk host log-mel extraction. Full recipe and per-meeting breakdown: [recipes/nemotron-3-diarization/nemotron-3-diarization-blackwell.md](../recipes/nemotron-3-diarization/nemotron-3-diarization-blackwell.md).

**Speed & memory** (`perf_diar --runs 5 --warmup 1 --profile`, median on a 99.67-min / 5,980 s concatenated AMI recording, 220 steps, 8 speakers; compared against PyTorch 2.16.0 + Transformers 5.27.1 CUDA f16 median of 3 runs on the same GPU):

| GPU (Host CPU) | `profile_step(684)` | 99.7 min GPU `steps` | 99.7 min CPU `mel` | **99.7 min total (`RTFx`)** | PyTorch CUDA f16 (`RTFx`) | VRAM / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| **RTX PRO 6000 WS** (EPYC 7T83) | **2.124 ms** | **509.8 ms** (`11,730×`) | 1,346.0 ms | **1.488 s (`4,020×`)** | 9.24 s (`647×`, 5,836 MB RSS) | 0.270 GiB / 807 MB |
| **RTX 5090** (Ryzen 7 7800X3D) | **2.537 ms** | **572.0 ms** (`10,455×`) | 802.6 ms | **0.860 s (`6,950×`)** | 5.44 s (`1,100×`, 5,721 MB RSS) | 0.270 GiB / 807 MB |
| **RTX 5060 Ti** (Intel i5-14400F) | **6.183 ms** | **1,378.5 ms** (`4,338×`) | 998.9 ms | **1.456 s (`4,109×`)** | 8.91 s (`672×`, 5,812 MB RSS) | 0.270 GiB / 892 MB |

- Replacing the scalar upsampler (`nt_pee_diar_upsample_relu`, `1.151 ms` / 15.6 % of a 684-frame step on RTX 5060 Ti) with `im2col` + Tensor-Core HMMA (`0.048 ms`) reduced `profile_step(684)` from `7.395 ms` to `6.183 ms` (`-16.4 %`) and 99.7-min runtime on RTX 5060 Ti from `1.739 s` (`3,438× RT`) to `1.456 s` (`4,109× RT`).
- On RTX 5090 and RTX PRO 6000 WS, GPU step compute reaches **10,455×–11,730× real time** and host CPU mel extraction sets end-to-end wall time (`6.1×–6.3×` faster than PyTorch CUDA f16 at `6.5×–7.2×` lower peak RSS).
- **Accuracy & parity (identical across all 3 GPUs):** AMI 6-meeting pooled DER **8.45 %** (collar 0, overlap scored; PyTorch CUDA f16 **8.47 %**, Transformers CPU f32 **8.46 %**); teacher-forced worst `|dp|` **0.0162** on `EN2002b` (66 steps, bound `0.02`); free-running frame agreement **0.99734** on `EN2002b` and **1.00000** on the 2-min clip (bound `0.98`); `asr_cuda_parity` (7/7), `nemotron3_diar_cuda` (8/8), `diar_live` (2/2), `diar_cli` (2/2), and `diar_server` (1/1) all pass.

### Nemotron-3-Diarization (speaker diarisation) on NVIDIA Ampere CUDA (`sm_86`)

Measured on Ubuntu 24.04 (Linux 6.8, `--release --locked --no-default-features --features cuda`, dual-arch `sm_120a + sm_86`), CUDA 13.5, driver `620.70.06`, on **`1× NVIDIA GeForce RTX 3090`** (`24 GiB` GDDR6X, `sm_86`, 82 SMs, 350 W) with an 8-core `AMD EPYC 7262` host. The same `Nemotron3DiarCuda` engine and `sm_80+` HMMA kernels are used; `catalog`/`probe` now list `nvidia-ampere`. Full recipe: [recipes/nemotron-3-diarization/nemotron-3-diarization-rtx3090.md](../recipes/nemotron-3-diarization/nemotron-3-diarization-rtx3090.md).

Audio is the model card's multi-speaker demo clip (`nemotron3_tts_8_open_voices.mp4`, 97.6 s, 7 speakers, 4 steps) and the same clip tiled to 99.67 min (`5,980.0 s`, 220 steps) as a throughput stress test. Parity was measured against the Transformers CPU f32 reference (`run_reference.py --device cpu --dtype f32`) on reference clips cut from that demo; no DER claim is made for this run (see the Blackwell AMI DER above).

| Recording (`perf_diar`) | `mel` | `embed` | `steps` | `cache` | **total (`RTFx`)** | VRAM / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 97.6 s (4 steps, 7 speakers), `--runs 5 --warmup 2` | 0.8 ms | 0.1 ms | 18.8 ms | 0.4 ms | **20.4 ms (`4,790×`)** | 0.200 GiB / 688 MB |
| 99.67 min (`5,980.0 s`, 220 steps, 8 speakers), `--runs 3 --warmup 1` | 47.7 ms | 4.2 ms | 1,088.0 ms | 26.3 ms | **1.193 s (`5,013×`)** | 0.272 GiB / 991 MB |

- GPU step compute on the 99.67-minute file is **1.088 s** (`5,496× RT`, `4.95 ms/step` over 220 steps) and sets end-to-end wall time; **log-mel now runs on the GPU** (`diar_mel_f16`, 47.7 ms; embedding projection 4.2 ms), freeing the host CPU. `profile_step(684)` is **5.416 ms**: `fc1` 1.243 ms (23.0 %), `fc2` 1.177 ms (21.7 %), `qkv` 0.910 ms (16.8 %), attention 0.874 ms (16.1 %), `o_proj` 0.355 ms (6.6 %), LayerNorm 0.264 ms, RoPE split 0.241 ms, GELU 0.159 ms. The GPU mel kernel (one warp per frame, packed 256-point complex rFFT with the same tables/window/filterbank as `MelFrontend`, f16 output straight into the embedding GEMM) matches `MelFrontend::extract_raw_frames` to within ≤2 f16 ULP (max abs diff 0.0156; ~100 of 348k entries per 2,720-frame chunk differ, as the x86 AVX2 CPU path contracts with FMA); it replaces the multi-threaded host frontend (1,977 → 47.7 ms) and shrinks the 97.6 s clip total from 30.8 ms to 20.4 ms.
- **Parity vs. Transformers CPU f32 (bound `<= 0.02` teacher-forced; `>= 0.98` free-running):** teacher-forced worst `|dp|` **0.0013** (10 s), **0.0033** (60 s, 2 speakers), **0.0029** (97.6 s, 4 steps), **0.0018** (27.2 s + 1 sample odd clip); `perf_diar --parity` frame agreement **1.00000** (PASS, identity slot map); free-running frame agreement **1.00000** on both the 60 s and 97.6 s clips.
- **Test suites passing on RTX 3090 (`LUNATIC_REQUIRE_GPU=1`):** `nemotron3_diar_cuda` (9/9, incl. `gpu_mel_matches_cpu_frontend`), `asr_cuda_parity` (7/7), `diar_live` (2/2), `diar_cli` (2/2), `diar_server` (1/1 with Cohere Transcribe 2.0), plus the CLI `catalog`/`probe` unit tests.

### Nemotron-3-Diarization (speaker diarisation) on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA)

Measured on an **NVIDIA DGX Spark** (`1× GB10`, `sm_121a`, 48 SMs, 121.7 GiB unified LPDDR5x, Ubuntu 24.04 ARM64, CUDA 13.0, driver 580.196.07), `--release --locked --no-default-features --features cuda` (`CUDA_SM=sm_121a`). The same `Nemotron3DiarCuda` engine and `sm_80+` HMMA kernels are used; `catalog`/`probe` list `nvidia-dgx-spark` and `nvidia-n1x`. Full recipe: [recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md](../recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md).

Audio is the model card's multi-speaker demo clip (`nemotron3_tts_8_open_voices.mp4`, 100.6 s, 8 speakers, 4 steps) and the same clip tiled to 100.6 min (`6,038.0 s`, 222 steps). Parity is against the Transformers CPU f32 reference.

| Recording (`perf_diar`) | `mel` | `embed` | `steps` | `cache` | **total (`RTFx`)** | UMA / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 100.63 s (4 steps, 8 speakers), `--runs 7 --warmup 3` | 0.38 ms | 0.07 ms | 15.05 ms | 0.19 ms | **15.9 ms (`6,339×`)** | 0.20 GiB / 650 MB |
| 100.63 min (`6,038.0 s`, 222 steps), `--runs 3 --warmup 1` | 23.6 ms | 4.2 ms | 962 ms | 12.3 ms | **1.01 s (`5,970×`)** | 0.27 GiB / 833 MB |

- GPU step compute on the 100.6-minute file is **0.96 s** (`6,300× RT`, `4.33 ms/step` over 222 steps); `profile_step(684)` is **4.26 ms** (`fc1` 0.962 ms, `fc2` 0.827 ms, `qkv` 0.734 ms, attention 0.641 ms, `o_proj` 0.266 ms, LayerNorm 0.230 ms, GELU 0.156 ms, `diar_qkv_rope` 0.111 ms). Load is `0.66–0.68 s`; weights `189.6 MiB`, resident `206.9 MiB` (`279.4 MiB` on the 100.6-minute file with embeddings).
- **GB10 tuning (`sm_121a`):** L1-cached `cp.async.ca` staging for F16 encoder GEMM and d64 attention tiles, a warp-per-`(t, head)` `diar_qkv_rope` kernel driven by a GPU-built RoPE cos/sin table (`diar_rope_table`), and a two-rows-per-block LayerNorm (`0.250 -> 0.230 ms`). Tried and rejected on this part: 64×128 / 128×64 / 128×128 tiles, TMA 2D-staged staging, BN=32 tiles, fused bias+GELU GEMM epilogue, 128-query and 2-warp/32-query attention CTAs, grid-axis swap. All kept changes are bit-identical: step `5.427 -> 4.26 ms` (`-22 %`), 100.63 s clip `19.65 -> 15.9 ms` (`-19 %`), 100.63 min `1.277 -> 1.01 s` (`-21 %`), same 1991 segments on the long file.
- **Parity vs. Transformers CPU f32:** `perf_diar --parity` reports **max |dp| 0.00264 (PASS)** on a 12.0 s clip and frame agreement **0.99979 (PASS)** with the identity slot map on the 100.6 s 8-speaker clip (8 speakers, 31 segments); teacher-forced step dumps worst `|dp|` 0.0008–0.0037 (bound 0.02) and free-running agreement 1.00000 on 28.7 s / 60 s clips.
- **Test suites passing on GB10 (`LUNATIC_REQUIRE_GPU=1`, `-- --test-threads=1`):** `nemotron3_diar_cuda` (9/9), `asr_cuda_parity` (8/8, incl. `diar_qkv_rope_matches_nt_pee_qkv_norm_rope`), `diar_live` (2/2), `diar_cli` (2/2). `diar_server` needs a Cohere Transcribe 2.0 checkpoint and was not run here.

### Qwen3-TTS-12Hz Text-to-Speech on NVIDIA Ampere CUDA (`sm_86`, RTX 3090)

First native CUDA Text-to-Speech engine (`crates/cuda/src/qwen3_tts.rs`, `crates/cuda/cu/tts_ops.cu`): `lunatic-local speak`, `lunatic-local serve <tts_dir>` (`/v1/audio/speech`) and `perf_tts` now run Qwen3-TTS-12Hz on NVIDIA GPUs (RTX 3090 Ampere here; the same `sm_80+` kernels compile for Blackwell `sm_120a` and DGX Spark `sm_121a`). It shares the `.lunatic-tts-<quant>-v1.ttsc` packed-weight cache with the Metal engine, projects prompt text in FP32 on the GPU (`tts_gemm_f32`), captures the 28-layer single-token Talker decode and the 15-step Code Predictor chain as CUDA Graphs (device-side position buffer, on-GPU sampler + embedding gather + fused next-Talker embedding), and runs the streaming 12 Hz `SWA=72` vocoder with Tensor-Core HMMA kernels. Greedy decoding matches the CPU oracle (host Talker sampling with the shared `TtsRng`; GPU Code Predictor sampling from the same per-frame uniforms).

Measured on Ubuntu 24.04 (Linux 6.8, `--release --locked --no-default-features --features cuda`, dual-arch `sm_120a + sm_86`), CUDA 13.5, driver `620.70.06`, on **`1× NVIDIA GeForce RTX 3090`** (`24 GiB` GDDR6X, `sm_86`, 82 SMs, 350 W, 8-core AMD EPYC 7262 host), `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`, `--chunk-frames 4`, warm `.ttsc`, `perf_tts --runs 5 --warmup 1` (all runs `eos=5/5`). Greedy rows (`--temp 0`) have deterministic frame counts; the `--temp 0.6 --seed 42` row uses `--max-tokens 160` and ends on natural EOS:

| Input / quant | TTFA | `prep` | `prefill` | `talker` | `predictor` | `vocoder` | **Total** | **RTF (RTFx)** | Frames/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| "Hello there." (27 frames, 2.16 s) · `q8_0` greedy | **25.7 ms** | 0.2 ms | 6.9 ms | 39.3 ms | 87.3 ms | 16.4 ms | **142.4 ms** | **0.066 (15.17×)** | 189.6 | 3.38 GiB |
| Long sentence (112 frames, 8.96 s) · `q8_0` greedy | **28.5 ms** | 0.9 ms | 8.8 ms | 150.2 ms | 358.7 ms | 65.4 ms | **576.7 ms** | **0.064 (15.54×)** | 194.2 | 3.38 GiB |
| Long sentence (111 frames) · `q8_0` `temp 0.6` | 29.9 ms | 0.9 ms | 8.9 ms | 149.0 ms | 386.9 ms | 65.4 ms | 610.6 ms | 0.069 (14.54×) | 181.8 | 3.38 GiB |
| "Hello there." (33 frames) · `f16` greedy | 28.4 ms | 0.3 ms | 4.0 ms | 56.3 ms | 141.5 ms | 20.6 ms | 219.4 ms | 0.083 (12.03×) | 150.4 | 3.42 GiB |
| Long sentence (115 frames) · `f16` greedy | 30.8 ms | 0.9 ms | 5.6 ms | 195.7 ms | 492.9 ms | 67.6 ms | 758.4 ms | 0.082 (12.13×) | 151.6 | 3.42 GiB |

- **CPU FP32 oracle on the same host:** RTF 50–56 (0.02× real time, ~36 s for 8 frames / 0.64 s audio), i.e. the `q8_0` CUDA engine is **~350–950× faster** end-to-end. Resident GPU memory for `0.6B` `f16` is **1,692 MiB** (`q8_0` smaller). Per-frame on the long `q8_0` greedy run (112 frames, 5.15 ms/frame): `predictor` 3.20 ms/frame (214 µs/step), `talker` decode 1.26 ms/token, `vocoder` 0.58 ms/frame (2.34 ms per 4-frame chunk), `prefill` 8.8 ms once (TTFA 28.5 ms).
- **Optimizations (first CUDA version 1.54 s → 0.58 s on the long `q8_0` run, 2.68×; short run 451 → 142 ms; TTFA 50 → 28.5 ms):**
  - **CUDA Graphs** for the 28-layer single-token Talker decode (device position buffer) and the full 15-step Code Predictor chain (on-GPU sampler/gather/next-embedding): ~950 launches + 15 syncs per token → 2 graph replays + 2 syncs.
  - **Pipelined FP32 tiled GEMM** for prefill and multi-token steps (`tts_gemm_{q8_0,f16}_tile32_q{1,2}`): BK=128 (8× fewer barrier rounds than BK=32), unrolled `float4`/`uint32` vector staging (8 independent loads per thread instead of serialized scalar LDG→STS chains), explicit sequential `fmaf` chains (bit-deterministic across tile variants), and a tile height of 16 tokens (8 for small m) so `out_dim = 1024` shapes get twice the blocks. `PREFILL_CHUNK` 16 → 64 so typical prompts prefill in one chunk. Talker prefill **22.6 → 8.8 ms** (q8) and **35.6 → 5.6 ms** (f16).
  - **2-row GEMV kernels** (`tts_gemv_q8_0_warp2` / `tts_gemv_f16_warp2`) for Code Predictor step 0 (m=2): weights read once for both tokens. Predictor **390.8 → 358.7 ms** (q8) and **793 → 492.9 ms** (f16).
  - **Precomputed RoPE cos/sin tables** (f32 `float2` per (pos, i), host-built in f64 from config `rope_theta`) for the fused `tts_rope_attn` decode kernel: 6.03 → 5.63 µs at 9 keys.
  - **M=1 decode attention rewrite** (`tts_attn`): 8 warps, 4-key tiles with 4 dots reduced together, vectorized `uint2` K/V loads, `__expf` softmax, single cross-warp merge — **61 → 14.9 µs at 513 keys, 3.7 µs at 9 keys**.
  - **Fused decode nodes (seq_len == 1 only):** `tts_rope_attn` (QK-RMSNorm + RoPE + f16 KV write + attention, current K/V in shared, warp-per-vector prologue with no block barriers for norm/rope, branch-free hot loop, single-barrier merge — **4.80 µs at 9 keys, 17.73 µs at 513 keys**) and `tts_gemv_down_gu_{q8_0,f16}_warp` (SwiGLU + down GEMV via shared `s_swi[6144]`).
  - **Vectorized RMSNorm/add-RMSNorm** (`float4`, 256 threads): 5.0 → 2.8 µs/call. Warp-per-row coalesced GEMVs (~550–770 GB/s), GPU FP32 prompt text projection (prep 197 → <1 ms).
  - **Tensor-Core `HMMA.16816.F32.F16` vocoder**: `tts_gemm_hmma_f16` (pre-transformer, ConvNeXt, 1×1 convs), `tts_conv_hmma_f16` (k=7 causal convs), `tts_conv_t_oa_hmma_f16` (overlap-add transposed-conv upsamplers: one 33-row shared X tile feeds both `W[rem]` and `W[rem+s]` terms via `ldmatrix` row offsets 1/0, preserving bias + `carry_in`/`carry_out`). Vocoder **596 → 65 ms**; decoder-block upsamplers 0.96 → 0.20 ms/chunk. Scoped to the vocoder because Talker/CP intermediates reach ~5×10⁴ and overflow f16.
- **Parity (F16 CUDA vs CPU FP32 oracle):** prompt embeddings max abs diff **3e-6**; Talker prefill logits diff **0.006** (RMS 5.7), hidden **0.010**; Code Predictor per-step logits diff **0.02–0.03** with **all 16 greedy codes identical** across the first 5 frames (a 6th-frame code differs only at a CPU top-2 tie of **0.00077**); vocoder samples on identical frames diff **< 1e-3** (4-frame greedy WAV matched the CPU oracle to **0.000005**); `cohere-transcribe-2.0-nano` ASR round-trip returned the exact input sentence. Repeating the seeded request gives bit-identical PCM with `prefix_hit=9`, and prefix-cached vs cold prefill stay bit-identical (sequential `fmaf` chains in the tiled GEMMs).
- **Tests passing on RTX 3090 (`QWEN3_TTS_DIR` set):** `cuda --test qwen3_tts_cuda` (4/4: kernel parity incl. HMMA conv_t_oa, HMMA kernel parity, sampler semantics + live CPU-oracle parity; 5 ignored micro-benchmarks), `lunatic-tts --test cuda_live` (3/3: device enumeration, deterministic synthesis + prefix reuse, greedy CUDA-vs-CPU audio), CLI `catalog`/`probe` unit tests (72/72). Recipe: [recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md).

### Qwen3-TTS-12Hz Text-to-Speech on AMD RDNA 3.5 Vulkan (Radeon 890M / Strix Point, Wave32)

Native Vulkan engine (`crates/model/src/qwen3_tts_vk.rs`, `crates/kernels/src/tts.rs`, shaders `crates/vk/shaders/tts_{common.glsl,ops.comp,conv.comp,sampler.comp}`): `lunatic-local speak`, `lunatic-local serve <tts_dir>` (`/v1/audio/speech`, buffered WAV or chunked PCM) and `perf_tts` run Qwen3-TTS-12Hz on 32-lane-subgroup Vulkan GPUs (AMD RDNA 3/3.5 RADV) with the default `vulkan`/`gpu` features. It is a direct port of the Metal engine and shares the `.lunatic-tts-<quant>-v1.ttsc` packed-weight cache and the CPU FP32 ECAPA-TDNN speaker encoder. Static dimensions live in 32-byte push constants; dynamic per-step values (`pos`, `seq_len`, `hist_len`) live in a `FrameState` buffer so recorded command buffers replay across decode steps. One recording covers the 28-layer Talker decode, one covers any 1–16 token prefill chunk (`record_dyn` reads `seq_len` at run time), the 15-step Code Predictor chain (sampler + embedding gather + next-Talker embedding) runs in a single submission per frame, and the 12 Hz SWA=72 vocoder uses race-free immutable-history convolutions with shared-memory tiled conv/transposed-conv kernels: OP 25 (256 timesteps × 32 channels × 16-input tiles, 2 timesteps and 2 output-channel tiles per thread), OP 26/27 (32 blocks × 32 channels × 32-input tiles, one kernel offset per workgroup). Vocoder conv weights are uploaded channel-major so every vec4 is one aligned 8-byte f16 load (`LDS.128` shared reads). Linear GEMVs use 64-bit `uvec2` weight loads with 4-way accumulator unrolling; the shader modules are split so linear/norm pipelines keep only 256 B of static shared memory (full occupancy). Single-token decode uses the fused **OP 30** kernel (QK-RMSNorm + split-half RoPE + KV write + GQA attention in one 768-thread workgroup with a memory barrier between the KV write and the query reads). The on-GPU top-k sampler keeps each thread's logits in registers with double-buffered subgroup maxima (one barrier per top-k pass) and matches host `sample_logits` bit-for-bit for greedy and `top_k/top_p` sampling. Sampling and `TtsRng` are host code shared with the Metal and CUDA engines, so greedy output is deterministic.

Measured on **AMD Ryzen AI 9 HX 370 / Radeon 890M Graphics (RADV STRIX1, Vulkan 1.4.363)** (Linux, 60.4 GiB shared LPDDR5x), `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`, `--lang english`, `--chunk-frames 4`, warm `.ttsc` (3 runs each, all `eos`):

| Input / quant | Total | Frames | Audio | **RTF (RTFx)** | ms/frame | TTFA |
|---|---:|---:|---:|---:|---:|---:|
| "Hello there, this is a test of the AMD Vulkan Qwen3 TTS engine." · `q8_0` | ~2.98 s | 78 | 6.24 s | **0.478 (2.10×)** | 38.1 | ~210 ms |
| same sentence · `q8_0` greedy (`--temp 0`) | ~2.60 s | 69 | 5.52 s | **0.471 (2.12×)** | 37.7 | ~207 ms |
| same sentence · `f16` | ~4.29 s | 76 | 6.08 s | **0.706 (1.42×)** | 56.5 | ~313 ms |

- **Per-stage (warm, `q8_0`):** Talker prefill 14 tokens ~8 ms in one dispatch; Talker decode ~7.5 ms/token (28 layers, 465 MB Q8_0 weights; the GEMV-only chain is 5.8 ms = **81 GB/s**, at the APU's DRAM read bandwidth); Code Predictor 15-step chain ~20.6 ms/frame (1.28 GB Q8_0 reads; GEMV-only ~17 ms = **75 GB/s**); vocoder ~25 ms per 4-frame chunk (~6 ms/frame; larger convs at ~450–850 GMAC/s). GEMV weight traffic (~1.75 GB per frame at `q8_0`) bounds the frame rate at this bandwidth; the remaining ~5 ms/frame is small-op dispatch latency.
- **Parity (F16 Vulkan vs CPU FP32 oracle):** greedy 4-frame WAV max sample diff **`1e-6`** on the real 0.6B CustomVoice checkpoint; fused OP 30 attention == split OP 3 + OP 4 (bit-exact KV, ≤1e-6 attention); Code Predictor fast chain == per-step fallback; GPU sampler == host `sample_logits` for greedy and `top_k/top_p`; vocoder chunked output deterministic across 8 repeats; prefix cache (`prefix_hit=9`) returns bit-identical PCM; cancellation aborts with `StopReason::Cancelled`.
- **Tests:** `cargo test --locked -p model --lib qwen3_tts_vk::tests` (fused attention parity), `cargo test --locked -p lunatic-tts --test live vulkan_tests` (3/3: 32-lane device enumeration, all-ops shader compile, synthetic checkpoint F16/Q8 parity + CP fast-chain/sampler equivalence + end-to-end prefix cache, skipped cleanly on non-Vulkan/unsupported GPUs) and `QWEN3_TTS_DIR=<checkpoint> cargo test --release --locked -p lunatic-tts --test live vulkan_tests::vulkan_real_checkpoint_greedy_matches_cpu_oracle -- --ignored --nocapture`. Requires 32-lane subgroups (RDNA Wave32, or Intel Arc Xe2/Xe3 via ANV `subgroupSizeControl`; the 890M reaches RTF ~0.47 and the Arc B390 ~0.42 at `q8_0`, greedy parity `1e-6` on both). Design, optimization history and remaining headroom: [docs/superpowers/specs/2026-12-23-amd-strix-qwen3-tts-design.md](./superpowers/specs/2026-12-23-amd-strix-qwen3-tts-design.md). Recipe: [recipes/qwen3-tts-12hz/qwen3-tts-12hz-rdna35.md](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-rdna35.md).

### Qwen3-TTS-12Hz Text-to-Speech on Intel Arc Xe3 Vulkan (Arc B390 / Panther Lake)

Native Vulkan engine (`crates/model/src/qwen3_tts_vk.rs`, shaders `crates/vk/shaders/tts_{common.glsl,ops.comp,conv.comp,sampler.comp}`) on Intel Arc through the ANV driver. The kernels only need 32-lane subgroups, which ANV provides via `subgroupSizeControl`, so Intel Arc runs the same shaders as the Radeon path with no XMX-specific variant. A frame is one GPU submission on the fast path: the Code Predictor's 15-step chain followed by the Talker decode, with both samplers on the GPU (OP 21 for the Code Predictor, OP 31 for the Talker's 3,072-word C0 vocabulary with the suppression window and repetition penalty) and OP 32 advancing the Talker position on the device. `catalog` / `probe` list `intel-arc` for the four Qwen3-TTS presets. Recipe: [Intel Arc B390](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-arc-b390.md).

Measured on **Intel Core Ultra X7 358H / Arc B390 (`Xe3`, ANV Vulkan 1.4.363)** (Framework Laptop 13 Pro, Linux, 30.9 GiB LPDDR5x), `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`, `--lang english`, warm `.ttsc`:

| Input / quant | `--chunk-frames` | Total | Frames | Audio | **RTF (RTFx)** | TTFA |
|---|---:|---:|---:|---:|---:|---:|
| "Hello there, this is a test of the Intel Arc Vulkan Qwen3 TTS engine." · `q8_0` | 4 | 3.45 s | 106 | 8.48 s | **0.407 (2.46×)** | ~230 ms |
| same sentence · `q8_0` greedy (`--temp 0`) | 4 | 2.35 s | 73 | 5.84 s | **0.403 (2.48×)** | ~216 ms |
| 20-word sentence · `q8_0` | 8 | 4.04 s | 127 | 10.16 s | **0.397 (2.52×)** | ~375 ms |

- **Per-frame structure:** Code Predictor chain + Talker decode in one submission; `LUNATIC_TTS_TIMING=1` on `speak` prints prep / prefill / Talker+Predictor / vocoder milliseconds. Folding the Talker decode into the Code Predictor's submission took RTF `0.418 → 0.401` and TTFA ~`0.42 → 0.36` s on the 20-word sentence (fresh builds, 3 runs each).
- **Parity:** real-checkpoint greedy WAV vs the CPU FP32 oracle max sample diff **`1e-6`**; synthetic-checkpoint F16/Q8 PCM frame-for-frame identical to the oracle (cosine `0.999999`); OP 31 greedy exact vs `apply_talker_masks` + `sample_logits`.
- **Not worth it on this hardware:** an XMX cooperative-matrix GEMV for the linear layers measured 5–13× slower than the scalar GEMV at `M = 1` (single-token decode is bandwidth-bound at ~70 GB/s), and removing the per-token logits readback alone did not change RTF.
- **Tests:** `cargo test --locked -p model --lib qwen3_tts_vk::tests`, `LUNATIC_REQUIRE_GPU=1 cargo test --locked -p lunatic-tts --test live vulkan_tests`, and the real-checkpoint greedy parity test (all skip cleanly without a 32-lane Vulkan GPU).


---


## Benchmarks (NVIDIA RTX PRO 6000 — 96 GB GDDR7, `sm_120a` CUDA: Meta Muse Glimmer 1.5 30B `NVFP4` + `DFlash-2`)

Measured on both `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`97,887 MiB` GDDR7, CC `12.0` / `sm_120a`, `188` SMs, `600 W`, driver `580.178.04`) and `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`450 W`, driver `595.99.02`, `0` `cuBLAS`/`NCCL`/`libcudart` dependencies, `GLIBC <= 2.34` on Ubuntu 22.04, `STACK:0, LOCAL:0`, `0` `compute-sanitizer` `memcheck`/`racecheck` errors) running `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `16.36 GB` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, `1.88 GB`, `24/24` identical greedy replies vs `--no-draft` on `scripts/glimmer_quality.py`) head-to-head on the **exact same physical GPU** against Meta's [`muse-inference`](https://github.com/meta-models/muse-inference) `0.1.0rc7` (`cuda-nvfp4-text` ExecuTorch AOTI + Helion `sm_120` kernels + `DFlash-2` `w = 16`, `--concurrency 1`). Full tables & methodology in [`docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md`](./superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md), saved per-trial JSON in [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000-2026-12-19.json`](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000-2026-12-19.json), and step-by-step guide in [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md):

### 1. Paired 5-Trial `AB` / `BA` End-to-End & Cold/Warm HTTP Sweep (`RTX PRO 6000 Server Edition` `600 W`, `512..128K` + `1M` Context)

| Workload / Metric (`600 W` `RTX PRO 6000 Server Edition`) | **`lunatic-local` CUDA (`NVFP4` + `DFlash-2`)** | Meta `muse-inference` (`cuda-nvfp4-text` + Helion + `DFlash-2`) | Result |
|---|---:|---:|---|
| **`compare_glimmer.py` — `code` (`512` tok)** | **`402.26` / `408.36 tok/s`** *(`1.254 s`, best `1.173 s` / `436.5`)* | `327.28` / `330.63 tok/s` *(`1.564` / `1.549 s`)* | **`+22.9%..+23.5%` faster (`-295 ms`)** |
| **`compare_glimmer.py` — `prose` (`512` tok)** | **`173.06` / `175.45 tok/s`** *(`2.918 s`, best `2.743 s` / `186.7`)* | `163.39` / `164.89 tok/s` *(`3.134` / `3.105 s`)* | **`+5.9%..+6.4%` faster (`-187 ms`)** |
| **`compare_glimmer.py` — `copy` (`512` tok)** | **`707.20` / `713.55 tok/s`** *(`0.718 s`, best `0.666 s` / `768.8`)* | `517.51` / `520.51 tok/s` *(`0.989` / `0.984 s`)* | **`+36.7%..+37.1%` faster (`-266 ms`)** |
| **Cold `~512` HTTP TTFT & Decode (`548` pt)** | **`75.9 ms`** *(`7,220 tok/s`)* · **`206.2 tok/s` dec** *(best `238.4`)* | `96.5 ms` *(`5,681 tok/s`)* · `185.1 tok/s` dec | **`+27.1%` prefill · `+11.4%` decode** |
| **Cold `~2K` HTTP TTFT & Decode (`2,052` pt)** | **`187.7 ms`** *(`10,933 tok/s`, raw `12,968`)* · `177.9` *(mean **`190.8`**)* | `206.3 ms` *(`9,945 tok/s`)* · `181.6` *(mean `185.1`)* | **`+9.9%` prefill · `+3.1%` mean dec** |
| **Cold `~8K` HTTP TTFT & Decode (`8,350` pt)** | **`681.2 ms`** *(`12,258 tok/s`, best `12,285`)* · **`206.9 tok/s` dec** | `737.1 ms` *(`11,328 tok/s`)* · `176.3 tok/s` dec | **`+8.2%` prefill · `+17.4%` decode** |
| **Cold `~32K` HTTP TTFT & Decode (`33,803` pt)** | **`2,849.8 ms`** *(`11,861 tok/s`)* · **`183.1 tok/s` dec** *(best `193.9`)* | `3,198.0 ms` *(`10,570 tok/s`)* · `183.2 tok/s` dec | **`-348 ms` TTFT (`+12.2%` prefill)** |
| **Cold `~128K` HTTP TTFT & Decode (`127,045` pt)** | **`14,831.4 ms`** *(`8,566 tok/s`)* · **`162.9 tok/s` dec** *(best `194.5`)* | `16,327.1 ms` *(`7,781 tok/s`)* · `123.0 tok/s` dec | **`-1.50 s` TTFT (`+10.1%` pf) · `+32.4%` decode** |
| **Warm `32K` Multi-Turn Prefix-Cache (`33,448` cached)** | **`43.0 ms` TTFT** · **`475.2 tok/s` dec** *(best `554.1`)* | `184.1 ms` TTFT · `382.4 tok/s` dec | **`4.28×` lower TTFT · `+24.3%` decode** |
| **`BurstEdit` Code Refactor (`1,600` tok, `"prediction"`)** | **`1,571.8–1,624.3 tok/s`** *(`0.862–1.018 s` wall)* | *Unsupported* | Dual-view `SuffixDrafter` cursor |
| **Full `1M` (`1,048,576`) Active Context (`Q8_0` / `FP16` KV)** | **`29.54–38.14 GiB`** (**`274.1 tok/s`** `DFlash-2` decode) | Hard-capped at `876,544` | **Full `1M` context in `< 30–39 GiB`** |

*(On a higher-IPC desktop-clocked `450 W` `RTX PRO 6000 Workstation Edition`, `lunatic-local` reaches **`453.79 tok/s` `code`, `771.92 tok/s` `copy`, `183.97 tok/s` `prose`, `65.9 ms` `512` TTFT, `37.0 ms` warm `32K` TTFT, and `524.2 tok/s` warm `32K` decode**, also beating `muse-inference` across every paired category; see [`2026-12-19-glimmer-rtxpro6000-benchmarks.md`](./superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md).)*

### 2. Key RTX PRO 6000 `sm_120a` Kernel & Runtime Highlights

- **Fused `SwiGLU + NVFP4` & `PostNorm + Residual + PreNorm + NVFP4` + `BK = 128` `W4A4` (`OMMA.SF.16864`) FFN:** `gl_swiglu_quant_nvfp4_sm120` and `gl_postnorm_res_prenorm_nvfp4_sm120` write `NVFP4` + `UE4M3` scales directly into `d_splitk` (eliminating `112` CUDA Graph launches per speculative round and `136+ GiB` / `544+ GiB` of `BF16` DRAM traffic on `PP32768` / `PP131072`), while 4-slot `BK = 128` `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120` halves prefill CTA barriers (`12,968 tok/s` raw `PP2048`, `12,258 tok/s` HTTP `8K`, `11,861 tok/s` HTTP `32K`, `14.83 s` HTTP `128K` TTFT).
- **Software-Pipelined Double-Buffered `W4A16` (`HMMA.16816.F16`) & L2-Unpacked `MXFP8` (`QMMA.SF.16832`) Attention / `lm_head`:** `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` double-buffers `s_x_f16[2][32][36]` and prefetches `q_nxt`/`sfa_nxt` across `X` global-to-shared + `HMMA` (`M <= 32`), paired with 1-shot L2-resident `W_mxfp8` unpack (`gm >= 8`) and 1-sync `enqueue_propose_block -> copy_dtod -> enqueue_verify_greedy` pipelining.
- **`512`-Thread `gx = 1` Target `M = 16` Split-K Global Attention + Tensor-Core Split-K `DFlash-2` Attention + Exact FlashAttention Rescale/`FP16`-Zero Skips:** `gl_attn_gqa16_tc_part_m16` (`Split-K = 94` across `188` SMs) and `gl_df2_attn_tc_part` (`Split-K = 20`) halve long-context Global KV and DFlash-2 ring DRAM reads, while pre-scaled `Q * (kq_scale * LOG2E)`, exact `m_tile > M` `o *= 1.0f` skip, and `FP16`-zero `P @ V` skip (with exact FP32 `p_sum` denominator preservation) cut `32K..128K` Global NoPE latency by `~25%`.
- **Zero-Stall 7-Slot Ring Prefill + Post-TTFT Deferred `DFlash-2` Priming + Pure-ASCII `PRE_GPT4O` DFA:** Flushes SSE token 1 immediately after prefill before `df2.commit_taps` / `PrefixSlots` checkpointing / `SuffixDrafter`, skips redundant `auto_views` re-tokenization when `DFlash-2` is active, and runs an O(N) pure-ASCII `PRE_GPT4O` scanner (`10,011/10,011` exact regex parity) + 32-thread parallel BPE.

---

## Benchmarks (NVIDIA RTX PRO 6000 — 96 GB GDDR7, `600 W`, `sm_120a` CUDA: Qwen 4 & All-Model Suite)

Measured on `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` GDDR7 @ `1,792 GB/s`, `188` SMs @ `3,090 MHz` max, `128 MiB` L2, `600.00 W` TDP, ECC `Disabled`, driver `620.70.10`, CUDA `13.2`, `0` `ptxas` spills, `0` `compute-sanitizer` `memcheck`/`racecheck` errors) with zero env flags required. Full tables, optimizations & ASR/Speech-LLM breakdown: [`docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`](./superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md) · Qwen 4 recipe: [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md).

| Model (checkpoint / quant) | CLI Decode (`tok/s`) | Prefill `pp4096` (`tok/s`) | Live HTTP E2E (`code / struct / prose` or `c=64`) | VRAM & Verification |
|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`RadixArk` HF `NVFP4` + `DFlash2`) | **`735.5` code · `888.2` JSON · `343.0` prose** (`259.0` plain; `T=0.6`: **`620.7 / 829.3 / 328.7`**) | **`15,074.4`** · 128K NIAH **`10,002.9`** (`177.6` dec, **PASS**) | `c=1`: **`699.8 / 792.8 / 357.2`** · **`c=64`: `5,883.8` JSON / `4,748.7` code / `3,225.4` `T=1.0`** | 42.79 GiB (`c=1`) · 49.53 GiB (`c=64`) auto GPU 20.5B PLE · `3/3` greedy & sampled exact |
| **Qwen4-35B-A3B GGUF** (`UD-IQ4_XS` + `DFlash-2 Q8_0`) | **`605.9` math · `756.3` py · `877.4` JSON** (`295.0` plain, **`1.72–1.88×` 3090**) | **`17,514.0`** (**`2.88×` 3090**) · 125K NIAH **`16,760.4`** (`7.46 s`, **PASS**) | **`587.4 / 694.5 / 251.0`** · `BurstEdit` **`698.2`** · Turn-2 `22.0 ms` TTFT | 32.17 GiB @32K (auto FP16 KV + VRAM PLE) · `24/24` `llama.cpp` exact |
| **Muse Glimmer 1.5 30B** (`NVFP4` + `DFlash-2` 16-node tree) | **`484.9`** (`n=512` LRU) | **`12,968`** (`pp2048`) | **`506.3` `code` (best `529.1`) / `763.4` `copy` (best `900.6`) / `255.8` `prose`** *(5-trial median)* | 25.25 GiB · beats 1× 3090 (`402.4`) & RTX 5090 (`498.8 / 726.6`) |
| **Inkling-2-Mini** (HF `NVFP4` + `DSpark` / **Inco `DFlash2`**) | **`545.4`** DSpark · **`556.4`** DFlash2 · **`533.1`** `T=0.6` (`206.7` plain) | **`21,302.9`** (**`6.04×` 3090**) | Inco DFlash2: **`652.4 / 548.6 / 281.2`** *(dec `702.0`)* · **`c=64`: `3,418.5` greedy / `2,558.5` `T=1.0`** | 20.27–20.35 GiB (`c=1`), 29.3 GiB (`c=64`) · **`5/5` greedy & sampled exact** |
| **Flint v1.1** (`39.8B/2.5B` `NVFP4` + **`Flint-DFlash2-Q8_0` `B=8`** / `M=1`) | **`871.9`** `tg128` (`509.4` code · **`736.4` JSON** · `458.0` prose; `434.5` pure `M=1`) | **`22,444.5`** (`M=1`) · **`18,628.2`** (`+DFlash2`) | **`698.5–707.3` code · `782.2` JSON · `370.5` prose** *(dec `753–762 / 855`; `T=0.6`: **`385.9–447.2`**)* | 24.03 GiB (`23.57` `M=1`) · **`256/256 × 3` greedy & `T=0.6` exact** |
| **Nemotron-3.5-Lightning-30B-A3B** (`Q4_0` / `UD-Q4_K_M` / **`NVFP4`** + MTP) | `Q4_0`: **`738.0`** · `Q4_K_M`: **`705.1`** · **`NVFP4`: `613.0` (`518.0` JSON, `296.4` plain)** | **`23,930.4`** (`Q4_0`) · **`22,695.3`** (`Q4_K_M`) · **`10,931.8`** (`NVFP4`) | `Q4_0`: **`414.0 / 472.5 / 389.0`** · `Q4_K_M`: **`392.3 / 450.8 / 389.7`** · **`NVFP4`: `391.6 / 471.7 / 347.8`** | 19.91 / 25.14 / 21.22 GiB · **`128/128 × 3` exact MTP parity** on all 3 |
| **Tencent Hy-MT3-1.8B** (`Q4_K_M` / `Q8_0` translation) | `Q4_K_M`: **`764.1` `M=1` · `2,001.2` `BurstEdit`** · `Q8_0`: **`608.7` `M=1` · `1,836.3` `BurstEdit`** | `Q4_K_M`: **`37,195.9` `pp512`** (`23,841.9` `pp4096`) · `Q8_0`: **`42,805.0` `pp512`** (`26,115.4` `pp4096`) | `Q4_K_M`: **`702.5` ZH→EN (`95 ms`) · `697.4` EN→ZH (`62 ms`) · `1,460.9` EN→DE** · `Q8_0`: **`571.7 / 566.0 / 1,225.1`** | 2.39 / 2.99 GiB @8K · **`1.69×` 3090 `M=1`, `2.24–2.28×` 3090 `pp512`** |
| **Nemotron-3-Nano-4B** (`Q8_0`) | **`303.8`** | **`23,795.6`** (`pp512` `21,755.4`) | **`328.5 / 419.3 / 311.1`** | 5.99 GiB · `12.7–14.5 ms` TTFT |
| **Nemotron-3.5-Decision-8B** (`Q4_K_M`) | decision-only | — | `/v1/decisions` **`30.4 ms`** · `/v1/systemone` **`29.5 ms`** | **`2.96×` faster** than 3090 (`89.9 / 86.3 ms`) |
| **Qwen3.6-35B-A3B** (`UD-Q4_K_M` + `DFlash` `B=16`) | **`391.5 / 453.3 / 666.3`** (`503.4` inline MTP) | **`17,321.5`** | **`409.0 / 537.6 / 360.2`** | 23.59 GiB @32K · `128/128` exact JSON |
| **Qwen3.5-27B / 9B / 4B** (`+ DFlash` `B=16`) | 27B: **`221 / 179 / 317`** (**`1.9–2.1×` 3090**) · 9B: **`412 / 495 / 983`** · 4B: **`568 / 703 / 1,071`** | 27B: **`5,109.6`** · 9B: **`16,227.2`** · 4B: **`25,870.7`** | 27B: **`198 / 295 / 155`** · 9B: **`467 / 643 / 270`** · 4B: **`633 / 810 / 429`** | 22.3 / 13.3 / 6.8 GiB · 27B **`128/128 × 3` exact** |
| **ASR & Speech-LLM** (`25.68 s` EN FLEURS, `q4_1`) | Nemotron ASR **`17.8 ms` (`1,444×`)** · Cohere Nano **`21.7 ms` (`1,186×`)** · Whisper Turbo **`30.7 ms` (`837×`)** | Cohere Full **`42.6 ms` (`604×`)** · Whisper v3 **`97.6 ms` (`263×`)** | **Nemotron-3.5-Transcribe-30B + `DFlash2`**: **`141.2 ms` (`181.9×`, `438 tok/s`)** | **`1.89×–2.34×` faster** than 1× RTX 3090 across every model |

### Qwen4 CUDA UVA Pinned Host-RAM KV (RTX PRO 6000, RTX 5090 & RTX 5060 Ti)

On discrete NVIDIA GPUs (`--host-kv` / `--no-host-kv`, default `auto`; never auto-spilled on integrated UMA SoCs like DGX Spark `GB10`), both HF `Qwen4` (`qwen4_runner.rs`) and GGUF `Qwen4` (`qwen4.rs`) automatically keep `idx_k_pool`, GDN states, DFlash-2 rings, and GPU PLE in VRAM while placing QSA K/V/scales in GPU-mapped pinned host RAM (`HostMappedBuffer`, `CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`). A write-through VRAM hot ring (`4,096` tok/slot on HF, `32`-token speculative guard band, `0` `ptxas` spills on `sm_120a`/`sm_121a`) plus a 1-layer shared VRAM prefill staging buffer keeps single-launch CUDA Graphs intact (`0` CPU syncs, `100%` bit-exact parity across `M=1`, `DFlash-2`, `hot_cap=128` wrap-around + rollback, 4-slot `clone_slot`, and GGUF `MTP` + Turn-2 prefix cache). Full design & Phase 1 vs Phase 2 profiling: [`docs/superpowers/specs/2026-12-26-qwen4-cuda-uva-host-kv-design.md`](./superpowers/specs/2026-12-26-qwen4-cuda-uva-host-kv-design.md) · Recipes: [RTX PRO 6000](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md), [RTX 5090](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md), [RTX 5060 Ti](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md).

| GPU & Mode | Workload | VRAM (`--no-host-kv`) | UVA Host KV (`--host-kv` / Auto) | Footprint (`VRAM` + `Pinned RAM`) | Notes |
|---|---|---:|---:|---|---|
| **1× RTX PRO 6000 WS** (HF `NVFP4 + DFlash2`, `dev_ple=true`) | `32K` code / JSON / prose | `703.5 / 952.4 / 313.8` | **`703.1 / 952.4 / 313.8 tok/s`** | `42.55` + `0.31 GiB` | **`0.0%` overhead** (hot ring hit) |
| **1× RTX PRO 6000 WS** (HF `NVFP4 + DFlash2`) | `125K` NIAH · `1M` NIAH | `10,049` / `232.7` · `3,445` / `227.3` | **`9,711` / `162.0` · `3,212` / `180.6` (`PASS`)** | `42.71`+`1.26` · `44.10`+`10.08 GiB` | `-3.4%` / `-6.8%` pf (`6.3×` vs pure UVA) |
| **1× RTX PRO 6000 WS** (HF `NVFP4 + DFlash2`) | `64`-slot `4K` (`p=2048`) | `16,976` pf / `3,105.3` dec | **`16,901` pf / `3,103.7` dec** | `49.54` + `2.52 GiB` | **`-0.05%` dec** (`5.5×` vs pure UVA) |
| **1× RTX PRO 6000 WS** (HF `NVFP4 + DFlash2`, `dev_ple=true`) | **`64`-slot `128K`** (`p=4K` / `16K` shared) | *(OOM ~120 GiB)* | **`15,792` / `1,607.0` · `632K` / `858.8 tok/s`** | **`53.60` + `80.62 GiB`** | **Unlocked** (`1,048,576` active tokens) |
| **1× RTX 5090** (HF `NVFP4`, overlayfs `dev_ple=false`) | `60K` A/B · `500K` NIAH · `64×29.8K` | `1,673` pf (`60K`) · `4K` max @ 64 slots | **`1,688` pf (`60K`) · `500K PASS` · `64×29.8K`** | `22.29`+`5.04` (`500K`) · `29.46`+`18.31` | **`7.3×` per-slot ctx** @ 64 slots |
| **1× RTX 5090** (GGUF `UD-IQ4_XS` + MTP) | `250K` NIAH + Turn-2 cache | *(OOM on 1× 32 GB)* | **`1,248.4` pf / `68.7` T2 dec (`PASS`)** | **`20.36` + `2.92 GiB`** | `100.0%` T2 hit (`216.1 ms` TTFT) |
| **1× RTX 5060 Ti 16 GB** (GGUF `UD-IQ2_M` + MTP, Gen4 x8) | `32K` A/B · **`250K` NIAH** | `128.9 / 202.1` · *(OOM @ 250K)* | **`127.1 / 193.8` · `2,061.9` pf / `96.1` T2 (`PASS`)** | **`15.09` + `2.92 GiB`** | **`5.0×` pf** vs pure UVA; `512K` loads (`15.13`+`5.84`) |
| **2× RTX 5060 Ti 16 GB** (HF `NVFP4` TP=2, Gen4 x8) | `32K` A/B · `60K` · `124K` NIAH | `303 / 422 / 215` · `3,715` · `2,975` pf | **`303 / 478 / 215` · `3,530` · `2,775` pf (`PASS`)** | `11.32` + `1.26 GiB` (`124K`) | `-5.0%` / `-6.7%` pf, exact parity |

---

## Benchmarks (NVIDIA DGX Spark — `GB10` Grace Blackwell Superchip, 128 GB Unified LPDDR5x, `sm_121a` CUDA: Qwen4-35B-A3B Multi-Quantization & Physical Roofline)

Measured on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `aarch64-unknown-linux-gnu`, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read** / `220.6 GB/s` `cuMemcpyDtoD` R+W, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills) with zero env flags required. Full serving & CLI recipe: [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md).

All 8 configurations below automatically upload the **20.5B Engram PLE table to device memory** (`dev_ple=true` / `ple=VramSharded`, cgroup-v2 + OS page-cache reclaimable headroom aware via `Context::memory_for_slots()`, `MADV_DONTNEED` after `MXFP8`/PLE packing), keep lossless `FP16` QSA KV on GGUF up to `128K` context, fuse mixed `Q8_0 + Q6_K` Hyper-Connections (`q4_hc_up_mix_q6k_m1..m16`), run `M <= 16` `Q6KP`/`Q8P` 4-bit screened 248,320-row LM heads across both `M=1` and `DFlash-2` greedy verify, capture the 5-layer `DFlashCuda` draft pass in a single CUDA Graph (`2.1 ms/round` with `dflash-Q4_K_M.gguf`), and sample `T > 0` `DFlash-2`/`MTP` rows on-GPU (`ink2_sample_rows_f32`).

| Qwen4-35B-A3B Format / Checkpoint (`ctx = 32,768`, `TP = 1`) | Total Mem (incl. GPU PLE) | `pp4096` Prefill | Plain `M=1` Decode | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math | Live HTTP / Batching Highlights |
|---|---:|---:|---:|---:|---:|---|
| **GGUF `UD-IQ2_M`** (`+ IQ4_NL` PLE) | `~28.0 GiB` | `3,306.0 tok/s` | **`82.6 tok/s`** | **`266.7† / 219.0 / 240.3 tok/s`** | **`252.2 / 120.4 / 259.4 tok/s`** | **`BurstEdit`: `288.2 tok/s` E2E (`341.1 tok/s` decode)** |
| **GGUF `UD-IQ3_XXS`** (`+ IQ4_NL` PLE) | `~30.4 GiB` | `3,563.7 tok/s` | **`75.8 tok/s`** | **`253.3 / 188.9 / 221.5 tok/s`** | **`246.0 / 164.4 / 230.5 tok/s`** | `3.38–3.43×` over `M=1` (`256/256` JSON & `T=0.6` math exact) |
| **GGUF `UD-IQ4_XS`** (`+ IQ4_NL` PLE) | `~33.4 GiB` | `3,668.8 tok/s` | **`75.2 tok/s`** | **`247.6 / 204.5 / 183.1 tok/s`** | **`244.6 / 193.1 / 188.3 tok/s`** | **`BurstEdit`: `259.1 tok/s` E2E (`300.2` dec)** · `T=0.6` JSON `208.3` E2E · `24/24` `llama.cpp` exact |
| **HF `NVFP4`** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `Dflash2`) | `~42.8 GiB` | **`3,843.4 tok/s`** | `63.7 tok/s` | **`224.2 / 184.5 / 85.0* tok/s`** | **`212.6 / 156.2 / 83.2* tok/s`** | **`--slots 16`: `762.1 tok/s` JSON / `488.1` code / `489.4` `T=0.6`** |
| **GGUF `UD-Q4_K_M`** (`+ IQ4_NL` PLE) | `~36.1 GiB` | `3,515.0 tok/s` | `68.6 tok/s` | **`218.8 / 197.1 / 158.2 tok/s`** | **`218.6 / 170.4 / 158.3 tok/s`** | `Q8P` verify screen + O(1) LPT `Q5_K`/`Q6_K` MoE (`256/256` JSON exact) |
| **GGUF `UD-Q6_K`** (`+ Q8_0` PLE) | `~50.5 GiB` | `3,308.3 tok/s` | `66.7 tok/s` | **`190.0 / 155.0 / 157.0 tok/s`** | **`184.9 / 161.5 / 158.1 tok/s`** | **`95.6%` of `233.5 GB/s` physical LPDDR5x bus ceiling** (`223.2 GB/s` payload BW) |
| **GGUF `Q8_0`** (`+ Q8_0` PLE) | `~56.9 GiB` | `2,924.7 tok/s` | `60.6 tok/s` | **`172.4 / 166.2 / 147.6 tok/s`** | **`171.2 / 149.4 / 128.3 tok/s`** | **`91.3%` of physical bus ceiling** (`213.3 GB/s` payload BW, `24/24` `llama.cpp` exact) |
| **HF `FP8` (`MXFP8`)** (`Qwen/Qwen4-35B-A3B-FP8` + `Dflash2`) | `~57.5 GiB` | `3,375.9 tok/s` | `57.3 tok/s` | **`156.0 / 136.7 / 72.0* tok/s`** | **`146.7 / 132.1 / 70.6* tok/s`** | Official 8-bit HF safetensors on 1 chip (`3/3` greedy & sampled exact) |

*\*`perf_qwen4_cuda`'s third HF prompt is open-ended long-form `prose` (`85.0 / 72.0 tok/s`), whereas `perf_qwen4`'s third GGUF prompt is `math` derivation (`147.6–259.4 tok/s`); open-ended GGUF prose runs `70.7–97.3 tok/s` across `Q8_0`..`UD-IQ2_M`. `†` `UD-IQ2_M` reaches `266.7 tok/s` JSON with `dflash-Q8_0` and `255.6 / 219.0 / 240.3 tok/s` with `dflash-Q4_K_M`.*

### DGX Spark `GB10` Physical LPDDR5x Roofline (`233.5 GB/s` Measured 48-SM Streaming Read)

Exact per-step DRAM payload traffic across the 40-layer trunk (`blk.0..blk.39`, excluding inline MTP `blk.40`), `8 / 256` active routed experts, screened 248,320-row `output.weight` (`54.5%` `Q8P` / `70.5%` `Q6KP`), and `125.8 MB` 30-layer Gated-DeltaNet recurrent state R+W (`+ 30 MB` KV/activation R+W):

| Checkpoint | Exact `M=1` Payload / Step | Measured `M=1` | Effective Payload BW | **% of `233.5 GB/s` Roof** | Hard `100%`-Bus `M=1` Limit |
|---|---:|---:|---:|---:|---:|
| **`UD-Q6_K`** | `3,347 MB` | `66.70 tok/s` | **`223.2 GB/s`** | **`95.6%`** | `69.8 tok/s` |
| **`Q8_0`** | `3,520 MB` | `60.58 tok/s` | **`213.3 GB/s`** | **`91.3%`** | `66.3 tok/s` |
| **`UD-Q4_K_M`** | `3,100 MB` | `68.60 tok/s` | **`212.7 GB/s`** | **`91.1%`** | `75.3 tok/s` |
| **`UD-IQ3_XXS`** | `2,730 MB` | `75.76 tok/s` | **`206.8 GB/s`** | **`88.6%`** | `85.5 tok/s` |
| **`UD-IQ4_XS`** | `2,691 MB` | `75.22 tok/s` | **`202.5 GB/s`** | **`86.7%`** | `86.8 tok/s` |
| **`UD-IQ2_M`** | `2,286 MB` | `82.56 tok/s` | **`188.7 GB/s`** | **`80.8%`** | `102.2 tok/s` |

### `Q8_0` Prefill Tuning on GB10 (`sparky2`): `chunk=4096` + sequential `chunk16` GDN scan (`+12%`)

The highest GGUF that runs on a `128 GB` GB10 is `Q8_0` (`60 GB` incl. the `Q8_0` PLE shard; `BF16` is `112.8 GB` of weights and does not fit). Its `M=1` decode is bus-bound (`~94%` of the `233.5 GB/s` roof on `sparky2`: `16.1 ms/step`, `62.1 tok/s`; `LUNATIC_GDN_FP16_STATE=1` halves the `125.8 MB` FP32 recurrent-state traffic for `+2.4%` at `PPL 4.9305 -> 4.9385` on `README.md`, opt-in), so the headroom is prefill. `LUNATIC_PREFILL_PROFILE=1` per `4096`-token chunk (`~1,230 ms`): MoE experts `35%` (grouped W8A8 IMMA, `~3.9 ms/layer` weight-read floor + `~1.8 ms` per `1024` tokens), hyper-connection pre/mid `19%`, GDN scan `14%`, QSA layers `17%` (sparse attention is L2-bandwidth-bound: every query token re-reads its `2048` selected K/V rows, `~16 GB/layer`), GDN projections `7%` (`85–90` int8 TOPS in isolation, `qsc_parity::q8_dense_prefill_gemm_bench`). Two defaults changed:

| Change | Why | Measured (`pp8192`, interleaved A/B) |
|---|---|---:|
| Prefill chunk `2048 -> 4096` on `>= 64 GiB` parts (`default_qwen4_prefill_chunk`; the free-memory clamp allows `4096` with `>= 32 GiB` free) | doubles tokens/expert so grouped MoE tiles fill | `2,960 -> 3,248 tok/s` (`+9.7%`) |
| GDN chunked scan: sequential `q4_gdn_chunk16_tc` instead of the two-pass `wy32` scan when `sm_count < 64` (`LUNATIC_GDN_C16=0|1` overrides) | WY32 was tuned on an `82`-SM RTX 3090; on `48` SMs its extra passes cost more than the shorter serial chain saves | `+3.2%`; `+17%` on a `12K` NIAH prefill (`2,691 -> 3,161 tok/s`, same reply) |

Net on `sparky2`: `pp4096` `2,960 -> 3,284`, `pp8192` `2,887 -> 3,232`, `pp16384` `3,218 tok/s`; `12K`-prompt NIAH `3,131 tok/s` `PASS`. `chunk=8192` and doubling the sparse-attention occupancy measured no change. GB10 is power-capped (`SW Power Cap`; SM clock `3003 -> ~2411 MHz` under sustained GEMM load), so prefill numbers drift `5–8%` between sequential runs — compare interleaved runs only. Details: [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md) §4b.

---


### GGUF `--slots N` Batched Decode on GB10 (`sparky2`, `UD-IQ4_XS`, `TP = 1`)

`serve <qwen4 gguf> --slots N` batches up to `N` concurrent requests in one CUDA-graphed trunk pass (per-slot KV / GDN / conv / indexer / PLE arenas via pinned async DMA `row_slot`/`row_pos` inside single-launch batched PLE/indexer/GDN/QSA kernels; per-batch-size CUDA graphs `1..=64` with `QWEN4_NO_GRAPH=1` opt-out; `prefill_ragged_slots` identical-prompt deduplication via `clone_slot`; IMMA HC + `m32_tc` narrow-N Split-K + single-pass IMMA `lm_head` for `B > 8`; per-slot prefix snapshots via `batched_slot_hint` with `LUNATIC_NO_BATCH_PREFIX=1` opt-out; lone requests keep the single-slot speculative path). Aggregate 128-token HTTP SSE throughput (`--slots 32 --no-draft --ctx 4096`, `GB10` `sparky2`): `UD-IQ4_XS` distinct prompts **`72.2 → 421.1` (`C=16`) / `536.6 tok/s` (`C=32`)** decode (`342.9 / 415.7` E2E), `T = 0.6` **`402.2 / 483.2 tok/s`** decode (`328.8 / 381.0` E2E), identical-prompt wave **`516.9` (`C=16`, TTFT `99 ms`) / `737.1 tok/s` (`C=32`, `727.1` E2E, TTFT `114 ms`)**; `Q8_0` distinct **`61.8 → 311.1 tok/s`** (`C=16`), identical-prompt **`427.7` (`C=16`) / `660.2 tok/s` (`C=32`, `645.7` E2E, TTFT `181 ms`)**. Per-slot prefix snapshots (`UD-IQ4_XS --slots 4 --no-draft --ctx 8192`, ~3.8K-token prompts): lone sampled `T = 0.6` turn-2 TTFT **`1,610 ms → 73.9 ms` (`21.8×`)**, two interleaved conversations **`2,692 ms → 129 ms` (`20.9×`)**. `info --slots 16` `43.10 GiB` vs `43.00 GiB` engine VRAM; sampled rows reproducible by seed; CUDA-graphed output matches `QWEN4_NO_GRAPH=1` bit-for-bit; batched rows equal lone plain decode until the first near-tie token (`M = B` reduction order), deterministic across runs. Single-slot path unchanged (`24/24` llama.cpp parity on `UD-IQ4_XS`, `12K` NIAH PASS). Details: recipe §4c.

### GGUF DFlash-2 Tree Verification on GB10 (`sparky2`, `LUNATIC_Q4_TREE=1`, opt-in)

`LUNATIC_Q4_TREE=1` verifies a calibrated best-first DFlash-2 tree (`LUNATIC_Q4_TREE_MAXNODES=8` default, `LUNATIC_DFLASH_TREE_TEMP=0.85`, greedy, dense attention range `pos0 + depth <= top_blk * 4`) using CUDA-graphed `verify_dflash_tree` (`q4_gdn_conv_silu_tree`, `q4_gdn_state_step_tree`, `q4_qsc_ple_conv_add_tree`, `0` ptxas spills on `sm_121a`) with an `is_linear` (`save_mask == 0`) fast path to the graphed linear chain + O(1) `live_slot` swap, and `commit_dflash_tree_path` (KV compaction + in-place GDN/PLE replay + indexer repair). Measured on `sparky2` (`UD-IQ4_XS` + `dflash-Q4_K_M`, 256 tok, 2 interleaved rounds, chain-8 vs `LUNATIC_Q4_TREE=1`): prose `89.4 -> 106.5 tok/s` (**+19.0%**, `2.37 -> 2.90 tok/rnd`), math `181.9 -> 192.5` (**+5.8%**, `4.65 -> 5.00`), python `208.5 -> 207.3` (tie, `5.57 -> 5.67`), JSON `230.5 -> 237.4` (**+3.0%**, `6.24 -> 6.54`, `256/256` exact); `4K` NIAH (dense→sparse handoff) `PASS`. On `Q8_0`: wins prose/math/JSON (`+2–4%`) and trails python (`155.9` vs `177.1`), so it ships opt-in (`LUNATIC_Q4_TREE=1`, default off). Wider trees (`12–16` nodes) are slower on GB10 due to `m > 8` MoE expert traffic + `block_size = 8` depth cap. Details: recipe §4d.

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: Qwen 3.x Family & `NVFP4` Multi-Model Sweep)

Measured on the same **`sparky1`** (`1× NVIDIA GB10`, `sm_121a`, `48 SMs`, `121.69 GiB` LPDDR5x @ `~273 GB/s` spec / `233.5 GB/s` measured 48-SM streaming read, CUDA `13.0`, `0` `ptxas` spills) with `TP = 1`, `ctx = 32,768`, `256` output tokens (`perf_qwen35 --ctx 32768 --iters 256`; plain `M=1` runs set `LUNATIC_NO_BURST=1`). `pp4096` is `--prompt-len 4096`. `MTP-2` is `--n-draft 1` (inline `blk.N.nextn.*` or auto-discovered external `mtp-*.gguf`); `DFlash-2` is `--dflash` (`B = 16` for the 4B/9B/35B 6L drafters, `B = 8` for the 27B 5L `dflash-Qwen3.8-27B-*.gguf` drafter). `JSON / Code / Math` are the three `--verify-dflash-parity` / `--verify-mtp-parity` prompts at `T = 0` and `T = 0.6, top_k = 20, top_p = 0.95`. Full recipe, quick-start commands, live HTTP checks and per-step byte accounting: [`recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`](../recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md).

| Model / Checkpoint | Total Mem (`@32K`) | `pp4096` Prefill | Plain `M=1` | `MTP-2` Greedy / `T=0.6` | `DFlash-2` Greedy JSON / Code / Math | `DFlash-2` `T=0.6` JSON / Code / Math |
|---|---:|---:|---:|---:|---:|---:|
| **Qwen3.5-4B** `IQ4_XS` + `DFlash` `Q8_0` | `3.82 GiB` | `5,703.0 tok/s` | **`87.76 tok/s`** | — | **`393.4 / 254.4 / 244.3 tok/s`** | **`371.3 / 242.1 / 211.8 tok/s`** |
| **Qwen3.5-4B** `Q8_0` + `mtp-Q8_0` / `DFlash` `Q8_0` | `5.69 GiB` | `5,910.3 tok/s` | `52.08 tok/s` | **`77.70 / 74.02 tok/s`** | `299.1 / 264.1 / 211.8 tok/s` | `313.5 / 169.7 / 263.6 tok/s` |
| **Qwen3.5-9B** `IQ4_XS` + `DFlash` `Q8_0` | `6.33 GiB` | `3,867.9 tok/s` | **`48.41 tok/s`** | — | **`249.9 / 158.2 / 183.3 tok/s`** | **`253.0 / 107.7 / 165.9 tok/s`** |
| **Qwen3.5-9B** `Q8_0` + `DFlash` `Q8_0` | `10.39 GiB` | `3,782.5 tok/s` | `28.06 tok/s` | — | `185.9 / 135.1 / 137.5 tok/s` | `183.2 / 125.7 / 128.6 tok/s` |
| **Qwen3.5-9B** `NVFP4` GGUF (inline MTP) + `DFlash` `Q8_0` | `6.72 GiB` | `2,621.5 tok/s` | `40.85 tok/s` | **`66.02 / 61.83 tok/s`** | `227.7 / 126.0 / 143.3 tok/s` | `234.2 / 149.9 / 161.7 tok/s` |
| **Qwen3.8-27B** HF `NVFP4` (`nvidia/*`, embedded MTP) | `25.92 GiB` | `876.8 tok/s` | **`11.61 tok/s`** | **`19.80 / 19.63 tok/s`** | `68.0 / 36.2 / 64.5 tok/s` | `68.0 / 33.7 / 59.4 tok/s` |
| **Qwen3.8-27B** ggml `NVFP4` + `mtp-Q8_0` / `DFlash` `Q8_0` | `20.28 GiB` | `848.6 tok/s` | `11.50 tok/s` | **`19.78 tok/s`** (greedy) | `60.8 / 19.2 / 50.2 tok/s` | `24.2 tok/s` (default prompt) |
| **Qwen3.8-27B** `UD-IQ4_XS` + `MTP/mtp-Q4_0` / `DFlash` `Q8_0` | `16.10 GiB` | `1,003.0 tok/s` | **`14.73 tok/s`** | **`22.86 / 22.75 tok/s`** | **`78.5 / 27.1 / 61.5 tok/s`** | **`76.5 / 24.6 / 70.3 tok/s`** |
| **Qwen3.8-27B** `Q8_0` + `MTP/mtp-Q4_0` / `DFlash` `Q8_0` | `29.79 GiB` | `1,221.5 tok/s` | `8.11 tok/s` | **`14.42 / 11.95 tok/s`** | `51.0 / 22.0 / 50.9 tok/s` | `52.6 / 36.2 / 46.0 tok/s` |
| **Qwen3.6-35B-A3B** `UD-IQ2_M` (inline MTP) + `DFlash` `Q8_0` | `12.28 GiB` | `4,822.1 tok/s` | **`96.99 tok/s`** | **`140.4 / 136.9 tok/s`** | `122.2 tok/s` (default prompt) | `87.7 tok/s` (default prompt) |
| **Qwen3.6-35B-A3B** `UD-IQ4_XS` (inline MTP) + `DFlash` `Q8_0` | `18.17 GiB` | **`5,080.7 tok/s`** | **`78.16 tok/s`** | **`105.9 / 103.0 tok/s`** | **`265.9 / 187.7 / 176.9 tok/s`** | **`254.0 / 153.1 / 186.4 tok/s`** |
| **Qwen3.6-35B-A3B** `UD-Q4_K_M` (inline MTP) + `DFlash` `Q8_0` | `22.32 GiB` | `4,851.2 tok/s` | `74.92 tok/s` | **`103.9 / 98.9 tok/s`** | `79.5 tok/s` (default prompt) | `96.4 tok/s` (default prompt) |
| **Qwen3.6-35B-A3B** `Q8_0` (inline MTP) + `DFlash` `Q8_0` | `36.42 GiB` | `4,067.1 tok/s` | `65.78 tok/s` | **`87.4 / 84.9 tok/s`** | `74.0 tok/s` (default prompt) | `69.1 tok/s` (default prompt) |
| **Qwen3.6-35B-A3B** HF `NVFP4` (`nvidia/*`, embedded MTP) | `23.30 GiB` | `4,179.6 tok/s` | **`73.79 tok/s`** | **`102.6 / 102.4 tok/s`** | `236.9 / 220.1 / 161.7 tok/s` | `235.1 / 128.0 / 161.2 tok/s` |
| **Qwen3.5-122B-A10B** HF `NVFP4` (`nvidia/*`, embedded MTP) | `78.50 GiB` | `1,291.4 tok/s` | **`18.08 tok/s`** | **`28.20 / 27.29 tok/s`** | — | — |

### Qwen 3.x GB10 Highlights & Measured Caveats

- **Single-box `122B-A10B` fits on 128 GB:** HF `nvidia/Qwen3.5-122B-A10B-NVFP4` at `ctx = 32,768` uses `78.50 GiB` (`74.87` weights + `0.75` KV + `0.73` state), `1,291.4 tok/s` `pp4096`, **`18.08 tok/s` plain `M=1`**, and **`28.20` / `27.29 tok/s` with embedded routed-MoE MTP** (`T = 0` / `T = 0.6`, `64/64 × 3` exact parity); HTTP `T = 0.6` SSE `26.7 tok/s` E2E, `BurstEdit` `24.9 tok/s` E2E.
- **`MTP-2` (`n_draft = 1`) is `64/64` exact vs plain `M=1` on every tested checkpoint and prompt** (greedy + seeded `T = 0.6`). **`DFlash-2` (`B = 16` 6L drafters / `B = 8` for the 27B 5L drafter; target verified at `M = B`) is not bit-exact on real weights** — batched `M = B` GEMM reduction order flips near-tie argmaxes (e.g. `35B-A3B UD-IQ4_XS`: `256/212/33` of `256` tokens exact on JSON/code/math; `4B IQ4_XS`: `256/67/256`), deterministic and usually re-joining within 1–6 tokens. Toy-model GPU tests assert bit-exact DFlash parity because their margins are wide.
- **Prefix-cache replay (`--prefix-test --prompt-len 4096`, `--no-draft` except the MTP row):** `16/16` parity on `9B` (`4,115 / 4,135`, cold `1,111.0 ms` -> cached `44.4 ms`, `25.0×` faster cached TTFT), `27B` HF `NVFP4` (`32.2×`), `35B-A3B` (`13.3×` `--no-draft` / `32.0×` with MTP) and `122B-A10B` (`14.7×`); **`4B Q8_0` is `8/16`** (cached vs cold flips at token 8, `15.7×`). Restored prompt-end anchors re-cut the GDN tail chunk and can flip a near-tie versus a differently-cut cold prefill; chunk-aligned interior anchors and MTP-primed anchors are bit-exact.
- **NIAH (`--niah --prompt-len 32768`, 31.3K tok):** passes on `4B Q8_0`, `27B UD-IQ4_XS` / HF `NVFP4` (`31,281` tokens, `641.3 tok/s` pf / `10.22` dec) / ggml `NVFP4`, `35B-A3B UD-IQ4_XS`. `perf_qwen35` encodes ChatML prompts with `Tokenizer::tokenize_protocol_segment` because the HF tokenizers mark `<think>` / `</think>` `"special": false` (raw `encode` split them into 6 BPE subtokens and left the assistant in an unclosed thought state).
- **Live HTTP (`serve --ctx 32768 --slots 1`):** `Qwen3.6-35B-A3B-UD-IQ4_XS` + `dflash-Qwen3.6-35B-A3B-Q8_0` reaches **`133.8 tok/s` E2E `T = 0.6` SSE** (`139.8` decode, `81.5 ms` TTFT), **`121.4 tok/s` `BurstEdit` E2E** (`2.11 s`), `2,195 ms -> 462 ms` 2-turn prefix cache (`cached = 4,096 / 4,520`), and native `get_weather` `<tool_call>`. `122B-A10B` HTTP 2-turn prefix cache: `10,807 ms -> 2,812 ms` (`cached = 4,096 / 4,522`), `26.7 tok/s` `T = 0.6` SSE, `24.9 tok/s` `BurstEdit`.
- **`NVFP4` `M=1` is dequant-bound:** HF/GGUF `NVFP4` and `UD-IQ2_M` reach `173–208 GB/s` effective payload bandwidth per step (`74–89%` of the `233.5 GB/s` reference), vs `203–226 GB/s` (`87–97%`) for dense `Q8_0` / `IQ4_XS` / `UD-IQ4_XS`; `122B-A10B` HF `NVFP4` measures `237.3 GB/s` (`101.6%`), i.e. slightly above the 48-SM `uint4 __ldcs` microbenchmark.
- **Multi-slot batching (`serve --slots 1..64` on CUDA `TP = 1`; single slot on Metal/Vulkan/`TP = 2`, except Qwen4 Linux Vulkan `--slots N` greedy slots — see [Qwen4 concurrent decode slots on AMD Strix Vulkan](#qwen4-concurrent-decode-slots-on-amd-strix-vulkan)):** `Qwen35Cuda` decodes `B` rows in one `M = B` wave with a per-bucket CUDA graph (`B ∈ {2, 4, 8, 16, 32, 64}`; other widths run graphless, `Q35_NO_GRAPH=1` opts out and also disables the c=1 `M=1` decode graph), FP16 batched GDN state (`LUNATIC_GDN_FP16_STATE=0` forces FP32; `=1` flips the c=1 arena too), and a per-slot prompt snapshot that restores on an exact prompt extension (`LUNATIC_NO_BATCH_PREFIX=1` opts out). Prefill stays serial per slot, so TTFT grows with the burst. `--no-draft --ctx 32768`, `temperature: 0`, `128` output tokens, distinct `~170`-token prompts over `/v1/completions` SSE (`35B-A3B UD-IQ4_XS` at `--slots 16`, `122B-A10B` HF `NVFP4` at `--slots 8`):

  | Checkpoint / `--slots` | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 | C=64 |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | `35B-A3B UD-IQ4_XS` aggregate tok/s (`--slots 16`, else noted) | `81.9` | `131.2` | `204.4` | `293.3` | **`301.6`** | `365.0` *(32 slots)* | `469.9` *(64 slots, `ctx 16384`)* |
  | `35B-A3B` mean TTFT | `105 ms` | `194 ms` | `379 ms` | `749 ms` | `1,490 ms` | `2,290 ms` | `5,397 ms` |
  | `122B-A10B` HF `NVFP4` (`8` slots) aggregate tok/s | `19.5` | `22.2`* | `43.7`* | **`67.2`** | `70.7` *(2 waves)* | — | — |
  | `122B-A10B` mean TTFT | `379 ms` | `731 ms` | `1,453 ms` | `2,918 ms` | `9,550 ms` | — | — |

  `*` one greedy row hit EOS before `128` tokens, which reads low. `Q35_NO_GRAPH=1` (`C = 16`: `294.6 tok/s`) and `LUNATIC_GDN_FP16_STATE=0` (`276.4`) on the same server attribute the `269.1 → 301.6` gain mostly to the FP16 batched state. The single-slot path is untouched: a lone `35B-A3B` + MTP chat request (greedy, or sampled with a draft loaded; with a draft a sampled request only joins a wave once another is queued) decodes `114.2 tok/s` at `--slots 16` vs `114.5 tok/s` at `--slots 1` (`89.0 tok/s` with `--no-draft`), keeps its `4,096`-token interior prefix anchor across a 2-request batched wave (which clobbers the c=1 arena at `--slots 1`), and batched rows report per-slot snapshot hits in `x-lunatic-prefix-hit` / `x-lunatic-prefix-reason: prefix-hit`, `cached_tokens`, and Anthropic `cache_read_input_tokens` (`disabled` / `0` on cold misses; two interleaved `3.8K`-token conversations: turn-2/3 TTFT `1,863 ms` → `~100 ms`). Batched GEMM/MoE reduction order flips near ties: greedy completions matched serial `7/32` on a thinking prompt (`13/16` on a deterministic number-list prompt) with `32/32` rows answering their own prompt. Detail and commands: [`recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`](../recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) section 7.

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: Meta Muse Glimmer 1.5 30B `NVFP4`, Multi-Quant & `DFlash-2` Tree / Sampled Suite)

Measured on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `aarch64-unknown-linux-gnu`, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read**, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills across all `1,086` CUDA kernels) with zero environment flags required. Full serving & CLI recipe: [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md).

All configurations run with lossless `FP16` SWA-2048 + Global NoPE KV (`kv=swa_f16+glob_f16`, cgroup-v2 + OS page-cache reclaimable headroom aware via `Context::memory_for_slots()`), 8 GPU `PrefixSlot`s, `102,400`-row GPU `.qsc` shortlist, fused two-stage `NVFP4` greedy `w_output` argmax (`0` `[M, 202048]` `d_logits` DRAM write/re-read), `M <= 32` `Q6KP`/`Q8P` 4-bit screened 202k-vocab LM heads (skipping duplicate `df2_w_output` on `Q8P`, `-1.37 GiB` on `Q8_0`), single-sweep coalesced `float4` `M <= 64` `W4A4`/`W4A16` + `65 <= M <= 127` `MXFP8` short-prompt TTFT (`88.0–89.4 ms` 68-tok TTFT) + L2 Group-M (`GROUP_M = 8`) swizzled 1-barrier 3-stage `W4A4` (`OMMA.16864`) + `BF16` intra-prefill residual `d_h` (`GL_ELEM_FLAG_BF16_H`, `-50%` `d_h` DRAM traffic) + vectorized `4`-tok/CTA `BF16` `gl_qk_norm_rope_kv` `M >= 128` prefill pipeline (`qkvg`, `wo`, `ffn_gu`, `ffn_down` & warp-coalesced `gl_postnorm_res_tap_prenorm_nvfp4_sm120`) + `QMMA.MXFP8.16832` prefill FlashAttention-3 (`gl_attn_prefill_mxfp8_sm120` over a compact `FP16`-backed `MXFP8` KV prefill shadow: **`4,438–4,606 tok/s` `2K`, `4,436–4,570 tok/s` `4K`, `3,844–3,967 tok/s` `32K`, `3,350–3,464 tok/s` `64K`, `2,674–2,759 tok/s` `128K`, `1,930–1,949 tok/s` `256K`**), **`256`-token paged 13-layer Global KV + 5-layer `DFlash-2` draft KV multi-slot continuous batching (`--slots 2..64`, `16,384` `FP16` pages = `4.19M` tokens, reaching `1,436–1,450 tok/s` E2E / `1,591–1,615 tok/s` decode on `C = 64` Code and `817–877 tok/s` E2E / `923–934 tok/s` decode on `C = 64` Prose with `0` errors)**, 2-stage `cp.async.cg` direct-`FP16` (`HMMA.16816.F16`) decode/tree-verify attention (`pos0 >= 16K` `M = 1` `split_k = 48` dual CUDA Graphs), slim `NVFP4` `DFlash-2` (`Q8_0` conv/selector + fused `gl_df2_dyn_conv2_nvfp4_sm120` + `W4A4` shortlist head), zero-sync `32`-node (`NVFP4` & `Q8_0` `_m32_tc` default on `Sm121a`; `16`-node low-bit `.qsc`; up to `64`-node `uint64_t` via `LUNATIC_GLIMMER_TREE=64`) best-first tree verification (`24/24` `glimmer_quality.py` identical replies vs `--no-draft`), backward-discounted `16×16` Viterbi Bellman DP (`gamma = 0.20`), and on-GPU `T > 0` speculative verification (`ink2_sample_rows_f32`).

| Muse Glimmer 1.5 30B Checkpoint + `DFlash-2` (`ctx = 32,768`, `TP = 1`) | Total Mem (`FP16` KV) | `pp4096` Prefill | Plain `M=1` Decode (% of `233.5 GB/s` Roof) | `DFlash-2` Greedy LRU-512 (3-trial median) | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math |
|---|---:|---:|---:|---:|---:|---:|
| **Official HF `NVFP4`** (`meta-models/…-NVFP4` + `…-NVFP4-assistant`) | `25.63 GiB` | **`4,436.3–4,570.1 tok/s`** (`4,438–4,606` `pp2048`) | `14.77 tok/s` (**`94.4%`**, `220.3 GB/s`) | **`99.46–104.52 tok/s`** (`8.52–8.96` tok/rnd, best `104.76`*) | **`126.0–131.8 / 80.8–85.2 / 110.6–115.6 tok/s`** (`92.9` Code @ `0.55`) | **`135.5 / 92.8 / 114.0 tok/s`** (`109.4` LRU-512, `37.1` Prose, `Tree-32`) |
| **GGUF `NVFP4`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.73 GiB` | **`4,174.1 tok/s`** | `14.76 tok/s` (**`94.3%`**, `220.2 GB/s`) | **`100.93 tok/s`** (`8.66` tok/rnd, best `100.97`) | **`137.4 / 87.6 / 99.3 tok/s`** (`12.40` tok/rnd JSON) | **`125.3 / 77.9 / 91.7 tok/s`** |
| **Official HF `NVFP4` + BF16 Assistant** (`…-assistant -> Q8_0`) | `26.95 GiB` | **`4,186.7 tok/s`** | `14.77 tok/s` (`94.4%`) | **`82.38 tok/s`** (`7.74` tok/rnd, best `82.84`) | **`120.2 / 75.5 / 109.0 tok/s`** (`249/249` JSON) | `114.5 / 60.3 / 86.1 tok/s` |
| **Official Meta GGUF `INT4-Q4_K`** (`+ dflash-INT4-Q4_K.gguf`) | `25.38 GiB` | `845.1 tok/s` | `14.24 tok/s` (**`91.0%`**, `212.4 GB/s`) | **`86.98 tok/s`** (**`9.12` tok/rnd**, best `87.07`) | **`95.3 / 58.4 / 81.8 tok/s`** (`95.8 / 64.9 / 87.4` `TREE=32`) | **`95.3 / 54.5 / 70.2 tok/s`** |
| **GGUF `UD-IQ4_XS`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.31 GiB` | `850.5 tok/s` | `13.49 tok/s` (`86.4%`, `201.7 GB/s`) | **`68.86 tok/s`** (`7.86` tok/rnd, best `68.87`) | **`94.3 / 56.3 / 72.1 tok/s`** (`249/249` J, `256/256` C) | **`90.3 / 45.6 / 61.9 tok/s`** |
| **GGUF `UD-IQ2_M`** (`unsloth` + `dflash-NVFP4` / `dflash-Q4_K_M`) | `22.08 GiB` | `821.7 tok/s` | **`16.27 tok/s`** (`80.0%`, `186.8 GB/s`) | **`63.72 tok/s`** (`7.74` tok/rnd; `60.64` `Q4_K_M`) | **`85.2 / 58.4 / 67.8 tok/s`** (`249/249` JSON) | **`81.5 / 38.8 / 55.8 tok/s`** |
| **GGUF `Q8_0`** (`unsloth`, `Q8P` head + `dflash-NVFP4.gguf`, `32`-node `_m32_tc`) | **`38.57 GiB`** | `1,152.6 tok/s` | `8.10 tok/s` (**`95.5%`**, `222.9 GB/s`) | **`48.78 tok/s`** (`8.11` tok/rnd, best `48.82`) | **`64.5 / 47.8 / 55.0 tok/s`** (`249/249` J, `256/256` C & M) | **`62.7 / 35.7 / 48.5 tok/s`** (`8.12×` JSON) |

*\*`104.52 tok/s` (`inv_temp = 0.65` default, `85.5 ms/rnd`: `propose = 9.44 ms, verify = 75.08 ms, commit = 0.98 ms`); `LUNATIC_GLIMMER_TREE_TEMP=0.55` reaches `92.87 tok/s` Code and `0.85` reaches `131.48 tok/s` JSON.*

### Muse Glimmer 1.5 GB10 Live HTTP, Long-Context (`32K`–`1M`) & Calibrated Decisions Highlights

- **End-to-End HTTP (`serve --ctx 131072`, HF `NVFP4`):** `scripts/glimmer_quality.py` **`24/24` identical replies & finish reasons** vs `--no-draft` (both `32`-node default and `64`-node `uint64_t` tree); `scripts/compare_glimmer.py` (5-trial median, `512` tok) reaches **`93.9–98.4 tok/s` `code` (best `105.5`), `45.0–45.6 tok/s` `prose` (best `47.0`), and `152.7–166.4 tok/s` `copy` (best `188.2`)** (`LUNATIC_DF2_HEAD_W4A16=1` gives the upper figures on `reasoning_effort="low"`); `T = 0.6` SSE reaches **`120.4 tok/s` decode (`115.6` E2E)** on JSON and **`74.0 tok/s` decode (`72.3` E2E)** on Python code (`93.6 ms` TTFT); `64`-token `"prediction"` `BurstEdit` (`1,820` out tok) sustains **`580.4 tok/s` decode (`468.7 tok/s` E2E, best `582.1–592.6`)**; `reasoning_effort: "medium"` separates `to=self` (`reasoning_content`) and `to=user` (`content`) at **`66.4 tok/s` E2E** with zero leaked header tokens.
- **Long-Context (`2K`–`450K`) Prefill & Non-Repetitive `--decode-at-ctx` Throughput (`HF NVFP4`, `FP16` Global KV + `BF16` `d_h` + V-Permuted `MXFP8` Prefill Shadow):** Cold prefill reaches **`3,862–4,018 tok/s` (`512`, `127.4–132.6 ms`), `4,438–4,606 tok/s` (`2K`, `444.6–461.4 ms`), `4,283–4,570 tok/s` (`4K`, `896.3–963.2 ms`), `4,343–4,418 tok/s` (`8K`, `1.85–1.89 s`), `4,159–4,212 tok/s` (`16K`, `3.89–3.94 s`), `3,844–4,105 tok/s` (`32K`, `8.00–8.52 s`; `4,221.0 tok/s` `7.43 s` on `31.4K` NIAH), `3,350–3,464 tok/s` (`64K`, `18.92–19.56 s`), `3,276–3,324 tok/s` (`106K`, `32.35 s`), `2,674–3,172 tok/s` (`128K`, `39.47 s` on `125K` NIAH), `1,930–1,949 tok/s` (`256K`, `134.51–135.81 s`), and `1,681.4–1,689.6 tok/s` (`450K` / `449,777` tok, `267.50 s`, `33.71 GiB` UMA)** (`2,476.4 / 1,670.4 tok/s` at `32K / 128K` with 2-stage `cp.async` `--kv-q8`). Honest non-repetitive `--decode-at-ctx` (`256` Python LRU tokens generated after non-repetitive telemetry history) sustains **`13.79–13.98 tok/s` plain `M = 1` and `80.22–82.18 tok/s` `DFlash-2` 32-node tree (`5.77×–5.93×`, `7.29–7.50 tok/rnd`) at `pos = 32,768`**, and **`12.67–12.87 tok/s` plain `M = 1` and `70.02–76.27 tok/s` `DFlash-2` 32-node tree (`5.46×–5.95×`, `7.08–7.73 tok/rnd`) at `pos = 131,072`**.
- **Official `×1` & `16×` Batched `DFlash-2` Tree OpenAI Streaming Benchmarks (`serve --ctx 460800 --slots 16`, `T = 0`, `256` tok, 3-rep median):** With `4`-row/CTA paged attention + fused `split_k == 1` `sigmoid(gate)`, `4`-stage `.L2::256B` + L2 M-tile FIFO `128×128` / `128×48` (`3 CTAs/SM`) `W4A4` GEMMs, per-layer ModelOpt-calibrated `SwiGLU -> NVFP4` epilogue fusion (`M = 256`), pre-repacked `MXFP8` `DFlash-2` conv/selector projections, `W4A4` `DFlash-2` KV commit, and `100 KiB` SMEM `4 CTAs/SM` `smallm64` + open-reasoning adaptive `tree_temp`, single-stream decode reaches **`107.56–107.96 tok/s` on `fibonacci-raw` (`81.7–82.0 ms` TTFT, `8.533 tok/chunk`)** and **`69.30–69.47 tok/s` on `gpu-chat-no-think` (`183.1–184.2 ms` TTFT, `5.689 tok/chunk`)**, while `16×` concurrent batched tree decode reaches **`1,237.7–1,239.7 tok/s` aggregate / `1,233.2–1,235.3 tok/s` steady / `1,208.1–1,209.7 tok/s` E2E (`0.10 s` max TTFT, `7.758 tok/chunk`) on `code`** and **`783.8–789.8 tok/s` aggregate / `759.7–765.3 tok/s` steady / `756.4–761.7 tok/s` E2E (`0.21–0.22 s` max TTFT, `4.923 tok/chunk`) on `chat`** (`24/24` identical replies vs `--no-draft` on `scripts/glimmer_quality.py`).
- **Warm `33K` Multi-Turn Prefix Cache + Non-Evicting `Q = 1` & `Q = 4` `/v1/decisions` & `/v1/systemone`:** Direct `perf_glimmer --pp 32768 --prefix-test` (`32,787 / 32,808` cached) drops from **`8.61 s` cold to `82.5 ms` warm (`104.4×` faster, `16/16` parity; `8.87 s -> 81.2 ms` `16/16` `--no-draft`)**; over HTTP, cold `33,171`-token Turn 1 drops to **`91.8 ms` Turn 2 (`33,176 / 33,207` cached) immediately after an interleaved `Q = 1` `POST /v1/decisions` (`188.2 ms`)** and **`89.0 ms` Turn 3 (`33,208 / 33,234` cached, `166×` faster) after interleaved `Q = 4` `POST /v1/decisions` (`516.0 ms`, `0.00000000` reverse-order max delta) and `POST /v1/systemone` (`3` Qs in `354.0 ms`)**. `perf_glimmer --niah 32768` (`31,363` tok, **`8.03 s`, `3,905.6 tok/s`**) and `--niah 131072` (`125,191` tok, **`45.38 s`, `2,758.7 tok/s`**) both pass (`AMBER-QUARTZ-94812`).
- **Multi-Stream Paged Batched `DFlash-2` HTTP Concurrency (`serve --ctx 131072 --slots 64`, `16,384` `FP16` Global KV pages = `4.19M` tokens, `512` tok/req SSE, `0` errors):** Across `C = 1, 2, 4, 8, 16, 32, 64` concurrent streams, **Python Code** reaches **`127.8 / 207.5 / 279.9 / 450.0 / 729.0 / 1,156.2 / 1,389.2 tok/s` E2E (`131.0 / 212.4 / 286.3 / 466.0 / 771.8 / 1,234.4 / 1,554.8 tok/s` decode)** at `T = 0` (`effort="none"`), **`97.0 / 95.3 / 174.8 / 277.9 / 379.1 / 729.3 / 923.2 tok/s` E2E (`100.6 / 97.3 / 180.8 / 292.0 / 404.3 / 793.7 / 1,078.4 tok/s` decode)** at `T = 0` (`effort="low"`), **`125.5 / 188.4 / 257.0 / 438.1 / 740.6 / 1,223.4 / 1,450.4 tok/s` E2E (`128.6 / 192.0 / 261.6 / 451.3 / 779.7 / 1,335.4 / 1,614.9 tok/s` decode)** at `T = 0.6`, and **`120.1 / 156.6 / 259.2 / 406.6 / 699.4 / 1,175.7 / 1,435.7 tok/s` E2E (`122.9 / 159.5 / 264.0 / 417.9 / 734.0 / 1,277.5 / 1,591.0 tok/s` decode)** at `T = 1.0`; **Technical Prose** reaches **`32.7 / 54.1 / 95.5 / 164.0 / 296.8 / 509.0–517.1 / 816.8 tok/s` E2E (`33.0 / 54.7 / 97.0 / 168.3 / 310.3 / 545.0–549.0 / 922.7 tok/s` decode)** at `T = 1.0` (`effort="low"`) and **`28.3 / 59.3 / 106.0 / 160.5 / 282.3 / 534.3–547.6 / 877.0 tok/s` E2E (`28.4 / 59.6 / 106.6 / 162.1 / 287.6 / 554.3–568.8 / 933.5 tok/s` decode)** at `T = 0.6`, while keeping `24/24` `glimmer_quality.py`, `481.9 tok/s` `BurstEdit`, `0.00000000`-delta `/v1/decisions`, and lazy 50-layer CUDA multimodal vision active on the same `--slots 64` server (`25.18–29.17 GiB` `MemAvailable`).
- **Full `1M` (`1,048,576`) Active Context with Lossless `FP16` KV + `32`-Node Tree:** Allocates in **`37.88 GiB` UMA** (`kv=swa_f16+glob_f16`, keeping 32-node tree verification active at **`99.81–104.60 tok/s` median / `105.03 tok/s` best** LRU-512; **`31.82 GiB` UMA** with `--kv-q8` linear `DFlash-2`).
- **Native Zero-`cuBLAS` CUDA Multimodal Vision (`MuseGlimmer` 50-Layer Tensor-Core ViT + `DFlash-2` 32-Node Tree, `TP = 1`):** Auto-discovers embedded HF `vision_config` (`model-00005-of-00005.safetensors` ModelOpt `MXFP8` / `W4A16_NVFP4` / `BF16`) or sibling/`--mmproj` GGUF `mmproj*.gguf` with **lazy `0 MiB` idle residency** (`3,735.3 MiB` materialized on first image in `3.09 s` on the F16 path; the default W8A8 int8 GEMMs shrink the tower to ~`1.97 GiB` and measure **`20.25 / 55.94 / 138.40 / 343.06 ms`** best vs F16 **`28.82 / 67.32 / 161.61 / 364.40 ms`** at `224×224 / 448×448 / 784×560 / 1120×840`, Split-K verified slower on GB10 LPDDR5x so kept `sm_86`-only). Warm CUDA-Graph `vit_fa2_dh96` (`32×32` sparse window + full attention) encodes **`224×224` (`64` tok) in `32.9–34.2 ms` GPU (`33.2 ms` total), `448×448` (`256` tok) in `70.3–71.1 ms` (`71.6 ms`), `784×560` (`560` tok) in `164.6–168.0 ms` (`168.3 ms`), and `1120×840` (`1,200` tok) in `363.8–366.9 ms` (`367.1 ms`)**. Full 32-node `DFlash-2` tree speculation stays active on single- and multi-image prompts, reaching **`89.8–149.5 tok/s` multimodal decode (`6.11×–10.39×` over `14.4–16.6 tok/s` `--no-draft`**, `6/6` short greedy replies bit-exact vs `--no-draft`), with image-digest-isolated `PrefixSlot` caching (**`112.7–115.2 ms` Turn-2 HTTP TTFT @ `224×224`, `153.0 ms` @ `448×448` SSE `message_start`, `257.7 ms` @ `784×560`**, `~80–89 ms` warm 30B LLM prefill after ViT digest check, `0` false collisions across distinct same-resolution images) across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (including calibrated `box` localization at `IoU > 0.82`).

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: RecursiveSI Flint v1.1 `NVFP4` + `DFlash-2`)

Measured on `1× NVIDIA GB10` (`sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills) on `ggml-org/Flint-v1.1-GGUF:Flint-v1.1-NVFP4.gguf` + `incoai/Flint-DFlash2-GGUF:Flint-DFlash2-Q8_0.gguf` with zero env flags. Full recipe & tuning details: [`recipes/flint-v1.1/flint-v1.1-dgx-spark.md`](../recipes/flint-v1.1/flint-v1.1-dgx-spark.md).

- Pre-repacked `NVFP4` dense linears (`enable_nvfp4_rep_sm120` + dual `d_splitk` / `d_splitk_aux` scratch), `BM = 128` grouped MoE `NVFP4` prefill with one-shot `x_nvfp4` / in-place `mid_q8 -> nvfp4` pre-quantization (`486 → 305 ms` at `pp4096`), `W4A4` FFN prefill (`m >= 128`, keeping `MXFP8`/`W4A16` on attention for `16/16` prefix-cache parity), and default lossless `FP16` KV on `>= 80 GiB` GPUs up to `128K` context:
  - **`pp512`: `2,964 tok/s`** (`172.7 ms`, `+14%`), **`pp4096`: `5,817 tok/s`** (`704.2 ms`, **`+67%`** vs `3,475 tok/s`), **`32K` prefill: `3,211–3,319 tok/s`** (`9.87–10.21 s`, **`+35%`**), **`tg128 @ 512` plain: `118.0 tok/s`**, **`tg128` DFlash-2 JSON: `177.5 tok/s`** (`128/128 × 3` exact greedy parity), **`32K` NIAH: PASS** (`3,267 tok/s` pf, `85.6 tok/s` dec, `25.9 GiB`), **`2K` `--prefix-test`: `402.2 → 44.1 ms` (`--no-draft`, `9.3×`) / `442.7 → 49.2 ms` (DFlash, `9.0×`, `16/16` parity)** via device-to-device `DFlashKvSnapshot`.

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: Mistral 5 Nano `NemoChonk-Nano-95B-A7B-Preview`)

Measured on `1× NVIDIA GB10` (`sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills) on native consolidated `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`51.93 GiB` MXFP4+MXFP8, `TP=1`, zero env flags). Full recipe: [`recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-dgx-spark.md`](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-dgx-spark.md).

- `BM = 64` grouped MXFP4 MoE prefill (`nc_moe_mxfp4_grouped_tc_m64`, bit-exact vs `16×64`, `4×` fewer expert weight reads), consistent `nc_gdp_h3_recur_s32` (`-38%` GDP prefill), hardware `cvt.rn.f16x2.e2m1x2` in `nc_moe_mxfp4_decode`, `Context::memory_for_slots()` UMA sizing (`59.5 / 121.7 GiB` @ 32K), and `nc_dsa_topk_gather` histogram-barrier race fix:
  - **`pp4096`: `1,853.2 tok/s`** (`--chunk 2048`, `+31%` vs `1,413.6`) / **`1,956.6 tok/s`** (`--chunk 4096`, `+38%`) / **`2,037.0 tok/s`** (`--no-draft`), **`tg128`: `38.2 tok/s` plain / `48.8 tok/s` MTP-d3** (`+27.7%` MTP), **`32K` NIAH: PASS** (`1,921.1 tok/s` pf, `17.06 s`, `59.5 GiB` UMA).
  - **Multi-turn agentic sweep (`16K–128K`, `60.2 / 121.7 GiB` UMA):** Cold prefill `1,906 / 1,911 / 1,758 / 1,590 tok/s` (`8.6 / 17.2 / 37.3 / 82.4 s`); hot append T2 (`81` tok delta) stays flat at **`208 / 214 / 217 / 227 ms`** (`41×–364×` faster than cold) with **`43.3–46.7 tok/s`** MTP decode; hot branch T3 (`243` tok delta) **`326 / 330 / 386 / 418 ms`** (`26×–197×` faster).

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: NVIDIA Nemotron-3.5-Lightning-30B-A3B `NVFP4` + `MTP`)

Measured on `1× NVIDIA GB10` (`sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills) on `ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF` (`NVFP4` + `mtp-Q8_0`, `TP=1`, zero env flags). Full recipe: [`recipes/nemotron-3.5/nemotron-3.5-dgx-spark.md`](../recipes/nemotron-3.5/nemotron-3.5-dgx-spark.md).

- `BM = 128` ungated `ReLU²` NVFP4 MoE prefill (`nh_moe_up_relu2_nvfp4_sm120` + `qsc_quant_mid_q8_to_nvfp4_sm120` extended to `inter <= 4096` + `qsc_moe_w2_nvfp4_sm120`), GQA-shared vectorized Split-K NoPE decode attention (`nh_attn_nope_decode_gqa_part_d128`, `NH_SPLIT_K = 24`), pre-repacked dense `NVFP4` linears + `d_splitk`, and `Context::memory_for_slots()` UMA accounting:
  - **`pp512`: `2,837.1 tok/s`** (`180.5 ms`, `+46%` vs `1,948.5`), **`pp4096`: `4,738.0 tok/s`** (`864.5 ms`, **`2.40×`** vs `1,975.9`), **`pp32768`: `4,493.3 tok/s`** (`7.29 s`, `18.9 GiB` UMA), **`tg128 @ 4K`: `58.45 tok/s` plain** (`+8%`), **`tg32 @ 32K`: `51.69 tok/s` plain** (**`+58%`** vs `32.65`), **`tg128` MTP-Q8_0 + Burst: `86.7–107.6 tok/s`** (`128/128 × 3` exact greedy parity; `148.8 tok/s` echo).

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: Thinking Machines Inkling-2-Mini + DSpark)

Measured on `1× NVIDIA GB10` (`sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills across all 5 `inkling2_*.cu` cubins) on native `thinkingmachines/Inkling-2-Mini` (`NVFP4` + `MXFP8` + `BF16` + `mtp.safetensors`, `TP=1`, `--ctx 32768`, `23.5 GiB` UMA, zero env flags). Full recipe: [`recipes/inkling-2-mini/inkling-2-mini-dgx-spark.md`](../recipes/inkling-2-mini/inkling-2-mini-dgx-spark.md).

- **`pp512`: `2,347 tok/s`** (`218 ms`), **`pp4096`: `2,457–2,491 tok/s`** (`1.64–1.67 s`), **`tg128`: `51.1 tok/s` plain / `120.2–120.8 tok/s` lossless DSpark (`2.36×`, `5.48 tok/rnd`, `5/5` `--verify-parity` exact) / `126.9 tok/s` `--spec-margin 0.7`**, **`32K` NIAH: PASS** (`1,382 tok/s` pf, **`67.8 tok/s`** DSpark / `43.3 tok/s` plain @ 32K).

---

## Benchmarks (NVIDIA DGX Spark — `GB10`, 128 GB LPDDR5x, `sm_121a` CUDA: Audio, TTS, Translation & Neutrino-2)

Measured solo on `1× NVIDIA GB10` (`sm_121a`, `48 SMs`, `121.69 GiB` unified LPDDR5x, `233.5 GB/s` read roof, driver `580.196.07`, CUDA `13.0`, `0` `ptxas` stack spills across `tts_ops.cu`, `caramel_ops.cu`, `asr_ops.cu`, and `neutrino_ops.cu`, warm caches):

| Model / Task (`GB10`, `sm_121a`) | Mode / Quant | Measured Performance | Parity / Notes |
|---|---|---|---|
| **Qwen3-TTS-12Hz-0.6B-CustomVoice** (`perf_tts`, `8.72 s` clip, 3-run median) | `q8_0` / `f16` | **TTFA `54.0 ms` / RTF `0.138` (`7.23×` RT, `90.4 fps`)** · `f16`: `73.6 ms` / `0.213` (`4.69×` RT) | Exact Cohere Nano ASR round-trip; CUDA Graphs (`75%` `q8_0` GEMV) |
| **Caramel-2 1.1B** (48 kHz flow-matching TTS, `7.20 s` clip, `LUNATIC_CARAMEL_NO_FFMPEG=1`) | `BF16` (`steps=7 / 16`, `best_of=1`; `steps=16, best_of=4`) | **`1,279.5 ms` (`5.63×` RT)** / **`2,468.9 ms` (`2.92×` RT)** · `best_of=4`: **`3,798.7 ms` (`1.90×` RT)** | Exact Cohere Nano ASR round-trip; vocoder `24.5 ms` (`294×` RT) |
| **Nemotron 3.5 ASR Streaming 0.6B** (`8.72 s` 16 kHz clip) | `q4_1` / `q8_0` | **`19.54 ms` (`446.2×` RT)** / **`19.94 ms` (`437.4×` RT)** | Word-for-word match (`mel 0.8 ms`, `enc 11.2 ms`, `dec 7.6 ms`) |
| **Cohere Transcribe 2.0 Nano** (`perf_cohere_asr`, `8.72 s` clip, 3-run median) | `q4_1` / `q8_0` | **`21.66 ms` (`402.6×` RT, `2,647 tok/s` dec)** / **`28.48 ms` (`306.2×` RT)** | Word-for-word match (`mel 1.3 ms`, `enc 7.8 ms`, `dec 12.5 ms`) |
| **Whisper Large v3 Turbo** (`8.72 s` clip, 30 s window) | `q4_1` / `q8_0` | **`83.20 ms` (`104.8×` RT)** / **`95.03 ms` (`91.8×` RT)** | Word-for-word match (`enc 57.8 ms`, `dec 21.7 ms`) |
| **Hy-MT3-1.8B** (`perf_hy`, `--ctx 8192`, `FP16` KV) | `Q4_K_M` / `Q8_0` | **`pp512`: `10,075` / `12,771 tok/s`** · **`tg128`: `155.3` (`209 GB/s`) / `121.9 tok/s` (`232 GB/s`)** · `BurstEdit`: **`351.1 tok/s`** | `cos = 0.99974` / `0.99972`, `1K` prefix-cache `9.1×` / `6.3×` TTFT (`2.7` / `3.3 GiB`) |
| **Fermion Neutrino-2** (`perf_neutrino`, `--ctx 4096 --tp 1`, 96-step warm) | `FV51` (`4.6 GiB`, plain) | **`84.5 tok/s` (`11.8 ms/tok`)**, load `1.74 s`, `5.23 GiB` UMA | Fused cyclic 4–8 bit expert decode inside CUDA Graph |

---

## Benchmarks (NVIDIA GeForce RTX 5090 — 32 GB GDDR7, `sm_120a` CUDA: Meta Muse Glimmer 1.5 30B `NVFP4` + `DFlash-2`)

Measured on `1× NVIDIA GeForce RTX 5090` (`32,607 MiB` GDDR7 @ `1,792 GB/s`, CC `12.0` / `sm_120a`, `170` SMs, `600 W` Vast.ai power limit, driver `595.91.07`, `CUDA 13.1`) serving `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`). [Recipe](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md) · [Measurements and earlier 550 W baseline](./superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md) · [550 W record](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090-2026-12-20.json).

| Workload / Metric (`RTX 5090`, `600 W`, default 16-node tree) | `lunatic-local` CUDA | Notes |
|---|---:|---|
| **`compare_glimmer.py` — `code` (`512` tok, 5-trial median)** | **`498.8 tok/s`** (`1.027 s`, best **`523`**) | `24/24` short quality replies matched plain greedy, not a guarantee on longer tasks |
| **`compare_glimmer.py` — `prose` (`512` tok, 5-trial median)** | **`259.7 tok/s`** (`1.971 s`, best **`265`**) | `+32%` vs linear verification |
| **`compare_glimmer.py` — `copy` (`512` tok, 5-trial median)** | **`726.6 tok/s`** (`0.705 s`, best **`840`**) | Suffix `BurstEdit` + DFlash-2 |
| **Standard LRU decode (`perf_glimmer`, DFlash-2 tree)** | **`435.3 tok/s`** `n=256` (`6.07 tok/rnd`) · **`521.7 tok/s`** `n=512` (`7.41 tok/rnd`) | Tree verification on FP16 KV; `LUNATIC_GLIMMER_TREE=0` linear `382 tok/s` |
| **RAW `perf_glimmer` prefill (`ctx 135168`, `chunk 4096`)** | **`11,091`** (`512`) · **`13,152`** (`2K`) · **`12,542`** (`8K`) · **`10,643`** (`32K`) · **`6,739 tok/s`** (`128K`, `19.45 s`) | FP16 Global KV; plain `M=1` decode `86.43` at `512` → `66.73 tok/s` at `128K` |
| **Cold HTTP TTFT & Decode (`serve --ctx 131072`, `max_tokens 128`)** | **`80.4 ms`** `512` · **`193.0 ms`** `2K` · **`678.3 ms`** `8K` · **`2,988 ms`** `32K` (`10,465 tok/s`) · **`18.23 s`** `128K` (`6,842 tok/s`) | `287–347 tok/s` decode |
| **Warm `32K` Multi-Turn Prefix-Cache (`31,283` cached)** | **`41.4 ms` TTFT** · **`480 tok/s` decode** | 4 SWA `PrefixSlot`s |
| **Full `1M` (`1,048,576`) Active Context** | **`27.94 GiB` VRAM** (auto `Q8_0` Global KV) · `512K` FP16 **`27.54 GiB`** | Capacity check on the earlier 550 W card; Q8 disables tree verification |

### RTX 5090: separate 32-node experiment

The [research patch](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md#5-32-node-experiment) is not enabled in normal builds. Direct decode is the median of three fresh processes generating 512 tokens on the LRU prompt. HTTP is the median of five requests per task, including prompt processing. [Trial data](../recipes/muse-glimmer-1.5/rtx5090-tree32/results.json) · [Method and checks](./superpowers/specs/2026-12-20-glimmer-rtx5090-benchmarks.md#7-32-node-experiment).

| Mode (draft predictor scale) | LRU decode (tok/s) | HTTP code / prose / copy (tok/s) | HTTP matches vs plain |
|---|---:|---:|---:|
| Fast (1.00) | 701.17 | 624.4 / 299.4 / 912.2 | 0/15 |
| Fast (1.02, tuned on LRU) | **713.43** | 614.5 / 296.6 / 912.9 | 0/15 |
| Ordered (1.00) | **582.64** | 598.1 / 284.3 / 754.2 | 15/15 |

Only ordered mode reproduced the tested plain answers. The **762.32 tok/s** run generated 1,024 tokens; the 750 tok/s goal at 512 was not met.

---

## Benchmarks (NVIDIA GeForce RTX 5090 — 32 GB GDDR7, `sm_120a` CUDA)

Measured on NVIDIA GeForce RTX 5090 (32 GB GDDR7 @ 1,792 GB/s, CC `12.0` / `sm_120a`, 575W power limit,
CUDA `13.1`, `ctx = 32,768`) loading Thinking Machines' untouched native checkpoint
(`thinkingmachines/Inkling-2-Mini`: L0–19 `NVFP4` experts + L20–23 `MXFP8` experts + `BF16` dense +
native `mtp.safetensors` DSpark) against `siphon-engine 0.1.0` (`736589d`), `Saylek / Basalt`
(`Qwen4-35B-A3B` + `DFlash 2`), and clean upstream `llama.cpp` `a1973da` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`).

### 1. Single-Stream Offline & `/v1/chat/completions` Streaming (`ctx = 32,768`)

| Engine / Mode | `17.5K` Prefill (cold / warm) | `tg128` (`perf_inkling`) | `/v1/chat/completions` Lossless (`temp=0`) | `/v1/chat/completions` (`--spec-margin 0.7`) | PPL (`README.md` post-1024) | Serve VRAM (`ctx=32K`) |
|---|---:|---:|---:|---:|---:|---:|
| **`lunatic-local` CUDA (`w<=16` DSpark + `SuffixHashTable` + `PrefixCache`)** | **16,411** / **92,868–220,034 t/s** | **571.9–597.2 t/s** *(1.67 ms/tok)* | **252.4–798.4 t/s** *(effort=high: **285.9–379.7**)* | **341.0–890.6 t/s** *(sustained **1,001.2 t/s**)* | **3.5832** | **18.93 GiB** *(19,380 MiB)* |
| **`lunatic-local` CUDA plain (`m=1`, `--no-draft`)** | **16,411** / **92,868–220,034 t/s** | **222.3–226.6 t/s** *(4.41 ms/tok)* | 222.3 t/s | — | **3.5832** | **17.77 GiB** |
| `siphon-engine 0.1.0` (`736589d`, native CUDA `sm_120a`) | 15,820 t/s *(no prefix cache)* | ~490 t/s | 238–462 t/s | — | ~3.60 | 18.95 GiB *(19,400 MiB)* |
| `llama.cpp` `a1973da` CUDA + DSpark (`llama-server`, `n_max=3`) | 6,070.3 t/s *(pp4096)* | 173.68 t/s | 213.24 t/s *(code)* | — | 3.5431 ± 0.2009 | 19.54 GiB |
| `llama.cpp` `a1973da` CUDA plain (`llama-bench -ngl 99 -fa 1`) | 6,070.3 t/s *(pp4096)* | 128.82 t/s | 129.21 t/s | — | 3.5431 ± 0.2009 | ~19.0 GiB |

#### Per-Prompt `/v1/chat/completions` Single-User Breakdown (`ctx = 32,768`, `TCP_NODELAY` SSE)

| Workload | Lossless Default (`--spec-margin 0.0`) | Opt-In Margin (`--spec-margin 0.7..0.8`) | Notes |
|---|---:|---:|---|
| **Code Edit / Refactoring (`768` tok, `effort=0`)** | **798.4 tok/s** *(8.92 tok/rnd)* | **890.6 tok/s** *(9.73 tok/rnd)* | `w <= 16` MTP + O(1) `SuffixHashTable` continuation |
| **Rust LRU Cache + Unit Tests (`1,024` tok, `effort=0`)** | **568.5 tok/s** *(5.33 tok/rnd)* | **700.7 tok/s** *(**1,001.2 tok/s** across tok `512..1024`, `12.80 tok/rnd`)* | Crosses `1,000+ tok/s` single-user sustained in structured test blocks |
| **Python LRU Cache (`512` tok, `effort=0`)** | **494.7–498.9 tok/s** | **539.0–557.5 tok/s** | ASCII/code-weighted `32K` MTP shortlist (`68.9–73.6%` accept) |
| **Structured Fact List (`512` tok, `effort=0`)** | **301.3 tok/s** | **649.6–735.1 tok/s** | Zero-VRAM 1-row FP8 unembed dot check (`~0.15 us`) |
| **Technical Explainer (`512` tok, `effort=0`)** | **284.0 tok/s** | **364.7–384.4 tok/s** | `5/5` bit-exact greedy parity when `--spec-margin 0.0` |
| **Creative Short Story (`512` tok, `effort=0`)** | **252.4 tok/s** | **341.0–375.2 tok/s** | Open-ended high-entropy narrative |
| **Code (`512` tok, `effort=high`)** | **379.7 tok/s** | **502.2–511.7 tok/s** | Full `<\|content_thinking\|>` chain-of-thought reasoning |
| **Fact List (`512` tok, `effort=high`)** | **285.9 tok/s** | **350.2–370.3 tok/s** | Full `<\|content_thinking\|>` chain-of-thought reasoning |

### 2. High-Concurrency Continuous Batching (`--slots 64 --ctx 4096`, `64 × 256 = 16,384` Tokens/Burst)

Measured with 64 simultaneous async streaming `/v1/chat/completions` clients against a single RTX 5090
(`28,670 MiB / 32,607 MiB` VRAM = `3.9 GiB` free headroom, `~326 W` board power), matching Saylek's exact
64-request × 256-token methodology (`temperature = 1.0, top_p = 0.95`, `reasoning_effort = "none"`):

| Workload (`64` concurrent × `256` tok) | **`lunatic-local` (`temp=1.0, top_p=0.95`)** | **`lunatic-local` (`temp=0.0` greedy)** | Saylek (`Basalt` + `Qwen4-35B-A3B` + `DFlash 2`, `temp=1.0, top_p=0.95`) | vs Saylek (`temp=1.0`) |
|---|---:|---:|---:|---:|
| **Code: Python LRU cache + tests** | **1,834.6 tok/s** *(1,826.7 e2e, **76 ms** TTFT p50)* | **2,490.1 tok/s** *(16,384 tok in 6.63s)* | 1,323 tok/s | **+38.7%** *(+512 tok/s)* |
| **JSON: 25 customer records** | **1,692.1 tok/s** *(1,684.7 e2e, **135 ms** TTFT p50)* | **2,472.8 tok/s** *(16,384 tok in 6.66s)* | 1,251 tok/s | **+35.3%** *(+441 tok/s)* |
| **Prose: 400-word reflective essay** | **1,808.0 tok/s** *(1,799.2 e2e, **92 ms** TTFT p50)* | **2,486.5 tok/s** *(16,384 tok in 6.64s)* | 1,181 tok/s | **+53.1%** *(+627 tok/s)* |
| **64 *Distinct* Coding Prompts (no shared prefix)** | **1,592.2 tok/s** *(1,572.7 e2e, **180 ms** TTFT p50)* | — | — | Ragged Tensor-Core prefill |

#### Concurrency Scaling on the Same `--slots 64` Server (`Distinct Prompts`, `temp=1.0, top_p=0.95`)

| Concurrency | Aggregate Decode | End-to-End Wall | Per-User Speed | Median TTFT (`p50`) |
|---:|---:|---:|---:|---:|
| **`c = 1`** *(greedy DSpark fast path)* | **470.8 tok/s** *(512 tok)* | **452.0 tok/s** | **470.8 tok/s** | **47 ms** |
| **`c = 4`** *(distinct, `temp=1.0`)* | **330.2 tok/s** | 325.8 tok/s | **82.6 tok/s** | **103 ms** |
| **`c = 8`** *(distinct, `temp=1.0`)* | **519.1 tok/s** | 513.8 tok/s | **64.9 tok/s** | **112 ms** |
| **`c = 16`** *(distinct, `temp=1.0`)* | **794.9 tok/s** | 785.0 tok/s | **49.7 tok/s** | **86 ms** |
| **`c = 32`** *(distinct, `temp=1.0`)* | **1,046.7 tok/s** | 1,032.4 tok/s | **32.7 tok/s** | **141 ms** |
| **`c = 64`** *(64 distinct prompts, `temp=1.0`)* | **1,592.2 tok/s** | 1,572.7 tok/s | **24.9 tok/s** | **180 ms** |

Key RTX 5090 `sm_120a` architectural highlights:
- **`3.44×` faster `tg128` (`597.2` vs `173.7 tok/s`), up to `798.4 tok/s` lossless (`890.6–1,001.2 tok/s` with `--spec-margin 0.7`) single-user streaming, and `19,380 MiB` Serve VRAM** via pre-captured `w ∈ {1..8, 10, 12, 16}` 1-sync `verify(w) -> commit -> draft` CUDA Graphs (`w = 16` verifies 2× tokens in `10.16 ms` vs `8.29 ms` at `w = 8`), O(1) 2-way associative `SuffixHashTable`, dedicated 9-warp `ink2_attn_res_dual_2304` (`REG:96, STACK:0`) with register-fused `ShortConv`, cluster-free parallel-token FP8 loop controllers (`8.9 us`), post-MoE side-stream L2 prefetch (`ink2_l2_prefetch_paced`), factored `[768, 5120]` MTP Markov RNN (`0.40 ms` draft), and ASCII/code-weighted `32K` shortlist.
- **`1,692–1,835 tok/s` (`temp=1.0`) and `2,473–2,490 tok/s` (`temp=0.0`) at `c = 64` concurrent requests in `28.0 GiB` VRAM** via uniform FP8 E4M3 ring SWA (`cache_mode = 3`, `-50%` per-slot SWA memory), `ink2_mslot_bind_step` CUDA-graphed slot pointer binding, 512-pair `SM120` Tensor-Core MoE (`ink2_moe_prep_fused` + `NVFP4`/`MXFP8` `m8`), `DtoD` duplicate-prefix slot cloning, and on-GPU 256-candidate bitonic nucleus sampling (`ink2_sample_rows_f32`, `STACK:0`).
- **Zero `cuBLAS` / zero CUDA Toolkit runtime dependency (`glibc <= 2.35`)**: 100% self-contained embedded `sm_120a` cubins talking directly to `dlopen("libcuda.so.1")`.

### 3. 512K Long-Context (`FP8 E4M3` Global KV, `--ctx 524288`) on Single 32 GB RTX 5090

By default (`--kv-bf16` to opt out; `--ctx > 196608` also auto-clamps default `chunk` to `1024`), `lunatic-local` stores the 8 global LLM visits' clipped K (`16× K`) and RMS-normed V (`32× V`) in hardware `FP8 E4M3` (`20 KiB/tok` total incl. MTP, zero saturation) and switches global prefill attention past 16,384 keys to double-buffered 64-key `QMMA.SF.16832` FP8 Tensor Cores:

| Context Depth | Engine / Mode | NIAH (`739184` @ 25% depth) | Tail Prefill (t/s) | Decode + DSpark (t/s) | Plain Decode (t/s) | VRAM (`cuMemGetInfo`) |
|---:|---|:---:|---:|---:|---:|---:|
| **128K** (`131,072` tok) | **`lunatic-local` CUDA (`--ctx 135168`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **9,360.5** *(**10,483.0** avg, 12.50s)* | **211.81** *(47.8% acc)* | **84.87** | **19.71 GiB** |
| **128K** (`128,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 1,315.5 | — | 93.56 | ~23.5 GiB |
| **512K** (`520,000` tok) | **`lunatic-local` CUDA (`--ctx 524288`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **4,048.3** *(**6,070.2** avg, 85.67s)* | **115.30** *(50.5% acc)* | **41.83** | **26.57 GiB** |
| **512K** (`520,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 323.3 | *OOM (`+2.58 GiB`)* | 52.70 | ~30.5 GiB *(plain)* |

At **520,000 tokens** on a single 32 GB RTX 5090, `llama.cpp` + DSpark runs out of VRAM while `lunatic-local` fits the full model + DSpark in **`26.57 GiB`** (`> 5.3 GiB` free headroom!), prefills **`12.5×` faster** (`4,048.3` tail / `6,070.2` avg vs `323.3 tok/s` via `12`-warp `3:1` GQA `KT=64` `QMMA.SF.16832` FP8 FlashAttention), and decodes **`2.19×` faster** (`115.30` vs `52.70 tok/s`).

### CUDA CLI & Environment Tuning Knobs

| Flag / Variable | Default | Description |
|---|---|---|
| `--slots N` / `LUNATIC_SLOTS` | `1` | Allocate `N` (`1..64`) concurrent KV + `ShortConv` sequence slots (auto-caps per-slot context to fit VRAM; preserves `c = 1` greedy DSpark fast path). |
| `--spec-margin F` / `INK_SPEC_MARGIN` | `0.0` *(100% lossless)* | Accept draft tokens within `F` logits (`e.g. 0.7`) of greedy `max_logit` via 1-row FP8 unembed dot check (`700–1,001 tok/s` single-user). |
| `INK_NO_PREFIX_CACHE` | `0` | Set `1` to disable pinned-host zero-VRAM chunk-boundary `PrefixCache`. |
| `INK_NO_W16` | `0` | Set `1` to cap speculative verification graphs at `w <= 8` instead of super-wide `w <= 16` + `SuffixHashTable`. |
| `INK_ASCII_SL_BONUS` | `1.10` | Score multiplier for printable ASCII/code byte-BPE tokens when building the `32K` `MtpShortlist` from `tokenizer.json`. |
| `--tp 1\|2` / `LUNATIC_TP` | `1` | Shard inference across `1` or `2` CUDA GPUs via zero-NCCL PCIe posted-write CUDA Graphs (`PeerBarPush` / `HostMappedPush`). |
| `--devices d0[,d1]` / `LUNATIC_DEVICES` | *auto co-quadrant* | Explicit CUDA device ordinals (defaults to auto-detecting a co-root-complex PCIe GPU pair when `--tp 2`). |
| `LUNATIC_NEMO_TP_REPLICATE_SHARED` | `0` | Mistral 5 Nano TP=2/4: `1` replicates the shared experts on every rank (`+3%` prefill, `-7%` decode, `+0.5 GiB`/rank) instead of sharding them and fusing their AllReduce with the routed latent. |
| `LUNATIC_NO_DSA_SHARD` | `0` | Mistral 5 Nano TP (Ampere): `1` keeps the replicated full-range DSA indexer + 64-SM histogram top-K instead of the sequence-sharded indexer with cross-rank top-K merge. |
| `LUNATIC_NEMO_TP_PUSH` | `0` | `1` forces exact BF16 posted-write AllReduce for every Mistral 5 Nano TP collective (large prefill AllReduce ~`40%` slower than the default Copy-Engine DMA path; decode/verify payloads always use exact push). |
| `LUNATIC_NO_NCGEMV` | `0` | `1` disables the NemoChonk MXFP8 warp GEMV for high split-K projections (reverts to the 128-row HMMA tile kernel). |
| `LUNATIC_NO_AMP_INDEXER` | `0` | `1` disables the Ampere 4-head DSA indexer kernel for Mistral 5 Nano decode (falls back to the generic per-key kernel). |
| `--ple <path>` / `LUNATIC_PLE_PATH` | *sibling shard-2* | Explicit Qwen4 PLE/Engram GGUF shard path (e.g. standalone `engram/*.gguf_file` for `Swift-Qwen4-35B-A3B` GGUFs); `--ple-gpu`/`--ple-cpu` still override auto VRAM placement (which checks actual PLE byte size per card at both `TP=1` and `TP=2`). |

## Benchmarks (NVIDIA GeForce RTX 5060 Ti 16GB — 1× 16 GB `TP=1` & 2× 32 GB PCIe `TP=2`, `sm_120a` CUDA)

Measured on `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 @ `448 GB/s` each, `sm_120a`, `36 SMs`, `32 MiB L2`; first pass cross-socket `SYS` PCIe x8 `HostMappedPush`, driver `580.126.09` / CUDA `13.0.48`; Glimmer/Nemotron/Qwen4 pass driver `615.71.09` / CUDA `13.2`; full-catalog compact-Blackwell sweep single-socket Ryzen 5 9600X `PHB` PCIe Gen5 x8 `27.4 GB/s`, `180 W`, driver `590.48.01` / CUDA `13.1`) vs clean upstream `llama.cpp` `5e2a182` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`). Full architecture notes & per-quant breakdowns in [`docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md`](./superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md), [`docs/superpowers/specs/2026-12-21-rtx5060ti-glimmer-nemotron-benchmarks.md`](./superpowers/specs/2026-12-21-rtx5060ti-glimmer-nemotron-benchmarks.md), [`docs/superpowers/specs/2026-12-21-qwen4-tp2-opt-design.md`](./superpowers/specs/2026-12-21-qwen4-tp2-opt-design.md), and [`docs/superpowers/specs/2026-12-30-rtx5060ti-allmodels-sweep.md`](./superpowers/specs/2026-12-30-rtx5060ti-allmodels-sweep.md), plus step-by-step recipes ([Qwen4](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md), [Flint v1.1](../recipes/flint-v1.1/flint-v1.1-rtx5060ti.md), [Inkling-2-Mini](../recipes/inkling-2-mini/inkling-2-mini-rtx5060ti.md), [Qwen3.5/3.6/3.8](../recipes/qwen35-27b/qwen35-27b-rtx5060ti.md), [Muse Glimmer 1.5](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5060ti.md), [Nemotron 3/3.5](../recipes/nemotron-3.5/nemotron-3.5-rtx5060ti.md)):

| Model Family | GPUs | Quant / Checkpoint | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain | `tg` Spec / Multi-Slot | `llama.cpp` `tg` | Speedup | Long-Ctx NIAH | VRAM / Card |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Qwen4-35B-A3B** (`56.4B`) | `1×` | `UD-IQ2_M` (2-shard) | **2,979.8** | **3,390.3** *(2,893 Gen4)* | **123.6 t/s** | **201.7 t/s** *(MTP)* | 80.0 t/s | **2.52×** | **60K PASS** (`325×` T2) · **250K PASS** (`--host-kv`) | 14.3–15.1 GiB |
| **Qwen4-35B-A3B** (`56.4B`) | `1×` | **`UD-IQ4_XS` NVMe MoE Stream** (`--moe-stream on`) | — | — | **101.9 E2E** *(warm, `81 ms` TTFT)* | — | *(OOM)* | **Fits 1× 16 GB!** | — | 12.2 GiB pool |
| **Qwen4-35B-A3B** (`56.4B`) | `2×` | **`UD-IQ3_XXS` + `DFlash-2`** (`VramSharded` PLE) | **3,461** | **4,062** | **182.2–183.6** | **400.0** *(math)* / **427.0** *(code)* / **488.3** *(JSON)* · `234.3` *(MTP)* | 82.4 t/s | **4.85×–5.93×** | — | 14.7 GiB *(9.3 MTP)* |
| **Qwen4-35B-A3B** (`56.4B`) | `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`HostPread` PLE) | **3,073** | **5,111.3** *(3,793 Gen4)* | **153.6–157.4** | **322.7** *(math)* / **434.2** *(code)* / **457.6** *(JSON)* · `219.0` *(MTP)* | 86.9 t/s | **3.71×–5.27×** | **125K PASS** (`694×` T2) | 10.8 GiB *(11.4 @ 128K)* |
| **Qwen4-35B-A3B** (`56.4B`) | `2×` | **HF `NVFP4` + `DFlash2`** | **4,012.9** | **4,777.8** | **149.6** | **283.0–303** *(code)* / **364–478** *(JSON)* / **306.0** *(HTTP Burst+Cache)* | *N/A* | **Up to 478 t/s** | **124K PASS** | 11.0 / 10.4 GiB *(11.9 @ 128K)* |
| **Flint v1.1** (`39.8B`) | `1×` | `UD-IQ2_XXS` + **`Flint-DFlash2`** / `UD-Q2_K_XL` | **3,654** / **3,599** | **3,688** / **3,666** | **198.5** / **170.5** | **256.6** *(code)* / **325.2** *(JSON)* · `128/128×3` exact | 126.9 / 119.6 | **2.56×** *(JSON)* | — | 12.1 / 13.0 GiB |
| **Flint v1.1** (`39.8B`) | `2×` | **`NVFP4` + `Flint-DFlash2`** *(W4A4 pf + fused TP AR)* | **4,741.3** | **6,170.0** *(**5,985** `pp4096`)* | **235.5 t/s** | **306.6** *(tg128 JSON)* / **368.2** *(tg256 JSON)* · `128/128×3` exact | 117.2 t/s | **3.14×** *(JSON)* | **32K NIAH PASS** (`3,838 t/s` pf) · **118K PASS** | 11.6 GiB *(12.3 @ 128K)* |
| **Inkling-2-Mini** (`26.1B`) | `1×` | GGUF `UD-IQ3_XXS` + `dspark` | **2,210.9** | **2,440.1** | **73.6 t/s** | **128.9 t/s** *(DSpark `76.3%` acc)* | 66.9 t/s | **1.93×** | — | 12.6 GiB *(32K)* |
| **Inkling-2-Mini** (`26.1B`) | `2×` | **HF + `mtp`** / GGUF `UD-IQ4_XS` + `dspark` | **4,006.2** / **2,770** | **4,501.5** / **4,473.0** | **111.3** / **111.0** | **317.4** *(HF)* / **306.1** *(IQ4_XS)* | 34.8 *(OOM spill)* | **9.12×** / **8.80×** | **124K PASS** (`126.1 t/s` @ 121K) | 9.9 / 9.1 GiB |
| **Qwen3.5-4B** (`4B` dense) | `1×` | `Q8_0` + external `MTP` | — | **5,203.9** *(`pp4096`)* | **88.7–110.8** | **151.0–155.5** *(MTP `64/64×3` exact)* | — | **1.64×** *(MTP)* | — | 5.8 GiB *(16K)* |
| **Qwen3.5-9B** (`9B` dense) | `1×` | **`NVFP4` (inline MTP)** / `Q8_0` *(W4A4 FFN + MXFP8 + W4A16 SK)* | **3,478** *(Q8)* | **5,397.6** *(`NVFP4` `pp4096`)* | **73.5–90.9** *(47.5 Q8)* | **115.1–122.4** *(MTP `64/64×3`)* · **628.7 agg** *(`--slots 16`)* | 47.1 *(Q8_0)* | **2.60×** *(MTP)* | **32K NIAH PASS** (`89.6 t/s` @ 31K) | 5.6 GiB *(8.7 Q8)* |
| **Qwen3.5-27B** (`26.9B`) | `1×` | `UD-IQ2_XXS` / `UD-IQ3_XXS` / `Q3_K_S` | **1,038** / 948 / 772 | **1,009** / 925 / 756 | **41.0** / **33.8** / **33.1** | — | 34.6–30.6 | **+8.2%..+18.5%** | — | 9.3–12.8 GiB |
| **Qwen3.5-27B** (`26.9B`) | `2×` | `IQ4_XS` / `Q4_K_M` / `Q6_K` | **1,439** / **1,301** / **1,057** | 1,534 / 1,382 / 1,122 | **49.0** / **44.3** / **34.6** | — | 26.8 / 24.2 / 18.6 | **1.83×–1.86×** | **114K PASS** (`IQ4_XS`) | 8.3 / 9.1 / 11.6 GiB |
| **Qwen3.8-27B** (`27B` dense) | `2×` | **`NVFP4` + `MTP` / `DFlash-2`** *(W4A4 FFN + MXFP8 + W4A16 SK)* | — | **2,288.9** *(`pp4096`)* | **38.8** | **64.6** *(MTP `64/64×3`)* · **180.9** *(math)* / **112.8** *(code)* / **193.5** *(JSON)* | 24.2 *(Q4_K_M)* | **Up to 8.0×** | **32K NIAH PASS** (`53.4 t/s` @ 31K) | 10.8 GiB *(13.6 DFlash)* |
| **Qwen3.6-35B-A3B** (`35B` MoE) | `1×` | `UD-IQ2_M` + inline `MTP` | — | **3,188.0** *(`pp4096`)* | **152.7–180.8** | **215.1–228.5** *(MTP `64/64×3` exact)* | — | **1.43×** *(MTP)* | — | 11.7 GiB *(16K)* |
| **Qwen3.6-35B-A3B** (`35B` MoE) | `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | — | **5,788.9** *(`pp4096`)* | **189.4–197.3** | **253.8–271.2** *(MTP `64/64×3`)* · **362.9** *(code)* / **438.2** *(JSON)* | — | **2.22×** *(DFlash)* | **32K NIAH PASS** (`201.0 t/s` @ 31K) | 9.0 GiB *(10.2 DFlash)* |
| **Muse Glimmer 1.5 30B** | `1×` | `UD-IQ2_XS` (+ Q4_K_M DFlash-2 · lazy W8A8 Vision) | **1,068.3** | — | **33.2** | **71.5** *(DFlash-2)* · `521 ms` warm `448×448` ViT E2E | — | — | — | 11.5 / 13.8 GiB *(+1.92 GiB lazy ViT)* |
| **Muse Glimmer 1.5 30B** | `1×` | `UD-Q3_K_XL` | **1,156.4** | — | **28.0** | — | — | — | — | 13.8 GiB |
| **Muse Glimmer 1.5 30B** | `2×` | **`INT4-Q4_K` + DFlash-2** | **1,818.9** | — | **50.1–52.6** | **244.4–303.5** *(DFlash-2 tree)* | — | — | — | 11.8 / 7.4 GiB |
| **Muse Glimmer 1.5 30B** | `2×` | **`NVFP4` + NVFP4 DFlash-2** *(W4A4+MXFP8 FA3)* | **4,627.2** | **4,674.3** *(**4,707.5** `pp4096`)* | **48.0** | **242.1** *(LRU-512 tree, `7.20 tok/rnd`)* · **760.0** *(burst)* | — | **`+85%` pf · `16/32/64` exact** | **32K NIAH PASS** (`4,421.8 t/s` pf, `7.09s`, `13.8/9.7 GiB`) | 9.6 / 9.4 GiB *(13.6 / 9.4 draft)* |
| **Muse Glimmer 1.5 30B** | `2×` | `UD-Q5_K_M` + DFlash-2 | — | — | — | 134.4 *(DFlash-2)* | — | — | — | 12.1 / 9.1 GiB |
| **Nemotron-3.5-Lightning-30B-A3B** | `2×` | **`Q4_0` + MTP** | **5,511.5** | **6,211.5** | **204.5** | **235.6–269.6** · **291.7–344.4** *(burst)* | — | `128/128×3` exact | `10.0 GiB @ 128K` | 9.6 GiB |
| **Nemotron-3.5-Lightning-30B-A3B** | `2×` | **`UD-Q4_K_M` (inline MTP)** | **5,174.6** | — | **193.0** | **231.6–268.0** · **341.9** *(tg128)* | — | `128/128×3` exact | — | 12.2 GiB |
| **Nemotron-3.5-Lightning-30B-A3B** | `2×` | `UD-Q5_K_M` (inline MTP) | **4,983.6** | — | **173.8** | **248.4–292.1** · **393.1** *(tg128)* | — | `128/128×3` exact | — | 14.5 GiB *(tight @ 8K)* |
| **Nemotron-3-Nano-4B** | `1×` / `2×` | `Q4_K_M` | **5,859.1** / 4,046 | **5,312.4** (`1×`) | **135.6** / **192.2** | — | — | — | — | 3.4 / 2.1 GiB |
| **Nemotron-3.5-Decision-8B** | `1×` | `Q4_K_M` | — | — | `96 ms` `/v1/decisions` · `218 ms` 3-Q `/v1/systemone` | — | — | — | — | 5.1 GiB |
| **Dory 2.0 4B** (`4B` looped) | `1×` | **HF `NVFP4`** (`K = 1 / 2 / 3 / 4`, `W4A4`) | — | **9,706 / 6,505 / 4,856 / 3,879** *(`4K`)* | **156.2 / 106.5 / 80.5 / 64.8** | — | — | **2.27–2.46× vs BF16** | **19.4K NIAH PASS** (`5,678 t/s` pf, `K=2`) | 6.64 GiB *(32K, `kv=f16`)* |
| **Dory 2.0 4B** (`4B` looped) | `1×` | GGUF `BF16` (`K = 1 / 2 / 3 / 4`) | — | **3,943 / 2,717 / 2,065 / 1,665** *(`4K`)* | **68.9 / 48.9 / 38.3 / 31.3** | — | — | — | — | ~10.8 GiB *(16K)* |
| **Neutrino-2** (`FV51`) | `1×` / `2×` | Fused 4–8b + EAGLE3 *(HTTP SSE)* | — | 218–241 / **302–336** *(`1K`)* | **82.1** / **94.5** | **99.0–122.3** (`1×`) / **108.0–126.0** (`2×`) | — | **1.5×** *(EAGLE3)* | — | 5.6 GiB / **3.4 GiB/card** |
| **Hy-MT3-1.8B** (`1.8B` trans.) | `1×` | `Q4_K_M` / `Q8_0` | **12,105** / **14,742** | — | **281.7** / **214.4** *(`91%` BW)* | — | — | `cos=0.99976` | — | 2.40 / 3.00 GiB |

### Speech, TTS, Diarisation & Voice ID on `1× NVIDIA RTX 5060 Ti 16GB` (`sm_120a`, 36 SMs, 180 W)

Measured on the same `sm_120a` RTX 5060 Ti (`16.64 s` 16 kHz speech clip for ASR/Diar/Voice ID; 5 runs after warmup; TTS warm `.ttsc` / `LUNATIC_CARAMEL_NO_FFMPEG=1`):

| Model | Mode / Quant | Latency / TTFA | Throughput / Speed | VRAM / RSS |
|---|---|---|---|---|
| **Caramel-2 1.1B (48 kHz TTS)** | `steps=7, best_of=1` / `16, 1` / `16, 4` | `1.95 s` / `3.90 s` / `6.53 s` (`16–19.8 s` audio) | **`8.22× RT`** (`RTF 0.122`) / **`4.27× RT`** / **`3.04× RT`** | `2.28 GiB` VRAM |
| **Qwen3-TTS-12Hz `0.6B-CustomVoice`** | `q8_0` / `f16` (`--chunk-frames 4`) | **`40.4 ms`** / `50.6 ms` TTFA | **`10.57× RT`** (`RTF 0.095`, `132 fps`) / **`7.19× RT`** (`0.139`) | `4.2 GiB` RSS |
| **Qwen3-TTS-12Hz `1.7B-CustomVoice`** | `q8_0` / `f16` (`--chunk-frames 4`) | **`68.9 ms`** / `83.1 ms` TTFA | **`7.60× RT`** (`RTF 0.132`, `95 fps`) / **`4.92× RT`** (`0.203`) | `6.1 GiB` RSS |
| **Cohere Transcribe 2.0 Nano** | `q4_1` / `q8_0` (`16.64 s` clip) | **`30.37 ms`** / `36.27 ms` | **`547.9× RT`** (`3,854 tok/s` dec) / **`458.8× RT`** | `446` / `626 MiB` |
| **Cohere Transcribe 2.0 Full** | `q4_1` / `q8_0` (`16.64 s` clip) | **`80.62 ms`** / `94.26 ms` | **`206.4× RT`** (`2,018 tok/s` dec) / **`176.5× RT`** | `1.45` / `2.30 GiB` |
| **Nemotron-3.5-ASR Streaming 0.6B** | `q4_1` / `q8_0` (`16.64 s` clip) | **`32.61 ms`** / `33.16 ms` | **`510.3× RT`** / **`501.9× RT`** | `520` / `772 MiB` |
| **Whisper Large v3 Turbo** | `q4_1` / `q8_0` (`16.64 s` clip) | **`105.90 ms`** / `116.24 ms` | **`157.1× RT`** (`2,121 tok/s` dec) / **`143.1× RT`** | `729` / `1,058 MiB` |
| **Whisper Large v3** | `q4_1` / `q8_0` (`16.64 s` clip) | **`242.51 ms`** / `271.52 ms` | **`68.6× RT`** / **`61.3× RT`** | `1.52` / `2.10 GiB` |
| **Nemotron-3-Diarization** | `f16` (`16.64 s` clip, 180 W) | **`2.6 ms`** | **`6,299× RT`** | `206 MiB` |
| **Voice ID (`ECAPA-TDNN`)** | `1.5 s / 5 s / 15 s / 30 s` clips | **`1.5 / 2.8 / 6.1 / 11.4 ms`** | **`1,005× / 1,770× / 2,457× / 2,641× RT`** (`197k` matches/s @ 10) | `361 MiB` RSS |

## Benchmarks (NVIDIA GeForce RTX 5070 Ti 16GB & RTX 5070 12GB — 1× `TP=1` & 2× PCIe `TP=2`, `sm_120a` CUDA)

Measured on **`2× RTX 5070 Ti 16GB`** (`16,303 MiB` GDDR7 @ `896 GB/s` each, `70 SMs`, `250 W`, PCIe Gen5 x16 `55.1 GB/s`, Threadripper 9970X `NODE`, driver `615.71.09`) and **`2× RTX 5070 12GB`** (`12,227 MiB` GDDR7 @ `672 GB/s` each, `48 SMs`, `250 W`, PCIe Gen5 x8 `27.2 GB/s`, Core Ultra 5 245K `PHB`, driver `595.91.07`) with `Kernels::is_compact_blackwell()` extended to `sm_count <= 84`, `W4A16` DFlash-2 shortlist head on `Sm120a`, automatic `chunk <= 512` on `<= 14 GiB` GPUs for `GlimmerCuda` `TP=2`, `copy_uva_async` for host-mapped `target_embed`, and cgroup v2 reclaimable page-cache headroom accounting. Full breakdown: [`docs/superpowers/specs/2026-12-30-rtx5070-and-rtx5070ti-allmodels-sweep.md`](./superpowers/specs/2026-12-30-rtx5070-and-rtx5070ti-allmodels-sweep.md).

| Model | GPUs | Quant / Mode | **RTX 5070 Ti 16GB** (`pp` / `plain` / `spec`) | **RTX 5070 12GB** (`pp` / `plain` / `spec`) | VRAM / Card |
|---|---:|---|---|---|---|
| **Muse Glimmer 1.5 30B** | `2×` | **`NVFP4` + `DFlash-2`** (`W4A4` + `MXFP8` FA3) | **`9,856`** `pp4096` / `85.6` / **`417.4–419.5`** LRU-512 · **32K NIAH PASS** (`9,194 t/s`) | **`5,167`** `pp4096` / `66.8` / **`326.8`** LRU-512 · **32K NIAH PASS** (`4,131 t/s`, auto `chunk=512`) | `13.6/9.4` *(5070 Ti)* · `10.6/7.6` *(5070)* |
| **Muse Glimmer 1.5 30B** | `2×` / `1×` | `INT4-Q4_K` (`2×`) · `UD-IQ2_XS/XXS` (`1×`) | `3,756` / — / **`388.1`** (`2×`) · **`256 ms`** warm `448²` ViT (`1×`) | `2,683` / — / **`292.7`** (`2×`) · `1,455` / **`48.0`** (`1×` `IQ2_XXS`) | `11.8/7.4` · `10.2/7.4` (`2×`) |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | `UD-IQ2_XXS` (`1×`) · `NVFP4` (`2×`) + `DFlash-2` | `1×`: `7,571` / `283–392` / **`462–608`** · `2×`: **`11,946`** / `312` / **`342–511`** (`128/128×3`, **32K NIAH PASS**) | `2×` plain: **`8,352`** `pp4096` / **`244.9`** *(12 GB tight)* | `12.1` / `11.6` *(5070 Ti)* · `11.1` *(5070)* |
| **Qwen3.8-27B** | `2×` | **`NVFP4` + `MTP` / `DFlash-2`** | **`4,581`** `pp4096` / `67.3` / **`107`** MTP · **`291 / 209 / 344`** `DFlash-2` (**32K NIAH PASS**) | **`2,989`** `pp4096` / `56.0` / **`90.8`** MTP (**32K NIAH PASS**) | `10.8` (`13.6` DF) · `10.4` *(5070)* |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | `UD-IQ2_M` (`1×`) · `UD-IQ4_XS` (`2×`) + `MTP` / `DFlash-2` | `1×`: `6,092` / `248–299` / **`347–374`** · `2×`: **`10,876`** / `291` / **`417`** MTP · **`663`** DF JSON | `1×`: `4,689` / **`193`** · `2×`: **`6,260`** / `258` / **`358`** MTP · **`627`** DF JSON | `11.0–11.7` (`1×`) · `8.8–10.2` (`2×`) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 16` | **`10,306`** `pp4096` / `125–157` / **`206.5`** MTP · **`1,005.6` agg** (`C=16`) | **`7,858`** `pp4096` / `96–119` / **`160.2`** MTP · **`749.2` agg** (`C=16`) | `5.6 GiB` |
| **Qwen3.5-4B** | `1×` | `Q8_0` + `mtp-Q8_0` | **`9,452`** `pp4096` / `161–205` / **`286.4`** MTP (`64/64×3`) | **`7,866`** `pp4096` / `128–161` / **`221.7`** MTP (`64/64×3`) | `5.8 GiB` |
| **Qwen4-35B-A3B** | `1×` / `2×` | `UD-IQ4_XS` (`1×` stream, `2×` `DFlash-2`) · `UD-IQ3_XXS` (`2×`) | `1×`: **`170.3`** stream (`7,040` / **`314.5`** `IQ2_M`) · `2×`: **`10,628`** / `278` / **`477 / 726 / 792`** DF | `1×`: **`99.1`** stream (`7.7 GiB` pool) · `2×`: **`7,496`** / `240` / **`493 / 678 / 717`** (`IQ3_XXS`) · **`715`** (`IQ4_XS`) | `8.1–12.2` stream · `9.4–10.8` (`2×`) |
| **Inkling-2-Mini** | `1×` / `2×` | `UD-IQ3_XXS` (`1×`) · `HF` / `UD-IQ4_XS` (`2×`) | `1×`: `4,137` / — / **`237.3`** · `2×`: **`9,069`** / — / **`505.5`** (`HF`) · **`495.0`** (`IQ4_XS`) | `2×`: **`6,570`** / — / **`435.5`** (`HF`) · **`409.9`** (`IQ4_XS`) | `12.7` (`1×`) · `9.1–9.9` (`2×`) |
| **Nemotron-3/3.5** | `1×` / `2×` | `Nano-4B` · `Decision-8B` · `Lightning-30B-A3B` (`2×`) | `4B`: `10,816` · `8B`: **`86.6 ms`** · `30B`: **`12,273`** / `333` / **`379–453` (`603` burst)** | `4B`: `7,983` · `8B`: **`116.6 ms`** · `30B`: **`9,086`** / `280` / **`311–359` (`475` burst)** | `3.7 / 5.0 / 9.7 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`K = 1 / 2 / 3 / 4`, `W4A4`) | **`17,368 / 11,674 / 8,742 / 6,988`** `4K` / **`256.0 / 174.0 / 131.0 / 105.4`** | **`15,650 / 10,538 / 7,901 / 6,298`** `4K` / **`200.5 / 137.7 / 104.4 / 84.2`** | `6.64 GiB` (`32K`, `kv=f16`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | `1×`: `124.5` / **`146–180`** · `2×`: `139.7` / **`154–178`** | `1×`: `116.9` / **`142–173`** · `2×`: `132.5` / **`150–175`** | `5.6` / `3.4 GiB` |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`21,530 / 26,093`** `pp512` / **`496.0 / 392.6`** (`747 GB/s`) | **`17,429 / 21,469`** `pp512` / **`398.0 / 309.4`** (`589 GB/s`) | `2.40 / 3.00 GiB` |
| **Caramel-2 1.1B TTS** | `1×` | `steps=7, b=1` / `16, 1` / `16, 4` | **`14.01× / 7.73× / 5.32× RT`** | **`12.79× / 6.94× / 4.11× RT`** | `2.28 GiB` |
| **Qwen3-TTS-12Hz** | `1×` | `0.6B` / `1.7B` `q8_0` (`--chunk-frames 4`) | **`25.6 ms` (`16.94× RT`)** / **`39.4 ms` (`12.89× RT`)** | **`28.7 ms` (`14.97× RT`)** / **`45.2 ms` (`10.84× RT`)** | `4.2 / 6.2 GiB` RSS |
| **ASR / Diar / Voice ID** | `1×` | Cohere Nano/Full · Nemotron-ASR · Whisper Turbo/v3 · Diar · Voice ID (`30 s`) | `19.7` (`722×`) / `43.5` · `17.0` (`838×`) · `52.1` (`274×`) / `143.3` · **`1.7 ms` (`8,557×`)** · **`6.4 ms` (`4,674×`)** | `22.8` (`759×`) / `53.7` · `20.9` (`828×`) · `69.5` (`249×`) / `165.4` · **`2.0 ms` (`8,482×`)** · **`7.0 ms` (`4,312×`)** | `0.2–2.3 GiB` |

## Benchmarks (NVIDIA GeForce RTX 4090 24GB — 1× `TP=1` & 2× PCIe `TP=2`, `sm_89` Ada CUDA)

Measured on **`2× NVIDIA GeForce RTX 4090 24GB`** (`24,564 MiB` GDDR6X @ `1,008 GB/s` each = `2,016 GB/s` aggregate, `128 SMs`, `72 MiB` L2, `430 W`, PCIe Gen4 x16 `23.7 GB/s`, single-socket EPYC 7532 `H12SSL-I` `NODE`, driver `615.71.09`, CUDA `13.1`, running the `sm_86` cubin) with Ada `sm_89` fixes (`!has_nvfp4_hw()` in `weights.rs`/`runner.rs`/`nemochonk_runner.rs`, `GlimmerQ4k` `1×` unlock in `glimmer_q4k.rs`, `128`-SM Split-K in `vision.rs`, and `Qwen35Cuda::generate_stream_mtp` `TP=1` `DFlash` fix in `qwen35.rs`). Audio/ASR/TTS/Diar/Transcribe/Hy-MT3/Voice ID on `1× RTX 4090` are already covered in §7b & Voice ID above; full before/after breakdown: [`docs/superpowers/specs/2026-12-30-rtx4090-allmodels-sweep.md`](./superpowers/specs/2026-12-30-rtx4090-allmodels-sweep.md).

| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`INT4-Q4_K` + `DFlash-2`** (`GlimmerQ4k`) | **`3,684`** (`1×`) · **`4,759`** (`2×`) `pp512` | — | **`303.0 t/s`** (`1×`, `+104%` unlock) · **`346.5 t/s`** (`2×`) | Recommended on Ada (`2.0–2.35×` > NVFP4) | `17.89` / `11.76 & 7.38 GiB` |
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | `NVFP4` + `DFlash-2` · `1×` W8A8 Vision | `2,856` (`1×`) · **`4,108`** (`2×` `pp4096`) | — | `128.8` (`1×`) · `169.7` (`2×`) · **`153.1 ms`** warm `448²` ViT (`1×`) | **32K NIAH PASS** (`3,975 t/s`, `2×`) · 5/5 Vision exact | `18.01` (`+1.92` ViT) / `13.43 & 9.29 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`12,059`** (`2×` `4K` NIAH) | `293–378` (`1×`) · `300–313` (`2×`) | **`389.9 / 510.9 / 335.2`** (`1×` code/JSON/prose) · **`307.7 / 478.5`** (`2×`) | **`128/128 × 3` exact** (`1×` & `2×`) | `21.84` (`1×`) / `11.43 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`2×` `VramSharded` PLE) | **`12,592`** (`1×`) · **`14,622`** (`2×`) `pp2048` | `220–229` (`1×`) · **`289`** (`2×`) | **`516 / 533 / 735`** (`1×`) · **`635 / 714 / 786`** (`2×` math/Py/JSON) | `24/24` llama.cpp · `128/128` JSON (`1×` & `2×`) | `19.89` (`1×`) / `16.58 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`14,830`** (`1×`) · **`13,783`** (`2×`) `pp4096` | `244–279` (`1×`) · `285–304` (`2×`) | **`331–355`** (`1×` MTP) · **`376–427`** (`2×` MTP) · **`642.7`** (`2×` DF JSON) | MTP `64/64×3` (`1×` & `2×`) · `128/128` code & JSON | `17.88` (`1×`) / `9.96 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** | `2,779` (`1×`) · **`3,893`** (`2×`) `pp4096` | `46–55` (`1×`) · `77` (`2×`) | **`173 / 135 / 195`** (`1×` DF!) · **`125.5`** (`2×` MTP) · **`200 / 150 / 217`** (`2×` DF) | MTP `64/64×3` · `128/128` math & JSON · NIAH PASS | `22.27` (`1×`) / `13.32 GiB` (`2×`) |
| **Qwen3.5-9B / 4B** | `1×` | `9B NVFP4` (`--slots 32`) · `4B Q8_0` | **`10,017`** (`9B` `pp4096`) | `163–194` / `192–230` | **`279.1`** (`9B` MTP) · **`824.7 t/s` agg** (`C=32`) · **`314.9`** (`4B` MTP) | MTP `64/64×3` exact | `6.34 / 6.33 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | **`HF + mtp`** · `UD-IQ4_XS + dspark` | **`4,893`** (`1×` `2K`) · **`6,433 / 6,967`** (`2×` `2K/4K`) | — | **`374.6`** (`379.9` L2PF) `1×` HF · **`375.6`** `1×` IQ4 · **`495.1`** `2×` HF | `2.1×` faster TTFT (`28.8 / 23.0 ms`) | `18.08 / 16.56` (`1×`) · `10.43 / 9.69 GiB` (`2×`) |
| **Nemotron-3.5-Lightning-30B** | `1×` / `2×` | **`Q4_0` + `mtp-Q4_0`** · `4B` · `8B` | **`12,859`** (`1×`) · **`16,129`** (`2×` `pp2048`) | `245` (`1×`) · `343` (`2×`) | **`341–420`** (`587` burst) `1×` · **`469–565`** (`763` burst) `2×` · **`69.1 ms`** `8B` | **`128/128 × 3` exact** (`1×` & `2×`) | `18.87` (`1×`) / `9.63 GiB` (`2×`) |
| **NemoChonk-Nano-95B-A7B** | `2×` | **`DMix-IQ2_XXS`** (`TP=2`, `kv=fp8_ds_mla`) | **`3,273.3`** `pp2048` (`3,327` `32K`) | **`179.8 t/s`** | — | Deterministic 3/3 SHA-256 · **32K NIAH PASS** (`9.85 s`) | `15.95 GiB` |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** · GGUF `BF16` (`K=1..4`) | **`12,772..5,645`** (`NVFP4` `4K`) · `11,028..4,844` (`BF16`) | **`278.4 / 190.1 / 145.0 / 117.2`** (`NVFP4`) · `145..65` (`BF16`) | — | `11.0–23.7 ms` TTFT (`NVFP4`) | `6.64 / 11.33 GiB` (`32K`) |
| **Neutrino-2** | `1×` / `2×` | Fused 4–8b + `EAGLE3` (HTTP SSE) | — | `134–156` (`1×`) · `143–161` (`2×`) | **`160.0–167.6`** (`1×`) · **`148.5–181.0`** (`2×`) | `TP=1` & `TP=2` verified | `5.6` / `3.4 GiB` |

## Benchmarks (NVIDIA GeForce RTX 5090 32GB — 1× `TP=1` & 2× PCIe `TP=2`, `sm_120a` CUDA)

Measured on **`2× NVIDIA GeForce RTX 5090 32GB`** (`32,607 MiB` GDDR7 @ `1,792 GB/s` each = `3,584 GB/s` aggregate, `170 SMs`, `96 MiB` L2, `1×` runs on full `575 W` GPU 1, PCIe Gen5 x16 `54.2 GB/s` dual-socket EPYC 9654 `SYS`, driver `620.70.06`, CUDA `13.1`) after eliminating the `M = 33..255` Ampere `Q8_0` fallback hole (`w4a16_max_m = 64`, `mxfp8_min_m = 65`), unlocking single-launch fused `NVFP4` greedy argmax (`tiles >= 2 * sm_count`), and enabling `m >= 128` `W4A4` + `BF16 d_h` + `QMMA.MXFP8` FA3 prefill across all Blackwell GPUs. Full before/after breakdown: [`docs/superpowers/specs/2026-12-30-rtx5090-allmodels-sweep.md`](./superpowers/specs/2026-12-30-rtx5090-allmodels-sweep.md).

| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`NVFP4` + `DFlash-2`** (`W4A4` pf + `MXFP8` FA3) | **`18,714`** (`1×`, `+42%`) · **`15,177`** (`2×`) `pp4096` | `130` (`1×` @ `32K`) | **`468–488`** (`1×`, `15.8 ms` TTFT) · **`655–692`** (`2×`) · **`56.5 ms`** warm `448²` ViT | **32K NIAH PASS** (`16,005 t/s`, `+49%`, `1.96 s`) | `21.94` (`+1.92` ViT) / `13.95 & 9.62 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`16,604`** (`1×`) · **`17,598`** (`2×`) `4K` | `343–447` (`1×`) · `345` (`2×`) | **`516 / 755 / 384`** (`1×` code/JSON/prose) · **`606`** (`2×` JSON) | **`128/128 × 3` exact** (`1×` & `2×`) · NIAH PASS | `21.85` (`1×`) / `11.44 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`2×` GPU PLE) | **`17,891`** (`1×`) · **`20,679`** (`2×`) `pp2048` | **`359`** (`2×`) | **`628 / 721 / 965.4`** (`2×` math/Py/JSON!) | `24/24` llama.cpp · `128/128` JSON | `19.46` (`1×`) / `16.57 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`18,366`** (`1×` `pp4096`) | `326–370` (`1×`) | **`429–485`** (`1×` MTP) · **`695`** (`1×` DF) · **`720.9`** (`2×` DF JSON) | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF) | `19.00` (`1×`) / `9.96 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** | **`7,089`** (`1×`) · **`7,461`** (`2×`) `pp4096` | `69–81` (`1×`) · `117` (`2×`) | **`123`** / **`343 / 233 / 384`** (`1×`) · **`170`** / **`478 / 393 / 560`** (`2×` DF) | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF!) | `23.80` (`1×`) / `13.32 GiB` (`2×`) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 64` | **`23,456`** `pp4096` | `207–244` | **`284–310`** MTP · **`2,332` (`C=32`) / `2,606.2 t/s` agg (`C=64`, `+38%`)** | MTP `64/64×3` exact | `6.35 GiB` |
| **Inkling-2-Mini** | `1×` / `2×` | **`HF + mtp`** (`96 MiB` L2 prefetch) | **`8,771`** (`1×`) · **`12,043`** (`2×` `4K`) | — | **`549.2`** (`19.6 ms` TTFT) `1×` · **`792.6`** (`16.6 ms` TTFT) `2×` | `96 MiB` L2 prefetch active | `18.15` (`1×`) / `10.48 GiB` (`2×`) |
| **Nemotron-3.5-Lightning-30B** | `1×` / `2×` | **`Q4_0` + `mtp-Q4_0`** · `4B` · `8B` | **`15,876`** (`1×`) · **`20,357`** (`2×`) `pp2048` | `365` (`1×`) · `455` (`2×`) | **`480–547`** (`749` burst) `1×` · **`590–719`** (`943` burst) `2×` · **`48.0 ms`** `8B` | **`128/128 × 3` exact** (`1×` & `2×`) | `18.87` (`1×`) / `9.62 GiB` (`2×`) |
| **Dory 2.0 4B** | `1×` | **HF `NVFP4`** (`W4A4`, `K=1..4`) | **`24,380 / 16,813 / 12,816 / 10,408`** (`4K`) | **`339.3 / 234.9 / 181.6 / 147.2`** | — | `6.7–13.2 ms` TTFT | `6.64 GiB` (`32K`) |
| **Hy-MT3-1.8B** | `1×` | `Q4_K_M` / `Q8_0` | **`35,182` / `38,596`** `pp512` | **`777.0` / `656.7`** (`1,250 GB/s`) | — | Exact Chinese→English translation | `2.40 / 3.00 GiB` |
| **Caramel-2 / Qwen3-TTS** | `1×` | Caramel `s7b1/16b1/16b4` · Qwen3-TTS `0.6B/1.7B` `q8_0` | — | — | Caramel **`16.24× / 9.38× / 5.47× RT`** · Qwen3-TTS **`18.6 ms` (`24.05×`) / `25.2 ms` (`19.59×`)** | — | `2.3 / 4.4 / 6.3 GiB` |
| **ASR / Diar / Voice ID** | `1×` | Cohere Nano/Full · Nemotron-ASR · Whisper Turbo/v3 · Diar · Voice ID (`30 s`) | — | — | `28.0` (`801×`) / `52.7` · `23.4` (`957×`) · `39.7` (`564×`) / `129.6` · **`2.54 ms` (`10,455×`)** · **`3.94 ms` (`7,620×`)** | — | `0.3–2.0 GiB` |

## Benchmarks (NVIDIA RTX A6000 48GB — 1× `TP=1` & 2× `TP=2`, `sm_86` Ampere CUDA)

Measured on **`2× NVIDIA RTX A6000 48GB`** (`49,140 MiB` GDDR6 ECC @ `768 GB/s` each = `1,536 GB/s` aggregate, `84 SMs`, full `300 W`, `PHB` P2P PCIe Gen3 x16, Xeon Gold 6248R, driver `580.178.04`, `167/167` live GPU tests passing; zero `4× RTX A6000` machines were rentable on Vast.ai during this sweep). Complements the earlier `1×`/`2×` Inkling/Qwen3.5-27B PCIe & NVLink 3.0 measurements below; full sweep: [`docs/superpowers/specs/2026-12-30-rtx-a6000-allmodels-sweep.md`](./superpowers/specs/2026-12-30-rtx-a6000-allmodels-sweep.md).

| Model | GPUs | Quant / Mode | Prefill (t/s) | Plain `M=1` | Speculative / Multi-Slot | Parity / NIAH | VRAM / Card |
|---|---:|---|---:|---:|---|---|---:|
| **NemoChonk-Nano-95B-A7B** | `1×` / `2×` | **`DMix-IQ2_XXS`** (**95B on 1 card!**) | `967` (`1×`) · **`1,553`** (`2×`) `pp2048` | **`86.4`** (`1×`) · **`112.2 t/s`** (`2×`) | — | 3/3 SHA-256 · **32K NIAH PASS** (`1,573 t/s`, `2×`) | `28.71` (`1×`) / `15.88 GiB` (`2×`) |
| **Muse Glimmer 1.5 30B** | `1×` / `2×` | **`INT4-Q4_K` + `DFlash-2`** + W8A8 Vision | `1,568` (`1×`) · **`2,089`** (`2×`) `pp512` | — | **`188.8`** (`1×`) · **`236.5`** (`2×`) · **`289.0 ms`** `448²` ViT | 5/5 Vision exact | `17.89` / `11.8 & 7.4 GiB` |
| **Flint v1.1** (`39.8B`) | `1×` / `2×` | **`NVFP4` + `Flint-DFlash2`** (`kv=q8_0`) | **`6,718`** (`1×`) · **`6,753`** (`2×`) `4K` | `192–246` / `207` | **`227 / 331 / 203`** (`1×`) · **`207 / 324 / 196`** (`2×`) | **`128/128 × 3` exact** (`1×` & `2×`) | `22.98` (`1×`) / `12.38 GiB` (`2×`) |
| **Qwen4-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `DFlash-2`** (`1×` GPU PLE + `--slots 16`) | **`6,701`** (`1×`) · **`7,125`** (`2×`) `pp2048` | `167` (`1×`) · `189` (`2×`) | `1×`: **`335 / 419 / 447`** DF + **`619 t/s` agg** (`C=16`) · `2×`: **`379 / 445 / 490`** DF | `24/24` llama.cpp · **`128/128 × 3`** (`1×` & `2×`) | `32.12` (`1×`) / `17.56 GiB` (`2×`) |
| **Qwen3.6-35B-A3B** | `1×` / `2×` | **`UD-IQ4_XS` + `MTP` / `DFlash-2`** | **`7,806`** (`1×`) · **`7,598`** (`2×`) `pp4096` | `170–194` / `210` | `1×`: **`235`** MTP · **`396.5`** DF · `2×`: **`295`** MTP · **`412.4`** DF | MTP `64/64×3` · **`128/128 × 3`** (`1×` DF) | `19.95` (`1×`) / `10.92 GiB` (`2×`) |
| **Qwen3.8-27B** | `1×` / `2×` | **`NVFP4` + `MTP` / `DFlash-2`** | `1,392` (`1×`) · **`1,862`** (`2×`) `pp4096` | `34–40` / `57` | `1×`: **`60`** MTP · **`111`** DF · `2×`: **`90`** MTP · **`142 / 93 / 155`** DF | MTP `64/64×3` · **`128/128 × 3`** (`2×` DF) | `25.50` (`1×`) / `15.68 GiB` (`2×`) |
| **Qwen3.5-9B** | `1×` | **`NVFP4`** (inline MTP) + `--slots 64` | **`4,218`** `pp4096` | `89–136` | **`165–182`** MTP · **`457 / 494 / 694.0 t/s` agg** (`C=16 / 32 / 64`) | MTP `64/64×3` exact | `8.23 GiB` |
| **Nemotron-3.5-Lightning-30B** | `1×` / `2×` | **`Q4_0` + `mtp-Q4_0`** · `4B` · `8B` | **`7,348`** (`1×`) · **`8,221`** (`2×`) `pp2048` | `169` / `223` | **`221–266`** (`357` burst) `1×` · **`266–341`** (`469` burst) `2×` · **`153.1 ms`** `8B` | **`128/128 × 3` exact** (`1×` & `2×`) | `20.03` (`1×`) / `10.67 GiB` (`2×`) |
| **Dory 2.0 4B / Hy-MT3 / Neutrino-2** | `1×` / `2×` | Dory `NVFP4` (`K=1..4`) · Hy-MT3 `Q4_K_M` · Neutrino | `6,142..2,662` / **`14,785`** | `169..79` / **`373.9`** / `84–98` | Neutrino `1×` EAGLE3 **`108–146 t/s`** | Verified | `2.4–6.6 GiB` |
| **TTS / ASR / Diar / Voice ID** | `1×` | Caramel · Qwen3-TTS · Cohere · Nemotron-ASR · Whisper · Diar · Voice ID | — | — | Caramel **`8.93×`**, Qwen3-TTS **`11.9×`** (`34.3 ms`), Nemotron-ASR **`480×`**, Cohere **`349×`**, Whisper Turbo **`210×`**, Diar **`3.3 ms` (`6,644×`)**, Voice ID **`10.5 ms` (`2,868×` @ 30 s)** | — | `0.2–6.2 GiB` |

## Benchmarks (NVIDIA GeForce RTX 3090 — 1× 24 GB `TP=1`, 2× 48 GB PCIe-Only `TP=2` & 4× `TP=4`, `sm_86` CUDA)

Measured on an AMD EPYC 7262 PCIe Gen4 host with **NVIDIA GeForce RTX 3090** GPUs (24 GB GDDR6X @ `936 GB/s` each, CC `8.6` / `sm_86`, standard `NODE` Root Complex PCIe topology with **no NVLink and no P2P BAR access**, driver `620.70.10`, CUDA `13.5`) across **both** native HuggingFace safetensors (`thinkingmachines/Inkling-2-Mini` + `mtp.safetensors`) and `.gguf`/`.qsc` (`unsloth/Inkling-2-Mini-GGUF`: `Inkling-2-Mini-UD-IQ4_XS.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`) against clean upstream `llama.cpp` `65c9b15` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). See [`recipes/inkling-2-mini/inkling-2-mini-rtx3090.md`](../recipes/inkling-2-mini/inkling-2-mini-rtx3090.md) for reproduction commands.

### 1. Single-Card (`1× RTX 3090`, `TP=1`) & Dual-Card PCIe (`2× RTX 3090`, `TP=2`) Decode, Prefill & PPL (`ctx = 32,768`)

| GPUs | Engine / Checkpoint | `pp512` (t/s) | `pp4096` (t/s) | `tg128` Lossless | `tg512` Lossless | Plain (`m=1`) | PPL (`README.md` 1400 tok) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (HF native + `mtp.safetensors`)** | **2,513.7** | **3,525.9** *(**1.58×**)* | **229.43 t/s** *(4.36 ms/tok)* | **161.83 t/s** | **91.19 t/s** | **6.5916** *(5/5 exact)* | **18.26 GiB** *(19.15 @ 32K)* |
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`UD-IQ4_XS.gguf` + `dspark-Q8_0.gguf`)** | **2,558.1** | **3,570.1** *(**1.60×**)* | **218.87 t/s** *(4.57 ms/tok)* | **134.11 t/s** | **92.47 t/s** | **6.5286** *(5/5 exact)* | **16.74 GiB** *(17.64 @ 32K)* |
| **1× 3090** | `llama.cpp` `65c9b15` CUDA + DSpark (`llama-server`, best `n_max=3`) | 2,506.1 | 2,233.9 | 112.63 t/s *(83.12 @ `n_max=8`)* | — | 88.24 t/s | ~6.53 | ~19.8 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8, HF + `mtp`)** | **2,950.7** | **4,113.6** *(**7.88×**)* | **291.43 t/s** *(3.43 ms/tok)* | **218.99 t/s** | **109.94 t/s** | **6.6135** | **10.05 GiB** *(10.93 @ 32K)* |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8, `UD-IQ4_XS.gguf`)** | **2,997.3** | **4,118.5** *(**7.89×**)* | **291.06 t/s** *(3.44 ms/tok)* | **160.24 t/s** | **110.08 t/s** | **6.5462** *(5/5 exact)* | **9.29 GiB** *(10.19 @ 32K)* |
| **2× 3090** (PCIe) | `llama.cpp` `65c9b15` CUDA (`-sm row` tensor parallel) | *Fails to load* | *Fails to load* | *`CUDA0 does not support split buffers`* | — | — | — | — |
| **2× 3090** (PCIe) | `llama.cpp` `65c9b15` CUDA (`-sm layer` pipeline split) | 543.2 | 521.9 | *OOM w/ DSpark @ 32K* | — | 27.98 t/s | — | ~11.5 GiB |

### 2. Long-Context NIAH (`128K` on `1× 3090` & `512K` on `2× 3090`) and Multi-Slot Serving

| Configuration | Workload | Result / Accuracy | Throughput | VRAM / Card |
|---|---|---|---|---:|
| **1× RTX 3090 (`--tp 1 --ctx 135168`)** | **128K NIAH (`131,072` tok, `kv_fp8`)** | **PASS** (`"739184"`) | **2,054.1 t/s** prefill, **121.63 t/s** `tg128` (`46.3 t/s` plain) | **21.09 GiB** |
| **2× RTX 3090 (`--tp 2 --ctx 524288`)** | **512K NIAH (`520,000` tok, `kv_fp8`)** | **PASS** (`"739184"`) | **1,314.9 t/s** avg prefill, **57.23 t/s** `tg128` @ `507K` (`21.0 t/s` plain) | **15.52 GiB** |
| **1× RTX 3090 (`--tp 1 --slots 16 --ctx 4096`)** | **16-Concurrent HTTP `/v1/chat/completions`** | `16 × 128 = 2,048` tok | **522.6 tok/s** e2e wall-clock | **20.75 GiB** *(21,251 MiB)* |
| **2× RTX 3090 (`--tp 2 --slots 64 --ctx 4096`)** | **64-Concurrent HTTP `/v1/chat/completions`** | `64 × 128 = 8,192` tok | **667.1 tok/s** (`temp=1.0, top_p=0.95`) / **633.2 tok/s** (`temp=0.0`) | **15.14 GiB** *(15,505 MiB)* |

Key RTX 3090 (`sm_86`) & PCIe `TP=2` architectural highlights:
- **Lossless `2 * E2M1 -> int8` Ampere `IMMA.16816` (`284 TOPS`) + branchless SIMD `E4M3x2 -> F16x2/BF16x2`**: Evaluates `NVFP4` MoE weights (`L0..19` in both HF safetensors and `UD-IQ4_XS.gguf`) at full integer Tensor Core rate with dual-tile `b`-operand reuse (`102 µs` `w13_m8`, `54 µs` `w2_m8`) and zero-shuffle shared-memory `HMMA.16816` prefill (`STACK:0, LOCAL:0` across every `sm_86` kernel).
- **Zero-NCCL 1-Shot Posted-Write PCIe `TP=2` Inside CUDA Graphs (`tp_comm.cu`)**: Auto-detects co-quadrant PCIe GPU pairs and benchmarks P2P BAR (`PeerBarPush`) vs portable pinned host DRAM (`HostMappedPush`), executing all 96 per-step BF16 all-reduces + 16-byte vocab-parallel argmax packet reduction completely inside captured `w <= 16` CUDA Graphs with zero per-layer host CPU syncs (`0` Hazards under `compute-sanitizer --tool racecheck`).
- **Lossless Sub-Block `K`-Splitting for GGUF Superblocks**: Automatically re-packs `256`-element `IQ4_XS` rows into lossless `32`-element `IQ4_NL` blocks whenever a `TP=2` `K`-dimension split (`1152 / 2 = 576`) straddles a 256-element superblock boundary (`5/5` bit-exact greedy parity, `PPL = 6.5462` vs `6.5286`).

### 2b. Quad-Card PCIe (`4× RTX 3090`, `TP=4`) & `Q6_K` / `Q8_0` Support

| Configuration (`4× RTX 3090`, PCIe `HostMappedPush`, `TP=4`, `ctx 32768`, 39-token prompt, `tg128`) | Workload | Result | Load | Per-card VRAM |
|---|---|---|---:|---:|
| `UD-IQ4_XS.gguf` plain `m=1` | decode (`tg128`) | **138.48 t/s** (`7.22 ms/tok`; `32.2 ms` prefill) | 14.0 s | 5.88 GiB |
| `UD-IQ4_XS.gguf` + `dspark-Q8_0.gguf` (`bs=8`) | decode (`tg128`) | **391.80 t/s** decode (`358.4 t/s` total; accept `67.3%`, `4.88 tok/round`); **5/5 exact** greedy vs plain | 21.2 s | 6.80 GiB |
| `UD-IQ4_XS.gguf` plain | `pp4096` | **3,994 t/s** | — | 5.88 GiB |

Post-optimization re-measurement (`UD-IQ4_XS.gguf` + `dspark-Q8_0.gguf`, default 39-token prompt, `tg128`):
- **TP=1:** plain **101.4 t/s**, DSpark **249–262 t/s** (total `229–232 t/s`), prefill **43–45 ms** (was `166 ms`), `16.75–17.65 GiB`.
- **TP=2:** plain **125.4 t/s**, DSpark **330–348 t/s** (total `297–320 t/s`), prefill **32 ms** (was `140 ms`), `9.30–10.22 GiB/card`.
- **TP=4:** plain **138.5 t/s**, DSpark **391.8 t/s** (total `358.4 t/s`), prefill **30–32 ms** (was `133 ms`), load **14.0 s** plain / **21.2 s** DSpark (was `76 s`), `5.88–6.80 GiB/card`.
- **Short-prompt MoE prefill:** for `m <= 64` single-slot prefill, `runner` now uses the existing `ink2_nvfp4_w13_m8`/`w2_m8` (Ampere IMMA int8) and MXFP8 equivalents instead of the HMMA prefill kernels (same kernels already used by multi-slot decode up to 64 rows); `INK_NO_M8_MOE_PREFILL=1` opts out. MoE prefill drops to ~25 ms TP=1 / ~10 ms TP=4.
- **TP=4 NVFP4 uneven split:** `unsloth` `UD-IQ4_XS.gguf` stores experts as GGUF `NVFP4` (type 40, 64-element blocks). `TP=4` splits `intermediate_size = 1152` into whole 64-blocks (`320 / 320 / 256 / 256`) instead of `288`-wide shards, keeping the packed NVFP4 MMA path active (load `76 s -> 14 s`, DSpark `341 -> 392 t/s`). Native HF NVFP4/MXFP8 checkpoints use the same split.
- **Fused prefill controllers:** the fused `ink2_ctrl_down_rows8_fp8` / `ink2_ctrl_up_rows8_fp8` kernels now run at `m <= 64` (was `<= 16`), replacing generic single-CTA HMMA controller GEMMs that spent `13.6 ms` of a 39-token prefill.
- **Small-m Ampere dense GEMMs:** on `sm_86`, prefill rows `m > 16` with `k >= 1024 || n >= 2048` route to `ink2_w8a16_hmma_bf16_128x128` (with inactive 16-row/32-col tile skips) and use split-K plane accumulation for low-CTA grids (`m <= 64`, `INK_NO_SPLITK=1` opts out); `nsys` showed the old SM120-targeted `64x64` fallback took `113 ms` of a `166 ms` 39-token prefill.
- **Compact prefix anchors:** prompt-end snapshots copy only each local SWA ring's live window (`swa + 1` tokens) instead of the full multi-hundred-MiB arena (`422 MB -> 50–82 MiB/anchor`, 12 host anchors fit).

**Inkling `Q6_K` and `Q8_0` on RTX 3090 (`TP=2` / `TP=4`):** Inkling supports `--tp 1|2|4` on CUDA for both GGUF and native HF. `Q6_K` (23.0 GiB file → ~22.3 GiB GPU weights) and `Q8_0` (25.9 GiB → ~25.0 GiB) exceed a single 24 GiB card, so `catalog`/`probe` now carry their real sizes and pick `TP=2` (or `TP=4` for `Q8_0` at 256K+ context) on multi-3090 hosts: expected `info` footprints are `Q6_K` ~12.2 GiB/card (`32K`) / ~14.2 GiB (`128K`) at `TP=2`; `Q8_0` ~13.5 GiB/card (`32K`) / ~15.5 GiB (`128K`) at `TP=2`, and ~7.0 GiB (`32K`) / ~11.9 GiB (`512K`) at `TP=4`. All 23 canonical GGUF formats (including `Q6_K`/`Q8_0`) pass toy-model parity at `TP=1`, `TP=2` and `TP=4` (`cos ≥ 0.9995` vs `TP=1`); HF toy NVFP4/MXFP8 checkpoints also pass `TP=4` uneven-split parity. The 23–26 GiB `Q6_K`/`Q8_0` GGUFs were not benchmarked on this host (disk space). Recipe: [recipes/inkling-2-mini/inkling-2-mini-rtx3090.md](../recipes/inkling-2-mini/inkling-2-mini-rtx3090.md#q6_k-and-q8_0-on-2--4-rtx-3090-tp-2--tp-4).

### 3. Qwen4-35B-A3B (`qwen4exp`, 35B MoE + 20.5B Engram PLE + 2B MTP, `UD-IQ4_XS`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). At `TP=2`, `lunatic-local` automatically shards all **20.5 billion** Layer-1 PLE n-gram parameters across both GPUs (`VramSharded`, `~5.76 GiB/card`, zero NVMe I/O) while keeping `TP=1` inside 24 GB via 16-worker parallel `HostPread` (`0 GiB` extra VRAM). Full-rate `284 TOPS` magic-seeded `BK=128` `IMMA.16832.S32.S8` dense/MoE + `IMMA.16816` `Q6_K` prefill, SMEM-grid `IQ3_S`/`IQ3_XXS` unpack, two-pass `C = 32` WY Tensor-Core GDN, parallel QSA indexer prep + `[M-tiles, pool-tiles]` L2-reused Tensor-Core sparse attention + warp-histogram top-K, `chunk=2048` on 20+ GiB cards, vectorized `float4` HC norm + `BF16` HC gates, `Q6KP` bit-plane screened exact `lm_head`, 2-row/warp `L2::256B` `M=2..4` GEMV, and full-duplex 4-slice pipelined Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` write-combined `HostMappedPush` PCIe AllReduce deliver a **100% clean sweep over `llama.cpp` across both `1×` and `2×` RTX 3090 on prefill (`+45%`–`+73%`) and decode (`+34%`–`2.56×`), plus `500K` NIAH PASS at `5,622–5,861 t/s`**. See [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md).

| GPUs | Engine / PLE Mode | `pp512` | `pp2048` | `tg128` Lossless MTP | Plain (`m=1`) | `125K` Sparse-QSA NIAH & Turn-2 Prefix Cache | PPL (`README.md`) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`Qwen4 UD-IQ4_XS`, `HostPread` PLE, `nd=2`)** | **4,900.5 t/s** *(**+61.1%**!)* | **6,070.7 t/s** *(**+72.7%**! `chunk=2048`)* | **256.1 t/s** *(**+95.0%**!, 24/24)* | **176.1 t/s** *(**+34.1%**!, 24/24)* | **PASS** (`582139`, **4,793 t/s** `125K` pf [`26.1s`], **217 t/s** dec, **46.2 ms** TTFT) | **6.0972** | **21.31–22.38 GiB** |
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`Swift-Qwen4 GSQ-RCO IQ3_S`, `HostPread` PLE, `nd=2`)** | **4,594.2 t/s** | **5,751.2 t/s** *(auto `chunk=2048`)* | **272.7 t/s** | **194.8 t/s** *(24/24)* | **PASS** (`582139`, **4,578 t/s** `125K` pf [`27.3s`], **208 t/s** dec, **49.5 ms** TTFT) | — | **17.15–18.12 GiB** |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench -ngl 99 -fa 1`) | 3,041.0 t/s | 3,515.4 t/s | — | 131.35 t/s | — | ~6.10 | ~20.2 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`Qwen4 UD-IQ4_XS`, `VramSharded` PLE, `nd=2`)** | **5,698.3 t/s** *(**+45.3%**!)* | **7,225.5 t/s** *(**+47.1%**!)* | **336.5 t/s** *(**2.56×**!, 24/24)* | **211.9 t/s** *(**+61.1%**!, 24/24)* | **PASS** (`582139`, **6,497 t/s** `125K` [`19.2s`], **36.9 ms** TTFT; **`500K` PASS** `5,622 t/s` [`88.9s`], `43.6 ms` TTFT) | **6.1461** | **16.84–17.41 GiB** *(15.24 @ 500K)* |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`Swift-Qwen4 GSQ-RCO IQ3_S`, `VramSharded` PLE, `nd=2`)** | **5,480.5 t/s** | **7,036.9 t/s** | **315.1 t/s** *(24/24 vs plain)* | **247.7 t/s** | **PASS** (`582139`, **6,335 t/s** `125K` [`19.7s`], **39.1 ms** TTFT; **`500K` PASS** `5,861 t/s` [`85.3s`], `186 t/s` dec, `41.8 ms` TTFT!) | — | **14.85–15.37 GiB** *(18.55 @ 500K `VramSharded`!)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 3,921.0 t/s | 4,912.6 t/s | *`-sm row` fails to load* | 131.54 t/s *(0% scaling)* | — | — | ~15.8 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `VramSharded` PLE, `16,731 MiB / card` @ `ctx=32K`): `/v1/chat/completions` **`133.8 tok/s`** greedy / **`90.0 tok/s`** sampled, SSE early-disconnect + `/v1/messages` (`17*19=323`) in **`133.5 ms`**, `/v1/decisions` (`3` Qs sharing GPU `PrefixSlot`) in **`360.4 ms`** (`120 ms/q`), and `/v1/systemone` (`2` Qs) in **`263.8 ms`**.

**Later TP=1 exact-decode follow-up (UD-IQ4_XS + Q8_0 DFlash-2):** static M8
Q5_K GDN / Q6_K HC projections and checked GPU sampling compaction gained
**1.66–1.78%** sampled coding decode in a three-repeat component sweep; the
cleaned unset-default binary independently confirmed **1.31–1.43%**. HTTP ABBA
at 32K context confirmed **9.9630 → 9.8715 s** (-0.92%) for three cached agent
turns, with identical tested outputs and cache counts. Plain greedy and prefill
were flat. These are separate workloads from the historical table above, not a
recalculation of its numbers. [Exact gates, opt-outs, raw evidence and reproduction](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090-tp1-exact.md).

<a id="glimmer-cuda"></a>

### 3a. Muse Glimmer 1.5 30B (`muse-glimmer`, Q4_K + DFlash-2) on `1×`, `2×`, `4×` RTX 3090 CUDA (`TP=1|2|4`)

Measured on RTX 3090 (`sm_86`, PCIe only, no NVLink/P2P) with the Q4_K target and DFlash-2 block 16. The GPU ordinals were `5` for TP=1, `3,4` for TP=2 and `3,4,5,6` for TP=4. Verification and M=1 timings average ten warmed CUDA graph calls without a drafter. `pp512` reports the median of five runs on the same synthetic 512-token prompt, resetting the context between runs and checking the greedy next token. DFlash throughput and time to first token are medians of three separate process runs per TP size using the code prompt below. Throughput excludes prefill and the first token, so `n-gen=512` counts 511 timed tokens.

The tiled Q4_K kernels keep codes packed through the shared-memory load. In the Muse INT4 export many matrices repeat the same scale/minimum pair across all eight 32-weight subgroups of each block. The loader validates **every** header in an immutable matrix before replacing its 16-byte headers with 4-byte words on GPU. These encode the exact FP16 scale bits relative to a matrix base, the exact FP16 minimum-scale bits and the odd minimum multiplier. This reduces each qualifying block from 144 to 132 bytes without rounding weights. Other matrices and the mutable shortlist retain full headers. The GGUF and `.qsc` formats are unchanged.

Verification now reads K and V split planes together, writes adjacent FP32 attention outputs in pairs and uses a dedicated merge for 16 attention splits and two gate planes. A lower occupancy requirement keeps the attention accumulators in registers. The drafter retains small top-K partitions in registers and resolves ties by column index. For `M ≤ 16`, one grid handles Q/gate/K/V and another handles FFN gate/up. Attention and SwiGLU consume split-K planes in order without separate reduction launches. On `sm_86`, prefill uses the 64×128 kernel matching the header format for projections with a multiple of 128 output channels. It prefetches K tiles into registers, applies the two nibbles of each packed weight in sequence, and retains the original split-K partitions. Other shapes and architectures use the general 128×128 kernels. The PCIe bulk path packs block-scaled FP8 and polls peer flags in parallel; small transfers retain BF16.

For TP prefills of at least 256 tokens per chunk, the attention output and FFN down projections overlap with PCIe transfers. Separate CUDA streams run projection, send and receive. While the final slice arrives, the compute stream normalizes earlier rows. A 512-token chunk uses three slices; TP=2 uses two below 448 tokens. The serial path remains in use when a slice would fall below the DMA threshold. Slicing preserves the full projection's split-K partitions, FP8 block boundaries and peer summation order.

| Config | Verify M=16 | Decode M=1 | Prefill `pp512` | 40-token prompt to first token | DFlash-2 `n-gen=512` | VRAM/rank (`ctx=8192`, draft) |
|---|---:|---:|---:|---:|---:|---:|
| **1× RTX 3090 (`TP=1`)** | **19.49 ms** | 19.34 ms (51.7 tok/s) | **1,604.4 tok/s** | **51.0 ms** | **394.43 tok/s** (9.12 tok/step) | 17.88 GiB |
| **2× RTX 3090 (`TP=2`)** | **15.52 ms** | 11.94 ms (83.8 tok/s) | **2,571.5 tok/s** | **40.0 ms** | **502.43 tok/s** (9.66 tok/step) | 11.74 / 7.37 GiB |
| **4× RTX 3090 (`TP=4`)** | **13.17 ms** | 8.34 ms (120.0 tok/s) | **2,825.9 tok/s** | **35.6 ms** | **530.07 tok/s** (9.12 tok/step) | 8.51 / 4.14 / 3.83 / 3.83 GiB |

**Multi-GPU tree verification:** TP=2 measured **502.43 / 505.56 / 502.38 tok/s**, up 13.9% from 441.13 with the previous chain. Rounds fell from 61 to 53 (784 drafted, 459 accepted). TP=4 measured **530.07 / 536.17 / 524.04 tok/s**, up 12.1% from 472.79. Rounds fell from 64 to 56 (822 drafted, 455 accepted). These gains came primarily from verifying fewer blocks, not faster individual passes. The larger shortlist costs about 0.26 GiB extra on rank zero. PP512 was slightly lower than the previous 2,593.5 / 2,857.0 tok/s at TP=2/4.

**TP=1:** GPU 5 (350 W power limit) measured 394.16 / 394.43 / 394.79 tok/s. GPU 2 (420 W power limit, PCIe x8) measured 402.39 / 400.68 / 402.69 tok/s, median **402.39 tok/s** with 45.8 ms median time to first token. Both still took 56 rounds, essentially unchanged from previous medians of 394.50 and 402.69. The power limits were already set on this host; they were not changed for benchmarking. Use `tp=1; devices=2` below for the 420 W placement.

On `sm_86` the drafter ranks alternate continuations from a 102,400-row shortlist by cumulative log probability (inverse temperature 0.55 at TP=1, 0.575 at TP=2/4, for ranking only). A single target pass verifies the anchor and up to 15 tree nodes. Each node sees only its ancestors and the shared prefix; RoPE uses tree depth. Rank zero sends the parent indices to all workers. With TP=4, a warp handles two queries with different ancestor masks because the KV heads are replicated. Every GPU compacts its own KV cache along the same accepted path; only rank zero gathers the hidden-state taps. `LUNATIC_GLIMMER_TREE=0` restores the 65,536-row linear chain at any TP size.

Short blocks now upload packed GGUF embeddings (59,904 rather than 425,984 bytes for 16 rows) and expand them on GPU. On TP=1 the residual kernel adds the two FP32 projection planes directly before RMS normalization. Weight precision is unchanged. The compact headers reduced TP=1 memory use by 1.32 GiB with the same shortlist.

**Output checks:** On TP=1 all 512 token IDs matched both the previous DFlash chain and greedy M=1 on this prompt. The real-model test also compares logits for branched vs. contiguous paths at position zero, checks that changing siblings cannot influence the selected path, and verifies KV and tap compaction across a sliding-window wrap. This is not a general guarantee of identical outputs: changing the proposal sequence can change verification block boundaries and floating-point reductions. All 512 token IDs also matched the previous linear chain within each TP=2 and TP=4 configuration on this prompt. Those chains first differed from their own M=1 generations at tokens 37 and 54 respectively. A separate multi-GPU test compares a branched block against a contiguous block at position zero, then checks the full next-token logits after compacting all ranks and replaying CUDA graphs.

**Prompt sensitivity:** Separate TP=1 spot checks on GPU 5 with 512 generated tokens each measured 311.85 tok/s for a Python linked list, 368.24 for a Python LRU cache, 214.90 for Rust quicksort and 157.48 for a sky-color explanation. All token IDs matched the previous tree implementation on each prompt. In a separate comparison on those four prompts, TP=2 verification rounds fell from 90/73/110/176 (chain) to 69/61/93/136 (tree). TP=4 went from 94/67/100/185 to 75/70/91/137, including a regression on LRU. Tree and chain generated different token sequences on these prompts at both TP sizes, so these are not same-output speedups.

The 6,656-channel residual kernel loads residuals and both sets of norm weights before writing the row. Its two RMS reductions use separate shared-memory slots. A single warp reduction computes both 16-element Q8 sums without changing quantization. Before this change M=1 decode ran at 46.3 / 73.9 / 105.3 tok/s and the same DFlash prompt at 270.47 / 303.09 / 365.51 tok/s. PP512 changed by about 1% or less.

Before the 64×128 kernel, `pp512` was 1,419.1 / 2,107.6 / 2,341.2 tok/s and first-token latency was 93.4 / 63.3 / 50.8 ms on the same devices. The new tile reduces padding for short prompts: the 40-token prompt needs 64 rather than 128 rows.

With the new tile but before PCIe overlap, the previous PP512 measurements were 1,590.7 / 2,320.9 / 2,531.8 tok/s. In a separate three-trial check returning full last-token logits, the median time at 512 tokens fell from 223.85 to 201.02 ms (TP=2) and 206.01 to 180.94 ms (TP=4). At 1,024 tokens it fell from 447.28 to 402.40 ms and 410.89 to 360.84 ms, respectively. Within each TP configuration the logits matched the serial implementation byte-for-byte at 255, 256, 257, 320, 384, 447, 512, 1,024 and 1,301 tokens.

Before grouped projections and PCIe selection changes, the same host decoded at **244.18 / 281.51 / 324.36 tok/s** (`n-gen=512`). Its TP=4 set (`0,1,3,4`) included an x8 link. Keeping those same devices after the kernel changes gave **344.92 tok/s**. Linux auto-selection now prefers wider negotiated links for non-P2P pairs. Explicit ordinals still override this choice. All three TP configurations matched sequential argmax on the 16-token `--gpu-parity` block. This is a spot check, not a guarantee of identical outputs across different TP configurations.

Build from the checkout and install the sibling drafter as in the [RTX 3090 recipe](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md). Change `tp` and `devices` together for each row:

```bash
tp=4; devices=3,4,5,6
model=models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
prompt='Write a complete Python implementation of a binary search tree with insert, delete, search, and in-order traversal methods. Include type hints and docstrings. Then explain the time complexity of each operation.'
args=(--model "$model" --tp "$tp" --devices "$devices" --ctx 8192 --chunk 512)
./target/release/perf_glimmer "${args[@]}" --no-draft --gpu-parity --bench-verify --pp 512 --iters 5 --n-gen 0
for trial in 1 2 3; do
  ./target/release/perf_glimmer "${args[@]}" --prompt "$prompt" --n-gen 512
done
```

For context, LocalMaxxing reports **162.2 / 126.5 tok/s** decode and **2,172.7 / 2,059.6 tok/s** prefill for single-3090 **muse-inference 0.1.0rc5** (`cuda-int4-text`, bundled DFlash-2, reasoning-v1 / code-v1). Those workloads differ from the code prompt and synthetic prefill here, so these numbers do not establish a head-to-head speedup.

### 3a.1 Muse Glimmer 1.5 30B `Q8_0` on `2×` / `4×` RTX 3090 (`TP=2|4`, canonical-weight Split-K)

`unsloth/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-Q8_0.gguf` (`27.6 GiB` of weights) needs `--tp 2` or `--tp 4` on 24 GiB cards. It is a canonical `Q8_0` checkpoint, so it never enters the tiled `Q4_K` kernels: `M = 1` uses `qsc_gemv_q8_m1_cs`, verify uses `qsc_gemm_imma32_q8_m{8,16}_tc`, prefill uses `qsc_gemm_imma32_q8_{64x128,128x128}`. Two changes make that path fast on `sm_86`:

1. **Q8 `BK=256` tensor-core tiles.** `qsc_gemm_imma32_coal_m_impl` now uses the full 256-weight superblock for `QSC_FMT_Q8` at `MAX_M <= 16` (`USE_BK256`); other formats and the `m=32` kernel are unchanged. This lifts the split-free `M=16` large-projection kernels: `6656x6656` `0.086 → 0.079 ms`, `9984x6656` `0.113 → 0.098 ms`.
2. **Deterministic Split-K only on narrow projections.** `GlimmerRank::canonical_verify_split` splits the attention Q/K/V matrices (rows `<= 4096`) with `QscLinear::launch_verify_splitk` (`mode >> 16` FP32 partial planes + `qsc_splitk_reduce_f32`) while the split-free grid is small; the wide `attn_output` / FFN projections stay on the split-free kernel, which avoids near-tie argmax flips (`16/16` `verify_block16` on both TP sizes). `canonical_prefill_split` mirrors the tiled prefill Split-K plan for `m > 16`. A/B switches: `LUNATIC_GLIMMER_VERIFY_SPLIT=0`, `LUNATIC_GLIMMER_PREFILL_SPLIT=0`, `LUNATIC_GLIMMER_M1_SPLIT=0`.

| `Q8_0` shape (TP=2 unless noted) | before | after | note |
|---|---:|---:|---|
| verify `attn_q`/`attn_gate` `2048×6656` (M=16) | `0.061 ms` | **`0.026 ms`** | split4 |
| verify `attn_q`/`attn_gate` `1024×6656` (TP=4) | `0.057 ms` | **`0.017 ms`** | split8 |
| verify `attn_k`/`attn_v` `128×6656` | `0.031 ms` | **`0.008 ms`** | split32 |
| verify wide `6656×6656` / `9984×6656` (M=16) | `0.086 / 0.113 ms` | **`0.079 / 0.098 ms`** | split-free, `BK=256` |

End-to-end on the same host (`ctx 8192`, `chunk 512`, `FP16` KV, 512-token BST prompt that generates exactly 511 tokens with the `Q8_0` drafter, `perf_glimmer`):

| Config | Metric | Q8 first bring-up | Current | Change |
|---|---|---:|---:|---:|
| `TP=2` | `verify_block16` (M=16) | `34.75 ms` | **`28.33 ms`** | **1.23×** |
| `TP=2` | `PP512` | `2,480 tok/s` | `2,487 tok/s` | ~1.0× |
| `TP=2` | Decode `M=1` | `51.2 tok/s` | `51.5 tok/s` | ~1.0× |
| `TP=2` | DFlash-2 `n-gen=512` | `217.7 tok/s` (`2.35 s`) | **`255.9 tok/s`** (`2.00 s`) | **1.18×** |
| `TP=4` | `verify_block16` (M=16) | `27.31 ms` | **`24.15 ms`** | **1.13×** |
| `TP=4` | `PP512` | `1,736 tok/s` | `1,734 tok/s` | ~1.0× |
| `TP=4` | Decode `M=1` | `81.6 tok/s` | `82.1 tok/s` | ~1.0× |
| `TP=4` | DFlash-2 `n-gen=512` | `236.9 tok/s` (`2.16 s`) | **`308.8 tok/s`** (`1.65 s`) | **1.30×** |

`verify_block16` is per target-verify round; end-to-end DFlash includes draft/accept-length differences from FP reordering, so its speedups need not equal the per-round ratio. VRAM is `13.74 GiB/rank` at `TP=2` (`+4.81 GiB` draft/shortlist on rank 0) and `7.81 / 7.20 / 7.20 / 7.20 GiB` at `TP=4`. **Drafter on `sm_86`:** `DFlashCuda` (the drafter of the tiled engines) used to load every NVFP4 drafter weight without its per-tensor `.scale` — the GGUFs name it after the stem (`blk.0.attn_q.scale`, `fc.scale`) while the lookup built `{name}.scale` — so `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` proposed token 0 for every slot (`1.03 tok/step`). With the stem-named lookup fixed, all three drafters accept alike on the `Q4_K` target at `TP=2` (511-token BST prompt): **Q4_K `9.66 tok/step` / `491 tok/s`**, **Q8_0 `9.12 tok/step` / `400 tok/s`**, **NVFP4 `8.96 tok/step` / `331 tok/s`** (the NVFP4 drafter runs the generic `IMMA` kernels on Ampere, the tiled Q4_K drafter the dedicated ones). A drafter that is not a Q4_K export must be passed with `--draft` (`discover_glimmer_dflash` only auto-discovers a drafter containing a `Q4_K` tensor). Tests: `qsc_parity::qsc_coal_m_splitk_parity_and_determinism` (7 formats × `m = 4/5/7/8/9/16` × `split = 2/4/7`, deterministic and within `1e-4` of the split-free launch), `GLIMMER_TOY_Q8=1 glimmer_toy_parity` (covers `m = 1/4/15/16/17/32/63/64/65/129`), `glimmer_smoke::glimmer_q8_verify_splitk_bench` and `glimmer_q8_m1_splitk_bench` (`--ignored`), and `tp_tree_gather` at `TP=2/4` on the real `Q8_0` checkpoint. Recipe: [recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md#q8_0-on-2--4-rtx-3090-tp--2--tp--4).

### 3a.2 Muse Glimmer 1.5 30B `T > 0` Depth-Seeded Tree-16 & `Q8_0`-KV Tree Compaction on RTX 3090 (`sm_86`)

Measured on the same RTX 3090 (`sm_86`) host (`ctx=4096`, `n-gen=256`, `T=0.7, top_k=40, top_p=0.9, seed=42` for `Q4_K`; `T=0.0` & `T=0.6` for `NVFP4`). Previously `GlimmerQ4kCuda`/`TpNGlimmer` bypassed DFlash-2 whenever `T > 0` (falling back to plain `M=1` host-sampled decode at `50.7 / 58.6 tok/s`) and `GlimmerCuda` disabled tree verification on `sm_86` and `Q8_0` global KV. Now:

- **`GlimmerQ4kCuda` (`TP=1`)** CUDA-graphs `GlimmerHead::AllLogits`, applies `logit_scale` + `final_logit_softcapping` in place (`gl_logit_softcap_argmax`), and samples all rows on GPU via depth-seeded `ink2_sample_rows_f32` (reading back only 64 B of `u32` token IDs).
- **`TpNGlimmer` (`TP=2|4`)** scales/softcaps each rank's vocab shard in VRAM, DMAs shards to a pinned `HostMappedBuffer` in parallel, gathers them into a `12.9 MiB` device buffer on rank 0, and runs `ink2_sample_rows_f32` on GPU 0 (~1.2 ms vs ~20 ms CPU sampling).
- **`GlimmerCuda` (`sm_86`, NVFP4 / vision / `--slots > 1`)** unlocks Tree-16 (greedy, sampled, and batched) on `sm_86` with race-free `uint2` (`34`-u32/head) `Q8_0` global KV compaction in `gl_commit_path` and `gl_commit_path_paged_batched` (`f0 = 1.0`).
- **Edge calibration (`df_selector_tree`, `LUNATIC_GLIMMER_TREE_{BETA0,BETA_DEEP,GAMMA,TEMP}`):** defaults remain `beta=1.0`, `inv_temp=0.55/0.575`; A/B on real `Q4_K` showed `beta=1.0, inv_temp=0.55` beats `beta=0.5, tau=1.5` (`inv_temp=0.667`) on prose (`162.2` vs `124.0` greedy; `144.0` vs `106.4` sampled), JSON (`256.3` vs `250.2`; `260.4` vs `254.1`), and math (`380.0` vs `367.3`), while `beta=0.5, tau=1.5` leads on code (`203.9` vs `190.2` greedy; `192.1` vs `173.9` sampled).

| Engine / Config (`256` out tok, `ctx=4096`) | Old RTX 3090 baseline | Chain (`TREE=0`) | **New `Tree-16`** | Gain vs old |
|---|---:|---:|---:|---:|
| **`Q4_K` `TP=1` `T=0.7`** (Prose / Code / JSON / Math) | `50.7 / 50.7 / 50.7 / 50.5` | `86.1 / 137.8 / 234.0 / 284.7` | **`144.0 / 173.9 / 260.4 / 365.8 tok/s`** | **2.84×–7.24×** |
| **`Q4_K` `TP=2` `T=0.7`** (Prose / Code / JSON / Math) | `58.8 / 58.7 / 58.4 / 58.5` | `230.6 / 155.6 / 249.2 / 339.7` | **`267.4 / 200.2 / 284.7 / 419.2 tok/s`** | **3.41×–7.16×** |
| **`Q4_K` `TP=4` `T=0.7`** (Prose / Code / JSON / Math) | — | — | **`144.9 / 163.4 / 271.8 / 371.1 tok/s`** | — |
| **`NVFP4` `TP=1` `Q8_0` KV** Greedy (Prose / Code) | `16.6 / 27.5` *(chain)* | `16.6 / 27.5` | **`22.1 / 33.2 tok/s`** | **+33.0% / +20.8%** |
| **`NVFP4` `TP=1` `Q8_0` KV** `T=0.6` (Prose / Code) | `16.5 / 30.8` *(chain)* | `16.5 / 30.8` | **`20.4 / 36.4 tok/s`** | **+23.6% / +18.3%** |

Seeded `T=0.7` replay determinism is exact on both `TP=1` and `TP=2`. Design & details: [`docs/superpowers/specs/2026-12-28-glimmer-rtx3090-sampled-tree-and-q8-kv-compaction.md`](./superpowers/specs/2026-12-28-glimmer-rtx3090-sampled-tree-and-q8-kv-compaction.md).

### 3b. Hybrid Multi-GPU `PP × TP` (`4×`–`8×` RTX 3090) & Qwen3.8-Flash-Next (`Q8_0`, 180B / 6B Active, `256K` Context)

Native zero-`NCCL` hybrid Pipeline-Parallel × Tensor-Parallel (`--pp 2..8 --tp 1..2`) scales `Qwen4` and `Qwen3.8-Flash-Next` linearly across PCIe-only clusters using lock-free dual-ring coherent Copy-Engine DMA `PpLink` + graphed decode handoffs, weighted MTP stage partitioning (`16/17/15+MTP` on `6× 3090`, `12/13/12/11+MTP` on `8× 3090`), lifetime-aliased `Q4Scratch` pools (auto `chunk=1024` @ `256K` on `6× 3090`, `chunk=2048` on `7× 3090`), direct `cp.async.cg` `Q8_0` + L2-co-resident MoE `IMMA32` grids (`-33.8%` MoE prefill), full-rate `142 TFLOPS` `HMMA.16816.F16.F16` QSA indexers (`4.04×` faster `250K` decode `qsa_idx_sc`, `-38.7%` prefill `qsa_idx_sc`), 2-pass SMEM-cached `q4_qsa_idx_topk_fp16` (`-40%`), 4×-MLP burst KV sparse attention (`-36.2%` `qsa_attn`), 512-thread 4-stream-parallel `q4_hc_up_mix_q8_lr320` + BF16 `d_xn` `q4_hc_gate_mix_q8_v4`, zero-sync register-resident `inter=320` `Q8_0` MoE `w2`, per-rank parallel weight loading (`~64 s` for 125 GiB), adaptive `k ∈ {1,2,3}` MTP + suffix-automaton `k=3` verification, and async `ple_stream` distributed `VramSharded` PLE (`PpPleComm`). On live **`unsloth/Qwen3.8-Flash-Next-Q8_0`** (`180B / 6B` active + external `Q8_0` MTP, **`ctx = 262,144`**): **`6×` RTX 3090 (`PP=3 × TP=2`)** reaches **`118.5 t/s` plain / `226.5–228.6 t/s` 1024-tok code / `193.2 t/s` prose / `180.0 t/s` sampled (`temp=0.7`) / `196.5 t/s` @ `88K` / `196.1 t/s` @ `220K` / `9,535–9,617 tok/s` full `250K` prefill (`25.99–26.22 s`, +53.0%!) / `207.1 t/s` depth decode @ `250K` context** (`250K` NIAH PASS, `63.6–66.9 ms` Turn-2 cached TTFT, `23.22 GiB/card`), while **`7×` RTX 3090 (`PP=7 × TP=1`, `chunk=2048`)** hits **`15,526 tok/s` full `250K` prefill (`16.10 s`, +26.0%!, `250K` NIAH PASS, `84.9–86.1 ms` Turn-2 TTFT, `133–140 t/s` depth decode, `20.62 GiB/card`)**. On `Qwen4-35B-A3B` `125K` NIAH, `4×` RTX 3090 hits **`17,292–17,457 tok/s` (`7.16 s`, `91.1%` linear scaling over `1×`)** at `PP=4 × TP=1` and **`11,479 tok/s` / `286.1 t/s` depth MTP decode** at `PP=2 × TP=2` (`+89.1%` via async `ple_stream`); `6×` (`PP=3 × TP=2`) hits **`15,349 tok/s` (`8.14 s`) / `297.6 t/s` depth MTP decode**. See [`recipes/qwen38-flash-next/qwen38-flash-next-8x-rtx3090.md`](../recipes/qwen38-flash-next/qwen38-flash-next-8x-rtx3090.md) and [`docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md`](./superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md).

### 3c. Qwen4-35B-A3B `Q8_0` on `2×` (`--tp 2`) & `4×` RTX 3090 (`--tp 4`, `--pp 2 --tp 2`, `--pp 4 --tp 1`)

Measured on the same AMD EPYC 7262 + RTX 3090 PCIe host (`driver 620.70.10`, CUDA `13.5`) with `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0` (`38,232,743,776` B trunk shard-1 + `21,760,487,616` B shard-2 PLE table = `56.4B` params) plus optional block-8 `dflash-Qwen4-35B-A3B-Q8_0.gguf`. At `TP=2` the `20.27 GiB` `Q8_0` PLE cannot be VRAM-sharded on 24 GiB cards, so it stays host-paged with an async BF16 row cache (`HostPread`, `0 GiB` VRAM); on four GPUs (`--tp 4` native 4-way TP or `PP × TP`) the auto selector turns on 4-way `VramSharded` PLE (`~5.07 GiB`/card). Native `TP=4` activates all four cards' `936 GB/s` GDDR6X buses simultaneously (`3.74 TB/s` aggregate) with 2-way KV head replication (`[0,0,1,1]`), 4-way GDN/MoE/vocab/MTP sharding, `Q8P` 4-rank screened argmax, 512-thread Hyper-Connection `M=1..8` projections, and 2-stage GPU Reduce-Scatter + All-Gather `HostDmaFp8` prefill AllReduce (`-50%` PCIe RX traffic). `Q8_0` KV is selected automatically above `ctx = 8192`. Greedy `M=1` output matches upstream `llama.cpp` `24/24` across `TP=2`, `TP=4`, and `PP×TP`, and `blk.40` MTP (`--n-draft 2`) matches plain greedy `24/24` on the short fixture across both `TP=2` and `TP=4`.

| GPUs | Engine / PLE Mode | `pp512` | `pp2048` | Plain (`m=1`) | MTP (`nd=2`) / `DFlash 2` (`B=8`) | `125K` Sparse-QSA NIAH & Turn-2 Prefix Cache | PPL (`README.md` 1400 tok) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| **2× 3090** (`TP=2`) | **`lunatic-local` CUDA (`Q8_0`, `HostPread` PLE)** | **6,211.8 t/s** | **7,961.5 t/s** | **215.5–224.3 t/s** | **309.2–318.0 t/s** *(MTP)* · **397.4 / 512.7 / 578.1 t/s** *(DF2 math/code/JSON)* | **PASS** (`582139`, **6,912 t/s** cold [`18.09 s`], **300.8 t/s** T2 depth decode, **34.6 ms** TTFT) | **4.8156** | **19.08 GiB** (`19.80` @ 128K; `19.44` w/ DF2) |
| **4× 3090** (`TP=4`) | **`lunatic-local` CUDA (`Q8_0`, `VramSharded` PLE)** | **6,764.7 t/s** | **8,535.0 t/s** | **281.7–284.4 t/s** | **391.7–394.1 t/s** *(MTP)* · **562.6 / 626.9 / 781.7 t/s** *(DF2 math/code/JSON; `515.9 t/s` HTTP e2e)* | **PASS** (`582139`, **7,108 t/s** cold [`17.59 s`], **334.5 t/s** T2 depth decode, **31.9 ms** TTFT) | **4.8204** | **15.28 GiB** (`16.02` @ 128K; `15.91` w/ DF2) |
| **4× 3090** (`PP=2×TP=2`) | **`lunatic-local` CUDA (`Q8_0`, `VramSharded` PLE)** | **5,812.0 t/s** | **8,590.0 t/s** | **214.3 t/s** | **355.0 t/s** (`chunk=1024`) | **PASS** (`582139`, **11,192 t/s** cold [`11.17 s`], **336.9 t/s** depth decode, **31.2 ms** TTFT, turn-2 `274.0 t/s`) | — | **14.59 GiB** (`14.96` @ 128K) |
| **4× 3090** (`PP=4×TP=1`) | **`lunatic-local` CUDA (`Q8_0`, `VramSharded` PLE)** | **5,031.3 t/s** | **9,031.5 t/s** | **163.1 t/s** | **241.7 t/s** (`chunk=1024`) | **PASS** (`582139`, **17,644 t/s** cold [`7.08 s`], **268.6 t/s** depth decode, **36.5 ms** TTFT, turn-2 `256.1 t/s`) | **4.8505** | **14.80 GiB** (`15.22` @ 128K) |
| **2× 3090** (`PP=2×TP=1`) | **`lunatic-local` CUDA (`Q8_0`, `HostPread` PLE)** | — | — | — | — | — | **4.8505** | **18.44 GiB** (`chunk=1024`) |

*Same-host reference:* `UD-IQ4_XS` at `2× 3090 TP=2` measures **PPL 4.9145** (`16.15 GiB`/card), vs **`4.8156–4.8204`** on `Q8_0`. `TP=1` is not possible for `Q8_0` (`cuMemAlloc_v2: CUDA_ERROR_OUT_OF_MEMORY` on a 24 GiB card). See [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md#4-q8_0-trunk-on-2--4-rtx-3090`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md) and [`docs/superpowers/specs/2026-12-23-qwen4-q8-tp2-tp4-rtx3090-design.md`](./superpowers/specs/2026-12-23-qwen4-q8-tp2-tp4-rtx3090-design.md).

### 4. RecursiveSI Flint v1.1 (`flint`, 39.8B / 2.5B active NVFP4 MoE, SWA-513 + Global NoPE + `attn_sinks`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host on `ggml-org/Flint-v1.1-GGUF:Flint-v1.1-NVFP4.gguf` against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`). Portable pinned-host `token_embd` + `Q8_0` KV keeps the full 39.8B NVFP4 model + **128K context** inside a single 24 GB RTX 3090 (`22.83 GiB`), while lossless W4A8 `IMMA32` NVFP4 dense + warp-shuffle `SHFL.IDX` `HMMA.16816.F32.BF16` `BK=64` MoE prefill, 8-warp `exp2f` FlashAttention-2 prefill, and full-duplex 4-slice Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` PCIe AllReduce outperform `llama.cpp` (`cuBLAS`) by **`+26%`–`+41%` on `pp4096` and `+50%`–`+67%` on decode with zero `cuBLAS`**. See [`recipes/flint-v1.1/flint-v1.1-rtx3090.md`](../recipes/flint-v1.1/flint-v1.1-rtx3090.md).

| GPUs | Engine / Mode | `pp512` | `pp4096` | `tg` Short | `tg128 @ 512` | `tg128 @ 4096` | `64K / 128K` NIAH & Turn-2 Prefix Cache | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`flint` NVFP4)** | **4,833.2 t/s** | **6,492.6 t/s** *(**+41.2%**!)* | **234.33 t/s** *(4.27 ms/tok, **+49.9%**)* | **219.79 t/s** | **196.50 t/s** | **64K PASS** (`72.2 t/s`) & **128K PASS** (`44.6 t/s`, `22.83 GiB`); Turn-2 `4K` **58.7 ms** (**24.1×** TTFT) | **21.30 GiB** *(22.83 @ 128K)* |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench`) | 4,836.0 t/s | 4,597.0 t/s | 156.32 t/s | — | — | — | 21.07 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8)** | **5,626.1 t/s** *(**+18.7%**!)* | **7,849.3 t/s** *(**+26.0%**!)* | **260.59 t/s** *(3.84 ms/tok, **+67.3%**)* | **239.42 t/s** | **215.81 t/s** | **128K PASS** (`978.1 t/s` pf, `47.8 t/s` dec); Turn-2 `4K` **52.6 ms** (**34.3×** TTFT, `48/48` exact) | **10.79 GiB** *(11.52 @ 128K)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 4,738.2 t/s | 6,228.5 t/s | *`-sm row` fails to load* | 155.79 t/s *(0% scaling)* | — | — | ~11.0 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `11,361 MiB / card` @ `ctx=32K`): `/v1/chat/completions` (greedy + sampled + SSE early disconnect recovery), `/v1/messages` (`"Red Planet?" -> "Mars"`), `/v1/decisions` (`3` Qs in **`328.5 ms`**, `65.5%` shared-state prefix cache hit, `is_billing=0.9967`, `team=billing 0.9999`), and `/v1/systemone` (`3` Qs in **`329.1 ms`**, `team=engineering 0.9992`).

### 5. Qwen3.5-27B / Qwen3.8-27B (`qwen35`, 26.9B Dense/GDN Hybrid, `IQ4_XS`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host on `unsloth/Qwen3.5-27B-GGUF:Qwen3.5-27B-IQ4_XS.gguf` (`13.94 GiB`) against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -ngl 99 -fa 1`). Full-rate `284 TOPS` magic-seeded `BK=128` `IMMA.16832.S32.S8` prefill, two-pass `C = 32` WY Tensor-Core GDN (`q4_gdn_wy32_{prep,scan}`), 4-`PRMT` `IQ4_NL`, `Q6KP` bit-plane screened exact `lm_head`, fused `M = 1` GDN + `1024`-thread RMSNorm, and full-duplex 4-slice Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` write-combined `HostMappedPush` PCIe AllReduce **beat `llama.cpp` on decode across both `1×` (`52.94` vs `51.22 t/s`, `+3.4%`) and `2×` (`84.79` vs `51.39 t/s`, `+65.0%`) as well as `2×` `pp512` (`2,301` vs `1,907 t/s`, `+20.6%`)**, fitting `64K` NIAH in `17.09 GiB` (`1× 3090`) and `128K` multi-turn NIAH in `9.88 GiB / card` (`2× 3090`, `122.6×` faster Turn-2 prefix cache!) while `llama.cpp -sm row` fails to load. See [`recipes/qwen35-27b/qwen35-27b-rtx3090.md`](../recipes/qwen35-27b/qwen35-27b-rtx3090.md).

| GPUs | Engine / Mode | `pp512` | `pp2048` | `tg` Short | `tg128 @ 512` | `tg128 @ 2048` | Long-Context NIAH & Turn-2 Prefix Cache | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`qwen35`, `BK=128 IMMA` + `WY32` + `Q6KP`)** | **1,734.8 t/s** | **1,773.7 t/s** | **52.94 t/s** *(18.89 ms/tok, **+3.4%**!)* | **52.45 t/s** | **51.10 t/s** | **64K PASS** (`52.6K` tok, `"COBALT-7391-QUARTZ"` + `"8842"`, `17.09 GiB`, auto `Q8_0` KV) | **15.46 GiB** *(17.09 @ 64K)* |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench`) | 1,909.6 t/s | 1,886.9 t/s | 51.22 t/s | — | — | — | ~15.4 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush WC` + 4-Slice DMA FP8 + `Q6KP`)** | **2,300.8 t/s** *(**+20.6%**!)* | **2,557.8 t/s** | **84.79 t/s** *(11.79 ms/tok, **+65.0%**!)* | **83.34 t/s** | **80.54 t/s** | **128K PASS** (`94.6K` tok `"AMBER-4082-NOVA"`; Turn-2 `"5519"` **`1.44 s` = `122.6×` faster** via `Q35PrefixSlot`!) | **7.91 GiB** *(9.88 @ 128K)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 1,907.1 t/s | 2,665.1 t/s | *`-sm row` fails to load* | 51.39 t/s *(0% scaling)* | — | — | ~7.9 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `--ctx 131072`, `10,121 MiB / card` = `9.88 GiB / card`): `/v1/chat/completions`, `/v1/messages`, `/v1/decisions` (`3` Qs in **`611.0 ms`**, **`61.8%`** shared-state prefix cache hit, `disk_full=0.9881`, `action=clean_logs 0.9987`, `severity=0.9946`), and `/v1/systemone` (`2` Qs in **`536.2 ms`**, `sentiment=positive 0.9979`, `escalate=0.0161`).

### 6. Swift 1.5 Qwen3.8-27B (`qwen35`, `Q8_0` + MTP donor) & Long-Context `TP=2` on `2×` RTX 3090

[`ukisai/Swift-1.5-Qwen3.8-27b`](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27b) is a reasoning-efficient derivative of Qwen3.8-27B and runs on the native `qwen35` engine unchanged. Measured on `2× RTX 3090` (`TP=2`, PCIe `HostMappedPush`, driver `620.70.10`, CUDA `13.5`) with `ukisai/Swift-1.5-Qwen3.8-27B-GGUF:Swift-1.5-Qwen3.8-27B-Q8_0.gguf` (`29.05 GB`, `12.9 GiB` weights per rank) plus the `IQ3_S` `blk.64.nextn.*` donor extracted from `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` by `scripts/extract_mtp_gguf.py` (`359 MB`), FP16 KV (`Q35_KV_Q8=0`), MTP `n_draft = 1` (greedy parity `64/64` on all three `--verify-mtp-parity` prompts):

| `--ctx` / prompt | prefill (t/s) | decode (t/s) | ms / tok | MTP accept (tok / round) | VRAM / card | decode before this pass |
|---:|---:|---:|---:|---|---:|---:|
| `4K` / `19 tok` | — | **`78.9`** | `12.7` | `73.0%` (`1.73`) | `14.9 GiB` | `52.9` (plain `M=1`) |
| `32K` / `4,096 tok` | **`2,339`** | `49.0` (plain) | `20.4` | — | `14.8 GiB` | — |
| `32K` / `28,672 tok` | **`1,853`** | **`78.2`** | `12.8` | `100%` (`2.00`) | `15.9 GiB` | `36.5` (plain) |
| `64K` / `61,440 tok` | **`1,446`** | **`68.4`** | `14.6` | `100%` (`2.00`) | `16.9 GiB` | `43.1` (plain) |
| `128K` / `126,976 tok` | **`999`** | **`54.3`** | `18.4` | `100%` (`2.00`) | `19.1 GiB` | `17.4` (plain) |
| `128K` NIAH (`124,881 tok`, `"AMBER-QUARTZ-94812"`) | `1,008` | `53.4` | — | — | `19.1 GiB` | **PASS** |

- **Long-context decode attention:** the dense decode / MTP-draft attention now uses `q4_qsa_decode_gqa_part_v3` with a Split-K sized to ~`128` CTAs (`64` at `n_kv = 2` on `TP=2`) for `ctx >= 16K`; the former `16`-split `q4_qsa_decode_gqa_part` left `32` CTAs on an 82-SM GPU (`8.9 ms` of a `28 ms` token at `28K`). Plain `M=1` decode at `124K` context: `17.4 → 36.1 tok/s` (`14.3 → 32.8` with `Q8_0` KV). Qwen3.5-27B `IQ4_XS` `TP=2` at `28K`: `48.9 → 71.6 tok/s`; its `4K` recipe numbers are unchanged (`84.8 t/s` plain, `2,300 t/s` `pp512`).
- **Compact-IQ verify GEMVs:** `qsc_gemv_{iq3s,iq3xxs,iq2s,iq2xs,iq2xxs,q2k}_2r_m{1..4}_pf` extend the 2-row-per-warp `L2::256B` prefetch GEMV family to the `IQ3_*` / `IQ2_*` / `Q2_K` tensors of mixed-precision (`GSQ-RCO`) checkpoints. `Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp` at `TP=2`: MTP `M = 2` verify `18.5 → 15.6 ms`, greedy MTP decode `110 → 125–134 tok/s` (`87 t/s` plain); `TP=1` MTP `65.7 → 83.7 tok/s`.
- **Batched MTP KV priming:** prefill with MTP primes the `nextn` block once per chunk instead of once per token (`993 → 1,853 t/s` at `28K`), bit-identical to the serial path.
- **Multi-turn prefix cache on `TP=2`:** live `/v1/chat/completions` on a `14K`-token document: cold turn `9.3 s`, follow-up turn **`2.3 s`** (`13,312 / 14,043` prompt tokens cached, `~64 tok/s` end-to-end including TTFT), new conversation on the same document **`1.0 s`**; `32K` prefix test `99.9%` hit, `170 ms` cached TTFT (`91.5×` faster than cold).
- **Remaining headroom** (`28K`, `M=1`, per token): `qsc_gemv_q8_m1_cs` ×288 over `13.8 GB/rank` `15.6 ms` (~`886 GB/s` per rank, `~95%` of peak), `tp2_push_sum_bf16_fast` ×128 `2.0 ms`, attention + reduce `2.3 ms`, `q8p` LM head `0.4 ms`. Prefill per `1,024`-token chunk: `qsc_gemm_imma32_q8_128x128` `246 ms`, `q4_qsa_prefill_tc` `128 ms` (grows `O(n²)`), FP8 DMA AllReduce `107 ms`. PCIe AllReduce mode sweeps (`LUNATIC_TP_DMA_BF16`, `LUNATIC_TP_FP8_AR`, `LUNATIC_TP_NO_DMA`, chunk `512/2048`) did not beat the default 4-slice FP8 DMA pipe (`1,495 t/s` at `60K`).

Full recipe, checkpoint table, donor extraction and tuning knobs: [`recipes/qwen35-27b/swift-1.5-27b-tp2-rtx3090.md`](../recipes/qwen35-27b/swift-1.5-27b-tp2-rtx3090.md).

### 7. Native Speech-to-Text / ASR Audio Models on `1×` RTX 3090 (`sm_86`, `TP=1`, Zero `cuBLAS`)

Native zero-`cuBLAS` CUDA (`sm_86` + `sm_120a`) speech-to-text inference (`lunatic-local transcribe`, `lunatic-local serve` `/v1/audio/transcriptions`, `perf_cohere_asr`, `perf_nemotron_asr`, `perf_whisper`, `perf_nemotron_transcribe`) loads official HuggingFace `model.safetensors` and NVIDIA `nemotron_h_moe` + `pee` GGUF checkpoints directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, or `<enc>:<dec>`), automatic `.asrc` / `.qsc` caching, 128B-coalesced double-buffered `cp.async.cg` `HMMA.16816.F32.F16` encoder GEMMs, register-only-softmax Tensor-Core FlashAttention-2, Split-K FlashDecoding cross-attention (`5.2×` speedup on Whisper), register-resident Mamba-2 SSM + un-gated `ReLU^2` MoE (`188 tok/s` 30B-A4B decode!), pure `__dp4a` `L2::256B` decoder GEMVs with fused attention-to-`Q8_0` quantization, exact RNN-T frame word timestamps (Nemotron 0.6B), and full CUDA Graph capture (`STACK:0 LOCAL:0`, `0` `racecheck` hazards).

| Audio Model (`1×` RTX 3090, `TP=1`) | `--quant` | VRAM | `10.02 s` EN (`total` / RTFx) | `25.68 s` EN (`total` / RTFx) | All 28 Official FLEURS Clips (`488.4 s`, 14 Langs) | Recipe |
|---|---|---:|---:|---:|---|---|
| **Cohere Transcribe 2.0 Nano (0.45B)** | **`q4_0` / `q4_1`** | **413 / 438 MiB** | **17.52 / 17.70 ms** (**571.9× / 566.0×**) | **39.94 / 40.92 ms** (**642.9× / 627.6×**) | **`0.99–1.00 s`** (**492.7×** pooled); `q8_0`/`f16`: **28/28 exact** vs PyTorch FP32 (`0.00%` diff, **449.0×**!) | [`cohere-transcribe-2.0-rtx3090.md`](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md) |
| **Cohere Transcribe 2.0 Full (2.15B)** | **`q4_1` / `q8_0`** | **1.44 / 2.30 GiB** | **40.44 / 45.06 ms** (**247.8× / 222.4×**) | **81.30 / 87.73 ms** (**315.9× / 292.7×**) | **`2.07 s`** (**235.7×** pooled, `0.50%` diff); `q8_0`/`f16`: **27/28 exact** (`0.10%` diff, **217.6×**!) | [`cohere-transcribe-2.0-rtx3090.md`](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md) |
| **Nemotron 3.5 ASR Streaming (0.6B)** | **`q4_1` / `f16`** | **520 / 1,331 MiB** | **17.91 / 20.93 ms** (**559.6× / 478.8×**) | **35.93 / 40.19 ms** (**714.7× / 638.9×**) | **`0.75 s`** (**647.9×–650.2×** pooled in `q4_1`/`q4_0`; `0.88 s` / **554.2×** in `f16`) | [`nemotron-3.5-asr-rtx3090.md`](../recipes/nemotron-3.5-asr/nemotron-3.5-asr-rtx3090.md) |
| **Whisper Large v3 Turbo (0.81B)** | **`q4_1` / `q8_0`** | **729 / 1,058 MiB** | **60.03 / 63.40 ms** (**166.9× / 158.0×**) | **66.20 / 71.09 ms** (**387.9× / 361.3×**) | **`2.04 / 2.24 s`** (**239.1× / 218.5×** pooled); `q8_0`: **26/28 exact** vs `f16` (**2,850 tok/s** dec!) | [`whisper-v3-rtx3090.md`](../recipes/whisper-v3/whisper-v3-rtx3090.md) |
| **Whisper Large v3 (1.55B)** | **`q4_1` / `q8_0`** | **1.52 / 2.10 GiB** | **119.00 / 131.31 ms** (**84.2× / 76.3×**) | **161.09 / 193.63 ms** (**159.4× / 132.6×**) | **`5.97 / 6.69 s`** (**81.8× / 73.0×** pooled); `q8_0`: **27/28 exact** vs `f16` (**423 tok/s** dec!) | [`whisper-v3-rtx3090.md`](../recipes/whisper-v3/whisper-v3-rtx3090.md) |
| **Nemotron 3.5 Transcribe 30B-A4B** | **`IQ4_NL` + `F16` PEE** | **19.84 GiB** | **234.64 ms** (**42.7×**, DE→EN: **199.6 ms / 50.2×**) | **439.12 ms** (**58.5×**, **188 tok/s** dec!) | **`11.23 s`** (**43.5×** pooled, 40 langs + speech translation; 63L PEE enc in `8.3–16.6 ms`!) | [`nemotron-3.5-transcribe-rtx3090.md`](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rtx3090.md) |

### 7b. Native ASR, Diarisation, Translation & TTS on `1×` RTX 4090 (`sm_89`, Ada)

Measured on Ubuntu 22.04, `--release --locked --no-default-features --features cuda` (default dual-arch `sm_120a + sm_86` cubins; the 4090 loads the `sm_86` cubin through the same-major fallback), CUDA `13.1`, driver `620.73.04`, **`1× NVIDIA GeForce RTX 4090`** (`24 GB`, `450 W`, `sm_89`, `128 SMs`), i9-10900K host (20 threads). Audio clips are the official Cohere FLEURS test clips (`en_us-1671__row_000110` = `10.02 s`, `en_us-1852__row_000300` = `25.68 s`); `--warmup 1 --runs 5`, medians. First run on driver `610.57.04` measured the same within noise.

- **No native `sm_89` cubin needed:** a `CUDA_ARCHS=sm_89` build is within noise of the shipped `sm_86` fallback on every engine (Cohere Full `q8_0` `30.02` vs `29.82 ms`, Whisper v3 `q8_0` `101.68` vs `103.54 ms`, Nemotron Transcribe 30B `195.94` vs `195.16 ms`), so the release keeps the two-arch cubin set (`sm_120a` 37 MB + `sm_86` 27 MB). `0` `ptxas` spills in `asr_ops.cu` (73 kernels) and `tts_ops.cu` (50); pre-existing spills remain in `flint_ops.cu` (`fl_attn_prefill_tc` 16 B stack / 48 B spill) and `nemotron_h.cu` (`nh_moe_up_relu2c_{generic,nvfp4}_m1` 56 B / 88 B).
- **Optimisations landed from the 4090 runs:**
  - Whisper and Nemotron log-mel frontends now compute **4 frames per thread with lane-wise arrays** (bit-identical output per frame, `whisper_mel_*` / `nemotron35_mel` FNV hashes unchanged) and cap at 16 threads: Whisper 30 s mel `12.4 → 1.5 ms` (576-frame dynamic `5.2 → 0.57 ms`), Nemotron 30B mel for `10.02 s` audio `17.9 → 2.4 ms`. These were 28 % of Whisper Turbo and 15 % of 30B-A4B `DFlash-2` latency.
  - Whisper cross-attention `CROSS_ATTN_SPLITS` `8 → 16` (`7.94 → 5.23 µs/layer`, `−2 %` decode).
  - Qwen3-TTS `m = 1` GEMVs use split-K=2 (`tts_gemv_{q8_0,f16}_warp_sk`, 2 warps/row, 4 rows/block): Talker/Predictor `−1 to −3 %`.
  - Stream re-anchor fallback for estimated (Whisper) word timestamps (fixes `whisper-large-v3-turbo` streaming dropping words), and `proxy` diariser eligibility for `sm_89`.
- **Parity on the 4090:** Cohere 28-clip FLEURS transcripts vs the repo's PyTorch references: Full `q8_0` **27/28** exact (`0.13 %` word diff), Nano `q8_0` **27/28**, both `q4_1` **21/28** — identical counts to the RTX 3090 run. Whisper `no_speech_prob` vs `--device cpu`: `0.0273` vs `0.0263` (`jfk`), `0.7039` vs `0.7041` (5 s silence), `0.1193` vs `0.1191` (5 s room tone); `avg_logprob` within `0.02`, `compression_ratio` identical; the silence gate still fires at `--no-speech-threshold 0.65 --logprob-threshold -0.3`. Silero VAD v6.2.0 at `--vad-threshold 0.15 --vad-min-speech-ms 0 --vad-min-silence-ms 1000 --vad-pad-ms 400` returns `""` in `0` ASR ms for silence/room tone (VAD runs on CPU before `engines.lock()`).
- **Tests on `sm_89` (`LUNATIC_REQUIRE_GPU=1`):** `asr_cuda_parity` 8/8 (the `diar_qkv_rope` vs `nt_pee_qkv_norm_rope` test now tolerates the 1 f16 ULP that `ptxas` FMA-contraction ordering produces between the two kernels — 1 of 18,944 values), `nemotron3_diar_cuda` 9/9, `qwen3_tts_cuda` 4/4 (+5 micro-benches ignored), `lunatic-tts cuda_live` 3/3, `hunyuan_parity` 2/2, `hunyuan_q8p_parity` 1/1, `lunatic-asr live` 2/2 (`--features cuda,gpu`), `lunatic-local --lib` 123/123, `lunatic-asr stream` 11/11, `model --lib` 168/168.

**ASR** (`perf_cohere_asr`, `perf_whisper`, `perf_nemotron_asr`, `perf_nemotron_transcribe`):

| Model (`1×` RTX 4090) | `--quant` | `10.02 s` EN (`total` / RTFx) | `25.68 s` EN (`total` / RTFx) | RTX 3090 `10.02 s` |
|---|---|---:|---:|---:|
| Cohere Transcribe 2.0 Nano | `q4_1` / `q8_0` | **12.06 / 13.33 ms** (830.9× / 751.7×) | 22.69 / 25.22 ms (1131.6× / 1018.4×) | 17.70 / 19.68 ms |
| Cohere Transcribe 2.0 Full | `q4_1` / `q8_0` | **26.37 / 29.97 ms** (380.0× / 334.3×) | 47.59 / 51.78 ms (539.6× / 496.0×) | 40.44 / 45.06 ms |
| Whisper Large v3 Turbo | `q4_1` / `q8_0` / `f16` | **30.49 / 32.32 / 34.28 ms** (328.7× / 310.1× / 292.3×) | 35.33 / 38.48 / 42.96 ms (726.9× / 667.4× / 597.7×) | 60.03 / 63.40 ms |
| Whisper Large v3 | `q4_1` / `q8_0` / `f16` | **76.52 / 86.84 / 104.09 ms** (130.9× / 115.4× / 96.3×) | 110.44 / 136.05 / 168.60 ms (232.5× / 188.8× / 152.3×) | 119.00 / 131.31 ms |
| Nemotron 3.5 ASR Streaming 0.6B | `q4_1` / `q8_0` / `f16` | **10.56 / 10.67 / 10.54 ms** (949.3× / 938.8× / 950.8×) | 17.45 / 17.67 / 19.07 ms (1472.0× / 1453.5× / 1346.6×) | 17.91 / 20.93 (`q4_1`/`f16`) |

`WHISPER_DYNAMIC=1` (Turbo `q4_1`): `17.03 ms` (**588.4×**) at `10.02 s` (`576` frames) and `33.39 ms` (**769.1×**) at `25.68 s` (`1,344` frames). Whisper token decode: Large v3 `q8_0` **393–436 tok/s**, Turbo `q4_1` **3,403–3,992 tok/s**. Whisper encoder (`1500` frames): GEMM `18.3 ms` (98 TFLOPS q8), non-GEMM `4.1 ms` (`WHISP_PROFILE=1`).

**Nemotron 3.5 Transcribe 30B-A4B** (`IQ4_NL` + `F16` PEE, `19.84 GiB` VRAM; `NT_DEBUG=1` splits LLM prefill `4,390 tok/s` and decode **214 tok/s** on the 4090 vs `2,653 tok/s` / `188 tok/s` on the 3090 — the `dec=` column below is prefill+decode): plain `10.02 s` EN **178.12 ms** (**56.3×**), `25.68 s` EN **317.57 ms** (`80.9×`), `10.02 s` DE **210.06 ms** (`47.7×`), DE→EN **150.28 ms** (`66.7×`); with the `DFlash-2` `BF16` drafter (`20.97 GiB`): **102.55 ms** (`97.7×`, `26/45` accepted, `9.67 tok/rnd`), **196.89 ms** (`130.4×`), **145.51 ms** (`68.9×`), **139.66 ms** (`71.7×`). All 28 FLEURS clips (`488.4 s`): `8.56 s` plain (`57.0×` pooled) and `5.72 s` with `DFlash-2` (`85.4×` pooled). RTX 3090 baseline: `234.6 ms` plain, `164.3 ms` with `DFlash-2`, `11.23 s` pooled.

**Diarisation** (`nvidia/Nemotron-3-Diarization`): `97.6 s` 7-speaker demo clip `10.26 ms` (**9,513×** RTFx, 4 steps, 7 speakers), `99.67 min` tiled stress clip (`5,980 s`, 220 steps, 8 speakers) **660.4 ms** (**9,055×** RTFx; steps `567.0 ms`, mel `52.9 ms`); RTX 3090 was `20.4 ms` / `1.19 s`. `0.20–0.28 GiB` VRAM.

**Voice ID & Diarized Attribution** (`speechbrain/spkrec-ecapa-voxceleb`, `EcapaCuda` TF32 Tensor Cores + fused epilogues + factorized ASP + coalesced fbank + LRU CUDA Graphs, `230.3 MiB` VRAM, `0` `ptxas` spills): `1.5 s` **1.2 ms** (`1,286×` RT, `5.25×` vs baseline `6.3 ms`), `5 s` **1.8 ms** (`2,776×`), `15 s` **3.3 ms** (`4,545×`), `30 s` **4.9 ms** E2E / **3.84 ms** GPU compute (`4.09 ms` incl. H2D+D2H; `6,070×` RT, `3,770×` CPU), `45 s` **9.9 ms** (`4,533×`). End-to-end 7-speaker diarized attribution on the `97.6 s` demo: `voice_id_ms` **`16.8–18.0 ms`** (`3.0×` vs `53.0 ms` baseline; all 7 speakers `cosine ≥ 0.99999978` vs FP32); concurrent HTTP `/v1/audio/embeddings` (8 threads × 4 clips): **`301.2 req/s`** with `max_diff = 0.0`.

**Translation** (`tencent/Hy-MT3-1.8B-GGUF`, `perf_hy`): `Q4_K_M` **529.0 tok/s** plain M=1 (`1.89 ms/tok`), **1,483.6 tok/s** BurstEdit, `pp512` **35.2k tok/s**, NIAH 4K pass, prefix `99.4 %` hit and `5.4×` TTFT, `--parity` cos `0.999723`, `2.39 GiB` VRAM @ 8K; `Q8_0` **418.7 tok/s** plain, **1,210.1 tok/s** BurstEdit, `pp512` **36.9k tok/s**, cos `0.999763`, `3.00 GiB` VRAM. RTX 3090: `453 / 360 tok/s` plain, `1,019 / 932` BurstEdit, `16.3k / 19.1k` pp512.

**TTS** (`Qwen3-TTS-12Hz` CustomVoice, `voice=ryan`, `--chunk-frames 4`, warm `.ttsc`, 5 runs, greedy): `0.6B q8_0` TTFA `19.8–20.4 ms`, `"Hello there."` (27 frames) `110.9 ms` (`RTF 0.051`, `19.5×`, `243 fps`), long sentence (81 frames) `325.4 ms` (`RTF 0.050`, `19.9×`, `249 fps`); `0.6B f16` `RTF 0.070` (`14.2–14.3×`); `1.7B q8_0` `RTF 0.068–0.074` (`13.6–14.8×`, TTFA `27.5 ms`), `1.7B f16` `0.099–0.102` (`9.8–10.1×`). Both sizes round-trip exactly through `cohere-transcribe-2.0-nano`. RTX 3090 `0.6B q8_0` was `RTF 0.064–0.069` (`14.5–15.5×`, TTFA `25.7–29.9 ms`).

**Caramel-2 1.1B Flow-Matching TTS** (`naklecha/caramel-2`, `CaramelCuda`, BF16 fused QKV/GateUp + `cp.async` HMMA + Split-K + CUDA Graphs + pure-FP32 48 kHz vocoder, `2.28 GiB` VRAM, `0` `ptxas` spills across `sm_86`/`sm_120a`/`sm_121a`; [`recipes/caramel-2/caramel-2-cuda.md`](../recipes/caramel-2/caramel-2-cuda.md)): `steps=7, best_of=1` (`4.00 s`) **`235.6 ms`** pure GPU (`16.98× RT`) / **`264.8 ms`** HTTP WAV (`NO_FFMPEG=1`, `15.10× RT`) / `529.7 ms` incl. `ffmpeg` Opus (`7.55× RT`); `steps=16, best_of=1` (`3.68 s` / `3.04 s`) **`422.4 / 348.8 ms`** pure GPU (`8.71× RT`) / **`449.3 / 377.6 ms`** HTTP WAV (`8.19× / 8.05× RT`, `6×` faster than Apple M4 Metal); `steps=16, best_of=4` (`3.20 s`, 4 parallel takes + parallel candidate scoring) **`567.8 ms`** pure GPU / **`575.5 ms`** HTTP WAV (`5.56× RT`, `7.8×` faster than M4 Metal's `4.50 s`). Incremental streamed 48 kHz PCM (`steps=7`): **TTFA `23.4 ms`** engine / **`27.4 ms`** HTTP (`277.2 ms` total, `14.43× RT`). 48 kHz CUDA vocoder alone (`2.72 s`): **`6.59 ms`** (`413.0× RT`, `119.26 dB` SNR vs MLX, `0.0` stream diff). All 5 test WAVs (female/male, `steps=7/16`, `best_of=1/4`) round-tripped verbatim through Whisper Large v3 Turbo.

### 8. Native Multimodal Vision (`mmproj`) on RTX 3090 (`sm_86`, Zero `cuBLAS`)

> Since #234 the **W8A8 int8** ViT GEMMs are the default (`LUNATIC_VISION_Q8=0` selects the F16 path): see [8b](#8b-muse-glimmer-50l-vit-w8a8-imma16832-on-rtx-3090-default-lunatic_vision_q80-disables). The Muse Glimmer 50L ViT row/table below is the F16 path. The RTX 3090 support matrix, known gaps and next steps are in [`RTX3090.md`](RTX3090.md).

Auto-discovers sibling `mmproj-F16.gguf` / `<model>-mmproj-F16.gguf` lazily (`0 MiB` VRAM until first image request) across `Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Qwen3.5/3.6/3.8`, and `Inkling-2-Mini` (both GGUF & HF safetensors) on `TP=1`, `TP=2`, and `PP × TP`. 3-stage XOR-swizzled `83.1 TFLOPS` FP32-acc `HMMA.16816` GEMMs + `84.1 TFLOPS` bidirectional FlashAttention-2 + GPU-native RGB8 patch packing & bilinear `pos_embd` interpolation + exact 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`) + per-resolution CUDA Graphs (`STACK:0 LOCAL:0`, `0` `racecheck` hazards). See [`recipes/vision-mmproj-rtx3090.md`](../recipes/vision-mmproj-rtx3090.md).

| Vision Model (`1×` RTX 3090) | ViT Arch / VRAM | Cold Load | Encode `640×360` | Encode `768×768` | Live `/v1/chat/completions` | Live `/v1/decisions` & `/v1/systemone` (`choice` + `box`) |
|---|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`UD-IQ4_XS`)** | `Qwen3Vl` 27L (`944 MiB`) | **453 ms** | **24.38 ms** (`13.94 ms` GPU) | **39.96 ms** (`33.77 ms` GPU) | **308 ms** (**90 ms** TTFT, `176 t/s`) | Decisions **188 ms** (`1.000`/`0.998`); SystemOne **416 ms** (pixel-exact `box`!) |
| **Qwen3.5-27B (`IQ4_XS`)** | `Qwen3Vl` 27L (`978 MiB`) | **469 ms** | **25.45 ms** (`14.21 ms` GPU) | **42.79 ms** (`34.42 ms` GPU) | **793 ms** (**228 ms** TTFT) | Decisions **458 ms** (`0.967`/`0.951`); SystemOne **1,118 ms** (`choice` + `box`) |
| **Inkling-2-Mini (GGUF / HF)** | `Inkling2v` 23L (`692 MiB`) | **264–269 ms** | **10.40–10.46 ms** (`9.81 ms` GPU) | **26.86 ms** (`20.95 ms` GPU) | **322–395 ms** (**137–141 ms** TTFT) | Decisions **317–325 ms** (`1.000`/`1.000`); SystemOne **715–727 ms** (`choice` + `box`) |

**Muse Glimmer 1.5 30B (`muse_glimmer_vision`, 50L `E = 1536, 16H × 96D`, `32×32` sparse window + full attention, `8960` MLP, 2-layer `gelu_erf` adapter + `6656`-dim projection)** runs the same `vit_ops.cu` kernels on `sm_86` from a sibling `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.06 GB`, auto-discovered; `0 MiB` VRAM until the first image, then `3,783.3 MiB` for weights + `16,384`-patch / `4,096`-token scratch + the `48 MiB` Split-K partial planes). Measured on `1×` RTX 3090 (`--devices 0`), `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` trunk at `--ctx 4096` (`15.85 GiB` before vision, `19.89 GiB` after materialization):

| ViT stage (`1×` RTX 3090, `--ctx 4096`) | Before | Round 1 | Round 2 | Speedup |
|---|---:|---:|---:|---:|
| Cold ViT materialization (Q8_0 `mmproj` dequant + upload, 3.78 GiB) | `10,417 ms` | **`2,116 ms`** | `2.1–4.6 s` *(page-cache dependent)* | **4.9×** |
| First multimodal request (materialize + encode + 8 tokens) | `10.76 s` | **`2.64 s`** | `2.6–5.0 s` | **4.1×** |
| Encode `224×224` (`256` patches → `64` tokens) | `32.55 ms` | `19.03 ms` | **`17.9 ms`** | **1.82×** |
| Encode `448×448` (`1024` → `256`) | `68.69 ms` | `67.06 ms` | **`60.4 ms`** | **1.14×** |
| Encode `784×560` (`2240` → `560`) | `129.72 ms` | `128.13 ms` | **`126.0 ms`** | `1.03×` |
| Encode `1120×840` (`4800` → `1200`) | `275.04 ms` | `272.74 ms` | **`268.8 ms`** | `1.02×` |

- **Where the 3090 time goes (`nsys`, `1120×840`, per encode):** `vit_gemm_hmma_128x128_f16` `123.9 ms`, `vit_gemm_hmma_128x128_f32` `96.5 ms`, `vit_fa2_dh96` `35.3 ms`, `vit_bias_ls_res_ln_f16` `12.4 ms`, `vit_glimmer_rope_qkv_f16` `6.7 ms`. GEMMs run at **`~80 TFLOPS`** and attention at **`~76 TFLOPS`** (Ampere FP16→FP32 Tensor-Core peak), so large images are at the FP16 roofline; the `sm_86`-specific wins are below.
- **Small-N `64x64x32` GEMM tile (`vit_gemm_hmma_64x64_{f16,f32}` + `_f32_gm2`, `4` warps / `24 KiB` SMEM → `4 CTAs/SM`):** the `128x128` tile gives `wo`/`down` (`M = E = 1536`) only `24` CTAs at `N = 256` tokens on `164` concurrent slots, leaving `85%` of the 82-SM card idle with one `294 MFLOP` `down` CTA on the critical path (`wo` `60 µs`, `down` `300 µs`). The `64x64` tile has `4×` the CTAs with the same `BK = 32` k-step order and XOR swizzle → **bit-identical output** (`vit_gemm_hmma_64x64_matches_128x128_and_cpu`). Selected (round 1; superseded for `wo`/`down` by Split-K below, so today it only applies below `16` CTAs or with `LUNATIC_VIT_SPLITK=0`) when the `128x128` grid has `< 64` (`f32` output) / `< 48` (`f16` output) CTAs; large-K `down` (`K = 8960`) uses `GROUP_M = 2` so the 8-tile M group (`9 MiB`) stays inside the 3090's `6 MiB` L2 between N-tiles. `224×224` goes `32.55 → 19.03 ms` (`down` `300 → 158 µs`, now weight-bandwidth bound at `~118 µs`).
- **Round 2 — deterministic Split-K for the under-filled `f32`-output GEMMs (`vit_gemm_hmma_128x128_*` with `a4 = split`, `grid.z = split`, + `vit_splitk_reduce`):** after the `64x64` tile, `448x448` was still `1.5x` off its GEMM roofline because `wo`/`down` (`M = E = 1536`, `12` M-tiles) give `96` CTAs on the `164` concurrent slots, so the slowest SM carries two `294 MFLOP` CTAs. Splitting K over `grid.z` planes (each `BK = 32`-aligned, partials in a fixed `z` order — **deterministic**, see `vit_gemm_splitk_matches_unsplit_and_is_deterministic`) and reducing with bias/activation in one pass takes `448x448` `f32` GEMM `31.2 → 20.1 ms` (`+3.8 ms` reducer = `-7.3 ms` net, `67.1 → 60.4 ms`). `nsys` at `448x448` (per encode): `vit_gemm_hmma_128x128_f16` `26.5 ms`, `vit_gemm_hmma_128x128_f32` `20.1 ms`, `vit_fa2_dh96` `6.2 ms`, `vit_splitk_reduce` `3.8 ms`, `vit_bias_ls_res_ln_f16` `2.7 ms`, `vit_glimmer_rope_qkv_f16` `1.5 ms`. **Rule (`sm_86` only; Blackwell/GB10 keep their previous schedule):** only `!out_f16` GEMMs (`wo`/`down`) whose `128x128` grid has `16..=160` CTAs, `split = clamp(ceil(4 * sm_count / ctas), 2, 4)` capped by `K/64` and by the `48 MiB` partial budget (`LUNATIC_VIT_SPLITK=0` disables) — measured: `224x224` `24` CTAs → `4` planes (`19.0 → 17.9 ms`), `448x448` `96` → `4`, `784x560` `216` and `1120x840` `456` → no split (the dynamic block scheduler already hides their tail; splitting there added `~2.8 ms` of partial traffic). Splitting the `f16` (`qkv`/`up`) or adapter GEMMs also lost, so those stay unsplit.
- **Round 2 — what is left:** `1120x840` is at **~96%** and `784x560` at **~98%** of the Ampere FP16→FP32 Tensor-Core roofline (GEMMs `~80 TFLOPS`, `vit_fa2_dh96` `~70–76 TFLOPS`), and `vit_bias_ls_res_ln_f16` runs at `86%` of DRAM bandwidth (`h`/`sub` are F32: `12.4 ms` at `1120x840`). Further speedups need a precision change (INT8 `IMMA.16832` is `~2x` FP16 on `sm_86`, but the activations become int8) or an F16 residual stream, not more tiling.
- **Parallel + pinned weight upload (`VitUploader`, `PinnedStaging`):** `read_gguf_rows_f16` / `dequant_hf_rows_f16` (Q8_0/Q4_K GGUF rows, HF `BF16`/`F16`/`F32`/`MXFP8`/`W4A16_NVFP4`) now dequantize per row chunk on up to 16 scoped threads (gated on whole quantization blocks per row), and uploads go through one reusable cached-pinned `cuMemHostAlloc(PORTABLE)` staging buffer with `cuMemcpyHtoDAsync_v2` instead of a pageable synchronous `cuMemcpyHtoD_v2` (`~0.9 GB/s`). Load drops `10.4 s → 2.1 s`.
- **`sm_86` parity note:** on Ampere the trunk dispatches `M <= 16` to the `*_m16` verify kernels and `M >= 17` to the `*_64x128`/`*_128x128` tiles, so a restored-prefix tail (e.g. `M = 10`) does not reproduce a cold chunked prefill (`M = 32 + 20`) bit-for-bit; cached-vs-cold multimodal logits drift `~1.3e-3` on the toy checkpoints versus `< 1e-3` on Blackwell (`glimmer_vision_parity` uses `cross_m_tol()` and also pins the argmax).

### 8b. Muse Glimmer 50L ViT W8A8 (`IMMA.16832`) on RTX 3090 (default; `LUNATIC_VISION_Q8=0` disables)

**On by default** on every CUDA target with int8 tensor cores (`sm.has_imma_s8()`: `sm_86`/`sm_89`/`sm_120a`/`sm_121a`). The 50-layer ViT GEMMs (`qkv`, `wo`, `up`, `down`, `patch`, adapter) run as **int8 x int8 → int32 `IMMA.16832`** (`vit_gemm_imma32_q8_128x128_{f16,f32}[_gm2]` in `crates/cuda/cu/vit_ops.cu`, `f16_mat_to_q8row` weights in `crates/cuda/src/vision.rs`, per-row `vit_quant_rows_q8` activations). On Ampere `IMMA.16832` is `2x` the FP16 (FP16-acc) and `4x` the FP16→FP32 rate (`284 TOPS` vs `71 TFLOPS`). Set `LUNATIC_VISION_Q8=0` for the exact FP16 path (the `224×224`..`1120×840` table in section 8 above is that path; the GB10 vision numbers in the DGX Spark recipe predate the Q8 default). Int8 activations change the vision embedding numerics slightly — see Accuracy below (identical or same-fact answers on the real model).

Schemes measured on the 3090 (`1120x840`, per encode): **per-32-block Q8 scales** (Q8_0 `mmproj` scales) need two FMAs per output per k32 block (`magic` fold + weight scale), which capped the kernel at `45%` of int8 peak = the same speed as the F16 kernel (`310 ms`); **per-row scales** (per-channel weights, per-token activations — the standard W8A8 scheme) keep the whole K reduction in the int32 MMA accumulator and rescale once per output in the epilogue. A 2-stage `cp.async` pipeline (`BK = 64`, `s[2][128][80]` = 40 KiB SMEM, 2 CTAs/SM, `128` registers, **0 ptxas spills** on `sm_86`/`sm_120a`/`sm_121a`) overlaps the next K-tile with the current 2×k32 IMMA steps; the inner loop alone sustains `283 TOPS` in isolation (`imma_bench`).

| ViT encode (`1×` RTX 3090, `--ctx 4096`, Q4_K trunk + Q8_0 `mmproj`) | F16 (`LUNATIC_VISION_Q8=0`) | **Q8 (default)** | Speedup |
|---|---:|---:|---:|
| `224x224` (`256` patches → `64` tokens) | `17.9 ms` | **`12.1 ms`** | **1.48x** |
| `448x448` (`1024` → `256`) | `60.3 ms` | **`45.5 ms`** | **1.32x** |
| `784x560` (`2240` → `560`) | `125.8 ms` | **`88.7 ms`** | **1.42x** |
| `1120x840` (`4800` → `1200`) | `270.3 ms` | **`191.5 ms`** | **1.41x** |
| ViT VRAM (weights + scratch) | `3,783 MiB` | **`1,966 MiB`** | −1.8 GiB |
| ViT cold materialization (warm page cache) | `3.5 s` | `6.1 s` *(host f16→int8 pass)* | |

- **Per-kernel breakdown (`nsys`, `1120x840`, per encode, Q8 mode):** `vit_gemm_imma32_q8_128x128_f16` `65.0 ms` (qkv + up), `vit_gemm_imma32_q8_128x128_f32_gm2` `41.0 ms` (down), `vit_gemm_imma32_q8_128x128_f32` `8.2 ms` (wo), `vit_quant_rows_q8` `20.5 ms` (activation quantizer, ~DRAM-bound), `vit_fa2_dh96` `35.2 ms`, `vit_bias_ls_res_ln_f16` `12.4 ms`, `vit_glimmer_rope_qkv_f16` `6.7 ms`. GEMMs go `220 → 115 ms` (`~154 TOPS` = `54%` of int8 peak; the remaining gap is the 2 barriers per 64-K tile and the per-2-byte scattered F16 epilogue stores).
- **Accuracy:** the Q8_0 `mmproj` weights are already int8, so only the *activations* are quantized on that path (per row). Toy-model parity (`glimmer_vision_hf_and_gguf_oracle_parity`, random 4L ViT): Q8 vs F16 embeddings `cos = 0.9998` (`84x140` / `168x140`) and `cos = 0.9952` on the `1224`-patch image. On the real `Q4_K` trunk, a 15-request F16-vs-Q8 A/B over 8 images (dot counting, 3×3 grid read-out, OCR plate/text, house scene, left/right, cross diagram, color bars, shapes) gave **9 bit-identical** answers and **15/15 the same facts** (the other 6 differed only in wording/formatting). `vit_q8_quant_and_imma_gemm_match_cpu` checks the quantizer bit-for-bit and the GEMM (tails, acts, F16/F32, Split-K) against a CPU int8 reference.
- **Switches:** `LUNATIC_VISION_Q8=0` forces the exact FP16 path (any other value or unset = Q8 default on `sm_80+`), `LUNATIC_VIT_SPLITK=0` disables Split-K as in the F16 path. Cold materialization is `~2.5 s` slower in Q8 mode (host f16→int8 pass).

### 9. Native `DFlash` & `DFlash 2` Speculative Decoding on `1×` RTX 3090 (`sm_86`, Zero `cuBLAS`)

Unified zero-`cuBLAS` CUDA block-diffusion drafter (`dflash_ops.cu` — 14 kernels, all `STACK:0 LOCAL:0`, `0` `racecheck` hazards; dynamic 57K GPU shortlist LM head; zero-VRAM pinned host 256-rank bilinear Markov selector codebooks; coalesced `M=5..=16` verify GEMV + Swap-AB `IMMA32` `M=9..=16` GEMM + `qsc_gemv_bf16_m16_coal`; read-only recurrent replay `ro_scratch`; per-`M` CUDA Graph `verify_dflash`) wired across `Qwen4Cuda`, `Qwen35Cuda`, `Nemotron35TranscribeCuda`, and `lunatic-local serve` (`--draft` + sibling auto-discovery). See [`recipes/dflash-rtx3090.md`](../recipes/dflash-rtx3090.md).

| Target + Drafter (`1×` RTX 3090, `TP=1`) | Plain (`M=1`) | **DFlash / DFlash 2 (Graphed Verify)** | Peak Speedup | Accept / Tok per Round | Live HTTP / Audio E2E & VRAM |
|---|---:|---:|---:|---|---|
| **Qwen4-35B-A3B (`UD-IQ4_XS`) + DFlash 2 (`Q8_0`, `B=8`)** | `168.8–170.1 t/s` | **`322.0 t/s`** math · **`453.2 t/s`** py · **`509.4 t/s`** JSON | **2.99×** | `51.3%`–**`89.4%`** (`4.57`–**`7.11 tok/rnd`** / 8) | `/v1/chat`: **`301 ms`** (128 tok JSON = **`425 t/s`** E2E HTTP!), **`19.40 GiB`** |
| **Qwen3.5-27B (`IQ4_XS` Dense) + DFlash (`Q4_K_M`, `B=16`)** | `53.6–62.9 t/s` | **`118.0 t/s`** math · **`84.0 t/s`** py · **`168.1 t/s`** JSON | **2.67×** | `48.4%`–**`68.7%`** (`3.56`–**`10.50 tok/rnd`** / 16) | `/v1/chat`: **`813 ms`** (128 tok JSON = **`157 t/s`** E2E HTTP!), **`17.74 GiB`** |
| **Nemotron-3.5-Transcribe-30B-A4B + DFlash 2 (`BF16`, `B=16`)** | `42.1×` (10s) / `57.1×` (25s) | **`58.0×–61.0×`** (10s EN) · **`77.7×`** (25.7s EN, ~`333 t/s` dec) | **1.36×–1.44×** E2E | `52.2%`–**`89.3%`** (`7.25`–**`9.67 tok/rnd`**) | `10.02 s` EN in **`164.3 ms`** (`exact=true`), `25.68 s` EN in **`330.4 ms`**, **`20.97 GiB`** |

### 10. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, native consolidated MXFP4+MXFP8) on `4×` RTX 3090 PCIe `TP=4`

`NemoChonkCuda` runs the `95.2B` / `6.7B`-active hybrid (40 blocks: `32` GDP linear-attention + `8` DSA sparse-MQA, `28` Latent Shortcut-MoE, depth-3 MTP) tensor-parallel across four 24 GB cards with zero `NCCL`: GDP heads, DSA query heads, dense/shared FFN and the routed-expert hidden dim are sharded; token embeddings, the router `gate/down` and `routed_expert_up_proj` stay replicated; the `262,144 x 3072` LM head is **vocabulary-parallel** (distributed argmax / top-k sampling); shared-expert and routed-latent partials are reduced in **one fused AllReduce**; and decode/verify rows **sequence-shard the DSA indexer** with an exact cross-rank top-K merge. `13.9 GiB` weights/rank (`14.4 GiB` with MTP), `fp8_ds_mla` KV, `--chunk 2048` (1024 at `> 128K`). Driver `620.70.10`, CUDA `13.5`, AMD EPYC 7262 host, `NODE` PCIe topology (no P2P/NVLink). Recipe: [`recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md`](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md).

| Metric (`4× RTX 3090`, `TP=4`) | 4K ctx | 128K active | 256K | 512K | 1M | Before (`pre-TP-opt`) |
|---|---:|---:|---:|---:|---:|---:|
| Plain `M=1` decode | **`212 t/s`** | **`152–158 t/s`** | — | — | — | `138` / `107` |
| MTP depth-3 decode (`1.4–2.0 tok/verify`) | `205 t/s` | **`147–168 t/s`** | **`177 t/s`** | **`151 t/s`** | **`134–150 t/s`** | `142` / `142` / `116` / `109` |
| MTP verify round | `7.4 ms` | **`9.1–9.9 ms`** | `10.0 ms` | `9.3 ms` | **`9.5–10.2 ms`** | `13.8` / — / — / `21.4` |
| Warm append-hit TTFT (29-tok delta) | — | `61–77 ms` | `75 ms` | `93 ms` | `110–117 ms` | `88` / `86` / `104` / `120` |

Cold prefill (`--agentic-bench`, chunk `2048`): `16K` **`2,539 tok/s`**, `32K` **`2,489`**, `64K` **`2,218`**, `128K` **`1,935 tok/s`** (`1,048,576` ctx: `22.6 / 23.6 GiB` VRAM, `14.4 GiB` weights/rank, `35 s` load). Multi-turn warm append-hit TTFT `77–98 ms` (`99.5–99.9%` cached) and branch-hit `135–203 ms` across `16K–128K`.

Per-token decode kernel budget at `128K` (`nsys`, one rank): MXFP8 projection GEMVs `~2.3 ms` (near the `~1.5 GB/token` weight-stream floor), `~72` BF16 AllReduce collectives `~0.8 ms` (`~11 µs` each, PCIe latency-bound), routed MXFP4 experts `~0.8 ms`, DSA indexer + sharded top-K exchange `~1.0 ms`, wide-residual/norm `~0.7 ms`, vocabulary-parallel LM head `~0.4 ms`. Tuning knobs: `LUNATIC_NEMO_TP_REPLICATE_SHARED=1` (replicated shared experts: `+3%` prefill, `-7%` decode), `LUNATIC_NO_DSA_SHARD=1`, `LUNATIC_NEMO_TP_PUSH=1` (exact BF16 push for prefill AllReduce, `-40%` prefill), `LUNATIC_NO_NCGEMV=1`, `LUNATIC_NO_AMP_INDEXER=1`.


### 10.1 NemoChonk GGUF (`.qsc`) on CUDA — `DMix-*` quants on `2×` / `4×` RTX 3090

The `nemochonk` GGUF quants load as **resident `.qsc`** canonical weights on CUDA (`--tp 1|2|4`),
so `DMix-IQ2_XXS` (`24.9 GiB`), `DMix-Q2_K` (`28.2 GiB`) and `UD-Q2_K_XL` (`35.7 GiB`) fit **2× 24 GiB
RTX 3090** (`--tp 2`) and `UD-IQ3_XXS` (`38.5 GiB`) / `MXFP4_MOE` (`49.7 GiB`) run at `--tp 2/4`
(NVMe expert streaming, `.moe.qsc` / `.moe.prof`, stays Apple Silicon Metal + integrated-Vulkan UMA).
GGUF semantics are handled in-kernel: pre-activated F32 hyper-connections with the **full `3x3` mix**
(`nc_wide_write_read_rmsnorm_w_mix3`, `flags = 1|2|4|7`), update-major GDP (`u_major`), F32
pre-negated `ssm_a`/`ssm_dt` + `ssm.decay_min`, `1.0*sigmoid` beta, and clamped-`ReLU^2` routed
experts (`{nh,nt}_moe_up_relu2c_*`, `clamp_scale = 16`). `QSC_FMT_MXFP4` (ggml type 39) was added to
the CUDA `.qsc` decoders for `MXFP4_MOE`.

Validation (synthetic `write_toy_nemochonk_gguf` / `_tp`, `crates/cuda/tests/nemochonk_gguf_parity.rs`):
`eval_logits` within `5e-3` relative of the f32 CPU GGUF reference (activations are `q8_0` per 16, no
BF16 path; Greedy tokens **exact**), prefix-cache extension, `TP=2` vs `TP=1` within `2e-3`, and
`TP=1`/`TP=2` toy `tg16` SHA-256 identical (`c9ded81c…`). Real-weight `DMix-*` throughput on 2×/4×
RTX 3090 is **not yet measured**; remaining decode headroom is clamped `imma32` MoE-up specialisations
for `IQ2_XXS`/`Q2_K`/`IQ3_XXS`/`MXFP4` (today those go through the generic clamped batch kernels).

Performance impact on existing paths (`ptxas -v`, `sm_86`): the consolidated HF `_w` kernel is
unchanged (`31` regs, `2` CTAs/SM at 1024 threads); `qsc_moe_w13_act_imma` `113 -> 127` regs (0
spills, same occupancy) from the `MXFP4` decoder case; sharing one `qsc_quant_x_q8_1_16` across
stacked `.qsc` parts took the GGUF toy `tg16` from `3193 -> 3579 tok/s` (TP=1, `2899 -> 3236` TP=2).
Recipe: [`recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md`](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md) §5.


**Re-measured short/long context (4× RTX 3090 `TP=4`, consolidated checkpoint, 2026-12-25):**
`pp1024 2,582` / `pp4096 2,662 tok/s`, plain `tg128 212.0 tok/s` (`4.7 ms/tok`), MTP depth-3 `tg128 219.5 tok/s`;
cold `--agentic-bench` prefill `16K 2,530` / `32K 2,489` / `128K 1,934 tok/s` (`67.8 s` TTFT) with decode
`170/172/167 tok/s` plain and `163/158/159 tok/s` MTP depth-3 and warm append-hit TTFT `77/83/98 ms`;
`--maxctx-bench` decode `128K 181.1 (MTP) / 168.8 (plain)`, `256K 188.3 / 159.1`, `512K 149.5 / 143.4`,
`1M 137.7 / 111.2 tok/s` (`21.78`/`20.20 GiB` per card at 1M). `--niah 16384` and `--niah 131072` PASS.
Long-context retrieval needed a **DSA sharded top-K fix**: `nc_dsa_topk_gather` took an unclamped,
host-baked `valid_len` (OOB past `dsa_scores_local`, and stale on CUDA-graph replays) — it now derives
`valid_len = clamp(pos + 1 - key_offset + row, 0, shard_len)` from the device position. Full tables and analysis:
[`recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md`](../recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md) §4.1–4.2 and
[`docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md`](./superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md).


## Benchmarks (NVIDIA RTX A6000 `sm_86`, `1×` 48 GB & `2×` 96 GB PCIe / NVLink 3.0, Zero `cuBLAS` / Zero `NCCL`)

Measured live on full-power `300 W` `2× NVIDIA RTX A6000` (`sm_86`, 84 SMs, 48 GB GDDR6/card, un-nerfed `154.1 TFLOPS` BF16→FP32 / `308.6 TOPS` INT8, PCIe Gen4 x16 & `NV4` NVLink 3.0 `112.5 GB/s`) against clean upstream `llama.cpp` `3a4d304` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). Dynamic 48/96 GiB VRAM policies (auto `TP=1` VRAM PLE, VRAM `token_embd`, auto `chunk=2048` MoE / `1024` dense, `4` GPU `PrefixSlot`s), `ink2_w8a16_hmma_bf16_128x128` + bit-exact `NVFP4→BF16` HMMA MoE (`+73%` Inkling `pp4096`), header-cached 2-stage `IMMA.16832`, single-buffered `cp.async.cg` `qsc_moe_w13_nvfp4_hmma`, single-wave `3 CTAs/SM` `q4_gdn_chunk16_tc`, NVLink-first device pairing + 3-way `DirectPush`/`PeerDmaBf16`/`PeerDmaFp8` auto-selection, and dense PCIe Copy-Engine DMA overlap run out of the box with zero env flags. See [`docs/superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md`](./superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md) and [`recipes/*/*-rtx-a6000.md`](../recipes/flint-v1.1/flint-v1.1-rtx-a6000.md).

| Model & Setup | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain / Spec (t/s) | `llama.cpp` `3a4d304` `pp` / `tg` | NIAH / 64-Slot & VRAM / Card |
|---|---:|---:|---:|---|---|
| **Flint v1.1** (`NVFP4`) `1×` | **`4,817.6`** *(+22%)* | **`7,277.9`** (`pp4096`, **+83%**) | **`200.4` short / `194.7` @512** | `3,961` / `3,968` / `134.5` | **125K PASS** (`24.14 GiB`); `22.39 GiB` @ 8K |
| **Flint v1.1** (`NVFP4`) `2×` PCIe / **NVLink** | **`6,185.9`** / **`7,211.9`** *(**+81%**)* | **`8,323.3`** / **`11,170.2`** (`pp4096`, **2.13×**) | **`210.4`** / **`214.1`** `@512` (**+60%**) | `3,977` / `5,237` / `133.5` | **125K PASS** (`12.54 GiB/card`); `11.69 GiB` @ 8K |
| **Qwen4-35B-A3B** `1×` *(Auto VRAM PLE)* | **`3,914.9`** *(+44%)* | **`5,043.8`** (`pp2048`, **+53%**) | **`141.5` / `177.9`** (`nd=2`, **+69%**) | `2,717` / `3,298` / `105.6` | **125K PASS** (`68.6 ms` Turn-2 TTFT, `34.32 GiB` w/ full PLE!) |
| **Qwen4-35B-A3B** `2×` PCIe / **NVLink** | **`4,868.5`** / **`5,320.7`** *(**+47%**)* | **`6,055.0`** / **`6,737.7`** (`pp2048`, **+49%**) | **`164.6–167.5`** / **`204.5–215.7`** (**1.94×**) | `3,628` / `4,526` / `111.0` | **125K PASS** (`57.3 ms` Turn-2 TTFT, `18.99 GiB/card`) |
| **Inkling-2-Mini** `1×` (HF / GGUF) | **`2,498.1` / `2,507.7`** *(+14%)* | **`3,498.6` / `3,495.0`** (`pp4096`, **+73%**) | **`86.3`** / **`221.2`** (**2.73×**) | `2,207` / `2,017` / `80.9` | **512K ctx** (`25.54 GiB`, 128K NIAH PASS); **64-slot: `594.4 t/s`** |
| **Inkling-2-Mini** `2×` PCIe / **NVLink** | **`3,010.3`** / **`3,228.6`** (**4.17×**) | **`4,000.6`** / **`4,413.9`** (`pp4096`, **5.81×**) | **`101.3–103.2`** / **`274.1–281.3`** (**9.41×**) | `775` / `760` / `29.9` | **64-slot HTTP: `762.6 t/s`** greedy (`10.0–11.6 GiB/card`) |
| **Qwen3.5-27B** (`IQ4_XS`) `1×` | `1,636.4` | `1,639.9` (`pp2048`) | **`42.2`** *(WIN)* | `1,711` / `1,698` / `41.8` | **128K PASS** (`20.01 GiB`); `18.36 GiB` @ 8K |
| **Qwen3.5-27B** (`IQ4_XS`) `2×` PCIe / **NVLink** | **`2,351.3`** / **`2,702.1`** *(**+59%**)* | `2,498.3` / **`2,827.8`** (`pp2048`, **+9%**) | **`69.2`** / **`70.0`** (**+67%**) | `1,696` / `2,605` / `41.9` | **128K PASS** (`12.45 GiB/card`); `10.58 GiB` @ 8K |

## Benchmarks (AMD RDNA 3.5 — Radeon 890M `gfx1150`, RADV Vulkan)

Measured on **AMD Ryzen AI 9 HX 370 w/ Radeon 890M** (`gfx1150`, RDNA 3.5, 16 CUs, DDR5-5600 =
`89.6 GB/s` pin ceiling / `81.6 GB/s` GPU pure-read ceiling, `36.29 GiB` `DEVICE_LOCAL|HOST_VISIBLE`
+ `18.14 GiB` GTT, Mesa `RADV STRIX1` Vulkan `1.4.363`) running `Inkling-2-Mini-UD-IQ4_XS.gguf`
(`15.73 GB`, `3.762 GB` active weights/tok) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`481 MiB`) against
clean upstream `llama.cpp` `e339c7d` built natively for **both ROCm/HIP (`gfx1150`) and Vulkan** on
the same 6-prompt `bench.py` panel (`temp=0`, `max_tokens=512`, `17*19=323` exact math gate).

> **Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs, `230 GB/s`) scaling note:** Radeon 890M has
> `2.819×` lower pure-read memory bandwidth and `2.50×` fewer CUs than Strix Halo. On the identical
> 6-prompt panel where `AMD loom 0.3.0 r8` scores `61.24 tok/s` on Strix Halo, `lunatic-local`'s
> `23.62–24.56 tok/s` on Radeon 890M corresponds to **`66.6–69.2 tok/s` bandwidth-normalized**
> (`+8.7%` to `+13.0%` higher efficiency per GB/s).

### Single-Stream Decode, Prefill & TTFT (`UD-IQ4_XS`, 100% Lossless)

| Engine / Mode | `ttft_short` | `pp512` (t/s) | `pp2048` (t/s) | `pp4096` (t/s) | Cold `bench.py` Median | Code (`tg128`) | PLD Edit / JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lunatic-local` Vulkan + Adaptive DSpark + `PLD`** | **264 ms** | **566.1** | **656.9** *(660.2 atomic)* | **633.6** *(646.1 atomic)* | **23.62 – 24.56 t/s** | **29.3 – 35.2 t/s** | **88.7 – 126.9 t/s** |
| **`lunatic-local` Vulkan plain (`M=1`, `--no-draft`)** | **264 ms** | **566.1** | **656.9** | **633.6** | **19.32 – 19.42 t/s** *(90.2% DRAM ceiling)* | 19.42 t/s | — |
| `llama.cpp` `e339c7d` ROCm/HIP (`gfx1150`) + DSpark `d3` | 412 ms | 239.0 | 218.0 | 213.0 | 15.77 t/s | — | — |
| `llama.cpp` `e339c7d` ROCm/HIP (`gfx1150`) plain (`d0`) | 412 ms | 239.0 | 218.0 | 213.0 | 17.07 t/s | 17.07 t/s | — |
| `llama.cpp` `e339c7d` Vulkan (`RADV`) + DSpark `d3` | 495 ms | 239.0 | 232.0 | 227.0 | 13.87 t/s | — | — |
| `llama.cpp` `e339c7d` Vulkan (`RADV`) plain (`d0`) | 495 ms | 239.0 | 232.0 | 227.0 | 16.59 t/s | 16.59 t/s | — |

Key RDNA 3.5 architectural highlights:
- **`3.03×` faster long-prompt prefill (`657–660 tok/s` vs `213–232 tok/s`) and `1.56–1.88×` lower TTFT (`264 ms`)** via Wave32 `16×16×16` `s8×s8→s32` RDNA3 INT8 WMMA (`0x4B400000` magic float-bias FMA + `ds_write_b128` staging + coalesced `sh_c` LDS transpose epilogues), FP16 WMMA FlashAttention-2 (`Br=64, Bc=32`, hardware RNE + post-WMMA `kq_scale`), and fused paired `gate+up→SiTU→Q8` MoE epilogues (eliminating `16.4 GB` of F32 DRAM round-trip at `T=2048` and `151 MB` VRAM).
- **`90.2%` of raw DDR5-5600 GPU DRAM ceiling on `M=1` decode (`73.6 GB/s` across `3.762 GB` active weights in `51.1 ms`)** via dedicated Async Compute Engine (`ACE`, `QueueFamily[1]`) submission, LDS-pinned Q8 activations + 64-bit `uvec2` NVFP4 weight loads, and Wave64-safe 5-step `subgroupShuffleXor` reductions.
- **`+50%` to `+77%` faster cold speculative decode than `llama.cpp` ROCm/Vulkan DSpark** via GPU-resident `markov_w1`, single-submit fused `draft_body + markov`, and calibrated `p_top1` early-stopping, plus **`88.7–126.9 tok/s` 100% lossless single-stream bursts** on code/JSON edits via `PLD` + `M<=64` WMMA verification.

### Multi-Slot Continuous Batching (`--slots N`, Ragged WMMA Prefill + Lockstep Decode)

On a `36.3 GiB` `DEVICE_LOCAL` UMA heap, `lunatic-local` holds up to **53 simultaneous GPU KV slots** at `--ctx 1024..2048` (`40` slots at `--ctx 4096`, `~23 GiB` total VRAM) within Vulkan's `4.00 GiB` `maxStorageBufferRange`:

| Concurrency | Aggregate Decode | End-to-End (incl. Prefill) | Per-Stream Speed | Max TTFT |
|---:|---:|---:|---:|---:|
| **`c = 4`** | **53.5 tok/s** | 50.5 tok/s | **13.4 tok/s** | 419 ms |
| **`c = 8`** | **80.8 tok/s** | 76.3 tok/s | **10.1 tok/s** | 564 ms |
| **`c = 16`** | **99.7 tok/s** | 95.8 tok/s | **6.3 tok/s** | 1.23 s |
| **`c = 32`** | **144.2 tok/s** | 141.0 tok/s | **4.8 tok/s** | 2.04 s |
| **`c = 48`** | **190.6 – 203.9 tok/s** | **187.6 – 203.9 tok/s** | **4.4 tok/s** | 2.95 s |
| **`c = 64`** *(53 active + 11 queued)* | **171.0 tok/s** | 168.4 tok/s | **5.0 tok/s** | 24.6 s *(wave 2)* |

### Speech to text on Intel Arc XMX and AMD RDNA 3.5 (Vulkan)

`lunatic-local transcribe` runs Cohere Transcribe 2.0 Nano / Full, NVIDIA Nemotron 3.5 ASR Streaming 0.6B and OpenAI Whisper Large v3 / Turbo on Linux. Intel Arc B390 uses ANV SIMD16 XMX (8×16×16) and SIMD32 reductions; Radeon 890M (`gfx1150`) uses RADV Wave32 WMMA (16×16×16). Both use FP16 inputs with FP32 accumulation. Strix Halo (`gfx1151`) uses the Radeon path but was not benchmarked. Check `lunatic-local probe --json` for `gpus[].supports_asr`. Use `serve <model_dir>` for persistent `POST /v1/audio/transcriptions` requests. NVIDIA Nemotron 3.5 Transcribe 30B-A4B (GGUF pair; F16 PEE encoder + IQ4_NL hybrid LLM) runs on Intel Arc XMX and AMD RDNA 3/3.5 Vulkan and zero-`cuBLAS` CUDA (see [Intel Arc B390 numbers](#nemotron-35-transcribe-30b-a4b-on-intel-arc-b390-xmx-vulkan) and [RDNA 3.5 numbers](#nemotron-35-transcribe-30b-a4b-on-amd-rdna-35-radeon-890m)).

Use `lunatic-local catalog --hardware intel-arc --type asr` for the static checkpoint and preset list. `lunatic-local probe --type asr --json` checks this machine, not the contents of `models/`. Catalog sizes are approximate weights; probe estimates include runtime overhead, not current free RAM. `--all` includes oversized presets, not unsupported hardware. Both report `supports_translate` separately for each checkpoint. See the [Arc B390 recipe](../recipes/asr-arc-b390.md) for all five checkpoint IDs, HTTP examples and streaming results.

**B390 direct inference, `18d09c8` → `e0fc536`:** In the [five-checkpoint sweep](../recipes/asr-arc-b390.md#b390-sweep), warm CLI Q4_1 latency fell 5.0% for Cohere Nano, 3.3% for Nemotron ASR and 4.5% for Whisper Large v3. No claim for Full or Turbo. Both Whisper streams previously dropped reference words; the corrected streams matched with and without pending tail audio. These are distinct from the earlier HTTP measurements below.

**Arc B390, Q4_1:** [11 s English sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav), one server at a time. Load times are engine logs for initial packing vs `.asrc` reuse, not cold disk timings. HTTP is median loopback latency of five sequential multipart requests after one warmup (`file=jfk.wav`, `language=en`). All five matched the reference words ignoring case and punctuation. This is a short-clip check, not a corpus WER or streaming latency benchmark.

| Checkpoint | GPU MiB | First / cached load (ms) | Warm HTTP (ms) | Audio seconds per second |
|---|---:|---:|---:|---:|
| Whisper Large v3 Turbo | 729 | 2045 / 176 | 231.0 | 47.6× |
| Cohere Transcribe 2.0 Nano | 446 | 1142 / 90 | 62.0 | 177.4× |
| Cohere Transcribe 2.0 Full | 1484 | 3488 / 302 | 129.0 | 85.3× |
| Nemotron 3.5 ASR Streaming 0.6B | 520 | 1418 / 250 | 57.1 | 192.6× |
| Whisper Large v3 | 1556 | 3405 / 514 | 522.7 | 21.0× |

**Shared ASR engine:** The CLI, JSONL worker, HTTP server and speech benchmarks use `lunatic_asr::AsrEngine` from `crates/lunatic-asr`. The CLI and HTTP server default to `q4_1`. With `AsrEngine::load(dir, None, None)`, Cohere and Whisper use `hybrid` (F16 encoder, Q8_0 decoder), and Nemotron uses `q4_1`. Pass `Some("q4_1")` to match the CLI. `GET /v1/models` advertises `audio/translations` for Whisper Large v3 and Nemotron 3.5 Transcribe 30B-A4B, **not** Turbo, Cohere or Nemotron 3.5 ASR. Unsupported translation requests return HTTP 400.

For incremental Rust transcription, call `engine.stream(Default::default())`, push 16 kHz mono `f32` samples with `push_pcm`, then call `finalize`. Append only `committed_delta`; `partial` may change. This re-decodes a rolling audio window, not a stateful network stream. The default step is 0.5 s and the window is 20 s. Keep pushes small. Whisper timestamps are estimates. Run the optional B390 checkpoint checks with:

```bash
ASR_MODELS="$PWD/models" ASR_JFK=/path/to/jfk.wav cargo test --release --locked \
  -p lunatic-asr --no-default-features --features vulkan --test live -- \
  --ignored --nocapture --test-threads=1
```

**ASR weight cache:** On first load, the CLI and benchmark tools write `.lunatic-<model>-<quantization>.asrc` inside the checkpoint directory. Subsequent launches memory-map the packed matrices and skip requantization. The first load includes the cost of writing the cache. Each quantization uses a separate file; keep the original safetensors. Changes to checkpoint shard metadata, the index, configuration, or packing layout invalidate cached data. Checksums detect damaged matrices. Read-only directories still work without writing a cache. Set `LUNATIC_ASR_CACHE=0` to bypass both reads and writes, or remove `.asrc` files to reclaim disk space. No audio or transcripts are stored in these files.

```bash
cargo build --release --bin lunatic-local --bin perf_cohere_asr --bin perf_nemotron_asr --bin perf_whisper
./target/release/lunatic-local probe --type asr
# Download a checkpoint with the Hugging Face CLI. Keep each model in its own directory.
hf download CohereLabs/cohere-transcribe-2.0-nano config.json tokenizer.json model.safetensors \
  --local-dir models/cohere-transcribe-2.0-nano
./target/release/lunatic-local transcribe models/cohere-transcribe-2.0-nano audio.wav --lang en --quant q8_0

# For the full model, replace whisper-large-v3-turbo with whisper-large-v3.
hf download openai/whisper-large-v3-turbo config.json tokenizer.json model.safetensors \
  --local-dir models/whisper-large-v3-turbo
./target/release/lunatic-local transcribe models/whisper-large-v3-turbo audio.wav --lang en --quant q4_1
```

Other checkpoint IDs: `CohereLabs/cohere-transcribe-2.0` and `nvidia/nemotron-3.5-asr-streaming-0.6b`. Include `processor_config.json` for Nemotron language prompts. Weights are quantized at load time, not converted to GGUF. Run `lunatic-local transcribe --help` for options.

Radeon 890M warm medians for the 25.68 s English clip `en_us-1852__row_000300.wav` from Cohere's test set, `--lang en --quant q4_1 --warmup 1 --runs 5` with `perf_cohere_asr`, `perf_nemotron_asr` or `perf_whisper` (`--model <dir> --wav <file>`). Times include Mel extraction, encoder and decoder, excluding model loading. Cohere uses Wave32 WMMA bidirectional attention with FP16 probabilities and FP32 accumulation. Rounding can change greedy output, including punctuation.

| Checkpoint | Time | Real-time factor (audio duration / time) |
|---|---:|---:|
| Cohere Transcribe 2.0 Nano | 206.85 ms | 124.1× |
| Cohere Transcribe 2.0 Full | 460.09 ms | 55.8× |
| Nemotron 3.5 ASR Streaming 0.6B | 222.97 ms | 115.2× |
| Whisper Large v3 Turbo (full 30 s window) | 442.65 ms | 58.0× |
| Whisper Large v3 (full 30 s window) | 1,004.90 ms | 25.6× |

### Nemotron 3.5 Transcribe 30B-A4B on AMD RDNA 3.5 (Radeon 890M)

[Nemotron 3.5 Transcribe 30B-A4B recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md) on the same AMD Ryzen AI 9 HX 370 / Radeon 890M host (60.43 GiB UMA, `52.43 GiB` TTM limit, Mesa RADV `STRIX1` Vulkan `1.4.363`), built `--release --locked`. Official GGUF pair (`Encoder-F16` + `IQ4_NL` LLM, about `19.9 GiB`, plus loaded inline MTP block and compact Q4_0 draft head, about `20.9 GiB` GPU-resident), warm load about `4.5–6.5 s` after the one-time `.qsc` sidecar build. Warm medians of `perf_nemotron_transcribe --warmup 1 --runs 5` on FLEURS clips from Cohere's test set, excluding model loading and WAV decode, with inline MTP enabled. `NT_PROFILE` gives the prefill/decode split.

| Workload (`IQ4_NL` LLM + `F16` PEE, inline MTP) | Mel | PEE enc (63L) | LLM prefill | LLM decode | MTP accepted | Total / RTFx |
|---|---:|---:|---:|---:|---:|---:|
| `10.02 s` EN transcribe (`en_us-1671`) | `7.2 ms` | `79.4 ms` (`126f`) | `491 ms` (`196 tok`, `399 tok/s`) | `537 ms` (`27 tok`, `50.3 tok/s`) | `21/21` (`100%`) | **`1.111 s`** (**`9.0×`**) |
| `25.68 s` EN transcribe (`en_us-1852`) | `14.7 ms` | `98.6 ms` (`322f`) | `746 ms` (`392 tok`, `525 tok/s`) | `1.16 s` (`51 tok`, `44.0 tok/s`) | `39/45` (`86.7%`) | **`2.007 s`** (**`12.8×`**) |
| `10.02 s` DE transcribe (`de_de-1756`) | `7.3 ms` | `78.4 ms` (`126f`) | `505 ms` (`196 tok`, `388 tok/s`) | `752 ms` (`34 tok`, `45.2 tok/s`) | `27/30` (`90.0%`) | **`1.335 s`** (**`7.5×`**) |
| `10.02 s` DE → EN translate (`--task translate`) | `6.6 ms` | `78.7 ms` (`126f`) | `453 ms` (`149 tok`, `329 tok/s`) | `525 ms` (`22 tok`, `41.9 tok/s`) | `17/21` (`81.0%`) | **`1.054 s`** (**`9.5×`**) |
| All 28 FLEURS clips (`488.4 s`, 14 languages, one process) | — | — | — | — | — | **`51.12 s`** sum (**`9.6×`** pooled) |

Baseline without MTP (`NEMOTRON_MTP=0`, same build/clips): 28 clips `~82 s` (`5.9×` pooled). Inline MTP (`blk.52.nextn.*`, 3 drafts/round, compact Q4_0 full-vocab draft head, prompt MTP KV prefilled from shifted audio/text embeddings) verifies against exact trunk BF16 logits, so all **28/28** transcripts, anchor/translation outputs and long-form outputs are byte-identical to `NEMOTRON_MTP=0`; end-to-end speedup is **1.38–1.60×**. Drafting amortizes the `704 MiB` BF16 LM head and deduplicates routed experts across the 4-token verify batch. Prefill optimizations reduce MoE/dense work: wider `128×128` RDNA WMMA tiles for dense/shared/Mamba/attention GEMMs, skipping the unused 16-column WMMA subgroup for MoE tiles with `cnt ≤ 16` tokens (most experts on short prompts), and clearing only Mamba bank 0 with a device-side fill per request (previously a ~193 MiB host zero copy, ~16 → 1.6 ms). 10 s prefill is `491 ms` and 25.7 s prefill `746 ms`, versus `606 / 901 ms` before both GEMM changes.

Anchor transcripts and the 28-clip sweep are in the recipe. The default SALM prompt renders numbers as words ("two thousand five"); that is a prompt-style effect, not a decoding bug. The PEE encoder was checked against an independent CPU PyTorch emulation of the 63-layer F16 pipeline (same F16 storage points): cosine **`0.9999994`** (frame-min `0.999995`, max abs `0.0044`, mean abs `2.8e-4` on `fr_fr-1765`, `125 × 2688`). `nemotron_pee_ops` passes 6/6 GPU op tests and `nemotron_transcribe_live` passes 1/1 (EN, DE, DE→EN, 82 s long-form prefill regression, empty audio). RNE vs RADV's truncating `packHalf2x16` in the PEE F16 epilogue gave identical anchor transcripts; RNE is kept to match CUDA/torch rounding.

**Watchdog constraint:** `amdgpu`'s default compute lockup timeout is `2000 ms`. A ~1000-token LLM prefill takes about `1.99 s` on this iGPU; longer prompts in one submission were killed with `ring comp_1.2.1 timeout`. `run_pf_graph` now splits Linux Vulkan prefills above `256` tokens into `record_chain` submissions (`64` dispatches per batch, scaled down for larger `n`) for AMD and Intel. `80 s`, `90 s` and `116 s` clips (PEE windows up to 600 frames; LLM prefills `1071`, `1196` and `1571` tokens) complete without resets; `1571` tokens prefill in `3.03 s` (`519 tok/s`). A `240 s` loop (`3001` encoder frames, `3071`-token prompt across two `prefill_embeddings` chunks) completed in `6.03 s` total (`5/5` MTP accepted; identical to `NEMOTRON_MTP=0`).

**Tried and rejected on Radeon 890M:** `256×32` grouped-MoE prefill tiles (`BM=256`, `RM=4`: shared-memory/register pressure, `MoeMm` trace `423 → 850 ms`); `64×32` MoE prefill tiles (`BM=64`: no change within noise); pair-LUT IQ4_NL dequant in shared memory (`807 → 973 ms` prefill); vectorized two-thread IQ4_NL weight loader (no change within noise); preloading IQ4_NL per-block scales into shared memory per 8 blocks (no measurable change); removing shared-memory staging and barriers from the Mamba-2 scan via direct global loads (no gain, `807 → 840 ms`); broadcasting per-head Mamba `softplus`/`exp` via shared memory (prefill `744 → 767 ms`); `128×256` and `64×256` dense prefill tiles (same prefill time as `128×128`); PEE encoder tiles `128×128` (slower), `32×64` (faster at 126 frames, slower at 322), `32×128` (slower at 322), `64×64` (no gain).

### Speech to text on x86_64 CPU (CPU-only build, AVX2 / AVX-512 / AVX-512 VNNI)

Cohere Transcribe 2.0 **Nano** (`CohereLabs/cohere-transcribe-2.0-nano`) and **Full** (`CohereLabs/cohere-transcribe-2.0`) run pure-Rust on x86_64 CPUs with no GPU (`cargo build --release --no-default-features --features cpu`). Runtime dispatch selects 512-bit AVX-512 (`avx512f/bw/dq/vl` + F16C, plus `avx512_vnni` Q4_1 int8 encoder GEMM and Q4/Q5/Q8 decoder GEMV when available), AVX2/FMA/F16C (with `avx_vnni` / `avx_vnni_int8`), or a scalar fallback; threads default to physical cores. The int8-activation integer-dot decoder GEMV and bit-identical 6-token batched prompt prefill are enabled automatically on AVX2/AVX-512 (`LUNATIC_ASR_ACT_Q8=0` disables int8 activations, `auto` follows the SIMD path). `--device cpu` selects the CPU engine explicitly, and auto-selection falls back to CPU for validated Nano/Full checkpoints when no ASR-capable GPU exists. Use `lunatic-local catalog --hardware x86-cpu --type asr` and `lunatic-local probe --type asr` for the static presets and RAM-budgeted rows. See the [CPU recipe](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) for run commands and transcripts.

**AMD Ryzen AI 9 HX 370** (Zen 5, 12C/24T, AVX-512 + AVX-512 VNNI), release CPU-only build, 12 physical cores pinned (`taskset -c 0-11`), warm `.asrc` cache, 5-run medians on `tests/audio/en_us-1671__row_000110.wav` (10.02 s, 126 encoder frames, 35 tokens) and `tests/audio/en_us-1852__row_000300.wav` (25.68 s, 321 encoder frames, 65 Nano / 62 Full tokens):

| Model / Quant | Mode | 10.02 s total (enc / dec) | 10.02 s RTFx | 25.68 s total (enc / dec) | 25.68 s RTFx | Decode rate (25.68 s) |
|---|---|---:|---:|---:|---:|---:|
| Nano `q4_1` | `auto` (f32 enc, VNNI512 dec) | 161.5 ms (126.9 / 32.1) | 62.0× | 343.9 ms (278.4 / 59.7) | 74.7× | 1,089.1 tok/s |
| Nano `q4_1` | `LUNATIC_ASR_VNNI=1` (VNNI512 enc + dec) | 112.4 ms (79.0 / 30.9) | 89.1× | 213.4 ms (152.2 / 55.3) | 120.3× | 1,176.1 tok/s |
| Nano `q8_0` | `auto` | — | — | 361.5 ms (266.7 / 89.1) | 71.0× | 729.8 tok/s |
| Nano `hybrid` (F16 enc, Q8_0 dec) | `auto` | — | — | 362.6 ms (269.8 / 87.7) | 70.8× | 741.6 tok/s |
| Nano `f16` | `auto` | — | — | 425.7 ms (260.6 / 159.7) | 60.3× | 407.0 tok/s |
| Full `q4_1` | `LUNATIC_ASR_VNNI=0` (f32 enc, AVX2 q8 dec) | 552.2 ms (487.4 / 62.2) | 18.1× | 1361.1 ms (1228.8 / 127.3) | 18.9× | 487.2 tok/s |
| Full `q4_1` | `auto` (VNNI512 enc + dec) | 329.6 ms (265.7 / 61.6) | 30.4× | 748.7 ms (624.3 / 120.0) | 34.3× | 516.8 tok/s |

Compared to the pre-AVX-512-VNNI baseline on the same Zen 5 host (Full `q4_1` 25.68 s: 1,505 ms total, 1,321 ms enc / 179 ms dec; 28-clip suite sum: 29.20 s), Full `q4_1` `auto` is **2.01× faster** on the 25.68 s clip and **1.73× faster** across all 28 `tests/samples.json` clips (**16.86 s** total) with **0/28 transcript differences** (pinned 1-thread Full 10.02 s: `3,970 ms → 1,928 ms`, **2.06× total / 2.18× encoder**). Nano `f16` and `hybrid` both scored **28/28 exact**, `q8_0` **27/28 exact**, and `q4_1` **20/28 exact**.

**AMD Ryzen 7 5800X** (Zen 3, 8C/16T, AVX2/FMA/F16C, no AVX-512), release build, default 8 threads, warm cache, shared host (load average ~20, so single-session medians vary ±15%). JFK is 11.00 s (176,000 samples, 138 encoder frames); the long clip is `tests/audio/en_us-1852__row_000300.wav` (25.68 s, 321 encoder frames). Peak RSS measured with `getrusage(RUSAGE_CHILDREN)` on one warm JFK run including load.

| Model / Quant | JFK total (enc / dec) | JFK RTFx | 25.68 s total (enc / dec) | 25.68 s RTFx | Warm load | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| Nano `q4_1` | 512.0 ms (354.1 / 151.0) | 21.5× | 1170.8 ms (753.2 / 411.5) | 21.9× | ~300 ms | 675 MiB |
| Nano `hybrid` (F16 enc, Q8_0 dec) | 580.0 ms (327.1 / 248.6) | 19.0× | 1255.0 ms (737.1 / 510.5) | 20.5× | ~720 ms | 1.63 GiB |
| Nano `q8_0` | 555.7 ms (346.2 / 204.4) | 19.8× | 1289.8 ms (715.3 / 566.4) | 19.9× | ~450 ms | 1.01 GiB |
| Full `q4_1` | 1911.6 ms (1632.4 / 275.7) | 5.8× | 4323.5 ms (3606.4 / 708.4) | 5.9× | ~1.0 s | 2.67 GiB |
| Full `f16` | 2181.3 ms (1591.5 / 586.9) | 5.0× | — | — | — | — |

Before the AVX2 optimization pass, Nano `q4_1` measured 1128 ms (929 / 195; 9.8×) on JFK and 2889 ms (2283 / 600; 8.9×) on the 25.68 s clip — the current path is ~2.2–2.5× faster overall. Main changes: direct F16C conversion and unchecked u16 reads in SIMD kernels, per-tile weight dequantization (no full-matrix f32 scratch), hoisted RoPE table + AVX2 encoder/decoder attention kernels, vectorized exp-based softmax/SiLU/GLU/RMSNorm/residual, channel-last vectorized subsampler, reused encoder scratch buffers, spin-then-park worker pool, 4-row blocked GEMV for all formats, and default int8-activation decoder GEMV (decoder ~10–20% faster: interleaved A/B JFK 26 tokens ~139 → ~118 ms, 25.68 s ~415 → ~350 ms; microbench `16384x1024` q4_1 29.6 → 52.9 GB/s at 8 threads).

Validation: on Nano's 28-clip `tests/samples.json`, `f16` verbatim **28/28 exact**, `q4_1` **21/28 exact** with the float GEMV and **20/28 exact** with the default int8-activation GEMV (extra difference: `vi_vn-1675` `"she"` → `"si"`; set `LUNATIC_ASR_ACT_Q8=0` for the float path). Full's 28-clip set: `f16` **27/28 exact**, `q4_1` **21/28 exact**; JFK and 25.68 s transcripts are unchanged across both paths. `cpu_live` (CLI + streaming) passes; `model` 104, `lunatic-asr` 16, and `lunatic-local` 33 tests pass; scalar/SIMD parity tests still pass. All seven formats (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`, `hybrid`) transcribe JFK exactly.

Skipped/unchecked: on AVX-512 CPUs, GEMM/GEMV, attention, Q/K norm+RoPE, activations, subsampler convolutions, and `avx512_vnni` Q4_1 encoder GEMM + Q4/Q5/Q8 decoder GEMV all run 512-bit kernels; SMT (`LUNATIC_ASR_THREADS=16`) was tested and is much slower with the spin-wait pool; Full with HTTP `serve`/streaming/chunking was not exercised.

#### OpenAI Whisper Large v3 & Large v3 Turbo on x86_64 CPU (AMD Strix Point, AVX-512 VNNI)

`openai/whisper-large-v3` (`32L+32L`, `d=1280`, `head_dim=64`, `vocab=51866`) and `openai/whisper-large-v3-turbo` (`32L+4L`) also run pure-Rust on x86_64 CPUs via `WhisperCpu` (`crates/model/src/whisper_cpu.rs`), reusing the exact `WhisperMelFrontend` log-mel frontend, GPT-2 BPE tokenizer, `.asrc` cache (`whisper-cpu-<enc>-<dec>`), 512-bit AVX-512 VNNI `Q4_1` / `Q8_0` encoder GEMMs (`LUNATIC_ASR_VNNI=auto` on `d_model >= 1024`), single-pack `Q8_0` cross-KV projection across all 32 decoder layers (`gemm_shared_x`) + IEEE FP16 cross-KV cache (`vcvtps2ph`/`vcvtph2ps`, halving cross-attention DRAM traffic), single-pass block-16 AVX-512 online FlashAttention (`dh=64`, zero heap allocation), batched 4-token prompt prefill (`gemv_batch`), and lock-free dynamic work-stealing across asymmetric Zen 5 + Zen 5c cores. See the [Whisper CPU recipe](../recipes/whisper-v3/whisper-v3-cpu.md).

**AMD Ryzen AI 9 HX 370** (Strix Point, 4× Zen 5 + 8× Zen 5c, AVX-512 + AVX-512 VNNI, 60 GiB RAM), release CPU-only build, default 12 workers, warm `.asrc` cache, 5-run medians via `perf_whisper --warmup 1 --runs 5` on `jfk.wav` (11.00 s, 176,000 samples):

| Model | Quant | Classic 30 s (`T=1500`) total (enc / dec) | RTFx (`T=1500`) | `WHISPER_DYNAMIC=1` (`T=640`) total (enc / dec) | RTFx (`T=640`) | Decode tok/s (`T=1500` / `T=640`) |
|---|---|---:|---:|---:|---:|---:|
| Large v3 (`32L+32L`) | `q4_1` | **1,685.8 ms** (1,358.4 / 323.8) | **6.5×** | **725.1 ms** (451.5 / 271.8) | **15.2×** | **77.2 / 92.0** |
| Large v3 | `q8_0` | **1,747.7 ms** (1,321.0 / 423.0) | **6.3×** | **803.8 ms** (433.1 / 368.9) | **13.7×** | **59.1 / 67.8** |
| Large v3 | `hybrid` (F16 enc, Q8_0 dec) | 2,863.5 ms (2,436.3 / 423.4) | 3.8× | 1,260.0 ms (890.0 / 368.1) | 8.7× | 59.1 / 67.9 |
| Large v3 | `f16` | 3,354.6 ms (2,638.3 / 712.8) | 3.3× | — | — | 35.1 / — |
| Large v3 Turbo (`32L+4L`) | `q4_1` | **1,262.0 ms** (1,202.6 / 55.8) | **8.7×** | **461.2 ms** (412.9 / 46.4) | **23.8×** | **466.0 / 538.9** |
| Large v3 Turbo | `q8_0` | **1,298.2 ms** (1,216.6 / 77.8) | **8.5×** | **466.6 ms** (395.9 / 68.8) | **23.6×** | 334.3 / 377.8 |
| Large v3 Turbo | `hybrid` | 2,426.3 ms (2,347.3 / 75.0) | 4.5× | 927.9 ms (857.4 / 68.7) | 11.9× | 346.5 / 378.3 |

Parity against the Radeon 890M Vulkan engine on the same Strix Point host: exact token-for-token transcript parity across `q4_1`/`q8_0`/`f16`/`hybrid` on `jfk.wav` (11 s) and 44 s chunked JFK (both `T=1500` and `WHISPER_DYNAMIC=1`), plus **28/28 exact** on Large v3 `q4_1` (**59.8 s** total across 28 clips, **2.13×** faster than f32 encoder baseline), **27/28** on Large v3 `q8_0`, and **26/28** on Large v3 Turbo `q4_1` (**37.7 s**, **2.37×** faster) across the 14-language FLEURS validation set. Turbo `q4_1` dynamic on CPU (`461 ms`, `23.8× RT`) comes within **7%** of the RDNA 3.5 Vulkan iGPU (`429 ms`, `25.7× RT`) on the same chip.

#### TinyASR (`TelegramMessenger/TinyASR`) on x86_64 CPU (AMD Strix Point, 5-Tier SIMD + Vulkan Diarization)

`TelegramMessenger/TinyASR` (38 INT4 Zipformer2/Zapformer language packs, 75 languages, built-in Silero VAD + `tinylid` auto-LID + bounded LRU pack cache) runs pure-Rust on x86_64 CPUs via `crates/model/src/tinyasr/x86.rs` with runtime CPUID dispatch across 5 fallback tiers (`AVX-512 VNNI` → `AVX-512` → `AVX2 + AVX-VNNI` → `AVX2 + FMA` → portable scalar, honoring `LUNATIC_ASR_SIMD` / `LUNATIC_ASR_VNNI`), leaving the GPU free for LLMs and Vulkan Nemotron-3-Diarization. Measured on AMD Ryzen AI 9 HX 370 (Zen 5 Strix Point, `beam = 4`, 4 threads default; all 5 tiers produce identical transcripts):

- **5-tier SIMD ladder** (11.00 s `jfk.wav`, warm single pack): Zipformer2 (`en-ru-uk.tzf.gz`, `--lang en`) `scalar 1,151.2 ms (9.6×)` *(2,497 ms pre-PR)* → `avx2 121.8 ms (90.3×)` → `avx512 112.7 ms (97.6×)` → `avx2+vnni 109.7 ms (100.3×)` → **`avx512+vnni 98.7 ms (111.5× RT)`** (`86.6 ms` / `127.1× RT` at 12 threads); Zapformer (`ko.tzf.gz`) `1,199.6 ms` → **`114.4 ms (96.1× RT)`**.
- **Multilingual `tinylid` auto-LID + bounded LRU (`LUNATIC_TINYASR_MAX_PACKS=2`)** on `PolyAI/minds14` EN (`10.84 s`), DE (`5.85 s`), and KO (`5.21 s`) clips (omitting `--lang` on every call): warm LRU hits **`66.8 ms` (`162.2× RT`)** EN, **`27.9–28.9 ms` (`202–210× RT`)** DE, and **`44.5 ms` (`117.1× RT`)** KO Zapformer; cold `.tzf.gz` pack loads/evictions **`156–207 ms`** (`27–54× RT`).
- **Live HTTP + Vulkan Nemotron-3-Diarization** (`serve models/tinyasr --diarizer models/nemotron-3-diarization`): 2-speaker EN dialogue (`22.84 s`, auto-LID, `verbose_json + diarize=true`, warm LRU hit) completed in **`181.1 ms` (`126.1× RT`)** (`asr_enc = 80.2 ms`, `asr_dec = 43.3 ms`, `vulkan_diar = 28.4 ms` on Radeon 890M, `speakers = 2`, 41 exact-timestamped words). See the [TinyASR x86 recipe](../recipes/tinyasr/tinyasr-x86.md).
- **`tinypar` paragraphs (TPAR4, 790 KB):** ported to `crates/model/src/tinyasr/tinypar.rs` (full-file `format_all`, loaded from `tinypar.tpar[.gz]`, `LUNATIC_TINYASR_PARA=0` opts out); parity with the upstream crate on the real model (5-sentence `predict_probs` and the 9-sentence `format_all` reference text byte-identical); 67.7 s concatenated EN clip `774 ms` (`87.4× RT`, 8 threads default, 8 pieces, 122 words) with a `\n\n` after the third sentence, short clips unchanged.
- **Intel Core Ultra X7 358H (Panther Lake, 16 cores / 16 threads, AVX2 + AVX-VNNI, no AVX-512 → tier `avx2+vnni`):** `jfk.wav` (11.00 s, `--lang en`), compute at 4 threads: `avx2+vnni 137 ms` vs `avx2 163 ms` (VNNI 1.19×) vs `scalar 1,260 ms`, identical transcripts; 8 threads `114 ms` (1.21× over 4; 16 slower). Default threads are now physical cores capped at 8 (`min(physical, 8)`, hybrid-L3-aware, same heuristic as Cohere/Whisper CPU), so a default run uses 8 here (and `88.3 ms` on the 12-core Strix Point instead of `109.7 ms`). INT4 GEMM (`quant_gemm_bench`): 186 GMAC/s on 1 thread (~77 % of 2 `vpdpbusd`/cycle), 535–640 at 4 threads, 640–860 at 8 (4.5× — hybrid P+E ceiling; 4×16 tiles fill AVX2's 16 ymm). Auto-LID capped at 10 s of VAD speech (`MAX_SAMPLES`) after a 56-case check (55/56 identical top-1, the outlier improving `ro 0.156 → de 0.189`): KO 25.8 s clip `lid 73 → 31 ms`, `total 562 → 471–478 ms`; FLEURS EN/DE warm 141–146 ms. New decompressed-file cache (`LUNATIC_TINYASR_CACHE`, `<name>.gz` → `<name>.cache` for packs and the VAD/tinylid companions): CLI wall `365 → 223 ms` (1.64×), `transcribe total 291 → 180 ms` (`37.7× → 61.1× RT`), `load 152 → 42 ms`; auto-LID FLEURS EN/DE/KO warm `161 / 166 / 562 ms` (`62.4× / 60.4× / 45.9×`); HTTP warm with Arc B390 Vulkan diarizer `0.17–0.20 s` (`49.9–73.1× RT`, diar 18–43 ms).

### Qwen3.5 / 3.6 / 3.8 on AMD RDNA 3.5 (Vulkan)

Full end-to-end Strix Point recipe (dense `4B / 9B / 27B` + MoE `35B-A3B`, K/IQ & `NVFP4`, inline MTP vs Wave32 DFlash, `BurstEdit`, `mmproj` vision & `box`, 16K/32K NIAH, `--slots 4` concurrency + prefix reuse, `--kv-snapshot`, and `/v1/systemone`): [`recipes/qwen35-qwen36/qwen35-qwen36-rdna35.md`](../recipes/qwen35-qwen36/qwen35-qwen36-rdna35.md).

Wave32 devices with 16×16×16 FP16 cooperative matrices and FP32 accumulation use batched dense projections, chunked Gated DeltaNet, causal attention and grouped MoE. Large graphs are submitted in smaller batches to stay below the AMD compute-ring watchdog. Image prompts use the same prefill engine with 3D M-RoPE.

On a Radeon 890M (RADV), a 131-token prompt gave the following **single-run** times excluding model loading. Serial means replaying the same IDs through `Qwen35Gpu::step` one at a time, not the old HTTP server. Cosine compares the final vocabulary logits. These are not Strix Halo measurements.

| GGUF | Serial | Batched | Cosine |
|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 4.58 s | 0.29 s | 0.99992 |
| Qwen3.5-9B IQ4_XS | 7.80 s | 0.95 s | 0.99993 |
| Qwen3.6-35B-A3B UD-IQ4_XS | 4.57 s | 0.45 s | 0.99604 |
| Qwen3.8-27B UD-IQ4_XS | 23.89 s | 2.18 s | 0.99998 |

NVFP4 GGUFs (both dense and MoE) load on the same Wave32 Vulkan engine (dense also verified on Intel Arc B390 XMX, see [dense NVFP4 on Arc B390](#qwen35-9b--qwen38-27b-dense-nvfp4-on-arc-b390)). Verified on Radeon 890M (`ctx 4096–8192`, `--no-draft`):
- **Dense:** FreedomAISVR `Qwen3.5-4B/9B-MTP-NVFP4-GGUF` (native NVFP4 blocks; `9B --n-draft 1` accepted MTP drafts, 24 tokens in 2.66 s) and `ggml-org/Qwen3.8-27B-GGUF` `Qwen3.8-27B-NVFP4.gguf` (mixed `F8_E4M3` attention + `NVFP4` FFN/head with scalar `.scale` companions; 972-token prompt first token `9.37 s`, 14 tokens `12.58 s`; `/v1/systemone` `0.997`, `billing`; 24/24 3-slot `qwen35_multislot` parity).
- **MoE (`qwen35moe` & `qwen4exp`):** `ExpsW` / `DenseW` upload per-expert `[n_expert]` and scalar `[1]` `.scale` companions to `gemv_nvfp4_id`, `qwen4_moe_mm` (`FMT=3`), and `qwen4_mm` (`FMT=7`), apply `token_embd.scale`, emit BF16 SwiGLU intermediates from `PF_OP_SWIGLU_F16` when fused `ffn_gate_up_exps` feeds an NVFP4 `down` projection, and fail closed on mismatched `.scale` lengths or unpinned-param MoE streaming. Verified on Radeon 890M with `knoopx/Qwen3.6-35B-A3B-NVFP4-GGUF` (`RedHatAI/Qwen3.6-35B-A3B-NVFP4`, 22.5 GB, 280 `.scale` tensors, resident 22.6 GiB, `3.92 GB/tok` active due to BF16 attention + LM head): greedy HTTP prefill **`400.1 tok/s`** (`466` tok) / **`544.5 tok/s`** (`1,792` tok), `M=1` decode **`15.34 tok/s`**, `--slots 4` (`128` tok E2E) `C=1` **`14.70`** / `C=2` **`25.43`** / `C=4` **`39.62 tok/s`** aggregate (`2.70×`), and `24/24` 3-slot parity (`qwen35_multislot`). Synthetic GPU-vs-CPU parity (`crates/model/tests/moe_nvfp4_vk.rs`): `qwen35moe` split & fused `gate_up` + `M=1/2/4` (`cos > 0.999`, scale-sensitivity and wrong-length `.scale` rejection) and `qwen4exp` (`cos = 0.9996`, `M=1/2/4`). HF NVFP4 directories remain CUDA-only.

Dense Wave32 models with at least 48 recurrent layers (including Qwen3.8-27B) now keep Gated DeltaNet state in FP32 to reduce accumulated rounding error. This doubles recurrent state and checkpoint storage, **not** KV or weight storage. Set `QWEN35_GDN_F32=0` before loading to restore FP16 state. The table above predates this change. Mixed-precision serial, batched and speculative paths can still disagree on close token choices.

The legacy `GpuDecode` IQ4_XS CPU row split (`QWEN_CPU_SHARE`, default `0`) now waits for each GPU wave before running CPU rows. This prioritizes correctness over overlap; it does not enable CPU offload in `Qwen35Gpu`. Inkling on Wave32 keeps Q8 attention-gate weights packed and uses FP32 activations when the attention sink also consumes FP32. Flint and Inkling Wave32 sliding-window prefill anchor key tiles to logical sequence positions so a cache hit does not shift the softmax reduction boundaries.

For greedy text generation, prefer a GGUF with an embedded MTP block (`--n-draft 1`); use `--no-draft` to compare. A matching external DFlash GGUF is **opt-in** for dense Wave32 Qwen3.x targets with Q5_K or Q6_K output heads:

```bash
./target/release/lunatic-local serve models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf \
  --ctx 2048 --draft models/dflash35/qwen35-4b-dflash-Q4_0.gguf --n-draft 7
```

This path supports 128-wide draft heads, context up to 65,536 and blocks up to 16. Partial hits replay the accepted recurrent updates from saved projections, not the entire transformer. Set `LUNATIC_SPEC_PROFILE=1` for per-round proposal counts and draft/verify timings on stderr (DFlash verification includes commit, with recurrent replay also reported separately; MTP verification excludes KV catch-up). It verifies linear proposals against the target, stops scoring after the first mismatch, and switches to serial decode on low acceptance. With `--draft` and no explicit `--n-draft`, targets with hidden width ≥4096 try up to 15 proposals per block; smaller targets try up to seven. The draft model's own block size still applies. Draft reuse requires a matching target checkpoint **and** matching injected draft KV for the entire prefix. The default is linear greedy verification. DFlash can speed up predictable continuations but slow down prose. Batched and serial floating-point reductions differ, so near-tied greedy choices can change. For reproducible comparisons, set `QWEN35_TEST_MODEL` to an absolute GGUF path with a built `.qsc` and run `cargo test --release -p model --test qwen35_wmma prefill -- --ignored --nocapture`.

#### Experimental Wave32 controls

Set these environment variables before loading the model. None is needed for the default path.

- Positive-temperature Qwen3.x DFlash verification with `--draft` is enabled by default on Wave32 RDNA 3/3.5 targets; `LUNATIC_SPEC_SAMPLE=0` disables it, and `LUNATIC_SPEC_SAMPLE=1` enables it on other backends. Each proposal is deterministic. Draw once from the **target** distribution at each reachable row, accept a match, and emit the draw on rejection. The draft shortlist never truncates the target distribution. Uses the ordinary sampler (including its 64-candidate cap), with the same RNG stream through serial fallback. Mixed-precision logits can still produce different text from serial generation.
- `LUNATIC_WEAVER=1` enables a **lazy** greedy fork: rank a runner-up using draft probabilities and verify its remaining continuation only if the target selects it. This saves a new proposal on a hit, not a verifier pass.
- `LUNATIC_WEAVER=parallel` puts a main path and an optional runner-up path in **one target prefill** for greedy Wave32 DFlash. The two paths share their prefix but have separate causal masks, logical RoPE positions and convolution/GDN histories. After scoring, only the winning rows advance state, target KV and draft features. The vocabulary head still scores groups of four, skipping unreachable groups. The verifier uses at most 16 physical rows, with up to four alternate rows. In this mode the default draft cap is 15 even on 4B; `--n-draft` sets a smaller cap. The next proposal width depends on recent acceptance and measured cost versus serial fallback when available. Short tails use serial decode. Sampled requests do not fork.
- `LUNATIC_SPEC_AUTO=1` compares plain, embedded MTP (greedy only) and explicitly loaded DFlash at request boundaries. With `--draft` this can additionally load embedded MTP, increasing memory use. It tries each available mode, then uses smoothed decode time per token, occasionally probing alternatives. It excludes prefill and sink time, ignores short completions and tracks sampled requests separately. Use `LUNATIC_SPEC_PROFILE=1` to see the actual mode. Changing modes can reduce prefix reuse.
- `LUNATIC_QSA_INT8=1` selects INT8 QK WMMA for dense and gathered prefill on supported RDNA 3/3.5 devices with Q8 KV. Queries use 32-channel scales; packed keys feed INT32 dot products, while softmax and PV accumulation stay FP32. This does **not** shrink the Q8 cache or change decode attention. It is experimental: 8,184-token retrieval on the 890M took 11.53 s vs 11.05 s with the default floating-point QK (two-run means).

Qwen3.x Wave32 reuses recorded graphs for prefill, verification and recurrent replay. Bounded groups of up to four submissions share a host wait; this is single-request execution, not continuous batching. DFlash appends accepted KV injection to the next draft submission.

### Qwen3.5 / 3.6 / 3.8 concurrent decode slots (`--slots N`, Linux Vulkan)

`Qwen35Gpu` serves `N` concurrent greedy sequences with the same scheme as Qwen4: `--slots N`
(N > 1, capped at 8 rows per pass) gives each slot its own KV region and state slot (`N + 1`
regions, slot 0 stays the single-sequence scratch), `prefill_ragged_slots` prefills one prompt at a
time into region 0 and syncs only the new KV slice to `slot + 1` (state lands in the slot directly),
and `step_decode_slots` runs one `M = B` trunk pass with the multislot frame (`Q4_RMODE_MULTISLOT`,
smallest recorded graph: `cmd_m1` / `cmd_m2` / `cmd_m4` / `cmd_m8`). Each slot also keeps a frozen
post-prefill GDN/conv snapshot (split right before a trailing `<think>` token when present so ChatML
`reasoning_effort: "none"` Turn 2 extends the cached prefix; `LUNATIC_NO_BATCH_PREFIX=1` opts out),
and `serve` routes returning multi-turn conversations back to their matching free slot via
`batched_slot_hint` (including solo `--no-draft` turns). `--slots 1` keeps the history banks;
sampled, `prediction` (`BurstEdit`), and multimodal requests stay on the `c = 1` path. Q6KP is
disabled while `--slots > 1` (its 5-step screening head is not used for `M > 2`).

Measured on **AMD Ryzen AI 9 HX 370 / Radeon 890M** (RADV), `Qwen3.6-35B-A3B-UD-IQ4_XS`:
- **Throughput** (`serve --no-draft --ctx 1024`, 32-token greedy `/v1/chat/completions`, vs serial
  `--slots 1`): **`34.4 tok/s` aggregate with 3 concurrent requests vs `22.0 tok/s` serial (1.56×)**,
  outputs identical.
- **Per-slot batched prefix reuse** (`serve --no-draft --ctx 8192 --slots 4`, two interleaved
  ~5.2K–5.4K-token conversations, `reasoning_effort: "none"`, Turn-2 submission order reversed B/A):
  Turn-2 (`C = 2`) TTFT **`16,359 ms` → `858 ms` (`19.1×`)**, Turn-3 (`C = 1` solo) TTFT
  **`8,378 ms` → `478 ms` (`17.5×`)**, all 3 turn outputs byte-identical vs `LUNATIC_NO_BATCH_PREFIX=1`.
- **Engine parity** (`crates/model/tests/qwen35_multislot.rs`, `moe_nvfp4_vk.rs`): 8/8 greedy tokens
  per slot on `Qwen3.6-35B-A3B` (`UD-IQ4_XS` & `NVFP4`), `Qwen3.5-4B` / `Qwen3.8-27B`, plus synthetic
  Turn-2 (`>= 8` tok suffix), Turn-3 (`< 8` tok suffix), interleaved `batched_slot_hint`, exact-retry
  miss, and `LUNATIC_NO_BATCH_PREFIX=1` opt-out checks.

**Fixed alongside:** the shared-expert SwiGLU wrote its f32 mirror into the merged gate+up buffer at
stride `n_ff_sh` (a `[M, 2*n_ff_sh]` buffer), overwriting the neighbouring row's up-half — a
cross-slot race for `M > 1` that made batched MoE output non-deterministic. The mirror now goes to a
separate `i_sh_norm` buffer.

```bash
python scripts/rdna_bench.py models/Qwen3.5-4B/Q*.gguf \
  --draft models/dflash35/*.gguf --ctx 4096 --depths 128 --tokens 32 \
  --temperature 0.75 --seed 42 --task prose --runs 1
```

On a Radeon 890M (same 4B Q4_K_M, single warm HTTP runs, 32 completion tokens, temperature 0.75), counting went from 23.65 to 47.56 tok/s with sampled DFlash; TCP/UDP prose went from 23.69 to 22.64 tok/s and differed in wording. Remove `--draft` for the plain baseline.

To isolate the tree from changes in proposal width, use the same checkpoint, prompt and **explicit** cap on both runs:

```bash
for mode in 1 parallel; do
  LUNATIC_WEAVER=$mode LUNATIC_SPEC_PROFILE=1 python scripts/rdna_bench.py \
    models/Qwen3.5-4B/Q*.gguf --draft models/dflash35/*.gguf --n-draft 15 \
    --ctx 4096 --depths 128 --tokens 64 --task code --runs 2
done
```

The benchmark records requested environment overrides in JSONL. Check `spec weaver` and `spec width` in the server log for actual branch choices and width changes. Predictable runs may use the linear path throughout. Do not interpret a wider counting run as a tree-only gain.

### Wave32 decode and long context

On Wave32, sampled Qwen3.x decode records a logits-only graph. Q6_K planar heads skip the greedy screening and rescoring passes before computing full logits. Other heads skip argmax reduction and readback. Quantized projections also omit the FP32 activation mirror when all consumers use packed Q8. Mixed-format layers retain it when needed.

Radeon 890M, RADV, Qwen3.5-4B Q4_K_M, 16,384 context, Q8 KV. Mean of two warm greedy HTTP counting requests per depth (48 completion tokens). Decode rate is `(completion_tokens - 1) / seconds after first content`; it excludes prefill. Each row compares the **same checkpoint and mode** against `e7bab46`. MTP rows use the separate embedded-MTP checkpoint.

| Prompt tokens | Mode | Before (tok/s) | Wave32 split-K (tok/s) |
|---:|---|---:|---:|
| 109 | Plain | 28.1 | 28.9 |
| 2,029 | Plain | 22.6 | 28.1 |
| 8,173 | Plain | 13.9 | 26.4 |
| 109 | MTP | 48.5 | 50.4 |
| 2,029 | MTP | 38.4 | 48.4 |

These are attention-path measurements, not Strix Halo estimates. A separate 4B `--no-draft` retrieval smoke test recovered a six-digit code near the start of 32,760, 65,528 and 131,032 token prompts (63, 174 and 537 seconds to first content). Qwen4-35B-A3B UD-IQ4_XS recovered it at 2,503 and 8,195 tokens with sparse attention. Repeated filler tests check capacity, not general long-document accuracy. External DFlash matched 40-token counting output on 4B, 9B and 27B, but was not consistently faster than plain decode. Compare on your own prompts.

```bash
bin=target/release/lunatic-local
model=models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf
"$bin" info "$model" --ctx 16384 --slots 1
python scripts/rdna_bench.py "$model" --ctx 16384 --depths 128,2048,8192 --tokens 48 --runs 2
# For the long run, check the larger allocation first.
"$bin" info "$model" --ctx 131072 --slots 1
python scripts/rdna_bench.py "$model" --ctx 131072 --depths 32768,65536,131040 --tokens 12 --task retrieve --runs 1
```

Use `--mode mtp` with an embedded-MTP model or `--draft FILE` for DFlash. `--reuse` adds a follow-up with a shared prefix. JSONL includes reported cached tokens, TTFT, output text and hash, process peak RSS (**not** total GPU memory) and a post-request GPU temperature sample where available.

Wave32 Qwen3.x saves one extra recurrent checkpoint near the end of a multi-chunk prompt, using an existing cache slot. This helps when the last question changes rather than simply appending another turn. On a Radeon 890M, a single 3,068-token retrieval follow-up reused 2,048 tokens. Compared with `c2c4139`, TTFT fell from 3.78 to 1.37 s (plain 4B), 3.99 to 1.36 s (4B-MTP), and 4.00 to 1.37 s (4B with external DFlash). All returned the expected code. These are **cache-hit** measurements, not cold prefill speedups. Reproduce with `--ctx 4096 --depths 3072 --task retrieve --tokens 12 --runs 1 --reuse` and the corresponding mode above.

### Vision on AMD RDNA 3.5 (Vulkan)

Pass `--mmproj /path/to/mmproj-F16.gguf` to `serve` with the matching GGUF model. Check for `"vision":true` in `/v1/models`. The Wave32 path packs the rotated Q/K and V tensors into FP16, pads non-aligned head widths for WMMA and writes unpadded attention output for the projection. Live `/v1/chat/completions` image requests were tested on Radeon 890M with Qwen3.5-4B/9B, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B (72-wide fused QKV) and Inkling-2-Mini (64-wide separate Q/K/V).

### Flint v1.1 & Qwen4-35B-A3B on AMD RDNA 3.5 (`gfx1150` Live / `gfx1151` Strix Halo)

Native Wave32 `16×16×16` FP16 WMMA kernels (`flint_attn_wmma`, `qwen4_mm_wmma`, `qwen4_moe_mm_wmma`,
`qwen4_gdn_chunk_wmma`, `qwen4_qsa_fa_wmma`) with `LOG2E`-folded hardware `exp2` softmax, conditional
`O`-rescale skip, interior-tile mask elision, branchless `ue4m3_half`, and auto-Wave32 enforcement:

| Model (`gfx1150`, 16 CU Radeon 890M, live) | Prefill | Decode / Batch | `/v1/decisions` & `/v1/systemone` (3 Qs) | Notes |
|---|---|---|---|---|
| **Flint v1.1** (`Flint-v1.1-NVFP4.gguf`) | **`985.2`** (`pp512`) / **`1,014.2`** (`pp1024`) | **`38.8 t/s`** `c=1` (`36.9 t/s` @ 4K NIAH) · **`87.0 t/s`** `c=16` | **`1.33 s`** / **`1.32 s`** (`61–64%` KV hit) | **+42% faster prefill** than ArifiLabs `llama.cpp` v1.2.2 on Radeon 890M (`708.8`); 4K & 8K NIAH PASS; scales to `~116–130 t/s` `c=1` / `~260–295 t/s` `c=16` / `~4,000+ t/s` `pp2048` on 40-CU Strix Halo (`gfx1151`) — [`recipes/flint-v1.1/flint-v1.1-rdna35.md`](../recipes/flint-v1.1/flint-v1.1-rdna35.md) |
| **Qwen4-35B-A3B / Swift-Qwen4-35B-A3B** (`UD-IQ4_XS` / `GSQ-RCO-IQ3_S` + zero-copy `mmap` Engram PLE) | **`599.5 t/s`** (`pp512`: `66.5 ms` 30L GDN + `7.1 ms` 10L QSA + `0.99 ms` 40L `moe_sort`) | **`26.9–27.2 t/s`** plain (`M=1`) · **`42.3–42.6 t/s`** MTP (`M=2`, 100% parity) · **`39.4 / 34.6 t/s`** sampled code/prose · **`131.0–132.0 t/s`** `M=8` verify (**`88.1 t/s`** `BurstEdit` HTTP) | **`1.24 s`** / **`0.44–1.21 s`** (`64%` KV hit, **6.2× faster** vs scalar!) | Full RDNA 3.5 Wave32 WMMA + FP16 GDN + `ReplaySSM` (`batch_m=8`, `19.30 GiB` GPU, `0 GiB` VRAM PLE), coherent `HOST_CACHED` UMA readback (`199×` faster), 4-row `SINGLE_BLOCK` `K=256` `Q6_K` HC-up, single-pass batched `Q6KP`, 128-bit `ivec4`/`uvec4` Q8/Q4_K/Q5_K & 16-lane LDS `IQ3_S`/`IQ3_XXS`; scales to `~70+ t/s` plain / `~110+ t/s` MTP / `~340+ t/s` `M=8` / `~1,500+ t/s` `pp512` on 40-CU Strix Halo (`gfx1151`) — [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md`](../recipes/qwen4-35b-a3b-rdna35.md) |
| **Inkling 2 Mini** (`UD-IQ4_XS`) | **`656.9 t/s`** (`pp2048`) | **`31.7–35.2 t/s`** DSpark (**`30.0 t/s`** `T=0.7` sampled, `+10.9%`) · **`203.9 t/s`** `c=48` | **`1.81 s`** / **`1.40 s`** | Wave32 `pipe_q8_m_rows`, coherent `HOST_CACHED` UMA logit readback, `LOG2E`/`exp2` + conditional `O`-rescale skip in `ink_attn_prefill_wmma` & `ink_attn` |
| **Hy-MT3-1.8B** (`Hy-MT3-1.8B-Q4_K_M.gguf`) | **`1,815 t/s`** (`pp512`, INT8 WMMA) · **`1,707 t/s`** (`pp2048`) | **`54.4 t/s`** `c=1` (`46.6 t/s` @ 3.5K) · **`286.1–300.5 t/s`** `c=16` (`LUNATIC_HY_BATCH=16`) | **`0.20 s`** cold / **`0.11 s`** warm | **92.1–93.2% of raw DRAM ceiling** (`72.9–73.7 / 79.10 GB/s`); `Q6KP` screened LM head, GQA-4 split-K, segmented `eval_logits_batch` & shared-prefix batching — [`recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md`](../recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) |
| **Muse Glimmer 1.5 30B** (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) | **`185.5 t/s`** (`pp512`, `181.1` `pp2048`, 2-stage INT8 WMMA) | **`5.34 t/s`** plain (`M=1`, `96.7%` DRAM) · **`18.42 t/s`** DFlash-2 tree (`M=8`, `avg_accept=4.33`, **3.48×** over M=1) · **`13.54–30.56 t/s`** live HTTP (`code` / `BurstEdit`) | supported | **93.17% of raw DRAM ceiling** (`73.70 / 79.10 GB/s`) across full 57-layer speculative step (`14.69 GiB` @ `ctx=32768`, `Q8_0` KV); scales to `~50+ t/s` on 40-CU Strix Halo (`gfx1151`, `230 GB/s`); Vulkan prefill supports K-quants (Q2_K..Q6_K), `Q8_0` and `IQ4_XS` (INT8 WMMA; real-checkpoint numbers below), other IQ*/low-bit formats stay CUDA/Apple-only — [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rdna35.md`](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rdna35.md) |

**Muse Glimmer Vulkan parity checks (Radeon 890M, `Q4_K`, `--ctx 4096`):** live-KV prefix reuse restored `cached_tokens=67` on a second turn without DFlash and `cached_tokens=68` with DFlash; `systemone` shared-prefix batch works (`noul=0.981`, `team=billing`). A `"prediction"` `BurstEdit` request generated 24 tokens in `1.13 s` (48 cached) vs `4.53 s` plain (65 cached), identical output; DFlash greedy 24 tokens took `1.76 s`; sampled DFlash (`T=0.6, top_p=0.95, seed=42`) completed (`Hello`). Prefix reuse with DFlash requires the draft state to match the reused prefix. Single-pass segmented `eval_logits_batch` (with batched 8-row `v8_lm` head) is active on Vulkan (`Q = 8` warm `/v1/systemone` `1,650 ms` vs `2,277 ms` for `8 × Q = 1` = `1.38×`, `0.00000000` order-invariance delta). Not yet implemented on Vulkan: paged multi-slot KV (`mmproj` vision is supported on AMD RDNA 3/3.5 Wave32).

**Muse Glimmer 1.5 30B 50L Vision (Radeon 890M, `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `3,438 MiB` Q8_0 / `5,023 MiB` F16):** full-layer W8A8 INT8 WMMA (`qkv`/`o`/`up`/`dn`, fused `bias + gelu + per-32-block Q8_0` for `dn`, `>= 1024` patches) + 64-dispatch chunking for `>= 2048`-patch passes (avoiding `amdgpu`'s 2 s lockup timeout at `1120×840`): warm encode **`197.7 / 511.2 / 1,158.7 / 2,806.4 ms`** at `224×224 / 448×448 / 784×560 / 1120×840` (`1.47× / 1.52× / 1.42×` over `Q8=16` and `1.28× / 1.60× / 1.51×` over `Q8=0` at `448×448`..`1120×840`; W8A8 oracle `cos = 0.999853`). HTTP `serve` (`Q4_K` + `DFlash-2`, `--ctx 4096`): fresh `448×448` `5.26 → 17.01 tok/s` (`3.23×` decode, `20.88 → 8.36 s` wall, byte-identical), repeated image TTFT `2,771 → 262 ms` (`cached_tokens = 322/323`), `1120×840` DFlash-2 `15.94 tok/s`, `/v1/systemone` `noul`/`choice`/`box` verified ([recipe](../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rdna35.md#multimodal-vision-mmproj-muse-glimmer-15-30b-q8_0gguf-50l-vit)).

**Real `Q8_0` / `IQ4_XS` checkpoints (Radeon 890M, `ctx 4096`, AtomicChat `Muse-Glimmer-1.5-30B-{Q8_0,IQ4_XS}.gguf` + `--draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`):** same-run comparison against the local `INT4-Q4_K` target (`perf_glimmer --n-gen 128`, default prompt; HTTP is `serve --draft` + `/v1/chat/completions`, `temperature 0`, `reasoning_effort: "none"`, `max_tokens 128`, including 62-token prompt prefill):

| Target | Prefill `pp512` / `pp2048` | Plain `M=1` decode | DFlash-2 Tree (`--n-gen 128`, exact SHA-256 vs linear) | `--parity` (CPU F32, 4 tok) | `--gpu-parity` `verify_block16` | HTTP + DFlash-2 Tree (`code` / `turn2` / `BurstEdit`) |
|---|---|---|---|---|---|---|
| `Q4_K` (reference) | **`185.5`** / **`181.1 t/s`** | `5.28–5.30 t/s` (`189 ms/tok`) | **`18.42 t/s`** (`tree=8`, `avg_accept=4.33`, `propose 25.7`, `verify 200.9`, `commit 3.1 ms`; linear `13.84 t/s`) | `4/4` top-1 | `16/16` | **`13.54`** / **`29.54`** / **`30.56 t/s`** (`cached 189/206`) |
| `Q8_0` | **`190.7`** / **`187.5 t/s`** | `2.88 t/s` (`348 ms/tok`) | **`11.89 t/s`** (`tree=16`, `avg_accept=5.36`, `propose 28.6`, `verify 395.2`, `commit 3.3 ms`; linear `8.43 t/s`, `tree=8` `11.39 t/s`) | `4/4` top-1 | `16/16` | **`8.62`** / **`20.89`** / **`19.54 t/s`** (`cached 189/206`) |
| `IQ4_XS` | **`181.1`** / **`180.8 t/s`** | `5.52 t/s` (`181 ms/tok`) | **`15.40 t/s`** (`tree=8`, `avg_accept=3.53`, `propose 27.1`, `verify 199.0`, `commit 3.0 ms`; linear `9.92 t/s`) | `4/4` top-1 | `15/16` (one near-tie: decode `368` `13.94` vs verify `966` `13.86`, `0.57%` margin) | **`13.59`** / **`29.05`** / **`29.17 t/s`** (`cached 189/206`) |

Double-buffered `gemm_kq_wmma.comp` (`1` barrier/iter, raw `uvec4` VMEM prefetch overlapped with WMMA, `pair_tab[256]` 2-nibble LDS LUT for `IQ4_XS`, fused `sh_asum` via `subgroupShuffleXor`, `GRP=2`, `sh_c[16][65]`) lifts isolated `19968×6656×256` INT8 WMMA from `7.89 / 7.78 / 6.06 TOPS` to `10.43 / 11.39 / 10.86 TOPS` for `Q4_K` / `Q8_0` / `IQ4_XS`, lifting `pp512` to `181–191 t/s` across all three formats; `GlimmerGpu::prefill` chains submissions in 160-dispatch batches so multi-kilotoken prefills stay well under amdgpu's 2 s compute ring timeout. Keeping `Q4_MM_Q4K_UNIFORM` Intel-Xe-only and adding Wave32 `gemv_q8` / `gemv_l4t` to DFlash-2 cuts `propose` from `93–116 ms` down to `25–28 ms` and `commit` from `6.6–7.6 ms` to `2.7–3.1 ms`. Best-first DFlash-2 tree verification (`LUNATIC_GLIMMER_TREE=0|8|16`, default `8` for `Q4_K`/`IQ4_XS` and `16` for `Q8_0`, reusing `verify8_cmd`/`verify16_cmd` with `GL_OP_TREE_COMPACT_KV` on side-branch wins + `NR=2` on `M=16` Q4_K + hybrid `ShadowBurstDrafter` `"prediction"` `BurstEdit` bypass) lifts greedy DFlash-2 decode by `+33%` (`Q4_K`), `+41%` (`Q8_0`), and `+55%` (`IQ4_XS`) with bit-identical SHA-256 output vs linear chain. `Q8_0` decode stays ~1.8× slower than `Q4_K`/`IQ4_XS` in proportion to its weight bytes (`27.6` vs `14.6 GiB`, ~94–99% of the 80.5 GB/s DRAM ceiling).

#### Muse Glimmer 1.5 30B + DFlash-2 Bandwidth Breakdown (AMD Radeon 890M `gfx1150`, `79.10 GB/s` raw read)

Measured with `perf_glimmer --dflash models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --n-gen 128` against `vk::probe_bw` (`512 MiB` streaming read = `79.10 GB/s`). Parity verified `4/4` exact top-1 vs CPU F32 oracle (`--parity`) and `16/16` exact argmax match on `verify_block16` vs sequential `M=1` decode (`--gpu-parity`):

| Stage | GPU Weight Bytes | DRAM Floor @ `79.10 GB/s` | Measured | Effective BW | % of Raw DRAM Ceiling |
|---|---:|---:|---:|---:|---:|
| `verify (M=8)` (52L target + 202K `output.weight`, `TWO_ROWS` + `HAS_ASUM` + `uvec4` `params4`) | `14.917 GB` | `188.58 ms` | **`200.3 ms`** | **`74.47 GB/s`** | **`94.15%`** |
| `propose (M=8)` (5L DFlash-2 + 49K shortlist LM head + coalesced BF16 `conv_proj`) | `1.723 GB` | `21.79 ms` | **`24.6 ms`** | **`70.06 GB/s`** | **`88.57%`** |
| `commit` (`fc` + 5L K/V inject via `gemv_kq`) | `0.163 GB` | `2.06 ms` | **`3.1 ms`** | `52.58 GB/s` | `66.45%` |
| **Full speculative step (57 layers + attention + norms + SwiGLU + selector)** | **`16.803 GB`** | **`212.43 ms`** | **`228.0 ms`** | **`73.70 GB/s`** | **`93.17%`** |

### Qwen4 concurrent decode slots on AMD Strix Vulkan

`Qwen4Gpu` on Linux Vulkan serves `N` concurrent greedy sequences from one `M = B` trunk pass:
`--slots N` (N > 1) gives each slot its own KV / index-pool / raw-ring region and state slot
(`N + 1` regions: slot 0 stays the single-sequence scratch used by per-slot prefill and the `c = 1`
path), `prefill_ragged_slots` prefills one prompt at a time into region 0 and copies it to the slot,
and `step_decode_slots` emits a multislot frame (`Q4_RMODE_MULTISLOT`, per-row position `frame[16 + m]`
and slot `frame[24 + m]`, strides in `frame[13..16]`) for the smallest recorded trunk graph that fits
the active rows (`cmd_m1` / `cmd_m2` / `cmd_m4` / `cmd_batch` M=8). `--slots 1` keeps the prompt
history banks + recurrent anchors; sampled and multimodal requests stay on the `c = 1` path (MTP,
DFlash-2, `BurstEdit`).

Measured on **AMD Ryzen AI 9 HX 370 / Radeon 890M** (RADV `STRIX1`, 60.43 GiB UMA),
`Qwen4-35B-A3B-UD-IQ4_XS` (two-shard, zero-copy `mmap` PLE), `serve --no-draft --ctx 1024`,
32-token greedy `/v1/chat/completions`, aggregate tok/s, outputs compared to the same requests run
alone at `--slots 1`:

| concurrent requests | `--slots 1` | `--slots C` | speedup | output vs `--slots 1` |
|---|---:|---:|---:|---|
| C = 2 | `23.8` | `35.4` | 1.49× | identical |
| C = 3 | `23.8` | `38.8` | 1.63× | identical |
| C = 6 | `23.5` | `49.9` | 2.12× | identical |

The gain is sublinear because each token routes to its own experts: MoE weight traffic (most of the
model) still scales with the active rows, while shared/dense weights are read once. Each concurrent
slot also keeps a frozen post-prefill snapshot (`gdn_state`, `gdn_conv`, `ple_conv`, and the aligned
4-row `idx_raw` tail per trunk QSA layer; `LUNATIC_NO_BATCH_PREFIX=1` opts out) and `serve` routes
returning multi-turn prompts back to their matching free slot via `batched_slot_hint`: on the same
Radeon 890M (`--no-draft --ctx 8192 --slots 4`, two interleaved ~5.2K–5.4K-token conversations,
Turn-2 order reversed B/A), Turn-2 (`C = 2`) TTFT dropped **`18,411 ms` → `463 ms` (`39.8×`)** and
Turn-3 (`C = 1` solo) TTFT dropped **`9,439 ms` → `269 ms` (`35.1×`)**, with byte-identical outputs
across all 3 turns vs `LUNATIC_NO_BATCH_PREFIX=1`. Engine parity (`crates/model/tests/qwen4_multislot.rs`,
`moe_nvfp4_vk.rs`): three independent prompts × 8 greedy tokens decoded 3-at-a-time match
single-sequence runs **8/8 per slot**, plus synthetic non-multiple-of-4 (`39`-tok) Turn-2/Turn-3
snapshot parity, `batched_slot_hint`, and opt-out checks. `info --slots N` budgets the extra scratch
region and per-slot snapshot state. Recipe:
[`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md).

### Inkling-2-Mini concurrent decode slots (`--slots N`, Linux Vulkan)

`InklingGpu` (`--slots N`, N > 1) keeps each slot's full-KV and SWA-KV pools in place and adds a
GPU-resident per-slot frozen post-prefill snapshot (`i_conv_state` plane + `i_k_swa`/`i_v_swa` SWA
ring, ~15.5 MiB/slot; `LUNATIC_NO_BATCH_PREFIX=1` opts out). When a chat prompt ends with
`<|message_model|>` in its last 16 tokens, `prefill_ragged_slots` snapshots right before the
generation scaffold (Phase 1 `[pos0..snap_end)` → snapshot → Phase 2 `[snap_end..len)`) so Turn N+1
strictly extends the cached prefix after history strips the effort-0 thinking scaffold, and `serve`
routes returning turns to their matching free slot via `batched_slot_hint` (including solo `--no-draft`
turns).

Measured on **AMD Ryzen AI 9 HX 370 / Radeon 890M** (RADV), `Inkling-2-Mini-UD-IQ4_XS.gguf`,
`serve --no-draft --ctx 8192 --slots 4` (`info`: `18.05 GiB`), two interleaved ~4.5K-token
conversations (`reasoning_effort: "none"`, Turn-2 submission order reversed B/A): Turn-2 (`C = 2`)
TTFT **`41,133 ms` → `587 ms` (`70.1×`)**, Turn-3 (`C = 1` solo) TTFT **`20,844 ms` → `525 ms`
(`39.7×`)**, all 3 turn answers byte-identical vs `LUNATIC_NO_BATCH_PREFIX=1`. Engine parity
(`crates/model/tests/inkling_gpu.rs`, `inkling_gpu_batched_slot_prefix_reuse_and_hint`): **8/8 exact**
on both slots after 270 decode steps wrapping the 256-entry SWA ring, plus pre-`<|message_model|>`
split, `reset_state`, and `LUNATIC_NO_BATCH_PREFIX=1` checks. Full Strix Point Inkling recipe
(plain vs `dspark` Q8_0, `BurstEdit`, `mmproj` vision & `box`, 15K/30K NIAH, `--slots 4` scaling,
and `--kv-snapshot`): [`recipes/inkling-2-mini/inkling-2-mini-rdna35.md`](../recipes/inkling-2-mini/inkling-2-mini-rdna35.md).

### Vulkan Environment Tuning Knobs

| Variable | Default | Description |
|---|---|---|
| `LUNATIC_WMMA` | `1` *(when supported)* | Set `0` to force portable `dp4a` / scalar prefill shaders instead of `VK_KHR_cooperative_matrix`. |
| `LUNATIC_PLD` | `1` | Prompt Lookup Decoding (`>=10`-tok suffix match + `M<=64` WMMA burst verify; `0` disables). |
| `LUNATIC_ADAPTIVE_DRAFT` | `1` | Confidence-gated DSpark early-stopping (`0` forces fixed `n_draft` depth). |
| `LUNATIC_SLOTS` | `1` *(or `--slots N`)* | Number of concurrent sequence KV/conv slots (`1..64`, auto-capped to `maxStorageBufferRange`; `LUNATIC_NO_BATCH_PREFIX=1` disables per-slot batched prefix snapshots on Qwen4, Qwen3.5/3.6 and Inkling). |
| `LUNATIC_ATOMIC_F32` | `0` *(opt-in `1`)* | Set `1` to enable hardware GL2 `atomicAdd` MoE down-projection accumulation in prefill. |
| `LUNATIC_VK_GFX_QUEUE` | `0` | Set `1` to use the Graphics+Compute queue instead of the dedicated Async Compute (`ACE`) queue. |
| `LUNATIC_PREFILL_CHUNK` | `auto` (`2048` on ≥24G WMMA) | Override maximum prefill token chunk size. |
| `LUNATIC_HY_BATCH` | `1` *(opt-in `2..16`)* | Coalesce up to `N` (`2..16`) concurrent greedy Hy-MT3 translation requests into shared-prefix INT8-WMMA prefill + lockstep `M=B` decode. |
| `LUNATIC_HY_FP16_MM` | `0` | Set `1` to force the universal 23-format `qwen4_mm` FP16 WMMA/XMX prefill path on Hy-MT3 instead of `gemm_{q8,kq}_wmma` INT8 WMMA. |

## Benchmarks (Intel Panther Lake — Arc B390 iGPU)

Measured on Core Ultra X7 358H / Arc B390 iGPU (30 GiB unified RAM, `ttm.pages_limit=5997757` ->
23.16 GiB Vulkan heap, 102 GB/s measured streaming ceiling, Mesa 26.2.5 ANV Vulkan 1.4, kernel
7.2.15) against clean upstream `llama.cpp` Vulkan baselines (`-ngl 99 -fa 1`). Full architecture
notes, Intel Xe3 fixes & multi-context-length sweeps (`512 → 125K`) in
[`docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md`](./superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md)
and step-by-step recipes ([Qwen4 / Swift-Qwen4 / DFlash 2](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md),
[Qwen 3.5 / 3.6 + Vision](../recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md)).

### Qwen3.5-9B / Qwen3.8-27B dense NVFP4 on Arc B390

Dense `NVFP4` GGUFs run on the Arc B390 through the same Wave32/XMX `qwen35` Vulkan engine: decode `gemv_nvfp4_id.comp` (subgroup-32 pipe) and prefill `qwen4_mm` `FMT 7` with the `.scale` companion as `aux_in`. No kernel changes were needed — the dense NVFP4 XMX GEMM was already covered by `flint_ops` and `flint-v1.1`; the catalog simply did not list `intel-arc`.

| Checkpoint (`ctx 4096`, `temperature: 0`) | Memory | Prefill (494 tok) | Decode (greedy) | Oracle |
|---|---:|---:|---:|---|
| `FreedomAISVR/Qwen3.5-4B-MTP-NVFP4-GGUF:qwen35-4b-mtp-nvfp4.gguf` (`Qwen3.5-4B`, inline MTP) | `2.51` w / `3.18` GiB total (`mtp` line: Q4_K draft head `0.09 GiB`) | `566 ms` = **`1,101 tok/s`** (623 tok) | default `22.8 ms/tok` = **`43.9 tok/s`**; `--no-draft` `29.3 ms/tok` = `34.1 tok/s` (inline MTP `1.29×`) | coherent ("Paris", thinking prose on the long prompt) |
| `FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF:qwen35-9b-mtp-nvfp4.gguf` (`Qwen3.5-9B`, inline MTP) | `5.07` w / `5.73` GiB total | `837 ms` = `590 tok/s` | `~47 ms/tok` = **`21.2 tok/s`** (default / `--no-draft` / `--n-draft 1`: `47.2 / 47.3 / 47.1 ms/tok`, no measurable MTP gain) | same opening sentence as its `Q4_K_M`; greedy text identical with and without MTP; llama.cpp refuses the file (no `.scale`) |
| `ggml-org/Qwen3.8-27B-GGUF:Qwen3.8-27B-NVFP4.gguf` (mixed `F8_E4M3` + `NVFP4`, `.scale`) + `mtp-Qwen3.8-27B-Q8_0.gguf` donor | `17.66` w / `18.53` GiB total | `3.30 s` = `150 tok/s` (`882 tok` in `4.93 s` = `179 tok/s`) | `--no-draft`: `~189 ms/tok` = **`5.3 tok/s`** (`~101 GB/s`, 99% of the DRAM ceiling). Donor MTP (automatic; 100% draft acceptance on the counting prompt): **`113 ms/tok` = `8.8 tok/s`** (colors) / **`95.6 ms/tok` = `10.5 tok/s`** (counting) = `1.62x` / `1.84x` over the same-session `--no-draft` (`183.1` / `179.2 ms/tok`) | greedy text **byte-identical to `llama.cpp` Vulkan** (`b50-e339c7d` `llama-server /completion`) on two prompts, and identical with and without MTP |

- **Oracle:** `build-vulkan/bin/llama-server` (llama.cpp Vulkan, raw `/completion`, `temperature: 0`). 27B NVFP4: plain prompt `'The capital of France is'` → `' Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome.\nThe'` and the ChatML prompt → `"The capital of France is **Paris**."`, identical in both engines (20 and 40 tokens). `llama-cli -st -p` is unusable as an oracle here: it wraps the prompt in the chat template and emits a `<think>` monologue on both NVFP4 and IQ4_XS.
- The `FreedomAISVR` 9B file carries no `.scale` companions (implicit 1.0); llama.cpp refuses it ("tensor … of type nvfp4 requires a weight scale"), our engine applies 1.0 and answers coherently. The same vendor's 4B NVFP4 file does the same at `43.9 tok/s` decode / `1,101 tok/s` prefill.
- **`/v1/systemone` on the 9B NVFP4** (`noul` + `choice` + `score`): `0.64 s` cold, `0.33 s` repeat (prefix reuse), identical answers (`is_duplicate 0.993579`, `owner billing 0.99861`, `urgency score 1.993087`).
- **MTP:** the 9B's inline `blk.*.nextn.*` block is loaded on Vulkan: greedy text identical with and without MTP, and on the Arc the toggle is speed-neutral (`--n-draft 1` `47.1`, default `47.2`, `--no-draft` `47.3 ms/tok`). The 27B auto-discovers the external `mtp-Qwen3.8-27B-Q8_0.gguf` donor (same rule as CUDA: `*mtp*.gguf` sibling / `MTP/`, `blk.*.nextn.eh_proj.weight` dims `[2·e, e]`; its 15 `blk.64.*` block tensors are `0.42 GiB` of Q8_0 — the donor's `token_embd`/`output` are never uploaded — plus the `65,536`-row Q4_K draft LM head copy `0.18 GiB` built from the trunk `output.weight`; `info` now includes both and prints an `mtp` line, 27B `--ctx 4096`: `18.53 → 19.13 GiB` total) and MTP is on by default (`--no-draft` opts out). Dense NVFP4 verify at `m = 2 / 4` reads the weights once (`GEMV_NVFP4_ID_SPV` `M = 1` + `EXTRA_ROWS`, Flint's pattern, grid `y = 1`): `verify_us` `285 -> 186 ms`, so the 27B goes from `5.5-5.6` to `8.8-10.5 tok/s` (`1.62x` on the 3-activities prompt, `1.84x` on the counting prompt where the 1-token draft was accepted 100% of the time). Worst case is bounded: at 0% acceptance a round costs the 7 ms draft plus the 186 ms verify (`193 ms/tok`), ~5% slower than `--no-draft` — still a sound default given the measured acceptance. Donors are tried in sorted order (`discover_qwen35_external_mtp_candidates`): one that fails to open, is not a dense FFN block (`blk.{mi}.ffn_gate.weight` missing) or cannot be sidecar-packed is skipped with a warning and the next `*mtp*.gguf` candidate is tried; with no usable donor the model runs plain `M=1`. `info`'s `external_mtp_footprint` applies the same dense-FFN check. External donors are Linux Vulkan only (the Metal path is unchanged).
- **Int8 XMX dense prefill:** on Intel Xe dense `Qwen35Prefill` projections with Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS weights run `gemm_kq_xmx` (t64/t128 + token-tile-major grid; per-32-block Q8 activations; `LUNATIC_DENSE_Q8=0` opts out) instead of F16 `qwen4_mm`: kernel A/B 1.09–2.58× across 9 Qwen3.5-4B/9B/3.8-27B shapes (max rel diff `3.4–4.4e-3`); fresh-prompt prefill `Qwen3.5-4B-Q4_K_M` 474→347 ms (1.36×), `Qwen3.5-9B-Q4_K_M` 984–1027→642–707 ms (1.45–1.53×), `Qwen3.8-27B-UD-IQ4_XS` 3,397–3,486→1,740–1,867 ms (1.87–1.95×); 3/4 64-token prompts byte-identical to F16, one diverges after 141 chars.
- **Prefill `SWAP_GRID` on Intel Xe:** `Qwen35Prefill` dense GEMMs now dispatch token-tile-major on `coop_mat_i8_xmx` (`LUNATIC_PREFILL_SWAP=0` opts out), keeping one weight block in L2 across its N tiles: `qwen4_mm` F16 kernel A/B 5120×6656×483 5.64–5.91 → 3.85–3.87 ms (1.45–1.54×), 5120×6656×256 2.72–2.80 → 2.21–2.66 ms (1.05–1.23×), 19968×6656×512 1.04–1.12×, 6656×19968×512 1.02×; end to end `Qwen3.5-4B-MTP-NVFP4` (1024-token chunks, fresh ~800-token prompt A–B–A–B) 0.41–0.48 s vs 0.43–0.52 s (~5–8 % faster, identical text); `Qwen3.8-27B-NVFP4` unchanged (128-token chunks are one 128-token tile; swap is a no-op).
- **Head-to-head vs `llama.cpp` Vulkan** (`b50-e339c7d` `llama-server`, same GGUF, same GPU, raw `/completion`, `temperature: 0`, `ctx 4096`; 494-token prompt for prefill, 64 greedy tokens for decode; ours from the `lunatic: done` log line, llama.cpp from its `timings`):

| Model / engine | Prefill (494 tok) | Decode (greedy) |
|---|---:|---:|
| `Qwen3.8-27B-NVFP4` — lunatic-local Vulkan (`--no-draft`) | `3.30 s` = `150 tok/s` | **`189 ms/tok` = `5.3 tok/s`** (`183 ms/tok` = `5.5` same-session; `8.8-10.5` with donor MTP) |
| `Qwen3.8-27B-NVFP4` — llama.cpp Vulkan | `2.66 s` = `186 tok/s` | `201 ms/tok` = `5.0 tok/s` |
| `Qwen3.5-9B-Q4_K_M` — lunatic-local Vulkan | `0.88 s` = `560 tok/s` | **`50.6 ms/tok` = `19.8 tok/s`** |
| `Qwen3.5-9B-Q4_K_M` — llama.cpp Vulkan | `0.98 s` = `502 tok/s` | `57.2 ms/tok` = `17.5 tok/s` |
| `Qwen3.5-9B-MTP-NVFP4` (FreedomAISVR) — lunatic-local Vulkan | `0.84–0.97 s` = `508–590 tok/s` | `47.1–47.3 ms/tok` = `21.1–21.2 tok/s` |

Both engines sit on the same DRAM ceiling for the dense 27B (`~190–200 ms/tok`); lunatic-local is ~11–13% faster on the 9B `Q4_K_M` decode/prefill and ~7% faster on the 27B decode, llama.cpp is ~24% faster on the 27B prefill (larger tiles). Inline MTP on the 9B NVFP4 makes no measurable difference here (`--n-draft 1` = `47.1` vs `47.2 ms/tok`): a dense model streams its weights per trunk step either way.

- An 882-token prompt (7 chunks of 128 on Intel dense `n_embd >= 4096`) prefills coherently with no device reset; at `--ctx 4096` the 27B is `18.53 / 23.16 GiB`.

### Nemotron-3-Diarization on Arc B390

[Standalone F16 diarization](../recipes/nemotron-3-diarization/nemotron-3-diarization-arc-b390.md), excluding model load and WAV decode. Compared the initial Vulkan port (`b2e1528`) with the tuned build (`43a7b35`) in two A–B–B–A rounds. Each cell reports the median of four process medians (`perf_diar --warmup 2 --runs 11 --parity <ref_clip_dir> --json`).

| Local 16 kHz mono input | Original | Tuned | Transformers FP32 comparison (original → tuned) |
|---|---:|---:|---|
| 120 s, alternating English and Spanish speakers, five steps | 98.99 ms (1,212×) | 75.83 ms (1,582×) | 99.98% → 99.98% speech-frame agreement |
| 10 s, one English speaker | 10.59 ms | 10.44 ms | 0.00332 → 0.00259 max probability difference |

The longer clip repeated 11 s of JFK, 0.5 s of silence, 10 s of Spanish speech and 0.5 s of silence, truncated at 120 s. These are local test clips, not the Apple benchmark recordings. Agreement measures parity with the [reference model](../tools/diar_reference/), not diarization error rate against human labels. The short-clip timing difference was within run-to-run variation.

The Intel path uses 128×128 XMX tiles with 256 threads, `SWAP_GRID = 1` (`x = N, y = M` so each 128-row weight block stays hot in Xe3 L1/L2 across token tiles), two split-K slices for both residual projections with register-cached `DIAR_OP_LN_SPLITK` (`d <= 512`), fused FC1 bias/GELU after F16 rounding, register-resident attention queries and probabilities (`asr_attn_xmx.comp`), single-set XMX pipeline compilation (skipping RDNA's `< 512`-row `64×64` pipeline set), and a runtime-dispatched AVX2+FMA 256-point real-to-complex FFT log-mel frontend with batched pre-step-0 extraction. Metal keeps its existing dispatches.

**Follow-up Arc B390 tuning (`8d5c882` → current, Core Ultra X7 358H / Arc B390 PTL, ANV `26.3.1`, Vulkan `1.4.363`):**

Paired A–B–B–A process medians (`perf_diar --warmup 2 --runs 11 --json`; `--warmup 1 --runs 5` for 600 s) on local 16 kHz mono multi-turn synthetic speech-harmonic clips:

| Input | `8d5c882` mean | Tuned mean | Gain | Agreement vs `8d5c882` XMX |
|---|---:|---:|---:|---|
| 10.0 s (1 step, 126 rows) | 10.10 ms (1,002×) | **8.51 ms (1,179×)** | +17.7% | max \|Δp\| 0.00041, 1.00000 binary |
| 27.21 s (2 steps, padded last frame) | 22.08 ms (1,232×) | **19.91 ms (1,367×)** | +10.9% | max \|Δp\| 0.00079, 1.00000 binary |
| 120.0 s (5 steps: mel / steps / total) | 11.37 / 65.14 / 72.29 ms (1,660×) | **5.42 / 60.90 / 65.46 ms (1,834×)** | +10.5% | max \|Δp\| 0.00946, 0.99997 binary |
| 600.0 s (23 steps: mel / steps / total) | 57.32 / 351.75 / 369.28 ms (1,625×) | **27.60 / 327.30 / 341.51 ms (1,758×)** | +8.2% | — |

Model load fell from 285–314 ms (496 ms uncached) to **245–263 ms**. `profile_step(684)` dropped from **15.08 ms to 13.24 ms (-12.2%)**: `attn` 4.14 ms, `fc1_gemm` 2.51 ms (was 2.85), `fc2_gemm` 2.24 ms (was 2.33), `qkv_gemm` 2.16 ms (was 2.37), `ln` 1.05 ms, `o_gemm` 0.84 ms, `rope_split` 0.28 ms, tail ops < 0.35 ms.

Tried and rejected on Xe3 XMX: hoisting `cache_b[2]` into registers in `qwen4_mm.comp`'s XMX loop (+16 GRFs crossed IGC's 128-GRF Small-GRF threshold, halving XVE thread occupancy and slowing `profile_step(684)` from 15.1 to 25.6 ms); switching XMX from `128×128` (`split_k = 2`) to `64×128` (`split_k = 1`) with `DIAR_RESIDUAL` (halved `RM` from 4 to 2 XMX accumulators/subgroup: `fc2` 2.33 → 2.96 ms, step 16.4 ms); fusing `DIAR_QKV_ROPE` into the `128×128` XMX GEMM on long steps (helped 10 s clips, +3.7 ms slower across 5 steps on 120 s due to epilogue barriers; kept as a tested XMX kernel in `nemotron3_diar_ops`); a divergent `if (next > peak)` predicate around accumulator rescaling in SIMD16 `asr_attn_xmx.comp` (each SIMD16 lane is an independent query, stalling systolic DPAS: 120 s `steps` 65.5 → 70.1 ms); 4-subgroup SLM-staged K/V attention (1.4 MiB K+V already fits B390's 16 MiB L2, and `2 × barrier()` per 16 keys serialized subgroups: 4.18 → 4.53 ms); and a persistent spinning CPU worker pool for log-mel chunks (post-job spin contended with the integrated Xe3 GPU for shared APU package TDP).

### Qwen3.6-35B-A3B MoE NVFP4 on Arc B390

MoE NVFP4 GGUF (#295) runs on Intel XMX: `qwen4_moe_mm` `8×16×16` NVFP4 expert prefill + int8 `gemv_nvfp4_id` decode + BF16 SwiGLU intermediates. Verified with `FreedomAISVR/Qwen3.6-35B-A3B-NVFP4-GGUF:qwen3.6-35b-a3b-nvfp4.gguf` (18.35 GiB, 431 NVFP4 tensors, no `.scale` companions), resident on the 23 GiB heap (`non-pool 19,890 MiB` vs `20,275 MiB` safe budget), `--ctx 4096`, greedy, warm: 623-token prefill **`1,063 tok/s`** (`first_ms 586`), decode **`76.9 tok/s`** (`13.0 ms/tok`) vs the `UD-IQ4_XS` MoE baseline's `984 tok/s` / `34.4 tok/s` — ~2.2× decode. The `.scale`-companion file (`20.95 GiB`, `knoopx`) does not fit resident on this heap and runs via **NVMe MoE streaming** instead (per-expert `.scale` bundles now pin their expert params so the streamed id word carries the logical expert id, `non-pool 6278 MiB`, `vulkan (qwen35moe+moe-stream)`; the compact direct-GGUF layout cannot pin params and is refused with an actionable message): streamed 624-token prefill `755 tok/s` (`first_ms 827`), decode `18.4 tok/s` (vs `1,063` / `76.9` resident `.scale`-free). The `.scale`-free file also falls back to streaming when free RAM drops below the resident plan's safe budget (re-verified on `main` `2cc028fb` with ~21 GiB available, `safe budget 18,525 MiB` < `19,890 MiB`: `vulkan (qwen35moe+moe-stream)` with a `19.4 GB` `.moe.qsc` bundle built on first load → 654-token TTFT `715–905 ms`, `29–34 tok/s` decode over 32 reasoning tokens).

### Muse Glimmer 1.5 30B Vulkan `mmproj` vision on Arc B390

The 50-layer `muse_glimmer_vision` tower runs on Intel XMX: `pipe_q4_mm_acc` ViT GEMMs (N-tile-major `SWAP_GRID`, now honoured by the Xe XMX `qwen4_mm` path: 1.04–1.14× on the real 50L encoder, 448×448 451→398 ms, 784×560 987→864 ms), `vit_rope_wmma.comp` F16 Q/K/V and XMX cooperative-matrix windowed attention (`COHERE_OP_ENC_ATTN` on `asr_attn_xmx.comp`, d_head 96, per-row window bounds). Profiling (`LUNATIC_PROFILE_VISION=1`, 4-layer real-shape bench) put the generic `VIT_OP_ATTN_BIDIR_F16` fallback at 76–86 % of the encode (32.7 ms/layer at 256 tokens, 129 ms at 1200); with XMX attention it is 1.1 ms / 3.9 ms (29–33×), so the encode is now GEMM-bound. Measured with `models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (`--ctx 8192`, 15.70 GiB trunk + ~1.6 GiB projector, 23.16 GiB heap), `temperature: 0`, `reasoning_effort: "none"`, `--no-draft`, 640×488 `llama.cpp/tools/mtmd/test-1.jpeg` (300 vision tokens):

| Check | Result |
|---|---|
| OCR / comprehension | headline `MEN WALK ON MOON`, date `NEW YORK, MONDAY, JULY 21, 1969`, sub-headline `ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG` — all exact |
| Flipped copy of the image | "An upside-down front page of The New York Times newspaper." (digest isolation, no leakage) |
| `/v1/systemone` (`noul` + `choice` + `box`) | `has_text 0.9998`, `nytimes 0.9995`, `box [0.03..0.97] × [0.22..0.42]` |
| `/v1/decisions` (`input_image`) | `is_newspaper 0.9999`, `nytimes 0.9996` |
| Prefix reuse (repeat) | `cached_tokens` 463/464 (chat) and 454/455 (decisions); 3.6 s vs 7.9 s cold |

- **Multi-window images verified**: `glimmer_vision_vk_matches_fp32_oracle_multi_window` (12 windows of 2×3 patches incl. 2-token partials, `cos 0.999968`, `max_abs 0.028`) and the real 50-layer model on upscaled copies of the NYT front page — `784×560` (`631` prompt tok, 4 windows) and `1120×840` (`1271` tok, 6 windows) both quote `MEN WALK ON MOON` / `ASTRONAUTS LAND ON PLAIN; COLLECT ROCKS, PLANT FLAG` exactly (`first_ms` `8.9` / `17.4 s` cold incl. the lazy projector load and prefill).
- **ViT encode ~1.3 s per 640×488 image** (was ~3.5 s; **~1.15 s** with the Xe `qwen4_mm` `SWAP_GRID`, `LUNATIC_VISION_SWAP=0` opt-out: real 50L `mmproj` A–B–A–B warm medians 224×224 128 vs 132 ms, 448×448 **398 vs 451 ms**, 784×560 **864 vs 987 ms**, 1120×840 2,135 vs 2,279 ms), **cached per image in the server** (`VisionEmbCache`: `(FNV-1a 64 of the raw bytes, length)`, FIFO, 8 entries / 96 MiB, shared by chat / `/v1/decisions` / `/v1/systemone`): repeated identical image chat `first_ms` `358–366 ms` (total `1.32 s` for 6 tokens) vs `3,984 ms` for a different image, identical answers; `/v1/systemone` 4.89 s → `0.82 s` and `/v1/decisions` 4.05 s → `0.82 s` on repeat (same scores). First image after startup ~5.8 s (lazy ~1.6 GiB projector materialisation); warm image request first token was `1.46 s` (was `3.56 s`) before the cache. Synthetic 4-layer real-shape bench (`glimmer_vision_vk_bench_real_dims`): 224×224 `27`, 448×448 `111`, 784×560 `246`, 1120×840 `503` ms (was `23 / 187 / 512 / 1512`). Parity vs the FP32 oracle after the change: `cos 0.999969`, `max_abs 0.023` (192 patches).
- **128-token XMX tile:** Glimmer prefill GEMMs above 64 tokens use the `-DXMX_T128=1` compile of `gemm_kq_xmx.comp` (WG 256 = 4×4 SIMD16 subgroups, 64 rows × 128 tokens, 17 KiB shared, `pipe_gemm_kq_xmx_t128`; `LUNATIC_GLIMMER_PF_T128=0` opts out), halving the weight/param loads per output. Kernel A/B (`gemm_kq_xmx_q4k_t128_bench`, bit-identical output): `19968×6656×256` 5.19 → 3.84 ms (1.35×), `19968×6656×1024` 20.75 → 16.15 ms (1.29×), `6656×19968×256` 1.05×, `6656×19968×512` 1.00×, `4096×6656×96` 0.96×. End to end (651-token fresh prompt, A–B–A–B): **2,636–2,789 ms vs 3,608–3,881 ms (1.36–1.39×)**, greedy output identical; toy `glimmer_gpu` 5/5 and both real-checkpoint DFlash-2 tests pass with it active. A 256-token tile (WG 512) was benched and rejected (≈ t128 within noise, slower at small chunks `4096×6656×96` 0.72×).
- **Prefill grid swap:** Glimmer prefill GEMMs now dispatch token-tile-major (`PcGemm.pad = 1`, grid `(token tiles, row tiles)`) so one 64-row weight tile's token tiles reuse it from L2 (`LUNATIC_GLIMMER_PF_SWAP=0` opts out; `gemm_kq_xmx` Q4_K kernel A/B, bit-identical: `4096×6656×256` 2.44 → 1.81 ms (1.34×), `19968×6656×256` 5.05 → 4.34 ms (1.16×), `6656×19968×256` 5.36 → 4.54 ms (1.18×), `19968×6656×512` 9.35 → 8.98 ms (1.04×)). Fresh 801-token prompt A–B–A–B: **4.29–4.68 s (171–187 tok/s)** vs 5.82–7.52 s row-major (1.35–1.5×), greedy output byte-identical. Absolute timings swing ~3× run to run because this laptop's `xe` `power_profile` is `power_saving` (2500 MHz boost for ~5 s, then 900 MHz): compare paired runs.
- Text on the same server: prefill ~170–190 tok/s on a fresh 800-token prompt with the swap grid, ~245 tok/s with the 128-token XMX tile (was ~90–140 before either), decode ~155 ms/tok ≈ 6.4 tok/s plain, 13–39 tok/s with the default DFlash-2 drafter (next section). **DFlash-2 also runs on fresh image prompts** (450-token NYT page, 96-token answer: decode **7.0 → 19.4 tok/s**, total **18.37 → 9.68 s**, answer identical; rounds 1–8 tokens, ~4.3/round), while a repeated image skips the drafter to keep its image-digest prefix cache (`cached_tokens` 449/450, plain path, ~0.4 s first token).
- Catalog / probe list `vision: true` for `muse-glimmer-1.5-30b` on `intel-arc` (`GLIMMER_VISION_VK_HW`); trunk quants: `Q8_0`, `IQ4_XS`, `Q4_K` and `Q5_K` prefill via the XMX int8 coopmat GEMM (`gemm_kq_xmx.comp`, `8×16×32 S8→S32`; quantized-reference parity `max_rel` `7e-6` Q8_0 / `1.3e-3` IQ4_XS; Q4_K/Q5_K add the affine min term via the per-block int8 activation sum), while the per-16-block-scale K-quants (`Q2_K`, `Q3_K`, `Q6_K`) stay on dp4a `gemm_kq.comp`. Q4_K kernel A/B (`gemm_kq_xmx_q4k_vs_dp4a_bench`, row-major grid): 0.99× / 1.20× / 1.98× / 1.14× at `6144×1536×512` / `×2048` / `1536×6144×512` / `8960×1536×512`; end to end INT4-Q4_K 624-token prefill median ~5.1 s (`123 tok/s`) vs 6.9 s (`90 tok/s`) on the dp4a dispatch — ~1.36×, decode unchanged (~6.5 tok/s); with the prefill grid swap above the fresh 801-token prompt is 4.29–4.68 s (1.35–1.5×). ViT W8A8 stays RDNA-only — on XMX (re-checked with the double-buffered kernel) the real Q8_0 mmproj is faster with F16 activations at the largest images (`1120×840` `2.41–2.45 s` W8A16 vs `2.74–2.80 s` W8A8) and only wins at mid sizes (`784×560` `1.25` vs `1.54 s`). End to end, `AtomicChat` `Muse-Glimmer-1.5-30B-IQ4_XS.gguf` (`14.17 GiB`, `--ctx 4096`, `--no-draft`) loads and answers coherently: 624-token prefill `98 tok/s` (`6.39 s`), decode `6.6 tok/s` — parity with `INT4-Q4_K` (`100 tok/s` / `6.5 tok/s`, K-quant dp4a prefill). `unsloth`'s `UD-IQ4_XS` is refused (dynamic mix contains `IQ3_S`); `Q8_0` (`27.6 GiB` weights) exceeds the `23.16 GiB` heap. Kernel-level, `gemm_kq_xmx` (Q8_0 int8) is parity to ~1.16× over the F16 XMX GEMM at Glimmer/ViT shapes (`6144×1536×512` `1.03–1.15×`, `6144×1536×2048` `1.13–1.16×`, wider-K `0.9–1.3×` noise; `gemm_kq_xmx_q8_vs_f16_bench`). Double-buffered staging (ping-pong shared buffers, next 32-block's loads overlapping the multiply; 5-run medians old → new): Q8_0 `8960×1536×512` `5.71 → 4.31 ms` (1.32×), `1536×6144×512` `1.52 → 1.35` (1.13×), `6144×1536×512` `4.06 → 3.99` (1.02×), `6144×1536×2048` `16.26 → 16.39` (0.99×); Q4_K `1.00–1.04×` (staging instruction-bound). Parity unchanged.

### Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390 (XMX, Vulkan)

[Intel Arc B390 recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-intel-arc.md) on a Framework Laptop 13 Pro (Core Ultra X7 358H / Arc B390 `Xe3` iGPU, 30.9 GiB RAM, `23.16 GiB` Vulkan heap, Mesa ANV Vulkan 1.4.363), built `--release --locked`. Official GGUF pair (`Encoder-F16` + `IQ4_NL` LLM, `20.9 GiB` of weights, plus ~`1.7–2 GiB` engine scratch), warm load about `10.5 s` after the one-time `.qsc` sidecar build (`35.7 s` first run). Warm medians of `perf_nemotron_transcribe --warmup 1 --runs 5` on FLEURS clips from Cohere's test set, excluding model loading and WAV decode, with inline MTP enabled.

| Workload (`IQ4_NL` LLM + `F16` PEE, inline MTP) | Mel | PEE enc (63L) | LLM decode | MTP accepted | Total / RTFx |
|---|---:|---:|---:|---:|---:|
| `10.02 s` EN transcribe (`en_us-1671`) | `2.0 ms` | `52.5 ms` (`126f`) | `26.9 tok/s` | `21/21` (`100%`) | **`1.095 s`** (**`9.1×`**) |
| `25.68 s` EN transcribe (`en_us-1852`) | `4.6 ms` | `243.5 ms` (`322f`) | `27.6 tok/s` | `39/42` (`92.9%`) | **`2.135 s`** (**`12.0×`**) |
| `10.02 s` DE transcribe (`de_de-1756`) | `2.9 ms` | `64.9 ms` (`126f`) | `28.5 tok/s` | `26/33` (`78.8%`) | **`1.294 s`** (**`7.7×`**) |
| `10.02 s` DE → EN translate (`--task translate`) | `2.4 ms` | `52.8 ms` (`126f`) | `25.6 tok/s` | `17/21` (`81.0%`) | **`0.956 s`** (**`10.5×`**) |
| `102.7 s` long-form (4× `en_us-1852`, `1285f`, `1355` prompt tokens) | `27.6 ms` | `650 ms` | `57.5 tok/s` | `114/117` (`97.4%`) | **`5.954 s`** (**`17.3×`**) |
| All 28 FLEURS clips (`488.4 s`, 14 languages, one process, `--wav-list`) | — | — | — | — | **`50.01 s`** sum (**`9.8×`** pooled) |

Baseline without MTP (`NEMOTRON_MTP=0`): `10.02 s` EN `1.588 s` (`6.3×`), `102.7 s` `8.894 s` (`11.5×`), 28-clip sweep `75.25 s` (`6.5×` pooled), prefill `482` vs `515 tok/s` on the long clip. Within a few percent of the Radeon 890M recipe on the same clips (`1.111 / 2.007 / 1.335 / 1.054 s`; 28 clips `51.12 s` / `9.6×`).

**Parity:** the PEE encoder matches the same CPU PyTorch reference as the RDNA run at cosine **`0.9999996`** (frame-min `0.999993`, max abs `4.64e-3`, mean abs `1.73e-4` on `fr_fr-1765`, `125 × 2688`; RDNA `0.9999994` / `0.999995` / `0.0044` / `2.8e-4`). All four anchor transcripts (10.02 s EN, 25.68 s EN, DE, DE→EN) are byte-identical to the RDNA recipe. MTP on and off produce identical transcripts on `en_us-1671`, `en_us-1852`, the 102.7 s long-form clip and all **28/28** FLEURS clips; the long clip completes with no device reset inside Xe's 5 s job timeout. `nemotron_pee_ops` passes 9/9 on this device (`pee_mm_rne` at `cos 1.000000` including the `n=1`/`n=17` token tails; the generic GEMM is bit-exact vs CPU on all three shapes).

**Kernels:** the PEE F16 GEMMs run `qwen4_mm.comp`'s Intel XMX `8×16×16` branch via `pipe_q4_mm_acc(Q4_MM_F16, …)` with `pee_mm_layout(gpu)` (`64×64`, wg 128); the PEE ASR attention is the generic threadwise branch of `pee_attn_d128.comp` (`shortAttentionRange`, required subgroup 32, F16 softmax-weight storage points) selected by `f16_m == 8`; diarizer attention uses `asr_attn_xmx.comp`; the 52-layer `nemotron_h_moe` LLM half keeps its existing XMX MoE path at `64×64` tiles. `LUNATIC_PEE_MM=generic` selects a hand-written threadwise `pee_mm_generic.comp` as an A/B: on `fr_fr-1765` warm, XMX `enc = 55.5 ms` vs generic `165.6 ms` (3.0× slower; oracle cosine `0.9999996` for both), so XMX is the default here. `NT_PLAN` reports `heap=23.16 GiB has_20gb=true n_cap=2048 banks=4 m_max=4`.

### Nemotron-3-Diarization on AMD RDNA 3.5 (Radeon 890M)

[Standalone F16 diarization](../recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md) on an AMD Ryzen AI 9 HX 370 with Radeon 890M (`gfx1150`, 16 CUs, 60.43 GiB UMA, `52.43 GiB` TTM limit, Mesa RADV `STRIX1` Vulkan `1.4.363`), built `--release --locked` (default `vulkan` feature). Excludes model load (~0.23 s) and WAV decode. Each row is a warm median after 1 warm-up (`perf_diar --warmup 1 --runs 5 --parity <ref_clip_dir> --json`; the 600 s row uses `--runs 3`) against FP32 Transformers references generated on CPU (`tools/diar_reference/run_reference.py --device cpu --dtype f32`).

| Local 16 kHz mono input | Steps | Total | RTFx | Parity (FP32 reference) |
|---|---:|---:|---:|---|
| 600 s, 4 voices (local clip `long600`) | 23 | 780.0 ms (766.7–782.2 ms across 3 invocations; mel 91.9, embed 15.1, steps 759.4, cache 2.7) | 769× | 0.99898 frame agreement (bound 0.98) |
| 120 s, 4 voices (local clip `en2002b`) | 5 | 169.6 ms (165.5–170.6 ms across 5 invocations) | 707× | 1.00000 frame agreement (bound 0.98) |
| 22 s, 2 voices (local clip `lisp2m`) | 1 | 23.9 ms | 921× | max \|Δp\| 0.0054 (bound 0.02) |
| 10 s, one speaker (local clip `memo10s`) | 1 | 19.9 ms | 502× | max \|Δp\| 0.0012 (bound 0.02) |
| 27.2 s (local clip `odd27_2s1`, last frame padding) | 2 | 48.6 ms | 560× | max \|Δp\| 0.0021 (bound 0.02) |

These are local test clips assembled from `CohereLabs/cohere-transcribe-2.0` FLEURS test audio, not the Apple benchmark recordings or a DER measurement. Agreement measures parity with the [reference model](../tools/diar_reference/), not diarization error rate against human labels. Teacher-forced per-step replay of the four reference dumps matched within worst `|dp|` **0.0053** (bound 0.02); the full GPU live suite (`nemotron3_diar_ops` 12/12, `nemotron3_diar_gpu` 6/6, `diar_live` 2/2, `diar_cli` 2/2, `diar_server` 1/1) passed on this host. Peak memory: 218.9 MiB resident on the GPU at 600 s (the 189.7 MiB F16 weights plus step scratch and the file's 2 KiB / 80 ms embeddings), 440 MB peak RSS.

`profile_step(684)` (one warm `perf_diar --profile` run, median of 15 submits per kind): whole step **31.36 ms**, of which `fc1_gemm` 8.04 ms, `fc2_gemm` 7.59 ms, `qkv_gemm` 6.32 ms, `attn` 4.89 ms, `o_gemm` 3.79 ms, `ln` 1.77 ms, the remaining tail ops < 0.8 ms (RoPE and head split are fused into `qkv_gemm`). The first port measured 48.16 ms for the same step and 236.9 ms (506×) for the 120 s clip.

**RDNA tuning (120 s clip, `--runs 7` A/B unless noted):**

| Change | 120 s total | RTFx |
|---|---:|---:|
| Initial RDNA port (128×128 tiles, split-K 2, x = M grid) | 269.9 ms | 445× |
| Swap grid to x = N, y = M (weight block stays hot in the 2 MiB L2 across token tiles) | 202.5 ms | 593× |
| Per-role layouts (`64×128` fc1/fc2/o, `128×128` qkv) and single split-K slice for `o_proj`/`fc2` | 185.0 ms | 649× |
| Fused residual+bias F32 GEMM epilogue, out-of-range N-tile skip, attention Q-tile hoist | 181.5–183.1 ms | 655–661× |
| Short-step (`< 512` rows) `64×64` layout family; final `--runs 5` row: 179.6 ms | 179.6 ms | 668× |
| Register-cached plain LayerNorm (`D <= 512`, reads `h` once) | ~177 ms | ~680× |
| Fused QKV GEMM + head split + RoPE epilogue (removes the `rope_split` pass and qkv intermediate), A-fragment reuse in the WMMA loop | **169.6 ms** | **707×** |

Four split-K slices were slower (296.9 ms) because LayerNorm's partial-sum add grows. With `BN = 128`, N = 684 has 12% padding waste; skipping fully out-of-range N tiles inside the WMMA loop removed it (the epilogue already guarded those tokens). Short clips have few token tiles, so they use `64×64` tiles while long steps keep `64×128`/`128×128` weight reuse. Tried and rejected: a dedicated BK = 64 F16 WMMA shader (larger shared-memory footprint lowered occupancy, 10–40% slower than `qwen4_mm`'s WMMA path, whose practical peak on this GPU is ~6.1 TFLOPS for this shape mix while pure WMMA peaks at ~21.8 TFLOPS); register-staged double buffering in the scratch harness (slower on fc2/o); `128×128`/512-thread tiles and `BN=256` tiles (8 accumulators/spills; slower); register-prefetching K/V in attention (slower); and a 4-subgroup shared-K/V attention (workgroup barriers serialized the loads; 13.7 ms vs 5.2 ms).

**AMD kernels:** `diar_attn_wmma.comp` is a Wave32 16×16×16 WMMA FlashAttention (two 32-lane waves per workgroup, 32 queries per workgroup, query tiles hoisted out of the key loop, skipped accumulator rescale when the softmax peak is unchanged, and `a3` key-count masking for the padded last frame); `nemotron3_diar_ops.comp` covers RoPE, GELU, head, upsampler and a register-cached LayerNorm. `qwen4_mm` gains four specializations (with matching XMX variants covered by `nemotron3_diar_ops`): `DIAR_GELU` (FC1 fused bias+GELU after F16 rounding, stored through `float16_t` so it stays bit-identical to the separate bias/GELU dispatch on RADV, whose `packHalf2x16` truncates), `DIAR_RESIDUAL` (F32 `o_proj`/`fc2` epilogue adds the previous residual and bias so LayerNorm reads only `h`), `DIAR_QKV_ROPE` (shared-memory head exchange; applies RoPE to Q/K and writes Q/K/V directly in `[head, token, 64]`, bit-identical to the plain GEMM plus `DIAR_OP_QKV_ROPE_SPLIT`), and the `SWAP_GRID` layout switch. Metal dispatches are unchanged.

### Pure decision models on Arc B390 (`pplx-decider-v4` & `Nemotron-3.5-Decision-8B`)

[Perplexity Decider v1.3 / Flash v1.3 and Nemotron-3.5-Decision-8B on Intel Arc B390](../recipes/pplx-decider/pplx-decider-arc-b390.md),
verified 2027-01-01 on the same Core Ultra X7 358H / Arc B390 (ANV Vulkan, 23.16 GiB heap). Both Vulkan
decision engines now honour `qwen4_mm` `SWAP_GRID` on Xe (`LUNATIC_DECIDER_SWAP=0` opts out; answers
bit-identical): `pplx-decider-flash-v1.3` GGUF (`vblanco` Q8_0 5.16 GB + `mmproj` BF16; the Perplexity
HF repos are private) 3-question warm `336–365 → 226–229 ms` (~1.5×), 628-token 1-question `529–576 →
397–400 ms`, `isolated` mode `144 ms`, 1.59 MP vision `5.15 s` (640×488 `0.83 s`), 6,226 input tokens
across 3 separate sequences `7.8 s`; plain IQ4_XS (`strangelab` 2.91 GB) `391–393 → 382–384 ms`.
`Nemotron-3.5-Decision-8B`: GGUF `Q4_K_M` 3-question `959–1,290 → 822–974 ms`, 628-token `1,827–2,352 →
1,606–1,646 ms`; HF `nvidia/...-NVFP4` dir (`--quant native`) `920 ms` / `1,748 ms`, answers match the
GGUF within quantization noise, real 8B GPU-vs-CPU parity `cos 1.000000 mad 0.029469` (`LUNATIC_DECIDER_INT8=0`).
Both engines' dense `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` projections then move onto int8 XMX `gemm_kq_xmx`
(t64, token-tile-major grid, per-32-block Q8 activations; `LUNATIC_DECIDER_INT8=0` opts out), verified
with paired A–B–A–B `/v1/systemone` medians: pplx flash `Q8_0` 3-question `220 → 188 ms` / 628-tok
`352 → 313 ms`, `IQ4_XS` `376 → 192 ms` / `553 → 311 ms` (tiny 1-question `151 → 73 ms`), Nemotron
Decision 8B `Q4_K_M` 3-question `877 → 681 ms` / 506-tok `1,253 → 1,019 ms`; W8A8 shifts probabilities
≤2 points (same top answers; real 8B parity `cos 0.999999 mad 0.074`, Q=1 vs Q=3 invariance kept).
The Vulkan `mistral3` engine's whole-forward single submission also exceeded the Xe ~5 s job watchdog
on long contexts (1,628-token state: HTTP 500 `logical device was lost` at 5.4 s); it now records a
`record_chain` of 32-dispatch chunks and serves 1,628 / 2,228-token states in 6.5 / 11.4 s with warm
short requests unchanged (`~440 ms`). Proxy mode on Arc was verified with both decision families in an
`exclusive_pool` (cold loads 1.0–2.9 s, stops 0.1 s, warm `/v1/systemone` 190–205 ms pplx / 660–850 ms
Nemotron, pplx JSON-array batches, pplx vision via JSON base64, live-response drain on switch; Nemotron
rejects array batches upstream with 400 — pplx-decider-only feature). Design and measurements:
[`docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md`](superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md).
All `pplx_decider`,
`pplx_locate`, `nemotron_decision` and `pplx_decider_serve` tests pass on Arc (`locate` adapter weights
are not publicly redistributable — synthetic tests only; the 27B pplx checkpoint was not downloaded on
this 97 %-full disk).

### Pure decision models on AMD Strix Point (`pplx-decider-v4` & `Nemotron-3.5-Decision-8B`)

[Perplexity Decider v1.3 / Flash v1.3 and Nemotron-3.5-Decision-8B on AMD Strix Point](../recipes/pplx-decider/pplx-decider-rdna35.md),
verified 2026-12-31 on AMD Ryzen AI 9 HX 370 / Radeon 890M (RADV STRIX1, Mesa 26.3.1, Vulkan 1.4.363,
60.43 GiB UMA, 36.29 GiB GPU heap, `--features vulkan`). Both engines use `qwen4_mm` `SWAP_GRID` for
their F16 fallbacks (`LUNATIC_DECIDER_SWAP=0` opts out) and int8 cooperative-matrix dense GEMMs with
per-32-block Q8 activations (`LUNATIC_DECIDER_INT8=0` opts out): Intel Xe `gemm_kq_xmx` and AMD RDNA
3/3.5 `gemm_kq_wmma` (row-major — its non-swap path keeps the GRP=2 L2 swizzle). On RDNA the engines
also repack all int8-canonical dense weights at load into tile-packed per-128-block int8 codes + f32
scales for `gemm_decider_i8_128.comp` (64×128 tile, `BK=64`, 256 threads, single-buffered 21 KB LDS
with register prefetch → 2 WGs/CU and ~14.5 TF/s out of the 20.8 TF/s pure-WMMA roof; coalesced
`ND_OP_QUANT_Q8_128` activations; automatic when heap headroom >= 1 GiB, `LUNATIC_DECIDER_B256=0`
opts out; adds ~0.8–2.6 s load). Both engines also split their per-request dispatch list into token-scaled
`record_chain` submissions (`batch = clamp(32*1024/n_tok, 16, 128)`) so an AMD Strix forward no longer
exceeds amdgpu's 2 s compute ring timeout — before this, >256 tokens per request returned a stale/zero
answer and wedged the next request with `ring comp_1.0.1 timeout` (Intel's 5 s job timeout had hidden
it). `pplx_decider`/`pipe_nd_op`/`pipe_nd_attn` also use RDNA's native Wave64 subgroup instead of
forcing Wave32 (the kernels' 32-lane `warp_sum` stays valid). `pplx-decider-flash-v1.3` (public GGUF
conversions): Q8_0 3-question warm **250 ms** (`342 ms` with `LUNATIC_DECIDER_B256=0`, `431 ms` with
`LUNATIC_DECIDER_INT8=0`), 1,151-token state **904 ms** (`1,273 ms` / `1,578 ms`), 3,307-token state
**2,909 ms** (was `4,304 ms` at 3,013 tok), 1.59 MP vision `1.68 s` warm / `3.22 s` cold, `isolated` `221 ms`;
IQ4_XS 3-question **248 ms** (`366 ms` / `385 ms`; pre-`SWAP_GRID` baseline `716 ms`), 1,151-token state
**913 ms** (`1,309 ms` / `1,517 ms`). `Nemotron-3.5-Decision-8B` Q4_K_M (`b256` on all dense layers):
4-question 587-token request **787 ms** (`1,163 ms` with `B256=0`, `1,981 ms` with
`INT8=0`; Intel Xe non-int8 `877 ms`), 1,231-token **2,104 ms** (`5,139 ms` for 1,146 tok with `INT8=0`),
2,896-token `10.9 s` (pre-packed-64×128); HF NVFP4 directory (`--quant native`,
imports once to `.lunatic-nemotron-decision-v1-native.{gguf,qsc}`) 599-token 4-question `1,889 ms`.
Real 8B GPU-vs-CPU parity `cos 0.999980 mad 0.095572` with `b256` (`cos 1.000000 mad 0.029489` with
`LUNATIC_DECIDER_INT8=0`), same argmax; probabilities track the Intel non-int8 reference within ~1
point (`duplicate 0.998804`, `outage 0.999115`, `owner billing 0.998641`, `urgency high ~0.973`),
Q=1 vs Q=3 exact invariance kept. Kernel A/B (`decider_dense_gemm_bench`): F16 `qwen4_mm` swap vs
int8 `gemm_kq_wmma`, n=288/700: pplx `q 8192×2560` `2.12 → 1.58 ms` (1.34×), `qkv_gate` `3.12 → 2.37 ms`
(1.32×), `ff_gate/up` `2.37 → 1.85 ms` (1.28×), `ff_down` `2.79 → 2.87 ms`, Nemotron `q 4096×4096`
`1.94 → 1.74 ms` (1.11×), `ff_gate/up` 14336×4096 `5.57 → 4.28 ms` (1.30×), `ff_down` 4096×14336
`7.77 → 4.61 ms` (1.69×) / n=700 `17.75 → 9.69 ms` (1.83×); F16 `qwen4_mm` row-major is 2–4× slower
than `SWAP_GRID` on RDNA.

### Nemotron on Arc B390

[Nano and Decision protocol, checkpoints and raw measurements](../recipes/nemotron-3.5/nemotron-3.5-arc-b390.md). At 32K capacity, Nemotron-3-Nano-4B Q4_K_M Responses decode improved from 32.80 to 35.36 tok/s for sampled coding and 31.53 to 34.81 for sampled prose. Each short case matched text, token counts and prefix reuse across four processes. The greedy control was noisy; no greedy or long-context speed claim. Decision-8B Q4_K_M used the unchanged bidirectional scoring path: warm `/v1/decisions` averaged 444 ms for one question and 1,543 ms for four. All per-question probabilities matched after reversal.

### Inkling and Flint sampled readback on Arc B390

Core Ultra X7 358H on AC, 32 GB UMA, ANV 26.3.1. Mean Responses decode tok/s across two fresh processes per build. The [raw measurements](../recipes/arc-b390-readback-2026-12-20.csv) include TTFT, wall rates and hashes. Only compare like scopes: `short` is A/B/B/A (A and D baseline, B and C candidate); `long-pair` checks correctness only. Each sampled gain exceeded both within-build spreads in both pairs. Greedy differences were within noise.

| Target | Sampled code | Sampled prose | Greedy control |
|---|---:|---:|---:|
| [Inkling-2-Mini UD-IQ4_XS + Q8_0 DSpark](../recipes/inkling-2-mini/inkling-2-mini-arc-b390.md#sampled-dspark-readback-2026-12-20) | 23.51 → 28.59 | 21.00 → 25.82 | 40.34 → 40.43 |
| [Flint v1.1 NVFP4](../recipes/flint-v1.1/flint-v1.1-arc-b390.md#sampled-scalar-readback-2026-12-20) | 45.03 → 54.97 | 44.32 → 55.30 | 55.29 → 55.46 |

Reproduce using `9ad0f03` and `fbfad3e`: `cargo build --release --locked --features vulkan -p lunatic-local --bin lunatic-local`, then `target/release/lunatic-local serve "$GGUF" --host 127.0.0.1 --port 18099 --ctx 32768 --slots 1 --no-mmproj`. Keep Inkling's sibling draft (default depth 3) and leave `LUNATIC_SUFFIX` unset for Flint. Follow the [seeded Responses protocol](../recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md#reproduction-and-checks). The long pair used `--context-file` with `crates/model/src/sample.rs` and `crates/vk/shaders/gemv_q8.comp` concatenated in that order. Only the single-row readback preference changed for Flint; measurements used the scalar path before the separate diagnostic verifier allocation was restored. The [Glimmer CLI](../recipes/glimmer-1.5-arc-b390.md#xe-greedy-readback--2026-12-20) uses a different graph; its `cli` rows are not HTTP results. `excluded` identifies the rejected Glimmer server experiment.

<details><summary>Checkpoint SHA-256</summary>

```text
374970bf6f151fc50da49419751c3e77b82e373a3b9445ded617bd386cd12163  Inkling-2-Mini-UD-IQ4_XS.gguf
3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0  dspark-Inkling-2-Mini-Q8_0.gguf
f4a6e31e25ceb96a9b774d3981242e9fc702cb85003290d355cc917e94ed8529  Flint-v1.1-NVFP4.gguf
b44f532a185ad2cef67742b4f844a179c75e3e973b4cfd8025fdcb796d17259a  Flint-DFlash2-Q8_0.gguf
ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```
</details>

### Muse Glimmer 1.5 30B INT4 on Arc B390

[December 19 snapshot and reproduction commands](../recipes/glimmer-1.5-arc-b390.md) · [60 measurements, prompt IDs and output hashes](../recipes/glimmer-1.5-arc-b390-2026-12-19.json). Linux 7.3.6, Meta Q4_K, 8K context, single-user greedy text, three runs per cell. The source-only Intel harness is now `perf_glimmer_xe`, separate from the Radeon `perf_glimmer` above. The table reports median decode tok/s, not prompt or HTTP throughput.

| Prompt → output tokens | llama.cpp plain | Xe plain | llama.cpp DFlash-2 | Xe DFlash-2 |
|---|---:|---:|---:|---:|
| Code 16 → 64 | 5.48 | 6.55 | 11.03 | 14.17 |
| Prose 19 → 64 | 6.24 | 6.58 | 7.36 | 12.72 |
| README 512 → 64 | 6.25 | 6.18 | 13.47 | 15.50 |
| Retrieval 2,333 → 43 | 6.32 | 4.30 | 18.99 | 21.76 |
| Code 16 → 256 | 6.42 | 6.45 | 15.95 | 16.83 |

Xe DFlash-2 matched all 1,473 Xe plain output IDs. Against llama.cpp, the first three cases matched throughout; retrieval differed at token 43 and sustained code at token 100. Faster speculative decode did not always mean faster completion: retrieval took about 12.24 s including prefill vs 9.54 s for llama.cpp. [Meta Muse Inference](https://github.com/meta-models/muse-inference) does not list Intel GPU support; no direct speed comparison was made.

### Muse Glimmer 1.5 30B DFlash-2 on Arc B390 (`serve`)

`serve` on Linux Vulkan auto-discovers the sibling `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`--draft <path>`, `--no-draft` override) and runs it with `Qwen4DFlash2Gpu` (canonical Q4_K on the batched dp4a `gemm_kq` kernels for the Xe `propose` block; target verify at `M = 8` tree by default). Measured on **Core Ultra X7 358H / Arc B390** (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `--ctx 8192`, `temperature: 0`, `reasoning_effort: "none"`, SSE requests, fresh server per mode):

| Prompt (completion tokens) | `--no-draft` decode | Default DFlash-2 | Speedup |
|---|---:|---:|---:|
| Count 1–40 then done (120) | 6.5 tok/s | **40.6 tok/s** | 6.2× |
| Python reverse-list + explanation (111 / 120) | 6.5 | **18.2** | 2.8× |
| Why the sky is blue (43) | 6.3 | **14.6** | 2.3× |
| Capital of France + longest river (19) | 6.1 | **22.5** | 3.7× |
| Months of the year (23) | 6.1 | **36.3** | 6.0× |

- **Five-prompt wall 49.99 s → 18.51 s (2.70×)**; 69 rounds × **4.80 tokens/round**, propose `29.6 ms` + verify `165.4 ms` + tap commit `~7 ms` ≈ 202 ms per round (the M=8 verify reads the 15.7 GiB trunk once at ~95 GB/s = the DRAM ceiling; the drafter propose reads the 1.8 GiB drafter + LM-head shortlist at ~79 GB/s). `LUNATIC_GLIMMER_TREE=16`: 23.57 s (5.53 tok/round, propose 29.4 + verify 235.2 ms); `LUNATIC_GLIMMER_TREE=0` linear: 24.55 s (counting 52.7 tok/s, prose 8.5).
- **Xe tuning:** the drafter's 16-token propose runs canonical Q4_K through the coalesced dp4a `gemv_kq` (`Q4_OP_F16_TO_Q8`, `nr = 2`) rather than `qwen4_mm`, and the 98,304-row `Q4_K` shortlist LM head now uses the same path on Xe (`coop_mat_i8_xmx`; propose GPU `32.7 → 31.0 ms`, acceptance unchanged). Rejected there: BF16 conv_proj GEMV (+1.4 ms), `NR = 4` (+3.5 ms), commit KQ (commit 8.1 → 2.1 ms but acceptance −5 %), `gemm_kq` at M = 16 (69.6 ms) fmt 24 (`Q4_MM_Q4K_UNIFORM`, kept for Metal): propose `44–53 → 29 ms` (~38 → ~79 GB/s). `LUNATIC_GLIMMER_NR` defaults to `1` on Xe for the 8-token verify (`167` vs `188 ms` at 2; ~95 GB/s) and stays `2` for the 16-token verify. The LM-head shortlist default is now heap-aware (`LUNATIC_DFLASH2_VOCAB` overrides): 98,304 rows when the heap has ≥ 2 GiB spare beyond the extra ~0.14 GiB — A–B–A–B on Arc B390: **73 → 69 rounds**, 4.53 → 4.80 tokens/round, **+4–5 % decode** — else 65,536. Rejected on Arc: `gemm_kq_xmx` verify (442/395 ms at M=8/16 vs 166/211 dp4a), `LUNATIC_DFLASH2_BS=8` (propose 24 ms, yield −4 %), tree-16 default (verify 235 vs 165 ms). Draft output texts are identical across these tunings.
- **Greedy parity vs `--no-draft`:** 4/5 prompts byte-identical; the code prompt flips one near-tie in its last sentence after 470 matching characters (EOS 9 tokens later) — identical for tree 8, tree 16 and linear, i.e. the `M = 8/16` Xe `gemm_kq` reduction order vs the `M = 1` loop (the CUDA `sm_86` caveat). The counting prompt matched all 120 tokens.
- **Sampled `temperature: 0.6`:** **23.8 tok/s** vs 6.7 plain (code prompt, 64 tokens); fixed seed deterministic (same reply twice, another seed differs).
- **Prefill with the drafter:** fresh-prompt TTFT 0.55–1.1 s vs 0.5–0.7 s plain (drafter reset 4–9 ms, shortlist observe 4 ms warm / 29–38 ms cold, tap commit 23–53 ms per 256-token chunk; iGPU clock noise ±10–15 %). Two-turn chat reuses the prefix with the drafter (`cached_tokens` 73/92, `prefix-hit`); an identical repeated prompt re-prefills (`anchor-gap`, `cached_tokens` 0/60 vs 59/60 `--no-draft`). `LUNATIC_GLIMMER_DFLASH_TIMING=1` logs the prefill/commit and per-round timings.
- **Vision:** the drafter runs on a fresh image prompt (`serve` passes it when `mm_cached * 2 < prompt tokens`, i.e. it shares only the ~48-token template with history): NYT 640×488 page, 450 prompt tokens, 96-token answer → **19.4 tok/s vs 7.0 plain**, total **9.68 vs 18.37 s**, byte-identical answer; repeated image keeps its image-digest prefix cache (`cached_tokens` 449/450, plain path); image rows reach the drafter via the committed target taps and digest ids are not added to the draft shortlist.
- **Decisions, systemone:** `/v1/systemone` and `/v1/decisions` return identical values with the drafter attached (`is_duplicate 0.999493`, `owner billing 0.991042`, `can_merge 0.998771`) and skip it. Ignored test: `cargo test --release --locked --features vulkan -p model --test glimmer_gpu_dflash -- --ignored --test-threads=1` (counting prompt token-for-token + seeded `T = 0.6` determinism). Recipe: [recipes/glimmer-1.5-arc-b390.md](../recipes/glimmer-1.5-arc-b390.md). Design, rejected attempts and remaining headroom: [docs/superpowers/specs/2026-12-31-glimmer-dflash2-vulkan-arc-serve.md](./superpowers/specs/2026-12-31-glimmer-dflash2-vulkan-arc-serve.md).

### Sampled Qwen3.x Responses on Arc B390

At 32K capacity, one slot and 38 prompt tokens, sampled coding decode improved from 25.19 to 34.10 tok/s on Qwen3.5-4B Q4_K_M and from 24.90 to 33.69 on Qwen3.6-35B-A3B UD-IQ4_XS. Gains were smaller on dense 27B models. These are 128-token, text-only generations, not prefill or greedy MTP rates. [Six-model comparison, controls and raw measurements](../recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md#sampled-responses-on-xe3-2026-12-20).

### Sampled Qwen4 Responses on Arc B390

These runs kept the routed experts resident. For the separate greedy HTTP comparison, see [Qwen4 drafting with streamed experts](#qwen4-drafting-with-streamed-experts).

Core Ultra X7 358H, Mesa 26.3.1 ANV, 32 GB UMA, AC power. These are **short prompts with a 32K context limit**, not 32K-token prompts. Each pair compares the same GGUF before and after cached logit readback and single-pass sampled verification. Two fresh servers per build, A/B/B/A order, one MTP proposal, reasoning off, seed 42. All short responses matched in text hash and token count.

| Qwen4-35B-A3B, 128 output tokens | Stream decode tok/s | Change | Wall tok/s including TTFT |
|---|---:|---:|---:|
| Mix-33G · code | 25.45 → 33.21 | +30.5% | 24.54 → 31.68 |
| Mix-33G · prose | 22.21 → 30.43 | +37.1% | 21.59 → 29.23 |
| UD-IQ4_XS · code | 28.27 → 38.25 | +35.3% | 27.25 → 36.25 |
| UD-IQ4_XS · prose | 24.99 → 35.00 | +40.1% | 24.10 → 33.42 |

Greedy decode was ~3% slower in this comparison and roughly flat across the larger set of runs. The unchanged baseline produced different text on repeated 9,440-token prompts, so no long-context rate is reported. See the [recipe, ranges and reproduction steps](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) and [per-run measurements and hashes](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390-sampling-2026-12-20.csv).

### Qwen4-35B-A3B (`UD-IQ4_XS`, 35B MoE + 20.5B SSD PLE + 2B MTP, `qwen4exp`, 2.65 GB active/tok)

Measured on the same Core Ultra X7 358H / Arc B390 (`ttm.pages_limit=5997757` -> 23.16 GiB Vulkan heap,
35W PL1 laptop) on `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (`19.56 GiB` GPU @ `ctx=8192`, `20.90 GiB` @ `ctx=131072`
with auto `Q8_0` KV + FP16 GDN + `ReplaySSM` `batch_m=8`, `11.52 GB` Engram streamed via zero-copy `mmap`/parallel `pread`)
against clean upstream `llama.cpp` `e339c7d` Vulkan (`-ngl 99 -fa 1 -lm mmap -lzm on -ot per_layer_token_embd=CPU`) — full
context-length sweep (`0 → 125K` GPU profile, HTTP SSE, NIAH & BurstEdit) in
[`recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md):

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `16K / 32K / 64K / 120K` `pp` | `tg128` wall (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` + MTP / DFlash 2 (`M=2..8` `ReplaySSM`, default)** | **928.5–982.6** | **1,297.0** *(1,352.7 GPU)* | **1,299.7 / 1,285.3 / 1,268.9 / 1,239.4** *(125K NIAH PASS)* | **47.51** *(serve: **40.43** prose / **82.43** BurstEdit [`69.4` wall]; **109.87→87.81** `M=8` verify `0→125K`; **41.48 @ 125K**)* | **128K ctx (`ctx=131072`) fits in 20.90 GiB** on 32 GB laptop (`19.56 GiB` @ `ctx=8192` with FP16 GDN + single-slot `ReplaySSM`); explicit Intel Xe SIMD32 default + `8×16×16` XMX `64×16` narrow CoopMat tiles for **Qwen4 DFlash 2** block-8 & **Swift-Qwen4** (`GSQ`/`RCO`/`Engram`/MTP); planar `Q6KP` screened exact `lm_head` (**`2.90 ms`** vs `4.10 ms`, `0.00 GiB` extra VRAM); Split-K=8 dynamic-GQA XMX decode (**`0.82 ms`/10L @ 32K**, 20× faster) with `exp2` + `O`-rescale skip; 4-query union 2-way K-split Sparse XMX FA2 + zero-skip radix top-512; FP16 GDN (`1.03 ms`/30L); fused decode `HC_COMBINE_NORM_Q` & `ROUTER_TOP8+DEDUP`; GPU-resident multi-turn prefix cache (**`182–188 ms` TTFT @ 16K–125K**, 99.9–100% hit); draft-only `Q4_K` 98K LM head; O(N log N) sorted PLE miss dedup; NVMe PS0 keepalive |
| **`lunatic-local` plain (`M=1`, `--no-draft`)** | **984.1** *(1,000.7 GPU)* | **1,328.4** *(1,365.7–1,408.7 GPU)* | **1,299+ / 1,285+ / 1,268+ / 1,239+** | **32.44 GPU** *(**30.24 / 30.59 / 29.39 / 28.98** @ `16K/32K/64K/125K`)* | **2.1× `pp2048`**, **4.1× `32K`**, **9.4× `120K`** vs stock `llama.cpp`; explicit SIMD32 + FP16 GDN (`1.03 ms`) + `Q6KP` screened exact `lm_head` (`4.10→2.90 ms`); `PF_CHUNK=2048`, `BM=128/BN=64` MoE CoopMat, fused `COMBINE_NORM`, in-reg GDN Q/K norm, compute-only barriers |
| `llama.cpp` `e339c7d` Vulkan + MTP (`--spec-draft-n-max 1`) | 66.0 *(short chat)* | — | — | 30.18 | best stock `llama.cpp` MTP setting (`58/68` acc) |
| `llama.cpp` `e339c7d` Vulkan plain (`llama-bench` / `llama-server`) | 706.28 | 652.11 | — / 316 / — / 132 | 21.67 / 22.04 | same 35W Arc B390 laptop, same `UD-IQ4_XS` file (`32K`/`128K` from 64 GB B390 `Strata#8448`) |

### RecursiveSI Flint v1.1 (`Flint-v1.1-NVFP4.gguf`, 39.8B / ~2.5B active MoE, `flint`, 1.45 GB active/tok)

49 layers (2 dense lead + 47 MoE: 256 routed experts, top-6 sigmoid sum-norm + shared expert; 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`, GQA-8 `32Q/4KV × 128`), `Q8_0` KV cache (`14.9 KiB/tok` global -> fits up to `ctx = 131,072` on 32 GB UMA).

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `pp` @ `16K / 32K / 64K` (t/s) | `tg` @ `short / 2K / 16K / 32K / 64K` (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` Vulkan + XMX CoopMat (`kv=q8_0`)** | **1,132.4** | **1,827.8** *(2,173.7 GPU)* | **1,111.2 / 611.3 / 309.4** | **50.1–53.8** *(**75.4** code edit, **107.9** JSON tool burst)* / **47.4–50.5 / 38.6 / 32.4 / 24.0** | **1.78× `pp512`**, **3.05× `pp2048`**, **6.46× `16K` prefill**, **+34%–+65% decode** vs `llama.cpp` Vulkan; confidence-gated shadow-view `SuffixDrafter` (`W<=32` XMX verify: **1.55×** code edit / **2.21×** JSON tool call, 100% bit-identical); `uvec2`+`ivec4` SWAR/`pair_tab` NVFP4 dp4a (`99.4 GB/s` peak on LM head), hardware `F16_ACC` NVFP4 XMX dense GEMM, BF16-intermediate FP32-acc NVFP4 grouped MoE XMX, 4-way K-split `SK=8` GQA-8 XMX attention (`exp2` + `O`-rescale skip) + collision-free SWA-513 ring, GPU-resident prefix cache (**`121 ms` @ 2K [11×]**, **`156 ms` @ 16K [94×]** TTFT); `ctx=131,072` loads cleanly in 9.6s |
| **`lunatic-local` Vulkan + RDNA 3.5 Wave32 WMMA (`Radeon 890M`, `gfx1150`, `kv=q8_0`)** | **985.2** | **1,006.7** *(pp1024)* | — | **38.8** *(c=1)* / **87.0** *(c=16 batched)* | **+42% faster prefill** than ArifiLabs `llama.cpp` v1.2.2 on the same Radeon 890M (`708.8`); native `16×16×16` Wave32 WMMA (`flint_attn_wmma`, `qwen4_mm_wmma`, `qwen4_moe_mm_wmma`), auto-Wave32, 4K & 8K NIAH PASS, 16-slot `slot_parity=true`; scales to **~116–130 t/s `c=1` / ~260–295 t/s `c=16` / ~4,000+ t/s `pp2048`** on 40-CU Strix Halo (`gfx1151`) — see [`recipes/flint-v1.1/flint-v1.1-rdna35.md`](../recipes/flint-v1.1/flint-v1.1-rdna35.md) |
| `llama.cpp` `e339c7d` Vulkan (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) | 635.42 | 599.87 | 172.10 / *timeout >300s* / — | 36.7–37.4 / 33.7 / 23.4 / — / — | same 35W Arc B390 laptop, same `ggml-org/Flint-v1.1-GGUF` file |
| `llama.cpp` on Intel Arc Pro B390 (X7 368H, 61 GB, `Q4_K_M`, `llm-bench.io`) | 260–289 *(chat)* | — | — | 22.5–37.0 *(median 29.8)* | highest published Arc Pro B390 result on `llm-bench.io` (`64K` ctx) |
| ArifiLabs `llama.cpp` v1.2.2 Vulkan (Radeon 890M, 96 GB DDR5-5600, `NVFP4`) | — | 708.8 *(793.5 `Q4_K_M`)* | — / 404.0 *(36K)* / — | 39.4–40.9 / — / — / 21.3 *(36K)* / — | fastest published tuned Vulkan iGPU fork (`ArifiLabs/llama.cpp`) |
| *Discrete Arc Pro B60 (456 GB/s, `llama.cpp b12017 SYCL`, `Q4_K_M`)* | — | — | *942 (12K)* | *67.8* | *4.5× memory bandwidth reference (`srmiles/local-llm-benchmarks`)* |
| *Apple M1 Max 64 GB (400 GB/s, `llama.cpp b12588 Metal`, `Q4_K_M`)* | — | — | *397 (43K)* | *54.9* | *4× memory bandwidth reference (`local-ai-registry #557`)* |

### Inkling 2 Mini (`UD-IQ4_XS`, 26.1B MoE, `inkling2_loop`, 3.77 GB active/tok)

| Engine / mode | `pp512` (t/s) | `tg128` (t/s) | ms/tok (`tg`) | Notes |
|---|---:|---:|---:|---|
| **`lunatic-local` + DSpark (`n_draft=3`, `M=4`)** | **52.54** | **36.82** | **27.16 ms** | **+89.5%** vs `llama.cpp` DSpark, **+126%** vs plain; 80.2% accept (3.41 tok/round), 14.82 GiB GPU |
| **`lunatic-local` + DSpark (`n_draft=2`, `M=3`)** | 44.5 | **34.14** | **29.29 ms** | 86.2% accept (2.72 tok/round), 14.81 GiB GPU |
| **`lunatic-local` plain (`M=1`)** | **52.54** | **23.34** | **42.85 ms** | **+43.5%** vs `llama.cpp` plain; 1,316 dispatches/tok, 86% of 102 GB/s ceiling, 14.43 GiB GPU |
| `llama.cpp` `779b413` Vulkan + DSpark (`-np 1`, `n_max=3`) | 34.2 (short chat) | 19.43 | 51.47 ms | 70.5% accept (3.10 tok/round) |
| `llama.cpp` `779b413` Vulkan plain (`-ngl 99 -fa 1`) | **259.50** | 16.27 | 61.50 ms | 10,468 nodes/tok, 15.25 GiB GPU |
| `llama.cpp` CPU (`-ngl 0 -t 16`) | 46.72 | 7.57 | 132.1 ms | |
| *Arc B390 single-token DRAM ceiling (102 GB/s)* | — | *27.1* | *36.9 ms* | *DSpark pushes 36% past the single-token wall* |

### Qwen3.8-27B (`UD-IQ4_XS`, 27.3B dense/GDN hybrid, `qwen35`, 13.36 GiB active/tok)

| Engine / mode | `tg` (t/s) | vs `llama.cpp` |
|---|---:|---:|
| **`lunatic-local` + MTP (`B=3`)** | **11.2 avg / 13.06 peak** | **+17% avg / +37% peak** vs `llama.cpp` MTP |
| **`lunatic-local` plain** | **6.89** | **+17.2%** vs `llama.cpp` plain |
| `llama.cpp` `b94959a` Vulkan + MTP (`n_max=3`) | 9.56 | baseline |
| `llama.cpp` `b94959a` Vulkan plain (`-ngl 99 -fa 1`) | 5.88 | baseline |

### Qwen 3.6 & Qwen 3.5 Unified XMX Engine (`qwen35moe` + `qwen35` dense on Arc B390)

One unified Vulkan XMX engine (`Qwen35Gpu`) serves every dense (`qwen35`: 0.8B / 2B / 4B / 9B / 27B,
including tied embeddings and `nextn_layers == 0`) and MoE (`qwen35moe`: 35B-A3B / 122B-A10B, both
split and fused `gate_up_exps` + Unsloth Dynamic `IQ3_S`/`IQ4_XS`/`Q6_K`/`Q8_0`) model with XMX
chunkwise GDN, dynamic-GQA Split-K XMX decode (`4:1`, `6:1`, `8:1`, `16:1`), `Q8_0` KV (fits 128K +
`mmproj` simultaneously on 32 GB UMA), prefix caching, optional MTP, and `qwen3vl` vision:

| Model (`arch`) | `pp512` / `pp2048` (t/s) | `tg128` e2e (t/s) | Text `/v1/decisions` (3 Qs, 66% cached) | Vision Chat (`test-1.jpeg`) | Vision `/v1/decisions` (2 Qs) | Vision `/v1/systemone` (`noul`+`choice`+`box`) |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** (`qwen35moe`, `UD-IQ4_XS`, `@ ctx=131072`) | **956.3 / 1,135.7** *(16K/32K/64K: **901 / 645 / 401**, 6/6 NIAH)* | **31.5–32.2** *(`gdn_f16`+`Q6KP`; **87.6** `"prediction"` BurstEdit; **26.8 / 23.2 / 18.5** @ `16K/32K/64K`)* | **687 ms** *(229 ms/q)* | **1.18 s** *(exact OCR)* | **1.20 s** (`0.998`, NYT) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`, `UD-IQ4_XS`, `@ ctx=131072`) | **1,040.6 / 1,267.7** *(16K/32K/64K: **1,038 / 782 / 463**, 6/6 NIAH)* | **45.6–46.9** *(MTP M=2 + `gdn_f16` + SIMD32 + `Q6KP`; **100.7** `"prediction"` BurstEdit; **39.1 / 34.8 / 26.0** @ `16K/32K/64K`)* | **697 ms** *(232 ms/q)* | **1.41 s** *(exact OCR)* | **1.17 s** (`0.998`, NYT) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.5-4B** (`qwen35`, `Q4_K_M`, tied embd, `nextn=0`) | XMX | **33.70** *(`Q6KP` + `gdn_f16`, **+6.5%** vs 31.63)* | **577 ms** *(192 ms/q)* | **1.54 s** *(exact OCR)* | **947 ms** (`0.997`, NYT) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.6-27B** (`qwen35`, `IQ4_XS`, 64L dense, `nextn=0`) | XMX *(7.8× vs legacy)* | **5.7** *(plain M=1)* | **3.52 s** *(1.17 s/q)* | **5.57 s** *(exact OCR)* | **7.95 s** (`0.999`, NYT) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** (`qwen35`, `UD-IQ4_XS`, 64L dense) | XMX *(3.4× vs legacy)* | **6.89** *(11.2 MTP)* | **8.04 s** *(was 27.55 s)* | exact | **28.13 s** *(was 50.37 s)* | **34.46 s** *(was 62.55 s, `box=[0.465..0.952]`)* |

### Interleaved A-B-B-A Vulkan Optimization Benchmarks (Arc B390, 35W Laptop)

Verified on warmed clocks with interleaved `A1-B1-B2-A2` runs (`LUNATIC_NO_Q6KP=1`, `QWEN35_MTP_VOCAB=0`,
`LUNATIC_SUFFIX=0` toggles) and exact output comparison:

| Model & Workload | Baseline (`A` avg) | Optimized (`B` avg) | Speedup | Parity / VRAM |
|---|---:|---:|---:|---|
| **Kernel `Q6KP` vs `gemv_kq` (`248K × 2048`)** | `4.246 ms` | **`2.959 ms`** | **1.44×** (`-1.29 ms/tok`) | Exact argmax (`rel ≤ 9.4e-8`) |
| **Qwen4-35B-A3B** `M=1` GPU profile (`perf_qwen4`) | `33.85 ms` (`29.55 t/s`) | **`31.88 ms` (`31.37 t/s`)** | **+6.2%** (`lm_head 4.10→2.91 ms`) | Bit-identical, **`+0.00 GiB`** VRAM |
| **Qwen4-35B-A3B** MTP `serve` (`128 tok`) | `39.32 t/s` | **`40.50 t/s`** | **+3.0%** | 128/128 bit-identical |
| **Qwen3.5-4B** `serve` (`128 tok`, `Q6KP`) | `31.63 t/s` | **`33.48 t/s`** | **+5.9%** (`-1.75 ms/tok`) | 128/128 bit-identical |
| **Qwen3.5-35B-A3B-MTP** prose (`128 tok`) | `40.81 t/s` *(37.5 pre-KV-only)* | **`44.05 t/s`** | **+8.0%** (**+17.5%** vs pre-branch) | 128/128 bit-identical |
| **Qwen3.6-35B-A3B** `fresh_prose` (`128 tok`) | `30.90 t/s` | **`32.15 t/s`** | **+4.0%** *(0% suffix drag)* | 100% bit-identical |
| **Qwen3.6-35B-A3B** `code_edit` (`256 tok`) | `30.30 t/s` | **`41.30 t/s`** | **1.36×** | 100% bit-identical |
| **Qwen3.6-35B-A3B** `json_tool` (`256 tok`, Shadow SAM) | `30.15 t/s` | **`73.00 t/s`** | **2.42×** | 100% bit-identical |
| **Flint v1.1** `code_edit` (`320 tok`, warmed `B2`) | `48.80 t/s` | **`75.40 t/s`** *(66.6 cold `B1`)* | **1.55×** | 100% bit-identical |
| **Flint v1.1** `json_tool` (`320 tok`, Shadow SAM, `B2`) | `48.80 t/s` | **`107.90 t/s`** *(95.6 cold `B1`; **90.26** `"prediction"` BurstEdit)* | **2.21×** | 100% bit-identical |

### Decision Endpoints (`/v1/decisions` + `/v1/systemone`) Across All 5 Architectures (Arc B390)

Single-pass calibrated logit scoring reusing the already-loaded model (0 extra weight GiB; shared-state
KV prefix cache reused across text questions on Qwen4, Qwen3.5/3.6, and Flint; when a vision `mmproj`
encoder is loaded, both endpoints also evaluate inline images and System One `box` grounding directly):

| Model (`arch`) | `/v1/decisions` (3 Qs) | `/v1/systemone` (3 Qs) | Prefix Cache Hit | Urgent Billing (`p`, `choice`, `score`) | Calm Bug (`noul`, `choice`, `score`) |
|---|---:|---:|---:|---|---|
| **Qwen3.5-4B** (`qwen35`) | **577 ms** *(192 ms/q)* | **~580 ms** | **66%** | `0.9881`, `billing`, `2.00/2` | — |
| **Qwen3.6-35B-A3B** (`qwen35moe`) | **687 ms** *(229 ms/q)* | **~690 ms** | **66%** | `0.9999`, `billing`, `1.98/2` | — |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`) | **697 ms** *(232 ms/q)* | **~700 ms** | **66%** | `0.9965`, `billing`, `1.98/2` | — |
| **Qwen4-35B-A3B** (`qwen4exp`) | **779 ms** *(260 ms/q)* | **776 ms** *(259 ms/q)* | **63–65%** | `0.9997`, `billing` (0.998), `2.00/2` | `0.0004`, `engineering` (0.999), `0.00/2` |
| **Flint v1.1** (`flint`) | **922–1,048 ms** *(307 ms/q)* | **911–996 ms** *(304 ms/q)* | **63–66%** | `0.9989`, `billing` (0.998), `1.99/2` | `0.0083`, `engineering` (0.996), `0.17/2` |
| **Inkling-2-Mini** (`inkling2_loop`) | **1,954 ms** *(651 ms/q)* | **1,883 ms** *(628 ms/q)* | — | `1.0000`, `billing` (1.000), `2.00/2` | `0.0000`, `engineering` (1.000), `0.00/2` |
| **Qwen3.6-27B** (`qwen35` XMX) | **3.52 s** *(1.17 s/q)* | **~3.5 s** | **66%** | `0.9999`, `billing`, `2.00/2` | — |
| **Qwen3.8-27B** (`qwen35` XMX) | **8.04 s** *(was 27.55 s)* | **~8.0 s** | **66%** | `0.9976`, `billing` (0.999), `1.93/2` | `0.0000`, `engineering` (0.999), `0.00/2` |

### Vulkan XMX Vision (`mmproj`) on Intel Arc B390

Sibling `mmproj-F16.gguf` / `<model>-mmproj-F16.gguf` projectors load automatically on Vulkan (override
with `--mmproj <path>` or disable with `--no-mmproj`) with zero `.qsc` sidecar needed. All vision
architectures use hardware `8×16×16` XMX Cooperative Matrix patch embedding, projections, and
bidirectional FlashAttention-2 (`vit_fa_xmx.comp`, `10–16×` faster than scalar attention):

| Model (`mmproj-F16.gguf`) | ViT Arch | Vision Tokens (`640×488` JPEG) | XMX ViT Encode | Live `/v1/decisions` (2 Qs + image) | Live `/v1/systemone` (`noul` + `choice` + `box`) |
|---|---|---:|---:|---:|---|
| **Qwen3.5-4B** | `qwen3vl` (24L) | 300 × 2560 | **~180 ms** | **947 ms** (`0.997`, `The New York Times`) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.5-35B-A3B-MTP** | `qwen3vl` (27L) | 300 × 2048 | **~215 ms** | **1.17 s** (`0.998`, `The New York Times`) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.6-35B-A3B** | `qwen3vl` (27L) | 300 × 2048 | **~215 ms** | **1.20 s** (`0.998`, `The New York Times`) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Inkling-2-Mini** | `inkling2v` (23L) | 208 × 2304 | **76.0 ms** | **2.17 s** (`1.0`, `The New York Times`) | **4.89 s** (`noul=1.0`, `moon_landing`, `box=[0.556..0.934]`) |
| **Qwen4-35B-A3B** | `qwen3vl` (27L) | 300 × 2048 | **214.2 ms** | **2.19 s** (`0.982`, `The New York Times`) | **4.21 s** (`noul=0.999`, `moon_landing`, `box=[0.520..0.826]`) |
| **Qwen3.6-27B** | `qwen3vl` (27L) | 300 × 5120 | **~220 ms** | **7.95 s** (`0.999`, `The New York Times`) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** | `qwen3vl` (27L) | 300 × 5120 | **221.9 ms** | **28.13 s** (`0.996`, `The New York Times`) | **34.46 s** (`noul=0.999`, `box=[0.465..0.952]`) |
| **Flint v1.1** *(text-only)* | — | — | — | `422` (`vision: false`) | `422` on image/`box`; text-only `200` |

- **Nemotron-3.5-Lightning-30B-A3B (IQ4_XS, inline MTP) on Arc B390:** the `nemotron_h_moe` Vulkan engine runs on Intel XMX with no kernel change (`vulkan (nemotron_h/mtp)`, 128 experts top-6, IQ4_NL/Q4_0 experts, 18.17 GiB of the 23.16 GiB heap @ `--ctx 4096`; `Q4_K_M` 23.5 GiB does not fit). Greedy on the Arc: decode MTP **`48.9 tok/s`** (counting 48 tok, 20.4 ms/tok) vs `--no-draft` `38.4 tok/s` (1.27×), prose 64 tok `43.2` vs `38.4` (1.12×), MTP/plain outputs identical; prefill ~`545 tok/s` at 624 tok, ~`537` at 2,984 tok, ~`268` at 11,864 tok (ctx 32768, no reset); needle `7519` recalled at 2,984 and 11,864 tokens; `/v1/decisions` works. Engine parity for Nano-4B Q4_K_M and Decision-8B Q4_K_M on the same host: `recipes/nemotron-3.5/nemotron-3.5-arc-b390.md`.

## Accuracy Validation

Validated against clean upstream `llama.cpp` (`779b413` / `b94959a`) and CPU F32 reference oracles:

- **Unified Qwen 3.5 & Qwen 3.6 (`qwen35` dense + `qwen35moe` MoE) kernels & live parity:**
  `qwen35_ops` GPU-vs-CPU FP64 parity across `Q4_MM_IQ4XS` (`max_abs=0.0041`), `Q4_MOE_{Q6K,Q8,IQ3S,Q3K}`
  (`0.0010–0.0098`), `MISC_{IQ3_S,Q3_K,Q5_K}` (`0.000000–0.000010`), batched `gemv.comp` UD fallback
  (`0.000001–0.000002`), and dynamic-GQA Split-K XMX decode (`4:1, 6:1, 8:1, 16:1`, `0.00055–0.00069`).
  Live Arc B390 parity verified across **Qwen3.8-27B** (`24/24` bit-exact vs legacy `GpuDecode` + `8/8`
  prefix-cache parity), **Qwen3.6-27B** (CPU oracle `cos=0.9989/0.9995`, 2/2 exact top-1), **Qwen3.5-4B**
  (tied embd, `nextn=0`, CPU oracle `cos=0.9976/0.9996`, 2/2 exact top-1), **Qwen3.6-35B-A3B** (CPU oracle
  `cos=0.9913/0.9897`, 2/2 exact top-1), and **Qwen3.5-35B-A3B-MTP** (`96/96` bit-identical MTP `M=2` vs
  plain `M=1` at `38.1 t/s`).
- **Vision (`mmproj`) kernels & live multimodal E2E across all 7 vision models:**
  `vit_ops` & `vit_fa_xmx` GPU-vs-CPU FP64 parity (`max_abs = 0.00012–0.00049` across Qwen3VL `d_head=72`,
  Inkling2v `d_head=64`, LayerScale+LN, 2×2 patch merge, and non-multiple `N=77`); live HTTP E2E on
  `llama.cpp/tools/mtmd/test-1.jpeg` verified across `/v1/chat/completions` (SSE + non-streaming),
  `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (including `box` coordinate grounding) on
  Qwen3.6-35B-A3B, Qwen3.5-35B-A3B-MTP, Qwen3.5-4B, Qwen3.6-27B, Qwen3.8-27B, Qwen4-35B-A3B, and
  Inkling-2-Mini, plus `422` rejection on text-only Flint v1.1.
- **Decision endpoints (`/v1/decisions` + `/v1/systemone`) across all 5 Vulkan architectures:**
  Live HTTP E2E verified on Intel Arc B390 for Qwen3.5-4B (`577 ms`/3 Qs, `66%` hit), Qwen3.6-35B-A3B
  (`687 ms`/3 Qs, `66%` hit), Qwen3.5-35B-A3B-MTP (`697 ms`/3 Qs, `66%` hit), Qwen4-35B-A3B (`776 ms`/3 Qs,
  `63–65%` hit), Flint v1.1 (`911 ms`/3 Qs, `63–66%` hit), Inkling-2-Mini (`1,883 ms`/3 Qs), Qwen3.6-27B
  (`3.52 s`/3 Qs, `66%` hit), and Qwen3.8-27B (`8.04 s`/3 Qs, `66%` hit) — calibrated `predicate`/`noul`,
  `choice`, `score`, and `box` outputs, plus `multipart/form-data` PNG validation (`400` without
  `TypeSafe-Danger-Zone-Images: true`, `422` when no `mmproj` vision encoder is loaded).
- **Short greedy fixtures:** 32/32 bit-identical tokens on RecursiveSI Flint v1.1 (`Flint-v1.1-NVFP4.gguf`
  on both short `pp9` and `pp77` XMX prefill + decode vs `llama.cpp` `e339c7d` Vulkan `-ctk q8_0 -ctv q8_0`),
  24/24 bit-identical tokens on Qwen4-35B-A3B (plain & MTP vs `llama.cpp`
  `e339c7d`, 16/16 `pp64` XMX prefill vs serial `M=1`, 128/128 bit-identical plain-vs-MTP parity, and
  exact 25/64 `39.06%` top-1 match on `README.md`), 24/24 bit-identical tokens on Inkling 2 Mini (both
  plain and DSpark), and 24/24 bit-identical tokens on Qwen3.8-27B.
- **Flint long-context NIAH & prefix-cache parity (`4K` / `16K` / `32K` / `64K`):** 100% verbatim
  passphrase recall (`AMBER-QUARTZ-94812`) across 35 SWA-513 RoPE + 14 Global NoPE layers with learned
  `attn_sinks` and `Q8_0` KV up to `61K` tokens, plus 16/16 bit-identical multi-turn prefix-cache
  parity (`121 ms` @ 2K, `156 ms` @ 16K TTFT) and live `/v1/chat/completions` multi-turn serving.
- **Qwen4 long-context Needle-in-a-Haystack & prefix-cache parity (`4K` / `16K` / `32K` / `64K` / `125K`):**
  100% verbatim recall of a 6-digit calibration ID + bench metadata across sparse QSA (`pos > 2050`) and
  `Q8_0` KV at every depth up to `125,000` tokens (`ctx=131,072`), plus exact multi-turn prefix-cached
  Turn-2 token parity against cold re-prefill (`182–188 ms` cached TTFT at `16K–125K`).
- **Long-horizon lossless DSpark parity (5 realistic prompts, ~500 tokens):** 5/5 prompts
  (1,603/1,603 characters) bit-identical between `lunatic-local` plain and DSpark across ~150
  verify/rollback rounds; 4/5 prompts 100% bit-identical to upstream `llama.cpp` (5th diverges
  after 136 identical chars on a near-tie phrasing choice).
- **Perplexity & SWA ring-wrap (`pos = 0..1400`, crossing `pos = 1024` SWA + `tau` boundary):**
  - `lunatic-local` PPL: **`3.5164`** overall (`3.6214` for `pos < 1024`, `3.2450` for `pos >= 1024`)
    vs upstream `llama.cpp` `3.4534 ± 0.2285` (~0.018 nats/tok, expected int8-activation dp4a floor).
  - Top-5 logprobs at `pos = 511`: 5/5 exact token rank match (`Δlogp = 0.0001` on top-1).
  - Top-5 logprobs at `pos = 1399` (post-SWA wrap): top-3 exact token rank match (`Δlogp = 0.03–0.09`).

## Workspace Structure

```
crates/
  cuda/       Native sm_120a Blackwell CUDA runtime, NVFP4/MXFP8 MMA kernels, safetensors loader, InklingCuda + 8-token MtpCuda
  gguf/       Zero-copy GGUF parser and metadata/tensor reader
  quant/      De/quantization tables, dp4a reference GEMV, canonical layouts
  sidecar/    Aligned .qsc weight-relayout cache builder & mmap loader
  vk/         Vulkan (Linux) & native Metal 4 (macOS: MTL4CommandQueue/ArgumentTable/ResidencySet + 27 MSL shaders) runtime
  kernels/    SPIR-V / Metal build script, kernel wrappers, GPU-vs-CPU parity & M4 silicon ceiling benchmarks
  model/      Model configs, CPU reference oracles, XMX/Metal vision encoder (`qwen3vl`, `inkling2v`), GPU decode/prefill graphs (`inkling2_loop`, `qwen4exp`, `qwen35moe`, `qwen35`, `flint`, `dflash_gpu`, `dspark_gpu`)
  tokenizer/    Byte-level BPE, Tekken v15, tiktoken & Qwen2 NFC tokenizers
  lunatic-asr/  Embeddable Rust Speech-to-Text library (Cohere Transcribe 2.0, Nemotron 3.5 ASR, Whisper Large v3)
  lunatic-tts/  Embeddable Rust Text-to-Speech library (Qwen3-TTS-12Hz 0.6B/1.7B on Apple Silicon Metal, AMD RDNA Vulkan, NVIDIA CUDA; Caramel-2 1.1B 48 kHz on Apple Silicon Metal + CPU FP32 oracles)
  serve/        Hyper HTTP server (/v1/chat/completions, /v1/responses, /v1/messages, /v1/decisions, /v1/systemone, SSE streaming)
  cli/          `lunatic-local` CLI/HTTP binary (`serve`, `probe`, `catalog`, `info`, `transcribe`, `speak`) + `perf_*` harnesses
```

## Verified Apple Silicon (10-Core Apple M4, 16 GiB UMA, Metal 4) Benchmarks

Measured live head-to-head on a 10-core Apple M4 (`MTLGPUFamilyApple9`, `96.4 GB/s` measured streaming DRAM ceiling, `3.584 TFLOPS/s` FP32/FP16 matrix ceiling, macOS 26.6.2) using identical `.gguf` files:

### Prompt Prefill (`pp512`) & Plain `M=1` Decode (`Qwen3.5-4B`, 436 dispatches/token)

| Checkpoint | `lunatic-local` (Metal 4) | `llama.cpp` (Metal) | `Ollama 0.40.21` | `mistral.rs v0.9.5` | `mlx-lm 0.32.2` *(safetensors)* |
|---|---|---|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` (`pp512` / `tg`) | **`425.6 tok/s`** / **`33.91–34.81 tok/s`** | `392.7` / `32.25` | `312.0` / `31.86` | `358.4` / `30.60` | — |
| `Qwen3.5-4B-IQ4_XS.gguf` (`pp512` / `tg`) | **`431.0 tok/s`** / **`37.35–39.02 tok/s`** | `406.9` / `35.73` | `368.9` / `35.50` | *(unsupported)* | `428.6` / `38.88` *(MLX-4bit)* |
| `Qwen3.5-4B-UD-IQ3_XXS.gguf` (`pp512` / `tg`) | **`418.5 tok/s`** / **`41.15–43.25 tok/s`** | `408.4` / `38.06` | `357.5` / `37.66` | *(unsupported)* | `430.5` / `47.41` *(MLX-3bit)* |

### Lossless Speculative Decoding & Live HTTP Serving (`--lookup`, `DFlash + Weaver`, `BurstEdit` & `/v1/systemone`)

| Workload (`Qwen3.5-4B-IQ4_XS.gguf`) | `lunatic-local` (Metal 4) | `llama.cpp` (`llama-cli` / `llama-server -md`) | `mlx-lm` / `uzu 0.7.7` |
|---|---|---|---|
| **CLI Math Derivation (`--dflash`, 256 tok)** | **`117.9–120.2 tok/s`** *(`7.76 tok/step`, `ReplaySSM` + FP16 GDN)* | `67.1–67.8 tok/s` *(+77%)* | `uzu`: `108.8–113.1 tok/s` |
| **CLI Code Refactor (`--lookup`, 96 tok)** | **`114.3–142.8 tok/s`** *(up to `209.0 tok/s` burst)* | `99.1–103.5 tok/s` | — |
| **HTTP `serve` Greedy Math (`T = 0`, 192 / 256 tok e2e)** | **`95.5` / `109.5 tok/s`** *(auto-discovers sibling `dflash.gguf`)* | `61.1 tok/s` *(+56–79%)* | `mlx_lm.server`: `30.0 tok/s` |
| **HTTP `serve` Sampled Code (`T = 0.7`, 192 / 256 tok e2e)** | **`54.5` / `71.4 tok/s`** *(exact Leviathan rejection spec)* | `55.1 tok/s` | `mlx_lm.server`: `29.5 tok/s` |
| **HTTP `serve` Code Edit / JSON `write_file` (`BurstEdit`)** | **`185.7–200.5 tok/s`** *(`Q4_K_M` + `DFlash` + `ShadowBurstDrafter`, `108.9+` `--no-draft`)* | `61.1 tok/s` *(+204–228%)* | `mlx_lm.server`: `32.9 tok/s` |
| **HTTP `POST /v1/systemone` (3-Question Enterprise Ticket)** | **`1.50 s` cold -> `5.6–7.0 ms` warm** *(GPU `GpuHistoryCache`)* | *(unsupported)* | *(unsupported)* |

### Metal 4 Kernel, `GpuHistoryCache` & `BurstEdit` Upgrades (`Qwen3.5-4B` Dense & `Qwen3.6-35B-A3B` MoE on 16 GiB Apple M4)

Measured on the same **10-core Apple M4 (`16.0 GiB` UMA, `11.84 GiB` Metal working set, macOS 26.6.2, Metal 4)** over streaming `/v1/chat/completions` (`temperature: 0.0`, `reasoning_effort: "none"`, `--slots 1`):

#### 1. `Qwen3.5-4B-Q4_K_M` + `qwen35-4b-dflash-Q4_K_M` (`Qwen35MetalEngine`)
- **Kernels & Speculative Verification:** 2-row unrolled `KQ_TWO` (`Q4_K`/`Q5_K`) & `gemv_id_misc` (`IQ1_S/M`, `IQ2_*`, `IQ4_XS`) `M=1` GEMVs, zero-copy contiguous `ffn_gate + ffn_up` fusion across `DFlashGpu` layers, M5+ `Apple10+` NAX `64×8` `matmul2d` tiling (`rows >= 2048`, `32×8` `BK=64` on M1–M4) + wide `M = 64/128` `64×64` LM-head burst verification (`LUNATIC_WIDE_BURST=1` or auto on NAX), immediate first-token SSE flush before drafting, and `DFlash` draft bypass when `ShadowBurstDrafter` holds a locked cursor.
- **Zero-Host-Copy `GpuHistoryCache`:** Up to 8 grow-on-demand 512-row GPU KV banks (trunk + 6-layer DFlash KV) + 16 periodic recurrent GDN/conv anchors via GPU `Item::Copy` blits and in-place live buffer reuse.

| `Qwen3.5-4B-Q4_K_M` + `DFlash` Workload (`16 GiB M4`) | Before | After | Gain |
|---|---:|---:|---:|
| **`M=1` Plain Decode (`perf_graph`, `--no-draft`)** | `33.08 tok/s` *(`27.5 ms` mv)* | **`33.66 tok/s`** *(`26.5 ms` mv)* | `+1.8%` *(bit-exact)* |
| **JSON Edit Cold (no `"prediction"`)** | `1,398.4 ms` TTFT · `159.3 tok/s` | **`1,280.6 ms`** TTFT · **`185.7 tok/s`** | **`+16.6%` decode** |
| **JSON Edit Warm (no `"prediction"`)** | `79.58 ms` TTFT · `160.7 tok/s` | **`1.92 ms`** TTFT · **`186.1 tok/s`** | **`41.4×` TTFT · `+15.8%` decode** |
| **JSON Edit Warm (with `"prediction"`)** | `79.97 ms` TTFT · `173.1 tok/s` | **`2.90 ms`** TTFT · **`200.5 tok/s`** | **`27.6×` TTFT · `+15.8%` decode** |
| **Rotated 3-Prompt Warm TTFT (`A → B → C → A`)** | `56.0–73.6 ms` *(CPU `read_buf`)* | **`1.93–2.05 ms`** *(`100%` GPU bank hit)* | **`27×–38×` faster** |

#### 2. `Qwen3.6-35B-A3B-UD-IQ1_M` (`Qwen35Gpu` / `qwen35moe`, `~9.1 GiB` wired in 16 GiB UMA)
- **Zero-Copy `.qsc` UMA Import & Metal 4 Residency:** Imports `.qsc` streams zero-copy via `upload_sidecar_stream` (`newBufferWithBytesNoCopy`), skips duplicate `520 MiB` `Q6KP` planar repack & clamps prefill scratch `pf_cap = 512` on `< 24 GiB` Macs, enforces `ensure_imports_resident(...)`, and runs startup PSO warmup.
- **Single-Slot `ReplaySSM` (`cmd_m2/m4/m8`) & Metal MoE Kernels:** Replaces multi-slot state duplication (`-52 MiB` RAM) with `cmd_replay_ssm` (`< 0.3 ms` recurrent commit), adds `pipe_q4_mm_q8`, `pipe_q8_m_mma`, 2-row unrolled `DenseW`/`ExpsW` + `i_dense_dedup`, fused shared-expert `w_gate_up`, 3-tier `BN ∈ {16, 32, 64}` Metal grouped MoE prefill (`64×64` dense clamp), `ShadowBurstDrafter` (`W = 4..64`, `T == 0` & `T > 0`), opt-in Metal `--draft` `DFlash`, and 6 grow-on-demand 512-row GPU KV banks + 12 recurrent anchors (`h_end` exact-retry snapshots).

| `Qwen3.6-35B-A3B-UD-IQ1_M` Workload (`16 GiB M4`, `--ctx 8192`) | Before | After | Gain |
|---|---:|---:|---:|
| **Warm `.qsc` Startup to `/v1/models` HTTP 200** | `29.16 s` *(device copy + `Q6KP`)* | **`1.85–3.49 s`** *(zero-copy `.qsc`)* | **`8.4×–15.8×` faster** |
| **1st-Request Cold TTFT (`Prose`, 25 tok)** | `5,179.41 ms` *(lazy PSO + page-in)* | **`316.75 ms`** *(warmed + resident)* | **`16.4×` faster** |
| **Plain `M=1` Decode (`Prose` / `Math` / `Python`)** | `42.03 / 42.00 / 42.03 tok/s` | **`44.04 / 43.42 / 44.14 tok/s`** | **`+5.0%` faster** |
| **Rotated 3-Prompt Warm TTFT (`A → B → C → A`)** | `1,302+ ms` *(`0%` hit on 5th turn)* | **`4.73–6.19 ms`** *(`100%` 6-bank hit)* | **`> 210×` faster** |
| **JSON Edit Warm (`T = 0` / `"prediction"` / `T = 0.7`)** | `1,302.5 ms` TTFT · `41.7 tok/s` | **`5.93 ms`** TTFT · **`136.2–138.3 tok/s`** *(`134.9` @ `T=0.7`)* | **`220×` TTFT · `3.31×` decode** |

### Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B) & Nemotron 3.5 ASR on Apple Silicon (Metal 4) & NVIDIA RTX 3090 (CUDA)

Native Metal 3 / Metal 4 (Apple Silicon) and native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) speech-to-text inference (`lunatic-local transcribe`, `perf_cohere_asr`, `perf_nemotron_asr`) loads official HuggingFace `model.safetensors` checkpoints directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, or `<enc>:<dec>` mixes) and zero external runtime dependencies. See the [Apple Silicon Cohere recipe](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-apple-silicon.md), [RTX 3090 Cohere recipe](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md), [Apple Silicon Nemotron recipe](../recipes/nemotron-3.5-asr/nemotron-3.5-asr-apple-silicon.md), and [RTX 3090 Nemotron recipe](../recipes/nemotron-3.5-asr/nemotron-3.5-asr-rtx3090.md).

On a base **10-core Apple M4 (16 GB UMA, `96.4 GB/s`)**:
- **Cohere Transcribe 2.0 Nano (0.45B):** up to **164.2× real-time** (`hybrid_q4`, 25.68 s EN in 156.4 ms) and **155.7× real-time** in **`q4_1`** using **438 MiB GPU** (10/10 exact vs PyTorch FP32 in `f16`/`q8_0`, 5.96% normalized WER/CER across 10 FLEURS clips in 9 languages in `q4_1`).
- **Cohere Transcribe 2.0 Full (2.15B):** up to **43.9× real-time** (`hybrid_q4`, 25.68 s EN in 584.8 ms) and **42.0× real-time** in **`q4_1`** using **1.44 GiB GPU** (4.30% normalized WER/CER across 10 FLEURS clips in 9 languages, matching `q8_0`).
- **NVIDIA Nemotron 3.5 ASR Streaming (0.6B):** up to **116.9× real-time** (`q8_0`, 25.68 s EN in 219.8 ms) and **113.5× real-time** in **`q4_1`** using **519.6 MiB GPU** (auto-detected by `lunatic-local transcribe`, see [Nemotron 3.5 ASR recipe](../recipes/nemotron-3.5-asr/nemotron-3.5-asr-apple-silicon.md)). Includes verified Mamba-2 SSM Metal kernel & config foundation for `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.
- **OpenAI Whisper Large v3 & Large v3 Turbo:** native Metal 4 and zero-`cuBLAS` CUDA support with `.asrc` weight caching, up to **35.3× real-time** per 30 s window on Apple M4 (`30.2×` on 25.68 s EN in `hybrid_q4`, `34.4×` on 10 s EN with `WHISPER_DYNAMIC=1`, `610+ tok/s` decode, **6.62%** 9-language FLEURS WER/CER in `q8_0`) and up to **387.9× real-time** on `1×` RTX 3090 (`66.2 ms` on 25.68 s EN in `q4_1`, **`2,850 tok/s`** Turbo / **`423 tok/s`** Large v3 decode, auto-detected by `lunatic-local transcribe` & `serve`; see [Apple Silicon](../recipes/whisper-v3/whisper-v3-apple-silicon.md) & [RTX 3090](../recipes/whisper-v3/whisper-v3-rtx3090.md) recipes).

### Flint v1.1 on a 16 GiB M4 (experimental mixed precision)

The [Flint M4 recipe](../recipes/flint-v1.1/flint-v1.1-m4-16gb.md) combines an `i1-IQ2_XXS` base with higher-precision dense weights from Unsloth’s `UD-IQ2_XXS`. The overlay keeps the original routed experts and adds about 2.5 GB on disk including its sidecar. These are `perf_flint` measurements with speculative decoding disabled (`LUNATIC_SUFFIX=0`), not a cross-engine comparison.

| Prompt / output tokens | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| 128 / 64 | 291.9 | **50.2** |
| 1,792 / 64 | **411.6** | 46.1 |

The base alone reached 53.7 tok/s at 128 / 64 but produced repetitive text. The mixed model answered a factual HTTP smoke test correctly. Batched prefill and sequential decode matched **12 of 16** greedy tokens on the 64-token parity test, so the paths are not bit-identical.

An optional [Q4_K speed profile](../recipes/flint-v1.1/flint-v1.1-m4-16gb.md#experimental-60-toks-profile-metal-4-short-contexts) reached **59.92 tok/s** median wall-clock decode at pp128/tg64 without speculation. It requantizes the dense weights and uses F16 KV. Its pp64 prefill-vs-step agreement was lower (2/16).

For a [high-reuse function rename](../recipes/flint-v1.1/flint-v1.1-m4-16gb.md#wide-speculative-decoding-for-code-edits), greedy Q4_K decode reached **203.0 tok/s** using the prompt alone and **241.6 tok/s** with the original file as `prediction`, versus 57.1 tok/s without speculation. Both matched all 384 scalar tokens in this test. These are decode rates, not general chat or end-to-end HTTP rates.

### Qwen4 & Swift-Qwen4 (`qwen4exp`, e.g. `Qwen4-35B-A3B` & `Swift-Qwen4-35B-A3B-GSQ-RCO`) Apple Silicon Metal 4 & UMA Architecture

```bash
# Apple Silicon Metal 4 (M1–M5): Swift-Qwen4-35B-A3B-GSQ-RCO 2-shard trunk + standalone engram/ngram .gguf_file
# Auto-discovers ./engram/* or ./ngram/* PLE tables (ranking compact IQ4_NL/Q5_1/Q8_0 ahead of 41 GiB BF16 via zero-copy mmap, 0 MB wired GPU RAM!),
# inline blk.40 or external *mtp*.gguf (e.g. Strata_mtp-*.gguf), and sibling mmproj-Qwen4-*.gguf vision projector:
./target/release/lunatic-local info models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ctx 32768
./target/release/lunatic-local serve models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --reasoning-effort xhigh --port 8080 --ctx 32768

# Optional explicit --ple override when storing standalone engram/ngram tables outside ./engram/ or ./ngram/:
./target/release/lunatic-local serve models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file --reasoning-effort high --port 8080 --ctx 65536
```

- **Full-Speed `Swift-Qwen4-35B-A3B` (`GSQ-RCO` / `VAL-APEX` / `bartowski`) Metal 4 Kernels & Zero-Copy `mmap` PLE:**
  - **Standalone `engram/` & `ngram/` Auto-Discovery + Zero-Copy `mmap` `PleTable`:** Automatically discovers standalone `*{engram,ngram,ple}*.{gguf,gguf_file}` tables in `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/` (or `--ple <path>`), ranking UMA-friendly quants (`IQ4_NL`/`IQ4_XS` > `Q5_1`/`Q5_0`/`Q4_K` > `Q6_K`/`Q8_0` > `BF16`) and serving cold n-gram lookups via `MADV_RANDOM` zero-copy `mmap` + direct-mapped pre-dequantized `f32` hot-row cache + multi-core parallel prefill dequantization (`0` syscalls, `0` background threads, `0 MB` wired GPU memory).
  - **16-Lane/Block `IQ3_S`/`IQ3_XXS`/`IQ2_S/XS/XXS`/`IQ1_S/M` MoE + K-Tiled `Q8_0`/`BF16`/`IQ` & Zero-Table `Q4_K`/`Q5_K`/`Q6_K` GEMVs + Native `qwen4_pf_ops.metal` & `q6kp_screen.metal`:** Eliminates 8-lane SIMD under-utilization on `K = 512` `w_down_exps` via 16-lane/block `sh_af` (`SB_STRIDE = 17`) + `sh_grid` threadgroup SRAM codebook caching and branchless IEEE-754 sign-bit XOR in `gemv_id_misc.metal` (with K-tiled `sh_af` across `M = 4..8`), caches `K = 256..8192` activations in threadgroup SRAM across all `BF16` (`qwen4_ops.metal`) and `Q8_0` (`gemv_q8.metal`) dense projections at `M = 1..8`, eliminates `Q4_K` shared-table bank conflicts and `Q6_K` `4*M` activation sums via 2-op signed two's-complement shift-XOR (`^ 0x80808080u`) + 2× wider `M >= 4` `SH_SB = 256` tiles in `gemv_kq.metal` (`3.905 ms = 106.8 GB/s` zero-copy on full `248K × 2048` `Q6_K` LM head, or `2.985 ms = 1.48×` faster with opt-in planar screened `LUNATIC_Q6KP=1` via `q6kp_screen.metal`), replaces SPIRV-Cross prefill elementwise/sort ops with hand-written `qwen4_pf_ops.metal` (`8.7×` faster lock-free SIMD peer-dedup `PF_OP_MOE_SORT_TILES` + single-read register-cached `PF_OP_MOE_SHEXP_COMBINE`), merges `ffn_gate_shexp + ffn_up_shexp` (`[1024, 2048]`) to save 41 dispatches/step, and accelerates grouped MoE prefill (`qwen4_moe_mm.metal`) via 3-tier `BN ∈ {16, 32, 64}` workgroup sizing, `cnt_pad8` partial-tile culling, and safe `sh_p`/`sh_ksigns` SRAM codebooks.
  - **Unified `blk.40` `MTP + ShadowBurstDrafter + T > 0` Speculative Engine & Bit-Exact Deterministic Sparse QSA:** Routes `k = 1` `blk.40` MTP (inline or external `*mtp*.gguf` / `Strata_mtp-*.gguf`, `49,152`-row draft vocab shortlist by default via `QWEN4_MTP_VOCAB`) through `cmd_m2` and batches accepted rounds' `[d0, bonus]` pre-attention `eh_proj + hc_attn + K/V/idx_k` projections into a single `M = 2` pass (`cmd_mtp_acc_and_draft`), while dynamically switching round-by-round to `M ∈ {4, 8}` `ShadowBurstDrafter` / OpenAI `"prediction"` bursts (`232.0 tok/s` plain -> `364.5–378.2 tok/s` hybrid MTP+Burst, `7.359 ms` `M = 4` verify on 4L M4) and exact `T > 0` Leviathan/Chen rejection sampling (`T = 0.6, top_p = 0.95`), alongside zero-atomic warp-prefix radix top-k + 2048-element bitonic-sorted 4-query union in `qwen4_qsa_idx.metal`.
- **Native Block-8 `DFlash 2` Speculative Engine (`Qwen4DFlash2Gpu`, auto-discovered from sibling or `MTP/dflash-Qwen4-*.gguf` or `--draft`):**
  Captures target `attn_hc` taps (`l ∈ [20, 24, 28, 32, 36]`) directly in `F16` during prefill and verify, runs all 5 dynamic-depthwise-conv + 128-WG `SPLIT_RING` sliding-window GQA draft layers (`32×8` `simdgroup_matrix`; on M5/M6+, `64×8` Metal 4 `matmul2d` NAX from 8,192 rows) + 2-stage partitioned `Q4_OP_DF2_TOPK16` in a single pre-recorded Metal 4 command buffer against either a `98,304`-row ranked UMA shortlist (`< 64 GiB` heap, seeded with prompt `observe_tokens`) or the full `248,320`-vocab zero-copy `output.weight` (`>= 64 GiB` heap via `pipe_q8_m_mma` / `pipe_q4_mm`), selects the globally optimal 8-token chain via exact 7-step Viterbi dynamic programming over host-resident `256`-rank Markov codebooks (`0 MB` wired GPU memory), and dynamically gates verify width (`M ∈ {2, 4, 8}`, `LUNATIC_VERIFY_ROWS=all` to disable) via online-calibrated expected-tok/s cost curves.
- **Single-Slot FP16 `ReplaySSM` + Hardware-Matrix `M ∈ {2, 4, 8}` Verify + `M = 32..192` Wide `BurstEdit` & 3-Tier PLE Streaming (`M1..M6+`, `Base / Pro / Max / Ultra`):**
  Routes all `Q4_K`/`Q5_K`/`Q6_K` dense projections (`>= 256×256`) and LM heads at `M ∈ {4, 8}` through `(q8, sa)` `pipe_q4_mm_q8` (`32×8` `BK=64`; on M5/M6+, `64×8` NAX for `rows >= 8192`, GEMV below 1,024 rows and for most `M = 4` tensors), `Q8_0` dense/LM heads through `pipe_q8_m_mma`, and all `IQ1_S/M`, `IQ2_S/XS/XXS`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K` experts through unrolled 2-row `gemv_id_misc.metal` across `M = 1..8`; deduplicates `MTLComputePipelineState`s across all 40 layers via 128-bit content hashing + startup GPU warmup; snapshots `i_res_end` per `PrefixSlot` with 6 compact `512`-row history banks + 12 recurrent anchors under `--slots 1`; bridges 1-token prompt/prediction edits at distance 0 before escalating to `M = 32 → 96 → 192` wide prefill verification; and dynamically selects `pread + F_NOCACHE + 168 MiB` (2.1M-row) 2-way PLE caching on tight UMA (`16–36 GiB`), demand-paged `mmap` on `48 GiB`, or 4-thread `MADV_WILLNEED` pre-warmed `mmap` + `2 GiB` `f32` cache on `>= 64 GiB` Max/Ultra.

### Qwen4-35B-A3B (`UD-IQ1_M` + `DFlash-2`) on 16 GiB Apple M4 — Live HTTP Benchmark vs. Splash 1.9.0

Measured on a **10-core Apple M4 (16.0 GiB UMA, `11.84 GiB` Metal working set, macOS 26.6.2, Metal 4)** serving 40-layer `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_M` (`9.81 GiB` wired GPU trunk + `10.73 GiB` `IQ4_NL` PLE shard 2 via uncached `pread` `F_NOCACHE`) + `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` over streaming `/v1/chat/completions` (`temperature: 0.0`, `reasoning_effort: "none"`, `--ctx 16384 --slots 1`, no `"prediction"` field). Splash 1.9.0 uses `int8` KV/cached states, a `58%`-resident (`4.7 GiB`) paged expert window, and `BF16` `incoai/Qwen4-35B-A3B-DFlash2`; `lunatic-local` keeps **100% of `9.81 GiB` trunk & expert weights wired** with **`FP16` KV & GDN states**. Full kernel profile and M1–M6+ scaling notes in [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md`](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md).

| Workload | Splash 1.9.0 TTFT | `lunatic-local` TTFT | Splash 1.9.0 Decode | `lunatic-local` Decode |
|---|---:|---:|---:|---:|
| **Cold — Prose / Rust / Python** *(79–83 tok)* | `1,578.6 / 810.9 / 934.3 ms` | **`517.7 / 441.9 / 438.0 ms`** | `45.5 / 50.6 / 69.9 tok/s` | `34.9` / **`50.1`** / `53.9 tok/s` |
| **Cold — 1-Val JSON Edit / Code Bugfix Edit** *(389 / 339 tok)* | `1,589.4 / 1,495.6 ms` | **`1,284.1 / 1,123.9 ms`** | `82.8 / 94.0 tok/s` | **`147.3 / 131.2 tok/s`** |
| **Rotated 3-Prompt Repeat (`Prose → Rust → Python`)** | `1,158.0 / 964.2 / 998.1 ms` *(0% hit)* | **`3.74 / 4.39 / 3.72 ms`** *(100% hit)* | `39.8 / 49.1 / 71.5 tok/s` | `35.6` / **`51.2`** / `55.4 tok/s` |
| **Warm — 1-Val JSON Edit / Code Bugfix Edit** | `89.79 / 167.21 ms` | **`3.16 / 2.96 ms`** *(100% hit)* | `122.0 / 124.2 tok/s` | **`151.2 / 134.3 tok/s`** |
| **Multi-Turn Agentic (`Turn 1` → `Turn 2 Cont.`)** | `1,052.40 → 423.34 ms` *(224/278)* | **`3.76 → 276.75 ms`** *(238/278)* | `66.4 → 77.4 tok/s` | `56.9 → 52.0 tok/s` |
- **Multi-Chunk Prefill & UMA Oversubscription Optimizations:**
  Skips unread final-layer (`blk.39`) `Q`/FA2/256-expert MoE work on middle prefill chunks, deduplicates repeated per-chunk Layer-1 PLE n-gram rows in L1 with overlapped next-chunk `MADV_WILLNEED` / NVMe prefetch (plus automatic `exFAT` random-read filesystem warning), and slices oversized `.qsc` sidecars into `256 MiB` decayed-hotness `MTLResidencySet` windows on 16–36 GiB Macs.

### Linux Vulkan MoE streaming on Arc B390

Intel Core Ultra X7 358H, Arc B390 (`8086:b082`, Mesa ANV 26.3.1), 30.88 GiB RAM, 23.16 GiB Vulkan heap, 4095 MiB maximum storage descriptor, XPG MARS 970 PLUS NVMe, Btrfs on encrypted storage. The Qwen3.6-35B-A3B Q8_0 GGUF alone is **34.37 GiB**. Qwen4-35B-A3B Mix-33G is a different 30.83 GiB GGUF with embedded PLE, **not** Qwen4 Q8. Both keep their original weights and default routing (bias 0).

The following storage comparisons used `--no-draft`. Expert lookahead prefetches weights, not tokens. See [Qwen4 drafting with streamed experts](#qwen4-drafting-with-streamed-experts) for a separate equal-budget comparison.

**Bundled, 512 MiB pool budget.** Three new processes per configuration, comparing stock (`c30cd85`), buffered (`194706c`) and the imported candidate (`4a42dd8`). The candidate allocated 534,773,760 pool bytes in one group for Q8 and 536,870,912 in two groups for Mix. Medians, with the range across trials in parentheses. Time to first token (TTFT) and post-first-token decode refer to the 32-token sky request. The repeat on Mix-33G had an exact prompt cache hit (1 ms TTFT); Q8 had none. This is short greedy generation, not sustained throughput.

| Model and build | Initial TTFT ms | Initial tok/s | Repeat tok/s | Peak scope GiB | Process reads GiB |
|---|---:|---:|---:|---:|---:|
| Qwen3.6 Q8 stock | 4,171 | 3.81 (3.65–3.93) | 4.08 (4.08–4.12) | 10.00 | 77.72 |
| Qwen3.6 Q8 new buffered | 3,931 | 3.96 (3.36–4.03) | 3.95 (2.65–3.95) | 10.00 | 77.56 |
| Qwen3.6 Q8 imported | 1,577 | 7.89 (7.48–8.05) | 7.90 (7.90–8.13) | 5.26 | 132.81 |
| Qwen4 Mix stock | 1,640 | 6.60 (6.55–6.61) | 6.81 (6.70–6.84) | 10.00 | 15.46 |
| Qwen4 Mix new buffered | 1,366 | 6.05 (6.03–6.57) | 6.31 (6.31–6.83) | 10.00 | 16.34 |
| Qwen4 Mix imported | 921 | 9.47 (9.33–9.52) | 9.65 (9.62–9.71) | 4.20 | 56.59 |

The imported path uses four persistent `pread` workers and fence-backed compute. It is selected only on the tested B390 when the resident model exceeds the safe budget and the sidecar is bundled. Other Linux UMA targets, incompatible imports and forced streaming of a model that fits use buffered reads. `O_DIRECT` rejection falls back to the same open file. New buffered results are a separate control run (`194706c`), not a general performance improvement. For example, the final logical hit fraction on Mix declined from 34.4% to 32.2% and the buffered median repeat rate fell from 6.81 to 6.31 tok/s.

The smaller cgroup footprint comes at a cost: **more physical reads**, especially on repeated Mix requests. Across the six requests, host NVMe reads went from 72.84 to 127.93 GiB on Q8 and 11.71 to 52.84 GiB on Mix (system-wide counters excluding startup). Scope peak includes reclaimable file cache; it is not GPU allocation size. Median process VmHWM went from 2.27 to 2.83 GiB for Q8 and stayed at 1.44 GiB for Mix. Final DRM resident GTT went from 4.89 to 4.48 GiB and 3.84 to 3.27 GiB respectively. These counters overlap; do not add them. `read_bytes` includes model loading and all six requests, not just the sky response. The HTTP counters (`x-lunatic-moe-hit-rate`, `x-lunatic-moe-read-mib`) describe logical expert accesses, not device traffic. Compressed extents can still cause buffered reads. A separate cold, uncompressed Btrfs check saw 32 resident pages with ordinary buffered reads versus zero after an imported direct read, with the GPU copying all 128 KiB for verification.

**Compact is a separate trade-off.** With the same 512 MiB budget and three trials, Q8 compact went from 8.10 to 7.97 tok/s initial and 8.36 to 8.09 repeat. Mix compact went from 11.84 to 10.76 initial and 12.99 to 11.66 repeat. The compact reader now waits for successful projection completion and protects capacity for demand, even at the expense of some speculative reuse. Mix compact’s cumulative logical hit fraction fell from 34.4% to 32.2%, with 52.8 vs 50.6 GiB logical reads. These measurements do not establish a single cause for the slowdown. Compact used 1.98/2.31 GiB on disk for Q8/Mix vs 33.86/19.83 GiB bundled, **in addition to** each GGUF. First build through server readiness (separate trials): 4.26/5.26 s compact and 62.36/44.84 s bundled, excluding download.

**Larger pools.** Single checks, not three-trial speed estimates. In a 10 GiB scope `auto` selected 4,569 MiB for Q8 and about 5,326 MiB for Mix, each split across two descriptor groups. With an explicit 8,192 MiB budget in a 15 GiB scope, Q8 allocated 8,190 MiB in two groups and Mix about 8,191 MiB in three. Initial/repeat decode was 9.99/12.09 tok/s for Q8 and 18.65/24.18 for Mix. All 35 matrix runs matched the stock 512 MiB greedy completions and token counts per model. Two additional 512 MiB acceptance reruns of that candidate matched as well (5.26 tok/s Q8 and 9.18 tok/s Mix initial; excluded from the three-trial medians). No scope swapped or had an OOM. A later 4,096 MiB Mix check coincided with a **1.23 GiB system-wide zram increase** despite zero scope swap; the disk swapfile was unused. The sweep stopped there: Q8 at 4,096 MiB and both models at 12,288/16,384 MiB were not qualified. Scope counters alone do not establish whole-machine headroom. No AMD or Metal results are implied.

**Post-review acceptance (`bdc13f8`).** After the memory, file-identity, draft and fence fixes, six fresh 10 GiB scopes matched all 36 stock completions and token counts without scope swap or OOM. The bundled 512 MiB runs reached 6.61/6.51 tok/s initial/repeat on Q8 and 9.20/8.38 on Mix; scope peaks were 5.27 and 4.20 GiB. Automatic selection again used two groups above 4 GiB on both models, reaching 8.59/10.26 and 14.33/21.06 tok/s respectively. Compact 512 MiB checks reached 7.24/7.65 and 12.01/16.24. These are single checks, not new medians.

**Reproduce.** Prebuild a v2 `.moe.qsc` beside each GGUF in its own directory, using the same context and flags as below. Use `LUNATIC_MOE_DIRECT_GGUF=1` for compact or `=0` for bundled creation. The variable does not select Linux `O_DIRECT` or replace an existing valid layout. A bundled sidecar stores the routed weights again in disk order. Compact reads the original GGUF projections and splits their codes and scales while loading. Keep the GGUF and caches. On a **private disposable copy only**, create an empty `.moe-benchmark` file in that directory to request file-local `POSIX_FADV_DONTNEED` before each server. Without the marker the OS cache state is uncontrolled. No global cache drop is used.

```sh
cargo build --release --locked --bin lunatic-local
bin=$PWD/target/release/lunatic-local
"$bin" info "$gguf" --ctx 1024 --slots 1 --no-draft --no-mmproj --no-moe-profile --moe-stream on --moe-cache-mb 512
python3 scripts/bench_moe_b390.py --self-test
python3 scripts/bench_moe_b390.py --baseline "$stock" --candidate "$bin" --model "$gguf" --cache-mb 512 --runs 3 >results.jsonl
```

Use an unmodified `c30cd85` release for `$stock`. The script uses a fresh `systemd-run --user --scope` per server (10 GiB and zero swap for 512 MiB), `--ctx 1024 --slots 1 --no-draft --no-mmproj --no-moe-profile`, loopback HTTP, temperature zero and reasoning off. After `/v1/models` it asks for the capitals of France and Japan, then “Explain why the sky looks blue in three sentences.” (32 output tokens), then repeats the sequence on the same server. It compares text and token counts and verifies both streaming headers and clean SIGTERM. Initial and repeat describe **request sequences**; the sky prompt is not the first request after loading. TTFT is server `first_ms`; decode is `(tokens − 1) / (total − first)` in seconds. Use `--auto` instead of `--cache-mb` to omit both overrides on the candidate. The stock reference always uses 512 MiB; larger caches are correctness checks, not equal-budget speed comparisons.

#### Qwen4 drafting with streamed experts

**What works in `90e7cd0`:** Qwen4 can use DFlash-2 and BurstEdit while streaming experts. Linux Vulkan now keeps native MTP in the streaming plan when memory allows (`--n-draft 1` requires it; automatic MTP is omitted under pressure). The MTP and modified verification-cost rows below come from a local prototype, **not** a release option. Streaming the Engram/PLE table alone does not imply expert streaming.

On the B390 above, the [greedy HTTP recipe](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#drafting-with-nvme-expert-streaming) used Qwen4-35B-A3B Mix-33G, the same bundled `.moe.qsc`, four `O_DIRECT` readers and an **8 GiB expert budget** across three buffer groups. Each server ran in a 15 GiB no-swap scope with one slot and a 1,024-token context. It handled four distinct requests in order: prose, Python merge sort, repetitive JSON and an exact copy with `prediction`. Each generated 64 tokens with no prompt-cache hit. The expert cache persisted between requests. These are short examples, not sustained rates.

**Median decode tok/s**, three processes per row. Percentages compare median rates with `--no-draft`, excluding time to first token. Plain and DFlash-2 used the unmodified server, alternating which ran first in each pair. Lookup used two unmodified and one instrumented process. Both prototypes used instrumented builds.

| Mode | Prose | Python | JSON | Copy + prediction |
|---|---:|---:|---:|---:|
| Plain (`--no-draft`) | 18.61 | 16.61 | 16.09 | 19.71 |
| Lookup only (no neural drafter) | 18.47 | 14.38 | 17.19 | 70.31 |
| DFlash-2, adaptive block 8 | 18.08 (−2.8%) | 21.40 (+28.9%) | 23.31 (+44.9%) | 50.93 (+158.4%) |
| Prototype: resident MTP, one proposal | 20.84 (+12.0%) | 19.38 (+16.7%) | 14.92 (−7.3%) | 26.32 (+33.5%) |
| Prototype: DFlash-2 with SSD cost estimates | 17.80 | 23.97 | 26.58 | 49.84 |

**MTP vs plain.** MTP improved prose and Python but slowed JSON. In the instrumented runs, prose and Python used MTP alone (21/42 and 31/32 proposals accepted). Lookup also contributed to JSON and copy, so the last two columns do **not** isolate MTP. The copy request supplied the same source in both the prompt and `prediction`; lookup alone accepted 59/59 proposals in three rounds. This is not a general editing benchmark.

| Plain → resident MTP prototype | Median TTFT ms | Median total ms | NVMe MiB/output token, including prefill |
|---|---:|---:|---:|
| Prose | 791 → 829 | 4,177 → 3,833 | 123 → 93 |
| Python | 672 → 671 | 4,466 → 3,923 | 136 → 115 |
| JSON | 689 → 740 | 4,592 → 4,975 | 158 → 137 |
| Copy + prediction | 792 → 997 | 4,025 → 3,400 | 107 → 96 |

The prototype kept block 40 resident, including 528 MiB of Q5_K expert projections, while streaming the 40 trunk layers. Sampled DRM GTT residency rose from about 3.29 to 4.02 GiB. This counter does not measure total RAM. Simply enabling MTP left the draft input zero after batched prefill. The prototype ran the missing MTP KV update and checked that all 32,768 bytes of the staged hidden state matched the trunk's final row. The shipping path now includes the MTP prefill steps in the streaming chunk graph and keeps the MTP layer's expert weights resident in the sidecar (verified on Radeon 890M: `spec drafted=12 accepted=12`, matching `--no-draft` output). This does not establish full KV or rollback correctness. See [Linux Vulkan streamed MTP design](./superpowers/specs/2026-12-25-linux-vulkan-streamed-mtp-design.md).

**Qwen3.6-35B-A3B-MTP validation (Radeon 890M, 10 GiB scope, compact sidecar):** `Qwen3.6-35B-A3B-MTP-UD-IQ2_M.gguf` with `--ctx 1024 --moe-stream on --moe-cache-mb 2048` reached 16/16 accepted MTP rounds (`spec mtp proposed=1 accepted=1`) and matched `--no-draft` output with both `--n-draft 1` (`1,551 ms` vs `1,653 ms`, `non-pool` `3,095` vs `2,773 MiB`) and automatic MTP (`1,300 ms`). Multi-turn prefix cache with streamed MTP restored `cached_tokens=20` on Qwen3.6 and `cached_tokens=36` (plus `34` with `--slots 2` A→B→A) on Qwen4 bundled `O_DIRECT`, with MTP accepted and output parity vs `--no-draft`. Further streamed-MTP smoke checks on the same host: Qwen4 bundled `O_DIRECT` `--n-draft 2` ran greedy, `T=0.6` sampled and `"prediction"` requests with MTP (`drafted/accepted` 20/14, 20/14, 21/20); Qwen3.6 bundled `O_DIRECT` ran 16/16 accepted rounds with the same output; `LUNATIC_SPEC_AUTO=1` selected `Plain` then `Mtp` without errors.

#### Streamed MTP three-trial check (AMD Radeon 890M, 10 GiB scope)

Fresh `systemd-run --user --scope -p MemoryMax=10G -p MemorySwapMax=0` process per trial (3 trials), `--ctx 1024 --moe-stream on --moe-cache-mb 2048 --no-mmproj --no-moe-profile`, greedy (`temperature=0`, `reasoning_effort=none`), 48 output tokens from the prompt “List the numbers 1 through 40 separated by spaces.” `--n-draft 1` vs `--no-draft`. TTFT is server `first_ms`; decode is `(48 − 1) / (total − first)`.

| Model / sidecar | Draft | Median TTFT | Median total | Decode tok/s | MTP accepted | `non-pool` |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B `UD-IQ4_XS` / compact | `--no-draft` | 516 ms | 2,766 ms | 20.9 | — | 4,536 MiB |
| Qwen4-35B-A3B `UD-IQ4_XS` / compact | `--n-draft 1` | 505 ms | **2,040 ms** | **30.6** | 24/24 rounds | 4,680 MiB |
| Qwen4-35B-A3B `UD-IQ4_XS` / bundled TTM + `O_DIRECT` | `--no-draft` | 1,283 ms | 4,866 ms | 13.1 | — | 4,536 MiB |
| Qwen4-35B-A3B `UD-IQ4_XS` / bundled TTM + `O_DIRECT` | `--n-draft 1` | 1,262 ms | **3,984 ms** | **17.3** | 24/24 rounds | 4,680 MiB |
| Qwen3.6-35B-A3B-MTP `UD-IQ2_M` / compact | `--no-draft` | 506 ms | 2,148 ms | 28.6 | — | 2,773 MiB |
| Qwen3.6-35B-A3B-MTP `UD-IQ2_M` / compact | `--n-draft 1` | 504 ms | **1,635 ms** | **41.6** | 24/24 rounds | 3,095 MiB |
| Qwen3.6-35B-A3B-MTP `UD-IQ2_M` / bundled TTM + `O_DIRECT` | `--no-draft` | 976 ms | 3,113 ms | 22.0 | — | 3,064 MiB |
| Qwen3.6-35B-A3B-MTP `UD-IQ2_M` / bundled TTM + `O_DIRECT` | `--n-draft 1` | 983 ms | **2,575 ms** | **29.5** | 24/24 rounds | 3,386 MiB |

The result is a controlled single-prompt smoke benchmark, not a general prose/code comparison; MTP wastes work on low-acceptance prompts. `non-pool` rises by the resident MTP layer and verify state (Qwen4 +144 MiB, Qwen3.6 +322 MiB).

**DFlash-2 vs plain.** Python ranged from 17.39 to 23.32 tok/s with DFlash-2 versus 16.58–16.65 plain. Median total time fell from 4,466 to 3,589 ms on Python and 4,592 to 3,458 ms on JSON, but rose from 4,177 to 4,259 ms on prose. The SSD-cost prototype kept the existing adaptive policy but assigned fixed relative costs of 1, 1.68 and 2.85 to 2-, 4- and 8-row verification. It did not measure SSD speed online.

**Smaller cache, exploratory only.** One instrumented process per mode, **512 MiB** of expert slots in a 10 GiB no-swap scope. Forcing all rows also bypassed the neural governor. Larger blocks can fetch more distinct experts even when the first proposal is rejected.

| Decode tok/s | Prose | Python | JSON | Copy + prediction |
|---|---:|---:|---:|---:|
| Plain | 8.60 | 7.84 | 7.60 | 8.28 |
| Lookup only | 8.47 | 6.94 | 7.14 | 27.51 |
| Adaptive DFlash-2 | 7.84 | 10.53 | 13.03 | 22.21 |
| Forced DFlash-2 block 2 | 6.32 | 7.69 | 8.00 | 8.39 |
| Forced DFlash-2 block 4 | 3.75 | 8.98 | 9.85 | 10.67 |
| Forced DFlash-2 block 8 | 2.69 | 9.29 | 13.29 | 22.13 |
| Prototype: resident MTP, one proposal | 7.83 | 6.27 | 7.87 | 13.12 |
| Prototype: resident MTP, three proposals | 5.41 | 9.95 | 9.53 | 13.07 |
| Prototype: DFlash-2 with SSD cost estimates | 7.59 | 11.60 | 13.51 | 23.57 |

On prose, forced block 8 accepted 19/307 proposals. **Decode-only** NVMe reads rose from 379 MiB per token plain to 1,238 MiB forced, versus 394 MiB adaptive. JSON accepted 56/56 and reads fell from 505 to 298 MiB forced. The adaptive copy trial overlapped a build. NVMe measurements use system-wide sector counters and can include unrelated traffic; they are not the logical HTTP read counters.

Across 26 fresh servers (including two extra instrumented 8 GiB controls), all 104 responses matched their respective plain text and token count. All 72 instrumented token ID sequences matched; the unmodified server exposed only text and counts. No scope swapped or hit OOM. These trials did not cover sampling, long contexts, automatic cache sizing, Qwen3.x or other hardware.

### Linux Vulkan MoE streaming on AMD Strix Point

AMD Ryzen AI 9 HX 370 w/ Radeon 890M (`1002:150e`, `RADV STRIX1`, Vulkan 1.4.363), 60.43 GiB RAM, 36.29 GiB primary RADV `DEVICE_LOCAL` UMA heap (`52.43 GiB` TTM limit), 4095 MiB storage-descriptor / 4.00 GiB allocation cap, Kingston OM8PGP4 DRAM-less NVMe on LUKS-encrypted Btrfs. Targets: `Qwen3.6-35B-A3B-UD-IQ4_XS` (`16.51 GiB` GGUF; `29.03 tok/s` warm 100%-resident `.qsc` baseline) and two-shard `Qwen4-35B-A3B-UD-IQ4_XS` (`19.11 GiB` trunk/experts shard 1 + `10.73 GiB` `IQ4_NL` PLE shard 2 = `29.84 GiB`; `26.96 tok/s` warm 100%-resident `.qsc` baseline). Default routing (`--moe-cache-bias 0`).

**Why RADV uses native TTM pools + 4-worker `O_DIRECT` bounce buffers instead of `VK_EXT_external_memory_host`.** On `amdgpu` + RADV, multi-GiB `AMDGPU_GEM_USERPTR` imports incur per-`vkQueueSubmit` HMM MMU-notifier validation proportional to pinned page count (`~48 ms/GiB/token` across 40 layer submissions, dropping a 6.6–8.2 GiB pool to `1.63–2.27 tok/s`). On AMD UMA (`vendor_id == 0x1002`), `alloc_expert_storage` instead allocates `Arc`-leased native `DEVICE_LOCAL | HOST_VISIBLE` TTM buffers (`0` `userptr` submit cost at any pool size) while the four priority `moe-bundle-*` workers issue `O_DIRECT` `pread`s into pre-faulted 4 MiB aligned anonymous bounce buffers and copy into the leased TTM slots (`0` resident file-cache pages verified via `fincore`). `PleTable` also bounds its RAM tier and `MADV_WILLNEED` prewarmer by `effective_host_ram_bytes()` (Linux `MemAvailable` + cgroup v2 headroom) and accounts for the planned MoE pool, cutting `Qwen4` process `VmHWM` in a 10 GiB scope from `9.95 GiB` to `1.42 GiB`.

**Three-trial interleaved measurements (no-swap scopes, cold `.moe-benchmark` `POSIX_FADV_DONTNEED`, `--ctx 1024 --slots 1 --no-draft --no-mmproj --no-moe-profile`).** All 36 runs matched the 100%-resident `.qsc` greedy completions and token counts (`[7, 7, 32, 7, 7, 32]`) with zero scope swap and zero OOM. Medians across three fresh server processes per arm (ranges in parentheses):

| Scope & Model | Variant | Initial TTFT ms | Initial tok/s | Repeat tok/s | Hit % | Cgroup peak GiB | `VmHWM` GiB | Resident GTT GiB | Host NVMe read GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **5 GiB / 512 MiB** `Qwen3.6` | Buffered (`90e7cd0`) | 2,434 | 6.58 (6.56–6.59) | 6.24 (6.17–6.34) | 31.5% | 5.00 | 0.65 | 1.42 | 37.09 |
| **5 GiB / 512 MiB** `Qwen3.6` | **TTM + 4× `O_DIRECT`** | **1,549** | **10.04** (10.03–10.09) | **10.32** (10.30–10.36) | 32.0% | **2.75** | 0.65 | 1.42 | 55.83 |
| **5 GiB / 512 MiB** `Qwen3.6` | Compact GGUF | **1,470** | **11.33** (11.31–11.37) | **14.80** (14.77–14.80) | 31.5% | 5.00 | 0.65 | 1.42 | 30.69 |
| **6 GiB / 512 MiB** `Qwen4` (2-shard) | Buffered (`90e7cd0`) | 2,387 | 7.19 (7.02–7.43) | 7.73 (7.56–8.29) | 34.3% | 6.00 | 5.98 | 1.62 | 36.13 |
| **6 GiB / 512 MiB** `Qwen4` (2-shard) | **TTM + 4× `O_DIRECT`** | **1,407** | **8.32** (8.29–8.36) | **8.31** (8.30–8.44) | 35.2% | **3.19** | **1.42** | 1.62 | 49.40 |
| **6 GiB / 512 MiB** `Qwen4` (2-shard) | Compact GGUF | **1,317** | **11.04** (11.02–11.08) | **11.76** (11.71–11.81) | 34.4% | 6.00 | **1.42** | 1.62 | 26.07 |
| **10 GiB / `auto`** `Qwen3.6` (`6,604 MiB` / 3g) | Buffered (`90e7cd0`) | 939 | 15.93 (15.85–15.96) | 25.90 (25.37–26.34) | 82.9% | 10.00 | 0.65 | 7.38 | 13.05 |
| **10 GiB / `auto`** `Qwen3.6` (`6,604 MiB` / 3g) | **TTM + 4× `O_DIRECT`** | **837** | **19.25** (19.15–19.30) | **23.99** (23.65–24.16) | 83.0% | **2.73** | 0.65 | 7.38 | 20.75 |
| **10 GiB / `auto`** `Qwen3.6` (`6,605 MiB` / 3g) | Compact GGUF | **692** | **19.68** (19.65–19.82) | **26.47** (26.32–26.56) | 83.0% | 10.00 | 0.65 | 7.38 | 13.00 |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | Buffered (`90e7cd0`) | 925 | 11.51 (11.14–11.64) | 20.26 (19.50–22.00) | 75.4% | 10.00 | 9.95 | 6.65 | 25.88 |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | **TTM + 4× `O_DIRECT`** | 942 | **16.32** (16.27–16.33) | **22.48** (22.42–22.73) | 75.7% | **3.19** | **1.42** | 6.64 | **23.14** |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | Compact GGUF | **577** | **17.12** (17.09–17.14) | **24.01** (23.74–24.09) | 75.5% | 10.00 | **1.42** | 6.64 | **13.64** |

See [`docs/superpowers/specs/2026-12-22-amd-strix-linux-moe-streaming.md`](./superpowers/specs/2026-12-22-amd-strix-linux-moe-streaming.md) for the full `AMDGPU_GEM_USERPTR` `amdgpu_cs` analysis, Btrfs `O_DIRECT` pre-faulting findings, and excluded negative experiments.

**Memory accounting & layout notes on AMD RADV.** Linux `memcg` does not charge `amdgpu` DRM TTM GTT allocations (`drm-resident-gtt`) to cgroup v2 `memory.current`; TTM allocations consume host RAM directly (`MemAvailable` and `VK_EXT_memory_budget`), while `LoadPlan` bounds total allocations by the minimum of cgroup headroom, `MemAvailable`, and `VK_EXT_memory_budget`. Linux integrated-Vulkan streaming also coalesces LBA-adjacent demand misses per layer into a single lock/wakeup batch, overlaps `AllHit` CPU lookahead resolution with next-layer GPU execution, polls short layer fences for up to 140 µs before entering kernel `vkWaitForFences` sleep, runs the four-worker async priority reader pool in buffered mode as well (`async buffered bundle, four readers`, e.g. `16.08 / 21.07 tok/s` with `638 ms` TTFT on forced `--moe-cache-mb 2048` `Qwen4`), and pipelines `M > 1` deduplicated verification on `Qwen4` (`41.96 tok/s` OpenAI `prediction` `BurstEdit` in a 10 GiB zero-swap scope). In a 15 GiB no-swap scope with `--moe-cache-mb 8192` (three descriptor groups), TTM + `O_DIRECT` reached `19.78 / 24.76 tok/s` (`86.4%` hit rate) on `Qwen3.6` and `17.18 / 23.50 tok/s` (`81.5%` hit rate) on `Qwen4`, matching resident output. First-boot `.moe.qsc` build through server readiness in a 10 GiB no-swap scope took `3.82 s` (`1.88 GiB`) / `7.22 s` (`2.01 GiB`) for compact vs `70.37 s` (`16.01 GiB`) / `88.22 s` (`18.78 GiB`) for bundled on `Qwen3.6` / `Qwen4`. Use bundled (default) when zero expert page-cache growth is required; use `LUNATIC_MOE_DIRECT_GGUF=1` at creation when disk space is tight or when extra OS page cache is welcome. AMD integrated Vulkan devices (all Strix family, including Strix Point `1002:150e` and Strix Halo `1002:1586`) and Arc B390 (`8086:b082`) enable automatic `O_DIRECT` bundle streaming; other integrated Vulkan targets use the partitioned UMA planner with four-reader async buffered or compact reads until separately qualified. The measurements above are from Radeon 890M (Strix Point); Strix Halo is enabled by the same vendor-generic TTM + `O_DIRECT` path but has not been separately benchmarked.

### MoE NVMe expert streaming on 16 GiB Apple Silicon

`qwen4exp`, `qwen35moe`, and `nemochonk` (Mistral 5 Nano 95B) checkpoints can stream routed experts from NVMe instead of keeping the whole model resident. The default `--moe-stream auto` builds or opens `<model>.moe.qsc` when the full model exceeds the Metal working set but the pinned trunk + KV/state + at least 1/16 of routed experts fit; when the full model fits, it keeps the normal resident `.qsc` path. Use `--moe-stream on|off` to force it, `--moe-cache-mb <MiB>` to override the wired slot-pool budget (setting it also forces streaming under `auto`), `--moe-cache-bias <FLOAT>` for the optional tail-rank (ranks 5–8) residency tie-breaker (`0` by default and lossless), and `--moe-profile <PATH>` / `--no-moe-profile` for `<model>.moe.prof` routing telemetry. `probe` reports `streaming_moe` and `info` prints the streaming fit. Active servers emit `x-lunatic-moe-hit-rate` and `x-lunatic-moe-read-mib` response headers. The first load builds `.moe.qsc`; keep it.

Measured on a **10-core Apple M4 (16.0 GiB UMA, 11.84 GiB Metal 4 working set, macOS 26, Metal 4)** with `Qwen3.6-35B-A3B-GGUF` (`--ctx 4096 --slots 1`, warm `.moe.prof`, greedy `temperature: 0`, `reasoning_effort: none`, no `mmproj`). The same streaming path is used by `Qwen4` (`qwen4exp`):

| GGUF (size) | Mode | `prose` | `rust_code` | `math` | `code_edit` | MoE Hit Rate | Swapouts |
|---|---|---:|---:|---:|---:|---:|---:|
| `UD-IQ1_M` (`9.36 GiB`) | 100% in RAM | `35.0 tok/s` | `35.0 tok/s` | `38.8 tok/s` | `54.8 tok/s` | 100% | `0` |
| `UD-IQ3_S` (`12.73 GiB`) | Streamed lossless | `23.1 tok/s` | `20.8 tok/s` | `22.0 tok/s` | `27.6 tok/s` | 95.7% | `0` |
| `UD-IQ4_XS` (`16.51 GiB`) | Streamed lossless | `17.3 tok/s` | `16.7 tok/s` | `16.0 tok/s` | `27.3 tok/s` | 85.1% | `0` |
| `UD-IQ4_XS` (`16.51 GiB`) | `--moe-cache-bias 0.35` | `19.0 tok/s` | `19.7 tok/s` | `19.4 tok/s` | **`39.2 tok/s`** | 90.7% | `0` |
| `UD-Q4_K_M` (`20.61 GiB`) | Streamed lossless | `16.9 tok/s` | `16.1 tok/s` | `12.4 tok/s` | — | 77.7% | `0` |
| `UD-Q4_K_M` (`20.61 GiB`) | `--moe-cache-bias 0.40` | **`20.4 tok/s`** | **`19.6 tok/s`** | **`16.5 tok/s`** | — | 85.9% | `0` |

On a 16 GiB Apple M4, streaming keeps `20.61 GiB` `Qwen3.6-35B-A3B` `Q4_K_M` at zero swapouts (`16.1–16.9 tok/s` lossless, `19.2–20.4 tok/s` with `--moe-cache-bias 0.40`), and streams **`95.2B` `NemoChonk-Nano-95B-A7B-Preview`** (`24.9 GiB` `DMix-IQ2_XXS` at **`11.4–13.5 tok/s`** warm `TG128`/`TG64` and `28.2 GiB` `30.7G-DMix-Q2_K` at **`10.5–11.7 tok/s`**, `10.10 GiB` total Metal alloc, **`0` swapouts**) by keeping `token_embd.weight` demand-paged on host and overlapping Shortcut-MoE GDP/DSA mixer execution with `F_NOCACHE` NVMe expert DMA. Non-zero `--moe-cache-bias` is an opt-in routing tie-breaker for tail ranks; leave it at `0` when exact greedy output is required. For a larger file, use `info` first: the pinned trunk + KV/state must fit the GPU working set.

### Qwen4-35B-A3B on Apple M2 Ultra (60-core GPU, 192 GB UMA) — measured on `0.5.10`

[@gutelius reported](https://github.com/lunaroute/lunatic-local/issues/102) these results on a **prompt-echo task**
(listing handler names), not free-form prose. Setup: macOS 26.7.4, one model and client at a time,
greedy decoding, `LUNATIC_SUFFIX=0`, `--ctx 32768 --slots 1`. Cold = unique prompt; warm = exact repeat.

| Qwen4-35B-A3B checkpoint | Prompt tokens | Cold prefill | Cold decode | Warm decode |
|---|---:|---:|---:|---:|
| Stock UD-IQ4_XS, inline MTP | 782 | 845 ms | 92.7 tok/s | — |
| Stock UD-IQ4_XS, inline MTP | 22,142 | 19.1 s | 94.4 tok/s | — |
| Cyber IQ4_XS, no MTP | 22,142 | 17.8–18.1 s | 74.3 tok/s | 74.8 tok/s |
| Cyber IQ4_XS, external MTP | 22,142 | 18.7–18.8 s | 90.8 tok/s | **92.5 tok/s** |

On the same Cyber checkpoint, the external MTP head improved warm decode by **24%** but increased cold
prefill time. The separate `--no-draft` run reached 66.9 tok/s. In v0.5.10, the MTP-less default’s
higher prompt-echo rate included `ShadowBurstDrafter` copy-burst proposals from automatic JSON/diff
shadow views of the multiline prompt even with `LUNATIC_SUFFIX=0`; `--no-draft` disables all
speculative verification. Current builds suppress automatic shadow views under `LUNATIC_SUFFIX=0`,
while an explicit OpenAI `prediction` remains opt-in. In the `lunatic-local bench` matvec
microbenchmark, composed bandwidth was 385.4 GB/s for stock (`IQ4_XS` kernels: 427.5 GB/s) and 425.0 GB/s
for Cyber. See the [M2 Ultra recipe](../recipes/qwen4-35b-a3b/qwen4-35b-a3b-m2-ultra.md) for checkpoint
links, Metal head discovery, memory budgets, accuracy and observed greedy output differences.

### KV Cache Snapshot Across Proxy Model Switches (`--kv-snapshot`, Qwen4-35B-A3B UD-IQ4_XS on AMD Radeon 890M RDNA 3.5 Vulkan)

`serve --kv-snapshot` (proxy: `kv_cache_dir` + `kv_cache: true`) dumps the newest conversation bank at `SIGTERM` and reloads it at startup, so a model switched out for a subagent skips the cold re-prefill of the main agent's history when it comes back. Method: `python3 scripts/bench_kv_snapshot.py --port 8081 --tokens N --restart --snapshot /dev/shm/lunatic-kv/q4.kv` against a standalone server (`--restart --snapshot` restarts it with the flag and sends turn 2 first), and `--model qwen4 --switch-model qwen3.8` against a two-model `exclusive_pool` proxy. Turn 2 appends the assistant reply, a tool result and a new user message. Radeon 890M (`Ryzen AI 9 HX 370`, 60 GiB, `tmpfs` snapshot directory), `--ctx 32768`, temperature 0, reasoning off; cold = first request of a fresh process.

| Conversation | Cold prefill | Dump at `SIGTERM` | Restore at start | Next turn after switch-back |
| :--- | :--- | :--- | :--- | :--- |
| 7.7K tokens | 14.4–15.5 s | 194.7 MiB, 59 ms | 122 ms | `cached_tokens=7759`, 1.4 s (warm in-process: 1.35 s) |
| 31.8K tokens | 47–60 s | 485 MiB, 136 ms | 251 ms | `cached_tokens=31839`, first token 374 ms |

Proxy round trip Qwen4 → Qwen3.8-27B → Qwen4: evicting Qwen4 (including the dump) took 0.38 s, the switch back loaded weights in 5.9 s plus a 115 ms restore, and the next turn reused the full prefix where a cold switch-back re-prefilled 7.7K tokens in 14.4 s. Restoring is as fast as the in-process warm turn (1.39 s vs 1.35 s at 8K, 1.33 s vs 1.32 s at 32K). Restoring from a snapshot twice into fresh state, or running the same cold prefill twice, differs by up to 0.25 max logit on this Vulkan backend (the kernels are not run-to-run deterministic), so the parity oracle is the byte-exact bank / pool / anchor comparison in `kv_snapshot_round_trip_is_byte_exact` (`LUNATIC_TEST_MODEL=<qwen4 gguf> cargo test --release --locked -p model --lib kv_snapshot -- --ignored --nocapture --test-threads=1`), not greedy text.

### KV Cache Snapshot on Intel Arc B390 (Vulkan Xe3)

Same `--kv-snapshot` / proxy `kv_cache_dir` + `kv_cache: true` path, verified on the Intel Arc B390
iGPU (23.16 GiB heap, `/dev/shm`). Method: `python3 scripts/bench_kv_snapshot.py --port N --tokens N
--max-tokens 16 --restart --snapshot /dev/shm/<file>.kv` against a standalone `serve --kv-snapshot`
server (the initial server must already carry the flag so `SIGTERM` dumps it), and the same script
with `--model qwen9b --switch-model hy-mt3` against a proxy whose two models sit in separate groups
of one `exclusive_pool`.

| Engine / checkpoint | Conversation | Cold turn 1 | Dump at `SIGTERM` | Restore at start | Next turn after restart / switch-back |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Qwen35Gpu` (banked), `Qwen3.5-9B-MTP-NVFP4`, `--ctx 16384` | 7,781 tok → 7,850 live, 4 anchors | 13.44 s | `251.7 MiB` (263,964,872 B), exit `0.22–0.31 s` | `111.8 ms` (restart→ready `2.21 s`) | `cached_tokens=7834`, `first_ms=12 ms`, 0.47 s, text MATCH |
| Proxy `exclusive_pool` `qwen9b ↔ hy-mt3` | 7,834-tok turn 2 | 13.28–13.55 s | group stop `0.22 s` (`qwen9b.kv` 251.7 MiB) | reload `1.97 s` incl. restore (`hy-mt3` load `0.97 s`) | `cached_tokens=7834`, 2.61 s incl. reload, parity MATCH |
| `Dory2Gpu` (`D2KS`), `Dory2.0-4B-BF16`, `--ctx 8192` | 2,858 tok, `loops=2`, 3 anchors | — | `220.1 MiB`, exit `0.26 s` | `127.1 ms` (restart→ready `6.82 s`) | `cached_tokens=2841/2843`, `first_ms=163 ms`, parity MATCH |

Round-trip tests on Xe: `dory2_and_flint_kv_snapshot_round_trip`, `glimmer_gpu_kv_snapshot_round_trip`,
`nemotron_h_kv_snapshot_round_trip`, `qwen4_q4km::kv_snapshot_round_trip_restores_prefix_and_logits`,
`moe_nvfp4_vk::qwen35moe_kv_snapshot_round_trip_banked_and_batched` (now tolerates the Xe GDN
chunk-boundary drift like macOS: snapshot == in-memory prefix reuse exactly; cold 45-token prefill vs
39+6 differs at step 3 on the random-weight toy) and `hunyuan_vulkan_kv_snapshot_round_trip`
(`HY_MT3_GGUF`, 22 tokens `1.4 MiB`, `4.8 ms` / `0.8 ms`).

### KV Cache Snapshot Across Restarts on NVIDIA DGX Spark (`--kv-snapshot`, Qwen4-35B-A3B GGUF and HF `NVFP4` on `GB10` CUDA)

The CUDA Qwen4 engines persist a conversation the same way the Metal/Vulkan engine does: `serve --kv-snapshot <file>` (proxy: `kv_cache_dir` + `kv_cache: true`) dumps the live conversation at `SIGTERM` and reloads it at startup, so a restarted server or a model switched back in an `exclusive_pool` skips the cold re-prefill. GGUF `qwen4`/`qwen4exp` dumps the linear live cache (`[0..len)` trunk + MTP KV rows, index pool and tails, live GDN/conv/PLE-conv state) plus up to 3 anchors; HF `NVFP4`/`FP8` dumps slot 0's K/V/scale rows, index pool and the two prompt-cache checkpoints (chunk-aligned boundary and prompt end). Files are a CUDA-only `QKC1` container validated against the model file, `--ctx`, KV quantization, layer count, KV geometry and drafter presence; a mismatched, truncated or missing file is a cold start. Restored anchors carry no DFlash-2 KV copy, so the engine resets the drafter for that restore (lossless). Method: `python3 scripts/bench_kv_snapshot.py --port 8081 --tokens 8000 --restart --snapshot /dev/shm/q4.kv` against a standalone server (`--ctx 16384`, DFlash-2 drafter auto-discovered, snapshot on `/dev/shm`, temperature 0), turn 2 re-sent first after the restart; parity = the greedy text of turn 2 after the restart against the un-interrupted run.

| Engine / checkpoint | Conversation | Cold turn 1 | Dump at `SIGTERM` | Restore at start | Next turn after restart |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GGUF `UD-IQ2_M` | 7,841 tokens, 3 anchors | 2.9 s | `410.5 MiB`, 353 ms | 236 ms (process ready 21.1 s) | `cached_tokens=7759`, 0.49 s (warm in-process 0.72 s) |
| HF `NVFP4` | 7,809 tokens (`boundary@4096`, `end@7809`) | 2.2 s | `262.5 MiB`, 266 ms | 192 ms (process ready 76.8 s) | identical retry `cached_tokens=7809`, 0.31 s (warm in-process 1.37 s at `cached_tokens=4096`) |

Both restored turn 2 texts matched the un-interrupted run exactly. The HF engine's prompt-end checkpoint holds the final hidden state, so an identical prompt retry resumes without any prefill; a new turn extends from the chunk-aligned `boundary` checkpoint instead. Copies stage through pinned host memory with `cuMemcpyAsync`, so VRAM KV and UVA-mapped host KV (`--host-kv`) take the same path (`QWEN4_HF_HOST_KV=1` round-trip test on `GB10`). Tests: `crates/cuda/tests/qwen4_kv_snapshot.rs` (round trip, inline-MTP engine, other model / smaller `--ctx` / truncated / `off` / missing file) and `crates/cuda/tests/qwen4_hf_kv_snapshot.rs` (round trip with and without the drafter, truncated / disabled / tiny prompt), both against the real checkpoints.

### NVIDIA Nemotron-Labs Dory 2.0 4B (`dory2`, Looped Hybrid on Apple Silicon Metal)

Measured on `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (`8.24 GB`, 52 physical layers: 14 input + 24 recurrent layers looped `K = 1..4` times per token + 14 output; 23 Gated DeltaProduct + 6 NoPE GQA + 23 `ReLU²` MLP) via `tools/dory2_reference/bench.py` (`--ctx 4096`, `temperature: 0`, ~900-token deterministic prompt, 128 generated tokens, fresh prefix per run, median of 3 runs per cell; spread `< 1.5%`).

#### Apple M4 (10-core GPU, 16 GB UMA, macOS 26.6)

| Loops (`K`) | Physical layer visits / tok | `bf16` (`8.31 GiB`, lossless) Prefill / Decode | `--quant q8_0` (`4.47 GiB`) Prefill / Decode | `--quant q4_1` (`3.19 GiB`) Prefill / Decode |
|---:|---:|---:|---:|---:|
| `1` | `52` | **`525` / `19.5 tok/s`** (`1.71 s` TTFT) | `447` / **`32.6 tok/s`** | `455` / **`42.5 tok/s`** |
| `2` *(default)* | `76` | **`360` / `13.7 tok/s`** (`2.50 s` TTFT) | `306` / **`22.8 tok/s`** | `312` / **`29.1 tok/s`** |
| `3` | `100` | **`274` / `10.6 tok/s`** (`3.29 s` TTFT) | `233` / **`17.6 tok/s`** | `237` / **`23.5 tok/s`** |
| `4` | `124` | **`221` / `8.6 tok/s`** (`4.08 s` TTFT) | `188` / **`14.3 tok/s`** | `191` / **`19.2 tok/s`** |

- **Code editing (`BurstEdit`):** With OpenAI `"prediction"` on a 220-token Python refactor at `K = 2` loops, lossless `bf16` reaches **`50.5 tok/s`** warm (`41.9 tok/s` cold including prefill) via `ShadowBurstDrafter` + `BN = 8` (`M <= 8`) `matmul2d` verification (`LUNATIC_NO_BURST=1` opts out).
- **Exact parity:** Lossless `bf16` matches the `llama.cpp` `dory2` reference implementation **`576/576` greedy tokens across all 12 parity cases** (`K = 1..4` × 3 prompts, 48 teacher-forced steps each; `dory2_gpu_matches_llama`).
- **Kernel notes (`crates/model/src/dory2.metal`):**
  - **Zero-staging `device bfloat × device half -> float` Metal 4 `MPP` prefill (`OP 13`):** Streams `BF16` weights and `F16` activations directly into `mpp::tensor_ops::matmul2d` (`MPPTensorOpsMatMul2d.h`) without threadgroup staging, `BF16 -> F16` ALU unpacking or K-loop barriers (`LUNATIC_ENABLE_NAX=0` selects the Metal 3 `simdgroup_float8x8` fallback). Fuses the 6 DeltaProduct projections (`[3072 -> 14752]`) and 3 GQA QKV projections (`[3072 -> 5120]`) plus `ReLU²`, adapter scale/add, and gated residual epilogues.
  - **Register-resident rank-3 Householder DeltaProduct recurrence (`OP 3`):** Keeps each `[64, 96]` head state in 2-lane-per-column `8 × float4` registers across the entire prefill chunk (`17.3×` faster than per-step device round-trips).
  - **Exact `ReLU²` column-sparse `ffn_down` (`OP 14 + OP 15`):** Exploits Dory 2.0's measured ~`90.1%` exact-zero post-`ReLU²` MLP activations during `M = 1` decode by transposing `ffn_down` once at load (`[12288, 3072]`, shared with `OP 13` `transpose_left = true` prefill at zero extra memory) and reading only non-zero columns.
  - **Apple M5 Neural Accelerator (`Apple10+`) `W8A8` prefill (`OP 16 + OP 17`):** Under `--quant q8_0`, `gpu.has_nax()` automatically enables block-32 `int8_t × int8_t -> int32_t` `matmul2d` prefill (`q8_0+w8a8`; override with `LUNATIC_DORY_W8A8=0|1`).
  - See the [Dory 2.0 4B Apple Silicon recipe](../recipes/dory2-4b/dory2-4b-apple-silicon.md) (which also has the M4 Max 64 GB head-to-head against NVIDIA's `llama.cpp` fork).

#### NVIDIA DGX Spark (`GB10`, 128 GB UMA, `sm_121a`, 48 SMs, `233.5 GB/s` LPDDR5x)

Measured via `crates/cuda/tests/dory2_real.rs` (`--ctx 32768`, `chunk 512`, `temperature: 0`, 1 slot, `per_loop` KV) on NVIDIA's `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (`7.7 GiB`) and official `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` HF directory (`3.3 GiB`, mixed `NVFP4`/`MXFP8`/`BF16`, imported once into `.lunatic-dory2-v2.{gguf,qsc}`).

| Weights (VRAM @ 32K) | `K` | Prefill 512 / 4096 (tok/s) | `M = 1` decode full-logits / greedy `Q8P` (tok/s) | Cold / warm TTFT (ms) |
|---|---:|---:|---:|---:|
| BF16 GGUF (`11.5 GiB`) | `1` | `4,876` / **`5,010`** | **`40.0`** | `105` / `26` |
| BF16 GGUF (`11.5 GiB`) | `2` | `3,351` / **`3,433`** | **`28.4`** | `153` / `38` |
| BF16 GGUF (`11.5 GiB`) | `3` | `2,518` / **`2,565`** | **`22.0`** | `203` / `48` |
| BF16 GGUF (`11.5 GiB`) | `4` | `2,071` / **`2,011`** | **`17.8`** | `247` / `59` |
| NVFP4 cache (`6.3 GiB`) | `1` | `8,544` / **`8,894`** | `89.2` / **`97.6`** | `60` / `13` |
| NVFP4 cache (`6.3 GiB`) | `2` | `5,765` / **`5,575`** | `60.2` / **`66.4`** | `89` / `17` |
| NVFP4 cache (`6.3 GiB`) | `3` | `4,383` / **`4,443`** | `48.3` / **`50.3`** | `117` / `23` |
| NVFP4 cache (`6.3 GiB`) | `4` | `3,482` / **`3,546`** | `39.2` / **`40.5`** | `147` / `29` |

Long-context sweep & mid-context NIAH on the NVFP4 cache (`K = 2` default, greedy `Q8P`, `16` decode steps after prefill):

| Context (`--ctx`) | Prompt tokens | `K` | Prefill tok/s | Prefill time | `M = 1` decode @ ctx (tok/s) | NIAH |
|---:|---:|---:|---:|---:|---:|---|
| `8,192` | `7,261` | `2` | `5,370` | `1.35 s` | `59.8` | PASS |
| `16,384` | `15,261` | `2` | `5,201` | `2.93 s` | `55.6` | PASS |
| `32,768` | `31,261` | `1` / `2` / `4` | `7,084` / `4,696` / `2,777` | `4.41` / `6.66` / `11.26 s` | `71.7` / `48.8` / `29.8` | PASS |
| `65,536` | `63,261` | `2` | `3,953` | `16.00 s` | `39.4` | PASS |
| `131,072` | `127,261` | `2` | `3,018` | `42.17 s` | `28.1` | PASS |
| `262,144` | `255,261` | `2` | `2,111` | `120.92 s` | `17.9` | PASS |

- **Exact parity:** BF16 GGUF matches NVIDIA's `llama.cpp` fixture **`288/288` greedy steps across `K = 2, 4`** (`0` failures, `0` near ties, worst `|logprob err| = 0.0100`); NVFP4 cache passes **8/8 NIAH** through the full `262,144`-token trained limit and matches `32/32` greedy tokens on the 900-token `chat_long_loops2` prompt.
- **Hardware-wall roofline (`crates/cuda/src/dory2.rs` + `crates/cuda/cu/dory2_ops.cu`, 0 `ptxas` spills across all 20 kernels on `sm_86`/`sm_120a`/`sm_121a`):**
  - **M=1 decode** hits **85%** of GB10's zero-overhead weight-only LPDDR5x ceiling (`10.24 ms` vs `8.68 ms` floor at `K = 1`; `15.07 ms` vs `12.60 ms` at `K = 2`): `Q8` @ `98–102%`, `NVFP4` @ `90–94%` (merged same-format projection groups with deferred `part_scales`), `Q8P` screened `lm_head` @ `104%`, `d2_bf16_gemv_f32x` @ `90%`, `d2_ffn_down_sparse_q8` (`Q8_0` transposed `ReLU²`-sparse MLP), `d2_gdp_recur_m1` (`512` threads, `4.9 µs` L2-bound), `d2_adapter_up_add_q8` (fuses `EMIT` + `Q8` GEMV + `RESID`, eliminating 98 graph nodes/tok at `K = 2`), and `d2_attn_decode_hd128_g3` (`100%` of `233.5 GB/s` on f16 KV at `32K–256K`).
  - **Prefill** runs Blackwell `W4A4` `OMMA.16864` (~`180 TFLOPS`), fused bit-exact `d2_relu2_nvfp4_sm120` (>100% DRAM roof via L2), time-tiled `d2_gdp_conv` (`T = 32`, `92.5%` of DRAM roof), 256-thread `d2_gdp_recur_fast`, single-pass register-cached `DORY2_OP_RESID_NORM`, and 2-stage `cp.async.cg` direct-F16 `HMMA.16816` `gl_attn_prefill_tc` (identity gate).
  - See the [Dory 2.0 4B DGX Spark recipe](../recipes/dory2-4b/dory2-4b-dgx-spark.md).

#### NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 24 GiB GDDR6X, `936 GB/s`)

The same `crates/cuda/tests/dory2_real.rs` harness and checkpoints on one RTX 3090 (driver `620.70.10`, CUDA 13.5). Every projection is a canonical `QscLinear` on Ampere (`BF16` HMMA, `NVFP4` W4A8 `IMMA.16832`, `Q8_0`): the Blackwell-only NVFP4 repacking and `W4A4` prefill take no part.

| Weights (VRAM @ 32K) | `K` | Prefill 512 / 4096 (tok/s) | `M = 1` decode full-logits / greedy HTTP (tok/s) | Cold / warm TTFT (ms) |
|---|---:|---:|---:|---:|
| BF16 GGUF (`11.6 GiB`) | `1` | `7,053` / **`7,556`** | **`124.8`** / **`127.3`** | `73` / `8` |
| BF16 GGUF (`11.6 GiB`) | `2` | `4,823` / **`5,109`** | **`88.8`** / **`89.4`** | `106` / `12` |
| BF16 GGUF (`11.6 GiB`) | `3` | `3,665` / **`3,871`** | **`68.8`** / **`69.2`** | `140` / `16` |
| BF16 GGUF (`11.6 GiB`) | `4` | `3,023` / **`3,116`** | **`56.1`** / **`56.5`** | `169` / `19` |
| NVFP4 cache (`6.8 GiB`) | `1` | `6,667` / **`6,973`** | **`209.7`** / **`231.7`** | `77` / `5` |
| NVFP4 cache (`6.8 GiB`) | `2` | `4,585` / **`4,789`** | **`147.7`** / **`157.9`** | `112` / `8` |
| NVFP4 cache (`6.8 GiB`) | `3` | `3,494` / **`3,641`** | **`113.7`** / **`119.3`** | `147` / `10` |
| NVFP4 cache (`6.8 GiB`) | `4` | `2,823` / **`2,937`** | **`92.1`** / **`96.1`** | `181` / `13` |

Greedy HTTP is `serve --ctx 8192`, `temperature: 0`, 256 thinking tokens, two runs per cell (spread under `2%`). NVFP4 decode is `1.7–1.8×` BF16 at every `K`; BF16 prefill is `1.1–1.4×` NVFP4 because Ampere runs NVFP4 through W4A8 `IMMA` (the GB10's `W4A4` path is Blackwell-only, which is why the GB10 prefills NVFP4 faster than the 3090 while decoding `2.3–2.4×` slower).

Long-context sweep & mid-context NIAH on the NVFP4 cache over HTTP (`serve --ctx 131072`, greedy, needle at the middle of the prompt, 8-token answer):

| `--ctx` | Prompt tokens | `K` | Prefill tok/s | TTFT | Decode @ ctx (tok/s) | NIAH |
|---:|---:|---:|---:|---:|---:|---|
| `131,072` | `7,291` | `2` | `4,493` | `1.6 s` | `129` | PASS |
| `131,072` | `15,283` | `2` | `4,462` | `3.4 s` | `129` | PASS |
| `131,072` | `31,285` | `2` / `4` | `4,092` / `2,521` | `7.6` / `12.4 s` | `124` / `92` | PASS |
| `131,072` | `63,289` | `2` | `3,526` | `18.0 s` | `93` | PASS |
| `131,072` | `127,297` | `2` | `2,720` | `46.8 s` | `69` | PASS |

VRAM at `--ctx 131072` with the NVFP4 cache: `12.3 GiB`. The synthetic `crates/cuda/tests/dory2_cuda.rs` (11 tests) and `crates/serve/tests/dory2_cuda_serve.rs` pass unchanged on `sm_86`, and `dory2_cuda_real_greedy_vs_llama_fixture` matches **`288/288`** steps (`0` near ties, worst `|logprob err|` `0.0079`). See the [Dory 2.0 4B RTX 3090 recipe](../recipes/dory2-4b/dory2-4b-rtx3090.md).

### Dory 2.0 4B (`dory2`) on AMD Radeon 890M (RDNA 3.5 Vulkan)

The GLSL port of the Dory engine kernels (`crates/vk/shaders/dory2.comp`) on a Ryzen AI 9 HX 370 (60 GiB, Vulkan 1.3, `--ctx 4096`), temperature 0, HTTP `/v1/chat/completions`, fresh server per cell. Prefill uses `GL_KHR_cooperative_matrix` 16x16x16 f16 WMMA tiles over `f16vec2` shared memory (`BM=64, BN=128, WG=256` at 4 WGs/CU, zero-transpose `ColumnMajor` WMMA for `ffn_down`, `SINGLE_MAT=1` fast path, packed `f16vec2` unpack and `packHalf2x16` stores); `M = 2..8` (`BurstEdit` verify and short tails) uses a streaming K-major batched GEMV (avoiding 64-row cache-line thrash on quantized `M <= 8` batches); decode uses vectorized `uvec4`/`uvec2` branch-free GEMVs and `HOST_CACHED` `alloc_readback` logits (streaming at 95–97% of the APU's ~83 GB/s DRAM ceiling).

| Metric (HTTP, `--ctx 4096`, T=0) | Radeon 890M `bf16` | `q8_0` | `q4_1` | Apple M4 16 GB `bf16` (recipe) |
| :--- | :--- | :--- | :--- | :--- |
| Decode, 1 / 2 / 4 loops (`num_loops`) | `13.6` / `9.3` / `6.5 tok/s` | `22.8` / `16.3` / `11.0 tok/s` | `35.1` / `25.6` / `16.5 tok/s` | `19.5` / `13.7` / `8.6 tok/s` |
| Prefill, 1 / 2 / 4 loops (3,655-tok prompt) | `673` / `476` / `290 tok/s` | `801` / `543` / `331 tok/s` | `861` / `571` / `353 tok/s` | `525` / `360` / `221 tok/s` (900-tok) |
| `BurstEdit` (`"prediction"`, 224-tok edit, K=2) | `47.1 tok/s` | `68.9 tok/s` | `78.4 tok/s` | `50.5 tok/s` |
| 900-tok fixture TTFT, 1 / 2 / 4 loops | `1.15 s` / `1.68 s` / `2.74 s` | | | `1.71 s` / `2.50 s` / `4.08 s` |

**Against NVIDIA's llama.cpp fork** (`shan18/llama.cpp` `nemotron-academia` @ `957aeb2`, `-DGGML_VULKAN=ON`, both engines on Vulkan, BF16, `--ctx 4096`, the 900-token `chat_long_loops1` fixture prompt and 128 streamed tokens, fresh process per run, three runs per cell with spread under 1%, `tools/dory2_reference/bench.py`):

| Loops | Prefill (tokens/s): lunatic-local / llama.cpp | Decode (tokens/s): lunatic-local / llama.cpp | 128-token request: lunatic-local / llama.cpp |
| ---: | ---: | ---: | ---: |
| 1 | `785` / `238` (3.3×) | `13.3` / `9.7` (1.37×) | `10.7 s` / `16.8 s` (1.57×) |
| 2 | `535` / `164` (3.3×) | `9.4` / `6.8` (1.38×) | `15.2 s` / `24.1 s` (1.59×) |
| 4 | `328` / `102` (3.2×) | `5.9` / `4.3` (1.37×) | `24.2 s` / `38.5 s` (1.59×) |

Correctness is pinned against NVIDIA's llama.cpp fixtures (`576/576` teacher-forced tokens exact at 1–4 loops, worst |logprob| error `0.019`, same order as the CPU reference) and the toy-checkpoint engine tests against the CPU reference (`cargo test -p model --test dory2_gpu`; decode within `3e-3` on RDNA versus `1e-3` on Apple, argmax equal on every step). Multi-token batches submit in pieces of 128 GPU commands (`DORY2_SUBMIT_ITEMS=<n|0>`) to stay under amdgpu's `2000 ms` `lockup_timeout`.

### Dory 2.0 4B (`dory2`) on Intel Arc Xe3 Vulkan (Arc B390 / Panther Lake)

The GLSL Dory engine (`crates/vk/shaders/dory2.comp`) on an Intel Core Ultra X7 358H / Arc B390 iGPU
(Framework Laptop 13 Pro, 30.9 GiB LPDDR5x, ANV Vulkan 1.4, `--ctx 4096`, temperature 0, HTTP
`/v1/chat/completions`). Non-matrix ops and `M = 1` decode use 32-lane subgroups (`subgroupSizeControl`),
while batched prefill (`OP 13`, `DORY2_XMX`, selected when `coopmat.f16_m == 8`) dispatches native
**8×16×16 F16 Intel XMX** cooperative-matrix pipelines over 16-lane (`SIMD16`) subgroups (`BM=64,
BN=128, WG=256` with `RM=2, CN=2`, zero-transpose `ColumnMajor` loads on `[K, M]` `ffn_down` with zero
extra VRAM, and shuffle-free 32-bit `packHalf2x16` stores; `W_TRANS=0 && BN=8` reuses the 32-lane
streaming K-major batched GEMV for `BurstEdit` verify, and `DORY2_NO_XMX=1` forces the scalar f32
fallback). Measured with `tools/dory2_reference/bench.py`, 900-token fixture prompt, 128 streamed
tokens, three runs per cell:

| Precision (`--ctx 4096` memory) | Loops | Prefill (`900`-tok) | Decode | 900-tok TTFT | `BurstEdit` (`"prediction"`, K=2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bf16` (`8.31 GiB`) | 1 / 2 / 4 | **`1,181` / `837` / `519 tok/s`** | **`19.0` / `13.3` / `8.3 tok/s`** | `0.76` / `1.08` / `1.73 s` | **`55.2 tok/s`** |
| `--quant q8_0` (`4.47 GiB`) | 1 / 2 / 4 | **`1,222` / `842` / `518 tok/s`** | **`30.4` / `21.2` / `13.3 tok/s`** | `0.74` / `1.07` / `1.74 s` | **`72.3 tok/s`** |
| `--quant q4_1` (`3.19 GiB`) | 1 / 2 / 4 | **`1,269` / `876` / `539 tok/s`** | **`43.0` / `30.8` / `19.6 tok/s`** | `0.71` / `1.03` / `1.67 s` | **`91.1 tok/s`** |

XMX prefill is **`9.6–10.3×` faster** than the scalar f32 fallback (`115` / `87.5` / `50.4 tok/s` on
`bf16`), outperforming both the Radeon 890M (`785` / `535` / `328 tok/s` `bf16`) and the 16 GB Apple
M4 (`525` / `360` / `221 tok/s` `bf16`) across every precision and loop count, while also leading on
plain decode and `BurstEdit`. The llama.cpp Vulkan comparison of the AMD section was not run here
(NVIDIA's fork is not on this machine; stock `llama.cpp` does not load `dory2`).

Correctness is pinned against NVIDIA's llama.cpp fixtures on the real checkpoint
(`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8.31 GiB at 4K context): **`576/576` teacher-forced
tokens exact at 1–4 loops** (`12 × 48`, worst `|logprob|` error vs CPU `0.00441`, vs fixture `0.02259`),
plus `cargo test -p model --test dory2_gpu` (`33/33`, including the segmented-batch
`eval_logits_batch_segmented_parity_and_invariance`: sequential parity `< 5e-3`, `0.0` reverse-order
invariance, prefix state untouched) and `xmx_op13_all_formats_layouts_and_epilogues_match_scalar`.

Segmented `/v1/systemone` batching (`eval_logits_batch`, shared Vulkan shader: `sc.segs` descriptors,
read-only GDP state per segment, batched LM head) verified on Arc B390: 3,661-token shared state,
8 questions (`noul`/`choice`/`score`, `--ctx 4096`, `num_loops` 2, `ssm.state_size = 64` so the
segmented path is taken), medians of 4 runs after warmup: warm Q=8 **`541–584 ms`** vs forced-sequential
fallback in the same request **`1,272 ms`** (**`2.2–2.4×`**, 8 warm single-question `/v1/systemone`
requests sum to `1,293 ms`; per-question `132–188 ms`), cold Q=8 request (incl. prefix prefill)
`1,240–1,262 ms`; max abs probability diff batched vs individual **`1e-6`**.


## Development & Testing

```bash
# Unit & synthetic GPU kernel tests (no large model files required)
cargo test --workspace

# GPU-vs-CPU kernel parity tests (synthetic tensors, runs on local Vulkan GPU)
cargo test --release -p kernels --test inkling_ops --test qwen35_ops --test vit_ops --test flint_ops -- --nocapture

# Hardware model parity gates (require GGUF + .qsc sidecar in models/)
cargo test --release -p model --test inkling_gpu -- --ignored --nocapture --test-threads=1
cargo test --release -p model --test dspark_gpu  -- --ignored --nocapture --test-threads=1
cargo test --release -p model --test gpu_decode gpu_graph_reproduces_llama_fixtures -- --ignored --nocapture

# Benchmarks & perplexity evaluation
cargo build --release --bin perf_inkling
./target/release/perf_inkling --iters 128
./target/release/perf_inkling --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 3 --iters 128
./target/release/perf_inkling --ppl README.md --draft models/dspark-Inkling-2-Mini-Q8_0.gguf
```

### Fermion Research Neutrino-2 (`neutrino2`, Looped 128-Expert MoE on Apple Silicon Metal)

Native Rust/Metal reader for the `FV51MAC1` checkpoint (`FermionResearch/Neutrino-2`, `neutrino-2-mac.weights`, 24 physical layers visited 48 times, 128 routed experts with cyclic 4–8 bit payloads) plus optional v4 EAGLE3 greedy speculative decoding (`FermionResearch/Neutrino-2-Draft`).

| Machine | Mode | Context | Metal buffers | Cold prefill | Decode (plain / EAGLE3) |
|---|---|---:|---:|---:|---:|
| Apple M4 Max (40-core, 128 GB, macOS 27.2) | Expanded (`LUNATIC_ICB=1`) | 32K | 14,466 MiB | **790.0 tok/s** (LongBench pooled, 47.3K tok) | **159.3** HumanEval / **121.7** GSM8K (EAGLE3) |
| Apple M4 (10-core, 16 GB, macOS 26.6) | Auto-fused (`LUNATIC_NEUTRINO_FUSED=1`) | 8K / 32K | 5,642 / 5,936 MiB (6,410 @ 32K) | **176–209 tok/s** (460–3.3K prompt; 7.4K–42K warm) | **26.2–28.1** plain / **28.3** prose · **44.7** Python code (EAGLE3) |

- **Fused 16 GB path (`crates/model/src/neutrino/fv51.metal`):** Automatically selected when the expanded 16-bit LUT estimate exceeds Metal's recommended working set (`LUNATIC_NEUTRINO_FUSED=0|1` overrides). Uses 192-thread (6 SIMD groups × 16-symbol block) coalesced `uint2`/`uint4` shift-register decoding with inline LUT `fma` accumulation (`fused_block_apply` for `M=1` and EAGLE3 `small_routes`, `fused_half_block` for prefill `ExpertTile::unpack`), cutting the 96 `Expert` dispatches from 47.8 ms to **16.8 ms** on M4.
- **M5+ (`Apple10+`) NAX:** `OP_Expert` and `OP_Projection` dispatch Metal 4 `mpp::tensor_ops::matmul2d` on `Apple9` and `Apple10+ && LUNATIC_HAS_NAX` (restricting tiles to `{8, 16, 32}`, honoring `LUNATIC_ENABLE_NAX=0`, with automatic `simdgroup_float8x8` fallback). See [`recipes/neutrino-2/README.md`](../recipes/neutrino-2/README.md).

#### Neutrino-2 CUDA (`sm_86`, RTX 3090 `TP=1` / `TP=2`)

Zero-`cuBLAS` CUDA engine (`crates/cuda/src/neutrino.rs`, `crates/cuda/cu/neutrino_ops.cu`) reading the
same `FV51MAC1` checkpoint directory: fused cyclic 4–8 bit expert decode inline (no expanded LUT),
NF4/NF5 attention projections, FP16 KV, optional v4 EAGLE3 draft, text only, one slot, context
`1..=131_072`. `--tp 1` or `--tp 2` (expert-parallel experts `0..63`/`64..127`, head-sharded
attention by KV group, zero-NCCL host-mapped 4-slot exchange ring, 2 exchanges per visit = 96/token,
one CUDA graph per rank, TP=2 rank 1 skips head/draft ops).

| Machine | Mode | Decode (`ctx 4096`, greedy, 96-step best-of-3) | Notes |
|---|---|---:|---|
| 1× RTX 3090 (24 GB) | `TP=1`, no draft | **113 tok/s** (`8.8 ms/tok`) | ~1250 kernels/token; kernel sum ~8.4 ms |
| 2× RTX 3090 (24 GB) | `TP=2 --devices 0,1`, no draft | **121 tok/s** (`8.3 ms/tok`) | + 96 exchanges at ~6.5 µs each |
| 1× / 2× RTX 3090 | EAGLE3 draft | same greedy text as no-draft | draft proposed/accepted `15/9` in the 16-token fixture |

- **TP=1 vs TP=2 parity:** greedy tokens match on the short fixture (`The capital of France is` →
  `" Paris.\n\nThe capital of France is Paris.\n\nThe capital of France is"`), max logit diff
  `~0.007`; longer runs can flip near-tie tokens (expert-parallel partial-sum float association).
- **Per-token kernel breakdown (TP=1):** `neu_expert_gemv` ~3.0 ms (fused packed payloads, 2.1 GB/token
  at ~670 GB/s ≈ 80% of the 3090's 843 GB/s), `neu_attn_proj` ~0.85 ms, `neu_depth` ~0.70 ms,
  `neu_rotate` ~0.6 ms, `neu_attn_dec_part`+`sum` ~0.5 ms, `neu_dense_h` ~0.52 ms, `neu_nf4` ~0.40 ms,
  `neu_gate_route` ~0.30 ms, `neu_message_gate`/`neu_normalize_pair`/`neu_residual` ~0.2 ms each,
  head (`neu_tail` + `neu_nf3` + `neu_nf4` tier 1) ~0.32 ms, plus ~2 µs elementwise floors.
- **TP=2 per-rank:** expert GEMV ~2.0–2.2 ms, `attn_proj` ~0.5 ms, exchange ring ~0.6 ms of the
  critical path; the remaining ~4 ms of dense ops (`rotate`, `depth`, `dense_h`, `nf4`, head) are
  replicated because they mix all hidden dimensions every visit.
- **Tuning highlights:** 8-warp `neu_expert_gemv`; `ld.global.cs` streaming loads for one-shot payloads;
  packed 1D `(task, row-group)` `attn_proj` grid with dynamic splits (block 384); dynamic-split
  `neu_nf4` (block 1024 for `o_proj`); `neu_gate_route` at 128 single-logit CTAs (block 512) with the
  TP=2 expert filter in its router epilogue; single-barrier `block_sum8`/`block_sum_n`; 4-warp-group
  down-rotation; attention decode `n_splits` 4 local / `clamp(ceil(ctx/1024),2,16)` global.
- **Tests:** `cargo test --release --locked --no-default-features --features cuda -p cuda --test
  neutrino_kernels` (scalar references + TP=2 exchange round-trip), and with `NEUTRINO_MODEL_DIR`:
  `--test neutrino_cuda -- --ignored --nocapture` (TP=1 greedy, TP=2 parity, decode benchmark).
  `0` `ptxas` spills on `sm_86`/`sm_120a`/`sm_121a`.

### Dedicated Decision Encoders on NVIDIA DGX Spark (`GB10`, `sm_121a` CUDA: `pplx-decider-v4` & `Nemotron-3.5-Decision-8B-NVFP4`)

Measured on **`sparky1`** (`1× NVIDIA GB10`, `sm_121a`, 48 SMs, 121.69 GiB unified LPDDR5x, CUDA 13.0, `0` `ptxas` stack spills in `pplx_decider.cu`, `nemotron_decision.cu`, and `qsc_gemm_imma.cu`), loopback HTTP `/v1/systemone` & `/v1/decisions` medians. Both engines use Blackwell `QMMA.SF.16832` (`MXFP8` on `Q8_0` and pre-unpacked `NVFP4` weights), fused warp-level MXFP8 producers (`pplx_res_add_rmsnorm_mxfp8` with BF16 intra-forward `d_h`, `pplx_swiglu_bf16_mxfp8`, `pplx_gdn_norm_gate_bf16`), fused `[2*n_ff, e]` `w_gate_up`, BF16 intermediates, GPU `pplx_embed_lookup`, and final-layer readout pruning (`prune_last`). Full recipes: [`recipes/pplx-decider/pplx-decider-dgx-spark.md`](../recipes/pplx-decider/pplx-decider-dgx-spark.md) and [`recipes/nemotron-3.5/nemotron-3.5-dgx-spark.md`](../recipes/nemotron-3.5/nemotron-3.5-dgx-spark.md#nemotron-35-decision-8b-nvfp4-mistral3-bidirectional-encoder-on-dgx-spark-gb10).

| Model / Quant | `1Q` short | `3Q` ticket | `Q=8` medium | `Q=4` long | Shared-state / alt mode | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`pplx-decider-flash-v1.3` (`q8_0`, MXFP8)** | **`27.2 ms`** (81t) | **`37.8 ms`** (360t) | **`375.4 ms`** (`12,211 tok/s`, 4.6Kt) | **`2,179 ms`** (`11,068 tok/s`, 24.1Kt) | `isolated`: **`74.5 / 558.5 ms`** | `1.7–3.4×` over IMMA32 baseline; 1280×720 JPEG `567 / 178 ms` cold/warm; `/v1/decisions` `33.8 ms` |
| **`pplx-decider-flash-v1.3` (`q4_1`, IMMA32)** | **`27.3 ms`** | `61.5 ms` | `734.1 ms` (`6,244 tok/s`) | `4,400 ms` (`5,481 tok/s`) | — | Native `Q4_1` `IMMA32` (`128x128`/`64x128`/`m{8,16,32}_tc`), `2.2–2.75×` over `64x32` fallback |
| **`pplx-decider-flash-v1.3` (`bf16`, HMMA)** | `76.0 ms` | `94.0 ms` | `831.6 ms` (`5,512 tok/s`) | `5,280 ms` (`4,568 tok/s`) | — | Lossless reference weights (`q8_0` MXFP8 ticket probs within `0.0006`) |
| **`Nemotron-3.5-Decision-8B-NVFP4` (MXFP8)** | **`48.6 ms`** (141t) | **`81.9 ms`** (560t) | **`675.7 ms`** (`7,791 tok/s`, 5.3Kt) | **`1,877 ms`** (`6,947 tok/s`, 13.0Kt) | `state_sees_no_questions`: **`57.1 / 177.7 / 522.4 ms`** | **`2.6–7.2×`** over IMMA32 Split-K (`124.8 / 360.1 / 3,302 / 13,429 ms`), **`BAT = 0.00000000`** |

- **Proxy mode (`lunatic-local proxy`):** both HF directories run co-resident unpooled on GB10 (~25 GiB combined: `pplx-flash` `40.7 ms`, `nemotron-decision` `85.6 ms`, `pplx-flash` 2-request JSON-array `/v1/systemone` `62.4 ms`, 4 concurrent requests `176.6 ms`) or in an `exclusive_pool` (`0.46 s` drain + `3.9–5.5 s` switch); chat endpoints reject pre-load in `0.3 ms`.

### Dedicated Decision Encoders on NVIDIA RTX 3090 (`sm_86` Ampere CUDA: `pplx-decider-v4` & `Nemotron-3.5-Decision-8B`)

Measured on `1× NVIDIA GeForce RTX 3090` (`sm_86`, 82 SMs, 24 GiB GDDR6X, 936 GB/s, CUDA 13.5, `0` `ptxas` stack spills in `pplx_decider.cu` and `nemotron_decision.cu`), loopback HTTP `/v1/systemone` & `/v1/decisions` medians. `PplxDeciderCuda` packs quantized weights into per-channel `int8` (`W8A8` `IMMA.16832`, 3-stage XOR-swizzled `cp.async`, `2 CTAs/SM`, folded RMSNorm + 1-pass `pplx_res_add_rmsnorm_w8a8`, fused `pplx_gdn_norm_gate_w8a8`, `pplx_swiglu_bf16_w8a8`, and 256-thread `BQ = 128, BK = 16` `pplx_seg_fa_hmma_d256` with `__any_sync` skip-rescale; `LUNATIC_NO_PPLX_W8A8=1` opt-out), pinning the RTX 3090 at `348 W / 350 W TDP` and beating DGX Spark (`GB10`) across every workload. `NemotronDecisionCuda` defaults to lossless `BF16` `HMMA.16816` (`14.06 GiB`, `cos = 0.999996`, `BAT = 0.00000000`; `LUNATIC_NO_ND_BF16=1` opt-out to `4.61 GiB` `QscLinear`, `LUNATIC_ND_W8A8=1` opt-in for `7.2 GiB` folded-norm `W8A8`). Full recipes: [`recipes/pplx-decider/pplx-decider-rtx3090.md`](../recipes/pplx-decider/pplx-decider-rtx3090.md) and [`recipes/nemotron-3.5/nemotron-3.5-rtx3090.md`](../recipes/nemotron-3.5/nemotron-3.5-rtx3090.md).

| Model / Mode | `1Q` short | `3Q` ticket | `Q=8` medium | `Q=4` long | Shared-state / alt mode | Notes |
|---|---:|---:|---:|---:|---:|---|
| **`pplx-decider-flash-v1.3` (`Q8_0`, W8A8)** | **`13.8 ms`** | **`27.5 ms`** | **`365.9 ms`** (`12,528 tok/s`, 4.6Kt) | **`2,150 ms`** (`11,220 tok/s`, 24.1Kt) | `isolated`: **`19.0 / 72.5 / 562.3 ms`** | **`1.37–1.90×`** over `Q8_0` IMMA32 baseline (`18.8 / 41.8 / 696 / 3,728 ms`); 1280×720 JPEG `123.0 ms` warm (`1.66×`); `~5.0 GiB` VRAM |
| **`Nemotron-3.5-Decision-8B` (`Q4_K_M`, BF16 HMMA)** | **`54.4 ms`** | **`102.2 ms`** | **`1,305 ms`** (5.3Kt) | **`3,343 ms`** (13.0Kt) | `state_sees_no_questions`: **`90.2 / 283.4 / 880.1 ms`** | **`1.34–1.49×`** over `Q4_K_M` IMMA32 (`58.7 / 136.5 / 1,946 / 4,763 ms`), **`cos = 0.999996`**, **`BAT = 0.00000000`**; `14.06 GiB` VRAM |
| **`Nemotron-3.5-Decision-8B` (`LUNATIC_ND_W8A8=1`)** | **`30.2 ms`** | **`61.5 ms`** | **`709.7 ms`** | **`1,957 ms`** | `state_sees_no_questions`: **`48.3 / 161.6 / 531.2 ms`** | Opt-in folded-norm `W8A8` (`7.2 GiB` VRAM, **`2.74×`** over baseline, **`BAT = 0.00000000`**, `cos = 0.9974`) |

- **Proxy mode (`lunatic-local proxy`):** `pplx-decider-flash-v1.3` (`W8A8`, `~5.0 GiB`) and `Nemotron-3.5-Decision-8B` (`BF16 HMMA`, `~14.4 GiB`) run co-resident unpooled on a single 24 GiB RTX 3090 (`18,926 MiB` used, `5,220 MiB` free): `pplx-flash` `27.8 ms` 3Q warm / `45.9 ms` 2-request JSON-array `/v1/systemone` / `68.8 ms` warm 1280×720 JPEG, `nemotron-decision` `93.8 ms` 3Q warm.

### Upstream `llama.cpp` baseline

`llama.cpp/` is kept as an unmodified upstream checkout solely for benchmarking and parity
verification (`build-vulkan/bin/llama-{bench,server,perplexity}`). Note that on thermally
constrained laptops (e.g., 35 W PL1), sustained back-to-back runs will heat the package and
throttle clocks; let the device cool before collecting comparison benchmarks.

