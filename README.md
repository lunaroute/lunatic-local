# lunatic-local — Custom Rust + Vulkan Local Inference Engine

**lunatic-local** (`crates/*`) is a custom Rust + Vulkan local LLM inference engine and
OpenAI/Anthropic-compatible HTTP server, benchmarked against upstream `llama.cpp` Vulkan
baselines.

## Quick start

```bash
# Build release binary
cargo build --release --bin lunatic-local

# Build sidecar relayout cache (faithful weight relayout, run once per GGUF)
./target/release/lunatic-local sidecar build models/<model>.gguf

# Serve (/v1/chat/completions + /v1/messages with SSE streaming)
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --port 8080 --ctx 2048
```

## Test machine / stack

| | |
|---|---|
| CPU | Core Ultra X7 358H (16 cores, no SMT) |
| GPU | Arc B390 iGPU (Panther Lake, Xe3) — `uma: 1`, `fp16`/`bf16`, `KHR_coopmat` |
| RAM | 30 GiB shared with GPU (iGPU, no dedicated VRAM) |
| GPU addressable | **~15.4 GB** (`ttm.pages_limit` = 4047454 pages) |
| OS | Omarchy 4.5.0, kernel 7.2.15, Mesa 26.2.5 |
| Upstream baseline | `llama.cpp` Vulkan backend (`b94959a` / `779b413`) |

## Workspace layout

```
crates/                 lunatic-local Rust workspace (gguf, quant, sidecar, vk, kernels, model, tokenizer, serve, cli)
llama.cpp/              clean upstream baseline source (master)
build-vulkan/           built llama.cpp baseline binaries
models/                 GGUF weights + faithful .qsc sidecar caches
run.sh                  launch llama.cpp reference server
bench.sh                reproduce llama.cpp baseline matrix
```

Rebuild `llama.cpp` baseline:

```bash
cmake -S llama.cpp -B build-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON -DLLAMA_CURL=OFF \
  -DVulkan_INCLUDE_DIR=$PWD/deps-vulkan-headers/include \
  -DSPIRV-Headers_DIR=$PWD/deps-spirv/share/cmake/SPIRV-Headers
cmake --build build-vulkan --target llama-bench llama-cli llama-server -j 16
```

## Benchmark results

All runs: Vulkan backend, `-ngl 99`, `-fa 1`, `-t 8`, page cache warmed.

| Configuration | pp512 (t/s) | tg128 (t/s) |
|---|---:|---:|
| CPU only (`-ngl 0 -t 16`) | 201.0 | 4.01 |
| Vulkan, no MTP | **283.7** | **5.88** |
| Vulkan + MTP speculative, 256-token gen | — | **9.56** |
| Vulkan + MTP speculative, 512-token gen | — | 8.33 |

- **Vulkan over CPU:** 1.4× prompt, 1.5× generation.
- **MTP speculative decoding:** 1.45–1.6× generation (draft acceptance 0.62–0.66,
  mean accepted run 2.85–2.97 tokens). This is the single biggest win.

### Prompt processing vs ubatch

| `-ub` | pp512 (t/s) |
|---|---:|
| 256 | 240.4 |
| 512 | 277.8 |
| 1024 | 279.8 |
| 2048 | 282.5 |

`pp4096` = 263.1 t/s, so prompt throughput is essentially flat ~260–283 t/s.

### MTP draft depth (`--spec-draft-n-max`)

| n-max | tg (t/s), 256-token gen |
|---|---:|
| 2 | 9.11 |
| **3 (default)** | **9.56** |
| 4 | 8.63 |
| 6 | 7.21 |

### Things that did NOT help

| Change | Result |
|---|---|
| `-t 4 / 8 / 16` | 5.80 / 5.48 / 5.80 tg — threads are irrelevant, it's GPU-bound |
| `-lm none` | 267 pp / 5.78 tg (worse) |
| `-lm mlock` | 283 pp / 4.72 tg (worse tg) |
| `--no-host 1` | 177 pp / 3.81 tg (much worse) |
| `-fa 0` | 172 pp / 5.15 tg (worse) |
| `--spec-draft-n-min 2` | 9.29 tg (≈ default) |

## Why ~5.9 t/s is near the ceiling

Each generated token streams the whole 13.36 GiB of weights:

    13.36 GiB × 5.88 /s ≈ 82 GB/s effective

A multithreaded streaming-read test on this machine tops out at **105 GB/s**
(16 threads). So plain decode is already at ~78 % of achievable memory
bandwidth — there is no big win left in the non-speculative path. The gain has
to come from emitting more tokens per weight pass, which is exactly what MTP
does.

## Recommended configuration

```bash
./run.sh                 # ctx 8192, port 8080, MTP enabled
CTX=32768 ./run.sh       # max usable context
```

Equivalent to:

```bash
./build-vulkan/bin/llama-server \
  -m models/Qwen3.8-27B-UD-IQ4_XS.gguf \
  -ngl 99 -fa 1 -t 8 -ub 1024 -c 8192 \
  --spec-type draft-mtp --spec-draft-n-max 3
```

## Gotchas found along the way

1. **Page cache is load-bearing.** The GGUF is mmap'd and read by the iGPU. If
   its 14.3 GB get evicted, `pp512` falls from 284 to 185 t/s. With only 30 GiB
   of RAM this happens after a few large-context runs. `bench.sh` warms the file
   (`cat model > /dev/null`) before measuring. Close memory-hungry apps too.
2. **Max full-offload context is 32768.** The model is 14.3 GB against a ~15.4 GB
   GTT limit, leaving little for KV + compute buffers. `-c 49152` and `-c 65536`
   fail with `failed to fit params to free device memory`. For longer context,
   either drop `-ngl` below 99 (partial offload) or use a smaller quant.
3. **Flash Attention gets silently disabled on this model** when the context is
   large enough: `resolve_fused_ops: Flash Attention over K/V rows not supported,
   set to disabled`. It is a hybrid SSM/attention model and some K/V work is
   pinned to CPU. Impact is small for this model (FA off: 5.15 vs 5.88 tg).
4. **The MTP tensors (`blk.64.nextn.*`) are "unused"** warnings unless
   `--spec-type draft-mtp` is set. Harmless, but it means the head is dead weight
   until you enable MTP.
5. `-fa` and `-no-cnv` flag names changed in this build — use `-fa 1` / `-fa 0`.

## Raw llama-bench reference

```
qwen35 27B IQ4_XS - 4.25 bpw | 13.36 GiB | 27.32 B | Vulkan | 99 | fa 1
  pp512   283.67 ± 0.45 t/s
  tg128     5.88 ± 0.02 t/s
```

## Inkling 2 Mini (`UD-IQ4_XS`) — upstream `llama.cpp` baseline

Model: `unsloth/Inkling-2-Mini-GGUF` (`Inkling-2-Mini-UD-IQ4_XS.gguf`, 15.73 GB, 26.07 B total,
`inkling2_loop`: 24 physical layers with layers 6–17 looped 3× → 48 logical layer visits/token,
128 experts / 8 active, 40 NVFP4 expert tensors with per-expert F32 `.scale`, hybrid SWA-1024 +
full attention with relative-position bias & sink logits, causal short conv, depth-attention
residuals, loop controllers, SiTU activation).

- **Active bytes / token:** **3.766 GB** (46.1% MoE, 36.2% attn, 10.1% lm_head, 6.0% loop ctrl, 1.6% other)
  → **27.1 tok/s theoretical decode ceiling** at Arc B390's measured 102 GB/s ceiling (36.9 ms/tok).
- **Upstream `llama.cpp`:** `779b413` (2026-11-30, includes PR #29791 fixing the 90-split NVFP4
  scaled-matmul CPU fallback that previously capped Vulkan at 8.80 tok/s / 35.85 pp512).
- **Placement @ ctx 2048:** 14,524 MiB weights on `Vulkan0` + 469 MiB `token_embd` on `Vulkan_Host`
  + 304 MiB KV + 3.7 MiB conv state + 788 MiB compute ≈ 16.1 GiB total; `10,468` nodes/tok, `2` splits.
- **Thermal caveat:** package heats from `43.8 °C → 73.8 °C` over 5 bench runs (throttles to ~10.8 tok/s
  if run hot immediately after a build). Numbers below measured after cooldown (`43.8 °C`), page cache warmed.

| Backend / config | pp512 (t/s) | tg128 (t/s) | ms / tok (tg) |
|---|---:|---:|---:|
| **`lunatic-local` + DSpark `n_draft=3` (batched `M=4` verify + MoE dedup)** | **52.54** (`M=4`) | **36.82** (**+89.5%** vs `llama.cpp` DSpark, **+126%** vs plain!) | **27.16 ms** |
| **`lunatic-local` + DSpark `n_draft=2` (batched `M=3` verify)** | 44.5 (`M=3`) | **34.14** (`86.2%` accept, 2.72 tok/round) | **29.29 ms** |
| **`lunatic-local` plain (custom Rust + Vulkan, `crates/*`)** | **52.54** (`M=4`) | **23.34** (+43.5% vs `llama.cpp` plain) | **42.85 ms** |
| `llama.cpp` `779b413` Vulkan + DSpark (`-np 1`, `n_max=3`, 70.5% accept) | 34.2 (short chat) | 19.43 (3.10 tok/round) | 51.47 ms |
| `llama.cpp` `779b413` Vulkan (`-ngl 99 -fa 1 -t 8`) | **259.50 ± 19.94** | 16.27 ± 0.07 | 61.50 ms |
| `llama.cpp` `779b413` Vulkan (`-ngl 99 -fa 0 -t 8`) | 246.16 ± 0.44 | 16.19 ± 0.01 | 61.80 ms |
| `llama.cpp` `918fe46` Vulkan before #29791 (90 splits) | 35.85 ± 0.46 | 8.80 ± 0.08 | 113.6 ms |
| `llama.cpp` CPU (`-ngl 0 -t 16`) | 46.72 | 7.57 | 132.1 ms |
| **Arc B390 single-token bandwidth ceiling (102 GB/s)** | ~400+ | **27.1** | **36.9 ms** |

**`lunatic-local` Inkling 2 Mini implementation highlights:**
- **DSpark speculative decoding (`models/dspark-Inkling-2-Mini-Q8_0.gguf`, 36.82 tok/s):** 3-layer Q8_0 block-diffusion drafter + per-layer `ctx_mix` KV injection tapping Inkling logical visits `[5, 23, 41, 48]` + fused BF16 Markov RNN head (`markov_w2` + bias + base logits + 256-WG argmax in one streaming pass, `markov_w1` pinned in host RAM, borrowing target `token_embd` and `output.weight`). Fits in **14.82 GiB GPU** (`< 15.4 GiB` GTT limit); `10.7 ms/round` draft + `0.48 ms/round` inject + `82.3 ms/round` batched `M=4` verify with static-grid `OP_ROUTER_DEDUP` MoE expert deduplication and 36 µs per-slot `conv_state` rollback (`80.2%` accept / `3.41` tok/round on Python binary-search chat prompt).
- **1,316 dispatches/token** (down from 1,692; vs `llama.cpp`'s 10,468 nodes), **14.43 GiB GPU footprint** plain (+ 469 MiB pinned host `token_embd`), **0.01 ms/tok CPU overhead** (pre-recorded static `VkCommandBuffer` + GPU frame buffer + `Gpu::pipe_cache` pipeline dedup/skip). Paired warm `tg128` A-B-A-B: `45.52 ms/tok (21.97 tok/s)` vs prior 1,692-dispatch build `46.44 ms/tok (21.53 tok/s)`; cool `40.8 °C`: **42.85 ms/tok (23.34 tok/s, 86% of the 27.1 tok/s DRAM ceiling)**.
- **`dp4a` everywhere (98% of 102 GB/s ceiling across all 3.53 GB/tok quantized weights)**: `gemv_q8` (100 GB/s, spec-const `M`), `gemv_nvfp4_id` (96–97 GB/s, scalar-register `M<=4` deduplicated expert GEMM, paired E2M1 LDS unpack + inline `ue4m3` + folded `.scale` + folded routing weight), `gemv_kq` (`lm_head` 100 GB/s, contiguous `M`), `gemv_id_misc` (5 non-NVFP4 expert formats).
- **Fused Inkling-2 ops (spec-constant specialized per op in `ink_ops` / `ink_attn` / `dspark_ops`)**: scalar-register `DEPTH_MIX` fused with `DEPTH_MIX_NORM_Q` and `OP_LOOP_PRE` (zero Mesa scratch spills), `ink_kv_prep` (16-WG K/V conv + K clip + V norm + f16 KV append + `M`-step rollback snapshots in 1 dispatch), `ink_attn` (`uvec2` contiguous f16 KV + on-the-fly relative-position bias + zero-sink online softmax + fused `sigmoid(gate)*out` Q8 epilogue), 32-lane butterfly top-8 router + static-grid `OP_ROUTER_DEDUP`, fused SiTU+Q8 quant, 2-stage 64-WG argmax.
- **Accuracy:** 24/24 exact greedy parity on short fixtures, 5/5 (1,603/1,603 chars) lossless DSpark vs plain parity, 4/5 bit-identical long-horizon chat matches vs upstream `llama.cpp`, and PPL `3.5164` vs `llama.cpp` `3.4534 ± 0.2285` across `pos = 0..1400` (verified past `pos = 1024` SWA ring wrap + `tau(pos)`).
- **Serve:** `./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --port 8080 --ctx 2048` (auto-detects model architecture, serves `/v1/chat/completions` + `/v1/messages` with SSE streaming).

## Engine architecture (`crates/`)

`lunatic-local` is a from-scratch Rust + Vulkan inference engine built to saturate
device memory bandwidth on decode (`100–103.5 GB/s`, 97–100% of the measured streaming
ceiling) with faithful sidecar weight relayout, dp4a quantized GEMVs, fused transformer
kernels, pre-recorded command buffers, and native speculative decoding (MTP and DSpark).
