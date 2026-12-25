# Running Inkling 2 Mini on 1×, 2× or 4× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run Thinking Machines' **Inkling 2 Mini** (26.1B total / 1.8B active looped MoE — **both** native HuggingFace safetensors `+ mtp.safetensors` **and** `.gguf`/`.qsc` `+ dspark-*.gguf`) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB GDDR6X)**, **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB GDDR6X)** or **4× NVIDIA GeForce RTX 3090 (`TP=4`, 96 GB GDDR6X)** — zero NVLink, zero NCCL, zero cuBLAS. See [Q6_K and Q8_0 on 2× / 4× RTX 3090](#q6_k-and-q8_0-on-2--4-rtx-3090-tp-2--tp-4) below for the larger 6/8-bit GGUFs that need `--tp 2` or `--tp 4` on 24 GiB cards:

- **1× RTX 3090 (`--tp 1 --ctx 32768`)**:
  - **Native HF + `mtp.safetensors`:** **229.4 tok/s** `tg128` lossless (`91.2 tok/s` plain `m=1`, **2,513.7 tok/s** `pp512`, **3,525.9 tok/s** `pp4096`, `18.26–19.15 GiB` VRAM — **2.04× faster** decode & **`1.58×` faster** `pp4096` than `llama.cpp` CUDA `sm_86`).
  - **GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf`:** **249–262 tok/s** `tg128` decode (total `229–232 tok/s`; accept-rate dependent, `63–68%`, `4.9–5.3 tok/round`), **`101.4 tok/s`** plain `m=1`, **`43–45 ms`** prefill (39 tokens, was `166 ms`), **10.7–13.3 s** load, `16.75–17.65 GiB` VRAM, `5/5` bit-exact greedy parity (`pp512` 2,558 / `pp4096` 3,570 tok/s unchanged).
  - **128K Long-Context (`--ctx 135168`):** **PASS** exact `131,072`-token NIAH (`2,054.1 tok/s` avg prefill, **121.6 tok/s** `tg128` at `128K`, `21.09 GiB` VRAM).
  - **16-Concurrent Server (`--slots 16 --ctx 4096`):** **522.6 tok/s** aggregate HTTP completion throughput (`20.75 GiB` VRAM).
- **4× RTX 3090 PCIe-Only (`--tp 4`, zero NVLink / zero NCCL) — measured on `UD-IQ4_XS.gguf` + `dspark-Q8_0.gguf` (`ctx 32768`, `tg128`, 39-token prompt):**
  - **Plain `m=1`:** **138.48 tok/s** decode (`7.22 ms/tok`, `133.8 tok/s` total), **`32.2 ms`** prefill (39 tokens, was `133 ms`), load **`14.0 s`** (was `76 s`), `5.88 GiB / card`.
  - **DSpark `bs=8`:** **391.80 tok/s** decode (`2.55 ms/tok`, **`358.4 tok/s`** total; accept `101/150 = 67.3%`, mean `4.88 tok/round`), verify `325.7 ms`, load **`21.2 s`**, `6.80 GiB / card`; **`5/5` exact greedy parity** vs plain (`--verify-parity`) and TP=2 vs TP=4 greedy tokens matched `12/12` on the default prompt fixture.
  - Prefill `pp4096` (plain): **3,994 tok/s**. TP=4 now uses the packed NVFP4 expert MMA path via a 64-block uneven intermediate split (`1152 -> 320/320/256/256` instead of `288`), cutting load **76 s -> 14 s** and raising DSpark decode from `223` to `392 tok/s`. Use `--tp 4` for the largest GGUFs (`Q8_0`) or `256K+` context where `TP=2` runs out of 24 GiB/card headroom.
- **2× RTX 3090 PCIe-Only (`--tp 2 --ctx 32768`, zero NVLink / zero NCCL)**:
  - **Native HF + `mtp.safetensors`:** **291.4 tok/s** `tg128` lossless (**219.0 tok/s** `tg512`, **2,950.7 tok/s** `pp512`, **4,113.6 tok/s** `pp4096`, `109.9 tok/s` plain `m=1`, **`10.05–10.93 GiB / card` VRAM** — **10.4× faster** decode & **7.9× faster** `pp4096` than `llama.cpp` `2× RTX 3090` `-sm layer`, where `-sm row` fails to load).
  - **GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf`:** **330–348 tok/s** `tg128` decode (total `297–320 tok/s`; accept-rate dependent, `64–71%`), **`125.4 tok/s`** plain `m=1`, **`32 ms`** prefill (39 tokens, was `140 ms`), **`11.4 s`** plain / **`15.4 s`** DSpark load, **`9.30–10.22 GiB / card` VRAM**, `5/5` bit-exact greedy parity (`pp512` 2,997 / `pp4096` 4,119 tok/s unchanged).
  - **512K Long-Context (`--tp 2 --ctx 524288`):** **PASS** exact `520,000`-token NIAH (`1,314.9 tok/s` avg prefill, **57.2 tok/s** `tg128` at `507K` context, **`15.52 GiB / card` VRAM** — impossible on a single 24 GB card).
  - **64-Concurrent Server (`--tp 2 --slots 64 --ctx 4096`):** **667.1 tok/s** @ `temp=1.0, top_p=0.95` (**633.2 tok/s** greedy, **`15.14 GiB / card` / `15,505 MiB` VRAM**).

---

## Prerequisites

- **GPU:** 1×, 2× or 4× NVIDIA GeForce RTX 3090 (24 GB GDDR6X each, compute capability `8.6` / `sm_86`; PCIe Gen4/Gen3 — **no NVLink bridge or P2P BAR support required**)
- **OS:** Linux `x86_64` (`glibc >= 2.35`, e.g. Ubuntu 22.04 or 24.04)
- **NVIDIA Driver:** Host NVIDIA driver exposing `libcuda.so.1` (loaded dynamically via `dlopen` — **no `libcublas.so`, `libnccl.so`, or CUDA toolkit required** at runtime)

---

## 1. Download `Inkling-2-Mini` (Choose HF Safetensors or GGUF)

### Option A: Native `thinkingmachines/Inkling-2-Mini` Checkpoint (~20 GB, Fastest)

```bash
pip install -U "huggingface_hub[cli,hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 hf download thinkingmachines/Inkling-2-Mini \
  config.json hf_quant_config.json tokenizer.json \
  model-00001-of-00001.safetensors mtp.safetensors \
  --local-dir ./models/Inkling-2-Mini
```

### Option B: Unsloth `UD-IQ4_XS` GGUF + DSpark Drafter (~15.5 GB)

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models
```
*(On first launch with a `.gguf` file, `lunatic-local` automatically builds the aligned `.qsc` sidecar cache next to the `.gguf`.)*

### Option C: `Q6_K` (23.0 GiB) or `Q8_0` (25.9 GiB) GGUF for 2× / 4× RTX 3090

These larger GGUFs carry 22.3 / 25.0 GiB of GPU weights, so they do **not** fit a single 24 GiB RTX 3090 at `TP=1` — run them with `--tp 2` (48 GB) or `--tp 4` (96 GB):

```bash
# Q6_K (23.00 GiB) — fits 2× RTX 3090
HF_HUB_ENABLE_HF_TRANSFER=1 hf download bartowski/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-Q6_K.gguf dspark-Inkling-2-Mini-Q8_0.gguf --local-dir ./models

# Q8_0 (25.91 GiB) — fits 2× RTX 3090 (up to 256K ctx) or 4× RTX 3090 (512K ctx)
HF_HUB_ENABLE_HF_TRANSFER=1 hf download ggml-org/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-Q8_0.gguf --local-dir ./models
# DSpark drafter (shared by both): unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf (481 MiB)
```

---

## 2. Start the Local HTTP Server (`TP=1` or `TP=2` PCIe)

`lunatic-local serve` exposes OpenAI `/v1/chat/completions`, `/v1/decisions`, TypeSafe Jev `/v1/systemone`, and Anthropic `/v1/messages` on `127.0.0.1:<port>`.

> **Multi-GPU PCIe Topology Selection (`--tp 2`):** When `--devices` is omitted, `lunatic-local --tp 2` automatically inspects PCIe bus IDs to select a co-quadrant GPU pair sharing the same CPU root complex (`PHB` / `NODE`) and auto-benchmarks direct P2P BAR writes (`PeerBarPush`) vs zero-copy portable pinned DRAM (`HostMappedPush`), working out of the box even on AMD EPYC / consumer boards where PCIe P2P BAR access is disabled. Pass `--devices 0,1` (or `2,3`, etc.) to pin explicit GPU ordinals.

### Single RTX 3090 (`--tp 1`, `32K` Context — `229.4` tok/s HF / `218.9` tok/s GGUF, `3,526–3,570` tok/s `pp4096`)

```bash
# Native HF safetensors + mtp.safetensors (19.15 GiB VRAM)
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 32768

# Single-user near-lossless overdrive
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 32768 --spec-margin 0.7

# GGUF + DSpark drafter (17.64 GiB VRAM)
./lunatic-local serve ./models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 32768

# 128K long-context on 1x RTX 3090 (21.09 GiB VRAM, 121.6 tok/s decode @ 128K)
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 135168
```

### Dual RTX 3090 PCIe Tensor Parallelism (`--tp 2`, `32K`–`512K` Context & 64-Slot Batching)

```bash
# Native HF safetensors + mtp.safetensors across 2x RTX 3090 (291.4 tok/s tg128, 4,114 tok/s pp4096, only 10.93 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --port 8080 --ctx 32768

# GGUF + DSpark across 2x RTX 3090 (291.1 tok/s tg128, 4,119 tok/s pp4096, only 10.19 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 2 --port 8080 --ctx 32768

# 512K long-context across 2x RTX 3090 (15.52 GiB / card VRAM, 57.2 tok/s decode @ 507K!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --port 8080 --ctx 524288

# 64-concurrent continuous batching across 2x RTX 3090 (667.1 tok/s @ temp=1.0, 15.14 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --host 0.0.0.0 --port 8080
```

### Q6_K and Q8_0 on 2× / 4× RTX 3090 (`--tp 2` / `--tp 4`)

`lunatic-local` supports all 24 canonical GGUF formats for Inkling-2-Mini on CUDA; `Q6_K` and `Q8_0` are simply too large for one 24 GiB card. `probe` and `catalog` now carry the real GGUF sizes and select `TP=2` / `TP=4` automatically on multi-3090 hosts:

```bash
./lunatic-local probe --ctx 32768          # on RTX 3090: Q6_K/Q8_0 shown at TP=2, IQ4_XS/Q4_K_M at TP=1
./lunatic-local info ./models/Inkling-2-Mini-Q6_K.gguf --ctx 32768 --tp 2
./lunatic-local info ./models/Inkling-2-Mini-Q8_0.gguf --ctx 32768 --tp 2
```

| Quant (GGUF file → GPU weights) | `--tp 2` per card (`ctx 32K` / `128K`) | `--tp 4` per card (`ctx 32K` / `512K`) |
|---|---|---|
| **Q6_K** (23.0 GiB → ~22.3 GiB) | **~12.2 / ~14.2 GiB** ✅ | ~5.7 / ~9.3 GiB |
| **Q8_0** (25.9 GiB → ~25.0 GiB) | **~13.5 / ~15.5 GiB** ✅ (256K: ~18.1 GiB) | ~7.0 / **~11.9 GiB** ✅ |

*(Expected `info` footprints: sharded weights + `kv_fp8` + driver/state overhead; add ~0.5 GiB for DSpark and ~1–1.5 GiB runtime workspace. `Q8_0` at 512K context overflows 2 cards — use `--tp 4`.)*

```bash
# Q6_K on 2x RTX 3090 (dense-6-bit; fits 32K–128K contexts comfortably)
./lunatic-local serve ./models/Inkling-2-Mini-Q6_K.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf --tp 2 --devices 0,1 --port 8080 --ctx 32768

# Q8_0 on 2x RTX 3090 (near-lossless 8-bit, up to ~256K context)
./lunatic-local serve ./models/Inkling-2-Mini-Q8_0.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf --tp 2 --devices 0,1 --port 8080 --ctx 131072

# Q8_0 on 4x RTX 3090 at 512K context
./lunatic-local serve ./models/Inkling-2-Mini-Q8_0.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf --tp 4 --devices 0,1,2,3 --port 8080 --ctx 524288
# Or at 32K with lots of headroom / 4-GPU decode:
./lunatic-local serve ./models/Inkling-2-Mini-Q8_0.gguf --tp 4 --devices 0,1,2,3 --port 8080 --ctx 32768
```

- **Why `--tp 2`/`--tp 4`:** `Q6_K` (22.3 GiB GPU weights) and `Q8_0` (25.0 GiB) exceed a 24 GiB RTX 3090 (`23.6 GiB` heap) at `TP=1`; the GGUF `.qsc` expert path shards the routed-expert intermediate dimension across ranks (the w2 K-shard is block-sliced for `Q8_0` and losslessly repacked for `Q6_K`/`Q4_K` etc.), so no extra conversion step is needed — just launch with `--tp N`.
- **TP=4 is supported for both Inkling GGUF and native HF safetensors** (`--tp 1|2|4`; remember `--devices 0,1,2,3` to pin ordinals). The CUDA NVFP4/MXFP8 expert kernels use K=64 MMA tiles: `intermediate_size = 1152` divides by 2 (`576`, multiple of 64) but not uniformly by 4 (`288` is not a multiple of 64), so `lunatic-local` distributes whole 64-element blocks across ranks at `TP=4` (`320 / 320 / 256 / 256` for `1152`), keeping every shard MMA-aligned and on the packed NVFP4 fast path for both HF and GGUF (`unsloth` `UD-IQ4_XS.gguf` also stores its experts as `NVFP4` type 40). Formats whose intermediate dimension cannot be split into 64-element blocks still fail cleanly with a clear message.
- **Validation:** all 23 canonical GGUF quant formats (including `Q6_K` and `Q8_0`) pass the toy-model parity test at `TP=1`, `TP=2` and `TP=4` (`cos ≥ 0.9995` vs `TP=1`, same argmax; `crates/cuda/tests/all_models_23_quants.rs`); HF toy checkpoints (NVFP4 + MXFP8 experts) also pass TP=4 uneven-split parity (`crates/cuda/tests/tp2_inkling_parity.rs`), and real `UD-IQ4_XS` runs on 4× RTX 3090 with `5/5` exact greedy DSpark parity and TP=2 vs TP=4 greedy tokens matched `12/12` on the default prompt fixture (cross-TP near-ties can flip). The 23–26 GiB `Q6_K`/`Q8_0` GGUFs were not benchmarked on this host (disk space); the VRAM table is the `info` estimate scaled from the measured `IQ4_XS` footprint.
- **Inkling CUDA optimizations (all TPs):** `TP=4` NVFP4-expert GGUFs run the packed expert path via the uneven 64-block split; prompt-end prefix-cache anchor snapshots save only the live SWA windows (`sliding_window_size + 1` tokens per ring) instead of the full 400+ MiB `local_state_bytes` arena (`anchor_bytes` 422 MB -> 50–82 MiB, **12 anchors** fit); prefills `m <= 64` use the Ampere IMMA / SM120 QMMA `*_m8` MoE kernels (`INK_NO_M8_MOE_PREFILL=1` opts out), the fused controller kernels (`ink2_ctrl_down_rows8_fp8` / `up_rows8_fp8`), and split-K `ink2_w8a16_hmma_bf16_128x128` dense GEMMs with inactive M/N tile skips. `39`-token prefill: `166 -> 43 ms` TP=1, `140 -> 32 ms` TP=2, `133 -> 32 ms` TP=4.