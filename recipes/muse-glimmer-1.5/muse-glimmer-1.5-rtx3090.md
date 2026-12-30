# Muse Glimmer 1.5 30B Q4_K on RTX 3090 CUDA

Use one, two or four RTX 3090s on Linux. NVLink and peer access are not required. Use the **INT4-Q4_K** target and matching DFlash-2 drafter from [Meta's GGUF export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not a mixed K-quant or [Blackwell NVFP4](muse-glimmer-1.5-rtxpro6000.md) checkpoint. The first load builds two sibling `.qsc` caches. Allow about 18 GiB of extra disk space and keep the caches between runs.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer
b=target/release
dir=models/glimmer
model=$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
draft=$dir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
tp=1                        # or 2 or 4
"$b/lunatic-local" probe --ctx 8192
"$b/lunatic-local" info "$model" --ctx 8192 --tp "$tp" --draft "$draft"
"$b/perf_glimmer" --model "$model" --ctx 8192 --chunk 512 --tp "$tp" \
  --no-draft --gpu-parity --bench-verify --pp 512 --iters 5 --n-gen 0
"$b/lunatic-local" serve "$model" --ctx 8192 --chunk 512 --tp "$tp" \
  --draft "$draft" --host 127.0.0.1 --port 8080
```

The engine uses one text slot with FP16 KV. `--devices 0,1` pins a TP=2 pair; otherwise the picker prefers P2P, then wider PCIe links for host staging. Check actual free VRAM on **every** device: the draft and its shortlist live on rank zero. At `--ctx 8192`, measured VRAM in GiB was **17.88** at TP=1, **11.74 / 7.37** at TP=2 and **8.51 / 4.14 / 3.83 / 3.83** at TP=4. `info` is an estimate, not a per-rank peak measurement.

After `GET /v1/models` returns HTTP 200, try:

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"default","temperature":0,"reasoning_effort":"none","max_tokens":512,"messages":[{"role":"user","content":"Write a Python binary search tree with type hints and tests."}]}'
```

Both temperature zero and positive temperatures (`T > 0`, depth-seeded lossless GPU sampling via `ink2_sample_rows_f32` at `TP=1` and pinned-DMA GPU-0 sampling at `TP=2/4`) use DFlash-2 Tree-16 verification with up to 15 proposals plus the anchor. Use `--no-draft` for ordinary decode or `LUNATIC_GLIMMER_TREE=0` for linear verification; optional edge calibration overrides `LUNATIC_GLIMMER_TREE_{BETA0,BETA_DEEP,GAMMA,TEMP}` are supported (the default `beta=1.0`, `inv_temp=0.55/0.575` beats `beta=0.5, tau=1.5` on prose/JSON/math on Q4_K). Measured at `T = 0.7, top_k = 40, top_p = 0.9, seed = 42` (`256` output tokens, `ctx 4096`): `1×` RTX 3090 `TP=1` jumps from `50.7 tok/s` (`--no-draft`) to **`144.0 / 173.9 / 260.4 / 365.8 tok/s`** (prose / code / JSON / math, `2.8×–7.2×`); `2×` RTX 3090 `TP=2` jumps from `58.6 tok/s` to **`267.4 / 200.2 / 284.7 / 419.2 tok/s`** (`3.4×–7.2×`, `+14%–29%` over chain); `4×` RTX 3090 `TP=4` reaches **`144.9 / 163.4 / 271.8 / 371.1 tok/s`**. The general `GlimmerCuda` engine (used for NVFP4, vision, and `--slots > 1`) also runs Tree-16 with both `FP16` and `Q8_0` global KV compaction on `sm_86` (`NVFP4` `1×` RTX 3090 `Q8_0` global KV: `+21%–33%` greedy, `+18%–24%` sampled `T = 0.6` over chain). See the [benchmark commands, prompt sensitivity and output comparisons](../../docs/BENCHMARKS.md#glimmer-cuda) before comparing throughput.

## `Q8_0` on 2× / 4× RTX 3090 (`TP = 2` / `TP = 4`)

`Muse-Glimmer-1.5-30B-Q8_0.gguf` (`28,241 MB`, `27.6 GiB` of weights) does not fit a single 24 GiB card, so it runs at **`--tp 2` or `--tp 4`** only (`--tp 1` is an out-of-memory load). Canonical `Q8_0` weights are not `Q4_K`, so they never enter the Glimmer-specific tiled `Q4_K` kernels: every projection goes through the generic canonical path (`qsc_gemv_q8_m1_cs` at `M = 1`, `qsc_gemm_imma32_q8_64x128` / `_128x128` prefill, `qsc_gemm_imma32_q8_m{8,16}_tc` verify). FP16 KV is mandatory at `TP > 1` (unset `LUNATIC_GLIMMER_KV_Q8`), `--slots` is `1`, and multimodal vision requires `--tp 1`.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer
b=target/release
dir=models/glimmer
model=$dir/Muse-Glimmer-1.5-30B-Q8_0.gguf
draft=$dir/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf    # pair the Q8_0 drafter on sm_86
tp=2                        # or 4
"$b/lunatic-local" info "$model" --ctx 8192 --tp "$tp"
"$b/perf_glimmer" --model "$model" --ctx 8192 --chunk 512 --tp "$tp" --devices 0,1 \
  --no-draft --gpu-parity --bench-verify --pp 512 --iters 5 --n-gen 0
"$b/perf_glimmer" --model "$model" --ctx 8192 --chunk 512 --tp "$tp" --devices 0,1 \
  --draft "$draft" --n-gen 512
```

Measured on `2×` / `4×` RTX 3090 (AMD EPYC 7262 host, driver `620.70.10`, CUDA `13.5`, `FP16` KV, `ctx 8192`, `chunk 512`):

| Config | `verify_block16` (M=16, `16/16` argmax) | Decode `M=1` | `PP512` | DFlash-2 `n-gen=512` (511-token BST prompt) | VRAM / rank |
|---|---:|---:|---:|---:|---:|
| `TP=2` | **28.33 ms** (`564.7 tok/s @16`) | 19.44 ms (`51.45 tok/s`) | **205.9 ms** (`2,487 tok/s`) | **255.9 tok/s** (`9.14 tok/step`) | `13.74 GiB` (+`4.81` draft/shortlist on rank 0) |
| `TP=4` | **24.15 ms** (`662.5 tok/s @16`) | 12.18 ms (`82.11 tok/s`) | **295.2 ms** (`1,734 tok/s`) | **308.8 tok/s** (`9.85 tok/step`) | `7.81 / 7.20 / 7.20 / 7.20 GiB` |

- **Q8 `BK=256` tiles + narrow Split-K (`glimmer_q4k` planner, `QscLinear::verify_splitk_kernel`):** the split-free launch under-occupies an 82-SM card (`attn_q` 32 CTAs at `TP=2`, 16 at `TP=4`, 2 for sharded `attn_k`/`attn_v`). The `Q8`-only `BK=256` coalesced `IMMA32` tile handles the full superblock, and the planner adds deterministic `mode >> 16` FP32 Split-K planes for attention Q/K/V (rows `≤ 4096`) when the grid is small; the wide `attn_output` / FFN projections stay split-free so `verify_block16` matches sequential decode (`16/16` on both TP sizes). Kernel-level `M = 16`: `attn_q` TP=2 `0.061 -> 0.026 ms`, TP=4 `0.057 -> 0.017 ms`, `attn_k` `0.031 -> 0.008 ms`; `6656` / `9984`-row matrices go `0.086 -> 0.079` and `0.113 -> 0.098 ms` split-free. End-to-end over the first Q8 bring-up on the same 511-token prompt: `verify_block16` `34.75 -> 28.33 ms` (TP=2) and `27.31 -> 24.15 ms` (TP=4), DFlash-2 `217.7 -> 255.9 tok/s` (TP=2) and `236.9 -> 308.8 tok/s` (TP=4). A/B switches: `LUNATIC_GLIMMER_VERIFY_SPLIT=0`, `LUNATIC_GLIMMER_PREFILL_SPLIT=0`, `LUNATIC_GLIMMER_M1_SPLIT=0`.
- **DFlash-2 drafters on `sm_86`.** The tiled engines load the drafter through `DFlashCuda`, which applies each weight's per-tensor NVFP4 `.scale` (named after the stem: `blk.0.attn_q.scale`, `fc.scale`). Before that lookup was fixed the NVFP4 drafter loaded unscaled and proposed token 0 for every slot (`1.03 tok/step`); it now accepts like the others. On the `Q4_K` target at `TP=2` (511-token BST prompt): `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` **`9.66 tok/step` / `491 tok/s`**, `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` **`9.12 tok/step` / `400 tok/s`**, `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` **`8.96 tok/step` / `331 tok/s`**. `discover_glimmer_dflash` only auto-discovers a sibling drafter containing a `Q4_K` tensor, so the `Q8_0` and `NVFP4` drafters must be passed with `--draft`.
- At `TP=2` the `Q8_0` trunk is 13.74 GiB/rank (`info` estimates 14.88 GiB with KV and scratch), so `--ctx` up to `128K` (FP16 global KV grows 13 KiB/token) fits; more context needs `--tp 4` or another target.

## Multimodal vision on one RTX 3090 (`muse_glimmer_vision`, 50L ViT)

The 50-layer ViT (`E = 1536, 16H × 96D`, `32×32` sparse window + full attention, `8960` MLP, 2-layer `gelu_erf` adapter, `6656`-dim projection) runs on `sm_86` from a sibling GGUF projector — download `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.06 GB`, `Q8_0`) or `mmproj-...-Q4_K_M.gguf` next to the target. `serve` auto-discovers it (`mmproj*.gguf`, or pass `--mmproj <path>`; `--no-mmproj` disables vision) and registers it **lazily**: no VRAM until the first image request.

```bash
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf --local-dir models/glimmer
LUNATIC_CUDA_DEVICE=0 LUNATIC_PROFILE_VISION=1 target/release/lunatic-local serve \
  models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 4096 --no-draft \
  --host 127.0.0.1 --port 8080
```

**Vision works at `--tp 1`, `--tp 2`, and `--tp 4`** and keeps the faster tiled `GlimmerQ4kCuda` / `TpNGlimmer` engine (and `DFlash-2` tree speculative decoding) active whenever a projector is registered. The lazy 50-layer W8A8 ViT materializes on Rank 0 on the first image request (`0 MiB` idle, `1.97 GiB` materialized), caches up to 8 recent encoded images (`128 MiB` cap, `LUNATIC_NO_VISION_CACHE=1` disables), broadcasts `EncodedImage` rows zero-copy via `Arc` during `PrefillChunkMm`, and reuses live SWA-safe KV + `DFlash-2` prefixes across both text and multimodal turns (`mm_hist` FNV-1a digest guard).

Measured on PCIe x16 RTX 3090s (`--devices 3`, `3,4`, `3,4,5,6`) with `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (W8A8 default) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`--ctx 4096`, 448×448 PNG):

| Config | Cold / Warm-Prefix TTFT | 256-tok Greedy E2E | Multi-Turn T2 (`592/613` cached) | 3-Q `/v1/decisions` (`cached=632`) | VRAM (after lazy ViT) |
|---|---:|---:|---:|---:|---|
| **1× RTX 3090 (`--tp 1`, GPU 3)** | `289 ms` / **`56 ms`** | **`123.4 tok/s`** | **`141.8 tok/s`** (`56 ms` TTFT) | **`363.5 ms`** | `20.3 GiB` |
| **2× RTX 3090 (`--tp 2`, GPUs 3,4)** | `210 ms` / **`44 ms`** | **`159.8 tok/s`** | **`146.4 tok/s`** (`44 ms` TTFT) | **`266.9 ms`** | `14.2 / 7.6 GiB` |
| **4× RTX 3090 (`--tp 4`, GPUs 3,4,5,6)** | `253 ms` / **`39 ms`** | **`187.5 tok/s`** | **`170.7 tok/s`** (`39 ms` TTFT) | **`235.9 ms`** | `11.0 / 4.4 / 4.1 / 4.1 GiB` |

Measured with `1×` RTX 3090 (`--ctx 4096`, Q4_K trunk + `Q8_0` `mmproj`, driver `620.70.10`, CUDA `13.5`):

| ViT stage | Value |
|---|---:|
| Cold materialization (dequant + upload `3,783.3 MiB`) | **`2.1 s`** warm page cache (`4.6 s` cold) |
| VRAM before / after the first image | `15.85 GiB` / **`19.94 GiB`** |
| Encode `224×224` (`256` patches → `64` tokens) | **`17.9 ms`** GPU (`18.3 ms` incl. resize) |
| Encode `448×448` (`1024` → `256`) | **`60.4 ms`** GPU |
| Encode `784×560` (`2240` → `560`) | **`126.0 ms`** GPU |
| Encode `1120×840` (`4800` → `1200`) | **`268.8 ms`** GPU |
| First multimodal `/v1/chat/completions` (materialize + encode + a short reply) | **`2.6–5.0 s`** |

`LUNATIC_VIT_SPLITK=0` disables the deterministic Split-K fast path for the `wo`/`down` GEMMs (`448×448`-class images); it is enabled on `sm_86` only, and all other kernels are unchanged by it.

### W8A8 int8 vision GEMMs (default; `LUNATIC_VISION_Q8=0` disables)

The ViT GEMMs run as int8×int8→int32 `IMMA.16832` (`2×` FP16-acc / `4×` FP16→FP32 on Ampere) with per-channel int8 weights and per-token int8 activations **by default** on CUDA GPUs with int8 tensor cores (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`). It shrinks the ViT from `3.78 GiB` to `1.97 GiB` and is 1.3–1.5× faster; set `LUNATIC_VISION_Q8=0` for the exact FP16 path. No flag is needed to serve:

```bash
LUNATIC_CUDA_DEVICE=0 LUNATIC_PROFILE_VISION=1 \
  target/release/lunatic-local serve models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 4096 --no-draft --host 127.0.0.1 --port 8080
# exact FP16 vision instead:
LUNATIC_VISION_Q8=0 target/release/lunatic-local serve models/glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --ctx 4096 --no-draft --port 8080
```

| ViT encode (GPU) | F16 (`LUNATIC_VISION_Q8=0`) | **Q8 (default)** | Speedup |
|---|---:|---:|---:|
| `224×224` (`64` tokens) | `17.9 ms` | **`11.4 ms`** | 1.57× |
| `448×448` (`256`) | `60.3 ms` | **`39.1 ms`** | 1.54× |
| `784×560` (`560`) | `125.8 ms` | **`73.9 ms`** | 1.70× |
| `1120×840` (`1200`) | `270.3 ms` | **`162.6 ms`** (`best 161.8`) | 1.66× |
| ViT VRAM | `3,783 MiB` | **`1,966 MiB`** | −1.8 GiB |

Accuracy on the real `Q4_K` trunk (15-request F16-vs-Q8 A/B over 8 images: dot counting, 3×3 grid read-out, OCR plate/text, house scene, left/right, cross diagram, color bars, shapes): 9 answers bit-identical, 15/15 the same facts, the rest differing only in wording/formatting (toy-model embedding cosine `0.9998` small / `0.9952` on a 1224-patch image). Cold materialization is `~2.5 s` slower than the F16 path (host f16→int8 pass). See [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md#8b-muse-glimmer-50l-vit-w8a8-imma16832-on-rtx-3090-default-lunatic_vision_q80-disables).

`LUNATIC_PROFILE_VISION=1` prints `[vision load] layer N at … ms` and the per-image `[vision cuda prof]` line (`dec+resize`, `h2d`, `gpu`, `total`). The full per-kernel breakdown and the `sm_86` optimizations (deterministic Split-K for `wo`/`down`, small-N `64x64x32` GEMM tile, parallel per-row dequant, pinned async weight upload) are in [`docs/BENCHMARKS.md`](../../docs/BENCHMARKS.md#8-native-multimodal-vision-mmproj-on-rtx-3090-sm_86-zero-cublas). `vit_ops.cu` GEMMs run at ~`80 TFLOPS` and attention at ~`70–76 TFLOPS` (Ampere FP16→FP32 peak); `1120×840` is ~96% and `784×560` ~98% of that roofline, so the next step is precision (IMMA `int8`, ~2×) rather than tiling.

The RTX 3090 support matrix (what is missing/partial), the measured remaining headroom and the ordered backlog are in [`docs/RTX3090.md`](../../docs/RTX3090.md).
