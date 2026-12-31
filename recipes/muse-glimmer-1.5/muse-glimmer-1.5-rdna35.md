# Muse Glimmer 1.5 30B on AMD RDNA 3.5 (`gfx1150` Strix Point & `gfx1151` Strix Halo)

Native Linux Vulkan (`RADV`, Wave32 INT8/FP16 WMMA + `dp4a`, zero ROCm/HIP dependencies) support
for **Meta Muse Glimmer 1.5 30B** (52 dense layers, 39 SWA-2048 RoPE + 13 Global NoPE, GQA-16 gated
attention) with **best-first DFlash-2 tree verification**, **hybrid `BurstEdit`**, **2-stage
double-buffered INT8 WMMA prefill**, and **50-layer `mmproj` vision**.

## Supported Checkpoints

| Role | Checkpoint | Quantizations on AMD RDNA 3/3.5 |
|---|---|---|
| Target (`--model`) | `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`INT4-Q4_K`) or `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` (`Q2_K`..`Q6_K`, `Q8_0`, `IQ4_XS`) | K-quants (`Q2_K`, `Q3_K_M`, `Q4_K`, `Q4_K_M`, `Q5_K_M`, `Q6_K`), `Q8_0`, `IQ4_XS` (other `IQ*`/low-bit formats stay Metal/CUDA-only) |
| Drafter (`--draft`, auto-discovered if sibling) | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (works with all three target quants) | `Q4_K`, `Q8_0`, `IQ4_XS` (Wave32 `dp4a`) |
| Vision (`--mmproj`, auto-discovered if sibling) | `mmproj-Muse-Glimmer-1.5-30B-*.gguf` (`clip.projector_type = muse-glimmer-1.5`) | Loaded eagerly at startup as Q8_0 (~3.4 GiB incl. scratch); full-layer W8A8 INT8 WMMA (`qkv`/`o`/`up`/`dn` with fused `bias+gelu+Q8`) for `>= 1024` patches (`LUNATIC_VISION_Q8=0|16` overrides) |

First load builds sibling `.qsc` sidecars (`~15.7 GiB` for `Q4_K`, `~15.2 GiB` for `IQ4_XS`,
`~29.6 GiB` for `Q8_0`, `~1.87 GiB` for DFlash-2). Keep the `.qsc` files between runs for ~2–5 s startup.

## Measured Results (`Ryzen AI 9 HX 370 / Radeon 890M`, `gfx1150`, 16 CU, `80.5 GB/s` UMA)

All rows measured on the same host (`ctx 4096`, `Q8_0` KV, `perf_glimmer --n-gen 128` default prompt;
HTTP is `lunatic-local serve --draft` with `/v1/chat/completions`, `temperature: 0`,
`reasoning_effort: "none"`, `max_tokens: 128` on code / `64` on turn 2 / `128` on `BurstEdit` rename):

| Target | Prefill `pp512` / `pp2048` | Plain `M=1` | DFlash-2 Tree (`perf_glimmer`, SHA-256 exact vs linear) | HTTP `code` / `turn2` / `BurstEdit` | Parity (`--parity` CPU F32 / `verify_block16`) |
|---|---|---|---|---|---|
| **`Q4_K`** (Meta QAD) | **`185.5`** / **`181.1 t/s`** | `5.28–5.30 t/s` (`189 ms`) | **`18.42 t/s`** (`tree=8`, `avg_accept=4.33`, `propose 25.7`, `verify 200.9`, `commit 3.1 ms`; linear `13.84 t/s`) | **`13.54`** / **`29.54`** / **`30.56 t/s`** (`cached 189/206`) | `4/4` top-1 / `16/16` |
| **`Q8_0`** (AtomicChat) | **`190.7`** / **`187.5 t/s`** | `2.88 t/s` (`348 ms`) | **`11.89 t/s`** (`tree=16`, `avg_accept=5.36`, `propose 28.6`, `verify 395.2`, `commit 3.3 ms`; linear `8.43 t/s`, `tree=8` `11.39 t/s`) | **`8.62`** / **`20.89`** / **`19.54 t/s`** (`cached 189/206`) | `4/4` top-1 / `16/16` |
| **`IQ4_XS`** (AtomicChat) | **`181.1`** / **`180.8 t/s`** | `5.52 t/s` (`181 ms`) | **`15.40 t/s`** (`tree=8`, `avg_accept=3.53`, `propose 27.1`, `verify 199.0`, `commit 3.0 ms`; linear `9.92 t/s`) | **`13.59`** / **`29.05`** / **`29.17 t/s`** (`cached 189/206`) | `4/4` top-1 / `15/16` (`0.57%` near-tie on row 1) |

### Key Kernel & Engine Details
- **2-stage double-buffered INT8 WMMA prefill (`gemm_kq_wmma.comp`):** overlaps raw `uvec4` weight &
  activation VMEM prefetch with `16×16×16` `v_wmma_i32_16x16x16_iu8` (`1` barrier/iter, `GRP=2` L2
  swizzle, `sh_c[16][65]`, fused register `sh_asum` via `subgroupShuffleXor`, `shared int pair_tab[256]`
  2-nibble LDS LUT for `IQ4_XS`). Isolated `19968×6656×256` INT8 WMMA reaches `10.43 / 11.39 / 10.86 TOPS`
  for `Q4_K` / `Q8_0` / `IQ4_XS`.
- **Watchdog-safe chunked prefill submissions:** `GlimmerGpu::prefill` chains >160-dispatch chunks via
  `record_chain` + `submit_chain` (~250 ms/CB), staying well below amdgpu's 2 s compute ring timeout at
  `pp512`, `pp2048`, and longer contexts.
- **DFlash-2 tree verification + hybrid `BurstEdit`:** `pf_frame[3]` bit 29 (`0x2000_0000`) enables
  per-node logical depths (`RoPE` & SWA) and ancestor masks inside `glimmer_ops.comp` and
  `flint_attn_wmma.comp`, reusing the recorded `verify8_cmd` / `verify16_cmd` buffers with zero extra VRAM
  and `GL_OP_TREE_COMPACT_KV` on side-branch wins. `ShadowBurstDrafter` stays active alongside greedy
  DFlash-2: exact OpenAI `"prediction"` matches skip `propose` (`0 ms`), and prompt-lookup continuations
  merge into `propose_tree`.
- **Bandwidth saturation:** `M=1` plain decode and `M=8` verify already run at `91–99%` of Radeon 890M's
  `80.5 GB/s` raw DRAM read ceiling across all three formats (`Q4_K`, `IQ4_XS`, `Q8_0`).

### Multimodal Vision (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 50L ViT)

Measured on the same Radeon 890M host with the real 50-layer `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
(`3,438 MiB` GPU alloc as Q8_0 / `5,023 MiB` as F16; `VisionEncoder` runs full-layer W8A8 INT8 WMMA
across `qkv`/`o`/`up`/`dn` with fused `bias + gelu + per-32-block Q8_0` from `>= 1024` patches, and
splits `>= 2048`-patch Linux Vulkan ViT passes into 64-dispatch submissions so `1120×840` stays well
below `amdgpu`'s 2 s lockup timeout):

| Resolution | Patches → Tokens | **Default (Q8_0 + W8A8 ≥ 1024)** | `LUNATIC_VISION_Q8=16` (Q8_0 + F16 act) | `LUNATIC_VISION_Q8=0` (exact F16) |
|---|---:|---:|---:|---:|
| `224×224` | 256 → 64 | **197.9 ms** | 201.2 ms | 260.0 ms |
| `448×448` | 1,024 → 256 | **501.7 ms** (`1.50×` vs Q8=16) | 752.8 ms | 653.7 ms |
| `784×560` | 2,240 → 560 | **1,211.6 ms** (`1.53×` vs F16) | 1,765.4 ms | 1,850.6 ms |
| `1120×840` | 4,800 → 1,200 | **2,767.3 ms** (`1.53×` vs F16) | 3,992.2 ms | 4,227.3 ms |

End-to-end HTTP `serve` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`
+ `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `--ctx 4096`, `temperature: 0`, `reasoning_effort: "none"`):
- **Fresh `448×448` image (323 prompt tokens, 96 output tokens):** `--no-draft` `5.26 tok/s` (`20.88 s`
  wall, TTFT `2.83 s`) → **DFlash-2 `17.01 tok/s` (`3.23×` decode, `8.36 s` wall, `2.50×` E2E, byte-identical
  answer)**.
- **Repeated `448×448` image (`VisionEmbCache` + image-digest prefix reuse):** TTFT `2,771 → 262 ms`
  (`10.6×`, `cached_tokens = 322/323`).
- **Fresh & repeated `1280×720` image (`assets/lunatic-local.jpg`, 1,282 prompt tokens, `T = 0`, DFlash-2
  KV ring rewind `df_can_reuse` while `df_prefix_len <= 2048`):**
  - Fresh image (`96` tokens): `--no-draft` `28.41 s` (`5.24 tok/s`) → **DFlash-2 `17.56 s` (`13.53 tok/s`,
    `2.58×` decode, `1.62×` wall, byte-identical)**.
  - Repeated image, new follow-up question (`1,257/1,271` cached, `32` tokens): `6.45 s` → **`2.59 s`**
    (`first_ms = 347 ms`, `13.80 tok/s` decode, **`2.49×` wall**, byte-identical).
  - Repeated image, same question (`1,257/1,282` cached, `96` tokens): `18.53 s` → **`7.90 s`**
    (`first_ms = 386 ms`, `12.65 tok/s` decode, **`2.35×` wall**, byte-identical).
- **Fresh `1120×840` image (1,265 prompt tokens):** TTFT `10.67 s`, DFlash-2 decode **`15.94 tok/s`**,
  zero watchdog resets.
- **`/v1/systemone` multimodal (`noul` + `choice` + `box` on `448×448`):** `noul = 0.9999`, `choice = 0.99995`,
  `box.top = 0.33` (exact `1/3` ground truth).

Reproduce isolated 50L ViT timings:
```bash
GLIMMER_MMPROJ=$PWD/models/Muse-Glimmer-1.5-30B/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  cargo test --release --locked --features vulkan -p model --test glimmer_vision_vk \
  glimmer_vision_vk_real_checkpoint_bench -- --ignored --nocapture
```

## Quick Start

### 1. Build (Vulkan)

```bash
cargo build --release --locked --features vulkan --bin lunatic-local --bin perf_glimmer
```

### 2. Serve OpenAI / Anthropic HTTP API

Place `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` beside the target GGUF (auto-discovered) or pass `--draft`:

```bash
./target/release/lunatic-local serve \
  models/Muse-Glimmer-1.5-30B/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 32768 --host 127.0.0.1 --port 8080
```

For `Q8_0` or `IQ4_XS` with the shared Q4_K DFlash-2 drafter:

```bash
./target/release/lunatic-local serve \
  models/Muse-Glimmer-1.5-30B-iq4xs/Muse-Glimmer-1.5-30B-IQ4_XS.gguf \
  --draft models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 32768 --host 127.0.0.1 --port 8080
```

### 3. Benchmark & Parity Checks

```bash
# Prefill pp512 / pp2048
./target/release/perf_glimmer --model <target.gguf> --ctx 4096 --pp 512 --n-gen 0
./target/release/perf_glimmer --model <target.gguf> --ctx 4096 --pp 2048 --n-gen 0

# DFlash-2 tree decode (default tree=8 on Q4_K/IQ4_XS, tree=16 on Q8_0; set LUNATIC_GLIMMER_TREE=0 for linear)
./target/release/perf_glimmer --model <target.gguf> --ctx 4096 \
  --dflash models/Muse-Glimmer-1.5-30B/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --n-gen 128

# GPU prefill/verify parity + CPU F32 oracle parity
./target/release/perf_glimmer --model <target.gguf> --ctx 4096 --gpu-parity
./target/release/perf_glimmer --model <target.gguf> --ctx 4096 --parity

# Synthetic Q8_0 + IQ4_XS + 8/16-node tree + SWA compaction unit test suite
cargo test --release --locked --features vulkan -p model --test glimmer_gpu -- --test-threads=1
```

## Tuning Knobs & Limitations

| Variable | Default | Purpose |
|---|---|---|
| `LUNATIC_GLIMMER_TREE` | `8` (`Q4_K`/`IQ4_XS`), `16` (`Q8_0`) | Greedy tree verification width (`0` = linear chain, `8` = 8-node tree, `16` = 16-node tree). |
| `LUNATIC_DFLASH2_BS` | `8` on RDNA | Drafter proposal block size (`2..=16`). |
| `LUNATIC_GLIMMER_KV_F16` | `0` (`Q8_0` KV) | Set `1` for lossless `FP16` KV cache. |
| `LUNATIC_VISION_Q8` | default W8A8 (`>= 1024` patches) | `16` keeps F16 activations on Q8_0 ViT weights; `0` selects exact F16 ViT. |

- Single text slot on Vulkan (multi-slot paged KV is CUDA `TP=1` only).
- Sampled (`temperature > 0`) DFlash-2 uses the linear chain; tree verification and `BurstEdit` apply to greedy decoding.
- Decisions (`/v1/decisions`, `/v1/systemone`) use single-pass read-only segmented `eval_logits_batch` with a batched 8-row LM head (exact `0.00000000` order invariance; `Q = 8` warm `/v1/systemone` on `Q4_K` runs in `1,650 ms` vs `2,277 ms` for `8 × Q = 1` = `1.38×`).
- `Q8_0` needs ~30+ GiB free GPU/UMA memory (fits 48–64+ GiB Strix Point/Halo APUs); `Q4_K` and `IQ4_XS` fit 24+ GiB.
