# Meta Muse Glimmer 1.5 30B (`NVFP4`, Native CUDA Multimodal Vision, Multi-Quant & Full `DFlash-2` / Tree / Sampled Suite) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `aarch64-unknown-linux-gnu`, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s` spec / **`233.5 GB/s` measured 48-SM `uint4 __ldcs` streaming read**, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only, `0` `ptxas` stack spills across all `575` Glimmer/QSC/DFlash kernels — and all `1,086` CUDA kernels workspace-wide — on `-arch=sm_121a`).

On DGX Spark's 128 GB unified memory, **every Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 52 layers: 39 SWA-2048 + 13 Global NoPE + Gated `16:1` GQA) checkpoint — from `2.7`-bpw `UD-IQ2_M` to native Blackwell `NVFP4`, Meta `INT4-Q4_K`, and 8-bit `Q8_0` — runs on one `GB10` chip with lossless `FP16` SWA + Global KV all the way up to the full `1,048,576` (`1M`) active context window**, covering both distribution formats:

- **Official Meta HF `NVFP4` / `BF16` safetensors directories** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` or `meta-models/Muse-Glimmer-1.5-30B-assistant` `BF16 -> Q8_0`) imported directly into a cached `.lunatic-glimmer-v1.{gguf,qsc}` / `.lunatic-glimmer-dflash2-v1.{gguf,qsc}` (`crates/cuda/src/glimmer_hf.rs`, with `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME` / `/tmp` fallback on read-only `0o555` directories), **auto-discovering the embedded 50-layer `muse_glimmer_vision` tower** (`model-00005-of-00005.safetensors` ModelOpt `MXFP8` / `W4A16_NVFP4` / `BF16` — or a sibling/`--mmproj` GGUF `mmproj*.gguf`) with **lazy `0 MiB` idle residency** until the first image request arrives.
- **GGUF `NVFP4` & all 24 canonical `.qsc` quantizations** (`unsloth/Muse-Glimmer-1.5-30B-GGUF`, `meta-models/Muse-Glimmer-1.5-30B-GGUF`) paired with `dflash-Muse-Glimmer-1.5-30B-{NVFP4,Q4_K_M,INT4-Q4_K,Q8_0}.gguf`, fused two-stage `NVFP4` greedy `w_output` argmax (`0` `[M, 202048]` `d_logits` DRAM write/re-read), `M <= 32` `Q6KP`/`Q8P` 4-bit screened 202k-vocab LM heads (skipping duplicate `df2_w_output` on `Q8P`, saving `1.37 GiB` on `Q8_0`), coalesced `float4` `M <= 64` `W4A4`/`W4A16` epilogues + `65 <= M <= 127` `MXFP8` short-prompt TTFT (`88.0–89.4 ms` 68-token TTFT) + L2 Group-M (`GROUP_M = 8`) swizzled 1-barrier 3-stage `W4A4` (`OMMA.16864`) + `BF16` intra-prefill residual `d_h` (`GL_ELEM_FLAG_BF16_H`, `-50%` `d_h` LPDDR5x traffic) + vectorized `4`-tok/CTA `BF16` `gl_qk_norm_rope_kv` `M >= 128` prefill pipeline (`qkvg`, `wo`, `ffn_gu`, `ffn_down` & warp-coalesced `gl_postnorm_res_tap_prenorm_nvfp4_sm120`) + `QMMA.MXFP8.16832` prefill FlashAttention-3 (`gl_attn_prefill_mxfp8_sm120` over a compact `FP16`-backed `MXFP8` KV prefill shadow: **`4,438–4,606 tok/s` `2K`, `4,436–4,570 tok/s` `4K`, `3,844–3,967 tok/s` `32K`, `3,350–3,464 tok/s` `64K`, `2,674–2,759 tok/s` `128K`, `1,930–1,949 tok/s` `256K`**), **`256`-token paged 13-layer Global KV + 5-layer `DFlash-2` draft KV multi-slot continuous batching (`--slots 2..64`, `16,384` `FP16` pages = `4.19M` tokens, reaching `1,436–1,450 tok/s` E2E / `1,591–1,615 tok/s` decode on `C = 64` Code and `817–877 tok/s` E2E / `923–934 tok/s` decode on `C = 64` Prose with `0` errors)**, 2-stage `cp.async.cg` direct-`FP16` (`HMMA.16816.F16`) decode & tree-verify attention (`~2.9×` long-context Global KV attention bandwidth + `pos0 >= 16K` `M = 1` `split_k = 48` dual CUDA Graphs), slim `NVFP4` `DFlash-2` (`Q8_0` conv/selector packing + fused `gl_df2_dyn_conv2_nvfp4_sm120` + `W4A4` shortlist head), zero-sync `32`-node (`NVFP4` & `Q8_0` `_m32_tc` default; `16`-node low-bit `.qsc`; up to `64`-node `uint64_t` via `LUNATIC_GLIMMER_TREE=64`) best-first tree verification, backward-discounted `16×16` Viterbi Bellman DP (`gamma = 0.20`), on-GPU `T > 0` speculative verification (`ink2_sample_rows_f32`), `64`-token `"prediction"` `BurstEdit` (**`580.4 tok/s` decode / `468.7–481.9 tok/s` E2E**, best `582.1–592.6 tok/s`), and 8-slot GPU prefix caching preserved across both `Q = 1` and `Q >= 2` `/v1/decisions` & `/v1/systemone`.

---

## 1. Build on DGX Spark (`aarch64-unknown-linux-gnu`)

`crates/cuda/build.rs` automatically targets `sm_121a` on `aarch64` Linux:

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer

./target/release/lunatic-local probe --ctx 32768
./target/release/lunatic-local catalog --hardware nvidia-dgx-spark
```

Zero-spill gate (`0` `ptxas` stack spills on `sm_121a` across all `1,086` CUDA kernels):

```bash
OUT_DIR=$(dirname $(ls -t target/release/build/cuda/*/out/qsc_tables.cuh | head -n1))
for f in crates/cuda/cu/*.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I "$OUT_DIR" -Xptxas=-v \
    "$f" -o /tmp/check.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ALL_CUBINS_ZERO_SPILLS"
```

---

## 2. Measured Multi-Quantization & HF `NVFP4` Matrix (`ctx = 32,768`, `TP = 1`)

All configurations run with **lossless `FP16` SWA + Global KV**, **8 GPU `PrefixSlot`s**, and **`102,400`-row GPU `.qsc` shortlist** (`98,304` static BPE/ASCII/Markov-L2 prior + `4,096` dynamic `DtoD` ring), with zero environment flags required. `LRU-512` is the 3-trial median of fresh `perf_glimmer --ctx 32768 --n-gen 512` invocations (so the dynamic shortlist starts cold identically on every trial); `JSON / Code / Math` are `perf_glimmer --ctx 32768 --n-gen 256 --verify-spec-parity` at `T = 0` and `T = 0.6, top_k = 64, top_p = 0.95, seed = 42`; plain `M=1` sets `LUNATIC_SUFFIX=0 --no-draft`.

| Target Checkpoint + `DFlash-2` Drafter | Total Mem (`@32K`, `FP16` KV + `DFlash-2`) | `pp4096` Prefill | Plain `M=1` Decode | `DFlash-2` Greedy (`T=0`) LRU-512 | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math | Best Use Case on GB10 |
|---|---:|---:|---:|---:|---:|---:|---|
| **Official HF `NVFP4`** (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`) | `25.63 GiB` (`22.14` no-draft) | **`4,436.3–4,570.1 tok/s`** (`4,438–4,606` `pp2048`) | `14.77 tok/s` (`94.4%` roof) | **`99.46–104.52 tok/s`** (`8.52–8.96` tok/rnd, best `104.76`*) | **`126.0–131.8 / 80.8–85.2 / 110.6–115.6 tok/s`** (`92.9` Code @ `0.55`) | **`135.5 / 92.8 / 114.0 tok/s`** (`109.4` LRU-512, `37.1` Prose, depth-seeded `Tree-32`) | **Recommended overall**: direct HF load, `88.2 ms` 68-tok TTFT, **`3,844–3,967 / 3,350–3,464 / 2,674–2,759 / 1,930–1,949 tok/s` `32K / 64K / 128K / 256K` pf**, **`1,436–1,450 / 1,591–1,615 tok/s` `C = 64` HTTP**, **`580.4 tok/s` `BurstEdit`**, **`99.8–104.6 tok/s` at `1M` `FP16` KV** |
| **GGUF `NVFP4`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.73 GiB` | **`4,174.1 tok/s`** | `14.76 tok/s` (`94.3%` roof) | **`100.93 tok/s`** (`8.66` tok/rnd, best `100.97`) | **`137.4 / 87.6 / 99.3 tok/s`** (`12.40` tok/rnd JSON) | **`125.3 / 77.9 / 91.7 tok/s`** (`8.74×` JSON) | Single-file GGUF equivalent of HF `NVFP4` (`16/16`, `32/32` & `64/64` `--gpu-parity`, `24/24` quality) |
| **Official HF `NVFP4` + BF16 Assistant** (`-assistant -> Q8_0`) | `26.95 GiB` | **`4,186.7 tok/s`** | `14.77 tok/s` | **`82.38 tok/s`** (`7.74` tok/rnd, best `82.84`) | **`120.2 / 75.5 / 109.0 tok/s`** (`249/249` JSON) | `114.5 / 60.3 / 86.1 tok/s` | Unquantized HF `BF16 -> Q8_0` assistant (`10.20 tok/rnd` Math) |
| **Official Meta GGUF `INT4-Q4_K`** (`+ dflash-INT4-Q4_K.gguf`) | `25.38 GiB` (`21.73` no-draft) | `845.1 tok/s` | `14.24 tok/s` (`91.0%` roof) | **`86.98 tok/s`** (**`9.12` tok/rnd**, best `87.07`) | **`95.3 / 58.4 / 81.8 tok/s`** (`95.8 / 64.9 / 87.4` w/ `TREE=32`) | **`95.3 / 54.5 / 70.2 tok/s`** (`249/249` JSON) | Highest `DFlash-2` LRU acceptance (`9.12 tok/rnd`) using Meta's QAD `INT4-Q4_K` pair |
| **GGUF `UD-IQ4_XS`** (`unsloth` + `dflash-NVFP4.gguf`) | `25.31 GiB` (`21.76` no-draft) | `850.5 tok/s` | `13.49 tok/s` (`86.4%` roof) | **`68.86 tok/s`** (`7.86` tok/rnd, best `68.87`) | **`94.3 / 56.3 / 72.1 tok/s`** (`249/249` JSON, `256/256` Code) | **`90.3 / 45.6 / 61.9 tok/s`** (`249/249` JSON) | Compact imatrix 4-bit GGUF (`+5%` JSON & `+7%` Math w/ slim `NVFP4` drafter) |
| **GGUF `UD-IQ2_M`** (`unsloth` + `dflash-NVFP4.gguf` / `dflash-Q4_K_M.gguf`) | `22.08 GiB` (`18.53` no-draft) | `821.7 tok/s` | **`16.27 tok/s`** (`80.0%` roof) | **`63.72 tok/s`** (`7.74` tok/rnd; `60.64` w/ `Q4_K_M`) | **`85.2 / 58.4 / 67.8 tok/s`** (`249/249` JSON) | **`81.5 / 38.8 / 55.8 tok/s`** (`249/249` JSON) | Smallest footprint (`22.08 GiB` w/ draft) & fastest plain `M=1` (`16.27 tok/s`) |
| **GGUF `Q8_0`** (`unsloth`, `Q8P` head + `dflash-NVFP4.gguf`, `32`-node `_m32_tc`) | **`38.57 GiB`** (`36.03` no-draft) | `1,152.6 tok/s` | `8.10 tok/s` (**`95.5%` roof**) | **`48.78 tok/s`** (`8.11` tok/rnd, best `48.82`) | **`64.5 / 47.8 / 55.0 tok/s`** (`249/249` J, `256/256` C & M) | **`62.7 / 35.7 / 48.5 tok/s`** (`8.12×` JSON) | Reference 8-bit quality (`-1.37 GiB` via `Q8P` `df2_w_output` dedup, `_m32_tc` `32`-node tree) |

*\*`104.52 tok/s` (`inv_temp = 0.65`, default balanced across LRU/JSON/Code/Math; `9.44 ms` propose + `75.08 ms` verify + `0.98 ms` commit = `85.50 ms/rnd`). `LUNATIC_GLIMMER_TREE_TEMP=0.55` reaches `92.87 tok/s` on greedy Python code (`104.44 tok/s` LRU-512), and `LUNATIC_GLIMMER_TREE_TEMP=0.85` reaches `131.48 tok/s` on JSON.*

### Speculative Mode, Tree Width & Short-Prompt TTFT Ablation on `GB10` (`NVFP4` Target + `NVFP4` `DFlash-2`, `ctx = 32,768`, `n = 512` LRU, 3-Trial Median)

| Decoding Mode | Median Decode `tok/s` | Speedup vs Plain `M=1` | Avg `tok/round` | `glimmer_quality.py` (`24` Prompts vs `--no-draft`) | Notes |
|---|---:|---:|---:|---:|---|
| **Plain `M = 1`** (`--no-draft`, `LUNATIC_SUFFIX=0`) | `14.72 tok/s` | `1.00×` | `1.00` | `24 / 24` (ref) | `220.3 GB/s` payload BW = **`94.4%` of `233.5 GB/s` physical ceiling** |
| **Linear `DFlash-2` — Backward-Discounted Viterbi DP (`gamma = 0.20`)** | `75.80 tok/s` (`80.40` `gamma=0`) | `5.15×` (`5.46×`) | `6.27` (`6.64`) | `24 / 24` | `LUNATIC_GLIMMER_TREE=0`; escapes greedy traps while bounding horizon noise |
| **Zero-Sync `16`-Node Best-First Tree** (`LUNATIC_GLIMMER_TREE=16`) | `94.53 tok/s` (`81.8 ms/rnd`) | `6.42×` | `7.74` | **`24 / 24` exact** | `propose=9.40 ms, verify=71.44 ms, commit=0.97 ms`; default on low-bit `.qsc` |
| **Zero-Sync `32`-Node Best-First Tree** (`Sm121a` `NVFP4` & `Q8_0` **default**) | **`104.52 tok/s`** (`85.5 ms/rnd`, best `104.76`) | **`7.10×`** | **`8.96`** | **`24 / 24` exact** | Coalesced `M<=32` `float4` + fused `NVFP4` argmax + slim `DFlash-2` (`+11.9%` vs Round 1) |
| **Zero-Sync `64`-Node `uint64_t` Tree** (`LUNATIC_GLIMMER_TREE=64`, `temp=0.55`) | **`94.87 tok/s`** (`101.6 ms/rnd`) | `6.45×` | **`9.64`** (`12.40` JSON) | **`24 / 24` exact** | Single-sweep `BM=64` `W4A4`/`W4A16` + `64`-bit `frame[2]==2` masks (`64/64` `--gpu-parity`) |
| **On-GPU `T = 0.6` Sampled `DFlash-2` (`Tree-32`)** (`gl_fill_tree_sample_seeds` + `ink2_sample_rows_f32`, `inv_temp = 0.65`) | **`135.5 / 92.8 / 114.0 tok/s`** (J/C/M) · **`109.4`** LRU-512 · **`37.1`** Prose | **`6.30×–9.21×`** | **`7.73–11.81`** (`3.10` Prose) | Seeded exact | Zero-sync depth-seeded `Tree-32` (`+41.3%` Prose `26.3→37.1`, `+27.9%` LRU `85.5→109.4`, `+44.3%` Code `64.3→92.8`, `+17.9%` Math `96.7→114.0` vs linear); optional `LUNATIC_GLIMMER_TREE_{BETA0,BETA_DEEP,GAMMA}` |
| **OpenAI `"prediction"` `64`-Token `BurstEdit`** (`1,820` out tok HTTP refactor) | **`580.42 tok/s` decode** (`468.66` E2E, best `582.1–592.6`) | **`39.43×`** | `M = 64` bursts | Verbatim edit | Single-sweep `BM=64` target verify (`+53.6%` decode / `+51.5%` E2E vs `M=32` `377.8 / 326.3`) |

**Short-Prompt & Chunked Prefill Scaling (`M = 16..4096`):** With `1 <= M <= 64` single-sweep `W4A16`/`W4A4`, `65 <= M <= 127` `128×128` `MXFP8` + `W4A4`, and `M >= 128` L2 Group-M (`GROUP_M = 8`) swizzled 1-barrier 3-stage `W4A4` (`OMMA.16864`, `309–330 TFLOPS` sustained across `ffn_gu`, `ffn_down`, `qkvg`, and `wo`) + `BF16` intra-prefill residual `d_h` (`GL_ELEM_FLAG_BF16_H`, `-54.0 ms` per `4K` chunk vs `FP32` `d_h`) + vectorized `4`-tok/CTA `BF16` `gl_qk_norm_rope_kv` + `QMMA.MXFP8.16832` prefill FlashAttention-3 (`gl_attn_prefill_mxfp8_sm120` `2 CTAs/SM` default; runtime opt-outs `LUNATIC_NO_BF16_PREFILL_H=1`, `LUNATIC_MXFP8_FA3_Q256=1`, `LUNATIC_NO_L2_SWIZZLE=1`, `LUNATIC_NO_W4A4_ATTN_PREFILL=1`, `LUNATIC_NO_MXFP8_FA3=1`), cold prompt latency scales smoothly with zero `33..255` `Q8_1_16` cliff: **`PP16 = 72.36 ms`**, **`PP32 = 77.81 ms`**, **`PP64 = 89.11 ms`**, **`68`-token LRU prompt `TTFT = 88.0–89.4 ms` (`761–773 tok/s`)**, **`PP128 = 94.79 ms` (`1,350.4 tok/s`)**, **`PP256 = 102.8 ms` (`2,490.6 tok/s`)**, **`PP512 = 127.4–132.6 ms` (`3,862.2–4,017.6 tok/s`)**, **`PP2048 = 444.6–461.4 ms` (`4,438.4–4,606.1 tok/s`)**, and **`PP4096 = 896.3–923.3 ms` (`4,436.3–4,570.1 tok/s`)**.

---

## 3. Context Sweep (`512` -> `262,144` `256K` -> `1,048,576` `1M`), NIAH & Live HTTP Verification

### 3.1 Context-Depth Sweep, Non-Repetitive `--decode-at-ctx` & `1M` Active Context (`HF NVFP4` + `-NVFP4-assistant`, `FP16` SWA + Global KV)

Because 39 of Glimmer 1.5's 52 layers use `SWA-2048` (`0.16 GiB` fixed ring) and only 13 layers allocate linear Global NoPE KV (`1,024 B/token` in `FP16`, plus `528 B/token` for the `FP16`-backed `MXFP8` prefill shadow when free UMA allows — `19.4 MiB` @ `32K`, `70.8 MiB` @ `128K`), **the entire `1,048,576` (`1M`) context window requires only `13.08 GiB` of `FP16` KV (`37.88–38.41 GiB` total UMA including `NVFP4` target, slim `NVFP4` `DFlash-2` drafter, 8 `PrefixSlot`s, and `M <= 64` scratch)** — keeping **zero-sync 32-node tree verification active at `1M` context** (`31.82 GiB` with `--kv-q8`). During `M >= 128` prefill, `gl_pack_kv_mxfp8_from_fp16_sm120` (`10.35 ms` total across `32K`) mirrors/backfills `[shadow_valid_pos .. pos0 + m)` from authoritative `FP16` KV into `32`-token `K_mxfp8` + transposed `Vt_mxfp8` blocks consumed by `gl_attn_prefill_mxfp8_sm120` (`1,700.8 ms` @ `32K`; `-6.18 s` at `128K` vs `FP16` FA2), while `M <= 64` decode and `DFlash-2` tree verification stream directly from lossless `FP16` KV via 2-stage `cp.async.cg` `gl_attn_gqa16_tc_part` (`pos0 >= 16K` `split_k = 48` dual CUDA Graphs) and `gl_attn_gqa16_tc_part_m16`:

| Context Depth | Cold Prefill (`chunk = 4,096`, w/ `DFlash-2` / `--no-draft`) | Plain `M = 1` Decode | Non-Repetitive `DFlash-2` Tree (`--decode-at-ctx`, `n = 256` LRU) | `--context-sweep` (`BurstEdit` + `DFlash-2`, `n = 128`) | Resident UMA (`FP16` KV + `MXFP8` Shadow) | Long-Context Verification |
|---:|---:|---:|---:|---:|---:|---|
| **`512`** | **`3,862.2–4,017.6 tok/s`** (`127.4–132.6 ms`, **`+8.1%` vs P2**) | `13.85–14.49 tok/s` | — (`99.5–104.5 tok/s` @ `68` tok) | `477.1 tok/s` | `25.63 GiB` (`@32K` cap) | `--gpu-parity`: `max_abs = 0.00000`, `16/16`, `32/32` & `64/64` exact |
| **`2,048`** | **`4,438.4–4,606.1 tok/s`** (`444.6–461.4 ms`, **`+6.2%` vs P2**) | `14.10–14.31 tok/s` | **`92.88 tok/s`** (`6.51×`, `8.23 tok/rnd`, `48.4%` acc) | `284.8 tok/s` | `25.63 GiB` (`@32K` cap) | Peak `W4A4` `OMMA.16864` + `BF16` `d_h` + `QMMA.MXFP8.16832` FA3 |
| **`4,096`** | **`4,436.3–4,570.1 tok/s`** (`896.3–923.3 ms`, **`+5.6%` vs P2**) | `14.08–14.27 tok/s` | — | `462.1 tok/s` | `25.63 GiB` (`@32K` cap) | `BF16` `d_h` saves `-57.8 ms` vs `FP32` `d_h` (`4,293.0 tok/s`) |
| **`8,192`** | **`4,343.2–4,418.0 tok/s`** (`1.85–1.89 s`, **`+5.3%` vs P2**) | `13.92–14.23 tok/s` | **`77.57 tok/s`** (`5.47×`, `6.89 tok/rnd`, `39.3%` acc) | `458.4 tok/s` | `25.63 GiB` (`@32K` cap) | `--prefix-test` (`8,211 / 8,232`): **`2,049.9 ms -> 81.0 ms` (`25.3×`, `16/16`)** |
| **`16,384`** | **`4,159.2–4,211.7 tok/s`** (`3.89–3.94 s`, **`+4.5%` vs P2**) | `13.50–13.65 tok/s` | — | `451.3 tok/s` | `25.63 GiB` (`@32K` cap) | Beats `PlusTen-AI` `16K` (`3,595 tok/s`, **`+17.2%`**) · `--prefix-test`: **`80.9 ms` (`16/16`)** |
| **`32,768`** | **`3,844.3–3,967.1 tok/s`** (`8.26–8.52 s`, **`+5.3%` vs P2**) | **`13.79–13.98 tok/s`** (`71.5–72.5 ms/tok`) | **`80.22–82.18 tok/s`** (`5.77×–5.93×`, `7.29–7.50 tok/rnd`) | `442.1 tok/s` | `25.63–25.71 GiB` (`@33–36K` cap) | **`--niah 32768` (`31,363` tok): `PASS`** (**`8.03 s`, `3,905.6 tok/s`**, `AMBER-QUARTZ-94812`) · **beats `TensorFold` (`3,939.8`) & `PlusTen-AI` (`3,350`)** · `--prefix-test`: **`8.61 s -> 82.5 ms` (`104.4×`, `16/16`)** |
| **`65,536`** | **`3,350.4–3,463.7 tok/s`** (`18.92–19.56 s`, **`+4.8%` vs P2**) | `13.28–13.46 tok/s` | — | `416.0 tok/s` | `26.32 GiB` (`@69K` cap) | **Beats `TensorFold` (`3,355.1`) & `PlusTen-AI` (`3,010`, `+15.1%`)** |
| **`131,072`** | **`2,673.7–2,758.7 tok/s`** (`47.75–49.02 s`, **`+3.6%` vs P2**) | **`12.67–12.87 tok/s`** (`77.7–78.9 ms/tok`) | **`70.02–76.27 tok/s`** (`5.46×–5.95×`, `7.08–7.73 tok/rnd`) | `386.8 tok/s` | `27.49–27.56 GiB` (`@132–135K` cap) | **`--niah 131072` (`125,191` tok): `PASS`** (**`45.38 s`, `2,758.7 tok/s`**, `AMBER-QUARTZ-94812`) · **beats `TensorFold` (`2,617.1`) & `PlusTen-AI` (`2,405`)** |
| **`262,144` (`256K`)** | **`1,930.3–1,948.9 tok/s`** (`134.51–135.81 s`) | `11.23–11.40 tok/s` | — | — | **`26.52–30.02 GiB`** (`@266K` cap) | **Beats `TensorFold` (`1,828.0`, `+6.6%`)** · `2.24 min` full `256K` cold prefill |
| **`449,777` (`450K`)** | **`1,681.4–1,689.6 tok/s`** (`266.2–267.5 s`) | `10.11 tok/s` | — | — | **`33.71 GiB`** (`@460.8K` cap) | Per-query-head token-coherent `MXFP8` FA3 + V-permuted shadow (**beats `TensorFold` `1,542`, `+9.0%–9.6%`**) |
| **`1,048,576` (`1M`)** | `chunk = 4,096` | `14.7 tok/s` *(short prompt)* | **`99.81–104.60 tok/s`** *(LRU-512 @ `68` tok inside `1M` `FP16` KV, 32-node tree)* | — | **`37.88–38.41 GiB`** (`31.82 GiB` `--kv-q8`) | Full `1M` `FP16` Global KV + 32-node tree resident on single 128 GB GB10 |

#### Official `4K–450K` Cold Prefill & `×1` / `16×` Batched Tree Head-to-Head (`HF NVFP4` + `-NVFP4-assistant`, `kv=swa_f16+glob_f16`, `--ctx 460800 --slots 16`)

Measured on `sparky1` (`1× GB10`) with lossless `FP16` Global NoPE KV (`kv=swa_f16+glob_f16`), `perf_glimmer --ctx 460800 --n-gen 0 --context-sweep 4125,32823,105990,449777`, and unmodified `bench_openai.py` / `bench_concurrent.py` (`--temperatures 0 --tokens 256 --reps 3`, `24/24` identical replies vs `--no-draft` on `scripts/glimmer_quality.py`, `64/64` `--gpu-parity`, `32K` & `128K` NIAH `PASS`):

| Benchmark Metric (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`) | TensorFold `release-v2` (`GB10`) | `lunatic-local` (`GB10`, `FP16` Global KV) | Delta |
|---|---:|---:|---:|
| **Cold Prefill `4K`** (`4,125` tok) | `3,324 tok/s` | **`4,282.6 tok/s`** (`0.963 s`) | **`+28.8%`** |
| **Cold Prefill `32K`** (`32,823` tok) | `3,279 tok/s` | **`4,104.5 tok/s`** (`7.997 s`) | **`+25.2%`** |
| **Cold Prefill `106K`** (`105,990` tok) | `2,512 tok/s` | **`3,276.0–3,324.1 tok/s`** (`32.35 s`) | **`+30.4%–32.3%`** |
| **Cold Prefill `450K`** (`449,777` tok) | `1,542 tok/s` | **`1,681.4–1,689.6 tok/s`** (`267.50 s`, `33.71 GiB`) | **`+9.0%–9.6%`** |
| **`Code ×1`** (`fibonacci-raw`, `T = 0`, `256` tok) | `103.92 tok/s` (`82.4 ms` TTFT) | **`107.56–107.96 tok/s`** (`81.7–82.0 ms` TTFT, `8.533 tok/chunk`) | **`+3.5%–3.9%`** |
| **`Chat ×1`** (`gpu-chat-no-think`, `T = 0`, `256` tok) | `59.32 tok/s` (`184.3 ms` TTFT) | **`69.30–69.47 tok/s`** (`183.1–184.2 ms` TTFT, `5.689 tok/chunk`) | **`+16.8%–17.1%`** |
| **`16× Code`** (`fibonacci-raw`, `T = 0`, `--slots 16`) | `1,090.1 agg / 1,191.9 steady / 1,069.7 e2e` (`0.38 s` max TTFT) | **`1,237.7–1,239.7 agg / 1,233.2–1,235.3 steady / 1,208.1–1,209.7 e2e`** (`0.10 s` max TTFT) | **`+13.5% agg / +3.5% steady / +12.9% e2e`** |
| **`16× Chat`** (`gpu-chat-no-think`, `T = 0`, `--slots 16`) | `694.4 agg / 684.1 steady / 581.2 e2e` (`1.18 s` max TTFT) | **`783.8–789.8 agg / 759.7–765.3 steady / 756.4–761.7 e2e`** (`0.21–0.22 s` max TTFT) | **`+12.9% agg / +11.1% steady / +30.2% e2e`** |

### 3.2 Live HTTP Server Benchmarks (`lunatic-local serve`, `HF NVFP4`, `--ctx 131072`)

| HTTP Surface / Workload | Measured Result on `sparky1` (`GB10`) | Details |
|---|---|---|
| **`scripts/glimmer_quality.py` (`24` prompts)** | **`24 / 24` identical replies & finish reasons** vs `--no-draft` | Verified on both `32`-node tree (default) and `64`-node `uint64_t` tree (`20/24` raw strict-string score on all three) |
| **`scripts/compare_glimmer.py` (`512` tok, 5-trial median)** | **`93.9–98.4 tok/s` `code`** (best **`105.5`**) · **`45.0–45.6 tok/s` `prose`** (best **`47.0`**) · **`152.7–166.4 tok/s` `copy`** (best **`188.2`**) | Default `W4A4` head: `93.9 / 45.0 / 152.7` (best `105.5 / 46.8 / 187.3`); `LUNATIC_DF2_HEAD_W4A16=1`: `98.4 / 45.6 / 166.4` (best `103.2 / 47.0 / 188.2`) |
| **`T = 0.6` SSE Streaming (`top_k=64, top_p=0.95`, `256` tok)** | **`120.4 tok/s` decode / `115.6 tok/s` E2E** (JSON) · **`74.0 tok/s` decode / `72.3 tok/s` E2E** (Code) | **`93.6–93.8 ms` TTFT** (`-20 ms` vs Round 1), on-GPU `ink2_sample_rows_f32` speculative verification (`+15%` Code) |
| **OpenAI `"prediction"` `64`-Token `BurstEdit` (`1,933` in, `1,820` out)** | **`580.4 tok/s` sustained decode / `468.7 tok/s` E2E** (best `582.1–592.6` decode / `469.6` E2E) | `M = 64` single-sweep bursts (`+53.6%` decode / `+51.5%` E2E vs `M = 32` `377.8 / 326.3 tok/s`) |
| **Recipient Reasoning (`reasoning_effort: "medium"`)** | **`66.4 tok/s` E2E** (`229` tok in `3.45 s`, `0` leaked header tokens) | `to=self` (`993` chars) -> `reasoning_content`; `to=user` (`"5"`) -> `content` |
| **Warm `33K` Multi-Turn Prefix Cache (`33,208 / 33,234` cached)** | **`14,798.9 ms` cold -> `91.8 ms` Turn 2 *(after `Q=1` decision!)* -> `89.0 ms` Turn 3 (`166×` lower TTFT)** | **Preserves `32K..1M` warm chat Global KV across BOTH `Q = 1` (`188.2 ms`) and `Q = 4` `/v1/decisions` + `/v1/systemone`!** |
| **`POST /v1/decisions` (`Q = 1` & `Q = 4`) & `POST /v1/systemone` (`3` Qs)** | **`188.2 ms` (`Q=1`) · `516.0 ms` (`Q=4`, cached `1,140/1,665`)**, **`0.00000000` reverse-order max delta** | `/v1/systemone` 3-question ticket triage (`noul` + `choice` + `score`) in **`354.0 ms`** (`-14.4%` vs Round 1) |

### 3.3 Native CUDA Multimodal Vision (`MuseGlimmer` 50-Layer Tensor-Core ViT + `DFlash-2` 32-Node Tree, `TP = 1`)

`lunatic-local serve` auto-discovers `vision_config` (`model_type = "muse_glimmer_vision"`) inside `Muse-Glimmer-1.5-30B-NVFP4` (or a sibling / `--mmproj` GGUF `mmproj*.gguf` with `clip.vision.projector_type = "muse-glimmer-1.5"` / `"muse-glimmer"`) and registers a **lazy CUDA vision slot (`0 MiB` idle UMA overhead; text-only startup and `100.4–104.5 tok/s` `perf_glimmer` throughput unchanged; `--no-mmproj` disables vision)**. On the first image request, `VisionEncoderCuda` (`crates/cuda/src/vision.rs` + `crates/cuda/cu/vit_ops.cu`) materializes the 50-layer `E = 1536, 16H × 96D, MLP = 8960` ViT + 2-layer `gelu_erf` adapter + `6656`-dim projection (`3,735.3 MiB` including `16,384`-patch / `4,096`-token scratch, loaded in `3.09 s`) and captures per-resolution CUDA Graphs (`vit_fa2_dh96` double-buffered `cp.async.cg` `HMMA.16816` FlashAttention-2 with `32×32` sparse window bounds on 38 window layers + 12 full-attention layers, 1-indexed 2D NeoX RoPE, zero-masked `32×32` bilinear `pos_emb`, channel-major `2×2` pixel shuffle, and weightless `perception_emb_norm`).

Image embeddings (`<|image_start|>` `200080` + `<|patch|>` `200092 × N_img` + `<|image_end|>` `200081`) inject directly into `GlimmerCuda`'s chunked prefill without double-normalizing `embed_norm`, prime all 5 `DFlash-2` taps `{1, 13, 25, 37, 49}`, and record per-row `64`-bit FNV-1a image-embedding digests inside `PrefixSlot`s so **distinct same-resolution images never collide while Turn-2 follow-ups on the same image reuse cached target KV + `DFlash-2` rings**.

| Image Resolution | Raw `14×14` Patches -> Merged Tokens | Warm CUDA-Graph ViT GPU (`total` w/ PNG + Lanczos3) | Multimodal Workload (`serve --ctx 131072`, `T = 0`) | `DFlash-2` 32-Tree Decode (`E2E`) | `--no-draft` Plain `M=1` | Speedup & Quality / Parity |
|---|---:|---:|---|---:|---:|---|
| **`224 × 224`** | `256` -> **`64` tok** | **`32.9–34.2 ms`** (`33.2–34.4 ms`) | Badge OCR -> JSON + Turn-2 warm image prefix (`150 / 169` cached) | **Turn-2 TTFT `112.7–115.2 ms`** (`33.4 ms` ViT + `~80 ms` LLM) | `113.8 ms` TTFT | **`100%` exact greedy match** (`TAG 224`, `KEY 84`, `green`) |
| **`448 × 448`** | `1,024` -> **`256` tok** | **`70.3–71.1 ms`** (`71.6–73.0 ms`) | Badge extraction (`384` out tok, JSON + Python parser) & Anthropic Turn-2 SSE (`347 / 366` cached) | **`98.71 tok/s`** (`93.86` E2E, `211.2 ms` cold TTFT; **`153.0 ms` Turn-2 SSE TTFT**) | `15.34 tok/s` (`15.25` E2E) | **`6.44×` decode** · `message_start` reports `cache_read_input_tokens: 347` |
| **`784 × 560`** | `2,240` -> **`560` tok** | **`164.6–168.0 ms`** (`168.3–171.7 ms`) | Receipt OCR + 3 colored shapes (`67` tok JSON) / Python module (`420` tok) / Turn-2 (`720 / 749` cached) | **`89.75 tok/s`** (`82.64` E2E, `413.4 ms` cold TTFT; **`257.7 ms` Turn-2 SSE TTFT**) | `14.68 tok/s` (`14.50` E2E) | **`6.11×` decode** · **`100%` exact OCR JSON match**; distinct `784×560` canary isolated (`cached_tokens = 0`) |
| **`2 × 784 × 560`** *(multi-image)* | `4,480` -> **`1,120` tok** | `2 × 168 ms` | Compare 2 receipts (`$128.50` vs `$310.00`) + exact sum/diff JSON (`158` out tok) | **`149.47 tok/s`** (`87.72` E2E, `750.8 ms` TTFT) | `14.38 tok/s` | **`10.39×` decode** · exact `$438.50` sum & `$181.50` diff on both |
| **`1120 × 840`** | `4,800` -> **`1,200` tok** | **`363.8–366.9 ms`** (`367.1–376.6 ms`) | Benchmark table & bar chart -> Markdown + JSON (`420` tok) & `reasoning_effort: "medium"` (`563` tok) | **`144.05 tok/s`** (`113.09` E2E, `805.1 ms` TTFT; **`99.60 tok/s` w/ thinking**) | `16.63 tok/s` (`16.12` E2E) | **`8.66×` decode** · exact table ratio `104.5 / 48.8 = 2.14` & `37.88 GiB` |

- **All 5 Multimodal HTTP Surfaces Verified Live on `sparky1`:** `POST /v1/chat/completions` (single-image, multi-image, Turn-2 warm prefix cache `x-lunatic-prefix-reason: prefix-hit`, and `reasoning_effort: "none" | "medium"`), `POST /v1/responses` (`input_image`), `POST /v1/messages` (Anthropic base64 `image`, buffered + SSE `message_start` `cache_read_input_tokens`), `POST /v1/decisions` (`input_image`: `total_is_128_50 = 0.9998`, `circle_color = "red"` @ `0.99999`, `amount_tier = "between_50_and_200"` @ `0.9999` in `901.2 ms`), and `POST /v1/systemone` (`TypeSafe-Danger-Zone-Images: true`: `noul = 0.99997`, `choice = "blue"` @ `0.9995`, `score = 1.9998` `"Three shapes"`, and **`box = {top: 0.70, bottom: 0.87, left: 0.57, right: 0.93}`** localizing the `SUBMIT` button at `IoU > 0.82`). Short multimodal greedy answers matched `--no-draft` **`6 / 6` character-for-character** (`9 / 9` exact semantic/numerical agreement across long-form code/table tasks).

### 3.4 Multi-Stream Paged Batched `DFlash-2` HTTP Concurrency (`--slots 64`, `C = 1..64`, `T = 0` & `T > 0`)

Passing `--slots 2..64` (`TP = 1`) enables `GlimmerMultiSlotPool` + `GlimmerDf2MultiSlotPool`: per-slot `2,560`-entry `FP16` SWA-2048 rings (`97.5 MiB/slot`), a shared **`256`-token paged 13-layer `FP16` Global KV pool (`16,384` pages = `4.19M` tokens in `52 GiB`, `80.61 GiB` total w/ `DFlash-2` at `--ctx 131072 --slots 64`, leaving `29.0–29.2 GiB` `MemAvailable` before vision and `25.18 GiB` after lazy 50-layer CUDA ViT materializes)**, ragged multi-prompt `W4A4` prefill packing, and unified `[B * W]` batched `DFlash-2` `16×16` Viterbi drafting + target verification (`Sm121a` adaptive `W = 16` @ `B <= 16` (`[B*W] <= 256`, the top of the `48`-SM Tensor-Core ridge), `W = 8` @ high-acceptance `17 <= B <= 32`, `W = 4` @ `B = 64` / low-acceptance `B > 16`; overrideable via `LUNATIC_GLIMMER_BATCH_DRAFT_W`) for **both `T = 0` greedy (`VerifyArgmaxAll`) and `T > 0` GPU-sampled (`ink2_sample_rows_f32`)** streams — while routing `C = 1`, `"prediction"` `BurstEdit`, `/v1/decisions`, `/v1/systemone`, and multimodal vision requests seamlessly to the untouched `C = 1` 32-node tree fast path on the same server.

Measured over live HTTP SSE (`stream=true, stream_options={"include_usage": true}`, `512` completion tokens/request across `C` diverse concurrent streams, **`0` errors across all runs**):

| Concurrency `C` (`--slots 64 --ctx 131072`) | Code `T = 0` (`effort=none`) E2E / Decode `tok/s` (TTFT) | Code `T = 0` (`effort=low`) E2E / Decode `tok/s` | Code `T = 0.6` (`effort=none`) E2E / Decode `tok/s` | Code `T = 1.0` (`effort=none`) E2E / Decode `tok/s` (Per-Stream) | Prose `T = 1.0` (`effort=low`) E2E / Decode `tok/s` | Prose `T = 0.6` (`effort=none`) E2E / Decode `tok/s` (TTFT) |
|---:|---:|---:|---:|---:|---:|---:|
| **`C = 1`** | **`127.8 / 131.0`** (`104.8 ms`) | **`97.0 / 100.6`** *(vs SGLang `49.7`)* | **`125.5 / 128.6`** | **`120.1 / 122.9`** (`120.1 / 122.9`, *vs vLLM `90.4`*) | **`32.7 / 33.0`** *(vs vLLM `31.5`)* | **`28.3 / 28.4`** (`107.0 ms`) |
| **`C = 2`** | **`207.5 / 212.4`** (`121.4 ms`) | **`95.3 / 97.3`** *(vs SGLang `79.9`)* | **`188.4 / 192.0`** | **`156.6 / 159.5`** (`100.7 / 103.3`) | **`54.1 / 54.7`** | **`59.3 / 59.6`** (`113.6 ms`) |
| **`C = 4`** | **`279.9 / 286.3`** (`175.6 ms`) | **`174.8 / 180.8`** *(beats SGLang `164.4` & PlusTen `170.8`)* | **`257.0 / 261.6`** | **`259.2 / 264.0`** (`68.0 / 69.4`) | **`95.5 / 97.0`** | **`106.0 / 106.6`** (`152.9 ms`) |
| **`C = 8`** | **`450.0 / 466.0`** (`328.6 ms`) | **`277.9 / 292.0`** *(vs SGLang `300.0`)* | **`438.1 / 451.3`** | **`406.6 / 417.9`** (`55.3 / 56.9`) | **`164.0 / 168.3`** | **`160.5 / 162.1`** (`299.3 ms`) |
| **`C = 16`** | **`729.0 / 771.8`** (`643.1 ms`) | **`379.1 / 404.3`** | **`740.6 / 779.7`** | **`699.4 / 734.0`** (`51.5 / 54.5`) | **`296.8 / 310.3`** | **`282.3 / 287.6`** (`591.7 ms`) |
| **`C = 32`** | **`1,156.2 / 1,234.4`** (`923.6 ms`) | **`729.3 / 793.7`** | **`1,223.4 / 1,335.4`** | **`1,175.7 / 1,277.5`** (`41.7 / 45.9`, *beats vLLM `1,128.1`*) | **`509.0–517.1 / 545.0–549.0`** *(beats vLLM `515.3`)* | **`534.3–547.6 / 554.3–568.8`** (`1.16 s`) |
| **`C = 64`** | **`1,389.2 / 1,554.8`** (`2.55 s`) | **`923.2 / 1,078.4`** | **`1,450.4 / 1,614.9`** | **`1,435.7 / 1,591.0`** (`23.7 / 26.4`, *beats vLLM `1,273.4`*) | **`816.8 / 922.7`** *(beats vLLM `762.9`)* | **`877.0 / 933.5`** (`2.33 s`) |

- **Draft-width A/B at `B = 16` (`HF NVFP4`, `--slots 64`, `T = 0`, `512` tok/stream, `scripts/bench_glimmer_concurrency.py`, `2`-wave median):** `W = 8` (previous default) gives `675.2 / 780.0 / 860.3 tok/s` E2E / decode / steady; `W = 16` (current default, `[B*W] = 256`) gives **`706.5 / 853.5 / 992.5 tok/s`** (`+15%` steady, `+9%` decode, `TTFT 474 ms`). Across `C = 1, 4, 8, 16, 32` the new policy reaches code `107.3 / 271.9 / 450.2 / 702.6 / 1,068.1 tok/s` E2E (`109.6 / 299.7 / 523.5 / 857.8 / 1,235.4` decode; steady `321 / 590 / 998 / 1,400`) and prose `T = 0` `43.7 / 72.9 / 151.0 / 239.7 / 472.7 tok/s` E2E (`44.4 / 102.9 / 188.1 / 314.8 / 633.0` decode; steady `151 / 250 / 547 / 1,128`). Wider rounds lengthen the wave tail (`steady` exceeds E2E by `~30%` at `C >= 16`), so E2E at a fixed `C` moves within run-to-run noise (`+/-8%`) while decode and steady improve consistently. `glimmer_quality.py` on `--slots 16` vs. no-slots: **`24 / 24` identical**.
- **Sampled (`T = 0.6` & `T = 1.0`) Batched Tree A/B (`HF NVFP4`, `--slots 16 --ctx 16384`, `256` tok, `scripts/bench_glimmer_concurrency.py`, `2`-wave median):** Enabling zero-sync depth-seeded `T > 0` trees (`C = 1` `Tree-32`, `C = 2..16` batched `Tree-16` via `gl_fill_tree_sample_seeds` + `ink2_sample_rows_f32`) improved **20 / 20 cells** (`+13%` to `+45%` E2E vs `LUNATIC_GLIMMER_TREE=0 LUNATIC_NO_BATCH_TREE=1`): Prose `T = 0.6` `34.2→49.4 / 63.0→84.2 / 100.5→131.0 / 192.9→226.7 / 320.3→420.8` E2E (`C = 1, 2, 4, 8, 16`, agg `507.3`), Prose `T = 1.0` `33.6→44.2 / 57.1→71.0 / 91.5→121.5 / 178.4→213.5 / 300.5→401.7` E2E (agg `496.0`), Code `T = 0.6` `67.0→70.0 / 87.3→111.1 / 170.9→186.9 / 255.9→296.8 / 472.2→555.4` E2E (agg `698.2`), and Code `T = 1.0` `65.9→74.7 / 88.3→101.7 / 160.9→183.2 / 256.9→319.1 / 398.2→528.4` E2E (agg `650.1`).
- **Single-Server `--slots 64` Coexistence Verified Live:** On the **exact same** `--slots 64 --ctx 131072` server process, `scripts/glimmer_quality.py` matched `--no-draft` **`24 / 24`**, `C = 1` `"prediction"` `BurstEdit` sustained **`481.9 tok/s` E2E** (`1,480` tok in `3.071 s`), `POST /v1/decisions` (`Q = 3`, `389.7 ms` cold / `258.7 ms` warm) held **`0.00000000` reverse-order max delta**, `POST /v1/systemone` (`3` Qs) completed in **`346.2 ms`**, a `784 × 560` receipt-OCR image materialized the lazy 50-layer CUDA ViT and decoded in **`859.3 ms` warm (`72.2 tok/s` E2E)**, and subsequent `C = 32` / `C = 8` multi-slot waves resumed cleanly with `25.18 GiB` `MemAvailable` and `0` errors.

---

## 4. Quick-Start Commands

### Option A — Official Meta HF `NVFP4` Safetensors (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant`)

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --local-dir ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4-assistant

# Inspect memory budget at 128K or full 1M context (auto-discovers sibling -NVFP4-assistant!)
./target/release/lunatic-local info ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 131072
./target/release/lunatic-local info ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 1048576

# Verify 16/16 & 32/32 GPU block parity, greedy + T=0.6 DFlash-2 throughput, 32K prefix cache & NIAH
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --gpu-parity
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 32768 --n-gen 512
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 32768 --n-gen 256 --verify-spec-parity
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --pp 32768 --prefix-test
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --decode-at-ctx 32768,131072 --n-gen 256
./target/release/perf_glimmer --model ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --niah 32768

# Serve OpenAI / Anthropic / Responses / Decisions / SystemOne HTTP API (text + lazy CUDA multimodal vision!)
./target/release/lunatic-local serve ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 \
  --ctx 131072 --host 127.0.0.1 --port 8080

# Or serve up to 64 concurrent paged-Global-KV + batched-DFlash-2 streams (1,436–1,450 E2E / 1,591–1,615 decode tok/s @ C=64!)
./target/release/lunatic-local serve ~/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 \
  --ctx 131072 --slots 64 --host 127.0.0.1 --port 8080

# Multimodal image query (first image materializes the 50-layer Tensor-Core CUDA ViT; DFlash-2 32-node tree stays active)
IMG_B64=$(base64 -w0 image.png)
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"default\",\"reasoning_effort\":\"none\",\"temperature\":0,\"max_tokens\":256,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,${IMG_B64}\"}},{\"type\":\"text\",\"text\":\"Extract all text and layout details as JSON.\"}]}]}"
```

### Option B — GGUF `NVFP4`, Meta `INT4-Q4_K`, `UD-IQ4_XS`, `UD-IQ2_M`, or `Q8_0` + `DFlash-2`

```bash
# Unsloth NVFP4 (or UD-IQ4_XS / UD-IQ2_M / Q8_0) + NVFP4 DFlash-2 drafter
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-NVFP4.gguf \
  dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --local-dir ~/models/glimmer-gb10/gguf

# Or Meta's official INT4-Q4_K GGUF pair (86.94 tok/s LRU-512, 9.12 tok/rnd)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir ~/models/glimmer-gb10/q4k

./target/release/lunatic-local serve ~/models/glimmer-gb10/gguf/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --draft ~/models/glimmer-gb10/gguf/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --ctx 131072 --host 127.0.0.1 --port 8080
```

---

## 5. Physical LPDDR5x Roofline & Per-Step Byte Accounting on DGX Spark (`GB10`)

On `sparky1`, a dedicated 48-SM `uint4 __ldcs` streaming-read microbenchmark sustains **`233.5 GB/s` (`217.4 GiB/s`)** from unified LPDDR5x (`220.6 GB/s` `cuMemcpyDtoD` R+W). Counting exact per-step `M = 1` DRAM payload bytes across all 52 dense layers (`blk.0..blk.51`: `39` SWA-2048 + `13` Global NoPE, `H = 6,656`, `FFN = 19,968`, `32Q / 2KV × 128` Gated GQA) plus the `201,856 × 6,656` `output.weight` LM head (`54.5%` effective read under `Q8P` 4-bit `hi4` screening on `Q8_0`; full read on 4-bit `NVFP4`/`Q4_K`; vision tower and `token_embd.weight` excluded):

| Checkpoint | Exact `M=1` Payload / Step | Measured Plain `M=1` | Effective Payload BW | **% of `233.5 GB/s` Roof** | Hard `100%`-Bus `M=1` Limit |
|---|---:|---:|---:|---:|---:|
| **GGUF `Q8_0`** (`Q8P` screened head) | `27,520.8 MB` (`26.74G` trunk + `0.78G` `Q8P` head) | **`8.10 tok/s`** | **`222.9 GB/s`** | **`95.5%`** | `8.48 tok/s` |
| **Official HF `NVFP4`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `NVFP4` head) | **`14.77 tok/s`** | **`220.3 GB/s`** | **`94.4%`** | `15.65 tok/s` |
| **GGUF `NVFP4`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `NVFP4` head) | **`14.76 tok/s`** | **`220.2 GB/s`** | **`94.3%`** | `15.65 tok/s` |
| **Official Meta `INT4-Q4_K`** | `14,916.7 MB` (`14.16G` trunk + `0.76G` `Q4_K` head) | **`14.24 tok/s`** | **`212.4 GB/s`** | **`91.0%`** | `15.65 tok/s` |
| **GGUF `UD-IQ4_XS`** | `14,951.2 MB` (`14.20G` trunk + `0.76G` `Q4_K` head) | **`13.49 tok/s`** | **`201.7 GB/s`** | **`86.4%`** | `15.62 tok/s` |
| **GGUF `UD-IQ2_M`** | `11,482.0 MB` (`10.73G` trunk + `0.76G` `Q4_K` head) | **`16.27 tok/s`** | **`186.8 GB/s`** | **`80.0%`** | `20.34 tok/s` |

During speculative **`DFlash-2` tree verification**, each round reads the slim 5-layer `NVFP4` drafter (`Q8_0` conv/selector + `102,400`-row `NVFP4` `W4A4` shortlist = `1.640 GB`) once and the 52-layer `NVFP4` target + fused greedy argmax head (`14.917 GB`) once (`16.557 GB` total weight payload -> `70.91 ms` theoretical `100%`-bus speed-of-light limit). Measured round latency on `GB10` is **`81.8 ms/round` (`202.4 GB/s` = `86.7%` of bus ceiling)** for the 16-node tree and **`85.5 ms/round` (`193.6 GB/s` = `82.9%` of bus ceiling)** for the 32-node tree — trading `+4.5%` round time for `2×` verified tree nodes (`8.96–12.40 tok/rnd`), breaking past the `15.65 tok/s` single-token bus wall to **`104.5–137.4 tok/s` (`6.7×–9.6×`)** on `DFlash-2` and **`580.4 tok/s` (`39.4×`)** on `64`-token `"prediction"` `BurstEdit`.
