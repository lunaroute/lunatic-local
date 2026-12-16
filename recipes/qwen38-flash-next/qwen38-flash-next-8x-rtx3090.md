# Qwen3.8-Flash-Next (`Q8_0`, 180B / 6B Active) on `8×` RTX 3090 (`256K` Context, Zero `cuBLAS` / Zero `NCCL`)

Native portable CUDA (`sm_86` + `sm_120a`) hybrid **Pipeline-Parallel × Tensor-Parallel (`PP=4 × TP=2`)** recipe for `unsloth/Qwen3.8-Flash-Next-GGUF` (`Q8_0`, `qwen4exp`) with full **256K (`262,144`)** context window on **8× NVIDIA RTX 3090 (24 GB, 192 GB total VRAM)** over PCIe (no NVLink or P2P BAR required).

---

## 1. Architecture & Memory Budget (`8×` RTX 3090, `PP=4 × TP=2`)

| Component | `Qwen3.8-Flash-Next Q8_0` Spec | Per-GPU Footprint (`PP=4 × TP=2`) |
|---|---|---|
| **Layers** | `48` trunk (`36` GDN + `12` Sparse-QSA, interval 4) | `12` layers/stage (`9` GDN + `3` QSA) |
| **Hidden / Hyper-Connections** | `n_embd = 2560`, `hc_mult = 4` (`hc_dim = 10240`), `hc_low_rank = 320` | Replicated norms + `Q8_0` fused `lr=320` HC kernels |
| **GDN Linear Attention** | `n_k = 16`, `n_v = 48`, `d_state = 128` (`conv_dim = 10240`) | `8` K / `24` V heads/GPU (`70.8 MiB` state @ `5` ring slots) |
| **Sparse-QSA Attention** | `24` Q / `2` KV heads (`gqa_rep = 12`), `hd = 256`, `idx = 4×128`, `top_k = 2048` | `12` Q / `1` KV head/GPU (`428 MiB` `Q8_0` KV + `50 MiB` idx pool @ `256K`!) |
| **MoE Experts** | `512` routed (`top_k = 10`, `inter = 640`) + `1` shared (`640`), `Q8_0` | `inter = 320`/GPU (`15.36 GiB` trunk/card) |
| **Layer-2 PLE Engram** | `16` heads × `160` dim (`2560`), `50.7 GiB` (`Q8_0`) | **Mode A (`HostPread`):** `0 GiB` VRAM (RAM-cached)<br>**Mode B (`VramSharded` `PpPleComm`):** `2` heads/GPU = `6.33 GiB/card` |
| **Output Head + External MTP** | `vocab = 248,320` (`0.32 GiB`/rank) + `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` (`1.29 GiB`/rank) | Stage 3 only (auto-discovered next to model!) |

### Two Verified `256K` Deployment Modes on `8×` RTX 3090 (192 GiB VRAM)

| Mode | Flags | Peak VRAM / Card @ `256K` | Notes |
|---|---|---:|---|
| **Mode A (Recommended: Max Decode Speed w/ External MTP + 256K)** | `--pp 4 --tp 2 --ctx 262144 --ple-cpu` | **~16.5–18.5 GiB** | Loads full `Q8_0` trunk (`124.6 GiB`) + external `Q8_0` MTP (`2.56 GiB`) + `256K` `Q8_0` KV (`0.54 GiB`) in VRAM; Layer-2 PLE runs from host RAM page cache via 16-worker `HostPread` + 512 MiB BF16 cache (`~30 µs/step`, `<0.3%` overhead). **6+ GiB/card headroom** (scales to `512K` context!). |
| **Mode B (100% All-VRAM Zero-I/O Distributed PLE)** | `--pp 4 --tp 2 --ctx 262144 --no-draft --ple-gpu` *(or with quantized `IQ4_NL`/`Q4_K` PLE + MTP)* | **~23.1–23.5 GiB** *(~20.5 GiB w/ `IQ4_NL` PLE + MTP)* | Distributes all `16` PLE heads (`2` heads/card) across all 8 GPUs via **`PpPleComm`** with a dedicated async **`ple_stream`** (zero pipeline stall!). |

> **Auto-Guard Safety:** With default `PleModePref::Auto` (no `--ple-gpu`/`--ple-cpu`), `open_pp_tp` checks Stage 3's worst-case VRAM (`trunk + output + external MTP + 256K KV + 1.5 GiB headroom`) and automatically selects `VramSharded` when all 8 GPUs fit cleanly, or `HostPread` when `Q8_0` PLE + `Q8_0` MTP + `256K` KV would exceed 24 GiB on Stage 3.

---

## 2. Quick Start Commands

### Download Checkpoint (`unsloth/Qwen3.8-Flash-Next-GGUF`, `Q8_0` + External MTP)

```bash
hf download unsloth/Qwen3.8-Flash-Next-GGUF \
  --include "Q8_0/*Q8_0-0000*-of-00006.gguf" "mtp-Qwen3.8-Flash-Next-Q8_0.gguf" \
  --local-dir ./models/Qwen3.8-Flash-Next-Q8_0
```

Place `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` in the same directory (or parent directory) as `Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf` — `lunatic-local` auto-discovers it (or pass `LUNATIC_MTP_PATH=/path/to/mtp-Qwen3.8-Flash-Next-Q8_0.gguf`).

### Serve on `6×`–`8×` RTX 3090 (`256K` Context, OpenAI / Anthropic / Responses APIs)

```bash
# Mode A (8x RTX 3090, PP=4 x TP=2): Full Q8_0 trunk + external Q8_0 MTP + 256K ctx + RAM-cached HostPread PLE
./target/release/lunatic-local serve \
  ./models/Qwen3.8-Flash-Next-Q8_0/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --pp 4 --tp 2 --ctx 262144 --chunk 1024 --ple-cpu --n-draft 3 --port 8080

# Mode A-6GPU (6x RTX 3090, PP=3 x TP=2 — MAX DECODE + 9.3K/s LONG PREFILL on 6 cards!):
# Weighted partition [16, 17, 15+MTP] + lifetime-aliased scratch fits 180B Q8_0 + external Q8_0 MTP + full 256K ctx + auto chunk=1024 in 23.22 GiB/card!
./target/release/lunatic-local serve \
  ./models/Qwen3.8-Flash-Next-Q8_0/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --pp 3 --tp 2 --ctx 262144 --ple-cpu --n-draft 3 --port 8080

# Mode A-7GPU (7x RTX 3090, PP=7 x TP=1 — MAX 250K PREFILL: 15,313 tok/s [16.33s], 20.62 GiB/card):
./target/release/lunatic-local serve \
  ./models/Qwen3.8-Flash-Next-Q8_0/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --pp 7 --tp 1 --ctx 262144 --chunk 2048 --ple-cpu --n-draft 3 --port 8080

# Mode B (8x RTX 3090, 100% All-VRAM Distributed PLE via PpPleComm, zero host PLE I/O):
./target/release/lunatic-local serve \
  ./models/Qwen3.8-Flash-Next-Q8_0/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf \
  --pp 4 --tp 2 --ctx 262144 --chunk 1024 --no-draft --ple-gpu --port 8080
```

> **PCIe Topology Pairing:** `resolve_pp_tp_devices` automatically groups GPUs sharing a PCIe switch / root complex (`PHB` pairs) into the same `TP=2` stage so high-frequency `TP=2` AllReduces stay local while low-frequency `PP` stage handoffs (`1` FP32 `res_hc` push per 12 layers) cross the root complex over lock-free 2-slot coherent Copy-Engine DMA (`PpLink`). To pin explicit PCIe pairs manually, pass `--devices 0,1,2,3,4,5,6,7` (consecutive pairs `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)` form Stages 0..3).

---

## 3. Native `sm_86` Optimizations Implemented for `Qwen3.8-Flash-Next Q8_0`

- **Hybrid `PP × TP` Native Runtime (`crates/cuda/cu/tp_comm.cu`, `crates/cuda/src/tp.rs`, `crates/cuda/src/qwen4.rs`, `crates/cuda/src/engine.rs`):**
  - Dual-ring lock-free host-mapped `PpLink`: dedicated coherent Copy-Engine `DtoH`/`HtoD` 2-slot ring (`pp_dma_wait_free`/`signal_ready`/`wait_ready`/`signal_free` with `__threadfence_system()`) for bulk prefill micro-batch pipelining, plus an independent graphed `WRITECOMBINED` ring (`pp_push_f32`/`pp_pull_f32`, `tp2_st_wt_u4`, GPU-side `state_seq`) for zero-CPU-overhead CUDA Graph decode replay.
  - Distributed all-GPU `VramSharded` PLE (`PpPleComm`, `pp_ple_scatter_bf16`/`pp_ple_pull_bf16`) with a **dedicated async `ple_stream`** pre-scattering all prefill chunks ahead of downstream stages (`+89.1%` prefill throughput on `PP=2 × TP=2` distributed `VramSharded` PLE!).
  - Single-stage MTP speculative decoding (`Stage PP-1` drafts while `Stages 0..PP-2` overlap `CommitNonLast`).
- **Exact `Qwen3.8-Flash-Next` Kernels (`STACK:0 LOCAL:0`, `0` `compute-sanitizer --tool racecheck` hazards):**
  - Vectorized `float4` `q4_hc_norm_q8_v4` / `q4_hc_combine_norm_q8_v4` generalized to `n_embd = 2560` (`640` threads/CTA) + dedicated fused `q4_hc_up_mix_q8_lr320_m{1,2,3,4,8}` for `hc_low_rank = 320`.
  - Swap-AB Tensor-Core `HMMA.16816` sparse prefill **`q4_qsa_prefill_sparse_tc_gqa12`** (`gqa_rep = 12`, `hd = 256`, `top_k = 2048`) + 384/512-thread double-buffered **`q4_qsa_decode_gqa{12,16}_part_v3`** decode kernels.
  - 512-expert / top-16 routers **`q4_router_top16_softmax`**, **`q4_router_top16_stage1`**, **`q4_router_top16_stage2`** (`36 µs` for 1024 tokens × 512 experts!).
  - `K % 64 == 0` (`inter = 640` / `320` under `TP=2`) tail support in full-rate `284 TOPS` `IMMA.16832` **`qsc_gemm_imma32_q8_128x128`** & **`qsc_moe_w2_q8_imma32`** with **direct `cp.async.cg` `Q8_0` weight staging**, **swapped L2-co-resident MoE launch grid `[n_tiles, grid_batches, 1]`**, and `O(log E)` prefix-sum binary search (`-33.8%` `moe_exps` at `m=1024`), plus specialized `Q8_0` MoE decode kernels **`qsc_moe_w13_q8_o1_16_lpt`**, **`qsc_moe_w2_q8_m1_8l`**, **`qsc_moe_w2_q8_o1_8l_lpt`**.
  - **Long-Context (`64K`–`256K`) & Decode Acceleration (see [`docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md`](../../docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md)):**
    - Lifetime-aliased `Q4Scratch` backing pools (`_d_idx_exp_pool` + `_d_phase_pool` via `ScratchSlice`) unlock automatic **`chunk = 1024`** on `6×` RTX 3090 (`23.22 GiB/card` @ `256K`) and **`chunk = 2048`** on `7×` RTX 3090 (`20.62 GiB/card`).
    - Full-rate **`142 TFLOPS` `HMMA.16816.F16.F16`** (`q4_mma_f16_acc16_m16n8k16`, `2×` GeForce `sm_86` rate vs halved-rate FP32-acc!) in BOTH **`q4_qsa_idx_score_fast_tc`** (`cp.async.cg` double-buffered `M <= 4` decode: `107.4 -> 26.6 µs/layer`, **`4.04×`** faster!) and **`q4_qsa_idx_score_tc_fp16`** (register-resident `qf[8][4]`, `100 KiB` SMEM carveout, full-128D `s_k[64][136]`, `1024` keys/CTA, coalesced 128B `st.global.cs.v4.u32`: `1,032 -> 632.6 µs/layer`, **`-38.7%`**!).
    - Fused 2-pass SMEM-cached **`q4_qsa_idx_topk_fp16`** (`-40%`, `603 -> 324–365 µs/layer`), 4×-MLP burst KV loader **`q4_warp_load_4x_kv256_h8`** (`-36.2%` `qsa_attn`), 512-thread 4-stream-parallel 4-lane/row **`q4_hc_up_mix_q8_lr320`** (`-15%` HC decode), BF16 `d_xn` + vectorized **`q4_hc_gate_mix_q8_v4`** (`-11.8%` HC prefill), and zero-sync register-resident `inter == 320` `Q8_0` **`qsc_moe_w2_q8_o1_8l_lpt`** + 2-row parallel `L2::256B` `w13`.
  - Transparent Unsloth split-tensor merging (`hc_*_down` + `hc_*_inject`, `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`), automatic `per_layer_token_embd.*` exclusion from `.qsc` sidecars (saves `50.7 GiB` disk!), and automatic external `mtp-*.gguf` discovery.

---

## 4. Verified Real-Model RTX 3090 (`sm_86`) Benchmarks (`unsloth/Qwen3.8-Flash-Next-GGUF Q8_0`)

### A. Live `unsloth/Qwen3.8-Flash-Next-Q8_0` (`180B / 6B`, `256K` Context, External `Q8_0` MTP) on `infer1`

Measured live on AMD EPYC 7262 PCIe Gen4 + NVIDIA RTX 3090 (`sm_86`, 24 GB) with `unsloth/Qwen3.8-Flash-Next-Q8_0` (`176 GiB` 6-shard GGUF + `3.9 GiB` `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, `125 GiB` `.qsc` sidecar skipping PLE):

| Workload (`ctx = 262,144`, `kv = q8_0`, `HostPread` PLE) | **`6×` RTX 3090 (`PP=3 × TP=2`, `16/17/15+MTP`, `n_draft=3`)** | **`7×` RTX 3090 (`PP=7 × TP=1`, `7×6+6+MTP`, `n_draft=3`)** |
|---|---:|---:|
| **Cold Startup Load Time** *(6/7-thread parallel loader)* | **`64–76 s`** | **`61.9–64.6 s`** *(down from `219–370 s`!)* |
| **Peak VRAM / Card (`256K` ctx + MTP)** | **`23.22 GiB`** *(auto `chunk=1024`!)* | **`20.62 GiB`** *(`chunk=2048`!)* |
| **Plain `M=1` Decode** (`perf_qwen4`, `24/24` parity) | **`117.92–118.51 tok/s`** *(8.44–8.48 ms/tok, **+46%**!)* | `81.05–85.56 tok/s` |
| **Short MTP Decode** (`perf_qwen4`, `128/128` exact parity) | **`179.77–184.85 tok/s`** *(5.41–5.56 ms/tok!)* | `127.80 tok/s` |
| **HTTP SSE `code-1024-greedy`** (`1024` gen tok) | **`226.45–228.61 tok/s`** *(74.5 ms TTFT!)* | `127.67 tok/s` |
| **HTTP SSE `prose-1024-greedy`** (`1024` gen tok) | **`193.24 tok/s`** *(72.1 ms TTFT!)* | `116.59 tok/s` |
| **HTTP SSE `prose-1024-sampled` (`temp=0.7`)** (`1024` gen tok) | **`179.85–180.00 tok/s`** *(66.8 ms TTFT!)* | `104.36 tok/s` |
| **HTTP SSE `88K` Prompt -> `512` Gen** (`88,216` prompt) | **`196.50 tok/s`** *(**9,287 t/s** pf, 9.50 s TTFT!)* | `128.92 tok/s` *(11,924+ t/s pf)* |
| **HTTP SSE `220K` Prompt -> `512` Gen** (`220,480` prompt) | **`196.10 tok/s`** *(**9,521 t/s** pf, 23.16 s TTFT!)* | `130.40 tok/s` *(12,415+ t/s pf)* |
| **`250K` NIAH (`250,000` tok) Prefill & Recall** | **`9,534.5–9,617.4 t/s`** (**`25.99–26.22 s`**, **+53.0%**!, **`582139` PASS**) | **`15,526.2 t/s`** (**`16.10 s`**, **+26.0%**!, **`582139` PASS**) |
| **`250K` NIAH Turn-2 Cached TTFT & Depth Decode** | **`63.6–66.9 ms` TTFT · `207.13 tok/s`** (`931285` PASS!) | **`84.9–86.1 ms` TTFT · `132.50–140.26 tok/s`** (`931285` PASS!) |

### B. Live Multi-GPU `PP × TP` Scaling on Real `Qwen4-35B-A3B-UD-IQ4_XS` (`125K` NIAH)

| Topology | GPUs | PLE Mode | `125K` Prefill | `125K` Wall | `125K` Depth MTP Decode | Peak VRAM / Card |
|---|---:|---|---:|---:|---:|---:|
| `PP=1 × TP=1` | 1× 3090 | `HostPread` | `4,792.6 t/s` | `26.1 s` | `176–256 t/s` | `19.0 GiB` |
| `PP=1 × TP=2` | 2× 3090 | `VramSharded` | `6,506.2 t/s` | `19.21 s` | `233.2 t/s` | `17.39 GiB` |
| `PP=2 × TP=2` (`chunk=1024`) | 4× 3090 | **`VramSharded` (`ple_stream`)** | **`11,478.9 t/s`** *(**+89.1%** vs sync PLE!)* | **`10.89 s`** | **`286.1 t/s`** *(37.6 ms TTFT)* | **`9.01 GiB`** |
| `PP=2 × TP=2` (`chunk=1024`) | 4× 3090 | `HostPread` | `11,508.7 t/s` | `10.86 s` | `277.2 t/s` | `6.33 GiB` |
| `PP=3 × TP=2` (`chunk=1024`) | 6× 3090 | `HostPread` | **`15,349.4 t/s`** *(**2.36×** vs `2×`!)* | **`8.14 s`** | **`297.6 t/s`** *(42.5 ms TTFT)* | **`4.60 GiB`** |
| `PP=4 × TP=1` (`chunk=1024`) | 4× 3090 | **`VramSharded` (`ple_stream`)** | **`17,292.3 t/s`** *(**3.61×** / `90.2%` linear!)* | **`7.23 s`** | `243.8 t/s` | `9.58 GiB` |
| `PP=4 × TP=1` (`chunk=1024`) | 4× 3090 | `HostPread` | **`17,456.7 t/s`** *(**3.64×** / `91.1%` linear!)* | **`7.16 s`** | `236.3 t/s` | `6.89 GiB` |

### C. Exact-Geometry `Qwen3.8-Flash-Next Q8_0` (`512` Experts, `top-10`, `inter=640`, `248K` Vocab, `ctx=262,144`) RTX 3090 Silicon Profile

Measured on a real `2× RTX 3090 (TP=2)` PHB pair running 4 exact-dimension layers (`3` GDN + `1` QSA = `1/12` of the 48-layer trunk, `1/3` of one `PP=4 × TP=2` stage) all the way through **`258K` (`262,144`) context** (`bench_qwen38_exact_stage_256k_profile`, `Q8_0` KV):

| Kernel / Stage Component | `m=1024` @ `0K` | `m=1024` @ `131K` | `m=1024` @ `258K` | `m=1` @ `1K` | `m=1` @ `258K` |
|---|---:|---:|---:|---:|---:|
| `gdn_mixer` (per GDN layer, `nk=8, nv=24`) | `1.182 ms` | `1.081 ms` | `1.081 ms` | `55.0 µs` | `53.9 µs` |
| `qsa_idx_score` (`4×128`, up to `64K` pool) | `0.002 ms` | `0.518 ms` | `0.999 ms` | `4.1 µs` | `31.7 µs` |
| `qsa_idx_topk` (`top_k=2048` / `512` blks) | `0.002 ms` | `0.340 ms` | `0.658 ms` | `4.1 µs` | `53.2 µs` |
| `qsa_attn` (`gqa_rep=12`, `hd=256`, `2048` tok) | `0.617 ms` | `2.230 ms` | `2.223 ms` | `19.5 µs` | `21.5 µs` |
| `moe_topk` (`512` experts, `top_k=10`) | `0.043 ms` | `0.036 ms` | `0.037 ms` | `14.3 µs` | `12.5 µs` |
| `moe_exps` (`Q8_0`, `inter=320`/rank, `top-10`) | `1.664 ms` | `2.122 ms` | `2.124 ms` | `41–55 µs` | `41–55 µs` |
| `hc_pre + hc_mid + hc_post` (`2560`, `lr=320`) | `1.096 ms` | `1.039 ms` | `1.040 ms` | `44.5 µs` | `43.0 µs` |
| `ar1_mixer + ar2_moe` (PCIe `TP=2` DMA FP8 / WC) | `0.934 ms` | `1.017 ms` | `1.013 ms` | `18.9 µs` | `17.9 µs` |
| `lm_head` (`248,320 × 2560` `Q8_0` `TP=2`) | `0.485 ms` | `0.421 ms` | `0.421 ms` | `418 µs` | `417 µs` |
| **Projected 48-Layer `8× RTX 3090 (PP=4 × TP=2)`** | **`~15,000 t/s`** | **`~13,000 t/s`** | **`~12,600 t/s`** *(~20.3s full 256K!)* | **`~93 t/s` plain**<br>**`~150–175 t/s` MTP** | **`~85.5 t/s` plain**<br>**`~135–160 t/s` MTP** |
