# NVIDIA RTX PRO 6000 (`96 GB`, `sm_120a`) — Qwen 4 & All-Model Benchmark Sweep

One dedicated on-demand `1× NVIDIA RTX PRO 6000 Blackwell Server Edition`
(`97,887 MiB` GDDR7, CC `12.0` / `sm_120a`, `188` SMs, `600 W` limit, driver
`595.112.13`, CUDA `13.2`, Ubuntu 24.04, 36 vCPU, ~1 TB RAM) rented via
`vastai` for one session. Every model was benchmarked with `lunatic-local`
0.5.11 `cuda`-only binaries (`CUDA_ARCHS=sm_120a,sm_86`, zero `cuBLAS` /
`NCCL` / `libcudart` linkage) with `temperature = 0`, one model loaded at a
time. HTTP probes used `reasoning_effort: "none"`, 256 output tokens, 2
trials, and include prompt processing, HTTP and tokenization in `e2e`
throughput; `dec` is the post-first-token rate. Measurements are single-run
medians from this session, not paired 5-trial AB/BA comparisons.

Existing RTX PRO 6000 benchmarks for **Muse Glimmer 1.5 30B** and
**Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`)** remain in
[`2026-12-19-glimmer-rtxpro6000-benchmarks.md`](./2026-12-19-glimmer-rtxpro6000-benchmarks.md)
and
[`2026-12-18-nemochonk-rtxpro6000-benchmarks.md`](./2026-12-18-nemochonk-rtxpro6000-benchmarks.md).

---

## 1. Qwen4-35B-A3B (`qwen4exp`)

### 1.1 Native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`

- Load: ~12–17 s, `22.73 GiB` VRAM at `--ctx 32768`, `experts=nvfp4(native)`, `kv=fp8`.
- Greedy parity (`perf_qwen4_cuda --verify-parity`): **3/3 exact** (math/code/prose, 64 tokens).
- Decode (`perf_qwen4_cuda --iters 128`, `ctx 32768`):

| Workload | Decode tok/s | TTFT | Acceptance |
|---|---:|---:|---|
| Code (Python LRU) | **469.8** | 21.8 ms | 95/186 (51.1%), 3.79 tok/rnd |
| Structured JSON | **738.6** | 21.2 ms | 110/178 (61.8%), 7.11 tok/rnd |
| Prose | **248.9** | 19.2 ms | 54/227 (23.8%), 1.74 tok/rnd |

- Prefill and long context (`perf_qwen4_cuda`):

| Workload | Result |
|---|---:|
| `pp512` | 8,301.9 tok/s |
| `pp4096` | 13,584.6 tok/s |
| `pp16384` | 12,269.3 tok/s |
| `pp32768` | 11,626.2 tok/s |
| `pp131072` | 9,325.5 tok/s (14.06 s) |
| NIAH 64K | **PASS** (`739184`) · prefill 10,315.4 tok/s · decode 110.9 tok/s |
| NIAH 128K | **PASS** (`739184`) · prefill 9,138.3 tok/s (14.01 s) · decode 107.7 tok/s |

- Live HTTP `/v1/chat/completions` SSE (`--ctx 32768`, 512 output tokens, 3 trials):

| Task | E2E tok/s (min–max) | Decode tok/s | TTFT |
|---|---:|---:|---:|
| Code | **433.0–505.1** | 441.5–516.2 | 23.8–25.1 ms |
| Structured JSON | **521.0–582.8** | 533.5–598.4 | 24.5–25.0 ms |
| Prose | **248.3–259.2** | 250.8–261.8 | 23.1–24.6 ms |

- Surfaces checked live: `/v1/chat/completions`, `/v1/messages` (`"Tokyo"`),
  `/v1/decisions` (`can_merge=0.9897`, `action=merge`), `/v1/systemone`
  (`is_duplicate=0.9979`, `owner=billing`).
- Prefix cache: exact-repeat hit 641/641 prompt tokens (`TTFT 1 ms`). A
  multi-turn extension shorter than the 2,048-token chunk keeps only the
  chunk-boundary checkpoint (0 cached tokens for a 1.6K-token turn 1), which
  is the engine's existing `PromptCacheKeys` behavior.

### 1.2 GGUF `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` + `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`

- Load: `32.17 GiB` VRAM at `--ctx 32768` (`kv=f16`; `32.23 GiB` with default `kv=q8_0`).
- Plain `M=1`: **260.4 tok/s** (128 generated tokens).
- `DFlash-2` block-8 (`perf_qwen4 --dflash --gen 128`):

| Workload | Plain tok/s | DFlash tok/s | Speedup | Exact vs plain | Accept |
|---|---:|---:|---:|---:|---|
| Math | 259.9 | **510.0** | 1.96× | 128/128 | 59.0%, 4.92 tok/rnd |
| Python | 259.9 | **651.3** | 2.51× | 36/128 | 80.0%, 6.40 tok/rnd |
| JSON | 260.0 | **742.2** | 2.85× | 128/128 | 90.2%, 7.11 tok/rnd |

- Prefill (`--ctx 131072`): `pp4096` **14,492.6 tok/s**, `pp16384` **14,680.5 tok/s**.
- 125K NIAH + prefix cache (`--ctx 131072 --long-test 125000`, default `kv=q8_0`):
  prefill **13,180.9 tok/s** (`9.48 s`), needle `582139` **PASS**, decode 174.5 tok/s;
  Turn-2 prefix hit **125,006 / 125,053 (100.0%)**, cached TTFT **20.7 ms**,
  depth decode **264.2 tok/s**.
- Live HTTP (DFlash2, `kv=f16`, `--ctx 32768`, 256 output tokens, 2 trials):

| Task | E2E tok/s | Decode tok/s | TTFT |
|---|---:|---:|---:|
| Code | **435.1–442.8** | 455.0–461.1 | 25.1–27.9 ms |
| Structured JSON | **517.8–580.8** | 541.7–615.3 | 23.7–26.3 ms |
| Prose | **194.7–196.8** | 197.5–199.7 | 23.6–23.9 ms |

- HTTP `BurstEdit` (`"prediction"`): 661 tokens in 1.16 s (**569.3 tok/s** e2e,
  596.6 tok/s decode). Warm multi-turn turn 2: `cached_tokens=1648/1669`,
  TTFT **26.8 ms**. All chat/decisions/systemone smoke calls passed.
- Note: GGUF default `Q8_0` KV (`ctx > 8192`) differs slightly from F16 KV on
  the hardcoded llama.cpp 24-token greedy fixture (`6/24` vs `24/24`) because
  of quantization-induced greedy divergence; README PPL is effectively
  identical (`3.0530` q8 vs `3.0622` f16, `top1 76.0%` vs `77.5%`) and NIAH /
  chat pass. `QWEN4_KV_Q8=0` restores the 24/24 fixture match.

---

## 2. Other LLM Families

`perf_*` decode numbers are `tg128` with each engine's default speculative
path unless marked plain; `pp` columns are `perf_*` prefill; HTTP columns are
2-trial 256-token SSE E2E `code` / `struct` / `prose` tok/s (`reasoning_effort: none`).

| Model / Checkpoint | Quant | Decode tok/s | `pp512` / `pp4096` tok/s | VRAM | HTTP E2E code / struct / prose | Notes |
|---|---|---:|---:|---:|---|---|
| **Qwen3.5-27B** | `Qwen3.5-27B-IQ4_XS.gguf` | **98.35** (plain `m=1`) | — / **4,371.2** | 19.52 GiB @32K | **86.5 / 114.8 / 83.2** | Prefix 99.0% hit, 7.4× TTFT, parity 16/16 |
| **Qwen3.6-35B-A3B** | `UD-Q4_K_M` | **290.74** | — / **13,693.0** | 22.53 GiB @32K | **263.6 / 331.3 / 270.7** | Prefix 98.1% hit, 5.2× TTFT, parity 16/16 |
| **Qwen3.5-9B** | `Q8_0` | **164.68** (plain `m=1`) | — / **13,364.4** | 11.51 GiB @32K | **148.3 / 208.3 / 146.7** | Prefix 99.0% hit, 6.7× TTFT; prefix parity 8/16 (see findings) |
| **Flint v1.1** | `Flint-v1.1-NVFP4.gguf` | **347.41** | — / **18,063.0** | 22.76 GiB @32K | **289.8–306.0 / 322.6–324.0 / 292.4–292.5** | Prefix 99.2% hit, 5.2× TTFT, parity 16/16; BurstEdit 325.6 tok/s |
| **Inkling-2-Mini** | native HF `NVFP4`+`MXFP8`+`mtp.safetensors` | **486.27** DSpark (**181.24** plain) | — / **18,646.1** | 20.27 GiB @32K | **446.5–441.4 / 414.6–404.3 / 220.0–219.2** | 128K NIAH **PASS** (10,604.7 tok/s prefill, 21.01 GiB); **DSpark parity 1/5 (see findings)** |
| **Nemotron-3.5-Lightning-30B-A3B** | `Q4_0` + external `MTP Q4_0` | **632.51** MTP (**307–311** plain) | **13,639.6** / **14,343.0** | 19.43 GiB @8K | **339.9–354.8 / 406.3–408.4 / 326.6–337.3** | MTP parity **128/128 × 3 exact**; MTP+Burst 407–481 tok/s |
| **Nemotron-3-Nano-4B** | `Q8_0` | **275.23** | **17,940.5** / **17,886.7** | 5.34 GiB @8K | **285.2–294.3 / 358.1–376.0 / 280.3–281.0** | No MTP (dense hybrid) |
| **Nemotron-3.5-Decision-8B** | `Q4_K_M` | decision-only | — | — | `/v1/decisions` **38.7 ms** · `/v1/systemone` **42.0 ms** (median of 5) | `surfaces=["decisions","systemone"]`; chat returns HTTP 400 |

Longer-request notes:

- **Qwen3.5-27B** prefix-cache test (`2087` tokens): hit 2067 (99.0%), cold
  prefill 490.1 ms → cached 66.1 ms (**7.4×**), parity 16/16. Warm multi-turn
  HTTP hit the 1024-token chunk boundary (`cached_tokens=1024`, TTFT 173.6 ms).
- **Qwen3.6-35B-A3B** prefix test (`2087` tokens): hit 2048 (98.1%), cold
  167.3 ms → cached 32.4 ms (**5.2×**), parity 16/16. HTTP turn 2 cached 1024
  tokens, TTFT 62.2 ms.
- **Flint v1.1** prefix test (`2076` tokens): hit 2060 (99.2%), cold 147.3 ms
  → cached 28.5 ms (**5.2×**), parity 16/16. HTTP BurstEdit generated 1,386
  tokens at 325.6 tok/s E2E.
- **Inkling-2-Mini** 128K NIAH: 131,072-token prompt prefill 12.36 s
  (**10,604.7 tok/s**), decode 55.89 tok/s, long-context `tg128` **217.5 tok/s**
  (plain 102.4), VRAM 21.01 GiB. DSpark acceptance 102/156 (65.4%, 5.08 tok/rnd).
- **Nemotron Lightning** HTTP used `--draft mtp-...gguf` and `--ctx 32768`;
  `perf_nemotron` MTP parity: 3 × 128/128 exact; plain 307–311 tok/s,
  MTP+Burst 407–481 tok/s. HTTP BurstEdit 278.6 tok/s E2E.

---

## 3. ASR (CUDA)

All runs on `en_us-1852__row_000300.wav` (25.68 s, 16 kHz), 5 timed runs after
2 warmups, `--lang en`, `--device 0`; RTFx = audio seconds / wall seconds.

| Engine / Model | Quant | Median total | RTFx | VRAM | Breakdown (mel / enc / dec) |
|---|---|---:|---:|---:|---|
| **Cohere Transcribe 2.0 Nano** | `q4_1` | **30.43 ms** | **843.9×** | 446.3 MiB | 9.34 / 6.40 / 14.03 ms |
| **Cohere Transcribe 2.0 Nano** | `q8_0` | 31.84 ms | 806.6× | 625.5 MiB | 9.07 / 6.50 / 15.48 ms |
| **Cohere Transcribe 2.0 Nano** | `f16` | 40.11 ms | 640.3× | 977.4 MiB | 14.28 / 5.59 / 17.50 ms |
| **Cohere Transcribe 2.0 Full** | `q4_1` | **53.79 ms** | **477.4×** | 1,483.7 MiB | 9.12 / 18.88 / 25.04 ms |
| **Cohere Transcribe 2.0 Full** | `q8_0` | 60.11 ms | 427.2× | 2,360.0 MiB | 12.44 / 19.49 / 27.42 ms |
| **Whisper Large v3 Turbo** | `q8_0` | **50.13 ms** | **512.3×** | 1,057.8 MiB | 18.20 / 18.63 / 13.31 ms |
| **Whisper Large v3 Turbo** | `q4_1` | 47.79 ms | 537.4× | 729.3 MiB | 18.46 / 17.99 / 11.34 ms |
| **Nemotron 3.5 ASR Streaming 0.6B** | `q4_1` | **27.68 ms** | **927.6×** | 519.6 MiB | 8.64 / 8.64 / 10.41 ms |
| **Nemotron 3.5 ASR Streaming 0.6B** | `q8_0` | 28.36 ms | 905.6× | 771.6 MiB | 8.27 / 8.93 / 11.16 ms |

HTTP smoke: `POST /v1/audio/transcriptions` on Cohere Nano `q4_1` returned the
expected transcript; `GET /v1/models` advertised
`surfaces: ["audio/transcriptions"]`.

---

## 4. Findings, Coverage & Follow-ups

- **Qwen4 GGUF shared-memory race fixed:** `q4_qsa_prep` reused the RMSNorm
  reduction shared array `sm` as the Q8 KV scale staging buffer, allowing a
  fast warp to overwrite scales before slower warps finished reading `sm`.
  Split into a dedicated `sm_kv[8]` in `crates/cuda/cu/qwen4_ops.cu`.
- **Inkling-2-Mini DSpark greedy parity:** `perf_inkling --verify-parity`
  reported **1/5 exact** on this build/GPU (first mismatches at output
  1/6/3/22/25), unchanged by `--bf16 --kv-bf16`, `INK_NO_PDL`,
  `INK_NO_ADAPTIVE_SPEC`, `INK_RAW_SPEC`, `INK_NO_W16`, or L2 prefetch toggles.
  Speeds, 128K NIAH and HTTP surfaces passed, but plain-vs-DSpark greedy
  parity needs a follow-up investigation.
- **Qwen3.5-9B prefix restore parity:** the 2K prefix-cache test reported 8/16
  exact vs cold (Qwen3.5-27B and Qwen3.6-35B-A3B reported 16/16); investigate
  whether this is model quantization sensitivity or a state-restore issue.
- **Not benchmarked / not a CUDA target:** Muse Glimmer 1.5 and
  NemoChonk-Nano-95B-A7B already have RTX PRO 6000 numbers above; Hy-MT3-1.8B
  is Apple Silicon Metal only; Qwen3-TTS-12Hz CUDA kernels are deferred
  (Metal + CPU oracle only); Nemotron 3.5 Transcribe 30B-A4B runner is
  not yet implemented; Qwen3.8-Flash-Next (`~105 GB` Q4_K_M) exceeds 96 GB;
  public text Super-120B repos were gated/not evaluated; `mmproj` vision
  requests, Qwen3.5-4B/0.8B/2B and Qwen3.6-27B were not individually run.
- **Not a bug:** Qwen4 GGUF default `Q8_0` KV (`ctx > 8192`) produces slightly
  different greedy tokens from F16 KV on the llama.cpp fixture; PPL matches
  (`3.053` vs `3.062`) and chat/NIAH pass.
