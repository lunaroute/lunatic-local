# Qwen 3.5 & Qwen 3.6 (Dense + MoE + Vision) on Intel Arc B390 (`Xe3`, 32 GB UMA)

Unified Vulkan + Intel Xe2/Xe3 `8×16×16` XMX Cooperative Matrix support for **Qwen 3.5**
(`0.8B / 2B / 4B / 9B / 27B` dense `qwen35`; `35B-A3B` MoE `qwen35moe`), **Qwen 3.6**
(`27B` dense `qwen35`; `35B-A3B` MoE `qwen35moe`), and **Qwen 3.8-27B** (`qwen35`) — serving
text, `qwen3vl` vision (`mmproj-F16.gguf`), `/v1/decisions`, and `/v1/systemone` (including `box`
bounding-box grounding) from one binary with automatic `.qsc` sidecar relayout and 128K `Q8_0` KV
context on 32 GB laptops. See [`docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md`](../../docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md) for full Intel Panther Lake architecture and fix notes.

## Sampled Responses on Xe3 (2026-12-20)

The B390 now reads Qwen3.x scores from coherent host-cached memory when available. For sampling, it runs the full output head without first computing a greedy winner. A Q6_K head no longer does both screening and a second projection. Greedy decoding still uses screening. This is **single-token sampling**, not Qwen4's sampled MTP path.

Core Ultra X7 358H, 32 GB UMA, AC, Mesa ANV 26.3.1. Mean stream decode tok/s, `f9ce674` → `97a0d3d`. [Raw measurements](qwen35-qwen36-arc-b390-sampling-2026-12-20.csv) include output hashes, TTFT and wall rates. Each model used four fresh processes in baseline / candidate / candidate / baseline order (CSV suffixes F1 / F2 / F3 / F4). The earlier A / B / C / D run (`d1b7395` → `6dab0c8`) is included separately, not pooled. All 18 short workload outputs, lengths and cache counts matched across all four runs.

| GGUF | Sampled code | Sampled prose | Greedy control |
|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 25.19 → 34.10 | 25.05 → 33.95 | 36.15 → 35.92 |
| Qwen3.5-9B Q4_K_M | 15.39 → 19.09 | 15.39 → 19.13 | 20.12 → 20.10 |
| Qwen3.5-35B-A3B UD-IQ4_XS + embedded MTP | 24.94 → 33.61 | 24.89 → 33.69 | 52.00 → 52.11 |
| Qwen3.6-35B-A3B UD-IQ4_XS | 24.90 → 33.69 | 25.09 → 33.64 | 35.45 → 35.30 |
| Qwen3.6-27B IQ4_XS | 5.87 → 6.42 | 5.79 → 6.41 | 6.47 → 6.55 |
| Qwen3.8-27B UD-IQ4_XS | 6.53 → 6.84 | 6.49 → 6.89 | 6.87 → 6.89 |

For each sampled case, both paired gains (F2 − F1 and F3 − F4) exceeded the larger within-build spread. Two samples per arm are not a confidence interval. Qwen3.8 coding did not clear this threshold in the earlier run. Greedy results are controls, not a speed claim. The earlier 3.5 MoE greedy comparison was 51.10 → 47.98 tok/s, with one candidate run at 45.62; the drop did not repeat. Only the 3.5 MoE used embedded MTP for greedy in these default server runs.

### Reproduction and checks

Build `cargo build --release --locked --features vulkan -p lunatic-local --bin lunatic-local` at each revision. Serve one GGUF at a time; retain the sidecar and use the same file for all four processes. Run the candidate's benchmark script against both builds, first without `--compare` to save the baseline JSON, then with `--compare baseline.json` on subsequent runs:

```sh
target/release/lunatic-local serve "$GGUF" --host 127.0.0.1 --port 18099 --ctx 32768 --slots 1 --no-mmproj
# In a second shell, once /v1/models returns 200:
python3 scripts/bench_qwen4_b390.py --port 18099 > baseline.json
# After stopping the server, check sampled vs standalone scores on the candidate:
QWEN35_TEST_MODEL="$GGUF" cargo test --release --locked -p model --lib xe_sample_matches_standalone -- --ignored
```

The 32K setting is capacity. Requests after a 24-token warmup used 38/42 input tokens, no cached tokens, 128 sampled outputs, 96 greedy outputs, seed 42 and no reasoning. See the [stream timing definition](../qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark). The GPU test compared every f32 score after restoring a 16-token prefix with 1/7/8-token suffixes and checked the next greedy step on all six files. The older Qwen3.8 test against the separate legacy `GpuDecode` engine matched 22/24 tokens on **both** revisions; MTP vs plain matched 24/24. No tolerance was changed.

Excluded: on Qwen3.5-4B and 3.5-35B, two fresh processes running the same `d1b7395` binary differed on **both** 9,430-token prompts (`--context-file` with that revision's `crates/model/src/sample.rs` followed by `crates/vk/shaders/gemv_q8.comp`, 256 outputs each, zero cached tokens). No long-context rate or determinism claim. In a separate diagnostic build, re-running the standalone projection on the same activations matched all 254,279,680 f32 scores across 1,024 rows. That checks the output head only. The 4B `read` tool prompt returned no function-call event on either build; the tool-call control was Qwen4, not Qwen3.x.

Exact input files (SHA-256):

```text
00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4  Qwen3.5-4B-Q4_K_M.gguf
03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8  Qwen3.5-9B-Q4_K_M.gguf
7cc6ef70e7127c068518df70fb3332fe22bbf09f14361a4558d97324d15cfe05  Qwen3.5-35B-A3B-UD-IQ4_XS.gguf
649d7508507b84638732c4f52c24c8b15843c6dca2f3ff793ae07c14a67ebbb3  Qwen3.6-35B-A3B-UD-IQ4_XS.gguf
8a3365759dc1b33b52c4e7d91d5a67d5ee1418e8408aa54196f04a98da53e5dc  Qwen3.6-27B-IQ4_XS.gguf
4b194b34ecec99fdfb74caef84445ccd01c987de87d96ae8ca50dc434b4b0a38  Qwen3.8-27B-UD-IQ4_XS.gguf
```

### Native experiment (not shipped)

On the first 32 Qwen3.5-35B shared experts, two Q8_0 512×2048 projections feed SwiGLU and Q8 activation quantization, followed by a Q8_0 2048×512 projection. With synthetic activations, all six intermediate and output buffers matched bit-for-bit at M=1 and M=2. One resident list per backend, 32 chains per submit/wait, 10 warmups and 100 timed lists, four alternating trials per backend: median per-chain Vulkan / Level Zero time was **44.58 / 38.27 µs** at M=1 and **51.57 / 40.20 µs** at M=2. This isolated DP4A experiment does not include routed experts, the rest of the model or interop costs. Production remains Vulkan.

## Verified Live Intel Arc B390 Benchmarks

Measured on Intel Core Ultra X7 358H / Arc B390 iGPU (35 W PL1 laptop, 30 GiB RAM,
`ttm.pages_limit=5997757` → 23.16 GiB Vulkan heap, Mesa 26.2.5 ANV Vulkan 1.4) using
`llama.cpp/tools/mtmd/test-1.jpeg` (`640×488` JPEG → `300` vision tokens) for multimodal tests:

| Model (`arch`, GGUF) | Context Loaded | `pp512` / `pp2048` | `tg128` e2e | Text `/v1/decisions` (3 Qs, 66% cached) | Vision Chat (`test-1.jpeg`) | Vision `/v1/decisions` (2 Qs) | Vision `/v1/systemone` (`noul`+`choice`+`box`) |
|---|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** (`qwen35moe`, `UD-IQ4_XS` + `mmproj`) | `131,072` (128K) | **1,021.3 / 1,206.4 t/s** | **32.15 t/s** *(prose `Q6KP`+`gdn_f16`; **87.6** `"prediction"` BurstEdit, **73.0** JSON tool)* | **687 ms** *(229 ms/q)* | **1.18 s** *(exact OCR)* | **1.20 s** (`0.998`, NYT) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`, `UD-IQ4_XS` + `mmproj`) | `131,072` (128K) | **1,055.6 / 1,267.7 t/s** | **45.6–46.9 t/s** *(MTP M=2 + `gdn_f16` + SIMD32 + `Q6KP` + 65K `Q4_K` draft; **100.7** `"prediction"` BurstEdit)* | **697 ms** *(232 ms/q)* | **1.41 s** *(exact OCR)* | **1.17 s** (`0.998`, NYT) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.5-4B** (`qwen35`, `Q4_K_M` + `mmproj`, tied embd, `nextn=0`) | `4,096`–`131,072` | XMX | **33.70 t/s** *(`Q6KP` + `gdn_f16`, **+6.5%** vs 31.63)* | **577 ms** *(192 ms/q)* | **1.54 s** *(exact OCR)* | **947 ms** (`0.997`, NYT) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.6-27B** (`qwen35`, `IQ4_XS` + `mmproj`, 64L, `nextn=0`) | `4,096`–`32,768` | XMX *(7.8× vs legacy)* | **5.7 t/s** *(plain M=1)* | **3.52 s** *(1.17 s/q)* | **5.57 s** *(exact OCR)* | **7.95 s** (`0.999`, NYT) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** (`qwen35`, `UD-IQ4_XS` + `mmproj`, 64L, 13 UD quants) | `4,096`–`32,768` | XMX *(3.4× vs legacy)* | **6.89 t/s** *(24/24 exact vs `GpuDecode`)* | **8.04 s** *(was 27.55 s)* | exact | **28.13 s** *(was 50.37 s)* | **34.46 s** *(was 62.55 s, `box=[0.465..0.952]`)* |

### Qwen3.8-27B two-token verification on Arc B390 (2026-12-15)

Use `--n-draft 1` for the **resident** `UD-IQ4_XS` file with an embedded MTP head. The dense IQ default is still plain decoding. This flag does not add a draft head to checkpoints without one.

With [NVMe expert streaming](../../docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-arc-b390), native MTP is now planned when memory allows (`--n-draft 1` requires it; automatic MTP is omitted under pressure). The earlier Qwen3.6 Q8_0 streaming measurements used `--no-draft`. Vulkan DFlash requires a dense Wave32 model for Qwen3.x, so the Qwen4 DFlash-2 recipe does not apply to `qwen35moe`.

```sh
m=models/Qwen3.8-27B-UD-IQ4_XS.gguf
target/release/lunatic-local info "$m" --ctx 8192 --slots 1
target/release/lunatic-local serve "$m" --host 127.0.0.1 --ctx 8192 --no-mmproj --n-draft 1
```

The previous two-token verifier dispatched independent reads for each dense IQ matrix. The Xe path now processes both activation vectors in the same weight sweep. The local sidecar contains about 8.06 GB of dense IQ4_XS and 1.91 GB of IQ3_S / IQ3_XXS matrices. These are stored sizes, not measured DRAM traffic.

| Path | Prose tok/s | Python tok/s |
|---|---:|---:|
| Plain (no suffix or MTP) | 7.32 | 7.32 |
| Previous MTP | 7.63–7.75 | 7.95–7.97 |
| Shared IQ4_XS only | 10.91–10.94 | 11.23–11.26 |
| Shared IQ4_XS + IQ3 | 12.29–12.30 | 12.64–12.68 |

Two runs per MTP path, one plain reference. Loopback SSE, temperature 0, reasoning disabled, 64 tokens after a warmup request. Rates use 63 intervals from first to last content delta. All decoded texts matched per prompt. Prompts: `Write a detailed 300 word explanation of tides and the lunar cycle for a science class.` and `Write Python code for a stable merge sort and include examples and unit tests.`

The live `qwen35_dense_27b_parity_and_xmx_prefill` test reported MTP vs plain **24/24** on both builds. Its separate XMX vs legacy GpuDecode assertion fails at **22/24** on both the unmodified checkout and this build. Do not treat these measurements as cross-engine bit parity.

### Interleaved A-B-B-A Decode Optimization Results (Arc B390)

| Model & Workload | Baseline (`A` avg) | Optimized (`B` avg) | Speedup | Parity |
|---|---:|---:|---:|---|
| **Qwen3.5-4B** (`Q6KP` screened exact `lm_head`) | `31.63 t/s` | **`33.48 t/s`** | **+5.9%** (`-1.75 ms/tok`) | 128/128 bit-identical |
| **Qwen3.5-35B-A3B-MTP** prose (`Q6KP` + 65K `Q4_K` draft + KV-only sync) | `40.81 t/s` *(37.5 pre-KV-only)* | **`44.05 t/s`** | **+8.0%** (**+17.5%** vs pre-branch) | 128/128 bit-identical |
| **Qwen3.6-35B-A3B** `fresh_prose` (`128 tok`) | `30.90 t/s` | **`32.15 t/s`** | **+4.0%** *(0% suffix drag)* | 100% bit-identical |
| **Qwen3.6-35B-A3B** `code_edit` (`256 tok`, raw SAM + cursor lock-on) | `30.30 t/s` | **`41.30 t/s`** | **1.36×** | 100% bit-identical |
| **Qwen3.6-35B-A3B** `json_tool` (`256 tok`, JSON-escaped Shadow SAM) | `30.15 t/s` | **`73.00 t/s`** | **2.42×** | 100% bit-identical |
| **Qwen3.6-35B-A3B** OpenAI `"prediction"` `BurstEdit` (`134 tok`) | `31.46 t/s` | **`87.59 t/s`** *(74.41 wall)* | **2.78×** | 100% bit-identical |
| **Qwen3.5-35B-A3B-MTP** OpenAI `"prediction"` `BurstEdit` (`129 tok`) | `45.58 t/s` | **`100.73 t/s`** *(83.04–89.91 wall)* | **2.21×** | 100% bit-identical |

### Context-Length Sweep (`512 → 64K`, `ctx=131072`, `gdn_f16` + `Q8_0` KV + SIMD32)

Measured end-to-end via HTTP SSE (`--ctx 131072 --no-mmproj`, `main @ 99a6532`) on Intel Arc B390 (35 W PL1 laptop):

| Prompt Depth | `Qwen3.5-35B-A3B-MTP` `pp` / TTFT | `Qwen3.5-35B-A3B-MTP` `tg` / NIAH | `Qwen3.6-35B-A3B` `pp` / TTFT | `Qwen3.6-35B-A3B` `tg` / NIAH |
|---|---:|---:|---:|---:|
| **`503` tok (`512`)** | **`1,040.6 t/s`** (`0.48 s`) | **`45.58 t/s`** (`PASS`) | **`956.3 t/s`** (`0.53 s`) | **`31.46 t/s`** (`PASS`) |
| **`2,057` tok (`2K`)** | **`1,267.7 t/s`** (`1.62 s`) | **`46.91 t/s`** (`PASS`) | **`1,135.7 t/s`** (`1.81 s`) | **`30.95 t/s`** (`PASS`) |
| **`8,289` tok (`8K`)** | **`1,207.9 t/s`** (`6.86 s`) | **`42.11 t/s`** (`PASS`) | **`1,073.5 t/s`** (`7.72 s`) | **`29.01 t/s`** (`PASS`) |
| **`16,616` tok (`16K`)** | **`1,038.1 t/s`** (`16.01 s`) | **`39.06 t/s`** (`PASS`) | **`901.2 t/s`** (`18.44 s`) | **`26.81 t/s`** (`PASS`) |
| **`33,221` tok (`32K`)** | **`781.9 t/s`** (`42.49 s`) | **`34.76 t/s`** (`PASS`) | **`645.4 t/s`** (`51.48 s`) | **`23.21 t/s`** (`PASS`) |
| **`66,472` tok (`64K`)** | **`462.7 t/s`** (`143.66 s`) | **`25.98 t/s`** (`PASS`) | **`400.7 t/s`** (`165.91 s`) | **`18.45 t/s`** (`PASS`) |

*Note on `Qwen3.8-Flash-Next` (`qwen4exp`, 512 experts): its non-PLE GPU weights are 64.9 GB in `UD-IQ4_XS` (plus 28.8 GB Engram), which exceeds a 32 GB UMA laptop's 23.16 GiB Vulkan heap.*

## Dense NVFP4 on Arc B390 (verified 2026-12-28)

The dense `NVFP4` GGUFs run on the same Vulkan engine with no kernel change: decode
`gemv_nvfp4_id.comp` (subgroup-32 pipe), prefill `qwen4_mm.comp` `FMT 7` (`Q4_MM_NVFP4`) with the
`.scale` companion as `aux_in`, and the F16 `F8_E4M3 -> Q8_0` sidecar fold.

```bash
hf download FreedomAISVR/Qwen3.5-4B-MTP-NVFP4-GGUF qwen35-4b-mtp-nvfp4.gguf \
  --local-dir models/qwen35-4b-nvfp4
hf download FreedomAISVR/Qwen3.5-9B-MTP-NVFP4-GGUF qwen35-9b-mtp-nvfp4.gguf \
  --local-dir models/qwen35-9b-mtp-nvfp4
hf download ggml-org/Qwen3.8-27B-GGUF Qwen3.8-27B-NVFP4.gguf mtp-Qwen3.8-27B-Q8_0.gguf \
  --local-dir models/qwen3.8-27b-nvfp4
./target/release/lunatic-local info models/qwen3.8-27b-nvfp4/Qwen3.8-27B-NVFP4.gguf --ctx 4096
./target/release/lunatic-local serve models/qwen3.8-27b-nvfp4/Qwen3.8-27B-NVFP4.gguf \
  --host 127.0.0.1 --port 18080 --ctx 4096
```

| Checkpoint (`ctx 4096`, `temperature: 0`) | Memory | Prefill (494 tok) | Decode (greedy) | Notes |
|---|---:|---:|---:|---|
| `qwen35-4b-mtp-nvfp4.gguf` (`Qwen3.5-4B`, inline MTP) | `2.51` w / `3.18` GiB (`mtp` line: Q4_K draft head `0.09 GiB`) | `566 ms` = **`1,101 tok/s`** (623 tok) | default `22.8 ms/tok` = **`43.9 tok/s`**; `--no-draft` `29.3 ms/tok` = `34.1 tok/s` (inline MTP `1.29×`) | coherent ("Paris", thinking prose on the long prompt) |
| `qwen35-9b-mtp-nvfp4.gguf` (`Qwen3.5-9B`, inline MTP) | `5.07` w / `5.73` GiB | `837 ms` = `590 tok/s` | `~47 ms/tok` = **`21.2 tok/s`** (default / `--no-draft` / `--n-draft 1` = `47.2 / 47.3 / 47.1 ms/tok`) | greedy text identical with and without MTP; llama.cpp refuses the file (no `.scale`) |
| `Qwen3.8-27B-NVFP4.gguf` (mixed `F8_E4M3` + `NVFP4`, `.scale`) | `17.66` w / `18.53` GiB | `3.30 s` = `150 tok/s` (882 tok in `4.93 s` = `179 tok/s`) | `--no-draft`: `~189 ms/tok` = **`5.3 tok/s`** (`101 GB/s`, 99% of the ceiling); **with the `mtp-Qwen3.8-27B-Q8_0.gguf` donor: `113 ms/tok` = `8.8 tok/s` (colors) / `95.6 ms/tok` = `10.5 tok/s` (counting, 100% draft accept)** — same-session `--no-draft` `183` / `179 ms/tok` | external donor `mtp-*.gguf` auto-discovered; greedy text identical with and without MTP |

- **Oracle:** `build-vulkan/bin/llama-server` (llama.cpp Vulkan `b50-e339c7d`, raw `/completion`,
  `temperature: 0`). On the 27B NVFP4 the greedy text is byte-identical to ours on two prompts:
  `'The capital of France is'` → `' Paris.\nThe capital of Germany is Berlin.\nThe capital of Italy is Rome.\nThe'`
  and the ChatML prompt → `"The capital of France is **Paris**."`. `llama-cli -st -p` is not a raw
  oracle for this model (it wraps the prompt in the chat template and emits a `<think>` monologue).
- The `FreedomAISVR` 9B file has no `.scale` companions (implicit 1.0); llama.cpp refuses it
  ("tensor … of type nvfp4 requires a weight scale"), our engine applies `1.0` and answers
  coherently, matching the same model's `Q4_K_M` (which our engine and llama.cpp agree on
  token-for-token).
- **vs `llama.cpp` Vulkan** (`build-vulkan/bin/llama-server`, `b50-e339c7d`, same GGUF and GPU, raw `/completion`, `temperature: 0`, `ctx 4096`; 494-token prompt for prefill, 64 greedy tokens for decode):

| Model / engine | Prefill (494 tok) | Decode (greedy) |
|---|---:|---:|
| `Qwen3.8-27B-NVFP4` — lunatic-local | `3.30 s` = `150 tok/s` | **`189 ms/tok` = `5.3 tok/s`** |
| `Qwen3.8-27B-NVFP4` — llama.cpp | `2.66 s` = `186 tok/s` | `201 ms/tok` = `5.0 tok/s` |
| `Qwen3.5-9B-Q4_K_M` — lunatic-local | `0.88 s` = `560 tok/s` | **`50.6 ms/tok` = `19.8 tok/s`** |
| `Qwen3.5-9B-Q4_K_M` — llama.cpp | `0.98 s` = `502 tok/s` | `57.2 ms/tok` = `17.5 tok/s` |
| `Qwen3.5-9B-MTP-NVFP4` — lunatic-local | `0.84–0.97 s` = `508–590 tok/s` | `47.1–47.3 ms/tok` = `21.1–21.2 tok/s` |

  lunatic-local wins the 9B `Q4_K_M` (`+13%` decode, `+11%` prefill) and the 27B decode (`+7%`); llama.cpp wins the 27B prefill (`+24%`, bigger tiles). Inline MTP on the 9B NVFP4 is speed-neutral on the Arc (`--n-draft 1` `47.1` vs default `47.2 ms/tok`) — a dense model streams its weights per trunk step either way.
- The 27B decodes at the iGPU's memory-bandwidth ceiling: a dense 27B streams its 17.66 GiB of
  weights per token (18.97 GB ÷ 0.188 s ≈ 101 GB/s of the 102 GB/s ceiling), so `5.3 tok/s` plain
  is the hardware limit here, not an engine shortfall. The 9B's inline MTP is speed-neutral on the
  Arc (`--n-draft 1` `47.1` vs default `47.2 ms/tok`).
- An 882-token prompt (7 chunks of 128) prefills coherently with no device reset; `catalog` /
  `probe` list the dense `NVFP4` rows for `intel-arc`.
- **`/v1/systemone` on the 9B NVFP4** (`noul` + `choice` + `score` over one ticket state):
  `0.64 s` cold, **`0.33 s`** repeat with prefix reuse, identical answers
  (`is_duplicate 0.993579`, `owner billing 0.99861`, `urgency score 1.993087`).
- **External MTP donor (27B):** with `mtp-Qwen3.8-27B-Q8_0.gguf` beside the model, the engine
  auto-discovers it (`lunatic-local: external MTP loaded (blk.64)` after a one-time `.qsc` build of
  the donor, `0.42 GiB` of VRAM for its 15 `blk.64.*` block tensors — the donor's `token_embd`/`output`
  are never uploaded — plus the `65,536`-row Q4_K draft LM head copy `0.18 GiB` from the trunk
  `output.weight`; `info` folds both into `weights` and prints an `mtp` line, `--ctx 4096`:
  `18.53 → 19.13 GiB` total, `--no-draft` stays `18.53`) and `serve` enables MTP in automatic mode;
  `--no-draft` turns it off. Dense NVFP4 verify at `m = 2 / 4` reads the weights once
  (`gemv_nvfp4_id` `M = 1` + `EXTRA_ROWS`, the same trick Flint's Vulkan verify uses): with it the
  verify step is `186 ms` vs `285 ms` before, 100% draft acceptance (`LUNATIC_SPEC_PROFILE=1`), and
  decode of the 27B goes from `5.5-5.6` to `8.8-10.5 tok/s` (`1.62x` on the 3-activities prompt,
  `1.84x` on the counting prompt where the single draft token was accepted 100% of the time; the
  worst case at 0% acceptance is the 7 ms draft + 186 ms verify = `193 ms/tok`, ~5% slower than
  `--no-draft`). Donors are tried in sorted order (header-matching `*mtp*.gguf` candidates): one
  that fails to open, is not a dense FFN block (`blk.{mi}.ffn_gate.weight` missing) or cannot be
  sidecar-packed logs one warning and the next candidate is tried (verified: a bogus
  `mtp-a-bogus.gguf` was skipped and `mtp-z-good.gguf` loaded, `external MTP loaded (blk.64)`);
  with no usable donor the model runs plain `M=1`. External donors are Linux Vulkan only — the
  Metal path is unchanged.
- Not wired on Vulkan:
  MoE `NVFP4` (`gemm_nvfp4_moe.comp` has no Intel XMX branch).

## Quick Start

### 1. Build (Vulkan)

```bash
cargo build --release --bin lunatic-local
```

### 2. Serve Dense or MoE with Auto-Detected Vision (`mmproj`)

Place `mmproj-F16.gguf` alongside the model GGUF (or pass `--mmproj <path>`; disable with
`--no-mmproj`). The first launch builds the `.qsc` sidecar once automatically (`mmproj` loads
directly from GGUF with no sidecar).

```bash
# Qwen3.6-35B-A3B or Qwen3.5-35B-A3B-MTP @ 128K context + Vision on 32 GB UMA
./target/release/lunatic-local serve models/Qwen3.5-35B-A3B-MTP/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 131072 --port 8080

# Qwen3.6-27B or Qwen3.5-4B dense + Vision
./target/release/lunatic-local serve models/Qwen3.6-27B/Qwen3.6-27B-IQ4_XS.gguf \
  --ctx 8192 --port 8080

# Disable MTP or Vision explicitly if desired
./target/release/lunatic-local serve --no-mmproj --no-draft models/Qwen3.5-35B-A3B-MTP/Qwen3.5-35B-A3B-UD-IQ4_XS.gguf \
  --ctx 32768 --port 8080
```

Verify loaded capabilities (`"vision": true` when `mmproj` is active):

```bash
curl -s http://127.0.0.1:8080/v1/models
```

### 3. Query Regular Chat & Vision Endpoints

```bash
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)

# OpenAI /v1/chat/completions (image + text; works with "stream": true too)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMG_B64\"}},{\"type\":\"text\",\"text\":\"/no_think What newspaper and headline appear in this photo?\"}]}],\"max_tokens\":96,\"temperature\":0.0}"

# Anthropic /v1/messages (base64 image block)
curl -s http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d "{\"max_tokens\":96,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image\",\"source\":{\"type\":\"base64\",\"media_type\":\"image/jpeg\",\"data\":\"$IMG_B64\"}},{\"type\":\"text\",\"text\":\"What is the main headline?\"}]}]}"
```

### 4. Query Decision Endpoints (`/v1/decisions` & `/v1/systemone`) on Text or Images

Both decision endpoints reuse the already-loaded model (0 extra weight GiB, 66% shared-state KV
prefix cache hit across multi-question text requests) and automatically run vision decisions when
`mmproj` is loaded:

```bash
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)

# OpenAI Decisions /v1/decisions on an image
curl -s http://127.0.0.1:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"data:image/jpeg;base64,$IMG_B64\"},{\"type\":\"input_text\",\"text\":\"Inspect this image.\"}]}],\"questions\":[{\"type\":\"predicate\",\"name\":\"mentions_moon\",\"instructions\":\"Does the headline mention the moon?\"},{\"type\":\"choice\",\"name\":\"paper\",\"instructions\":\"Which newspaper?\",\"choices\":[{\"value\":\"The New York Times\"},{\"value\":\"USA Today\"}]}]}"

# TypeSafe Jev / System One /v1/systemone on an image (noul + choice + bounding box)
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -d "{\"state\":\"Inspect photo1.\",\"assets\":{\"photo1\":{\"data_base64\":\"$IMG_B64\"}},\"questions\":{\"is_newspaper\":{\"type\":\"noul\",\"instructions\":\"Is this a newspaper front page?\"},\"topic\":{\"type\":\"choice\",\"instructions\":\"Historic event?\",\"criteria\":{\"moon_landing\":\"Apollo 11 moon landing\",\"world_cup\":\"FIFA World Cup\"}},\"astronaut_box\":{\"type\":\"box\",\"instructions\":\"the photograph of the astronaut on the moon\"}}}"
```

## Architecture Highlights

- **Unified `Qwen35Gpu` (`crates/model/src/{qwen35,qwen35_gpu,qwen35_prefill}.rs`):** Single engine
  covering `qwen35` dense and `qwen35moe` MoE across GQA ratios `4:1 / 6:1 / 8:1 / 16:1`, GDN head
  counts `16/16 .. 16/64`, tied embeddings (`0.8B–4B`), optional MTP (`nextn_layers ∈ {0, 1}`),
  both split (`ffn_gate_exps`/`ffn_up_exps`) and fused (`ffn_gate_up_exps`) MoE layouts, and full
  Unsloth Dynamic quant coverage (`IQ4_XS`, `IQ3_S`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, plus
  zero-VRAM `gemv.comp` fallback for exotic dense UD tensors).
- **XMX Vision (`crates/model/src/vision.rs`, `vit_fa_xmx.comp`, `vit_ops.comp`):** `8×16×16` XMX
  Cooperative Matrix patch conv, projections, and bidirectional FlashAttention-2 (`~180–222 ms` per
  image) with 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`) and offset-adjusted decode.
- **Zero-VRAM Decode & Burst Optimizations:**
  - Planar `Q6KP` (`hi4 + lo2`, CPU-parallel repack on load -> `0.00 GiB` extra VRAM) screened exact
    `lm_head` (`1.44×` faster LM head; disable via `LUNATIC_NO_Q6KP=1`).
  - Truncated `65,536`-row `Q4_K` MTP draft head (`QWEN35_MTP_VOCAB`, pinning special tokens
    `248,044..248,320`) + `cmd_mtp_kv_only` catch-up skipping MTP attention/FFN/LM head on accepted
    rounds (`37.5 → 44.05 t/s` on `Qwen3.5-35B-A3B-MTP`).
  - **FP16 GDN recurrent state (`gdn_f16`)**: Halves GDN state bandwidth & VRAM (`QWEN35_GDN_F32=1` opts out to FP32).
  - Confidence-gated shadow-view `SuffixDrafter` + OpenAI `"prediction"` `BurstEdit` (`W <= 16` XMX prefill + `Q6KP` `M=4` burst verify with exact backup-and-commit rollback; JSON-escaped & diff-prefixed shadow views; disable via `LUNATIC_SUFFIX=0`).
- **UMA Stability:** Auto-enables `Q8_0` KV cache (`ctx > 8192`, MoE, or `n_embd >= 4096`) and caps
  27B dense prefill chunks to `128` tokens so every Vulkan submit stays safely below Linux `xe` DRM
  job timeouts.
- **Prefill `SWAP_GRID` on Intel Xe:** dense `qwen4_mm` prefill GEMMs in `Qwen35Prefill` dispatch
  token-tile-major (grid `(token tiles, row tiles)`) on `coop_mat_i8_xmx`, so one weight block stays
  in L2 across its N tiles (`LUNATIC_PREFILL_SWAP=0` opts out; same trick as the Glimmer prefill
  grid swap). Kernel A/B (`qwen4_mm` F16 128×128, `qwen4_mm_f16_swap_bench`, bit-identical):
  `5120×6656×483` 5.64–5.91 → 3.85–3.87 ms (**1.45–1.54×**), `5120×6656×256` 2.72–2.80 → 2.21–2.66 ms
  (1.05–1.23×), `19968×6656×512` 13.39–13.62 → 11.99–13.06 ms (1.04–1.12×), `6656×19968×512`
  13.84–13.91 → 13.53–13.62 ms (1.02×). End to end
  (`--no-draft`, fresh ~800-token prompt, A–B–A–B): `Qwen3.5-4B-MTP-NVFP4` (1024-token chunks)
  0.41–0.48 s vs 0.43–0.52 s (**~5–8 % faster**, identical greedy text); `Qwen3.8-27B-NVFP4` is
  unchanged because its 128-token chunks are a single 128-token tile (swap is a no-op there).

## Dense prefill on int8 XMX (`gemm_kq_xmx`, verified 2026-12-31)

`Qwen35Prefill` ran every dense GEMM through F16 `qwen4_mm` (8×16×16 XMX). On Intel Xe
(`coop_mat_i8_xmx`) dense projections whose weights are Q4_K / Q5_K / Q6_K / Q8_0 / IQ4_XS now
quantize the activation to per-32-block int8 (`VIT_OP_QUANT_Q8`, plus a `PF_OP_F32_TO_F16` pack
for the two F16-output GDN conv projections) and dispatch `gemm_kq_xmx` / `gemm_kq_q6k_xmx`
(t64 / t128 above 64 tokens, token-tile-major grid); NVFP4 / F16 / exotic dense weights stay on
`qwen4_mm` (`LUNATIC_DENSE_Q8=0` opts out).

- Kernel A/B (`dense_prefill_q4k_int8_vs_f16_bench`, alternating rounds): int8 wins on all 9 dense
  Qwen3.5-4B / 9B / 3.8-27B shapes: `17408×5120×128` 5.36 → 2.08 ms (**2.58×**), `5120×17408×128`
  3.92 → 2.12 (1.85×), `5120×5120×128` 1.17 → 0.77 (1.53×), `17408×5120×256` 5.56 → 2.77 (2.01×),
  `12288×4096×512` 5.52 → 3.72 (1.49×), `4096×12288×512` 9.30 → 5.01 (1.86×), `9216×2560×1024`
  6.72 → 4.76 (1.41×), `2560×9216×1024` 9.86 → 6.82 (1.45×), `2560×2560×1024` 2.74 → 2.42 (1.13×);
  max rel diff vs F16 `3.4–4.4e-3` (Q8 activation quantization).
- End to end (`serve --ctx 2048/4096`, fresh prompts, `max_tokens: 1`, A–B–B–A with server
  restarts): `Qwen3.5-4B-Q4_K_M` (~464 tok) 474/473 → **347/348 ms (1.36×)**; `Qwen3.5-9B-Q4_K_M`
  (~464 tok, 128-token chunks) 1027/984 → **707/642 ms (1.45–1.53×)**;
  `Qwen3.8-27B-UD-IQ4_XS` (342 tok, 128-token chunks) 3,486/3,397 → **1,867/1,740 ms
  (1.87–1.95×)**.
- Numerics: 3 of 4 64-token greedy prompts byte-identical to the F16 path, one diverged after 141
  common chars (near-tie under ~1e-2 logit noise). Tests adjusted for the W8A8 noise on Xe:
  `all_engines_batch_parity` dense Qwen35 seq tolerance 2e-2 (was 5e-3); the `moe_nvfp4_vk`
  batched snapshot test keeps its exact snapshot == in-memory checks and skips the cold-token
  check on Xe (the toy's F8_E4M3→Q8_0 dense weights now run the int8 path).

## MoE NVFP4 on Arc B390 (verified 2026-12-29)

`Qwen3.5/3.6` MoE and `Qwen4` NVFP4 GGUF support (#295) runs on Intel Arc XMX too: the NVFP4 expert
prefill uses `qwen4_moe_mm`'s XMX `8×16×16` branch and decode the int8 `gemv_nvfp4_id` kernel, with
`qwen4_pf_ops` feeding BF16 SwiGLU intermediates.

```bash
hf download FreedomAISVR/Qwen3.6-35B-A3B-NVFP4-GGUF qwen3.6-35b-a3b-nvfp4.gguf \
  --local-dir models/qwen36-35b-a3b-nvfp4-fai
./target/release/lunatic-local serve models/qwen36-35b-a3b-nvfp4-fai/qwen3.6-35b-a3b-nvfp4.gguf \
  --host 127.0.0.1 --port 18080 --ctx 4096
```

Measured on the 31 GiB laptop (`--ctx 4096`, warm, greedy; `--no-draft` unless noted):

| Model (weights, layout) | Plan | 623-tok prefill | decode (32 tok, warm) |
|---|---:|---:|---:|
| `FreedomAISVR` `qwen3.6-35b-a3b-nvfp4.gguf` (18.35 GiB; 431 NVFP4 + 1 Q6_K + F32, **no `.scale` companions**) | resident (`non-pool 19,890 MiB` vs `safe budget 20,275 MiB`) | **1,063 tok/s** (`first_ms 586`) | **76.9 tok/s** (`13.0 ms/tok`; inline MTP default 77.4) |
| `Qwen3.6-35B-A3B-UD-IQ4_XS.gguf` (17.12 GiB, baseline) | resident | 984 tok/s (`first_ms 633`) | 34.4 tok/s (`29.1 ms/tok`) |

So MoE NVFP4 is ~2.2× the decode speed and ~8 % the prefill of the `UD-IQ4_XS` MoE baseline on the
Arc; answers are coherent ("the capital of France … Paris", "the fox").

**RAM-headroom fallback for the `.scale`-free file (re-verified 2026-12-31 on `main` `2cc028fb`):**
the resident plan needs `non-pool 19,890 MiB` against the planner's safe budget, which shrinks with
free RAM (`safe budget 18,525 MiB` with ~21 GiB available). The planner then selects
`vulkan (qwen35moe+moe-stream)` and builds a `19.4 GB` `.moe.qsc` bundle and `.moe.prof` beside the
GGUF on first load: 654-token prompt TTFT `715 / 819 / 905 ms` (~720–915 tok/s prefill) and
`29–34 tok/s` over 32 reasoning tokens (`gen=32`, `finish=length`). Close other apps to get the
resident `1,063 / 76.9` numbers above.

**The `.scale`-companion NVFP4 GGUF (`knoopx/Qwen3.6-35B-A3B-NVFP4-GGUF`, 20.95 GiB file, 280 NVFP4
tensors each with a `.scale`, 120 of them per-expert F32 `[256]`) does not fit resident on a 23 GiB
heap** (`--moe-stream off`: *"MoE needs 23506489088 bytes, 20518640026 available"*), so it runs via
**NVMe MoE streaming** (`--moe-stream auto`, `vulkan (qwen35moe+moe-stream)`): the sidecar pins the
expert params (`pin_params = Some(true)` whenever routed experts carry `.scale` companions, so the
streamed id word `slot_id | logical_eid << 16` carries the logical expert id the per-expert scale is
indexed by; `moe-stream: 14676393984 bytes in 4 groups, non-pool 6278 MiB`). The compact
direct-GGUF layout (`LUNATIC_MOE_DIRECT_GGUF=1` / short-disk `--moe-stream on`) cannot pin expert
params, so it is refused up front with an actionable message instead of building a sidecar that
fails at load; auto-selection falls back to the bundled `.moe.qsc` (which then reports its real
disk requirement if the disk really is short). Measured streamed:
624-token prefill **`755 tok/s`** (`first_ms 827`), decode **`18.4 tok/s`** (54.4 ms/tok; NVMe
expert reads per token) — coherent ("the fox", "Paris"). Resident `.scale`-free file above stays
the fast path (`76.9 tok/s`).
