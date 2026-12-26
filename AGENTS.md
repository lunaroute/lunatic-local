# `lunatic-local` — Agent & Automation Guide (`AGENTS.md`)

This document is a self-contained operational guide for AI agents, tool-calling orchestrators, and automated scripts operating a `lunatic-local` release archive (`lunatic-local-vX.Y.Z-<target>.tar.gz`).

---

## 1. Package Contents & Capabilities

A `lunatic-local` release archive contains:

| File | Purpose |
|---|---|
| `lunatic-local` | Primary CLI & HTTP/1.1 inference + calibrated decision server (`/v1/models` + `/models` + `/props`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, `/v1/decisions`), plus the pure-CPU Voice ID server (`/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`). |
| `lunatic-local transcribe` / `serve <asr_dir>` | Speech CLI, JSONL worker or persistent HTTP server using a local Hugging Face checkpoint directory (Cohere Transcribe 2.0, Nemotron 3.5 ASR, Whisper) or the Nemotron 3.5 Transcribe 30B-A4B GGUF pair. |
| `lunatic-local diarize <diar_dir> <audio>` *(macOS / Vulkan / CUDA)* | Nemotron-3-Diarization speaker diarisation on Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan, and NVIDIA CUDA (`RTX 3090` Ampere, `RTX 4090` Ada; `RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti` Blackwell; DGX Spark `GB10` / `N1X`): RTTM or JSON speaker segments (`--device`, `--format`, `--threshold`, `--min-speaker-s`, `--probs-out`). Also loaded beside an ASR model with `transcribe` / `serve --diarizer <diar_dir>`. |
| `lunatic-local embed-voice` / `identify-voice` / `serve <spk_dir>` *(native CUDA on NVIDIA GPUs, pure CPU anywhere)* | SpeechBrain ECAPA-TDNN Voice ID on a `ecapa_tdnn_speaker` checkpoint directory exported by `tools/voice_id_reference/export_ecapa.py`: 192-d embeddings (`embed-voice --json`), stateless open-set matching against inline candidates (`identify-voice --candidates file.json`), or the standalone HTTP server (`POST /v1/audio/embeddings`, `POST /v1/audio/voiceprints/identify`). Also attached beside a diariser with `--speaker-model <spk_dir>` on `serve`, `transcribe` and `diarize --format json`. |
| `lunatic-local speak` / `serve <tts_dir>` | Qwen3-TTS-12Hz text-to-speech CLI, JSONL worker or persistent HTTP server (`/v1/audio/speech`, Apple Silicon Metal / AMD RDNA Vulkan / NVIDIA CUDA + CPU FP32 oracle). |
| `perf_graph` *(macOS)* | Direct Metal 4 benchmark & speculative decoding runner (`--pp`, `M=1` decode, `--lookup`, `--dflash` + 2-branch Weaver tree). |
| `perf_diar` *(macOS / Vulkan / CUDA, source build)* | Nemotron-3-Diarization Metal / AMD RDNA / Intel Vulkan / CUDA benchmark: per-stage timing and RTFx over `--runs` / `--warmup`, `--device`, `--profile` per-kernel step profile, `--parity <ref_clip_dir>` against reference probabilities, `--json`. |
| `perf_voice_id` *(CUDA or CPU, source build)* | Voice ID benchmark: cold checkpoint load (SHA-256 verified), warm embedding latency and RTFx over `--runs` / `--warmup`, peak RSS, matching latency for `--gallery-sizes 10,50,100,1000`, golden `.npy` fixture `--parity <ref_dir>`, `--json`. |
| `perf_tts` *(macOS / Linux Vulkan / CUDA)* | Qwen3-TTS-12Hz Metal / Vulkan / CUDA / CPU benchmark, TTFA/RTF breakdown & optional `lunatic-asr` round-trip harness. |
| `perf_inkling` | Inkling-2-Mini CUDA / Vulkan / Metal benchmark, parity & perplexity harness. |
| `perf_nemochonk` *(CUDA / Apple Silicon Metal)* | Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) CUDA (`sm_120a` TP=1, or `sm_86`/`sm_120a` `--tp 2|4`) or Apple Silicon Metal benchmark, depth-3 MTP parity, `16K–128K` multi-turn agentic cache & `128K–1M` active-context / NIAH harness. 4× RTX 3090 TP=4: `~2.5K tok/s` cold prefill at 16–32K, `206 tok/s` plain / `205 tok/s` MTP decode at 4K, `150 tok/s` MTP decode at 1M active context. |
| `perf_nemotron` | Nemotron 3 / 3.5 Hybrid (`nemotron_h`, `nemotron_h_moe`) benchmark, CPU parity, MTP equivalence & perplexity harness. |
| `perf_nemotron_transcribe` *(CUDA / Linux Vulkan RDNA)* | Nemotron 3.5 Transcribe 30B-A4B benchmark & transcription runner (`--wav`/`--wav-list`, `--lang`, `--task translate`, `--prompt`, `--runs`, `--warmup`, `--max-tokens`; `--dflash` / `--parity` CUDA-only). |
| `perf_glimmer` *(CUDA / Vulkan)* | Meta Muse Glimmer 1.5 (`muse-glimmer`) CUDA (`sm_120a`/`sm_121a`/`sm_86` HF & GGUF `NVFP4` / `.qsc`) and Vulkan benchmark, CPU/GPU parity, context-sweep (`--decode-at-ctx`, `--niah`, `--prefix-test`) & block-16 `DFlash-2` tree/sampled speculative decoding harness. |
| `perf_hy` *(CUDA)* | Tencent Hy-MT3-1.8B (`hunyuan-dense`) CUDA `sm_86`/`sm_120a` benchmark, prefill/decode parity, context-sweep, NIAH, prefix-cache TTFT and `BurstEdit` harness (`--iters`, `--no-burst`, `--prefill`, `--ctx-sweep`, `--niah`, `--prefix-test`, `--parity`, `--temp`). |
| `perf_qwen35` *(CUDA)* | Qwen 3.5 / 3.6 / 3.8 (`qwen35`, `qwen35moe`) GGUF & direct HF `NVFP4` CUDA benchmark, `MTP` & `DFlash` (`T=0` & `--sampled` `T=0.6`) parity, prefix-cache TTFT and `32K` NIAH harness. |
| `perf_neutrino` *(macOS)* | Fermion Research Neutrino-2 (`neutrino2`) Apple Silicon Metal teacher-forced replay & throughput harness (`neutrino-2-mac.weights`). |
| `AGENTS.md` | This agent operational guide and exact HTTP/CLI schema reference. |
| `README.md` | Architecture overview and hardware benchmark tables. |
| `LICENSE` / `NOTICE` | Apache License 2.0 & attribution notice (`Copyright 2026 LunaRoute, Inc.`). |

### Supported Backends & Model Architectures (Auto-Detected)
- **macOS (`aarch64-apple-darwin`, `macOS 15.0+`, Apple Silicon M1, M2, M3, M4, M5 & M6+):** Zero external dependencies (links only Apple system frameworks). Uses native **Metal 4** (`MTL4CommandQueue` + `MTL4ArgumentTable` + `MTLResidencySet`) on macOS 26+ and **Metal 3 + `MTLResidencySet`** on macOS 15 across `MTLGPUFamilyApple7..Apple15` (with portable bitwise `BF16` for M1, automatic dual-die device-visibility barriers on `Ultra`, and default Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerator `NAX` dispatch on `Apple10+` M5/M6+ — set `LUNATIC_ENABLE_NAX=0` to opt out).
- **Linux (`x86_64-unknown-linux-gnu` & ARM64 `aarch64-unknown-linux-gnu`, `glibc >= 2.35`):** Dynamically `dlopen`s **NVIDIA CUDA** (`sm_120a` discrete Blackwell, **`sm_121a` NVIDIA DGX Spark `GB10` 128 GB & `N1X / N1` 16–128 GB unified LPDDR5x**, & `sm_86` Ampere / `sm_89` Ada (RTX 4090 runs the `sm_86` cubin), `TP=1` or PCIe `TP=2`, zero `cuBLAS`/`NCCL`) or **Vulkan 1.3** (Intel Xe2/Xe3 XMX, AMD RDNA 3/3.5 WMMA).
- **x86_64 CPU (Linux / macOS, `--no-default-features --features cpu` or automatic fallback):** Pure-Rust CPU ASR backend for Cohere Transcribe 2.0 Nano/Full and **OpenAI Whisper Large v3 / v3 Turbo** with runtime-dispatched **AVX2/FMA** (Zen/Haswell+) and **AVX-512** kernels plus a scalar fallback (Nemotron ASR / Transcribe remain GPU-only), plus the pure-Rust CPU FP32 reference oracle (`--cpu` / `--device cpu`) for Qwen3-TTS-12Hz (`qwen3_tts`).
- **Model Families & Quantizations:** `nemochonk` (`mistralai/NemoChonk-Nano-95B-A7B-Preview` / Mistral 5 Nano native consolidated `consolidated-*.safetensors` + `params.json` + Tekken v15 `tekken.json` directory on CUDA `sm_120a` (TP=1) or CUDA `--tp 2|4` on Ampere/Blackwell multi-GPU (4× RTX 3090 fits the `51.9 GiB` MXFP4+MXFP8 checkpoint at TP=4; 2× A6000/5090 at TP=2), **or** a `nemochonk` GGUF + resident `.qsc` sidecar (all 23/24 canonical formats on CUDA `--tp 1|2|4`: the `DMix-*` quants fit 2× 24 GiB RTX 3090 at `--tp 2`, `MXFP4_MOE` at `--tp 4`; see [`recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md`](recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md) section 5) (TP uses a vocabulary-parallel LM head with distributed argmax/sampling, sharded shared experts fused into one AllReduce with the routed latent, a sequence-sharded DSA indexer with exact cross-rank top-k merge (the sharded `nc_dsa_topk_gather` derives its causal `valid_len = clamp(pos + 1 - key_offset + row, 0, shard_len)` from the device position `pos_ptr` and the rank's `shard_len` — host-baked/unclamped values break CUDA-graph replays and read past `dsa_scores_local` at long context), local-head TC MQA, 32-way GDP recurrence, a 1024-thread wide-residual kernel and large-prefill Copy-Engine DMA AllReduce; `LUNATIC_NEMO_TP_PUSH=1` forces exact BF16 push, `LUNATIC_NEMO_TP_REPLICATE_SHARED=1` replicates shared experts, `LUNATIC_NO_DSA_SHARD=1` keeps the replicated indexer; measured 4× RTX 3090 `TP=4` consolidated: `pp1024 2,582` / `pp4096 2,662 tok/s`, plain `tg128 212.0` / MTP `219.5 tok/s`, cold prefill `16K 2,530` / `32K 2,489` / `128K 1,934 tok/s`, decode `167–172 tok/s` plain and `158–163 tok/s` MTP at 16K–128K, `1M` active context `137.7` MTP / `111.2 tok/s` plain, `--niah 131072` PASS — see [`docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md`](docs/superpowers/specs/2026-12-25-nemochonk-tp4-rtx3090-context-benchmarks-and-dsa-shard-fix.md)) or Apple Silicon Metal `>=96 GiB` with built-in depth-3 `MTP` and up to `1M` context, plus GGUF across all 24 `.qsc` formats including `MXFP4` on Apple Silicon Metal with full-resident `.qsc` + optional `mtp-*.gguf` on `>=48 GiB` Macs and zero-swapout Shortcut-MoE NVMe expert streaming `.moe.qsc` + `.moe.prof` + demand-paged `token_embd` on `16–36 GiB` Macs; on CUDA GGUF is resident `.qsc` only, with pre-activated hyper-connections, update-major GDP and clamped-`ReLU^2` experts handled by `NemoLinear`/`QscMulti` and the `flags` bits of `nc_wide_write_read_rmsnorm(_w)` / `nc_gdp_prep_tokens`, `hunyuan-dense` (Tencent Hy-MT3-1.8B text translation, official Q4_K_M and Q8_0 GGUF on Apple Silicon Metal, Linux Vulkan (WMMA) and zero-`cuBLAS` CUDA `sm_86`/`sm_120a` TP=1; send a translation instruction and source text as a user message to `/v1/chat/completions`), `qwen35` (Qwen 3.5 / 3.8 dense, auto-discovering sibling `*dflash*.gguf`, sampled DFlash enabled by default on Wave32 RDNA 3/3.5 (`LUNATIC_SPEC_SAMPLE=0` disables), `BurstEdit`, GGUF `NVFP4` including ModelOpt `F8_E4M3`/`.scale` mixed files on Linux Vulkan AMD RDNA 3/3.5, and up to 8 GPU KV history banks + 16 recurrent anchors on Metal, and `--slots 1..64` batched decode on CUDA `TP = 1`; single slot on Metal/Vulkan/`TP = 2`), `qwen35moe` (Qwen 3.5 / 3.6 / 3.8 MoE with zero-copy `.qsc` UMA import, single-slot `ReplaySSM` MTP + `BurstEdit`, opt-in `--draft` Metal `DFlash`, up to 6 GPU KV history banks + 12 recurrent anchors, and `--slots 1..64` batched decode on CUDA `TP = 1`; single slot on Metal/Vulkan/`TP = 2`), `qwen4` / `qwen4exp` (single-file or `-00001-of-0000N.gguf` multi-shard, auto-discovering sibling or `MTP/dflash-*.gguf` block-8 **DFlash 2** drafters and `mtp-*.gguf` heads, plus `BurstEdit` / OpenAI `"prediction"` and `T > 0` speculative rejection sampling; Qwen3.8-Flash-Next GGUFs ship split `hc_*_down`+`hc_*_inject`, `attn_qkv`+`attn_gate` and `ssm_beta`+`ssm_alpha` tensors, which are joined losslessly when both halves share a quantization, as `Q8_0` when a `Q8_0` half is paired with an F32 `inject`, and as `BF16` otherwise; Apple Silicon Metal additionally runs their 512-expert / top-10 router and expert FFN widths that are a multiple of 32 but not of 256 (e.g. `n_ff = 640`) for `Q8_0`, `Q4_0/Q4_1`, `Q5_0/Q5_1`, `IQ4_NL`, `MXFP4`, `BF16`, `F16` and `F32` routed experts — other quantizations of such rows and shapes above 512 experts or top-16 fail at load with an explicit error, and Linux Vulkan / CUDA keep the 256-expert / top-8 / multiple-of-256 limits), `nemotron_h` / `nemotron_h_moe` (**Nemotron-3-Nano-4B**, **Nemotron-3.5-Lightning-30B-A3B**, **Nemotron-3.5-Super-120B-A12B** LatentMoE; hybrid Mamba-2 SSM + NoPE GQA + ReLU² Dense/MoE/LatentMoE, inline `blk.N.nextn.*` or auto-discovered external `mtp-*.gguf` MTP speculative decoding with dual-bank Mamba-2 rollback, `TP=1|2` on CUDA (Nemotron-3.5-Lightning-30B-A3B fits 2× RTX 5060 Ti 16 GiB at TP=2), GPU-resident prefix checkpoints with `reusable_prefix_len`/`last_prefix_report` reporting, and segmented `eval_logits_batch` across `/v1/decisions` & `/v1/systemone`), `mistral3` (**Nemotron-3.5-Decision-8B** bidirectional encoder with `is_causal=false`, decision-only surfaces `["decisions", "systemone"]`, exact batch invariance `BAT = 0.00000000`, and optional `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` for ~3.3× lower latency), `inkling2_loop` (Thinking Machines Inkling-2-Mini GGUF or native HF safetensors directory on CUDA; `TP=1|2|4` for both GGUF and HF — `Q6_K`/`Q8_0` need `--tp 2` on 24 GiB RTX 3090 and `--tp 4` for 256K+ context; TP=4 distributes MoE `intermediate_size` in 64-element blocks (`1152 -> 320/320/256/256`) so NVFP4/MXFP8 experts stay on the K=64 packed MMA path; compact SWA-window prefix anchors, `*_m8` (Ampere IMMA) MoE + fused controller kernels + split-K `ink2_w8a16_hmma_bf16_128x128` dense prefill for `m <= 64` (`INK_NO_M8_MOE_PREFILL=1` / `INK_NO_SPLITK=1` opt out)), `muse-glimmer` (Meta Muse Glimmer 1.5 30B dense SWA-2048 + Global NoPE + Gated Attention, native CUDA `sm_120a`/`sm_121a`/`sm_86` `NVFP4` `TP=1|2` & all 24 `.qsc` formats up to `1M` context with auto-discovered block-16 `DFlash-2` + `--slots 1..64` `256`-token paged Global KV & batched `DFlash-2` on `TP=1` + lazy 50-layer Tensor-Core CUDA multimodal vision on `TP=1` HF/`mmproj` + `BurstEdit` + recipient reasoning, RTX 5060 Ti 1× low-bit / 2× `Q4_K` & `NVFP4` `TP=2` recipes, native Metal on macOS with auto-discovered `DFlash-2` + Viterbi DP + `BurstEdit` + 4–6 SWA/Global KV banks, and Vulkan RDNA 3.5 / XMX with auto-discovered DFlash-2 speculative decoding on Linux; Linux Vulkan prefill supports K-quants `Q2_K`..`Q6_K` only, `IQ*`/`Q8` stay Metal/CUDA-only), and `flint` (RecursiveSI Flint v1.1, auto-discovering sibling/`dflash/` `Flint-DFlash2-*.gguf` block-8 **DFlash-2** drafters on `TP=1` CUDA with `T >= 0` exact speculative rejection sampling plus Linux Vulkan `--dflash`) across all 24 canonical `.qsc` formats (`BF16`, `F16`, `F32`, `NVFP4`, `MXFP4`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_1`, `Q5_0`, `Q4_K`, `Q4_1`, `Q4_0`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`), plus `dory2` (**NVIDIA Nemotron-Labs Dory 2.0 4B** looped Gated DeltaProduct + NoPE GQA + `ReLU²` MLP on Apple Silicon Metal 3/4 & M5 NAX or Linux Vulkan on AMD RDNA 3/3.5 (`dory2.comp`, the GLSL mirror of the Metal kernels): lossless `bf16` or on-load `--quant q8_0|q4_1`, exact `ReLU²` column-sparse `ffn_down`, `BurstEdit`, and per-request `num_loops` `1..=4` up to `262K` context; plus a zero-`cuBLAS` CUDA engine on NVIDIA DGX Spark `GB10` (`sm_121a`) and RTX 3090 (`sm_86`) reading the BF16 GGUF or the `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` HF directory as `QscLinear` NVFP4/Q8/BF16). Dense `qwen35` GGUF `NVFP4` (native NVFP4 as well as `ggml-org` ModelOpt `F8_E4M3` + `NVFP4` with scalar `.scale` companions, applied at load) also runs on Linux Vulkan AMD RDNA 3/3.5 (verified `Qwen3.5-4B/9B` and `Qwen3.8-27B` on Radeon 890M). `qwen35` / `qwen35moe` additionally load official HF `NVFP4` (`modelopt` / `compressed-tensors`) safetensors directories and GGUF `NVFP4` (`.scale` folding + `F8_E4M3` -> `Q8_0` sidecar) directly on CUDA (`sm_121a` DGX Spark `GB10` up to single-box `Qwen3.5-122B-A10B`); MoE `NVFP4` GGUF remains CUDA-only.
- **Multimodal Vision (`mmproj` & HF embedded vision towers):** Automatically discovers a sibling `mmproj*.gguf` in the same directory as `<model.gguf>` — or the embedded 50-layer `muse_glimmer_vision` tower inside an HF `Muse-Glimmer-1.5-30B*` checkpoint directory on CUDA `TP=1` (lazy `0 MiB` idle VRAM until the first image arrives; pass `--mmproj <path>` to override or `--no-mmproj` to disable) — enabling image inputs across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, and `/v1/decisions`.

### Meta Muse Glimmer 1.5 30B (`NVFP4` / GGUF + block-16 `DFlash-2`)

- **NVIDIA Blackwell / DGX Spark `GB10` / Ampere CUDA (`sm_120a` / `sm_121a` / `sm_86`, [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md), [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md`](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md), [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md)):** Serve either official Meta HF safetensors directories (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + auto-discovered sibling `Muse-Glimmer-1.5-30B-NVFP4-assistant` or `Muse-Glimmer-1.5-30B-assistant` `BF16 -> Q8_0`, cached via `crates/cuda/src/glimmer_hf.rs` into `.lunatic-glimmer-v1.{gguf,qsc}` / `.lunatic-glimmer-dflash2-v1.{gguf,qsc}`) or `unsloth` / `meta-models` GGUFs (`Muse-Glimmer-1.5-30B-NVFP4.gguf` or any of the 24 `.qsc` GGUF quantizations, auto-discovering `./dflash-Muse-Glimmer-*.gguf` or `./dflash/dflash-Muse-Glimmer-*.gguf`) for non-causal block-16 `DFlash-2` speculative decoding (`24/24` short replies matched `--no-draft`; longer answers can differ), `T >= 0` on-GPU speculative verification (`ink2_sample_rows_f32`), `"reasoning_effort": "none" | "low" | "medium" | "high"` with multi-recipient `to=self` / `to=commentary` / `to=user` stream separation, `"prediction"` `BurstEdit` (`1,572–1,624 tok/s` on RTX PRO 6000, **`580.4 tok/s` decode / `468.7 tok/s` E2E** on DGX Spark `GB10` via `64`-token bursts), `/v1/systemone` & `/v1/decisions` (`0.00000000` order invariance) with 8-slot GPU prefix caching (`37–43 ms` warm `32K` TTFT on discrete Blackwell, `84–92 ms` on `GB10` across both `Q = 1` and `Q >= 2` decisions without evicting warm `32K..1M` chat banks), and up to `--ctx 1048576` (`1M`) active context (`29.54–31.82 GiB` with `--kv-q8`, `35.6–37.9 GiB` with default `FP16` Global KV).
- **NVIDIA DGX Spark (`GB10`, 128 GB unified LPDDR5x, `sm_121a`, 48 SMs):** Plain `M=1` reaches **`94.4%` (`14.77 tok/s` `NVFP4`) to `95.5%` (`8.10 tok/s` `Q8_0` w/ `Q8P` head; `16.27 tok/s` `UD-IQ2_M`)** of `GB10`'s `233.5 GB/s` physical streaming-read ceiling (**`4,438–4,606 / 4,436–4,570 tok/s` `NVFP4` prefill** at `2K / 4K` via L2 Group-M swizzled 1-barrier 3-stage `W4A4` + `BF16` intra-prefill `d_h` & `QMMA.MXFP8.16832` FA3, **`4,159–4,212 / 3,844–3,967 / 3,350–3,464 / 2,674–2,759 / 1,930–1,949 tok/s` (`8.03–8.26 s` @ `32K`, `45.38–47.75 s` @ `128K`, `134.51 s` @ `256K`)** across `16K / 32K / 64K / 128K / 256K` `FP16` Global KV, `2,476 / 1,670 tok/s` `--kv-q8`, **`88.0–89.4 ms` 68-token TTFT**, **`81.2–82.5 ms` warm `32K` prefix TTFT**). With zero-sync `32`-node tree verification (`C = 1` `Sm121a` default on `NVFP4` & `Q8_0` `_m32_tc`; `16`-node on low-bit `.qsc`; up to `64`-node `uint64_t` via `LUNATIC_GLIMMER_TREE=64`, `102,400`-row shortlist, fused greedy `NVFP4` argmax, 2-stage `cp.async.cg` direct-`FP16` attention + `pos0 >= 16K` `M=1` `split_k=48`, slim `NVFP4` `DFlash-2`, `24/24` `glimmer_quality.py`), `NVFP4` + `DFlash-2` reaches **`99.5–104.5 tok/s` LRU-512 (`126.0–137.4 / 80.8–92.9 / 110.6–115.6 tok/s` JSON / Code / Math greedy, `125.8–126.0 / 74.1 / 88.8–94.0 tok/s` at `T = 0.6`)**, **`80.2–82.2 / 70.0–76.3 tok/s` (`13.79–13.98 / 12.67–12.87 tok/s` plain `M=1`)** non-repetitive `--decode-at-ctx` at **`32K / 128K`** (`32K` & `128K` NIAH `PASS`), **`93.9–98.4 / 45.0–45.6 / 152.7–166.4 tok/s`** HTTP `compare_glimmer.py` (`code` / `prose` / `copy`, best `105.5 / 47.0 / 188.2`), **`1,156–1,223 / 1,389–1,450 tok/s` E2E (`1,234–1,335 / 1,555–1,615 tok/s` decode) on Code & `509–548 / 817–877 tok/s` E2E (`545–569 / 923–934 tok/s` decode) on Prose at `C = 32 / 64` via `--slots 64` `256`-token paged Global KV + batched `DFlash-2` (`0` errors)**, **`87.0 tok/s` (`9.12 tok/rnd`)** on Meta `INT4-Q4_K`, **`48.8 tok/s` (`38.57 GiB`)** on `Q8_0`, **`99.8–104.6 tok/s` (best `105.0`) at full `1M` (`1,048,576`) `FP16` Global KV (`37.88–38.41 GiB` UMA)**, and **native lazy 50-layer Tensor-Core CUDA multimodal vision (`0 MiB` idle; `32.9 / 70.3 / 164.6 / 363.8 ms` GPU ViT encode at `224×224` / `448×448` / `784×560` / `1120×840`, `89.8–149.5 tok/s` `DFlash-2` 32-node tree multimodal decode = `6.1×–10.4×` over `--no-draft`, image-digest `PrefixSlot` Turn-2 HTTP TTFT `112.7 ms` @ `224×224` / `153.0 ms` @ `448×448`, across all 5 HTTP surfaces)** — see [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md).
- **RTX PRO 6000 (96 GB, 600 W Workstation Edition):** With the default 16-node `DFlash-2` tree (`FP16` SWA + Global KV, `25.25 GiB` at `8K`), `compare_glimmer.py` (5-trial median, `512` output tokens) reaches **`506.3 tok/s` `code` (best `529.1`), `255.8 tok/s` `prose` (best `262.3`), and `763.4 tok/s` `copy` (best `900.6`)**, and direct `perf_glimmer --n-gen 512` reaches **`484.9 tok/s`** (`LUNATIC_GLIMMER_TREE=0` selects the linear chain used in the paired `muse-inference` head-to-head).
- **RTX 5090 (32 GB):** The default NVFP4 configuration uses chunk 4,096, four SWA prefix slots and FP16 SWA + global KV (23.25 GiB at 128K, 27.54 GiB at 512K). At 1M, Q8_0 global KV fits in 27.94 GiB and disables tree verification. At temperature zero with FP16 KV and 15 draft tokens, the default 16-node tree measured **521.7 tok/s** on the 512-output-token LRU task (600 W). Prefill was 13.2k tok/s at 2K and 6.7k at 128K; end-to-end HTTP was 499 / 260 / 727 tok/s for code / prose / copy.
- **Benchmarking:** Use a fresh `perf_glimmer` process for each RTX 5090 trial; reset retains the dynamic draft shortlist. The [32-node experiment](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md#5-32-node-experiment) requires a separate patched build. Its `LUNATIC_GLIMMER_TREE_32` and `LUNATIC_GLIMMER_TREE_PRED_SCALE` switches are not release options.
- **Apple Silicon Metal & Linux Vulkan:** Native Metal (`IQ2_XS..Q8_0`, `--kv-q8`, auto-discovered `./dflash-Muse-Glimmer-*.gguf` or `./dflash/dflash-Muse-Glimmer-*.gguf` across all 20 GGML quant types with working-set fallback, exact 15-step `16×16` Viterbi DP + ranked Markov-L2 shortlist, `BurstEdit` with or without `--no-draft`, 4–6 grow-on-demand SWA/Global KV banks, greedy & `T > 0` sampled `DFlash-2`, segmented `eval_logits_batch`) and Linux Vulkan RDNA 3.5 WMMA (`serve` / `perf_glimmer`: live-KV single-slot prefix reuse across chat, decisions and greedy DFlash, prefix-shared `eval_logits_batch`/`prime_prefix`, greedy `BurstEdit`/`"prediction"`, and greedy/sampled `DFlash-2`) plus source-only Intel Arc B390 Xe harness (`perf_glimmer_xe`, [`recipes/glimmer-1.5-arc-b390.md`](recipes/glimmer-1.5-arc-b390.md)).

### Hy-MT3 text translation (Apple Silicon Metal, Vulkan & NVIDIA CUDA)

- Use Tencent's official `Hy-MT3-1.8B-GGUF` Q4_K_M or Q8_0. Send a single user message with the translation instruction, target language and source text to `/v1/chat/completions`. Do not supply role tokens, a vision projector or a draft model.
- On macOS Metal, `Qwen35MetalEngine` runs Hy-MT3; on Linux Vulkan, `HunyuanGpu` (`crates/model/src/hunyuan_gpu.rs`, `ModelGraph::Hunyuan`) runs a dedicated static `RecordedCmd` `M=1` graph (`FL_OP_RES_ADD_RMSNORM_Q`, `FL_OP_QK_NORM_ROPE_KV`, `hunyuan_attn.comp` GQA-4 split-K with fused Wave32 `Q8_0` merge-quantize, and `Q6KP` bit-plane screened LM head) plus INT8/FP16 WMMA batched prefill (`HY_PF_CHUNK = 512`, `gemm_{q8,kq}_wmma` + `flint_attn_wmma` `OP 2` Causal FA2) and segmented `eval_logits_batch`.
- On Linux, `serve` runs Hy-MT3 through the zero-`cuBLAS` CUDA engine (`sm_86` RTX 3090 and `sm_120a` Blackwell, **TP=1 only**): 32 dense GQA-4 layers with per-head Q/K RMSNorm, full-128 NeoX RoPE (`rope.freq_base = 11158840`), no attention sinks, tied `token_embd` LM head, all 23 `.qsc` formats via `QscLinear`. Prefixes reuse the linear KV pool; an identical prompt reuses the saved prompt logits (`cached_tokens = prompt_tokens`). Uses three Hunyuan-specific kernels in `flint_ops.cu` (`hy_res_add_rmsnorm_q8` one-pass norm, `hy_attn_reduce_sink_q8` split-parallel attention reduce), `qsc_gemv_q8_m1_cs` (2 rows/warp + `ld.global.cs.L2::256B` streaming loads) for `Q8_0` M=1 projections and `qsc_gemv_*_m1_sk` (1 row/warp) for `Q4_K`/`Q6_K` (`HY_M1_GEMV=default` reverts to the generic dispatch), `Q8P` screened greedy `lm_head` argmax for `Q8_0` (4-bit `hi4` nibble bound in `qsc_q8p_screen_m1` + exact rescore off the original codes; `LUNATIC_NO_Q8P=1` reverts, `LUNATIC_NO_Q6KP=1` for the `Q6_K` screen), a device-resident bf16 `token_embd` table when ≥4 GiB VRAM is free (`HY_HOST_EMBED=1` reverts), a 32 MiB prefill Split-K scratch, and adaptive attention Split-K (32 → 64 at `pos ≥ 1024`). `HY_KV_Q8=1` selects Q8_0 KV; `HY_NO_GRAPH=1` / `LUNATIC_NO_BURST=1` disable CUDA-graph replay and `BurstEdit` drafting. Benchmarks use `perf_hy` (`--iters`, `--no-burst`, `--prefill`, `--ctx-sweep`, `--niah`, `--prefix-test`, `--parity`): RTX 3090 measured **453 tok/s** plain M=1 decode (2.21 ms/tok), **1019 tok/s** with BurstEdit prompt-lookup drafting, 16.3k tok/s prefill at pp512 for Q4_K_M (**764.1 tok/s** plain M=1, **2,001.2 tok/s** BurstEdit and **37.2k tok/s** pp512 on 600 W RTX PRO 6000); Q8_0 runs **360 tok/s** decode (2.78 ms/tok), **932 tok/s** with BurstEdit and 19.1k tok/s prefill at pp512 on RTX 3090 (**608.7 tok/s** plain M=1, **1,836.3 tok/s** BurstEdit and **42.8k tok/s** pp512 on 600 W RTX PRO 6000); RTX 4090: **529.0 / 418.7 tok/s** plain, **1,483.6 / 1,210.1 tok/s** BurstEdit, **35.2k / 36.9k tok/s** pp512 for Q4_K_M / Q8_0 — see [`recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md`](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md).
- For interactive work, leave `LUNATIC_HY_BATCH` unset. Keep instructions and glossaries first so consecutive prompts reuse the matching prefix from the shared KV cache (`usage.prompt_tokens_details.cached_tokens`). For throughput on **Metal and Vulkan**, set `LUNATIC_HY_BATCH=16` before `serve` and send concurrent requests with `temperature: 0` and explicit `max_tokens`. Budget the sum of prompt and reserved output tokens within `--ctx`; this is not `--slots`. Batched WMMA prefill can change wording slightly relative to single-request quantized GEMV. Within-batch prefix sharing is not reported as a cross-request cache hit. (Concurrency batching is Metal/Vulkan-only; the CUDA engine is single-slot.)
- From a source checkout, run `python3 scripts/bench_hy_mt3.py --port 8080 --concurrency 16 --runs 3` with and without `--same-target` for aggregate throughput. Omit `--concurrency` for single-request warm decode. Compare output fingerprints between like configurations. See `docs/BENCHMARKS.md` and [`recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md`](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) for the M4 (`241–278 tok/s`) and Radeon 890M (`286–301 tok/s`) reference results.
- After serving once to build the sidecar, run `HY_MT3_GGUF=/path/to/model.gguf cargo test --release --locked --features metal -p serve --lib hunyuan_metal_translation -- --ignored` on a Mac, or `HY_MT3_GGUF=/path/to/model.gguf cargo test --release --locked --features vulkan -p serve --lib hunyuan_vulkan_translation -- --ignored` on Linux Vulkan. Both cover WMMA/serial parity, cache invalidation, segmented `eval_logits_batch` invariants, isolated KV ranges, row retirement, reordering and chunked relocated prefill. On CUDA, run `HY_MT3_GGUF=/path/to/model.gguf cargo test --release --locked --no-default-features --features cuda -p serve --lib hunyuan_cuda_translation -- --ignored` for the translation, prefix-cache and batch-parity checks, `cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_parity` for the 23-format CPU-oracle parity suite, `cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_q8p_parity` for the `Q8P` screen bound-soundness + exact-argmax parity check, and `cargo test --release --locked --no-default-features --features cuda -p cuda --test hunyuan_micro -- --ignored --nocapture` for the kernel micro-benchmarks (norm, Split-K attention table, GEMV variants).

### NVIDIA Nemotron-Labs Dory 2.0 4B (`dory2`, Apple Silicon Metal, AMD RDNA 3/3.5 Vulkan, NVIDIA GB10 & RTX 3090 CUDA)

- Serve `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` from `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (BF16, 8.2 GB, the only GGUF published), or the `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` Hugging Face directory (NVFP4 + MXFP8 + BF16), on Apple Silicon Metal, Linux Vulkan on AMD RDNA 3/3.5 (`amd-rdna-apu`, `amd-rdna-dgpu`, 32-lane subgroups, `crates/vk/shaders/dory2.comp`), or NVIDIA CUDA (DGX Spark `GB10` `sm_121a`, RTX 3090 `sm_86`); licence OpenMDW-1.1. It is a looped model: the recurrent layers run 1 to 4 times per token. One slot, `per_loop` cache mode only, no images (a request with one gets HTTP 422), context at most 262,144 tokens (the model's trained length; a larger `--ctx` fails at load). Recipes: [`recipes/dory2-4b/dory2-4b-apple-silicon.md`](recipes/dory2-4b/dory2-4b-apple-silicon.md), [`recipes/dory2-4b/dory2-4b-dgx-spark.md`](recipes/dory2-4b/dory2-4b-dgx-spark.md), [`recipes/dory2-4b/dory2-4b-rtx3090.md`](recipes/dory2-4b/dory2-4b-rtx3090.md).
- Environment variables, weight precision & M5 NAX: `LUNATIC_DORY_LOOPS` (server default loop count, default 2), `LUNATIC_DORY_MAX_LOOPS` (highest accepted loop count, default 4), `LUNATIC_DORY_KV_MODE` (only `per_loop`; `last_loop` is a load error), and `--quant bf16|q8_0|q4_1` / `LUNATIC_DORY_QUANT` (default `bf16` lossless with zero-staging `device bfloat × device half` Metal 4 `MPP` prefill; `q8_0` quantizes weights on load to 8-bit `4.47 GiB` @ 4K for `~2.5×` faster decode and automatically enables `q8_0+w8a8` `int8_t × int8_t -> int32_t` hardware prefill on `Apple10+` M5 Neural Accelerators — override with `LUNATIC_DORY_W8A8=0|1`; `q4_1` quantizes trunk mixers/MLPs to 4-bit with `Q8_0` head/adapters `3.19 GiB` @ 4K for `~3.2×` faster decode). All three modes exploit exact `ReLU²` column-sparse `ffn_down` in `M=1` decode plus `M <= 8` `BurstEdit` (`"prediction"` / prompt-lookup, `LUNATIC_NO_BURST=1` opts out; `LUNATIC_ENABLE_NAX=0` selects the Metal 3 `simdgroup_matrix` prefill fallback).
- Per request: top-level `num_loops` (integer, 1 to `LUNATIC_DORY_MAX_LOOPS`) on `/v1/completions`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages`; `vllm_xargs.num_loops` is an alias. A request without it runs at the server default; an out-of-range or non-integer value gets HTTP 400. A change of loop count between requests discards the cached prompt state, so that request reprocesses its whole prompt. `/v1/decisions` and `/v1/systemone` run at the server default. The engine has one KV lane, so any request that does not extend the cached conversation — a decision, or a chat with a different `num_loops` — drops the cached prompt state and the next chat turn reprocesses its whole prompt. A harness that interleaves decisions between turns gets no prefix reuse on this model. The model card recommends 2 loops by default, 1 to minimise compute and 4 when accuracy matters most.
- Thinking is on by default; `"enable_thinking": false` or `"reasoning_effort": "none"` turns it off, and `"reasoning_effort": "low"` or `"medium"` asks for efficient reasoning. Tool calls use the model's own format; a tool-call block that does not parse is dropped. The model card recommends temperature 1.0 and top_p 0.95. A request that omits `temperature` samples at the server-wide default of 1.0 (`serve --default-temperature <T>` changes it; `0` makes such requests greedy), with `top_p` 1.0 and `top_k` 40 unless the request sets them, so send `"top_p": 0.95` in the request: there is no server-wide `top_p` setting.
- Memory: `lunatic-local info <model.gguf> --ctx N` prints the loop settings, the model's context limit and a memory estimate (weights, state and scratch) for the current `LUNATIC_DORY_*` values. `serve` takes `--ctx` from the command line and defaults to 2048 for a GGUF. On the real file `info` estimates 8.20 GiB at `--ctx 2048`, 8.55 GiB at `--ctx 8192`, 15.58 GiB at `--ctx 131072` and 23.08 GiB at `--ctx 262144`, all at the default maximum of 4 loops; with `LUNATIC_DORY_MAX_LOOPS=2`, 12.40 GiB at `--ctx 131072`. `probe` and `catalog` list it as `dory2-4b` (BF16 on Apple Silicon, AMD RDNA 3/3.5 Vulkan, NVIDIA DGX Spark `GB10` and RTX 3090 `nvidia-ampere`; `NVFP4 (mixed)` on the two CUDA targets; one slot, `--ctx` at most 262,144) with an estimate that matches `info` at the 4-loop maximum.
- CUDA engine (`sm_121a` DGX Spark `GB10` and `sm_86` RTX 3090, `crates/cuda/src/dory2.rs` + `crates/cuda/cu/dory2_ops.cu`, zero-`cuBLAS`): `serve` takes either the BF16 GGUF (first load builds its `.qsc` sidecar) or the NVFP4 Hugging Face directory (imported once into a `.lunatic-dory2-v2.{gguf,qsc}` cache pair; `--bf16` selects the `-bf16` pair). Every projection and the LM head is a `QscLinear` in the tensor's NVFP4 / Q8 / BF16 format (contiguous same-format runs merged into one matrix), with Dory-specific attention, DeltaProduct, seam and elementwise kernels (f16 KV, 64-bit KV offsets) and a per-loop-count CUDA graph for `M = 1` decode; the conditioning tables are computed on the CPU at load (`model::dory2`). Same per-request `num_loops`, `LUNATIC_DORY_LOOPS` / `LUNATIC_DORY_MAX_LOOPS` / `LUNATIC_DORY_KV_MODE`, one-lane prefix anchors and `/v1/decisions` + `/v1/systemone` batching as Metal, `TP = 1`, one slot, `per_loop` only, no BurstEdit, no vision (HTTP 422), `--draft` / `--mmproj` refused, and `q8_0` / `q4_1` refused (`--quant native|bf16`; there is no on-load re-quantizer). Measured on `GB10` (`ctx 32768`, `crates/cuda/tests/dory2_real.rs` with `DORY2_GGUF` + `DORY2_NVFP4_DIR`): **288/288** greedy steps match NVIDIA's `llama.cpp` fixture at `K = 2` and `4` (worst `|logprob err|` `0.0099`; the `M = 1` BF16 path is an exact `bf16 × f32` GEMV, `LUNATIC_DORY_F32X=0` opts out), NVFP4 cache vs BF16 GGUF `6/32` (`K = 2`) and `12/32` (`K = 4`) on the short prompt (`32/32` on 900-token `chat_long_loops2`, exact NIAH PASS at `8K–256K`); prefill `5010 / 3433 / 2565 / 2011` tok/s (`4096`-token, BF16 GGUF, `K = 1..4`) and `8894 / 5765 / 4443 / 3546` tok/s (NVFP4 cache via merged same-format NVFP4 groups with deferred `part_scales`, time-tiled `d2_gdp_conv`, `d2_gdp_recur_fast`/`_m1`, `d2_relu2_nvfp4_sm120` fused `ReLU²`+NVFP4 quant, 2-stage `cp.async.cg` F16 HMMA `gl_attn_prefill_tc`, `W4A4` `OMMA.16864` prefill with `LUNATIC_DORY_W4A4=0` opt-out, and single-pass register-cached `DORY2_OP_RESID_NORM`), `M = 1` decode `40.0 / 28.4 / 22.0 / 17.8` tok/s (BF16) and `89.2 / 60.2 / 48.3 / 39.2` tok/s full-logits (`97.6 / 66.4 / 50.3 / 40.5` tok/s greedy `Q8P` screened `lm_head` + `d2_adapter_up_add_q8`, `LUNATIC_NO_Q8P=1` opt-out) with fused `ReLU²`+`uint4` sparse `ffn_down` (BF16 for BF16 weights, `Q8_0` for quantized weights, headroom-gated, `LUNATIC_DORY_SPARSE=0|1`); long-context NVFP4 (`K = 2`) prefill `5370 / 5201 / 4696 / 3953 / 3018 / 2111` tok/s and decode `59.8 / 55.6 / 48.8 / 39.4 / 28.1 / 17.9` tok/s at `8K / 16K / 32K / 64K / 128K / 256K` (`d2_attn_decode_hd128_g3`, `LUNATIC_DORY_OLD_ATTN=1` opt-out; `attn_split_k` and `sparse_sk` auto-sized from `sm_count`). On an RTX 3090 (`sm_86`, same tests, [`recipes/dory2-4b/dory2-4b-rtx3090.md`](recipes/dory2-4b/dory2-4b-rtx3090.md)): **288/288** fixture parity (worst `|logprob err|` `0.0079`), NVFP4 greedy HTTP decode **`231.7 / 157.9 / 119.3 / 96.1 tok/s`** at `K = 1..4` (BF16 `127.3 / 89.4 / 69.2 / 56.5`), BF16 prefill `7556 / 5109 / 3871 / 3116 tok/s` at `4096` tokens (NVFP4 `6973 / 4789 / 3641 / 2937`: the NVFP4 `W4A4` path is Blackwell-only, so on Ampere BF16 is the prefill choice and NVFP4 the decode choice), `4.5k -> 2.7k tok/s` prefill and `129 -> 69 tok/s` decode from `7K` to `127K` prompt tokens with NIAH PASS at every depth (`12.3 GiB` at `--ctx 131072`).
- **AMD Radeon 890M (RDNA 3.5 Vulkan, 60 GiB):** the Vulkan engine reproduces NVIDIA's llama.cpp fixture `576/576` teacher-forced tokens at 1-4 loops (`DORY2_GGUF=<gguf> cargo test --release --locked -p model --test dory2_real dory2_gpu_matches_llama -- --ignored --nocapture`; worst |logprob| error `0.019`, same order as the f32 CPU reference). Prefill uses `GL_KHR_cooperative_matrix` 16x16x16 f16 WMMA tiles over `f16vec2` shared memory (`BM=64, BN=128, WG=256` with `RM=2, CN=2` at 4 WGs/CU, zero-transpose `ColumnMajor` WMMA for `ffn_down`, `SINGLE_MAT=1` fast path, packed `f16vec2` unpack and `packHalf2x16` output stores; `DORY2_NO_WMMA=1` keeps the scalar f32 kernel); `M = 2..8` (`BurstEdit` verify and small tails) uses a streaming K-major batched GEMV (fixing the 64-row cache-line thrash on quantized `M <= 8` batches for `3.8–4.2×` faster verify); decode uses vectorized `uvec4`/`uvec2` branch-free GEMVs and `HOST_CACHED` `alloc_readback` logits (~95-97% of the APU's ~83 GB/s DRAM ceiling). Over HTTP at 2 loops (`--ctx 4096`, temperature 0): `bf16` **`535 tok/s`** 900-tok prefill (`1.68 s` TTFT; `476 tok/s` at 3.6K), **`9.4 tok/s`** decode (`13.3` / `5.9` at 1 / 4 loops), **`47.1 tok/s`** `BurstEdit`; `--quant q8_0` **`543 tok/s`** 3.6K prefill (`801` at 1 loop), **`16.3 tok/s`** decode (`22.8` / `11.0` at 1 / 4), **`68.9 tok/s`** `BurstEdit`; `--quant q4_1` **`571 tok/s`** 3.6K prefill (`861` at 1 loop), **`25.6 tok/s`** decode (`35.1` / `16.5` at 1 / 4), **`78.4 tok/s`** `BurstEdit`. Against NVIDIA's llama.cpp fork on Vulkan (`tools/dory2_reference/bench.py`, BF16, 900-tok prompt): **`3.2–3.3×` faster prefill** (`785 / 535 / 328` vs `238 / 164 / 102 tok/s` at 1 / 2 / 4 loops) and **`1.37–1.38×` faster decode** (`13.3 / 9.4 / 5.9` vs `9.7 / 6.8 / 4.3 tok/s`). Multi-token batches submit in pieces of `128` commands (`DORY2_SUBMIT_ITEMS=<n|0>` overrides) to stay under amdgpu's `2000 ms` `lockup_timeout`; `DORY2_DEBUG_STEP=1|batch` logs per-op or per-batch timing.
- Tested on Apple M4 (16 GB) and Apple M4 Max (64 GB), macOS 26, and the CUDA engine on NVIDIA DGX Spark `GB10` and RTX 3090 on both real checkpoints (`crates/cuda/tests/dory2_real.rs`) and synthetic checkpoints (`crates/cuda/tests/dory2_cuda.rs`, `crates/serve/tests/dory2_cuda_serve.rs`).

### Fermion Research Neutrino-2 (`neutrino2`, Apple Silicon Metal)

- Serve a directory containing `neutrino-2-mac.weights` (4.8 GB, `FV51MAC1`), `config.json` (`model_type: "neutrino2"`, EOS `200006`) and `tokenizer.json` from `FermionResearch/Neutrino-2` (optionally alongside `neutrino-2-draft-mac-v4.weights` from `FermionResearch/Neutrino-2-Draft` or `--draft <file>` for EAGLE3 greedy speculative decoding; `--no-draft` disables it). Apple Silicon Metal only, text-only, one slot, FP16 KV, context `1..=131_072`. Recipe: [`recipes/neutrino-2/README.md`](recipes/neutrino-2/README.md).
- **Automatic expanded vs. fused expert decode (`16 GB`–`128 GB` Macs):** On 24+ GB Macs (`>= 15.5 GiB` recommended Metal working set at 32K), the loader expands the cyclic 4–8 bit expert bitstreams once at load into `11.4 GiB` of 16-bit LUT codes (M4 Max 128 GB @ 32K: `14,466 MiB` Metal buffers, `790.0 tok/s` LongBench prefill, `159.3 / 121.7 tok/s` HumanEval / GSM8K EAGLE3 decode). When the expanded estimate exceeds Metal's recommended working set (such as 16 GB Macs), the loader automatically keeps the `3.81 GiB` packed payload and decodes experts on the fly via 192-thread block-16 coalesced `uint2`/`uint4` shift-register kernels (`fused_block_apply` / `fused_half_block`; `LUNATIC_NEUTRINO_FUSED=0|1` overrides). On Apple M4 16 GB (10 GPU cores, macOS 26.6, `@8K`): `5,642 MiB` plain / `5,936 MiB` EAGLE3 Metal buffers, `176–209 tok/s` cold prefill, `26.2–28.1 tok/s` plain decode, and **`28.3 tok/s` prose / `44.7 tok/s` Python code** with EAGLE3.
- **M5+ (`Apple10+`) NAX & parity:** `OP_Expert` and `OP_Projection` dispatch Metal 4 `mpp::tensor_ops::matmul2d` on `Apple9` and `Apple10+ && LUNATIC_HAS_NAX` (restricting NAX tiles to `{8, 16, 32}`, honoring `LUNATIC_ENABLE_NAX=0`, and falling back to `simdgroup_float8x8` if MPP compilation fails). `neutrino::metal::tests::fused_expert_matches_expanded_codes` and `fused_expert_matches_expanded_codes_on_checkpoint` verify bit-exact parity of fused `SINGLE_TOKEN`, EAGLE3 `small_routes`, and prefill `OP_Expert` (including `Apple10 + NAX=1` at `count = 24`) against `OP_Expand` across rates 4–8 and the real checkpoint. `catalog` and `probe` list `neutrino-2` (`FV51`, Apple Silicon only, one slot, `--ctx <= 131_072`, `8.0 GiB` estimated at 2K).

### Text-to-speech (`lunatic-tts`, Qwen3-TTS-12Hz on Apple Silicon Metal & NVIDIA CUDA)

Use standard Hugging Face BF16/F16/F32 Qwen3-TTS-12Hz checkpoint directories (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`, `0.6B-CustomVoice`, `1.7B-CustomVoice`). MLX pre-quantized 8-bit checkpoints are rejected explicitly. Do not run GGUF `info` on TTS checkpoint directories; use `probe --type tts`.

```bash
./lunatic-local catalog --hardware apple-silicon --type tts --json
./lunatic-local probe --type tts --json
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-1.7B-Base "Hello world." --ref-audio ref.wav --lang english --out out.wav
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice "Hello world." --voice ryan --lang english --out out.wav
./lunatic-local serve /path/to/Qwen3-TTS-12Hz-1.7B-Base --host 127.0.0.1 --port 8080 --quant q8_0
./perf_tts --model /path/to/Qwen3-TTS-12Hz-1.7B-Base --ref-wav ref.wav --text "Hello world." --asr-model /path/to/cohere-transcribe-2.0-nano
```

- Native GPU acceleration targets **Apple Silicon Metal** (`metal` / `gpu` feature, Metal 4 & Metal 3; `crates/model/src/qwen3_tts_gpu.rs`), **AMD RDNA 3/3.5 Wave32 Vulkan** (`vulkan` / `gpu` feature on Linux; `crates/model/src/qwen3_tts_vk.rs` + `crates/kernels/src/tts.rs` + `crates/vk/shaders/tts_ops.comp` — catalog lists `amd-rdna-apu` and `amd-rdna-dgpu`) and **NVIDIA CUDA** (`cuda` feature; `crates/cuda/src/qwen3_tts.rs` + `crates/cuda/cu/tts_ops.cu`, `sm_86` RTX 3090 and `sm_120a`/`sm_121a` Blackwell — catalog lists `apple-silicon` + the CUDA targets), with a pure-Rust **CPU FP32 oracle** (`--cpu` / `TtsEngine::load_cpu`). The Mimi ICL encoder remains unimplemented; voice cloning uses X-vector ECAPA-TDNN conditioning (CPU, shared by Metal, Vulkan and CUDA).
- **Vulkan TTS engine (`Qwen3TtsVulkan`):** direct port of the Metal engine; requires 32-lane subgroups (RDNA Wave32, requested through `subgroupSizeControl`), otherwise `TtsEngine::load` fails with an explicit error (Intel XMX SIMD16 is not listed for TTS). Shares the `.lunatic-tts-<quant>-v1.ttsc` packed-weight cache, the CPU FP32 ECAPA-TDNN encoder and the host `TtsRng`/sampler. The shaders are split into three modules over a shared header (`crates/vk/shaders/tts_common.glsl` → `tts_ops.comp`, `tts_conv.comp`, `tts_sampler.comp`, compiled by `crates/kernels/build.rs` and wrapped by `crates/kernels/src/tts.rs`) so the linear/norm pipelines keep only 256 B of static shared memory and full workgroup occupancy, while the conv and sampler modules own their tile/vocabulary scratch. Recorded command buffers replay the 28-layer Talker decode (`FrameState` buffer carries dynamic position / sequence length), a single prefill recording handles any 1–16 token chunk (`GpuWeight::record_dyn`, dynamic `seq_len`), the 15-step Code Predictor chain (OP 21 sampler + OP 7 gather + OP 24 next-Talker embedding) runs in one submission per frame, and the 12 Hz SWA=72 vocoder uses race-free immutable-history convolutions plus shared-memory tiled conv/transposed-conv kernels: OP 25 is 256 timesteps × 32 channels × 16-input tiles (2 timesteps and 2 output-channel tiles per thread), OP 26/27 are 32 blocks × 32 channels × 32-input tiles (one kernel offset per workgroup). Vocoder conv weights are uploaded channel-major (`[in_c][k][out_c]` / `[k][in_c][out_c]`) so every vec4 is one aligned 8-byte f16 global load (`LDS.128` shared reads). Linear GEMVs use 64-bit `uvec2` weight loads with 4-way accumulator unrolling and `q8_0` weights quantized with the shared `quantize_q8_0_rows`. Single-token decode (Talker and Code Predictor steps 1..14) uses the fused **OP 30** kernel (QK-RMSNorm + split-half RoPE + KV write + GQA attention in one `32 × (n_q + n_kv)`-thread workgroup, `memoryBarrierBuffer` + barrier between the KV write and the query reads), replacing the OP 3 + OP 4 dispatch pair; head_dim 64/128 only (other geometries keep the split path). The on-GPU top-k sampler keeps each thread's logits in registers with double-buffered subgroup maxima (one barrier per pass). Verified on AMD Radeon 890M (Ryzen AI 9 HX 370) against the CPU FP32 oracle: greedy 4-frame max sample diff `1e-6`, prefix-cache hit, cancellation and streaming HTTP `/v1/audio/speech` (WAV + chunked PCM). Measured on `Qwen3-TTS-12Hz-0.6B-CustomVoice` warm `.ttsc` (`--max-tokens 400`, `eos`, `--chunk-frames 4`): `q8_0` 78 frames in ~2.98 s (**RTF ~0.478, ~2.10× real time, ~38 ms/frame, median TTFA ~0.21 s**); `f16` 76 frames in ~4.29 s (RTF ~0.71, ~1.41× RT). Warm `q8_0` stages: talker decode ~7.5 ms/token (GEMV ~5.8 ms = 81 GB/s, at the APU's DRAM read bandwidth), Code Predictor ~20.6 ms/frame (GEMV ~17 ms), vocoder ~25 ms per 4-frame chunk; GEMV weight traffic (~1.75 GB per frame at `q8_0`) is the floor. Tests: `cargo test --locked -p model --lib qwen3_tts_vk::tests` (fused OP 30 vs split OP 3+4 parity, skipped without a 32-lane GPU), `cargo test --locked -p lunatic-tts --test live vulkan_tests` (device enumeration, all-ops shader compile, synthetic checkpoint F16/Q8 parity + CP fast-chain and GPU-sampler equivalence + vocoder determinism + end-to-end prefix cache, skipped cleanly without a 32-lane Vulkan GPU) and `QWEN3_TTS_DIR=<checkpoint> cargo test --release --locked -p lunatic-tts --test live vulkan_tests::vulkan_real_checkpoint_greedy_matches_cpu_oracle -- --ignored --nocapture` (real-checkpoint greedy parity, prefix cache and cancellation).
- **CUDA TTS engine (`Qwen3TtsCuda`):** same FP16-matrix-weight / FP32-activation precision as Metal (`--quant q8_0` quantizes Talker + Code Predictor to Q8_0 with F16 vocoder; `--quant f16` uses F16 everywhere), shares the `.lunatic-tts-<quant>-v1.ttsc` cache, projects prompt text in FP32 on the GPU (`tts_gemm_f32`), runs the 28-layer Talker (16-row chunked prefill + single-token decode), the 5-layer 15-step Code Predictor, and the streaming 12 Hz `SWA=72` vocoder (BT=4 `tts_causal_conv4` / `tts_conv_t_oa4` kernels); sampling runs on the host with the shared `TtsRng`/sampler so greedy/seeded output matches the CPU oracle given matching logits. `--device <N>` / `LUNATIC_CUDA_DEVICE` selects the GPU ordinal. CUDA Graphs capture the 28-layer Talker decode (device-side position buffer) and the 15-step Code Predictor chain (on-GPU sampler `tts_sample` + embedding gather + fused next-Talker embedding) — 2 graph replays + 2 syncs per token; GPU FP32 prompt projection (prep 197 → <1 ms). The vocoder's linears, pre-transformer layers, 1×1 residual convs, k=7 causal convs and overlap-add transposed-conv upsamplers run as Tensor-Core `HMMA.16816.F32.F16` kernels (`tts_gemm_hmma_f16`, `tts_conv_hmma_f16`, `tts_conv_t_oa_hmma_f16`: f32 activations staged as f16 in shared, FP32 accumulation, f32 output) — scoped to the vocoder because Talker/CP intermediates can exceed f16 range (~5×10⁴); Talker/CP stay FP32 (warp GEMVs + tiled GEMMs). M=1 decode uses the rewritten 8-warp 4-key-tile `tts_attn` (61 → 14.9 µs at 513 keys) and two fused decode nodes, `tts_rope_attn` (QK-RMSNorm + RoPE + KV write + attention, current K/V in shared) and `tts_gemv_down_gu_{q8_0,f16}_warp` (SwiGLU + down GEMV, shared `s_swi[6144]`); both apply only when `seq_len == 1` (multi-token prefill/vocoder keep the separate kernels because fusing the KV write into attention would race across token blocks). RMSNorm/add-RMSNorm are `float4` 256-thread (2.8 µs/call). Prefill / multi-token steps use the pipelined BK=128 FP32 tiled GEMMs `tts_gemm_{q8_0,f16}_tile32_q{1,2}` (vectorized `float4`/`uint32` staging, explicit sequential `fmaf` chains for cross-variant bit-determinism, 8/16-token tile height so small-out shapes get 2× blocks; `PREFILL_CHUNK = 64`), CP step 0 (m=2) uses `tts_gemv_{q8_0,f16}_warp2`, and `tts_rope_attn` (warp-per-vector prologue with no block barriers for norm/rope, single-barrier merge) reads precomputed f32 RoPE cos/sin tables (host-built in f64 from config `rope_theta`). Measured on 1× RTX 3090 (`Qwen3-TTS-12Hz-0.6B-CustomVoice`, `--chunk-frames 4`, warm `.ttsc`): `q8_0` **TTFA `25.7–29.9 ms` (long-prompt prefill 8.8 ms), RTF `0.064–0.069` (`14.5–15.5× real time`; 2.68× faster than the first CUDA version, ~350–950× faster than the CPU FP32 oracle)**, `f16` RTF `0.082–0.083` (12.0–12.1×; prefill 5.6 ms); F16 engine 1,692 MiB GPU / 3.4 GiB RSS; greedy 4-frame WAV matches the CPU oracle to `5e-6`; `perf_tts --asr-model cohere-transcribe-2.0-nano` round-trips exactly. On RTX 4090 (`m = 1` GEMVs use split-K=2 `tts_gemv_{q8_0,f16}_warp_sk`): 0.6B `q8_0` RTF `0.050–0.051` (`19.5–19.9×`, TTFA `19.8–20.4 ms`), `f16` `0.070`; 1.7B `q8_0` `0.068–0.074` (`13.6–14.8×`, TTFA `27.5 ms`), `f16` `0.099–0.102`. Tests: `cuda --test qwen3_tts_cuda` (kernel parity incl. HMMA gemm/conv/conv_t_oa, tiled conv/gemm, sampler semantics + live CPU parity + 5 ignored micro-benchmarks) and `lunatic-tts --test cuda_live` (device enumeration, determinism + prefix reuse, greedy parity), both needing `QWEN3_TTS_DIR=<checkpoint>` for the live checks. Recipe: [`recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md`](recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md).
- `GET /v1/models` reports `surfaces: ["audio/speech"]`. `POST /v1/audio/speech` accepts JSON (with optional `ref_audio_base64`) or `multipart/form-data` (`ref_audio` WAV), enforces a 16 MiB body limit (HTTP 413), returns HTTP 400 on invalid inputs/combinations (including streaming WAV — use `response_format: "pcm"` with `stream: true`), and emits the chunked EOF marker only on verified clean EOS completion.
- Packed Talker + Code Predictor weights are cached atomically in `.lunatic-tts-<quant>-v1.ttsc` (magic `LTTS\x01`). Set `LUNATIC_TTS_CACHE=0` to disable or `LUNATIC_TTS_CACHE_DIR=<dir>` to override the cache location.

### Speech recognition (ASR)

For speech, use a **checkpoint directory** with `config.json`, tokenizer and safetensors, not a GGUF file. Keep Nemotron's `processor_config.json`. Do not run GGUF `info` on these directories.

```bash
./lunatic-local catalog --hardware intel-arc --type asr --json
./lunatic-local catalog --hardware x86-cpu --type asr --json
./lunatic-local probe --type asr --json
./lunatic-local transcribe models/cohere-transcribe-2.0-nano audio.wav --lang en --device cpu
./lunatic-local serve models/whisper-large-v3 --host 127.0.0.1 --port 8080 --quant q4_1
./lunatic-local transcribe models/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en
./lunatic-local transcribe models/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate
```

- `catalog` is a static list of presets, not a scan of installed checkpoints. `probe` checks hardware and estimates memory including scratch. Use `models.asr[]` rows with `runnable: true` and `transcribes: true` for a transcription model (`transcribes: false` rows are diarisers, used through `diarize` or `--diarizer`); `--all` includes oversized presets but cannot enable unsupported kernels. Check actual free memory separately. The CLI and server default to `q4_1`.
- Metal, NVIDIA CUDA, Intel XMX (SIMD16 plus SIMD32) and AMD WMMA (Wave32) run Cohere Transcribe 2.0 Nano / Full, Nemotron 3.5 ASR Streaming 0.6B and Whisper Large v3 Turbo / Large v3. `--device` selects a CUDA ordinal; Vulkan uses physical device zero. RTX 4090 (`sm_89`, runs the `sm_86` cubin) measured with `--warmup 1 --runs 5` on the official 10.02 s / 25.68 s FLEURS EN clips: Cohere Full `q8_0` **29.97 / 51.78 ms** (`334.3× / 496.0×`), Nano `q8_0` **13.33 / 25.22 ms** (`751.7× / 1018.4×`), Whisper v3 `q8_0` **86.84 / 136.05 ms**, Whisper Turbo `q4_1` **30.49 / 35.33 ms** (`328.7× / 726.9×`, `3,403–3,992 tok/s` decode), Nemotron 3.5 ASR `q4_1` **10.56 / 17.45 ms** (Whisper/Nemotron log-mel frontends evaluate 4 frames per thread with lane-wise arrays, bit-identical, `12.4 → 1.5 ms` / `17.9 → 2.4 ms`) — see [docs/BENCHMARKS.md](docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
- **Nemotron 3.5 Transcribe 30B-A4B (`nemotron_h_moe_transcribe`):** loads NVIDIA's official GGUF pair (`...-Encoder-F16.gguf` PEE + `...-IQ4_NL.gguf` 52L LLM) on Linux Vulkan AMD RDNA 3/3.5 Wave32 WMMA (`--features vulkan`, `gpu.supports_asr()` + `coopmat.f16_m == 16`, ~20.9 GiB GPU-resident with MTP) and on zero-`cuBLAS` CUDA. The PEE encoder (32L ASR transformer + 31L diarizer + speaker fusion + projector) uses Wave32 WMMA F16 GEMMs with RNE output (`qwen4_mm` `DIAR_F16_RNE`), `pee_attn_d128.comp` bidirectional FlashAttention, and `nemotron_pee_ops.comp`; audio embeddings splice into the LLM prompt via `NemotronHGpu::prefill_embeddings` (which also prefills MTP KV from shifted prompt embeddings). Greedy decode uses the inline `blk.52.nextn.*` MTP block: compact Q4_0 full-vocab draft head, up to 3 drafts per round, lossless `step_m_verify` against exact BF16 trunk logits (`greedy_decode_from_prefill`), with `NEMOTRON_MTP=0` / `NEMOTRON_MTP_DRAFT` / `NEMOTRON_MTP_VOCAB` overrides; RDNA prefill uses `128×128` dense tiles and skips unused 16-column WMMA subgroups in grouped MoE tiles with `cnt ≤ 16`; per-request state reset clears only Mamba bank 0 with a device-side fill. Long-form audio uses 500-frame core + 50-frame context windows; Linux Vulkan prefills above 256 tokens are split into 64-dispatch `record_chain` submissions to stay under AMD's 2 s / Xe's 5 s compute timeouts. Supports `/v1/audio/translations` (DE→EN tested). See the [AMD RDNA 3.5 recipe](recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md) (Radeon 890M: 10 s EN `1.11 s` / `9.0×`, 25.7 s EN `2.01 s` / `12.8×`, DE `1.34 s` / `7.5×`, DE→EN `1.05 s` / `9.5×`, 28 FLEURS clips `51.12 s` / `9.6×` pooled; 28/28 transcripts identical with `NEMOTRON_MTP=0`).
- **x86_64 CPU** runs **Cohere Transcribe 2.0 Nano and Full** and **OpenAI Whisper Large v3 / v3 Turbo** (`--no-default-features --features cpu`, or the default build on a host with no ASR-capable GPU). Use `--device cpu` / `AsrEngine::load_cpu` explicitly, or let auto-selection fall back for validated Cohere Nano/Full and standard Whisper geometries (head_dim 64, vocab 51865/51866, 1500 source positions; Nemotron families stay GPU-only). Dispatch/threads can be overridden with `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` and `LUNATIC_ASR_THREADS=<N>`. The faster AVX2 integer-dot decoder GEMV (int8-quantized activations; slightly different numerics) is enabled automatically on AVX2/AVX-512; disable it with `LUNATIC_ASR_ACT_Q8=0` (`auto` follows the SIMD path, `=1` forces it and errors with `LUNATIC_ASR_SIMD=scalar`). `probe`/`catalog` report the `x86-cpu` target and RAM-budgeted rows for those models (`q4_0`, `q4_1`, `q5_0`, `q8_0`, `f16`, `bf16`, `hybrid`).
- **Whisper CPU notes:** the Whisper CPU engine (`crates/model/src/whisper_cpu.rs`, `WhisperCpu`) reuses the Mel frontend, tokenizer and packed `.asrc` cache (`whisper-cpu-<enc>-<dec>` variant, separate from the GPU `whisper-*` cache), with single-pass block-16 AVX-512 online FlashAttention (`dh=64`, 4-query encoder + single-query F16-KV decoder, zero heap allocation), FP16 cross-KV cache (`vcvtps2ph`/`vcvtph2ps` halving cross-attention DRAM traffic from 492 → 246 MB/tok at `T=1500`), in-register `4×16` AVX-512 VNNI GEMM output transpose, lock-free pool dispatch, AVX-512/AVX2 GELU & LayerNorm, batched 4-token prompt prefill (`gemv_batch` + batched cross-attention), pre-packed `Q8_0` AVX-512 VNNI cross-KV projection sharing `enc_out` across all 32 decoder layers, and automatic AVX-512 VNNI `Q4_1` / `Q8_0` encoder GEMMs for standard Large v3 / Turbo geometries (`LUNATIC_ASR_VNNI=decoder` keeps f32 encoder GEMMs). By default it encodes the classic 30 s / 1500-frame window for exact OpenAI/HF and GPU parity; set `WHISPER_DYNAMIC=1` to trim trailing silence to a multiple of 64 encoder frames (`~2.3–2.8×` faster on short clips, may change punctuation/casing). Release numbers on an AMD Ryzen AI 9 HX 370 (Strix Point, 12C AVX-512 VNNI, 12 threads, 11 s JFK clip): Large v3 `q4_1` **`1.69 s` (`6.5× RT`, `77.2 tok/s` decode)** and **`725 ms` (`15.2× RT`, `92.0 tok/s`)** with `WHISPER_DYNAMIC=1`; Large v3 `q8_0` **`1.75 s` (`6.3× RT`, `59.1 tok/s`)** / **`804 ms` (`13.7× RT` dynamic)**; Large v3 `hybrid` `2.86 s` (`3.8× RT`) / `1.26 s` (`8.7× RT` dynamic); Large v3 Turbo `q4_1` **`1.26 s` (`8.7× RT`, `466 tok/s`)** / **`461 ms` (`23.8× RT`, `539 tok/s`)** dynamic (Turbo `q8_0`: **`1.30 s` / `467 ms`**). Transcripts matched the Vulkan GPU engine on Large v3 & Turbo (`q4_1`/`q8_0`/`f16`/`hybrid` on JFK + 44 s chunked audio, **28/28** exact on Large v3 `q4_1` and **27/28** on `q8_0` across the 14-language FLEURS validation set). See the [Whisper CPU recipe](recipes/whisper-v3/whisper-v3-cpu.md).
- **CPU VNNI (AVX2 / AVX-512):** `probe --type asr --json` reports `avx_vnni` and `avx_vnni_int8`. With int8 activations, `LUNATIC_ASR_VNNI=auto` enables supported Q4/Q8 decoder dots and Full Q4_1 int8 GEMMs. On AVX-512 hosts with `avx512_vnni`, `auto` enables 512-bit AVX-512 VNNI int8 decoder dots across `q4_0`/`q4_1`/`q5_0`/`q8_0` (`AVX-512 VNNI GEMV`) plus the 512-bit AVX-512 VNNI Q4_1 encoder GEMM for Full Q4_1:Q4_1 (`AVX-512 VNNI GEMM + GEMV`). `decoder` preserves floating-point encoder activations; `0` disables VNNI. `avx2` opts into AVX2-only Q4_1 int8 encoder and decoder arithmetic on the AVX2 path (ignored on AVX-512). On Linux hybrid CPUs worker auto-selection accounts for CPUs outside L3; explicit thread overrides take priority. `1` also permits experimental Nano/mixed Q4_1 GEMMs (transcripts may change) and Q5_0 decoder dots. See the [CPU recipe](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md).
- Poll `GET /health`, then check `GET /v1/models` for `data[0].surfaces`. Send multipart `file` and optional `language` to `POST /v1/audio/transcriptions`. `POST /v1/audio/translations` to English is supported by full Whisper Large v3 (not Turbo) and Nemotron 3.5 Transcribe 30B-A4B; Cohere Transcribe 2.0, Nemotron 3.5 ASR and Whisper Turbo return HTTP 400 for translation.
- **Speaker diarisation (Apple Silicon Metal, AMD RDNA 3/3.5 WMMA Vulkan, Intel Arc XMX Vulkan & NVIDIA CUDA)** with `nvidia/Nemotron-3-Diarization` (up to 8 speakers, whole recordings). The model labels speakers and does not transcribe: `catalog`/`probe` rows for `nemotron-3-diarization` carry `"transcribes": false` and list `apple-silicon`, `amd-rdna-apu`, `amd-rdna-dgpu`, `intel-arc`, `nvidia-blackwell` (`RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`), `nvidia-ampere` (`RTX 3090`, `RTX 4090`), `nvidia-dgx-spark` and `nvidia-n1x` (`GB10` / `N1X`) (`f16`). CPU diarization is not supported. RTX 4090: `10.3 ms` (`9,513×` RTFx) for the 97.6 s demo clip and `660 ms` (`9,055×`) for the 99.67 min tiled clip; RTX 3090 was `20.4 ms` / `1.19 s`.
  - `./lunatic-local diarize <diar_dir> <audio> [--device N] [--format rttm|json] [--threshold 0.5] [--min-speaker-s 5] [--probs-out file.npy]` prints speaker segments, speakers lettered `A`, `B`, ... in order of first appearance; slots with under `--min-speaker-s` seconds of speech are dropped. Silence, empty or sub-10 ms audio gives no segments.
  - `./lunatic-local transcribe <asr_dir> --diarizer <diar_dir> [--device N] [--response-format text|verbose_json|diarized_json] <audio>` and `./lunatic-local serve <asr_dir> --diarizer <diar_dir> [--device N]` load the diariser beside Cohere Transcribe 2.0 or Nemotron 3.5 ASR and give each word one speaker. `--diarizer` is refused (exit 2, or HTTP 400) for Whisper, `--device cpu`, and builds without Metal, Vulkan or CUDA.
  - HTTP: `POST /v1/audio/transcriptions` with `response_format=diarized_json` always diarises (segments of type `transcript.text.segment` with `speaker`, plus `words` and `speakers`). `response_format=verbose_json` with `diarize=true` (or `1`, `yes`) adds a `speaker` to each word, one segment per speaker turn, `speakers` and `usage.diar_ms`. Without `--diarizer` on the server such a request returns HTTP 400. Requests without diarisation are unchanged, and requests run one at a time.
  - Benchmark with `perf_diar --model <diar_dir> --wav <file> [--device N] [--runs N] [--warmup N] [--profile] [--parity <ref_clip_dir>] [--json]` (build on CUDA with `cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_diar`). Numbers and method: [docs/BENCHMARKS.md](docs/BENCHMARKS.md); [Apple Silicon recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-apple-silicon.md); [AMD RDNA 3.5 recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md); [Intel Arc B390 recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-arc-b390.md); [NVIDIA Ampere CUDA recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-rtx3090.md); [Blackwell CUDA recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-blackwell.md); [DGX Spark recipe](recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md).
- **Speaker voice ID (native CUDA on `sm_86`/`sm_120a`/`sm_121a`, pure CPU elsewhere)** with `speechbrain-ecapa-voxceleb`: 80-bin SpeechBrain fbank + FP32 ECAPA-TDNN + `mean_var_norm_emb` (192-d unit embeddings) from a `ecapa_tdnn_speaker` checkpoint directory exported by `tools/voice_id_reference/export_ecapa.py` (pinned upstream revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`). Stateless: callers read embeddings (`embed-voice`, `POST /v1/audio/embeddings`) or pass inline `candidates` for open-set matching (`identify-voice`, `POST /v1/audio/voiceprints/identify`), and diarised requests add `identify_speakers`/`return_speaker_embeddings` with `--speaker-model`. `catalog`/`probe` list it as `speechbrain-ecapa-voxceleb` (`arch: ecapa_tdnn_speaker`, `transcribes: false`, CPU on every target); see the next section for the full CLI, HTTP, proxy and calibration summary.
- **Whisper silence/loop suppression & pure-Rust Silero VAD v5/v6:** All three Whisper backends (CPU, Metal/Vulkan, CUDA) compute `<|nospeech|>` / `<|nocaptions|>` probability at `<|startoftranscript|>`, mean token `avg_logprob`, `compression_ratio`, and trailing token-repeat early stopping, suppressing silence hallucinations and loops and emitting `no_speech_prob`, `avg_logprob`, and `compression_ratio` on `verbose_json` `segments[0]`. Tunable via `--no-whisper-filter` (or `LUNATIC_WHISPER_NO_FILTER=1`), `--no-speech-threshold <F>` (default `0.6`, `1.0` disables silence gate), `--logprob-threshold <F>` (default `-1.0`), and `--compression-ratio-threshold <F>` (default `2.4`), plus per-request HTTP/JSONL fields (`whisper_filter`, `no_speech_threshold`, `logprob_threshold` / `log_prob_threshold`, `compression_ratio_threshold`) and `TranscribeOptions::whisper_filter`. For always-on multi-mic workloads, place `ggml-silero-v5.1.2.bin` / `ggml-silero-v6.2.0.bin` or `silero-vad-v5.safetensors` next to the model/binary (or pass `--vad-model <path>` / `LUNATIC_VAD_MODEL`): Silero VAD runs lock-free on CPU *before* `engines.lock()` (default-on for Whisper unless `--no-vad`, opt-in via `--vad` or HTTP `vad_filter=true` for Cohere/Nemotron), tunable via `--vad-threshold <F>` (`0.5`), `--vad-min-speech-ms <MS>` (`100`), `--vad-min-silence-ms <MS>` (`500`), `--vad-pad-ms <MS>` (`400`) and matching per-request HTTP/JSONL overrides, all supported in `proxy` YAML `models.<id>.args`.
- Reuse checkpoint-local `.lunatic-*.asrc` packed weights (`cohere-cpu-<enc>-<dec>` and `whisper-cpu-<enc>-<dec>` are the separate x86 CPU cache variants). Cache files are per quantization, not audio or transcript storage. `LUNATIC_ASR_CACHE=0` bypasses reads and writes. GGUF `.qsc` instructions below apply to language models, not speech.

### Speaker Voice ID (`speechbrain-ecapa-voxceleb`, CUDA or CPU)

- **Checkpoint & compatibility:** export `speechbrain/spkrec-ecapa-voxceleb` revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` with `python3 tools/voice_id_reference/export_ecapa.py --out-dir <spk_dir> [--fixture-wav clip16k.wav --fixture-out <ref_dir>]`. The checkpoint directory holds `config.json` (`model_type: "ecapa_tdnn_speaker"`, architecture, fbank, `frontend_version: 1`, `weights_sha256`, optional calibrated `operating_point`) and `model.safetensors` (83,246,892 bytes, SHA-256 `1e730b868567dc6b6cddb5c842112797ee27cc005d1609f4a6889523b62aa826` for the pinned export; `model_key: ecapa_tdnn_speaker:v1:192:1e730b868567dc6b`). Every load re-hashes the weights and fails closed on mismatch. `catalog`/`probe` list it as `speechbrain-ecapa-voxceleb` (`arch: ecapa_tdnn_speaker`, `transcribes: false`, `"80-bin fbank + ECAPA-TDNN (192-d speaker embedding)"` CPU row on every target); it does not transcribe.
- **CLI:** `./lunatic-local embed-voice <spk_dir> <audio> [--vad-model <path>] [--json]` (needs >= 500 ms measured speech, else `insufficient_speech`); `./lunatic-local identify-voice <spk_dir> <audio> --candidates <file.json> [--threshold <F>] [--margin <F>] [--min-speech-ms <MS>] [--vad-model <path>] [--json]`; `./lunatic-local serve <spk_dir> [--host <ip>] [--port N] [--served-model-name <NAME>] [--vad-model <path>]` runs the standalone Voice ID HTTP server. Candidates JSON is `[{"id","name"?,"model_key","embeddings":[[192 floats]]}]` with max 1,000 candidates, 16 embeddings each, 4,096 total per request, 128-byte `id`/`name`, unique ids, finite non-zero vectors (L2-normalized on ingest). `identify-voice` prints `matched|unknown|ambiguous|insufficient_audio|unavailable` plus `speech_ms` (and `voiceprint_id`/`name` when matched).
- **Diarised attribution:** `serve <asr_dir> --diarizer <diar_dir> --speaker-model <spk_dir>` (and `transcribe`/`diarize --format json --speaker-model <spk_dir>`). HTTP transcription fields `identify_speakers`, `return_speaker_embeddings`, `candidates`, `accept_threshold`, `ambiguity_margin`, `min_speech_ms` (query or multipart) require a diarised response (`response_format=diarized_json`, or `verbose_json` with `diarize=true`) and a server started with `--speaker-model` (else `400 voice_id_disabled` / `unsupported_output_mode` / `invalid_request`). Responses add top-level `speaker_identities` and `speaker_embeddings` (plus `usage.voice_id_ms` on `verbose_json`, `timing.voice_id_ms` on `diarize` JSON). On `diarize`, `--threshold` stays the diariser's speaker threshold and **`--accept-threshold`** (with `--margin`, `--min-speech-ms`, `--identify-speakers`, `--candidates`, `--return-speaker-embeddings`) is Voice ID's; on `transcribe` `--threshold`/`--margin`/`--min-speech-ms` are Voice ID overrides alongside `--speaker-model`, `--identify-speakers`, `--candidates`, `--return-speaker-embeddings`. Requests without `--speaker-model` keep byte-identical schemas and pay zero Voice ID compute.
- **Fail-closed uncalibrated policy:** `embed-voice`, `POST /v1/audio/embeddings` and `return_speaker_embeddings=true` work unconditionally; `identify-voice`, `identify_speakers=true` and `POST /v1/audio/voiceprints/identify` return `400 model_uncalibrated` unless `config.json` has `operating_point` or the caller supplies **both** `accept_threshold` and `ambiguity_margin` (defaults when overriding an uncalibrated model: `min_speech_ms = 1500`, `overlap_threshold = 0.3`). The pinned exporter keeps `OPERATING_POINT = None` — **Milestone D calibration on LibriSpeech + VoxConverse/AMI is still pending**, so the checkpoint is uncalibrated and matching fails closed. Do not treat targets or Apple Silicon CPU timings as dataset accuracy.
- **CUDA engine (`cuda::EcapaCuda`, `crates/cuda/src/voice_id.rs` + `crates/cuda/cu/voice_id_ops.cu`, zero cuBLAS):** `SpeakerEmbeddingEngine::load` auto-selects it when built with `--features cuda` and a GPU is present (`LUNATIC_CUDA_DEVICE` picks the ordinal; `--device <N|cpu|auto>` on `embed-voice`, `identify-voice`, `serve <spk_dir>` and `perf_voice_id`, and the ASR `--device` also applies to `transcribe --speaker-model`; `load_cpu` / `load_cuda` in Rust). The CPU fbank tables (Hann window, direct-DFT cos/sin, mel filterbank) are uploaded as FP32 and the frontend runs on the GPU (`vi_fbank_db` per-frame DFT + mel + `10 log10`, `vi_fbank_norm` `top_db` floor + per-mel sentence mean); every Conv1d is im2col with PyTorch reflect padding (`vi_im2col_reflect`) + a 128x128x8 tiled FP32 GEMM (`vi_gemm`, ~4.3 TFLOPS on an RTX 3090, zero tensor cores), followed by fused ReLU/BN/Tanh (`vi_post`), the Res2Net split chaining, the SE time-mean/sigmoid scale, the global-context ASP (`vi_stats`, `vi_softmax_time`) and `mean_var_norm_emb` + L2 (`vi_finalize`). Agreement with the CPU engine on the real checkpoint is `cosine 1.00000000`, max `|diff|` `<= 7.6e-6` over 1–45 s clips (GPU fbank vs CPU fbank `<= 6.6e-4`), so candidate profiles are interchangeable across backends. Measured on an RTX 3090 (`sm_86`, CUDA 13.5): **9.0 ms** (1.5 s clip), **10.5 ms** (5 s), **15.3 ms** (15 s), **23 ms** (30 s, RTFx ~1300), **41 ms** (45 s, two 15 s windows), ~340 MiB device memory, versus **603 ms / 1.9 s / 7.2 s / 16.1 s / 20.9 s** on the host's 8-core x86 CPU (RTFx 1.9–2.7) and `340.8 ms / 6.4 s` on an Apple M4. Tests: `crates/cuda/tests/voice_id_cuda.rs` (`ecapa_cuda_matches_cpu_on_tiny_checkpoint`, `ecapa_cuda_fbank_matches_cpu_frontend`, `vi_gemm_matches_cpu_reference`; `VOICE_ID_DIR=<spk_dir> ... --ignored` for `ecapa_cuda_matches_cpu_and_latency_on_real_checkpoint` and the layer-by-layer `ecapa_cuda_tap_parity_on_real_checkpoint`). The model crate exposes `EcapaTdnn::fbank()` / `tables()` and `forward_fbank_taps` (`#[doc(hidden)]`) for these parity checks.
- **Measured CPU performance & parity (Apple M4 10-core, 16 GiB, macOS 26.6.2, `perf_voice_id` from commit `7893c68`, `--release --no-default-features --features cpu`):** `perf_voice_id --model <spk_dir> --wav <wav> --runs 3 --warmup 1` gives cold load 141.7–184.2 ms, embedding median 340.8 ms / 4.4× RT on the 1.5 s SpeechBrain fixture (344.7 ms / 4.4× synthetic 1.5 s; 1056 ms / 4.7× at 5 s; 3166 ms / 4.7× at 15 s; 6390 ms / 4.7× at 30 s), peak RSS 170.7 MB (1.5 s) → 240.5 MB (15 s) → 405.5 MB (30 s), and gallery matching 0.0049 / 0.0223 / 0.0443 / 0.4410 ms at 10 / 50 / 100 / 1,000 candidates (~205k / ~45k / ~23k / ~2.3k matches/s). Golden parity (`--parity`, and `VOICE_ID_REF_DIR=<ref_dir> cargo test --release --locked --no-default-features -p model --lib speechbrain_reference_parity -- --ignored --nocapture`): fbank max |diff| 3.43e-5, embedding max |diff| 6.71e-7, cosine 1.000000. x86-64 is **not measured** here. Numbers, method, recipe, proxy YAML, calibration harness (`tools/voice_id_reference/eval_voice_id.py`) and limitations (non-authentication, overlap/short-speech/spoofing, biometric data): [recipes/voice-id/README.md](recipes/voice-id/README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md#voice-id-speechbrain-ecapa-tdnn-speaker-embeddings-on-apple-silicon-cpu).

### Muse Glimmer 1.5 CUDA (RTX 3090 `sm_86`, `TP=1|2|4`)

- Follow the [RTX 3090 recipe](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md). Use the official Q4_K GGUF (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) plus sibling/`--draft` `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`; `serve` auto-discovers the drafter when `--n-draft` is nonzero.
- Use `--tp 1`, `--tp 2` or `--tp 4`. Without `--devices` or `LUNATIC_DEVICES`, TP pairs prefer P2P, then the widest negotiated PCIe links reported by Linux sysfs for host staging, then bus proximity. Check the printed GPU ordinals; specify `--devices 3,4,5,6` (for example) to pin a set. A single x8 link can limit the whole group.
- Layer weights use one tiled Q4_K copy for verify (`2 <= M <= 16`), prefill (`M > 16`), and `M=1` decode. Grouped attention and FFN projections share split-K scratch until their consumers finish. Set `LUNATIC_GLIMMER_TILED=0` to use canonical row-major kernels.
- Immutable tiles may use 4-byte Q4_K headers instead of 16 bytes. `compact_q4k_headers` must validate every group and both FP16 bit ranges before packing; fall back for the whole matrix on any mismatch. Keep `.qsc` and the mutable draft shortlist in their standard formats. `compact_base` is zero for standard tiles, otherwise one plus the minimum scale bit pattern; tiled prefill passes its negation as `fmt`.
- On `sm_86`, `gl_prefill_q4k_64x128` and `gl_prefill_q4k_compact_64x128` handle tiled Q4_K prefill for `N % 128 == 0`. Keep the split-K heuristic based on 128-token tiles even though the launch now covers 64 tokens per CTA. Verify changes with `CUDA_SM=sm_86 GLIMMER_TOY_Q4K=1 cargo test --release --no-default-features --features cuda -p cuda --test glimmer_smoke` (includes exact split-plane comparisons).
- For TP prefills of at least 256 rows, `project_residual` overlaps projection, FP8 transfer and normalization when every slice fits the DMA thresholds. Plan split-K using the **full chunk**, not each slice. Keep the same slice boundaries on every rank and fewer in-flight slices than the four ring slots. Run `CUDA_SM=sm_86 GLIMMER_TEST_DEV=0 cargo test --release --no-default-features --features cuda -p cuda --test glimmer_smoke glimmer_tp_prefill_pipeline_parity -- --ignored` on two consecutive GPUs to compare logits and DFlash taps against serial FP8.
- DFlash-2 greedy decoding uses block 16 by default; override with `LUNATIC_DFLASH_BLOCK=2..16`. Positive-temperature requests use standard target sampling. Draft Q4_K/BF16 weights are tiled/HMMA-accelerated automatically when free VRAM allows (disable with `LUNATIC_DFLASH_TILED=0`).
- On `sm_86` TP=1/2/4, Glimmer DFlash-2 uses a 102,400-row draft shortlist and best-first tree verification. Set `LUNATIC_GLIMMER_TREE=0` before loading to use the previous linear chain and 65,536-row shortlist. `LUNATIC_DFLASH_VOCAB=0` selects the full vocabulary. Update both tiled and canonical rows when changing the dynamic ring; reset must restore the initial rows.
- For trees, `frame[2]` enables the 16 ancestor masks starting at word 3. Keep physical KV slots separate from logical RoPE positions. Propagate parents to every rank, compact KV on every rank and gather taps only on rank zero. TP=4 uses eight local query heads per KV head: the two MMA row groups in a warp need separate masks. With both sidecars built, export `CUDA_SM=sm_86 GLIMMER_TEST_GGUF=/absolute/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`. Run `cargo test --release --no-default-features --features cuda -p cuda --lib glimmer_q4k:: -- --include-ignored --test-threads=1` for sibling isolation and SWA wrap, then `cargo test --release --no-default-features --features cuda -p cuda --test glimmer_smoke glimmer_dflash_reset_parity -- --ignored` for two 512-token generations against greedy decode. To check distributed KV compaction and graph replay, run `GLIMMER_TEST_DEV=0 GLIMMER_TEST_TP=4 cargo test --release --no-default-features --features cuda -p cuda --lib tp_tree_gather -- --ignored` (repeat with `GLIMMER_TEST_TP=2`; select consecutive free GPUs starting at `GLIMMER_TEST_DEV`).
- Compare greedy block verification with sequential decode using `./perf_glimmer --model <gguf> --tp 4 --no-draft --gpu-parity --n-gen 0` (also accepts TP=1 or 2). TP=1 additionally compares prefill and decode logits. Multi-GPU bulk FP8 and small BF16 reductions are not bit-identical. Benchmark with `./perf_glimmer --model <gguf> --tp 2 --ctx 8192 --chunk 512 --no-draft --bench-verify --pp 512 --iters 5 --n-gen 0`. Prefill reports median latency over `--iters` trials (default 3) and checks greedy-token repeatability.
- **Canonical (non-`Q4_K`) checkpoints such as `Q8_0` (TP=2|4 only on 24 GiB cards) never enter the tiled kernels.** `qsc_gemm_imma32_coal_m_impl` uses a `Q8`-only `BK=256` tile at `MAX_M <= 16` and accepts deterministic Split-K (`mode >> 16`, one FP32 plane per `blockIdx.y`), and `GlimmerRank::launch_linear_auto` routes the small attention Q/K/V verify grids through it (`QscLinear::verify_splitk_kernel` / `launch_verify_splitk`; `try_launch_prefill_splitk` handles `m > 16`). Keep the wide `attn_output` / FFN projections (rows `> 4096`) split-free so `verify_block16` reproduces sequential decode (`16/16` on the RTX 3090 `Q8_0` check); the generic `M=1` path keeps `qsc_gemv_q8_m1_cs` (only narrow K/V shards use `LUNATIC_GLIMMER_M1_SPLIT`). Disable the split paths for A/B with `LUNATIC_GLIMMER_VERIFY_SPLIT=0` / `LUNATIC_GLIMMER_PREFILL_SPLIT=0` / `LUNATIC_GLIMMER_M1_SPLIT=0`. Verify changes with `qsc_coal_m_splitk_parity_and_determinism`, `GLIMMER_TOY_Q8=1` `glimmer_toy_parity`, `glimmer_smoke::glimmer_q8_verify_splitk_bench` / `glimmer_q8_m1_splitk_bench` (`--ignored`) and `tp_tree_gather` at TP=2/4 on a real `Q8_0` GGUF. At TP>1 FP16 KV is enforced; pass any non-Q4_K drafter (`Q8_0`, `NVFP4`) with `--draft` (`discover_glimmer_dflash` requires a `Q4_K` tensor).
- **NVFP4 weights carry a per-tensor global scale in a stem-named sibling tensor** (`blk.0.attn_q.weight` -> `blk.0.attn_q.scale`, `fc.weight` -> `fc.scale`). Every loader of NVFP4 weights must read it: `dflash::read_scalar_scale` (`DFlashCuda`, the tiled engines' drafter) and `glimmer_dflash2::read_opt_scale` (general engine) both do; before the former did, the NVFP4 drafter loaded ~1e4 too large and proposed token 0 for every slot on the RTX 3090 (`1.03 tok/step` instead of `~9`). `QscLinear::upload_full(.., scalar_scale, ..)` / `from_host_streams(.., scalar_scale)` are the only places it enters a projection. Keep `dflash::scale_tests` (naming) and `glimmer_cuda_parity::dflash_cuda_nvfp4_drafter_loads_and_proposes` (the only end-to-end `DFlashCuda` + NVFP4 drafter coverage) green. The tiled engine itself refuses NVFP4/MXFP4 *targets* (`GlimmerRank::open`: it builds projections without `.scale` and its tiled kernels are Q4_K-only; `prefer_q4k` routes NVFP4 targets to `GlimmerCuda` at every TP size) — `tiled_q4k_engine_refuses_nvfp4_targets`.
- **Cross-batch-size bit-exactness of the NVFP4 general engine is a Blackwell property.** On `sm_120a`/`sm_121a` every `M` runs the same repacked `W4A4`/`W4A16` kernels, so a verify block, multi-slot batch and `M = 1` decode agree bit-for-bit and `glimmer_cuda_parity` / `glimmer_multislot_parity` assert exact equality. On `sm_86` the trunk dispatches `M = 1` to `qsc_gemv_nvfp4_m1*`, `M <= 16` to `qsc_gemm_imma32_nvfp4_m16` and `M >= 17` to the `*_64x128`/`*_128x128` tiles; the toy checkpoints have ~`1e-4` top-two margins, so those tests (`cross_m_bit_exact()`, `NEAR_TIE = 1e-2`) allow a mismatch exactly where the sequential path's own margin is below the threshold and gate the tree-width and seeded-sampling expectations to Blackwell. A flip above the threshold is a bug. The real `Q8_0`/NVFP4 checkpoints show the same effect at `M = 64` (`63/64`); `--gpu-parity` is a spot check, not a bit-exactness guarantee on Ampere.

### Muse Glimmer 1.5 30B, CUDA Vision & Multi-Slot Paged `DFlash-2` on DGX Spark (`GB10`, `sm_121a`)

- Follow the [DGX Spark Glimmer recipe](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md) for measured numbers across HF `NVFP4`, GGUF `NVFP4`, Meta `INT4-Q4_K`, `UD-IQ4_XS`, `UD-IQ2_M` and `Q8_0`, `2K`–`256K` prefill, `1M` active `FP16` context, CUDA multimodal vision, and `--slots 64` paged concurrency.
- **Direct HF & GGUF `.qsc` loading + lazy 50-layer Tensor-Core CUDA multimodal vision (`TP = 1`):** `crates/cuda/src/glimmer_hf.rs` imports official `MuseGlimmerForConditionalGeneration` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` / `BF16`) and sibling `DFlash2DraftModel` (`*-NVFP4-assistant` or `*-assistant` `BF16 -> Q8_0`) safetensors into `.lunatic-glimmer-v1[-bf16].{gguf,qsc}` / `.lunatic-glimmer-dflash2-v1[-bf16].{gguf,qsc}` (with `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME` / `/tmp` fallback on read-only directories) alongside all 24 GGUF `.qsc` quantizations. On CUDA `TP = 1`, `serve` auto-discovers the embedded 50-layer `muse_glimmer_vision` tower (`model-00005-of-00005.safetensors` ModelOpt `MXFP8` / `W4A16_NVFP4` / `BF16`) or sibling/`--mmproj` `mmproj*.gguf` (`--no-mmproj` opts out) with **lazy `0 MiB` idle residency** (`crates/cuda/src/vision.rs` + `crates/cuda/cu/vit_ops.cu` `vit_fa2_dh96`, materializing `3.74 GiB` on first image, encoding `224×224`..`784×560` in **`32.9–168.0 ms`** and sustaining **`89.8–149.5 tok/s` `DFlash-2` 32-node tree decode** across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions` and `/v1/systemone` `"box"`, with FNV-1a `mm_digests` in `PrefixSlot`s preventing cross-image collisions).
- **`Sm::Sm121a` `m >= 128` all-`W4A4` + `BF16` `d_h` + `QMMA.MXFP8.16832` FA3 prefill:** On `GB10`, `NVFP4` prefill dispatches `GROUP_M = 8` L2-swizzled 1-barrier 3-stage `W4A4` (`OMMA.16864`) across `qkvg`, `wo`, `ffn_gu` and `ffn_down` (`gl_postnorm_res_tap_prenorm_nvfp4_sm120`), keeps the intra-prefill residual stream `d_h` in `BF16` (`GL_ELEM_FLAG_BF16_H`, `-50%` LPDDR5x `d_h` traffic) with vectorized 4-tok/CTA `BF16` `gl_qk_norm_rope_kv`, and runs `gl_attn_prefill_mxfp8_sm120` (`QMMA.MXFP8.16832` FA3) over a compact `FP16`-backed `MXFP8` KV shadow — reaching **`4,606 / 4,570 / 3,967 / 3,464 / 2,759 / 1,949 tok/s`** at **`2K / 4K / 32K / 64K / 128K / 256K`**. Runtime opt-outs: `LUNATIC_NO_L2_SWIZZLE=1`, `LUNATIC_NO_W4A4_ATTN_PREFILL=1`, `LUNATIC_NO_MXFP8_FA3=1`, `LUNATIC_NO_BF16_PREFILL_H=1` (tree size: default `32`-node on `Sm121a` `NVFP4`/`Q8_0`, `LUNATIC_GLIMMER_TREE=0|16|32|64`).
- **`--slots 1..64` dual-mode `256`-token paged Global KV + `[B * W]` batched `DFlash-2` (`TP = 1`):** Multi-slot `GlimmerCuda` retains the zero-overhead `C = 1` linear bank (preserving 32-node tree, `BurstEdit`, non-evicting `Q = 1` & `Q >= 2` decisions, and vision) alongside per-slot `SWA-2048` rings (`2,560` tokens on `>= 60 GiB` hosts) and a shared `256`-token paged 13-layer Global KV pool (`52 GiB` default cap = `16,384` `FP16` pages = **`4.19M` tokens**; tunable via `LUNATIC_KV_POOL_GB` / `LUNATIC_KV_POOL_PAGES` and `--kv-q8` up to `10M+` tokens) plus 5-layer paged `DFlash-2` draft KV. Unified `[B * W]` batched `DFlash-2` Viterbi (`T = 0` & `T > 0` on-GPU rejection sampling, adaptive block width `W = 16 / 8 / 4`, `LUNATIC_GLIMMER_BATCH_BLOCK` override, `LUNATIC_NO_BATCH_SPEC=1` opt-out) reaches **`1,223 / 1,335 tok/s` (`C = 32`) & `1,450 / 1,615 tok/s` (`C = 64`) E2E / decode on Code** and **`548 / 569 tok/s` (`C = 32`) & `877 / 934 tok/s` (`C = 64`) E2E / decode on Prose** (`0` errors).
- **Contributor verification on `GB10` (`-- --test-threads=1`, `0` `ptxas` spills):** Always pass `-- --test-threads=1` on integrated `GB10` (`sm_121a` exposes 2 hardware compute queues) when running `cargo test --release --locked --no-default-features --features cuda -p cuda --lib --test qsc_parity --test glimmer_cuda_parity --test glimmer_vision_parity --test glimmer_multislot_parity --test vit_cuda_parity -- --test-threads=1`, and keep **`0` `ptxas` stack spills** across all `crates/cuda/cu/*.cu` on `-arch=sm_121a`.

### Qwen 3.x Family & `NVFP4` on DGX Spark (`GB10`, `sm_121a`)

- Follow the [DGX Spark recipe](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) for verified numbers, byte accounting and quick-start commands across `Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.8-27B`, `Qwen3.6-35B-A3B` and single-box `Qwen3.5-122B-A10B`.
- **HF `NVFP4` directories load directly** (`nvidia/Qwen3.5-122B-A10B-NVFP4`, `nvidia/Qwen3.6-35B-A3B-NVFP4`, `nvidia/Qwen3.8-27B-NVFP4`, `unsloth/Qwen3.{6,8}-*-NVFP4`): `crates/cuda/src/qwen35_hf.rs` imports `modelopt` / `compressed-tensors` safetensors into a cached `.lunatic-qwen35-v1[-bf16].{gguf,qsc}` (checkpoint-local when writable, else `$LUNATIC_QSC_CACHE_DIR/<dir_hash>` / `$XDG_CACHE_HOME/lunatic-local/qsc-cache/<dir_hash>` / `/tmp/lunatic-qsc-cache-<uid>/<dir_hash>`, written via pid-unique `.tmp` files). `weight_global_scale <= 0` or non-finite values must error. MoE `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}` may be fused 3D BF16 tensors **without** a `.weight` suffix.
- **Never double-scale `F8_E4M3` (`ggml_type = 43`):** `sidecar::build` folds `<stem>.scale` when converting `F8_E4M3 -> Q8_0`, so `Qwen35Cuda` / `Qwen4Cuda` apply runtime `tensor_scale` only when the source GGUF tensor is `GgufType::Nvfp4`.
- **MTP-2 (`--n-draft 1`) is `64/64` bit-exact vs plain `M=1`** on every tested Qwen 3.x checkpoint and prompt (greedy and `T = 0.6` seeded). **`DFlash-2` (`B = 16` 6L drafters, `B = 8` for the 27B `dflash-Qwen3.8-27B-*.gguf` 5L drafter; target verified at `M = B`) is not bit-exact on real weights** (near-tie argmax flips from `M = B` GEMM reduction order; deterministic and usually re-joining within a few tokens) — cite measured exact-token counts, not a blanket parity claim. Sibling `mtp-*.gguf` discovery must accept either `blk.{n_layer}.nextn.*` or `blk.0.nextn.*` and skip files whose `eh_proj` hidden size mismatches `n_embd`.
- **`probe` / `catalog` targets:** `nvidia-dgx-spark` (DMI `NVIDIA DGX Spark (P4242)` / OEM GB10 boards `GX10`, `PGX`, `ZGX` + `sm_121`, 128 GB UMA) and `nvidia-n1x` (Blackwell UMA laptops `16–128 GiB`; `"N1"` matching must enforce ASCII token boundaries and DMI placeholder strings are stripped; `FitStatus::StreamingMoe` stays off CUDA targets until CUDA `.moe.qsc` streaming exists). Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep: `qwen35` / `qwen35moe` list `--slots 1..64` on CUDA `TP = 1` and drop the row for `slots > 64`, Metal/Vulkan and `TP > 1`.
- **Prompt encoding & prefix anchors:** `perf_qwen35` encodes its ChatML prompts with `Tokenizer::tokenize_protocol_segment` (HF tokenizers mark `<think>` / `</think>` `"special": false`, so raw `encode` splits them into BPE subtokens and breaks long-context NIAH); `serve` already routes ChatML through the same encoder. For routed-MoE prompts longer than one `chunk`, `prefill` saves the interior chunk anchor **after** the MTP priming loop (so it records `mtp_primed = true`) and `save_generation_prefix` skips the prompt-end anchor only when `prefix_slots.len() < 3` (`4` slots on `>= 40 GiB` GPUs/UMA, `1–2` slots on smaller cards — note that restoring a prompt-end anchor on 4-slot cards re-cuts the GDN tail chunk and can flip near-tie tokens relative to a cold prefill, whereas chunk-aligned interior anchors and MTP-primed anchors remain bit-exact).
- **Verify on `sparky1`:** `perf_qwen35 --model <gguf|hf_dir> --ctx 32768 --iters 256` (`--no-draft`, `--verify-mtp-parity`, `--verify-dflash-parity`, `--sampled`, `--prompt-len 4096`, `--prefix-test`, `--niah`; prefix plain `M=1` runs with `LUNATIC_NO_BURST=1`). `qwen35_nvfp4_and_spec`, `tp2_*` tests, and the `all_models_23_quants` suite all contain `TP=2` spin-wait tests and **must** run with `-- --test-threads=1` on integrated GB10 (`sm_121a` exposes 2 hardware compute queues). Keep `0` `ptxas` stack spills on `sm_121a` (`nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/{qsc_gemv,qwen4_ops,flint_ops,dflash_ops}.cu`) and `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.
- **Multi-slot batching (`serve --slots 1..64` on CUDA `TP = 1`):** `Qwen35Cuda` keeps the single-slot (`--slots 1`, default) arena untouched and allocates a separate batched arena for `--slots 2..64` (own KV + GDN conv/state per slot, `num_slots = min(LUNATIC_SLOTS, chunk)`; Metal, Vulkan and `TP = 2` stay single-slot, `LUNATIC_SLOTS` is ignored at `TP = 2`) that decodes `B` rows in one `M = B` trunk pass replayed from a per-bucket CUDA graph (`B ∈ {2, 4, 8, 16, 32, 64}`; other widths run graphless and the first wave of a bucket is graphless, `Q35_NO_GRAPH=1` (or `INK_NO_GRAPH=1`) opts out and also disables the c=1 `M=1` decode graph) with FP16 batched GDN state (`LUNATIC_GDN_FP16_STATE=0` forces FP32; the c=1 arena keeps FP32 on GB10, `LUNATIC_GDN_FP16_STATE=1` flips it too) and a per-slot prompt snapshot that restores conv + GDN state only when the new prompt exactly extends the slot's cached tokens (`ids.starts_with(cached)`, `cached >= 16` tokens, `ids.len() > cached`, via `batched_slot_hint`; `LUNATIC_NO_BATCH_PREFIX=1` opts out). `--no-draft --ctx 32768`, `temperature: 0`, `128` output tokens, distinct `~170`-token prompts over `/v1/completions` SSE: `35B-A3B UD-IQ4_XS` at `--slots 16` scales **`81.9 → 131.2 → 204.4 → 293.3 → 301.6 tok/s`** aggregate from `C = 1` to `16` (`365.0 tok/s` at `C = 32` on `--slots 32`; `469.9 tok/s` at `C = 64` on `--slots 64 --ctx 16384`; `Q6KP` head chunked at `16` rows), and `122B-A10B` HF `NVFP4` at `--slots 8` scales **`19.5 → 22.2* → 43.7* → 67.2 tok/s`** to `C = 8` (`70.7 tok/s` / `9.55 s` mean TTFT at `C = 16`, which queues as two waves; `*` one greedy row hit EOS early). `Q35_NO_GRAPH=1` (`294.6`) and `LUNATIC_GDN_FP16_STATE=0` (`276.4`) at `C = 16` attribute most of the `269.1 → 301.6` gain to the FP16 batched state. **Prefill stays serial per slot** — mean TTFT rises `105 ms → 1.49–1.51 s` across `C = 1..16` on the 35B — so slots buy throughput, not TTFT; do not use `--slots 16` to lower first-token latency on long-prompt bursts. Per-slot reuse pays that back on repeated prefixes (with reuse off, `LUNATIC_NO_BATCH_PREFIX=1`, turn-2/3 TTFT is `1,863 ms`): two interleaved `3.8K`-token conversations drop to `~100 ms`, and a lone sampled request (`T = 0.6`, `--no-draft`, which runs batched) from `939 ms` to `55 ms`. A lone greedy request, or sampled with a draft loaded, stays on the c=1 path and keeps its MTP draft and GPU prefix anchors across batched waves; with a draft, a sampled request only joins a wave once another request is queued (`35B-A3B` + MTP `96`-token chat decode `114.2 tok/s` at `--slots 16` vs `114.5 tok/s` at `--slots 1` and `89.0 tok/s` with `--no-draft`; a `5,065`-token turn-2 restored `cached = 4,096` after a 2-request batched wave), batched rows still report `x-lunatic-prefix-reason: disabled` / `cached_tokens = 0` (also on a snapshot hit), and batched GEMM/MoE reduction order flips near ties (greedy completions matched serial `7/32` on a thinking prompt, `13/16` on a deterministic number-list prompt, `32/32` rows answered their own prompt). Detail and commands: [`recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) section 7.

### Qwen 3.x Long-Context `TP=2` on CUDA (`qwen35` / `qwen35moe`, Swift 1.5 Qwen3.8-27B & friends)

- **Checkpoints without a `nextn` block run plain `M=1`** (`ukisai/Swift-1.5-Qwen3.8-27B-GGUF` and other plain GGUFs). Pair them with an MTP donor: any sibling `mtp*.gguf` / `*mtp*.gguf` (or `MTP/mtp*.gguf`) whose `blk.N.nextn.eh_proj.weight` is `[2n_embd, n_embd]` is auto-discovered (`discover_qwen35_external_mtp`) and gives exact 1-draft MTP (`--n-draft 1`, `1.5–1.7×` greedy decode on 2× 3090 `TP=2`). `python3 scripts/extract_mtp_gguf.py --url <hf -mtp.gguf> --out <mtp-*.gguf> --block <n_layer-1>` streams only the ~`350 MB` `nextn` tensors out of a multi-GB companion over HTTP range requests instead of downloading the whole file. The donor's quantization is independent of the trunk (drafts are verified by the trunk).
- **Decode attention at long context:** dense decode / MTP-draft attention uses `q4_qsa_decode_gqa_part_v3` with Split-K scaled to ~`128` CTAs for `ctx >= 16K` (`64` at `n_kv = 2` on `TP=2`, `32` at `n_kv = 4` on `TP=1`); `LUNATIC_Q35_SPLIT_K=<n>` pins it and `LUNATIC_Q35_QSA_OLD=1` restores the former `16`-split kernel (A/B only). On 2× 3090 `TP=2` this took Swift 1.5 27B `Q8_0` decode at `124K` context from `17.4` to `36.1 tok/s` (plain) / `54.3 tok/s` with MTP.
- **KV format on 24 GB cards:** the automatic `Q8_0` KV switch above `8K` context (`default_qwen35_kv_q8`) is a memory fallback; FP16 KV (`Q35_KV_Q8=0`) is `10–25%` faster in both prefill and decode on `2× 3090` and still fits at `128K` for 27B `Q8_0` (`18.8 GiB / card`).
- **MTP KV priming is batched per prefill chunk** (`prime_mtp_kv_batch`: one TP coupling per AllReduce instead of one per prompt token; prefill `993 → 1,853 t/s` at `28K` on `TP=2`), bit-identical to the serial loop; routed (MoE) `nextn` blocks keep the serial path and `LUNATIC_Q35_MTP_SERIAL=1` forces it for A/B.
- **Prefix anchors on `TP=2` MTP conversations:** the post-generation anchor is saved MTP-valid and the anchor count is sized from free VRAM (`3–4` on 2× 24 GB at `Q8_0`, `LUNATIC_Q35_PREFIX_SLOTS=<n>` overrides) so the interior-chunk anchor and the prompt-end anchor coexist; with only `2` anchors a long prompt whose trailing turn differs misses the cache. Verify with `perf_qwen35 --chat-cache-test --prompt-len N` and check `usage.prompt_tokens_details.cached_tokens` over HTTP.
- **Compact-IQ verify GEMVs:** `qsc_gemv_{iq3s,iq3xxs,iq2s,iq2xs,iq2xxs,q2k}_2r_m{1..4}_pf` cover `IQ3_S` / `IQ3_XXS` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS` / `Q2_K` tensors in mixed-precision (`GSQ-RCO`) checkpoints during `M = 2..4` verification (MTP / burst). `qsc_gemv_2r_m1_to_m4_parity_for_compact_iq_formats` checks them against the CPU reference.
- Recipe: [`recipes/qwen35-27b/swift-1.5-27b-tp2-rtx3090.md`](recipes/qwen35-27b/swift-1.5-27b-tp2-rtx3090.md) (Swift 1.5 Qwen3.8-27B `Q8_0` + `IQ3_S` donor: `78.9 tok/s` MTP decode at `4K`, `1,853 / 78.2 tok/s` at `28K`, `999 / 54.3 tok/s` at `124K`, `128K` NIAH PASS, multi-turn `/v1/chat/completions` turn `9.3 s → 2.3 s`).

### The `.qsc` Sidecar Cache Invariant
- On first load of `<model>.gguf`, `lunatic-local` writes a lossless sibling `<model>.qsc` cache (`16384`-byte page-aligned on macOS UMA, `4096`-byte aligned on Linux) separating quantized codes and scale parameters for zero-copy GPU import — or, when NVMe MoE expert streaming is selected for an oversized `qwen4exp` / `qwen35moe` checkpoint (`--moe-stream auto|on`, or `--moe-cache-mb <MiB>`), builds a v2 `<model>.moe.qsc` streaming sidecar plus `<model>.moe.prof` routing profile on Apple Silicon Metal and Linux integrated Vulkan UMA (AMD Strix & Intel Arc).
- **Never delete `<model>.qsc`, `<model>.moe.qsc`, or `<model>.moe.prof` between runs** unless disk space is needed; reusing them makes subsequent startups near-instant and prewarms hot routed experts. If `<model>.gguf` changes, `lunatic-local` detects the mtime/size mismatch and rebuilds the sidecar automatically.
- If downloaded via a macOS web browser that attaches Gatekeeper quarantine attributes, clear them once with:
  ```bash
  xattr -dr com.apple.quarantine .
  ```

### KV Snapshot Across Proxy Model Switches (`serve --kv-snapshot`, Qwen4 GPU banks)

- `serve <qwen4 gguf> --kv-snapshot <file>` (`off` disables it; or set `LUNATIC_KV_SNAPSHOT_DIR` for `<dir>/<model name>.kv`; in a proxy use `kv_cache_dir` + `kv_cache`) dumps the most recently used prompt-history bank at graceful `SIGTERM` — its `[0..len)` trunk + MTP KV and index pool plus up to 3 recurrent anchors (`PinnedBase`, `PromptEnd`/`Structural`, `GenEnd`, newest first) — to `<file>.tmp` and atomically renames it onto `<file>`; at startup a header-matching file (model file name hash, size, mtime, `ctx`, KV quant, geometry, MTP/DFlash2 presence) is loaded into bank 0, so the next request restores from the anchor instead of re-prefilling. A mismatch, corrupt file or missing file logs a warning and starts cold.
- Measured on Radeon 890M (RDNA 3.5 Vulkan, `tmpfs`): 8K conversation `194.7 MiB` dumped in `59 ms`, restored in `122 ms`; 32K `485 MiB` dumped in `136 ms`, restored in `251 ms`. Through `lunatic-local proxy` (`exclusive_pool`, `LUNATIC_KV_SNAPSHOT_DIR=/dev/shm/lunatic-kv`), switching Qwen4 → Qwen3.8 → back reloaded Qwen4 in `5.9 s` and the next agent turn hit `cached_tokens=7759` (`1.4 s`) where a cold switch-back re-prefilled `7.7K` tokens in `14.4 s`.
- shortcut: Qwen4 GPU banks only, no DFlash-2 KV (runs with a DFlash-2 drafter start cold), no exact-prompt logits, one conversation; CUDA and other engines need their own dump/restore before this helps them.
- Benchmark with `python3 scripts/bench_kv_snapshot.py --port 8081 --tokens 8000 --restart --snapshot /dev/shm/q4.kv` (standalone `serve`) or `--model qwen4 --switch-model qwen3.8` against a proxy. Parity: greedy text can differ between runs because the Vulkan kernels are not run-to-run deterministic (cold prefill twice differs by ~0.25 max logit); `LUNATIC_TEST_MODEL=<qwen4 gguf> cargo test --release --locked -p model --lib kv_snapshot -- --ignored --nocapture --test-threads=1` checks the restored bank, pool and anchors byte-for-byte.

---

## 2. Recommended Agent Workflow (Step-by-Step)

### Step 1: Probe Hardware & Discover Runnable Models (`lunatic-local probe` / `catalog`)
Before selecting or downloading a model on an unfamiliar machine, run `probe` to detect the exact hardware (Apple Silicon unified memory + Metal working set, NVIDIA CUDA GPU count/SM/VRAM, or AMD/Intel Vulkan GPU + UMA/TTM memory) and see which LLM and ASR models + quantizations actually fit:
```bash
./lunatic-local --version
./lunatic-local probe              # human-readable table of detected hardware & runnable LLMs/ASR
./lunatic-local probe --json       # machine-readable JSON (best for agents/orchestrators)
./lunatic-local probe --ctx 16384  # test fit at a larger context window
./lunatic-local catalog            # browse all supported hardware targets, models & quantizations
./lunatic-local probe --type asr    # speech only; --ctx and --slots are LLM settings
```

### Step 2: Check Exact Memory Budget Before Loading (`lunatic-local info`)
Always run `info` before `serve` on an unfamiliar machine or context size to confirm `total GiB` fits within `GPU heap GiB` (supports `.gguf` files as well as Qwen 3.5/3.6/3.8 HF `NVFP4` and Mistral 5 `NemoChonk` directories on CUDA):
```bash
./lunatic-local info /path/to/model.gguf --ctx 8192 --slots 1
./lunatic-local info /path/to/Qwen3.6-35B-A3B-NVFP4 --ctx 32768 --slots 1
./lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 131072 --slots 1
```
- If `total` approaches or exceeds `GPU heap` (or unified memory working set on macOS), lower `--ctx` (e.g. `--ctx 4096`), reduce `--slots`, use a smaller quantization (`IQ4_XS` / `Q4_K_M` / `UD-IQ3_XXS`), shard across 2 CUDA GPUs (`--tp 2 --devices 0,1`), or let `--moe-stream auto` (default) stream `qwen4exp` / `qwen35moe` routed experts from NVMe on Apple Silicon Metal and Linux integrated Vulkan UMA (`--moe-cache-mb <MiB>` caps expert slots only; `LUNATIC_MOE_DIRECT_GGUF=1` selects a compact trunk-only `.moe.qsc` at creation when disk space is tight).
- **Qwen4 / Swift-Qwen4 Standalone Engram & N-Gram PLE Tables (`qwen4exp`):** `Swift-Qwen4-35B-A3B` (`GSQ-RCO`, `ukisai`, `IsValorum`, `bartowski`) ships `per_layer_token_embd.weight` outside the trunk shards as a standalone `engram/*.{gguf,gguf_file}` or `ngram/*.{gguf,gguf_file}`. `lunatic-local` auto-discovers it from `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/` (preferring compact `IQ4_NL`/`Q5_1`/`Q8_0` over 41 GiB `BF16` with `0 GiB` wired GPU VRAM on macOS: automatically using uncached 32-reader `pread` + `F_NOCACHE` + `168 MiB` 2.1M-row 2-way cache on tight-UMA Macs such as 16–36 GiB systems, demand-paged `mmap` on mid-UMA 48 GiB systems, and zero-copy `mmap` + 4-thread background `MADV_WILLNEED` pre-warming + `2 GiB` `f32` cache on `>= 64 GiB` Max/Ultra hosts; override with `LUNATIC_PLE_MODE=mmap|pread`), or you can pass `--ple /path/to/engram.gguf_file` explicitly. On CUDA GPUs and integrated UMA SoCs (**NVIDIA DGX Spark `GB10` `sm_121a`**) with `>= 16 GiB` reclaimable memory headroom after trunk/KV/drafter (e.g. 96 GB RTX PRO 6000 [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md) and 128 GB NVIDIA DGX Spark [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md), reaching `75–83 tok/s` plain `M=1` / `248–267 tok/s` `DFlash-2` / `259–288 tok/s` HTTP `BurstEdit` across `UD-IQ2_M`..`Q8_0` and `762 tok/s` 16-slot HF `NVFP4`), both native HF `Qwen4` (`NVFP4` / `FP8` + `DFlash2`) and GGUF `qwen4exp` automatically upload the 20.5B Engram PLE table to device memory (`LUNATIC_NO_DEVICE_PLE=1` / `--ple-cpu` opt out), while 80+ GiB GPUs keep lossless `FP16` KV up to `128K` context on `qwen4exp` and `qwen35`/`qwen35moe` GGUF. External `*mtp*.gguf` heads (e.g. `Strata_mtp-*.gguf`) and `dflash-Qwen4-*.gguf` / `*DFlash2*.gguf` drafters in `./` or `./MTP/` are also auto-discovered. When `--slots 1`, `serve` automatically enables up to 6 compact grow-on-demand history banks + 12 recurrent anchors (`LUNATIC_SINGLE_BANK=1` opts out).

- **CUDA Qwen4 HF expert precision:** `Qwen/Qwen4-35B-A3B-FP8` defaults to `experts=mxfp8` on TP=1/2. The conversion changes scales and is not bit-exact. Expect ~14.06 GiB more expert storage in total than NVFP4. Only use `--nvfp4-moe` (`LUNATIC_QWEN4_NVFP4_MOE=1`) when lossy 4-bit conversion is acceptable. `--bf16` does not convert routed experts to BF16; BF16/F32 source experts still use warned NVFP4 RTN. See the [HF precision guide](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md#choosing-expert-precision-for-hf-checkpoints).
- **Qwen4-35B-A3B `Q8_0` on 2× / 4× RTX 3090:** `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0` (`35.61 GiB` trunk shard-1 + `20.27 GiB` standalone PLE shard-2) fits 24 GiB cards at `--tp 2` (`19.08 GiB`/card @ 4K, `19.80` @ 128K with auto `Q8_0` KV; `215.5–224.3 tok/s` plain, `309.2–318.0 tok/s` MTP, `397.4–578.1 tok/s` `DFlash 2`), on 4 cards via **native 4-way TP (`--tp 4`)** (`15.28 GiB`/card @ 4K, `16.02` @ 128K; **`281.7–284.4 tok/s` plain, `391.7–394.1 tok/s` MTP, `562.6–781.7 tok/s` `DFlash 2`, `8,535 tok/s` `pp2048`**), and on 4+ cards via hybrid PP×TP (`--pp 2 --tp 2` → `14.59 GiB`/card, `--pp 4 --tp 1` → `14.80 GiB`/card & `17,644 tok/s` `125K` prefill). Note that `PP × TP` (`--pp >= 2`) keeps TP degree at `1|2`; pure TP (`--pp 1`) supports `--tp 1|2|4`. The `20.27 GiB` `Q8_0` PLE table cannot be VRAM-sharded on two 24 GiB cards, so `TP=2` auto-selects BF16-cached `HostPread` (`--ple-cpu`, `0 GiB` VRAM) while `--tp 4` and 4-card `PP×TP` (`world=4`) auto-select 4-way `VramSharded` PLE (`~5.07 GiB`/card). `--ple-gpu` forces VRAM PLE (OOMs at `TP=2`). Greedy `M=1` matches `llama.cpp` `24/24` and `blk.40` MTP matches plain `24/24` on the short fixture across both `TP=2` and `TP=4`; over longer runs batched `M > 1` verify can flip near-tie argmaxes — pass `--no-draft` for strict `M=1` bit-reproducibility. See [Qwen4 RTX 3090 recipe](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md#4-q8_0-trunk-on-2--4-rtx-3090) and [benchmarks](docs/BENCHMARKS.md#3c-qwen4-35b-a3b-q8_0-on-2-tp-2--4-rtx-3090-tp-4-pp-2--tp-2-pp-4--tp-1).

### Step 3: Start the Server & Poll Readiness (`GET /v1/models`)
Pick an explicit loopback port, redirect logs to a file, and poll `GET /v1/models` until HTTP 200 (note: the very first run on a new `.gguf` builds `<model>.qsc`, which takes a few seconds for 4B models and 20–60s for 27B–35B models):

```bash
./lunatic-local serve /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 8192 \
  >/tmp/lunatic-serve.log 2>&1 &
SERVER_PID=$!

# Poll until ready
until curl -fsS http://127.0.0.1:8080/v1/models >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { cat /tmp/lunatic-serve.log >&2; exit 1; }
  sleep 0.5
done
```

Inspect `GET /v1/models` (also aliased at `GET /models`, with single-model lookup at `GET /v1/models/{id}` or `GET /v1/models/default` and server/template properties at `GET /props`) to discover the active model ID, runtime per-slot context window, architectural training context ceiling, modalities, and capabilities across OpenAI, Anthropic, OpenRouter, vLLM, and llama.cpp harnesses:
```bash
curl -fsS http://127.0.0.1:8080/v1/models
```
```json
{
  "object": "list",
  "first_id": "Qwen3.5-4B",
  "last_id": "Qwen3.5-4B",
  "has_more": false,
  "data": [
    {
      "id": "Qwen3.5-4B",
      "object": "model",
      "type": "model",
      "display_name": "Qwen3.5-4B",
      "owned_by": "lunatic-local",
      "context_length": 8192,
      "context_window": 8192,
      "max_model_len": 8192,
      "max_input_tokens": 8192,
      "max_completion_tokens": 8192,
      "max_tokens": 8192,
      "surfaces": ["chat", "decisions", "systemone"],
      "vision": false,
      "status": { "value": "loaded", "args": ["--ctx-size", "8192"] },
      "meta": { "n_ctx": 8192, "n_ctx_train": 262144, "n_slots": 1 },
      "architecture": {
        "modality": "text->text",
        "input_modalities": ["text"],
        "output_modalities": ["text", "decisions"]
      },
      "capabilities": {
        "chat": { "supported": true },
        "decisions": { "supported": true },
        "image_input": { "supported": false },
        "tool_calling": { "supported": true },
        "thinking": { "supported": true },
        "effort": { "supported": true, "levels": ["none", "medium", "high"] }
      }
    }
  ]
}
```
- **Zero-config Pi harness discovery:** Point Pi directly at `lunatic-local` via `LLAMA_BASE_URL=http://127.0.0.1:8080 pi` (no `models.json` required); Pi queries `GET /models` and `GET /props` to auto-discover the loaded model, runtime `--ctx`, vision support, exact `/thinking` effort levels, and `/v1/systemone` classifier surface.

### Step 4: Clean Shutdown
Send `SIGTERM` (`kill "$SERVER_PID"`) when finished so GPU/UMA residency sets and sockets close cleanly.

**Serving several models at one address:** instead of one `serve`, use `lunatic-local proxy models.yaml` to serve several configured model IDs (chat, decisions, ASR, TTS, translation) behind one base URL. See [Section 6](#6-proxy-mode-lunatic-local-proxy).

> **Maintainer / Agent Note (Catalog & Probe Parity):** Whenever a new model, model architecture, ASR backend, quantization profile, or hardware target is added to `lunatic-local`, update `crates/cli/src/catalog.rs` (hardware targets, model specs, quantizations) and `crates/cli/src/probe.rs` (hardware detection / target matching) in the same change so `lunatic-local catalog` and `lunatic-local probe` remain accurate.

---

## 3. HTTP API Reference & Exact Payloads

### 3.1 OpenAI Chat Completions (`POST /v1/chat/completions`)

- **Important Agent Note on Reasoning Models (`Qwen3.5`, `Qwen4`, `Inkling-2`, `Flint`):**
  - By default, reasoning models emit `<think>...</think>` blocks before the final answer.
  - For **fast, direct, concise answers or structured JSON extraction**, pass `"reasoning_effort": "none"` (or start the server with `--reasoning-effort none`).
  - When reasoning is enabled (`"low" | "medium" | "high" | "max"`), budget **`"max_tokens": 1024` or higher** so generation is not truncated mid-thought (`"finish_reason": "length"`).

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "reasoning_effort": "none",
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": false,
    "messages": [
      {"role": "system", "content": "Reply concisely."},
      {"role": "user", "content": "Explain unified memory in two sentences."}
    ]
  }'
```

- **Output token probabilities (native Qwen4 Metal/Vulkan, non-streaming text):** Add `"logprobs": true, "top_logprobs": 5` to the chat request. `choices[0].logprobs.content` contains one row per visible answer token with `token`, raw UTF-8 `bytes`, natural-log `logprob` and `top_logprobs` (0–20 alternatives, default 0). Concatenate bytes before decoding split characters. Scores use the full target vocabulary **before** temperature or sampling filters; the top list may include the chosen token and does not sum to one in general. Scoring skips speculative decoding and reads the full logits on each step. Streaming, images, custom stop strings and other backends return 400 when scoring is requested.
- **Scored continuation of a client-chosen answer prefix (`continue_final_message`):** Add `"continue_final_message": true` together with `"logprobs": true` and `"stream": false`. The final `assistant` message must be a plain string preceded by at least one earlier message; it is treated as an unclosed answer rather than history. `lunatic-local` removes it, renders the ordinary non-thinking assistant header (`reasoning_effort` is forced to `none`, overriding `--reasoning-effort`), encodes its text as ordinary text (special tokens such as `<|im_end|>` stay literal; token boundaries may change on re-encoding) and continues generation from there. `choices[0].message.content` holds only the newly generated text, and `logprobs` scores only those new tokens; the prefix itself is not scored. The prompt token count and context check include the prefix. Requests are rejected with 400 when `continue_final_message` is not a boolean, when `logprobs` is not `true` or `stream` is `true`, when thinking is enabled (`reasoning_effort` other than off/none, `enable_thinking: true`, `chat_template_kwargs.enable_thinking: true`, `thinking.type: "enabled"`), or when the final message has a non-string `content` or carries `tool_calls`, `function_call`, `reasoning_content` or `reasoning`. Without the flag, a trailing assistant message is ordinary history and nothing changes.
- **Streaming SSE & cooperative cancellation:** Set `"stream": true` (and optional `"stream_options": {"include_usage": true}`). Dropping the client TCP connection cancels both queued requests and in-flight chunked prefills/decodes cleanly.
- **Two-tier prefix cache & miss attribution:** Responses include `"usage": { ..., "prompt_tokens_details": {"cached_tokens": N} }` plus `X-Lunatic-Prefix-Status` (`hit` / `partial` / `miss`), `X-Lunatic-Prefix-Cached-Tokens`, and `X-Lunatic-Prefix-Miss-Reason` headers. Keep conversation history append-only across turns (optionally supplying `"prompt_cache_key"` and Anthropic-style `"cache_control"` block breakpoints) to pin the leading system/tools base and reuse multi-session GPU + pinned-host KV banks (tunable on CUDA via `LUNATIC_HOST_CACHE_MB`, `0` to disable host spill). Ephemeral `/v1/decisions` and `/v1/systemone` primes never evict warm chat conversation banks.
- **Predicted Outputs (`BurstEdit` for code/file edits):** Pass `"prediction": {"type": "content", "content": "<original file text>"}` when asking the model to edit an existing file; `lunatic-local` indexes both raw and JSON-escaped/diff shadow views with a warm forward cursor for `105–115+ tok/s` lossless speculative bursts (even with `--no-draft`).
- **Sampling controls (`T >= 0` speculative):** `"temperature"`, `"top_p"`, `"top_k"` (exact Leviathan/Chen speculative rejection sampling keeps `DFlash` and `ShadowBurst` active at `temperature > 0`), `"min_p"`, `"seed"`, `"stop"`. **A request that omits `temperature` samples at `1.0`** (the OpenAI / Anthropic default, `top_p 1.0`, `top_k 40`); only an explicit `"temperature": 0` (or `<= 0`) decodes greedily. Greedy decoding of long thinking turns can loop to `max_tokens` on Qwen4, so harnesses that send no temperature (e.g. Claude Code) get sampling by default. Start the server with `--default-temperature <T>` to change or disable it (`--default-temperature 0` restores greedy-when-omitted).
- **Multimodal images (when `"vision": true`):** Pass OpenAI content blocks with inline base64 data URLs (`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`). On macOS UMA, sibling `mmproj` encoders register lazily (`0 MB` wired memory until the first image request arrives).

---

### 3.2 OpenAI Responses (`POST /v1/responses`)

Stateless Responses API surface (always `store: false`; resend the full conversation each turn — `previous_response_id` is rejected with 400):

```bash
curl -fsS http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "instructions": "You are a precise coding assistant.",
    "input": [
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Write a Python one-liner to reverse a list."}]}
    ],
    "reasoning": {"effort": "none"},
    "max_output_tokens": 256
  }'
```

- **Input items:** `message` (with `input_text`/`output_text`/`input_image` parts), `reasoning` (raw
  `reasoning_text` parts replay into the thinking block; `encrypted_content` is ignored), `function_call`
  (`call_id`/`name`/`arguments`), and `function_call_output` (`call_id`/`output`). Unknown item types are
  skipped.
- **Output items:** `reasoning` (raw `reasoning_text` parts), `message` (`output_text`), `function_call`
  (`name` + JSON-string `arguments`), plus `usage` and `incomplete_details` (`max_output_tokens`) when the
  cap truncates mid-thinking.
- **Streaming:** `stream: true` emits `response.created`, `response.output_item.added`,
  `response.reasoning_text.delta` / `response.output_text.delta` / `response.function_call_arguments.delta`,
  the matching `.done` events, and a terminal `response.completed` (or `response.incomplete`).
  For `function_call` items, `response.output_item.added` already contains `name` and `call_id`.
  Collect argument deltas or use the final `arguments` from `response.output_item.done`, not both.
- **Defaults:** `max_output_tokens` (also `max_tokens` / `max_completion_tokens`) defaults to the smaller of
  the server context and 8192 — never the old 512 that starved thinking models into empty turns.

### 3.3 Anthropic Messages (`POST /v1/messages`)

Compatible with Anthropic SDKs and Claude Code / tool harnesses targeting `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`:

```bash
curl -fsS http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "max_tokens": 256,
    "system": "You are a precise coding assistant.",
    "messages": [
      {"role": "user", "content": "Write a Python one-liner to reverse a list."}
    ]
  }'
```

- **Anthropic prompt-cache accounting:** Both buffered responses and SSE (`message_start` and `message_delta`) report `usage.input_tokens` as uncached prompt tokens (`prompt_tokens - cached_tokens`) alongside `usage.cache_read_input_tokens: cached_tokens` so SDK clients never double-count cached prefixes. Non-forced `tools` arrays are accepted across all dialects; forced `tool_choice` (`"required"` / `"any"` / `"tool"`) requires a native tool-calling model (`Qwen3.5/3.6/3.8`, `Qwen4`, `Inkling`, or `Mistral`).

---

### 3.4 SystemOne Calibrated Multi-Question Decisions (`POST /v1/systemone`)

Evaluates **multiple typed decision questions over a shared `state` in a single calibrated forward pass** (reusing the prefilled `state` KV/recurrent prefix across all questions in the request, returning exact normalized probabilities and confidence scores instead of brittle free-text regex parsing).

#### Supported Question Types in `questions.<question_key>`:
1. **`"noul"`** (calibrated boolean probability `0.0..=1.0`):
   ```json
   {"type": "noul", "instructions": "Is the customer reporting a duplicate billing charge?"}
   ```
   Returns: `{"type": "noul", "noul": 0.997236}`
2. **`"choice"`** (mutually exclusive named options; `criteria` is an object mapping `<option_key>` to description string or `null`):
   ```json
   {
     "type": "choice",
     "instructions": "Which team owns this ticket?",
     "criteria": {
       "billing": "Invoices, refunds, duplicate charges",
       "engineering": "API outages, SDK bugs",
       "sales": null
     }
   }
   ```
   Returns: `{"type": "choice", "choice": "billing", "confidence": 0.9908, "probabilities": {"billing": 0.9988, "engineering": 0.0008, "sales": 0.0004}}`
3. **`"score"`** (ordinal rubric; `criteria` is an ordered array of `2..N` level labels from `0` to `N-1`, returning expected value `0..(N-1)` plus per-level probabilities and `legend`):
   ```json
   {
     "type": "score",
     "instructions": "How urgent is this issue?",
     "criteria": ["Low", "Medium", "High"]
   }
   ```
   Returns: `{"type": "score", "score": 1.9973, "confidence": 0.9880, "probabilities": {"0": 0.0010, "1": 0.0006, "2": 0.9984}, "legend": {"0": "Low", "1": "Medium", "2": "High"}}`
4. **`"box"`** (normalized `[0, 1]` bounding-box localization when `"vision": true`):
   ```json
   {"type": "box", "instructions": "Locate the primary submit button."}
   ```
   Returns: `{"type": "box", "top": 0.52, "bottom": 0.75, "left": 0.28, "right": 0.68}`

#### Complete `/v1/systemone` Example:
```bash
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "state": {
      "ticket_id": "SUP-9042",
      "tier": "enterprise",
      "message": "Our card was charged $499 twice for the same invoice and our prod key was suspended."
    },
    "questions": {
      "is_duplicate": {
        "type": "noul",
        "instructions": "Is the user reporting a duplicate charge?"
      },
      "owner": {
        "type": "choice",
        "instructions": "Which team should handle the refund?",
        "criteria": {
          "billing": "Refunds, invoices, duplicate charges",
          "sales": "New quotes and contracts"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "Ticket urgency given tier and production impact",
        "criteria": ["Low", "Medium", "High"]
      }
    }
  }'
```

#### Multimodal Images on `/v1/systemone`:
- Requires a loaded vision projector (`"vision": true` in `GET /v1/models`) **and** header `TypeSafe-Danger-Zone-Images: true`.
- Images must be PNG or JPEG with both width and height in `280..=1568` pixels (`<= 16 MiB`), passed either as `"images": ["data:image/png;base64,..."]` in JSON or via `multipart/form-data` (`request` JSON part with `"assets": {"{{img0}}": "img0"}` + binary image part `img0`).

---

### 3.5 OpenAI Decisions (`POST /v1/decisions`)

Evaluates an ordered `questions` array against structured `input` items (`input_text`, `input_json`, `input_image`, `function_call`, `function_call_output`) with automatic cross-request GPU prefix caching (`usage.input_tokens_details.cached_tokens`):

```bash
curl -fsS http://127.0.0.1:8080/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "input": [
      {"role": "user", "content": [
        {"type": "input_text", "text": "Evaluate PR merge readiness."},
        {"type": "input_json", "data": {"ci_green": true, "approvals": 2, "conflicts": false}}
      ]}
    ],
    "questions": [
      {"type": "predicate", "name": "can_merge", "instructions": "Are CI checks green with approvals and no conflicts?"},
      {"type": "choice", "name": "action", "instructions": "Next action", "choices": [
        {"value": "merge", "description": "Ready to merge"},
        {"value": "request_changes", "description": "Blocked by CI or conflicts"}
      ]},
      {"type": "score", "name": "confidence_tier", "instructions": "Merge safety", "levels": [
        {"label": "risky"},
        {"label": "safe", "description": "All checks passing"}
      ]}
    ]
  }'
```

---

### 3.6 OpenAI Text-to-Speech (`POST /v1/audio/speech`)

Served when `lunatic-local serve <qwen3_tts_dir>` is started (`GET /v1/models` advertises `"surfaces": ["audio/speech"]`). Outputs 24 kHz mono 16-bit PCM WAV (`"response_format": "wav"`, buffered only) or raw signed 16-bit little-endian PCM (`"response_format": "pcm"`, buffered or `"stream": true` HTTP chunked streaming with `X-Sample-Rate: 24000`):

```bash
# 1. CustomVoice preset speaker (buffered WAV)
curl -fsS http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Your deployment finished with zero errors.",
    "voice": "ryan",
    "language": "english",
    "response_format": "wav"
  }' \
  --output out.wav

# 2. Base X-vector voice cloning via multipart/form-data (or JSON "ref_audio_base64")
curl -fsS http://127.0.0.1:8080/v1/audio/speech \
  -F "input=Cloning a reference voice in pure Rust." \
  -F "language=english" \
  -F "response_format=wav" \
  -F "ref_audio=@ref.wav" \
  --output cloned.wav

# 3. Low-latency chunked PCM streaming (24 kHz s16le; chunked EOF emitted only on clean EOS)
curl -fsSN http://127.0.0.1:8080/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Streaming 24 kilohertz PCM chunks.",
    "voice": "ryan",
    "language": "english",
    "response_format": "pcm",
    "stream": true,
    "chunk_frames": 4
  }' \
  --output stream.pcm
```

### 3.7 Speaker Voice ID (`POST /v1/audio/embeddings`, `POST /v1/audio/voiceprints/identify`)

Served by `lunatic-local serve <spk_dir>` using an `ecapa_tdnn_speaker` checkpoint directory (native CUDA when a GPU is available, else pure CPU; `--device <N|cpu|auto>`; `--vad-model` only measures `speech_ms`). `GET /v1/models` advertises `surfaces: ["audio/embeddings"]`, `endpoints: ["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"]`, `architecture.modality: "audio->embedding"`, `capabilities.audio_embeddings: {supported, model_key, dimension}` and `capabilities.voice_id: {supported, model_key, dimension, calibrated}`; `GET /health` returns `{"status":"ok","model":"<id>","type":"speaker_embedding"}`.

- `POST /v1/audio/embeddings` — body is `multipart/form-data` field `file` (or `audio_file`), raw audio (`Content-Type: audio/wav`, etc.), or 16 kHz mono PCM `audio/pcm` (s16le; add `f32` for f32le). 32 MiB cap (`413 payload_too_large`). Returns `{"object":"audio.embedding","model_key":"ecapa_tdnn_speaker:v1:192:...","dimension":192,"embedding":[192 floats],"duration_ms":3000,"speech_ms":2600}`. Clips with under 500 ms measured speech return `422 insufficient_speech`; empty or non-finite audio returns `400 invalid_audio`.
- `POST /v1/audio/voiceprints/identify` — `multipart/form-data` with `file` and `candidates` (`[{"id","name"?,"model_key","embeddings":[[192 floats]]}]`), optional form/query `accept_threshold`, `ambiguity_margin`, `min_speech_ms`. Returns `{"status":"matched|unknown|ambiguous|insufficient_audio|unavailable","voiceprint_id":...,"name":...,"speech_ms":...}` with no vectors or candidate rankings; all five statuses are `200 OK`. Fails closed with `400 model_uncalibrated` unless `config.json` carries `operating_point` or both `accept_threshold` and `ambiguity_margin` are passed. Candidate limits (`1,000` candidates, `16` embeddings per candidate, `4,096` total per request, `128`-byte `id`/`name`, unique ids, matching `model_key`/dimension, finite non-zero vectors) return `400 invalid_candidates` / `model_incompatible` / `invalid_request`.
- Diarised transcription fields (`POST /v1/audio/transcriptions`, query or multipart): `identify_speakers=true`, `return_speaker_embeddings=true`, `candidates`, `accept_threshold`, `ambiguity_margin`, `min_speech_ms`; they require `--speaker-model` on the server and a diarised response (`response_format=diarized_json`, or `verbose_json` with `diarize=true`, otherwise `400 unsupported_output_mode`). Adds top-level `speaker_identities` (`[{"speaker":"A","status":"matched","voiceprint_id":"alex","name":"Alex"}]`) and, when requested, `speaker_embeddings` (`[{"speaker":"A","status":"ok","model_key":"...","dimension":192,"embedding":[...],"speech_ms":4200}]`); `verbose_json` adds `usage.voice_id_ms`. `candidates` or threshold overrides without `identify_speakers=true` return `400 invalid_request`.
- Error body: `{"error":{"message":"...","code":"..."}}` with codes `invalid_request`, `invalid_audio`, `invalid_candidates`, `model_incompatible`, `model_uncalibrated`, `model_not_found` (404), `payload_too_large` (413), `insufficient_speech` (422 on `/v1/audio/embeddings`), `voice_id_disabled` (400), `unsupported_output_mode` (400), `model_unavailable` (503), `capacity_exceeded` (503).
- Single-clip VAD is measurement-only: embeddings under one `model_key` are identical with or without `--vad-model`.

---

## 4. Direct CLI Speculative Decoding & Benchmarking (`perf_graph` / `perf_inkling` / `perf_nemotron`)

**Qwen4 on Intel Arc B390:** use the [seeded Responses benchmark](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) for sampled server performance. `perf_qwen4 --parity` checks greedy decoding, not sampled throughput. Run one server at a time with the same GGUF and compare only matching outputs. The Vulkan path does not require Level Zero.

**Linux Vulkan NVMe expert streaming:** Native MTP works with streaming `qwen4exp` and `qwen35moe` experts when the plan fits the MTP KV/state and resident MTP weights; automatic MTP is omitted under pressure and listed in the plan omissions. Startup and plan summaries mark active MTP (`moe-stream+mtp` / `qwen35moe+moe-stream+mtp`). Use `--n-draft 1` to require it or `--no-draft` to disable it. For Qwen4 on B390, compare `--no-draft` with an explicit `--draft` DFlash-2 GGUF at the same `--moe-cache-mb`; check for `vulkan (dflash2+burst+moe-stream)` at startup. The [greedy HTTP recipe](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#drafting-with-nvme-expert-streaming) is separate from the sampled benchmark above and `scripts/bench_moe_b390.py` (which disables drafting).

**Linux Intel B390, source builds only:** build `cargo build --release --locked --bin perf_glimmer_xe` for the [Glimmer 1.5 INT4 Xe benchmark](recipes/glimmer-1.5-arc-b390.md). This is separate from `perf_glimmer` and the Metal `glimmer` command. Pass `--model` with Meta's official Q4_K GGUF and `--prompt` or `--ids`. `--dflash FILE` enables confidence-based verification; `--xmx` separately enables FP16 prefill, which can change close predictions. Compare tokens with the same prefill mode. [Saved inputs and results](recipes/glimmer-1.5-arc-b390-2026-12-19.json) cover greedy text only, not Intel `serve`, `info`, `catalog`, `probe` or vision support. Muse Inference has no measured Intel baseline.

When benchmarking raw silicon speed or running standalone batch generation without HTTP:

```bash
# Inspect all options
./perf_graph --help

# 1. Hardware matrix 512-token prompt prefill benchmark
./perf_graph --model /path/to/Qwen3.5-4B-IQ4_XS.gguf --pp 512

# 2. Lossless DFlash + 2-branch Weaver block-diffusion speculative decoding (macOS Metal 4 / Vulkan)
./perf_graph \
  --model /path/to/Qwen3.5-4B-IQ4_XS.gguf \
  --dflash /path/to/qwen35-4b-dflash-Q4_K_M.gguf \
  --n-gen 256 \
  --prompt "<|im_start|>user
Derive the closed-form sum 1^2 + 2^2 + ... + n^2 by induction.<|im_end|>
<|im_start|>assistant
<think>
</think>

"

# 3. Draft-free empirical n-gram Prompt-Lookup (`--lookup`) speculative decoding (ideal for code edits/refactors)
./perf_graph \
  --model /path/to/Qwen3.5-4B-IQ4_XS.gguf \
  --lookup "<|im_start|>user
Refactor the function below...<|im_end|>
<|im_start|>assistant
<think>
</think>

" \
  --n-gen 128

# 4. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on NVIDIA RTX PRO 6000 (96 GB, sm_120a):
#    pp4096 + tg256 SHA-256 M=1 parity, 16K..128K multi-turn agentic sweep, 256K NIAH & 128K..1M active-context sweep
./perf_nemochonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 32768 --chunk 2048 --pp 4096 --n-gen 256 --verify-parity
./perf_nemochonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 135168 --chunk 2048 --n-gen 128 --agentic-bench 16384,32768,65536,131072
./perf_nemochonk --model /path/to/NemoChonk-Nano-95B-A7B-Preview --chunk 2048 --n-gen 128 --maxctx-bench 131072,262144,524288,1048576

# 5. Meta Muse Glimmer 1.5 30B (`NVFP4` + block-16 `DFlash-2`) on NVIDIA RTX PRO 6000 (96 GB, sm_120a):
./perf_glimmer --model /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf --gpu-parity
./perf_glimmer --model /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf --dflash /path/to/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf --n-draft 15 --ctx 135168 --n-gen 128 --context-sweep 128,512,2048,8192,32768,131072

# 6. RTX 5090 NVFP4: default 16-node tree. Take the median Gen rate, not the context-sweep decode rate.
for i in 1 2 3; do
  ./perf_glimmer --model /path/to/Muse-Glimmer-1.5-30B-NVFP4.gguf --ctx 8192 --n-draft 15 --n-gen 512
done
```

---

## 5. Multi-Question Decision Batching (`eval_logits_batch`) — Contributor & Agent Guide

The `/v1/systemone` and `/v1/decisions` endpoints score `Q` independent question suffixes sharing a common `prefix` (system prompt + context document). Instead of evaluating each `(prefix + suffix_q)` independently (`Q` separate forward passes, or `1` primed prefix pass + `Q` small prefill passes), modern GPU backends implement **read-only segmented prefill batching** via `eval_logits_batch(&mut self, ..., prefix, suffixes)`.

### Core Architecture

All `Q` suffixes are packed contiguously into a single sub-batch activation buffer `[sub_n, d_model]` (`sub_n = sum_q len(suffix_q)`), and processed **together** through shared dense GEMMs, MoE router/group-GEMM deduplication, norms, and residuals, while **attention and recurrent state ops isolate every segment**:

1. **Prefix state read-only (`[0..prefix.len())`)**:
   - The shared prefix is evaluated/restored ONCE before any sub-batch (`allow_exact = true`).
   - All recurrent states (GDN SSM/conv1d in Qwen 3.5 / Qwen 4; SWA/full short-conv in Inkling 2 Mini) and prefix KV slots `[0..prefix.len())` are treated as **read-only initial conditions**.
   - Every segment starts its recurrent recurrence cleanly from the saved prefix state (e.g., reloading prefix `conv_state` / SSM `h` whenever local segment offset == 0) and **never** writes modified recurrent state back to live prefix state buffers or prefix checkpoints.
2. **Logical vs. physical KV & RoPE mapping**:
   - Within segment `s` starting at packed offset `seg_off`, local token `local_t` (`0..seg_len`) has **logical position** `pos0 + local_t` (used for RoPE, causal mask `k_log <= pos0 + local_t`, relative bias `dist = q_log - k_log`, `tau(pos0 + local_t)`, and SWA window bounds).
   - Suffix K/V writes go to **disjoint physical slots** `pos0 + seg_off + local_t` (or modulo ring size for SWA), mapped back inside attention via:
     `k_phys = (k_log < pos0) ? k_log : (pos0 + seg_off + (k_log - pos0))`.
   - Prefix KV entries `[0..pos0)` are shared across all segments at zero copy cost, and segments never see each other's tokens.
3. **Final logit extraction without `[sub_n, vocab]` allocation**:
   - Only the final token of each segment (`seg_off + seg_len - 1`) is copied into the single-token output head (`RMSNorm -> LM head -> logits`) so VRAM stays flat regardless of `Q`.

### Per-Engine Implementation Summary

| Engine | Target Architectures | Segmented Signal / Frame | Attention & Recurrence Isolation | Sub-batch Cap |
| :--- | :--- | :--- | :--- | :--- |
| `Qwen4Gpu` / `Qwen4Prefill` | Qwen 4 (`qwen4exp` hybrid GDN + sparse/full QSA + PLE) | `i_pf_frame[3] |= 0x4000_0000`, `n_segs = frame[5]`, `stab = frame[6]`, `frame[8..]` per-tok segment start flag + `mrope_mode = 2` | `qwen4_gdn_chunk` & `qwen4_pf_ops` (`PF_OP_GDN_CONV_SILU`, `PF_OP_PLE_CONV_ADD`, `PF_OP_IDX_K_POOL`) read-only at segment starts; `qwen4_qsa` (`QSA_OP_PREP`) + `qwen4_qsa_idx`; `qwen4_qsa_fa` / `qwen4_qsa_fa_sparse` `tgid.z = seg_idx` | `<= 512` (preserves `hc_sk`/`BM` schedule -> 100% parity) |
| `Qwen35Gpu` / `Qwen35Prefill` | Qwen 3.5 / 3.8 Vulkan + macOS MoE (`qwen35moe`) | Same bit-30 `i_pf_frame` protocol | `qwen4_gdn_chunk` & `qwen4_pf_ops` read-only at segment starts; `qwen4_qsa_fa` `tgid.z = seg_idx` | `<= 511` (preserves `PF_MOE_BN_SMALL=32`) |
| `Qwen35MetalEngine` / `GpuPrefill` | Qwen 3.5 / 3.8 dense on macOS Metal 4 (`qwen35`) | `i_frame` bit-30 frame (`elementwise.metal` `PF_GDN_AB_CONV` `a1=4`, `attn.metal` sentinel `pos=0xFFFFFFFE`) | `qwen4_gdn_chunk.metal` read-only `tgid.z`; `PF_ATTN_PREP_KV` `a0 |= seg_off << 16`; `attn.metal` `wg_id.z` | `pf.max_batch` |
| `FlintGpu` / `FlPrefill` | RecursiveSI Flint (`flint`, SWA ring + NoPE global) | `i_pf_frame[3] |= 0x4000_0000`, `frame[8..]` = `pos_rope`, `stab = 8 + sub_n` | `flint_ops` (`FL_OP_QK_NORM_ROPE_KV`) writes physical `pos % kv_len` with `pos_rope`; `flint_attn` OP 2 `tgid.z = seg_idx` | `<= min(swa_free, 383)` (`swa_free = swa_ring_len - n_swa`; preserves `use_bn64=false`) |
| `InklingGpu` / `PrefillPlan` | Inkling 2 Mini (`inkling2_loop`, SWA/full + short-conv + rel bias) | `ink_kv_prep` `has_dyn |= 4`, `OP_SHORT_CONV` `flags |= 32`, `ink_attn_prefill` `use_frame = 4` | `i_frame[1..=sub_n]` keeps exact `tau`; `i_frame[2048..]` holds `local_t` (mirrored into `conv_state[conv_meta_slot]`); `OP_SHORT_CONV` `flags & 8` commit skipped; `gl_WorkGroupID.z` / `wg_id.z = seg_idx` | `<= min(t_cap, 2047, swa_free)` |
| `Glimmer` (`crates/model/src/glimmer.rs`) | Muse Glimmer 1.5 (`muse-glimmer` macOS Metal) | `Frame.flags = 1`, `n_segs <= 32`, `frame[8..]` `tok_pos`, `frame[264..]` `tok_seg0`, `frame[520..]` `seg_out` | `OP 2` uses `tok_pos` for RoPE & `f.pos + g.y` physical KV write; `OP 3` (`FP16`/`Q8_0`) maps `j >= f.pos` via `f.pos + seg0 + (j - f.pos)`; `OP 0` head projects `seg_out[group.y]`; zero DFlash `tail` | `<= min(chunk, global_free, swa_free)` |

### 7 Non-Negotiable Contributor & Agent Invariants

1. **Always zero unused frame header words (`frame[4..8]`) on unsegmented paths.**
   GPU prefill buffers (`i_pf_frame` / `i_frame`) are reused across segmented and standard requests. Leaving stale `frame[5]` (`n_segs`) or `0x4000_0000` in `frame[3]` will corrupt subsequent single-turn chat or speculative verification passes.
2. **Enforce SWA ring disjointness (`sub_n <= swa_ring_len - n_swa_win`).**
   When `prefix.len() >= n_swa_win`, the oldest live prefix K/V sits at `(pos0 - n_swa_win) % ring_len`. Packing more than `swa_ring_len - n_swa_win` suffix tokens wraps the SWA ring and overwrites the tail of the prefix window! Always compute `swa_free` and either cap `eff_chunk_cap` or fall back to sequential `eval_logits` if `swa_free == 0`.
3. **Never cross kernel reduction / tile-shape boundaries inside `eval_logits_batch`.**
   GEMM/MoE tile shapes (`BM 32 vs 64`, `BN 32 vs 64`, `hc_sk 4 vs 1`) change FP16 accumulation trees. If changing `n_tok` crosses a dispatch-selection threshold relative to a single-question prefill (`BAT < 100.0` risk in `jevbench` calibration!), clamp the sub-batch token cap below the threshold (e.g., `<= 512` for Qwen 4, `<= 511` for Qwen 3.5, `<= 383` for Flint).
4. **Keep prefix caches read-only during sub-batches and allow exact-prefix matching for priming/batching.**
   `eval_logits()` and `generate_stream()` must still match **strict** prefixes (`l < prompt.len()`) so a final suffix remains to run the LM head, while `prime_prefix()` and `eval_logits_batch()` must allow **exact** matches (`l <= prefix.len()`, `allow_exact = true`) and preserve prefix KV / recurrent state across all sub-batches. For engines with optional speculative-draft snapshots (e.g. `InklingPrefixCache` + `DsparkGpu`), skip draft-less entries whenever a draft runner is active (`require_draft`) so `eval_logits_batch` cannot leave stale draft state.
5. **Gate `prime_prefix` in `decisions.rs` on `eval_items.len() >= 2`.**
   For a single question (`Q = 1`), eagerly priming + snapshotting the prefix only to run a 2-token prefill afterwards adds snapshot overhead with zero reuse.
6. **Keep Metal (`.metal`) and Vulkan (`.comp`) shaders in strict lockstep.**
   Both shader sets live in `crates/vk/{metal_shaders,shaders}/` and share the push-constant ABI and frame flags. Update **both** backends (plus WMMA variants such as `ink_attn_prefill_wmma.comp` and `flint_attn_wmma.comp`) whenever adding or modifying segmented ops, and verify both macOS Metal 4 (`cargo check --workspace --tests --locked --features metal`, which validates GLSL parse syntax in `crates/kernels/build.rs`) and Linux `glslc` / Vulkan compilation cleanly.
7. **Always provide a safe sequential `eval_logits` fallback.**
   Multi-slot configs (`n_seq_slots > 1`), empty prefixes, trailing/singleton work (`batch.len() == 1` on Flint/Inkling/`Qwen35MetalEngine`, or `q_sub = 1` still segmented on `Qwen4Gpu`/`Qwen35Gpu`), `suff_len > eff_cap`, architectures without prefill, and backends without segmented batching (e.g., `Backend::Cuda` unless explicitly implemented) must seamlessly fall back to sequential `eval_logits` and uniformly reject empty suffixes (`Err("empty suffix in eval_logits_batch")`).

### Verification Checklist for Any New Model or Edit

When adding or modifying `eval_logits_batch` on any backend, verify ALL FIVE invariants in a GPU test (see [crates/model/tests/qwen4_batch_parity.rs](crates/model/tests/qwen4_batch_parity.rs) and [crates/model/tests/all_engines_batch_parity.rs](crates/model/tests/all_engines_batch_parity.rs)):
1. **Sequential parity**: batched logits vs. sequential `eval_logits(prefix ++ suffix_i)` within `< 1e-3` max abs diff (including segments `< 8`, `>= 8`, and `prefix.len() > n_swa` wrap for SWA models).
2. **Order invariance**: reversing suffix order (`rev`) produces `0.000000` logit delta (proving zero cross-segment leakage).
3. **Prefix immutability & multi-sub-batch consistency**: running multiple sub-batches does not corrupt `[0..prefix.len())` KV or recurrent state, and matching suffixes across sub-batches yield identical logits (`< 1e-5`).
4. **Edge cases**: `Q = 0`, `Q = 1`, empty prefix, trailing singleton sub-batch, suffix exceeding `eff_cap`, and `pos0 + suf.len() > ctx` error handling.
5. **Chat / decode interleaving**: after running `eval_logits_batch` (and/or `prime_prefix`), follow-up `eval_logits` and `generate_stream` / autoregressive `step` sharing or breaking the prefix match cold baseline cleanly.
```

---

## 6. Proxy Mode (`lunatic-local proxy`)

`proxy` answers discovery itself and forwards inference to supervised copies of `lunatic-local serve`. An agent keeps one base URL and selects a configured **model ID** for chat, decisions, transcription, translation or speech. A group starts and stops as a unit; groups sharing an `exclusive_pool` take turns so large models do not need to fit in memory together. Ordinary `serve` is unchanged.

```sh
lunatic-local quickstart                           # general agent guide
lunatic-local proxy --help                         # proxy flags and fields
# --example-config prints annotated YAML to stdout and writes no file itself.
# Avoid overwriting an existing file, then edit paths, flags and groups for this machine:
(set -o noclobber; lunatic-local proxy --example-config > models.yaml) || echo "models.yaml already exists"
lunatic-local proxy models.yaml --check            # same validation as startup
lunatic-local proxy models.yaml                    # serve
```

`quickstart` is general guidance and neither it nor `--example-config` writes a file or starts the server. `--check` reports resolved membership, diarizer attachments/copies and warnings, exits `0` on warnings and nonzero on errors, and never loads weights, builds sidecars, binds ports or promises the combination fits. Check per-model memory with `lunatic-local info <model> --ctx N` and hardware with `probe`.

A tested 16 GiB Apple Silicon config (Qwen4, Muse Glimmer, Cohere + Nemotron ASR with diarization, Qwen3-TTS and Hy-MT3 in one pool) lives at [`recipes/proxy/apple-silicon-m4-16gb.yaml`](recipes/proxy/apple-silicon-m4-16gb.yaml) with checkpoint sources and request examples in [`recipes/proxy/README.md`](recipes/proxy/README.md).

Children inherit the proxy process environment; there is no YAML environment field or variable expansion, and requests cannot set environment variables. Put per-model flags in `args` and set variables shared by the proxy and its children in the parent shell so both `--check` (which reads `LUNATIC_CUDA_DEVICE` for diarizer eligibility) and startup use the same values:

```sh
LUNATIC_CUDA_DEVICE=0 lunatic-local proxy models.yaml --check
LUNATIC_CUDA_DEVICE=0 lunatic-local proxy models.yaml
```

To carry a main agent's conversation across model switches in an `exclusive_pool`, set `kv_cache_dir` in the YAML and `kv_cache: true` on the models that should keep their KV cache when evicted and reload it when their group comes back (Qwen4 GPU banks only; see [KV Snapshot](#kv-snapshot-across-proxy-model-switches-serve---kv-snapshot-qwen4-gpu-banks)). Alternatively, without any YAML changes, export `LUNATIC_KV_SNAPSHOT_DIR=<dir>` before `proxy`: every text child then saves to `<dir>/<model id>.kv`. `args: ["--kv-snapshot", "<file>"]` picks a file explicitly.

### YAML fields, defaults and rules

| Field | Default | Meaning |
|---|---|---|
| `host` | `127.0.0.1` | Bind IP. Off-loopback binding logs a warning; there is no authentication layer. |
| `port` | `8080` | Public port `1..=65535`. |
| `default_model` | none | Existing model ID used for omitted/`default` selectors. |
| `wait_timeout_s` | `300` | Positive integer. Caps each request's pre-dispatch wait (queueing/draining/loading) and each group launch; request wait expiry returns `504` and a group launch timeout returns `503`. Never interrupts a live response. |
| `kv_cache_dir` | none | Directory for per-model KV cache snapshots (`kv_cache` below); created on demand. |
| `models` | required | Nonempty mapping ID -> model settings. |
| `groups` | required | Nonempty mapping name -> group settings. |

- **Model fields:** `path` (required GGUF file or checkpoint directory the proxy can inspect without loading weights; see supported types below); `name` (optional display text, defaults to ID); `ctx` (optional positive `u32` only for text/decision models; omit for `serve` defaults, currently `2048` for a GGUF file and `32768` for a directory); `kv_cache` (optional boolean, default `false`, text/decision models only, needs `kv_cache_dir`: the child gets `--kv-snapshot <kv_cache_dir>/<id>.kv`, so an evicted model dumps its conversation KV cache and reloads it when it comes back — see [KV Snapshot](#kv-snapshot-across-proxy-model-switches-serve---kv-snapshot-qwen4-gpu-banks); with `kv_cache_dir` set, text children without `kv_cache` get `--kv-snapshot off` and ignore `LUNATIC_KV_SNAPSHOT_DIR`); `args` (optional string array of `serve` flags, one per element, e.g. `["--tp", "2", "--devices", "0,1"]`).
- **Group fields:** `models` (required nonempty ordered list); `startup` (`lazy` default or `eager`); `exclusive_pool` (optional nonblank pool label, unrelated to device names); `diarizer` (optional `path` to a valid Nemotron-3-Diarization checkpoint and optional `attach_to` list); `speaker_model` (optional `path` to a valid `ecapa_tdnn_speaker` Voice ID checkpoint and optional `attach_to` list; requires `diarizer` on the same group).
- Keys are unique, nonblank and case-sensitive. Model IDs appear in argv, URLs and headers: one or more `/`-separated segments matching `[A-Za-z0-9][A-Za-z0-9._:+-]*` (e.g. `team/qwen4:fast`); `default` is reserved. Group/pool names are arbitrary internal labels.
- Every model ID belongs to exactly one group; at most one eager group may use an `exclusive_pool`.
- Paths (including relative paths in child `args` for `--draft`, `--ple`, `--mmproj`, `--vad-model`, `--moe-profile`, `--kv-snapshot`) resolve from the YAML directory, not the caller's cwd; no shell or variable expansion. Explicitly configured `--draft`, `--ple`, `--mmproj` and `--vad-model` paths must exist even alongside `--no-draft`, `--no-mmproj` or `--no-vad`, so omit disabled input paths. `--moe-profile` and `--kv-snapshot` values `0`, `off`, `false` or `none` pass through unchanged as `serve`'s disable sentinel instead of paths, and their paths need not exist beforehand (the child creates them at shutdown).
- `path` must be inspectable without loading weights: ASR (Cohere, Whisper or Nemotron 3.5), TTS (Qwen3-TTS), a standalone `ecapa_tdnn_speaker` Voice ID checkpoint directory, a NemoChonk directory, a Qwen4 or Inkling HF directory, or a GGUF architecture `mistral3` (Nemotron-3.5-Decision), `qwen4` / `qwen4exp`, `qwen35` / `qwen35moe`, `flint`, `muse-glimmer`, `hunyuan-dense`, `nemotron_h` / `nemotron_h_moe`, `inkling2` / `inkling2_loop` or `dory2` (Apple Silicon Metal, AMD RDNA 3/3.5 Vulkan & NVIDIA CUDA on DGX Spark `GB10` / RTX 3090). Other paths — for example a NemoChonk GGUF or a Qwen3.5 HF directory — are rejected by `--check` and startup even when `serve` can load them directly.
- `args` accepts known `serve` options and their arity only. Reject extra positionals, duplicates, missing values, `--help`/`--version`, other modes and overrides of `--host`, `--port`, `--served-model-name`, `--ctx`, `--diarizer` or `--speaker-model`. Backend weight/runtime checks stay in `serve`.
- Unknown fields, duplicate keys, multiple YAML documents and broken references are errors; diagnostics name the field and offending ID.

### Groups, pools, memory and diarizers

- A group's members start in listed order and requests wait for **every** child to be ready. Partial launch, startup timeout or invalid readiness reaps the whole attempted group, marks it `failed`, and returns `503` to its waiters; a later request can retry from cold.
- A request holds a lease on its group through the last response byte. Switching waits for all leases, then stops and reaps all old children before starting the replacement; old and new groups in one pool never overlap, live responses are never interrupted for a switch deadline, and arrival order is fair. If switch waiters cancel or time out, the resident group resumes without restarting.
- An unpooled group stays resident after first lazy load; no idle eviction. Put groups in an `exclusive_pool` to let them take turns. An `eager` group loads at proxy start but can still be replaced if pooled.
- The proxy does not estimate memory. Plan each group's simultaneous footprint with `info` and choose `ctx`, quantization and flags for the machine. Pooled switches release old process memory before the replacement loads; `.qsc`, `.asrc`, TTS caches and profiles persist on disk (only process-local KV/warm state is lost).
- **Small machine:** in the sample config, add `exclusive_pool: large` to `audio` so any audio request replaces the resident large LLM with the whole audio group.
- `diarizer` is optional on any group; `attach_to` (if present) is a nonempty list of distinct ASR IDs from that group and narrows eligibility. Unknown/out-of-group/non-ASR targets and bad checkpoints are configuration errors. Each eligible selected ASR child loads a separate diarizer copy; `--check` reports the copy count so `attach_to` can limit it.
- Automatic attachment is validated on Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan (device 0), and NVIDIA Blackwell `sm_120a` and DGX Spark `sm_121a`, following `serve` device selection (`--device`, `LUNATIC_CUDA_DEVICE`). On a CPU-only host (or `--device cpu`) the configured diarizer is skipped with `unsupported_backend`. Incompatible/unconfirmed devices warn and skip attachment; ordinary ASR remains available, while an actual child load failure fails the group. Effective state appears under `capabilities.audio_diarization` before first load: `{"supported":true}`, or `{"supported":false,"reason":"..."}` with `estimated_word_timestamps`, `not_configured`, `not_selected`, `unsupported_backend` or `unvalidated_device`. Supported means configured, not resident.
- Diarised requests use `response_format=diarized_json`, or `verbose_json` with `diarize=true`, `1` or `yes` (same as `asr_http`); incompatible requests return `400` before any group switch.
- `speaker_model` is optional on any group that also configures a `diarizer`; `attach_to` (if present) must be a nonempty list of distinct model IDs from that group that are already eligible for the group's diarizer. `--check` reports `speaker_model` attachments and `speaker_model copies: N` (each eligible selected ASR child loads a separate pure-CPU speaker model). A standalone `ecapa_tdnn_speaker` entry in `models:` gets `surfaces: ["audio/embeddings"]` and rejects `ctx`. Diarised `/v1/audio/transcriptions` requests opt in with `identify_speakers=true` + `candidates` and/or `return_speaker_embeddings=true`; the child's `capabilities.voice_id` (`{"supported":true,"model_key":...,"dimension":192,"calibrated":bool}` or `{"supported":false,"reason":...}` in `not_configured` / `not_selected` / `unsupported_backend` / `estimated_word_timestamps` / `unvalidated_device`) is visible before first load.

### Discovery, selection and errors

- GET `/v1/models` and `/models` list all configured IDs in stable order with the existing envelope, first/last IDs, display name, context where applicable, surfaces and known capabilities. Single-ID paths `/v1/models/{id}` and `/models/{id}` are percent-decoded; `/v1/models/default` (also `/models/default`) resolves `default_model` or the sole model, otherwise `404`. Paths and raw child flags are never exposed.
- `status.value` is `unloaded`, `loading`, `loaded`, `draining` or `failed`. Cold entries use ASR/TTS inspectors and GGUF/checkpoint metadata; live entries use the child's `/v1/models`, overlay the public ID, display name, proxy state and effective diarization, and discard runtime-only claims on unload. GETs never start a model.
- GET `/props` and `/v1/props` describe the default text model (or the sole text-like model if no text default exists), using the configured default only if it supports text; decision-only models count as text-like for `/props`. Cold known properties, live child properties when ready, otherwise only `{"models_autoload":true}` when ambiguous or audio-only; `models_autoload` is always `true`. It never chooses the most recently loaded model or starts one.
- GET `/health` reports proxy liveness (not whether every lazy model runs): `starting` during eager activation, `degraded` after group failures, otherwise `ok`, HTTP 200 while accepting requests. Failures do not block unrelated groups.
- POST routes: `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/decisions`, `/decisions`, `/v1/systemone`, `/systemone`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech`, `/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`. Unknown routes return `404`; there is no generic forwarding.
- Selector sources: top-level JSON `model`; SystemOne multipart `request` JSON's `model`; audio multipart form field `model`; ASR raw audio also accepts query `model`, and a nonempty form field overrides it; `/v1/audio/embeddings` accepts a multipart/JSON `model` field or `?model=`, and `/v1/audio/voiceprints/identify` accepts multipart `model` or `?model=` (it requires multipart `file` + `candidates`). Explicit unknown ID -> `404`; wrong surface or malformed selector -> `400`. Omitted or `default` chooses `default_model` if compatible, else the sole compatible model; ambiguous/none -> `400` asking for a model ID. Never substitute a different model. `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify` route **only** to a configured standalone `ecapa_tdnn_speaker` model (an ASR model with an attached `speaker_model` returns `400` on those routes); standalone Voice ID routes never evict an ASR pool.
- Validate route, body size, framing needed for routing, selector, surface and ASR task/diarisation compatibility **before eviction**. Voice ID candidates, `model_key`/dimension, calibration and threshold overrides on `/v1/audio/voiceprints/identify` and opted-in `/v1/audio/transcriptions` are validated before any pool switch (`400` with coded `Problem.code`). Endpoint-specific validation stays in the child: a bad prompt, voice, codec, streaming option or audio file can still cause a switch and a child-side `4xx`.

### Limits, relay, failures and shutdown

- Admission limits: `64` concurrent POST requests and `512 MiB` of concurrently reserved upload bytes (reserves `Content-Length`, or the endpoint cap for chunked bodies); exhausted capacity returns `503`. Body caps: `32 MiB` text/decisions and Voice ID (`/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`), `256 MiB` ASR transcriptions/translations, `16 MiB` TTS; oversize -> `413`. `wait_timeout_s` applies only before dispatch (`504` on request wait expiry, `503` on group launch timeout); no proxy generation timeout runs after dispatch.
- Relay preserves original body bytes, path and query with a recomputed `Content-Length`. Forwarded headers: `Content-Type` (including boundaries), `X-Session-Id`, `X-Lunatic-Session`, `Typesafe-Danger-Zone-Images`. Connection-specific headers, caller credentials and `Host` are stripped. Status, end-to-end headers (including prefix-cache metrics) and body stream with backpressure for SSE/PCM; inference is never replayed. Broken upstream before headers -> `502`; a broken stream after headers stays an error. Clean HTTP EOF stays clean (no SSE terminator synthesized).
- Client half-close is not supported: a peer FIN cancels the connection even before response headers; do not half-close the write side before reading a response.
- A crashed child makes its group unavailable: drain live responses then clean up siblings. If a text worker fails while its HTTP listener stays up, an upstream `503` or unexpected transport failure checks the same child's `/health` with a short timeout, forwards the original result, and handles failed health as a crash after draining. Stale checks from an old child are ignored; ordinary application errors cause no background polling or restarts.
- Children run as the current executable with `serve <path> --host 127.0.0.1 --port 0 --served-model-name <id>` plus resolved flags. They inherit the proxy process environment (e.g. `LUNATIC_CUDA_DEVICE`); there is no YAML environment mapping, and requests cannot set flags, paths, ports, executables or environment variables.
- `SIGINT`/`SIGTERM` stops admission, rejects queued requests with `503`, drains within bounds, and terminates/reaps all children including loading ones. Bounds: up to `2 s` graceful HTTP shutdown per connection and up to `2 s` more connection cleanup, at most a `30 s` lease grace for live responses, and `SIGTERM` with up to `10 s` before `SIGKILL`. Unconfirmed exit blocks the pool rather than overlapping groups. Children also exit when the parent disappears.
- Lifecycle logs on stderr cover group loading/loaded/stopped/failed transitions with elapsed times, child exit causes and the stopping signal. Prompts, uploads, credentials and full child argv are never logged.

### Request examples

```sh
curl -fsS http://127.0.0.1:8080/v1/models    # inspect status.value for residency

# Chat and switch groups (qwen4 -> flint drains qwen4 after live responses finish)
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4", "temperature":0, "max_tokens":64,
  "messages":[{"role":"user","content":"Say hello."}]
}'
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"flint", "temperature":0, "max_tokens":64,
  "messages":[{"role":"user","content":"Say hello."}]
}'

# Transcription, optionally with speaker labels (Cohere configured with diarizer)
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions -F file=@audio.wav -F model=cohere
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=cohere -F response_format=diarized_json

# Speech synthesis (add --cpu to the TTS model's args on hosts without Apple Silicon Metal)
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "model":"tts", "input":"Hello from lunatic-local.", "voice":"ryan", "language":"english", "response_format":"wav"
}' --output welcome.wav

# HY-MT3 translation uses chat completions, not /v1/audio/translations
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"hy-mt3", "temperature":0, "max_tokens":256,
  "messages":[{"role":"user","content":"Translate into English: ..."}]
}'

# Voice ID: standalone embeddings / matching (model `voice-id` is an ecapa_tdnn_speaker directory)
curl -fsS http://127.0.0.1:8080/v1/audio/embeddings -F file=@clip16k.wav -F model=voice-id
curl -fsS http://127.0.0.1:8080/v1/audio/voiceprints/identify \
  -F file=@clip16k.wav -F model=voice-id -F "candidates=$(cat candidates.json)" \
  -F accept_threshold=0.5 -F ambiguity_margin=0.1

# Voice ID attached to a diarised transcript (group `audio` has diarizer + speaker_model)
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@meeting.wav -F model=cohere -F response_format=diarized_json \
  -F identify_speakers=true -F "candidates=$(cat candidates.json)" \
  -F accept_threshold=0.5 -F ambiguity_margin=0.1
```
