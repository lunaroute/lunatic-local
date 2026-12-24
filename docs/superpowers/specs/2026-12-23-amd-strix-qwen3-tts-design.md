# Qwen3-TTS-12Hz on AMD RDNA 3.5 (Strix) Vulkan — Design (2026-12-23)

## Intent

Run Qwen3-TTS-12Hz (`0.6B`/`1.7B`, `Base` X-vector voice cloning + `CustomVoice` preset speakers) natively on AMD RDNA 3/3.5 Wave32 Vulkan GPUs (Radeon 890M / Strix Point, Strix Halo, RDNA dGPUs; RADV), through the existing `lunatic-local speak`, `lunatic-local serve <tts_dir>` (`/v1/audio/speech`), `perf_tts` and `lunatic-tts` library surfaces, with the same checkpoints, `.ttsc` cache, request semantics and host sampling as the Apple Silicon Metal and NVIDIA CUDA engines, and greedy parity against the CPU FP32 oracle.

## Approaches

The Metal engine (`crates/model/src/qwen3_tts_gpu.rs` + `qwen3_tts.metal`) already defines the complete op graph: 28-layer Talker (GQA-16/8, `head_dim 128`, QK-RMSNorm, split-half RoPE, SwiGLU), 5-layer 15-step Code Predictor, 12 Hz `SWA=72` streaming vocoder (SplitRVQ, 8-layer pre-transformer, 2× ConvNeXt upsampling, 4 decoder blocks with overlap-add transposed convolutions), the speaker+language KV prefix cache, and the single-submission Code Predictor chain. Porting that graph to GLSL compute (32-lane subgroups) and reusing the backend-neutral Rust pieces (CPU FP32 ECAPA-TDNN speaker encoder, `TtsRng`/`sample_logits`, `.ttsc` cache) keeps numerics and behavior aligned across backends. The alternative — a CUDA-port of the CUDA engine's pipelined GEMM/graph design — was rejected because RDNA Wave32 lacks `cp.async`-style tensor-core paths and the workloads are bandwidth-bound.

## Decisions

- **Device gate:** 32-lane subgroups (RDNA Wave32 via `subgroupSizeControl`); otherwise `TtsEngine::load` fails with an explicit error and `devices()` omits the device. Intel XMX (SIMD16) is not listed for TTS in `catalog`/`probe`. `amd-rdna-apu` and `amd-rdna-dgpu` are added to `TTS_HW`.
- **Shader modules** (`crates/vk/shaders/`, compiled by `crates/kernels/build.rs`, wrapped by `crates/kernels/src/tts.rs`): one shared header `tts_common.glsl` (bindings, `Params` push constant, `FrameState` macros, subgroup helpers) and three modules so each pipeline's static shared-memory footprint stays minimal: `tts_ops.comp` (linear GEMV/GEMM, norms, RoPE+KV, attention, SwiGLU, residual/embedding/RVQ gathers, activations; 256 B shared), `tts_conv.comp` (tiled convolutions with shared x/weight tiles) and `tts_sampler.comp` (vocabulary sampler). Op selection is a specialization constant; the workgroup size is a specialization constant too (`layout(local_size_x_id = 2)`), with `required subgroup size = 32`.
- **Push constants + `FrameState`:** static shapes live in a 32-byte push constant; dynamic per-step values (`pos`, `seq_len`, `hist_len`) live in binding 7 (a 32-byte GPU buffer) so a single recorded command buffer replays across decode steps and across any prefill chunk length.
- **Weights:** F16 or Q8_0 (`quantize_q8_0_rows`, shared with ASR) for Talker/Code Predictor, F16 for the vocoder, cached in the backend-neutral `.lunatic-tts-<quant>-v1.ttsc`. Linear M=1 GEMVs read weights with 64-bit `uvec2` loads (`unpackHalf2x16` / sign-extended int8 unpack) and 4 independent accumulators; multi-row (prefill, vocoder) GEMVs process up to 16 rows per weight pass. `GpuWeight::record_dyn` binds `seq_len` from `FrameState` so one prefill recording covers 1–16 tokens (16-row blocking) instead of four fixed-size recordings.
- **Fused decode attention (OP 30):** for single-token steps (Talker decode, Code Predictor steps 1..14) QK-RMSNorm, split-half RoPE, the F16 KV write and register online-softmax GQA attention run in one `32 × (n_q + n_kv)`-thread workgroup (one subgroup per query/key head), with `memoryBarrierBuffer()` + `barrier()` between the KV write and the query reads. It replaces the OP 3 + OP 4 dispatch pair and is bit-exact for the KV write (≤ `1e-6` attention) against the split kernels on the real geometries (16Q/8KV/128 and 4Q/2KV/64, with and without history or a sliding window). Other head geometries (e.g. the synthetic test model's `head_dim 16`) keep the split path.
- **Code Predictor chain:** the 15-step chain (embedding gather → per-step transformer → LM head → on-GPU sampler → next-Talker embedding accumulation, OP 7/21/24) is one recorded submission per frame. The sampler keeps each thread's logits in registers with a used-bitmask and double-buffered per-subgroup maxima (one barrier per top-k pass) and matches host `sample_logits` exactly for greedy and `top_k/top_p`. A per-step fallback (host sampling) is used for `top_k == 0` or logits capture.
- **Vocoder:** race-free immutable-history convolutions (history tail snapshots + copies, as on Metal). Tiled kernels stage a transposed `[c][r]` x tile and vec4 weight tiles (one aligned 8-byte f16 load per vec4, `LDS.128` shared reads) in shared memory: OP 25 causal conv1d is 256 timesteps × 32 output channels × 16-input tiles (each thread owns 2 timesteps and 2 channel tiles), OP 26 (overlap-add transposed conv) and OP 27 (stateless transposed conv) are 32 blocks × 32 channels × 32-input tiles with one kernel offset per workgroup (`z`). Conv weights are uploaded **channel-major** (`[in_c][k][out_c]`, `[k][in_c][out_c]`) so vec4 loads are aligned; the untiled fallback ops (10/16/17) read the same layout. Depthwise convs (ConvNeXt) use a per-channel kernel (OP 12).
- **Vulkan runtime:** `vk::Buf` and `vk::Gpu.device` hold `Arc<ash::Device>` so `Buf` is 64 bytes (it was 1.5 KB with an inline `ash::Device`), which removes multi-megabyte stack frames in engine loaders and lets engine structs box their large vocoder weight trees. Added `Gpu::device_name()`.
- **Discovery:** `catalog`/`probe` list the four Qwen3-TTS presets (`q8_0`, `f16`) on `amd-rdna-apu`/`amd-rdna-dgpu`; the probe fallback message names the three GPU backends.
- **Other docs:** [AMD RDNA 3.5 recipe](../../../recipes/qwen3-tts-12hz/qwen3-tts-12hz-rdna35.md), benchmark table in [docs/BENCHMARKS.md](../../BENCHMARKS.md), API/CLI notes in [docs/SPEECH.md](../../SPEECH.md).
- **Non-goals:** Intel XMX TTS (needs a 16-lane variant of the kernels), the Mimi ICL speaker encoder, a Vulkan `perf_tts` timing harness beyond what `TtsEngine` already reports, and lower-bit (Q4) Talker/Code Predictor weights (see "What is left").

## Verification

- **Kernel tests:** `qwen3_tts_vk::tests::fused_rope_attention_matches_split_kernels` (OP 30 vs OP 3 + OP 4, KV bit-exact, attention ≤ `1e-6`); standalone conv harnesses compared OP 25/26/27 against CPU references with random F16 weights on the real and synthetic vocoder shapes (max error ≤ `0.0075`).
- **Synthetic live test (`lunatic-tts --test live vulkan_tests`):** device enumeration, all-ops shader compile, synthetic checkpoint (`cp_h` 64 and 32, `F16` and `Q8_0`) Talker prefill logits/hidden cosine ≥ `0.9995`/`0.995`, Code Predictor fast chain == per-step fallback and GPU sampler == host sampling (greedy, `xvec_default`, 2 seeds), vocoder streaming across SWA wraps deterministic across 8 repeats, end-to-end prefix cache and non-fast-chain preservation.
- **Real checkpoint (`Qwen3-TTS-12Hz-0.6B-CustomVoice`):** greedy 4-frame WAV max sample diff vs the CPU FP32 oracle **`1e-6`**; prefix cache hit (`prefix_hit=9`) bit-identical PCM; cancellation returns `StopReason::Cancelled`. CLI `speak` (WAV, chunk sizes 1/8/16) and HTTP `/v1/audio/speech` (buffered WAV and chunked PCM streaming) verified.

## Measured (Radeon 890M, Ryzen AI 9 HX 370, 60.4 GiB LPDDR5x, RADV `STRIX1`, Vulkan 1.4.363)

`Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`, `--lang english`, `--chunk-frames 4`, warm `.ttsc`, `--max-tokens 400` (natural EOS):

| Quant / mode | Frames | Audio | Total | RTF (RTFx) | ms/frame | TTFA |
|---|---:|---:|---:|---:|---:|---:|
| `q8_0`, `temp 0.6 top_k 25` | 78 | 6.24 s | ~2.98 s | **0.478 (2.10×)** | 38.1 | ~210 ms |
| `q8_0`, greedy | 69 | 5.52 s | ~2.60 s | **0.471 (2.12×)** | 37.7 | ~207 ms |
| `f16`, sampled | 76 | 6.08 s | ~4.29 s | **0.706 (1.42×)** | 56.5 | ~313 ms |

Optimization history on the same sentence (sampled, `q8_0`): first port RTF `0.60` (1.67×) → shader split + `uvec2` GEMV loads + 16-row prefill blocking + tiled convs `0.485` → vec4 shared weight tiles + 32-channel transpose tiles + register sampler `0.473` → channel-major weight layout + fused decode attention `~0.478` (flat; the GEMV stages are at the DRAM ceiling).

Per-stage warm `q8_0`: Talker prefill (14 tokens) ~8 ms in one dispatch; Talker decode ~7.5 ms/token (GEMV-only chain 5.8 ms = **81 GB/s**, the APU's read bandwidth; ~465 MB of weights per token); Code Predictor ~20.6 ms/frame (GEMV-only ~17 ms = **75 GB/s**; ~1.28 GB of weights per frame); vocoder ~25 ms per 4-frame chunk (~6 ms/frame; the 7-tap causal convs run at ~450–850 GMAC/s). Dispatch+barrier overhead is ~0.8 µs per dispatch.

### What is left

- **Weight traffic is the floor.** At `q8_0` the Talker + Code Predictor read ~1.75 GB per frame; at ~80 GB/s that is ~22 ms/frame of the ~38 ms. Lower-bit Talker/Code Predictor weights (Q4) would cut it roughly in half (RTF toward ~0.35) but need an int4 unpack+FMA GEMV (RDNA Vulkan has no int8 dp4a) and a quality decision that should be made deliberately, not silently.
- **Vocoder convolutions** (~16 ms per 4-frame chunk) are latency-bound at roughly 2× their memory floor; a cooperative-matrix conv GEMM or persistent-kernel fusion of the per-residual-unit chain could recover a few milliseconds per chunk.
- **Dispatch latency** (~1 ms/token in the Talker, ~2.8 ms/frame in the Code Predictor over ~375 small dispatches) can only shrink by fusing more ops per kernel.
