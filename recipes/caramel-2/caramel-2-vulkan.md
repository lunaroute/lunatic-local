# Caramel-2 (`naklecha/caramel-2`) on Linux Vulkan (AMD RDNA / Intel Arc)

The default Linux build (`--features vulkan` / `gpu`) runs the 1.1B 48 kHz flow-matching TTS model
through the Vulkan engine `model::caramel_vk` (`crates/model/src/caramel_vk/` + one GLSL module
`crates/vk/shaders/caramel_vk.comp`, `kernels::caramel_vk`). Same CLI / HTTP surface as the Metal
and CUDA engines (`lunatic-local speak`, `serve`, `/v1/audio/speech`, `--stdin-jsonl`), no
sidecar, no extra dependencies; `--cpu` still selects the pure-Rust FP32 oracle, and `--quant`
other than `bf16`/`f16` is refused (weights are used as stored).

```bash
hf download naklecha/caramel-2 config.json tokenizer.json model.safetensors vocoder.safetensors \
  voices.safetensors NOTICE LICENSE --local-dir models/caramel-2
cargo build --release --locked --bin lunatic-local

./target/release/lunatic-local speak models/caramel-2 "Hey there, this is Caramel speaking on the Intel Arc." \
  --voice caramel-2-female --tone happy --steps 7 --best-of 1 --out hello.wav
./target/release/lunatic-local serve models/caramel-2 --host 127.0.0.1 --port 8080
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Streaming test.","voice":"caramel-2-male","response_format":"pcm","stream":true}' --output stream.pcm
```

## Engine

- One SPIR-V module with `OP` (specialization constant 0) and the workgroup size (constant 1)
  selecting 21 ops (`COps` ids): **0** Linear (`out = x . W^T + bias`, F32 activations × BF16
  weights widened in-kernel, FP32 accumulation; `M = 1` 8-row-per-workgroup GEMV and an `M > 1`
  32-row × 32-token tile with vec4 weight / vec2 token shared-memory reads), **1** RMSNorm,
  **2** RoPE (rotate-half, q/k), **3** KV write, **4** causal attention (one 128-thread workgroup
  per row × head, tiled softmax over the cache), **5** SwiGLU, **6** Add, **7** SiLU, **8** FSQ
  (`bf16(round(tanh(x)·s)/s)` half away from zero), **9** flow update, **10** SeqBuild,
  **11** Concat2, **12** Embed, **13** BuildRows, **14** Concat2Rows, **15** CopyStrided,
  **16** VocSnake, **17** VocDwConv (k = 7 dilated), **18** VocPwConv, **19** VocConvT
  (k = 2·stride), **20** VocOutConv (k = 7 + tanh). Vocoder convs load weights and activations as
  `vec4`.
- 6 fixed bindings: 0 = FP32 activation arena, 1..3 = typeless `uint` views (BF16 weights, f32
  tables, u32 aux), 4 = `vec4` weight view, 5 = `vec4` arena view (unused slots padded with the
  arena). The Metal engine (`crates/model/src/caramel_gpu/`) is the reference structure; the
  Vulkan port keeps the F32-only op set (no packed-half / MPP paths, `f16_act = false`). The 2.20
  GB `model.safetensors` is uploaded once and every tensor is a 64-byte-aligned `subview` (all
  415 safetensors offsets are 64-byte aligned; sizes multiples of 4). `CaramelVk` keeps `gpu` as
  its last field so buffers / pipes / recorded commands drop before `Gpu::drop`.
- `TtsEngine::load_caramel` picks Metal on macOS, CUDA when built with `--features cuda`, else
  Vulkan on `gpu` Linux builds, else the CPU oracle.

## Measured — Intel Arc B390 (Core Ultra X7 358H, ANV, 23.16 GiB heap)

`lunatic-local speak models/caramel-2 "Hey there, this is Caramel speaking on the Intel Arc." --voice caramel-2-female --tone happy`
(default 8-thread CPU; `LUNATIC_TTS_TIMING=1` prints the `timing:` line):

| Config | Audio | Engine time | RTF (RTFx) | prep / LM / flow / vocoder |
|---|---:|---:|---:|---|
| `steps=7, best_of=1` | 4.16 s (104 frames) | **3.46 s** | **0.83 (1.20×)** | 63 / 659 / 2,248 / 282 ms |
| `steps=16, best_of=1` | 3.68 s (92 frames) | 5.79 s | 1.57 (0.64×) | 60 / 568 / 4,766 / 250 ms |
| `steps=16, best_of=4` | 3.84 s (96 frames) | 14.10 s | 3.67 (0.27×) | 61 / 1,251 / 11,408 / 1,121 ms |

- CPU FP32 oracle on the same host: 2.56 s audio in 18.2 s (RTF 7.1, 0.14× RT) → Vulkan **5.3×**
  faster at `steps=7, best_of=1` and 4.1× at `steps=16`.
- `steps=7, best_of=1`: 104 frames of audio with `stop=eos`; exact Cohere Transcribe round-trip.
- `serve models/caramel-2`: `/v1/audio/speech` WAV 200 and streamed PCM 200, `X-Sample-Rate 48000`;
  the HTTP WAV transcribes correctly.
- Kernel bench (`caramel2_vk_kernels::linear_bench`): 460–970 GF/s on wide output rows
  (`m = 22..88`), ~210 GF/s on the parallelism-limited `m=22 k=4096 n=1024` down projection,
  112 GF/s on `M = 1` `k=2048 n=2048` (≈ 112 GB/s, near the iGPU's DRAM ceiling).

## Parity & tests

```bash
cargo test --release --locked --features vulkan -p model --test caramel2_vk_kernels -- --nocapture
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --features vulkan -p model --test caramel2_vk -- --ignored --nocapture --test-threads=1
```

- `caramel2_vk_kernels` (7 tests): Linear (F32, bias, `m = 1, 4, 8, 11, 22, 44, 88`), RMSNorm, RoPE
  + KV write + attention (single-row and grouped sequences), SwiGLU/Add/SiLU/FSQ, flow update,
  SeqBuild, Concat2, Embed — all vs plain CPU loops (`rel-rms <= 1e-6`, except the FSQ bf16
  rounding which is exact, and the f32 vs bf16-path tolerance of 1e-3 for `linear`).
- `caramel2_vk` (8 tests, real checkpoint, MLX fixtures in `crates/model/tests/fixtures/caramel2`):
  prefill `lm_h` / `res_h` rel-rms `6.7e-3` / `5.5e-3` (MLX BF16 reference), first generated
  patches `9.2e-7` / `1.4e-5` vs the CPU oracle with the same injected noise, batched-vs-single
  take0 `<= 5e-6` with the same stop patch, flow velocity `<= 9.3e-7`, deterministic across
  calls, vocoder **116.9 dB SNR** vs the MLX fixture (`>= 40 dB` gate) with stream == buffered
  (`max |diff| 0.0`), streaming matches `generate_unmastered` and emits incrementally (chunk_frames
  4 and 8), consumer-close / cancel stop early.

## Limits & follow-ups

- The flow decoder (12 estimator layers × 2 branches × 11 tokens per patch × steps) dominates
  runtime (65 % at `steps=7`, 82 % at `steps=16`). The naive F32 tiled GEMM is 2× slower than
  Apple M4 Metal at `steps=7` (RTF 0.83 vs 0.39); an XMX F16 cooperative-matrix GEMM
  (`qwen4_mm` F16) or a smaller-token-tile / split-K variant for `N = 1024, K = 4096` is the
  obvious next lever. The `M = 1` LM GEMV is already at ~112 GB/s (the iDRAM ceiling).
- Weights are uploaded once into VRAM (2.20 GB) — no zero-copy mmap on Vulkan; a 23 GiB heap
  holds the model plus the arena comfortably.
- AMD RDNA Vulkan runs the same shaders (no subgroup / cooperative-matrix dependency) but is not
  measured in this recipe; Apple Silicon keeps the native Metal engine (`caramel-2-apple-silicon.md`),
  NVIDIA CUDA keeps `CaramelCuda` (`caramel-2-cuda.md`).
