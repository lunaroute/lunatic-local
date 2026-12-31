# Caramel-2 (`naklecha/caramel-2`) on Linux Vulkan (AMD RDNA / Intel Arc)

The default Linux build (`--features vulkan` / `gpu`) runs the 1.1B 48 kHz flow-matching TTS model
through the Vulkan engine `model::caramel_vk` (`crates/model/src/caramel_vk/`). Same CLI / HTTP
surface as the Metal and CUDA engines (`lunatic-local speak`, `serve`, `/v1/audio/speech`,
`--stdin-jsonl`), no sidecar, no extra dependencies; `--cpu` still selects the pure-Rust FP32
oracle, and `--quant` other than `bf16`/`f16` is refused (weights are used as stored).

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

`LUNATIC_CARAMEL_XMX=0` (Intel) or `LUNATIC_CARAMEL_WMMA=0` (AMD RDNA 3/3.5) keeps the FP32 SIMD
`Linear` kernel for A/B benchmarking (`1.51×` slower on Arc B390; `1.8×–2.36×` slower on Radeon
890M).

## Kernels

Four SPIR-V modules (`crates/kernels/src/caramel_vk.rs`):

- `caramel_vk.comp` — core ops 0..15, one module with `OP` (spec constant 0) and the workgroup
  size (constant 1): **0** Linear, **1** RMSNorm, **2** RoPE (rotate-half, q/k), **3** KV write,
  **4** causal attention (32-thread workgroup per row × 2 heads, 16 threads per head each owning
  8 of the 128 dims, 16-lane `subgroupShuffleXor` dot product, single-pass online softmax, no
  shared memory), **5** SwiGLU, **6** Add, **7** SiLU, **8** FSQ
  (`bf16(round(tanh(x)·s)/s)` half away from zero), **9** flow update, **10** SeqBuild,
  **11** Concat2, **12** Embed, **13** BuildRows, **14** Concat2Rows, **15** CopyStrided.
- `caramel_voc.comp` — vocoder ops 16..20 (**16** VocSnake, **17** VocDwConv k = 7 dilated,
  **18** VocPwConv, **19** VocConvT k = 2·stride, **20** VocOutConv k = 7 + tanh) with vec4 loads and
  **no shared memory**, split out of the core module so the Linear tile's shared footprint does not
  cut its occupancy. `VocPwConv` and `VocConvT` hoist the 8-frame loop inside `k` so each weight
  `vec4` is read once across all 8 frames (and `VocConvT` reuses overlapping `x[l..l+8]` frames),
  cutting buffered vocoder time on Radeon 890M from `378 ms` → **`93 ms`** (`4.05×`, `29×` RT,
  SNR `119.2 dB`).
- `caramel_xmx.comp` — `Linear` on Intel XMX (`gpu.coopmat.f16_m == 8`, required subgroup size 16,
  `GL_KHR_cooperative_matrix`): 32 output rows × 32 tokens, BK = 32 double-buffered, WG = 128
  (8 SIMD16 subgroups: 4 row × 2 token), one `8×16×16` F16 fragment per subgroup, BF16 weights
  widened to F16 in shared, F32 activations rounded to F16 in shared, FP32 accumulate, epilogue
  straight from the accumulator registers. `M ≤ 4` uses an exact FP32 gemv instead (8 rows per WG,
  16 lanes per row, 16-lane shuffle reduce) — the FSQ `round()` boundary right after the m = 1
  backbone decode is sensitive to F16 noise (same reason the Metal engine keeps `m ≤ 4` FP32).
  Requires `K % 32 == 0` (every Caramel projection is a multiple of 64).
- `caramel_wmma.comp` — `Linear` on AMD RDNA 3/3.5 WMMA (`gpu.coopmat.f16_m == 16`, required
  subgroup size 32, `GL_KHR_cooperative_matrix`): single-stage `9.2 KB` shared tiles (WG = 128 = 4
  Wave32 subgroups) with register prefetching (issuing next-block DRAM loads before `coopMatMulAdd`
  so memory latency overlaps WMMA math) and direct register epilogue (zero epilogue staging). Uses
  the same exact FP32 GEMV for `M ≤ 4`, a `32×32` `BK = 64` tile (4 WMMA steps per barrier, 2
  contiguous cache lines per weight row, `(ceil(N/32), 1)`) for `5 ≤ M ≤ 32` (`best_of=1` flow
  `m=22`, encoder `m=5`), and a `64×64` `BK = 32` token-major tile (`2×2` fragments per subgroup,
  `(ceil(M/64), ceil(N/64))`) for `M > 32` (`best_of=4` flow `m=88`) for L2 weight reuse across
  token tiles.

Bindings for every op: 0 = FP32 activation arena, 1..3 = typeless `uint` views (BF16 weights / f32
tables / u32 aux), 4 = weights or K cache as a `vec4` view, 5 = arena or V cache as a `vec4`
view. The 2.20 GB `model.safetensors` is uploaded once with every tensor a 64-byte-aligned
`subview`; `CaramelVk` keeps `gpu` as its last field so buffers / pipes / recorded commands drop
before `Gpu::drop`. `TtsEngine::load_caramel` picks Metal on macOS, CUDA with `--features cuda`,
Vulkan on Linux `gpu` builds, else the CPU oracle.

## Measured — Intel Arc B390 (Core Ultra X7 358H, ANV, 23.16 GiB heap)

`lunatic-local speak models/caramel-2 "Hey there, this is Caramel speaking on the Intel Arc." --voice caramel-2-female --tone happy`
(default 8-thread CPU; `LUNATIC_TTS_TIMING=1` prints the `timing:` line). "Before" = PR #357
(F32 SIMD Linear, single shader module, old attention); "XMX" = current.

| Config | Audio | Before | XMX | RTF (RTFx) | prep / LM / flow / vocoder (XMX) |
|---|---:|---:|---:|---:|---|
| `steps=7, best_of=1` | 4.16 s (104 frames) | 3.46 s | **1.84–1.91 s** | **0.44–0.46 (2.2–2.3×)** | 30–36 / 484–496 / 959–1,023 / 199–206 ms |
| `steps=16, best_of=1` | 3.52 s (88 frames) | 5.79 s | **2.83 s** | 0.80 (1.24×) | 40 / 409 / 2,055 / 171 ms |
| `steps=16, best_of=4` | 3.84 s (96 frames) | 14.10 s | **7.53 s** | 1.96 (0.51×) | 37 / 667 / 5,745 / 812 ms |

- **CPU FP32 oracle** on the same host: 2.56 s audio in 18.2 s (RTF 7.1) → Vulkan is **~9.7×** faster
  at `steps=7, best_of=1`.
- **A/B levers** (`steps=7, best_of=1`, 4.16 s audio): F32 SIMD engine `2.78 s` → vectorized
  Linear + module split + new attention `2.74 s` → **XMX `1.84 s`** (`1.51×`). Warm flow step
  (recorded per-patch command, boosted clocks): 11.3 ms (PR #357) → ~2.3 ms.
- **Kernel bench** (`caramel2_vk_kernels::linear_bench`, 100 iters, cached weights, m=22):
  `k=1024 n=4096` 0.197 → **0.159 ms**, `k=1024 n=2048` 0.139 → **0.076**, `k=4096 n=1024`
  0.418 → **0.234**, `k=2048 n=1024` 0.131 → **0.115**; m=88 `1024×4096` 0.809 → **0.353** (2.3×).
- **Flow-step profile** (b=1, warm, before XMX): Linear 10.45 ms (92 %: down 3.8, gate/up 3.55,
  o 1.75, q 1.17, k/v 0.37), Attn 1.14 → 0.245 ms, Norm 0.18, RoPE 0.09, SwiGLU 0.10, SeqBuild
  0.06, FlowUpdate 0.07. AR step 22.3 ms: encoder m=5 10.7 ms, backbone/residual m=1 11.6 ms (at
  the ~100 GB/s DRAM ceiling), Attn 1.2–1.5 ms.
- `serve models/caramel-2`: `/v1/audio/speech` WAV 200 and streamed PCM 200, `X-Sample-Rate 48000`;
  the HTTP WAV transcribes correctly.

## Measured — AMD Radeon 890M (Ryzen AI 9 HX 370, RDNA 3.5, RADV STRIX1)

`lunatic-local speak models/caramel-2 "Hey there, this is Caramel speaking on the Radeon 890M." --voice caramel-2-female --tone happy`
(`LUNATIC_TTS_TIMING=1`). "SIMD" = `LUNATIC_CARAMEL_WMMA=0`; "WMMA" = default (`caramel_wmma.comp`).

| Config | Audio | SIMD | **WMMA** | RTF (RTFx) | prep / LM / flow / vocoder (WMMA) |
|---|---:|---:|---:|---:|---|
| `steps=7, best_of=1` | 3.68 s (92 frames) | 4.56 s (4.16 s, RTF 1.10) | **2.26 s** | **0.61 (1.63×)** | 32 / 584 / 1,384 / 112 ms |
| `steps=16, best_of=1` | 4.16 s (104 frames) | 8.97 s (RTF 2.16) | **4.85 s** | **1.17 (0.86×)** | 37 / 662 / 3,874 / 114 ms |
| `steps=16, best_of=4` | 4.16 s (104 frames) | 30.28 s (4.00 s, RTF 7.57) | **13.36 s** | **3.21 (0.31×)** | 40 / 1,949 / 10,516 / 509 ms |

- **Kernel bench** (`caramel2_vk_kernels::linear_bench`, 100 iters, SIMD → WMMA):
  `m=22 k=1024 n=4096` 0.399 → **0.175 ms** (1,056 GF/s, **2.28×**), `m=22 k=4096 n=1024`
  0.522 → **0.160 ms** (1,157 GF/s, **3.26×**), `m=22 k=2048 n=1024` 0.304 → **0.155 ms** (595 GF/s),
  `m=88 k=1024 n=4096` 1.019 → **0.361 ms** (2,044 GF/s, **2.82×**), `m=88 k=4096 n=1024`
  0.764 → **0.387 ms** (1,908 GF/s, **1.97×**), `m=15 k=2048 n=8192` 1.197 → **0.492 ms**
  (1,024 GF/s, **2.43×**).
- **Real-checkpoint parity** (`caramel2_vk`, 8/8 PASS + `lunatic-tts --test caramel2`, 5/5 PASS):
  prefill `lm_h`/`res_h` rel-rms `6.67e-3` / `5.57e-3`; first patch `1.38e-4` vs CPU oracle;
  batched flow vel `2.51e-4` / `2.60e-4`; vocoder **119.2 dB SNR** (`93.4 ms` for 2.72 s = `29.1×`
  RT, stream == buffered `max|diff| 0.0`); streaming `chunk_frames=4` TTFA `245.5 ms`.

## Parity & tests

```bash
cargo test --release --locked --features vulkan -p model --test caramel2_vk_kernels -- --nocapture
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --features vulkan -p model --test caramel2_vk -- --ignored --nocapture --test-threads=1
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --features vulkan -p lunatic-tts --test caramel2 -- --include-ignored
```

- `caramel2_vk_kernels` (7 tests): Linear (bias, accumulate, `m = 1, 4, 8, 11, 22, 44, 88`),
  RMSNorm, RoPE + KV write + attention (single-row, 5-row, grouped 44-row × 4 sequences), elementwise
  ops, flow update / SeqBuild / Embed / Concat2 — all vs plain CPU loops. Linear rel-rms is `~2e-7`
  on the FP32 path (`M ≤ 4` / `LUNATIC_CARAMEL_XMX=0`) and **`~2.1e-4`** on the XMX F16 path
  (`M > 4`); attention `2.6e-7`.
- `caramel2_vk` (8 tests, real checkpoint, MLX fixtures): prefill `lm_h` / `res_h` rel-rms
  `6.71e-3` / `5.55e-3` (MLX BF16 reference, unchanged from PR #357); first generated patch
  `1.73e-4` vs the CPU oracle, second `4.44e-3` (< 2e-2; F16 flow noise can flip an FSQ `round()`
  code later — the same property as the Metal F16 path, whole utterances are checked by ASR
  round trip); batched-vs-single `<= 6.1e-3`; flow velocity `< 1e-2`; deterministic across calls;
  vocoder **116.9 dB SNR** vs the MLX fixture with stream == buffered (`max |diff| 0.0`), streaming
  matches `generate_unmastered` and emits incrementally (chunk_frames 4 and 8), consumer-close /
  cancel stop early; exact Cohere Transcribe round trip of the `speak` output.

## Limits & follow-ups

- The flow decoder (12 estimator layers × 2 branches × 11 tokens per patch × steps) and the per-patch
  patch-encoder + backbone remain the runtime: the XMX GEMM runs at ~75 % of the iGPU's DRAM ceiling
  (`416 MB` of flow weights per step); the m = 1 backbone GEMV is already at ~100 GB/s. Further gains
  would need fewer weight reads (quantization is refused) or fused QKV/gate-up dispatches.
- AMD RDNA 3/3.5 Vulkan uses `caramel_wmma.comp` (`16×16×16` Wave32 WMMA); older Vulkan GPUs
  without cooperative matrices fall back to the FP32 SIMD shaders in `caramel_vk.comp`; Apple Silicon
  keeps the native Metal engine (`caramel-2-apple-silicon.md`), NVIDIA CUDA keeps `CaramelCuda`
  (`caramel-2-cuda.md`).
- Weights are uploaded once into VRAM (2.20 GB) — no zero-copy mmap on Vulkan.
