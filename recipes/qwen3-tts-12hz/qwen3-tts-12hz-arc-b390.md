# Qwen3-TTS-12Hz on Intel Arc Xe2 / Xe3 Vulkan (Arc B390 / Panther Lake)

Native Vulkan text-to-speech for **Qwen3-TTS-12Hz** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`,
`0.6B-CustomVoice`, `1.7B-CustomVoice`) on Intel Arc integrated GPUs through the ANV (Mesa) Vulkan
driver. The engine is the same `crates/model/src/qwen3_tts_vk.rs` the Radeon path uses; Intel Arc
needs no shader variant of its own, because the kernels only require **32-lane subgroups** and ANV
provides them through `VK_KHR_subgroup_size_control` (`subgroupSizeControl`), which `vk::Gpu`
already requests on Xe2/Xe3 for the Qwen4, Qwen 3.5 and Dory pipelines. See the
[design note](../../docs/superpowers/specs/2026-12-26-tts-vulkan-on-gpu-talker-sampling-design.md)
for the engine's per-frame submission structure and what was measured on the way here.

`catalog` lists `intel-arc` for the four Qwen3-TTS presets (`q8_0`, `f16`). Vulkan devices that
cannot grant 32-lane subgroups are rejected with an explicit error and are not listed.

## Download

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice
# Voice cloning: Qwen/Qwen3-TTS-12Hz-0.6B-Base (or 1.7B-Base) + a reference WAV
```

## Build

Default features on Linux already include the Vulkan (`gpu`) backend:

```bash
cargo build --release --locked --bin lunatic-local
```

## Commands

```bash
./target/release/lunatic-local probe --type tts

# Preset voice (CustomVoice)
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "Hello from Intel Arc." --voice ryan --lang english --quant q8_0 --out out.wav

# Voice cloning (Base) — CPU FP32 ECAPA-TDNN X-vector encoder + GPU Talker / Code Predictor / vocoder
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-1.7B-Base \
  "Hello from my local model." --ref-audio ref.wav --lang english --out speech.wav

# HTTP server: /v1/audio/speech (WAV or streaming 24 kHz PCM)
./target/release/lunatic-local serve ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice --host 127.0.0.1 --port 18081
curl -fsS http://127.0.0.1:18081/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello from lunatic-local.","voice":"ryan","language":"english","response_format":"wav"}' \
  --output welcome-http.wav

# Per-stage breakdown (prep / prefill / Talker+Code Predictor / vocoder)
LUNATIC_TTS_TIMING=1 ./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "Timing." --voice ryan --lang english --quant q8_0 --out timing.wav
```

Use `--quant q8_0` (the CLI default): on the B390 it is ~1.5× faster than `f16` at the same
parity. `--chunk-frames 8` gives the lowest RTF; `1..4` gives the lowest time to first audio.

## Measured (Intel Core Ultra X7 358H / Arc B390, 30 GiB LPDDR5x, ANV Vulkan 1.4)

Framework Laptop 13 Pro, Linux, `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`,
`--lang english`, `--quant q8_0`, warm `.ttsc`:

| Input | `--chunk-frames` | Frames | Audio | **RTF (RTFx)** | TTFA |
|---|---:|---:|---:|---:|---:|
| "Hello there, this is a test of the Intel Arc Vulkan Qwen3 TTS engine." | 4 | 106 | 8.48 s | **0.407 (2.46×)** | ~230 ms |
| same sentence, greedy (`--temp 0`) | 4 | 73 | 5.84 s | **0.403 (2.48×)** | ~216 ms |
| 20-word sentence, merged frame | 8 | 127 | 10.16 s | **0.397 (2.52×)** | ~375 ms |

`--chunk-frames` sweep on the same 20-word sentence (`q8_0`): `1` → 0.50, `2` → 0.45, `4` → 0.43,
`8` → **0.40**, `16` → 0.41; TTFA rises from ~175 ms at `1` to ~640 ms at `16`.

For comparison, the same checkpoint measures RTF ~0.47 on a Radeon 890M (RDNA 3.5) and ~0.064 on
an RTX 3090.

### Per-frame structure

A frame is **one GPU submission** on the fast path: the Code Predictor's 15-step chain, then the
Talker decode. Both samplers run on the GPU (`tts_sampler.comp`): OP 21 for the Code Predictor and
OP 31 for the Talker's 3,072-word C0 vocabulary, including the `[vocab-1024, vocab)` suppression
window (EOS kept) and the signed repetition penalty. The Talker decode record ends in OP 32, which
advances the Talker's position on the device, so the host writes no state between frames and reads
only the 16 frame codes per submission. The host still samples the first C0 after prefill from the
prefill logits. Requests with `top_k == 0`, a non-greedy `top_k > 64`, or a Code Predictor
vocabulary above 2,048 fall back to per-step host sampling unchanged.

### Parity and tests (on the B390)

- Real-checkpoint greedy WAV vs the CPU FP32 oracle: max sample diff **`1e-6`**.
- Synthetic-checkpoint F16/Q8 end-to-end PCM vs the CPU oracle: frame-for-frame identical codes
  (cosine `0.999999`).
- OP 31 vs `apply_talker_masks` + `sample_logits`: greedy exact; seeded `top_k`/`top_p` draws stay
  inside the host's top-k set (the host draws in f64, the kernel in f32, so over 3,072 candidates
  the uniform can land on a neighbouring weight).
- OP 30 fused attention vs the split kernels; OP 32 `FrameState` advance.

```bash
cargo test --locked -p model --lib qwen3_tts_vk::tests
LUNATIC_REQUIRE_GPU=1 cargo test --locked -p lunatic-tts --test live vulkan_tests
QWEN3_TTS_DIR=~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice LUNATIC_REQUIRE_GPU=1 \
  cargo test --release --locked -p lunatic-tts --test live vulkan_tests::vulkan_real_checkpoint_greedy_matches_cpu_oracle -- --ignored --nocapture
```

The GPU tests skip cleanly on hosts without a 32-lane Vulkan device.

### What was tried and not worth it

- **XMX cooperative-matrix GEMV** for the Talker / Code Predictor linear layers: the existing
  `qwen4_mm` 8×16×16 kernel ran 5–13× **slower** than the scalar GEMV at `M = 1` on the real shapes
  (0.13–0.37 ms vs 0.013–0.040 ms per matrix). A single-token decode has one row of activations
  against ~1.1 GB of weights per frame, so it is bandwidth-bound (~70 GB/s in engine) and tensor
  cores cannot help.
- **Removing the per-token logits readback** alone (the OP 31 sampler) did not change RTF; the
  12 KB read cost essentially nothing. It was kept as the base for the merged frame, which did
  (two submissions per frame → one: RTF `0.418 → 0.401`, TTFA ~`0.42 → 0.36` s).

The remaining floor is weight traffic: ~1.1 GB per frame at `q8_0`. Lower-bit Talker / Code
Predictor weights would cut it roughly in half but are a quality decision, not an optimisation.

### Known gap on this hardware

`cargo test -p model --test dory2_gpu` has 7 failures on Arc B390 on current `main`: the Dory 2.0
Vulkan engine (`dory2.comp`) assumes RDNA Wave32 and is not qualified on Intel. It is unrelated to
TTS and is not run by CI (no GPU on the Linux runner).
