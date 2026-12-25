# NVIDIA Nemotron-3-Diarization on NVIDIA Ampere CUDA (RTX 3090 / RTX A6000)

Native zero-`cuBLAS` CUDA (`sm_86`) speaker diarisation ("who spoke when") for **`nvidia/Nemotron-3-Diarization`** (31-layer bidirectional Transformer encoder `d=512`, 8 heads, RoPE, Tensor-Core HMMA sub-pixel upsampling head, up to 8 speakers, licence OpenMDW-1.1). It runs offline over whole recordings of any length using 340-frame chunks with 40 frames of look-ahead, a 264-frame streaming speaker cache, and per-shape CUDA Graph capture.

This is the same `Nemotron3DiarCuda` engine that runs on Blackwell (`sm_120a`, [Blackwell recipe](nemotron-3-diarization-blackwell.md)) and DGX Spark (`sm_121a`, [DGX Spark recipe](nemotron-3-diarization-dgx-spark.md)): every kernel is standard `sm_80+` HMMA, compiled into the dual-arch (`sm_120a + sm_86`) cubins. `--device <N>` / `LUNATIC_CUDA_DEVICE` selects a GPU on multi-GPU hosts, and multi-card hosts work with identical per-card results.

The model labels speakers and does not transcribe. Pair it with Cohere Transcribe 2.0 or Nemotron 3.5 ASR (`--diarizer`) to get speaker-labelled words and turns.

---

## Download

```bash
hf download nvidia/Nemotron-3-Diarization config.json processor_config.json model.safetensors \
  --local-dir ~/Models/asr/nemotron-3-diarization
```

The checkpoint (`config.json`, `model.safetensors`, `processor_config.json`; ~397 MB of f32 tensors) is read directly. Matrix weights (`embedder.projection`, `qkv`, `o_proj`, `fc1`, `fc2`, `proj`, `upsampler.conv`, `classifier.dense`) are converted to f16 at load (`189.6 MiB` weights, `203.8 MiB` resident VRAM including step scratch, plus `1 KiB` of f16 embeddings per 80 ms frame — ~45 MiB per hour of audio). LayerNorms, biases, `silence_embeds`, and `classifier.out_proj` stay f32. There is no quantised option.

## Build

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_diar
```

## Commands

**1. Diarise a file** (`--device <N>` or `LUNATIC_CUDA_DEVICE` selects a GPU on multi-GPU hosts):

```bash
./target/release/lunatic-local diarize ~/Models/asr/nemotron-3-diarization meeting.wav --format rttm
./target/release/lunatic-local diarize ~/Models/asr/nemotron-3-diarization meeting.wav \
  --device 0 --format json --threshold 0.5 --min-speaker-s 5 --probs-out probs.npy
```

**2. Transcribe with speakers:**

```bash
./target/release/lunatic-local transcribe ~/Models/asr/cohere-transcribe-2.0-nano \
  --diarizer ~/Models/asr/nemotron-3-diarization --device 0 --response-format diarized_json meeting.wav
```

**3. Serve with speakers:**

```bash
./target/release/lunatic-local serve ~/Models/asr/cohere-transcribe-2.0-nano \
  --diarizer ~/Models/asr/nemotron-3-diarization --device 0 --port 18080

curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=diarized_json
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=verbose_json -F diarize=true
```

**4. Benchmark and profile:**

```bash
./target/release/perf_diar --model ~/Models/asr/nemotron-3-diarization --wav meeting.wav \
  --device 0 --runs 5 --warmup 2 --profile --json
```

---

## Measured Speed, Memory, Parity, and Tests

All figures below were **measured** on Ubuntu 24.04 (Linux 6.8, `--release --locked --no-default-features --features cuda`, dual-arch `sm_120a + sm_86`), CUDA 13.5, driver `620.70.06`, on a **`1× NVIDIA GeForce RTX 3090`** (`24 GiB` GDDR6X, `sm_86`, 82 SMs, 350 W) with an 8-core `AMD EPYC 7262` host CPU. Audio was the model card's multi-speaker demo clip (`nemotron3_tts_8_open_voices.mp4`, 97.6 s, 7 detected speakers, 4 steps), and the same clip tiled to 99.67 min (`5,980.0 s`, 220 steps) as a throughput stress test. Parity was measured against the Transformers CPU f32 reference (`tools/diar_reference/run_reference.py --device cpu --dtype f32`).

**Speed & memory** (`perf_diar`):

| Recording | `mel` | `embed` | `steps` | `cache` | **total (`RTFx`)** | VRAM / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 97.6 s (4 steps, 7 speakers) — `--runs 5 --warmup 2` | 0.8 ms | 0.1 ms | 18.8 ms | 0.4 ms | **20.4 ms (`4,790×`)** | 0.200 GiB / 688 MB |
| 99.67 min (`5,980.0 s`, 220 steps, 8 speakers) — `--runs 3 --warmup 1` | 47.7 ms | 4.2 ms | 1,088.0 ms | 26.3 ms | **1.193 s (`5,013×`)** | 0.272 GiB / 991 MB |

- GPU step compute on the 99.67-minute file is **1.088 s** (`5,496× RT`, `4.95 ms/step` across 220 steps) and sets end-to-end wall time; **log-mel now runs on the GPU** (`diar_mel_f16`: 47.7 ms) with the embedding projection (`4.2 ms`), freeing the host CPU. Peak RSS is under 1 GB, and resident VRAM is 0.20–0.27 GiB.
- **GPU log-mel (`diar_mel_f16`):** one warp per mel frame (8 frames per 256-thread block) runs the same packed 256-point complex rFFT (compile-time-unrolled stages), real-spectrum unpack, Slaney mel filterbank and log in FP32 with the same precomputed rFFT tables (twiddles, bit reversal, `W_512^k` unpack), Hann window and filterbank as `MelFrontend` (tables uploaded once at load), writing f16 log-mel directly into the embedding GEMM input; frames past `pcm_len / 160` are zero-padded as before. Output matches `MelFrontend::extract_raw_frames` to within **≤2 f16 ULP** (max abs diff `0.0156`; ~100 of 348k entries per 2,720-frame chunk differ — the x86 AVX2 CPU path contracts with FMA while the kernel mirrors the scalar rounding with explicit `__f*_rn` ops). It replaces the multi-threaded CPU frontend (`1,977 → 47.7 ms` on the 99.67-minute file) and removes the mel-prefetch thread; short clips drop from 30.8 ms to **20.4 ms** total.
- `profile_step(684)` (`--profile`): **5.416 ms** whole step — `fc1` 1.243 ms (23.0 %), `fc2` 1.177 ms (21.7 %), `qkv` 0.910 ms (16.8 %), attention 0.874 ms (16.1 %), `o_proj` 0.355 ms (6.6 %), LayerNorm 0.264 ms (4.9 %), RoPE split 0.241 ms (4.4 %), GELU 0.159 ms (2.9 %).
- **Parity vs. Transformers CPU f32 (bound `<= 0.02` teacher-forced; `>= 0.98` free-running frame agreement):** teacher-forced worst `|dp|` **0.0013** (10 s clip), **0.0033** (60 s 2-speaker clip), **0.0029** (97.6 s, 4 steps), **0.0018** (27.2 s + 1 sample odd clip); `perf_diar --parity` reports **frame agreement 1.00000 (PASS)** with the identity slot map.
  - Free-running frame agreement: **1.00000** on both the 60 s 2-speaker clip and the 97.6 s 7-speaker clip.
- **Test suites passing on RTX 3090 (`LUNATIC_REQUIRE_GPU=1`):** `nemotron3_diar_cuda` (`9/9`, including `diar_gather_ln_f32`, `diar_head_out_f32`, masked `asr_whisp_enc_attn_d64`, `gpu_mel_matches_cpu_frontend`, teacher-forced and free-running parity), `asr_cuda_parity` (`7/7`), `diar_live` (`2/2`), `diar_cli` (`2/2`), and `diar_server` (`1/1` with Cohere Transcribe 2.0).
- The engine was previously qualified on Blackwell RTX PRO 6000 / RTX 5090 / RTX 5060 Ti (including AMI 6-meeting DER **8.45 %** vs. Transformers CPU f32 **8.46 %**); see [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md) and the [Blackwell recipe](nemotron-3-diarization-blackwell.md). Reference clips built from the model-card demo stand in for AMI here, so no DER claim is made for this run.


## Verified on RTX 4090 (`sm_89`)

`perf_diar` on the same 97.6 s 7-speaker clip (`4` steps) measures **11.89 ms** (`8,211×` RTFx; mel `1.28 ms`, embed `0.05 ms`, steps `9.96 ms`, cache `0.36 ms`) and the 99.67-minute tiled stress clip (`5,980 s`, 220 steps, 8 speakers, 1,941 segments) **711.97 ms** (`8,399×` RTFx; steps `583.2 ms`). `profile_step(684)` is `2.814 ms` (`fc2 0.62`, `attn 0.60`, `fc1 0.50`, `qkv 0.49`, `o 0.20`, `ln 0.15`, `gelu 0.09`, `rope 0.07 ms`); `0.20–0.28 GiB` VRAM, `0.61–0.78 GB` peak RSS. `nemotron3_diar_cuda` passes 9/9 on `sm_89` (the `NEMOTRON_DIAR_REF`-gated parity tests need the Transformers reference clips and were not re-run). The `diar_qkv_rope` vs `nt_pee_qkv_norm_rope` test now allows the 1 f16 ULP that `ptxas` FMA contraction produces between the two kernels. Proxy `diar_device` now marks `(8, 9)` eligible. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
