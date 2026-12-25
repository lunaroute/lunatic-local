# NVIDIA Nemotron-3-Diarization on NVIDIA DGX Spark (GB10, `sm_121a` CUDA)

Native zero-`cuBLAS` CUDA (`sm_121a`) speaker diarisation ("who spoke when") for
**`nvidia/Nemotron-3-Diarization`** (31-layer bidirectional Transformer encoder `d=512`, 8 heads, RoPE,
Tensor-Core HMMA sub-pixel upsampling head, up to 8 speakers, licence OpenMDW-1.1). It runs offline over
whole recordings of any length using 340-frame chunks with 40 frames of look-ahead, a 264-frame streaming
speaker cache, and per-shape CUDA Graph capture.

This is the same `Nemotron3DiarCuda` engine that runs on Blackwell (`sm_120a`, [Blackwell recipe](nemotron-3-diarization-blackwell.md))
and Ampere (`sm_86`, [RTX 3090 recipe](nemotron-3-diarization-rtx3090.md)): every kernel is standard `sm_80+`
HMMA, compiled into the `sm_121a` cubins that the DGX Spark ARM64 build produces by default. `--device <N>` /
`LUNATIC_CUDA_DEVICE` selects a GPU ordinal.

The model labels speakers and does not transcribe. Pair it with Cohere Transcribe 2.0 or Nemotron 3.5 ASR
(`--diarizer`) to get speaker-labelled words and turns.

---

## Download

```bash
hf download nvidia/Nemotron-3-Diarization config.json processor_config.json model.safetensors \
  --local-dir ~/models/asr/nemotron-3-diarization
```

The checkpoint (`config.json`, `model.safetensors`, `processor_config.json`; ~397 MB of f32 tensors) is read
directly. Matrix weights (`embedder.projection`, `qkv`, `o_proj`, `fc1`, `fc2`, `proj`, `upsampler.conv`,
`classifier.dense`) are converted to f16 at load (`189.6 MiB` weights, `206.9 MiB` resident VRAM including step
scratch, plus `1 KiB` of f16 embeddings per 80 ms frame — ~45 MiB per hour of audio). LayerNorms, biases,
`silence_embeds`, and `classifier.out_proj` stay f32. There is no quantised option.

## Build

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_diar
```

On `aarch64-unknown-linux-gnu` the build targets `sm_121a` by default (`CUDA_SM` / `CUDA_ARCHS` override it).

## Commands

**1. Diarise a file:**

```bash
./target/release/lunatic-local diarize ~/models/asr/nemotron-3-diarization meeting.wav --format rttm
./target/release/lunatic-local diarize ~/models/asr/nemotron-3-diarization meeting.wav \
  --format json --threshold 0.5 --min-speaker-s 5 --probs-out probs.npy
```

**2. Transcribe with speakers:**

```bash
./target/release/lunatic-local transcribe ~/models/asr/cohere-transcribe-2.0-nano \
  --diarizer ~/models/asr/nemotron-3-diarization --response-format diarized_json meeting.wav
```

**3. Serve with speakers:**

```bash
./target/release/lunatic-local serve ~/models/asr/cohere-transcribe-2.0-nano \
  --diarizer ~/models/asr/nemotron-3-diarization --port 18080

curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=diarized_json
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=verbose_json -F diarize=true
```

**4. Benchmark and profile:**

```bash
./target/release/perf_diar --model ~/models/asr/nemotron-3-diarization --wav meeting.wav \
  --runs 5 --warmup 2 --profile --json
```

---

## Measured Speed, Memory, Parity, and Tests

All figures below were **measured** on an **NVIDIA DGX Spark** (`1× GB10`, `sm_121a`, 48 SMs, 121.7 GiB unified
LPDDR5x, Ubuntu 24.04 ARM64, CUDA 13.0, driver `580.196.07`) built `--release --locked --no-default-features
--features cuda` (`CUDA_SM=sm_121a`). Audio was a 16 kHz mono WAV decoded from the model card's multi-speaker
demo clip (`nemotron3_tts_8_open_voices.mp4`, 100.63 s, 8 detected speakers, 4 steps), and the same clip tiled
to 100.63 min (`6,038.04 s`, 222 steps) as a throughput stress test. Parity was measured against the
Transformers CPU f32 reference (`tools/diar_reference/run_reference.py --device cpu --dtype f32`).

**Speed & memory** (`perf_diar`):

| Recording | `mel` | `embed` | `steps` | `cache` | **total (`RTFx`)** | UMA / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| 100.63 s (4 steps, 8 speakers) — `--runs 7 --warmup 3` | 0.38 ms | 0.07 ms | 15.05 ms | 0.19 ms | **15.9 ms (`6,339×`)** | 0.20 GiB / 650 MB |
| 100.63 min (`6,038.04 s`, 222 steps, 8 speakers) — `--runs 3 --warmup 1` | 23.6 ms | 4.2 ms | 962 ms | 12.3 ms | **1.01 s (`5,970×`)** | 0.27 GiB / 833 MB |
| 12.0 s (2 speakers, parity clip) — `--runs 7 --warmup 3` | — | — | — | — | **2.08 ms (`5,777×`)** | — |

- Load is `0.66–0.68 s` (`Nemotron3DiarCuda loaded (NVIDIA GB10 Sm121a): 31L (d=512) f16, 189.6 MiB weights,
  206.9 MiB VRAM in ~300 ms`); GPU step compute on the 100.63-minute file is **0.96 s** (`6,300× RT`,
  `4.32 ms/step` across 222 steps) and sets end-to-end wall time.
- `profile_step(684)` (`--profile`): **4.26 ms** whole step — `fc1` 0.962 ms (22.6 %), `fc2` 0.827 ms
  (19.4 %), `qkv` 0.734 ms (17.2 %), attention 0.641 ms (15.0 %), `o_proj` 0.266 ms (6.2 %), LayerNorm
  0.230 ms (5.4 %), GELU 0.156 ms (3.7 %), `diar_qkv_rope` 0.111 ms (2.6 %).
- **GB10 tuning (`sm_121a`):** the encoder GEMM was staging-bound, not compute-bound (raw `mma.sync` peak
  here is ~118 TFLOP/s; `cp.async.cg` bypasses L1 and caps staging at ~25 GB/s/SM). Changes, all
  bit-identical in output:
  - `asr_cp_async16_ca` (L1-cached `cp.async.ca`) for F16 encoder GEMM X/W tiles and the d64 attention
    K/V tiles: qkv `0.964 -> 0.736 ms`, `o_proj` `0.334 -> 0.268 ms`, `fc1` `1.274 -> 0.961 ms`,
    `fc2` `1.143 -> 0.827 ms` (the original 64×64×64 kernel with `x = m_rows` grid order stays the best
    tile; 64×128 and TMA-staged 2D variants, 128×64 tiles and BN=32 all measured slower).
  - `diar_qkv_rope`: one warp per `(t, head)` (4 warps per 128-thread block) splitting the QKV GEMM output
    and applying RoPE from the precomputed table, replacing `nt_pee_qkv_norm_rope` (which evaluated
    `powf` + `__sincosf` per element per layer): `rope_split` `0.354 -> 0.113 ms` (`-68 %`), bit-identical
    (`diar_qkv_rope_matches_nt_pee_qkv_norm_rope`).
  - The `[t][32]` `(cos, sin)` table is built once at load by `diar_rope_table` on the GPU with the same
    f32 `powf`/`__sincosf` ops, so RoPE stays bit-identical across backends.
  - `asr_whisp_enc_layernorm_f16` now packs two rows per 256-thread block (warps 0-3 row A, 4-7 row B;
    `a.a2` = rows, grid `ceil(rows / 2)`), keeping each row's original 4-warp reduction order: LayerNorm
    `0.250 -> 0.230 ms`, bit-identical.
  - Tried and reverted: 2-warp / 32-query attention CTAs (`194` regs, no spills, but only 88 CTAs over
    48 SMs leaves 2-4 warps/SM: attention `0.642 -> 0.971 ms`).
  Step time went `5.427 -> 4.26 ms` (`-22 %`), the 100.63 s clip `19.65 -> 15.9 ms` (`-19 %`) and the
  100.63 min file `1.277 -> 1.01 s` (`-21 %`), with the same 1991 segments on the long file.
- **Parity vs. Transformers CPU f32 (bound `<= 0.02` teacher-forced; `>= 0.98` free-running frame agreement):**
  `perf_diar --parity <ref_clip_dir>` reports **max |dp| 0.00264 (PASS)** on the 12.0 s clip and **frame
  agreement 0.99979 (PASS)** with the identity slot map (`[0, 1, 2, 3, 4, 5, 6, 7]`) on the 100.63 s
  8-speaker clip (8 speakers, 31 segments).
- **Test suites passing on GB10 (`LUNATIC_REQUIRE_GPU=1`, `-- --test-threads=1`):** `nemotron3_diar_cuda`
  (`9/9`: `diar_gather_ln_f32`, `diar_head_out_f32`, masked `asr_whisp_enc_attn_d64`,
  `gpu_mel_matches_cpu_frontend`, graph reset and error paths, plus the reference-dump teacher-forced and
  free-running tests with locally built f32 references: worst `|dp|` 0.0008–0.0037, frame agreement
  1.00000 on the 28.7 s and 60 s clips), `asr_cuda_parity` (`8/8`, incl.
  `diar_qkv_rope_matches_nt_pee_qkv_norm_rope`), `diar_live` (`2/2`) and `diar_cli` (`2/2`).
- `catalog --hardware nvidia-dgx-spark` / `nvidia-n1x` and `probe` list `nemotron-3-diarization` (`f16`, runnable), and
  proxy auto-attachment treats `sm_121a` as a validated diariser device (see the `registry::diar_device` tests).
  The engine and its kernels are shared with the [Blackwell](nemotron-3-diarization-blackwell.md) and
  [Ampere](nemotron-3-diarization-rtx3090.md) recipes, where AMI 6-meeting DER (`8.45 %`) and per-step
  teacher-forced parity are recorded; see [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md).
