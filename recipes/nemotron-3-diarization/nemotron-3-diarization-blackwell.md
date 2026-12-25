# NVIDIA Nemotron-3-Diarization on NVIDIA Blackwell CUDA (RTX PRO 6000 / RTX 5090 / RTX 5060 Ti)

Native zero-`cuBLAS` CUDA (`sm_120a`) speaker diarisation ("who spoke when") for **`nvidia/Nemotron-3-Diarization`** (31-layer bidirectional Transformer encoder `d=512`, 8 heads, RoPE, Tensor-Core HMMA sub-pixel upsampling head, up to 8 speakers, licence OpenMDW-1.1). It runs offline over whole recordings of any length using 340-frame chunks with 40 frames of look-ahead, a 264-frame streaming speaker cache, and per-shape CUDA Graph capture.

The model labels speakers and does not transcribe. Pair it with Cohere Transcribe 2.0 or Nemotron 3.5 ASR (`--diarizer`) to get speaker-labelled words and turns.

**Ampere (`sm_86`, RTX 3090 / RTX A6000):** the same CUDA engine runs on Ampere; see the [RTX 3090 recipe](nemotron-3-diarization-rtx3090.md).

**DGX Spark (`sm_121a`, GB10 / N1X):** the same CUDA engine runs on the DGX Spark; see the [DGX Spark recipe](nemotron-3-diarization-dgx-spark.md).

---

## Download

```bash
hf download nvidia/Nemotron-3-Diarization \
  --local-dir ~/Models/asr/nemotron-3-diarization
```

The checkpoint (`config.json`, `model.safetensors`, `processor_config.json`; ~379 MiB of f32 tensors) is read directly. Matrix weights (`embedder.projection`, `qkv`, `o_proj`, `fc1`, `fc2`, `proj`, `upsampler.conv`, `classifier.dense`) are converted to f16 at load (`189.6 MiB` weights, `203.8 MiB` resident VRAM including step scratch, plus `1 KiB` of f16 embeddings per 80 ms frame — ~45 MiB per hour of audio). LayerNorms, biases, `silence_embeds`, and `classifier.out_proj` stay f32. There is no quantised option.

## Build

```bash
cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_diar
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
  --runs 5 --warmup 1 --profile
```

---

## Measured Speed, Memory, Parity, and Accuracy

All figures below were **measured** on Ubuntu 24.04 (`--release --no-default-features --features cuda`, `CUDA_SM=sm_120a`, commit `d5fe6de`) across three Blackwell desktop GPUs (`perf_diar --runs 5 --warmup 1 --profile`), alongside PyTorch `2.16.0` + Transformers `5.27.1` CUDA f16 (`tools/diar_reference/run_reference.py --device cuda --dtype f16`, median of 3 runs) on the exact same machine and 99.67-minute (`5980.0 s`, 220 steps, 8 speakers) concatenated AMI recording (`EN2002b + ES2004b + ES2004c + IS1009a`):

| GPU (Host CPU) | `profile_step(684)` | 99.7 min GPU `steps` | 99.7 min CPU `mel` | **99.7 min total (`RTFx`)** | PyTorch CUDA f16 total (`RTFx`) | Speedup vs PyTorch | VRAM / Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RTX PRO 6000 WS** (96 GB, 188 SMs, 600 W · EPYC 7T83) | **2.124 ms** | **509.8 ms** (`11,730× RT`) | 1,346.0 ms | **1.488 s (`4,020×`)** | 9.24 s (`647×`) | **6.2×** | 0.270 GiB / 807 MB |
| **RTX 5090** (32 GB, 170 SMs, 500 W · Ryzen 7 7800X3D) | **2.537 ms** | **572.0 ms** (`10,455× RT`) | 802.6 ms | **0.860 s (`6,950×`)** | 5.44 s (`1,100×`) | **6.3×** | 0.270 GiB / 807 MB |
| **RTX 5060 Ti** (16 GB, 36 SMs, 150 W · Intel i5-14400F) | **6.183 ms** | **1,378.5 ms** (`4,338× RT`) | 998.9 ms | **1.456 s (`4,109×`)** | 8.91 s (`672×`) | **6.1×** | 0.270 GiB / 892 MB |

- On RTX 5090 and RTX PRO 6000 WS, the 31-layer GPU steps run at **10,455×–11,730× real time** (`2.12–2.54 ms/step`), so end-to-end wall time is bound by the overlapped host CPU log-mel extraction (faster single-core CPUs such as Ryzen 7 7800X3D reach **6,950× RT** end-to-end vs. **4,020× RT** on a lower-clock server EPYC).
- Peak RSS on the 99.7-minute recording is **807–892 MB** (under 1 GB) vs. **5,719–5,850 MB** for PyTorch CUDA f16.
- Single meeting (`EN2002b.wav`, 29.78 min, 66 steps, 4 speakers, 1,211 segments): **255.9 ms (`6,982× RT`)** on RTX 5090, **442.1 ms (`4,042× RT`)** on RTX 5060 Ti, **443.0 ms (`4,034× RT`, `150.8 ms` GPU steps)** on RTX PRO 6000 WS.

### Parity & Accuracy (Identical Across All 3 Blackwell GPUs)

- **AMI Mix-Headset (6 test meetings: `EN2002b`, `ES2004b`, `ES2004c`, `IS1009a`, `TS3003a`, `TS3003b`, forced-alignment RTTMs, 0 s collar, overlap scored, 7,763.5 s of speech):**
  - Pooled DER: **8.45 %** (miss 3.99 %, FA 3.45 %, confusion 1.02 %) — matching PyTorch CUDA f16 (**8.47 %**), Transformers CPU f32 (**8.46 %**), and Apple Silicon Metal (**8.44 %**).
  - Per meeting: `EN2002b` 12.49 %, `ES2004b` 6.47 %, `ES2004c` 5.61 %, `IS1009a` 19.13 %, `TS3003a` 8.90 %, `TS3003b` 5.63 %.
- **Teacher-forced per-step parity vs. Transformers CPU f32 (bound `<= 0.02`):** worst `|dp|` **0.0008** (`memo10s`), **0.0042** (`odd27_2s1`, last-frame padding masked), **0.0053** (`lisp2m`), **0.0162** (`en2002b`, 66 steps).
- **Free-running frame agreement vs. CPU f32 (bound `>= 0.98`):** **1.00000** on `lisp2m` (2 min, 2 speakers), **0.99734** on `en2002b` (29.8 min, 4 speakers).
- **Test suites passing on all 3 GPUs:** `asr_cuda_parity` (7/7), `nemotron3_diar_cuda` (`LUNATIC_REQUIRE_GPU=1`, 8/8), `diar_live` (2/2), `diar_cli` (2/2), and `diar_server` (1/1 with Cohere Transcribe 2.0 Nano).
