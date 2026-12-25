# Nemotron 3.5 Transcribe PEE reference

`run_pee_reference.py` is an optional CPU PyTorch reference for the Nemotron 3.5 Transcribe
Parallel Expert Encoder (PEE): the NeMo mel frontend, the 32-layer ASR transformer, the
31-layer diarizer transformer, the sub-pixel speaker head, speaker fusion, and the modality
projector (`1280 -> 2688`). It reads the official `Encoder-F16.gguf` file and emulates the
F16 storage points of the CUDA and Vulkan engines, so its output can be compared with
`lunatic-local` PEE embeddings.

It is not needed at inference time and does not run the 30B language model.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python torch numpy soundfile gguf
```

## Usage

```bash
# Compute PEE embeddings for a 16 kHz mono WAV and write f32 [t_enc, 2688] rows
.venv/bin/python run_pee_reference.py \
  --model-dir /path/to/nemotron-3.5-transcribe-30b-a4b \
  --wav clip.wav \
  --out clip.pee.f32

# Compare against an engine dump (same number of encoder frames)
.venv/bin/python run_pee_reference.py \
  --encoder /path/to/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  --wav clip.wav --compare clip.pee.f32
```

On `fr_fr-1765__row_000184.wav` (9.96 s, 125 encoder frames) this reference matched the
Radeon 890M (AMD RDNA 3.5 Vulkan) engine at cosine `0.9999994` (minimum per-frame cosine
`0.999995`, max abs diff `0.0044`, mean abs diff `2.8e-4`). See
[`recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md`](../../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md).
