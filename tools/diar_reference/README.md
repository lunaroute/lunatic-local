# Nemotron-3-Diarization reference tools

Python tools that run `nvidia/Nemotron-3-Diarization` through Hugging Face Transformers, to produce the
reference output the Metal port is checked against, and to score diarisation. Nothing here runs at inference
time.

## Setup

Python 3.13, transformers 5.27.1 (the first release with `nemotron3_diarization`), torch with MPS:

```bash
python3.13 -m venv .venv
.venv/bin/pip install torch transformers==5.27.1 numpy scipy safetensors soundfile pyannote.metrics
export NEMOTRON_DIAR_DIR=/path/to/nemotron-3-diarization   # config.json, model.safetensors, processor_config.json
```

Audio must be 16 kHz WAV (`ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`).

## Tools

| Script | Does |
|---|---|
| `run_reference.py` | Offline diarisation of one WAV: 10 ms speaker probabilities (`--out`), per-step dump of the speaker cache and step logits (`--dump-steps`), teacher-forced replay of a dump (`--teacher-force`), simulated q8_0 weights (`--q8-weights`), max activation per layer (`--activation-stats`), wall time and peak RSS. |
| `segments.py` | Probabilities to segments (the processor's `extract_speaker_dict`, threshold 0.5), as RTTM or JSON. |
| `score.py` | `der`: DER with pyannote.metrics, collar 0, overlap scored. `agree`: frame agreement of two probability files after the best speaker mapping. `steps`: per-step max \|Δprob\| of two step dumps. |
| `compare_words.py` | Speaker agreement of local word timestamps (lunatic-local `verbose_json`) with an AssemblyAI-style `**Speaker X:**` transcript, aligned by text, overall and per 10-minute window. |

Each script has `--help`.

## Parity workflow

```bash
# reference, f32 on CPU, with the per-step record
./run_reference.py clip.wav --dump-steps clip.steps.npz --out clip.f32.npz --verify
# a lower-precision run fed the reference's speaker cache and FIFO at every step
./run_reference.py clip.wav --device mps --dtype f16 --teacher-force clip.steps.npz --dump-steps clip.f16tf.npz
./score.py steps clip.steps.npz clip.f16tf.npz
# free-running comparison and accuracy
./run_reference.py clip.wav --device mps --dtype f16 --out clip.f16.npz
./score.py agree clip.f32.npz clip.f16.npz
./score.py der --pair clip.rttm clip.f32.npz
```

`--verify` checks that recording the steps changed nothing (a second, unrecorded forward gives identical
logits) and that the recorded cache rows match the cache exactly at every step.

A step dump holds, for step `i`, `step{i:05d}_cache_src` and `_fifo_src` (the source encoder frame of each
speaker-cache and FIFO row the step attends to; -1 is `silence_embeds`), `_chunk_start`, `_num_chunk_frames`,
`_compressed`, `_kept` (indices into the compression candidates), `_cache_src_after`, `_logits10` (the step's
10 ms logits, cache and look-ahead frames included) and `_probs80` (the pooled probabilities compression
scores). The step input is `[cache rows, FIFO rows, embeds[chunk_start : chunk_start + 340 + 40]]`.
