# Nemotron-3-Diarization reference tools

Python tools that run `nvidia/Nemotron-3-Diarization` through Hugging Face Transformers, to produce the
reference output the Metal port is checked against, and to score diarisation. Nothing here runs at inference
time.

## Setup

Python 3.13, transformers 5.27.1 (the first release with `nemotron3_diarization`), torch with MPS:

```bash
python3.13 -m venv .venv
.venv/bin/pip install torch transformers==5.27.1 numpy scipy safetensors soundfile pyannote.metrics pyarrow
export NEMOTRON_DIAR_DIR=/path/to/nemotron-3-diarization   # config.json, model.safetensors, processor_config.json
```

Audio must be 16 kHz WAV (`ffmpeg -i in.m4a -ar 16000 -ac 1 out.wav`).

## Tools

| Script | Does |
|---|---|
| `run_reference.py` | Offline diarisation of one WAV: 10 ms speaker probabilities (`--out`), per-step dump of the speaker cache and step logits (`--dump-steps`), teacher-forced replay of a dump (`--teacher-force`), simulated q8_0 weights (`--q8-weights`), max activation per layer (`--activation-stats`), wall time and peak RSS. |
| `segments.py` | Probabilities to segments (the processor's `extract_speaker_dict`, threshold 0.5), as RTTM or JSON. |
| `score.py` | `der`: DER with pyannote.metrics, collar 0, overlap scored. `agree`: frame agreement of two probability files after the best speaker mapping. `steps`: per-step max \|Δprob\| of two step dumps. |
| `ami_extract.py` | The AMI meetings in a `diarizers-community/ami` parquet shard to 16 kHz WAVs, each named by the forced-alignment RTTM it matches best. |
| `export_raw.py` | A `run_reference.py` `.npz` as `index.json` plus little-endian raw `.bin` arrays that Rust tests read; `--check` re-reads them and asserts equality with the `.npz`. |
| `make_refs.sh` | Builds the Rust tests' reference data (see "Reference data for the Rust tests"). |
| `compare_words.py` | Speaker agreement of local word timestamps (lunatic-local `verbose_json`) with an AssemblyAI-style `**Speaker X:**` transcript, aligned by text, overall and per 10-minute window. |

Each script has `--help`. `segments.py` and `score.py` also take a bare `.npy` of probabilities (2-D `[T, 8]`
float32, 10 ms frames, offset 0) where they take a `--out` `.npz`.

## Reference data for the Rust tests

`make_refs.sh [clip ...]` builds one directory per clip under `$NEMOTRON_DIAR_REF` (default
`~/.local/share/lunatic-diar/ref`) from `$NEMOTRON_DIAR_DATA` (default `~/.local/share/lunatic-diar/data`:
`nat-reference-16k.wav`, `yt/WhXPEmdNRpA.wav`, `ami/wav/EN2002b.wav`), using the Python at `$PY` (default
`~/.local/share/lunatic-diar/venv/bin/python`) and the checkpoint at `$NEMOTRON_DIAR_DIR`. It runs the reference on the
CPU in f32 with `--dump-steps --dump-mel --out`, then exports with `export_raw.py --check`.

| Clip | Audio |
|---|---|
| `memo10s` | first 10 s of `nat-reference-16k.wav` |
| `silence5s` | 5 s of zeros |
| `lisp2m` | `WhXPEmdNRpA.wav`, 600 s to 720 s (two speakers) |
| `en2002b` | AMI meeting EN2002b, whole (1786.8 s, 66 steps) |
| `odd27_21s` | `WhXPEmdNRpA.wav` from 600 s, 27.21 s (435360 samples) |
| `odd27_2s1` | `WhXPEmdNRpA.wav` from 600 s, 27.2 s plus one sample (435201 samples) |

Each directory holds `audio.wav` (the exact clip, 16 kHz mono), `index.json` (array name to `{"dtype": "f32"|"i32",
"shape": [...], "file": "<name>.bin"}`), the `.bin` files (little-endian; booleans are `i32`, scalars have shape `[]`),
and `meta.json` (the reference run's settings). The arrays are `probs` (`[T, 8]`), `frame_s`, `offset_s`, `mel`,
`num_steps`, and per step `step{i:05d}_*` as in the step dump below. A float64 scalar (`frame_s`,
`offset_s`) is stored as f32.

Where the inputs under `$NEMOTRON_DIAR_DATA` come from (no script here downloads them; the commands were checked against `--help`, not run):

- `ami/ihm/test-00000-of-00003.parquet`: Hugging Face dataset `diarizers-community/ami`, config `ihm`, test split,
  shard 0: `hf download diarizers-community/ami --repo-type dataset --include 'ihm/test-00000-of-00003.parquet'
  --local-dir ami` (`hf download --help` lists `--repo-type`, `--include` and `--local-dir`; `huggingface-cli` is
  deprecated).
- `ami/rttm/*.rttm`: the `AMI/test/` directory of the GitHub repository `nttcslab-sp/diar-forced-alignment`
  (one `<meeting id>.rttm` per meeting, for example `EN2002b.rttm`); copy its `.rttm` files to `ami/rttm/`.
- `ami/wav/EN2002b.wav`: `ami_extract.py ami/ihm/test-00000-of-00003.parquet ami/rttm ami/wav`.
- `yt/WhXPEmdNRpA.wav`: YouTube video `WhXPEmdNRpA`: `yt-dlp -x --audio-format wav --postprocessor-args
  "ExtractAudio:-ar 16000 -ac 1" -o 'yt/%(id)s.%(ext)s' https://www.youtube.com/watch?v=WhXPEmdNRpA` (flags per
  `yt-dlp --help`); check the result with `ffprobe` and convert with `ffmpeg -i in.wav -ar 16000 -ac 1 out.wav` if it
  is not 16 kHz mono.
- `nat-reference-16k.wav`: a private 31 s single-speaker voice memo, so you cannot download it. Any single-speaker
  16 kHz mono recording of at least 10 s can stand in: save it as `$NEMOTRON_DIAR_DATA/nat-reference-16k.wav`
  (`make_refs.sh` reads that path, and only its first 10 s). The Rust tests compare against whatever reference the
  builder produced, so the stand-in only changes what `memo10s` contains.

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
./score.py agree clip.f32.npz clip.f32.npz    # self-check: agreement 100%, max |dprob| 0.0000
./score.py der --pair clip.rttm clip.f32.npz
```

`--verify` checks that recording the steps changed nothing (a second, unrecorded forward gives identical
logits) and that the recorded cache rows match the cache exactly at every step.

A step dump holds, for step `i`, `step{i:05d}_cache_src` and `_fifo_src` (the source encoder frame of each
speaker-cache and FIFO row the step attends to; -1 is `silence_embeds`), `_chunk_start`, `_num_chunk_frames`,
`_compressed`, `_kept` (indices into the compression candidates), `_cache_src_after`, `_logits10` (the step's
10 ms logits, cache and look-ahead frames included) and `_probs80` (the pooled probabilities compression
scores). The step input is `[cache rows, FIFO rows, embeds[chunk_start : chunk_start + 340 + 40]]`.
