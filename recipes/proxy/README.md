# Proxy Config Examples

Ready-to-adapt `lunatic-local proxy` configurations. Paths in a config resolve from the YAML file's own directory, so these recipes reference the repo-root `models/` folder as `../../models/...`. Run them from the repo root (or copy the YAML to the repo root and change the prefix to `./models/...`). Check any config before serving with `lunatic-local proxy <file> --check`; see [Section 6 of `AGENTS.md`](../../AGENTS.md#6-proxy-mode-lunatic-local-proxy) and the [README](../../README.md#serve-several-models-from-one-address) for the full schema and lifecycle rules.

## Dedicated decision-only models (`pplx-decider-v4` & `Nemotron-3.5-Decision-8B`)

You can include pure decision-only models alongside chat and audio models in any proxy YAML — either a `pplx-decider-v4` GGUF (with optional sibling/`--mmproj` vision projector), a `pplx-decider-v4` HF safetensors directory (`args: ["--quant", "q8_0"]`), or a `Nemotron-3.5-Decision-8B` GGUF or HF safetensors directory (`BF16` or `NVFP4`):

```yaml
models:
  decider:
    path: ../../models/pplx-decider-flash-v1.3-IQ4_XS.gguf
    ctx: 8192
    args: ["--sidecar", "memory", "--max-pixels", "262144"]
groups:
  decisions:
    models: [decider]
    startup: lazy
```

On high-memory CUDA hosts like NVIDIA DGX Spark (`GB10`, 128 GiB UMA), both HF directories (`pplx-decider-flash-v1.3 --quant q8_0` at ~10 GiB and `nemotron-3.5-decision-8b-nvfp4` at ~14.9 GiB with Blackwell `MXFP8`) fit unpooled and stay co-resident with zero eviction latency (verified live on GB10: `pplx-flash` `40.7 ms` warm / `62.4 ms` 2-request JSON-array batch / `176.2 ms` warm 1280×720 JPEG, `nemotron-decision` `85.6 ms` warm, or put both in an `exclusive_pool` for ~0.46 s drain + 4–5.5 s switch). On a single `24 GiB` NVIDIA RTX 3090 (`sm_86`), `pplx-decider-flash-v1.3` (`Q8_0` GGUF, Ampere `W8A8` at `~5.0 GiB`) and `Nemotron-3.5-Decision-8B` (`Q4_K_M` GGUF, lossless `BF16 HMMA` at `~14.4 GiB`) likewise fit unpooled side by side (`18.5 / 24 GiB` used, zero eviction; verified live: `pplx-flash` `27.8 ms` 3Q warm / `45.9 ms` 2-request JSON-array batch / `68.8 ms` warm 1280×720 JPEG, `nemotron-decision` `93.8 ms` 3Q warm).

The proxy advertises `surfaces: ["decisions", "systemone"]` (and `vision: true` when a projector or HF `vision_config` is present) even before first load, rejects chat/generation calls pre-load with HTTP 400, and routes both `/v1/decisions` and `/v1/systemone` (including JSON-array batches `[req1, req2, ...]`).

Tested on Arc B390 (Intel Xe3 Vulkan, 23.16 GiB heap) with one group per model in a shared
`exclusive_pool` — `pplx-decider-flash-v1.3` IQ4_XS/Q8_0 GGUF, `Nemotron-3.5-Decision-8B` Q4_K_M GGUF
and NVFP4 HF dir (`args: ["--quant", "native"]`), plus a chat model (`hy-mt3`, `ctx 4096`): `--check`
accepts all entries as `decision`/`text`, `/v1/models` lists cold `surfaces`, `vision`, `locate: false`
and `n_ctx_train` (262144 pplx, 131072 Nemotron), switching takes 0.1 s to stop the old child and
1.0–2.9 s to load the next, warm `/v1/systemone` is ~190–205 ms (pplx Flash) / ~660–850 ms (Nemotron),
pplx JSON-array batches and `TypeSafe-Danger-Zone-Images` vision (`"images": ["data:image/jpeg;base64,..."]`)
pass through, and a live request drains before the switch. Set `default_model` when a harness should
resolve an omitted selector and `/props` (otherwise omitted model is `400` for `/v1/systemone` with
several decision models, and `/props` returns only `{"models_autoload":true}`). JSON-array batches on
`/v1/systemone` are pplx-decider-only — Nemotron rejects the array body upstream with
`{"detail":"request body must be a JSON object"}` (HTTP 400). Measurements and notes:
[`docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md`](../../docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md).

## KV cache across model switches

Add `kv_cache_dir: kv-cache` (relative to the YAML file; created on demand) and `kv_cache: true` to the
large models in an `exclusive_pool` (Qwen4 on Metal / Vulkan / CUDA, Qwen3.5 / 3.6 / 3.8 on Vulkan &
Metal MoE, Muse Glimmer 1.5 on Vulkan incl. DFlash-2 KV, Inkling-2-Mini on Vulkan / Metal incl.
`dspark` & batched `--slots > 1`, Dory 2.0 4B on Vulkan / Metal, and Flint v1.1 on Vulkan / Metal) to let a model save its conversation KV cache when the proxy switches
it out and reload it when it switches back, so the next agent turn skips the cold re-prefill.
`kv_cache: false` (the default) keeps a model from writing snapshots; see
[AGENTS.md](../../AGENTS.md#kv-snapshot-across-proxy-model-switches-serve---kv-snapshot-qwen4-qwen353638-glimmer-inkling-dory2--flint).

## `apple-silicon-m4-16gb.yaml`

Tested together on macOS 26.6.2 / Apple M4 (10-core GPU) / 16 GiB UMA / native Metal 4 (`--features metal`):

- `coding` (lazy): `qwen4` — Qwen4-35B-A3B `UD-IQ1_M` (+ `DFlash-2` optional), `ctx 8192`. `info`: 10.36 GiB.
- `glimmer` (lazy): `glimmer` — Muse Glimmer 1.5 30B `IQ2_XS` + Meta `INT4-Q4_K` DFlash-2 assistant, `ctx 4096`. `info`: 11.13 GiB.
- `audio` (eager): `cohere` (Cohere Transcribe 2.0 Nano, `q4_1`), `nemotron` (Nemotron 3.5 ASR Streaming 0.6B, `q4_1`), `tts` (Qwen3-TTS-12Hz 0.6B CustomVoice, `q8_0`) and `hy-mt3` (Hy-MT3-1.8B `Q4_K_M`, `ctx 4096`), all with a Nemotron-3-Diarization copy attached to both ASR servers.

All three groups share `exclusive_pool: large`, so one group is resident at a time; the eager `audio` group loads at proxy start and is replaced when `qwen4` or `glimmer` is requested. `wait_timeout_s` covers the one-time `.qsc` / `.asrc` / `.ttsc` cache builds on first run.

### Checkpoints

Place them under the repo-root `models/` directory:

| ID | Source | Files |
|---|---|---|
| `qwen4` | `unsloth/Qwen4-35B-A3B-GGUF` | `UD-IQ1_M/Qwen4-35B-A3B-UD-IQ1_M-00001-of-00002.gguf`, `…-00002-of-00002.gguf` (shard 2 is auto-discovered PLE) |
| `qwen4` (optional draft) | `gufo-org/Qwen4-35B-A3B-DFlash2-GGUF` | `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`, passed via `--draft` |
| `glimmer` | `AtomicChat/Muse-Glimmer-1.5-30B-GGUF` | `Muse-Glimmer-1.5-30B-IQ2_XS.gguf` |
| `glimmer` assistant | `meta-models/Muse-Glimmer-1.5-30B-GGUF` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (auto-discovered when `--draft` is omitted) |
| `cohere` | `CohereLabs/cohere-transcribe-2.0-nano` | all `*.json`, `chat_template.jinja`, `model.safetensors` |
| `nemotron` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | `config.json`, `generation_config.json`, `model.safetensors`, `processor_config.json`, `tokenizer.json`, `tokenizer_config.json` |
| diarizer | `nvidia/Nemotron-3-Diarization` | `config.json`, `processor_config.json`, `model.safetensors` |
| `tts` | `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` | root `*.json`, `merges.txt`, `vocab.json`, `model.safetensors`, plus `speech_tokenizer/{config.json,configuration.json,model.safetensors,preprocessor_config.json}` |
| `hy-mt3` | `tencent/Hy-MT3-1.8B-GGUF` | `Hy-MT3-1.8B-Q4_K_M.gguf` |

Example download (repeat the pattern for the other files):

```bash
mkdir -p models/cohere-transcribe-2.0-nano models/nemotron-3.5-asr-streaming-0.6b \
  models/nemotron-3-diarization models/qwen3-tts-12hz-0.6b-customvoice/speech_tokenizer \
  models/hy-mt3-1.8b models/qwen4 models/glimmer-1.5-iq2_xs

curl -fL -o models/hy-mt3-1.8b/Hy-MT3-1.8B-Q4_K_M.gguf \
  "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf"
curl -fL -o models/cohere-transcribe-2.0-nano/model.safetensors \
  "https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/model.safetensors"
# …and the remaining files listed above.
```

### Run and verify

```bash
./lunatic-local proxy recipes/proxy/apple-silicon-m4-16gb.yaml --check
./lunatic-local proxy recipes/proxy/apple-silicon-m4-16gb.yaml
```

With the proxy running on `127.0.0.1:8080`:

```bash
# audio group is eager: all four models + both diarizer copies load together
curl -fsS http://127.0.0.1:8080/v1/models

# TTS, then transcribe and diarise with each ASR
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model":"tts","input":"Hello from the proxy example.","voice":"ryan","language":"english","response_format":"wav"}' \
  -o /tmp/hello.wav
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions -F file=@/tmp/hello.wav -F model=cohere
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions -F file=@/tmp/hello.wav -F model=nemotron
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@/tmp/hello.wav -F model=cohere -F response_format=diarized_json

# HY-MT3 translation uses chat completions, not /v1/audio/translations
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"hy-mt3","temperature":0,"max_tokens":128,"messages":[{"role":"user","content":"Translate the following text into French. Note that you should only output the translated result without any additional explanation:\n\nThe mountains of northern Italy are a popular destination for hikers and climbers."}]}'

# switching to the large LLMs evicts the audio group (and vice versa)
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","temperature":0,"max_tokens":16,"messages":[{"role":"user","content":"Say hello."}]}'
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","temperature":0,"max_tokens":16,"messages":[{"role":"user","content":"Say hello."}]}'
```

Observed on the 16 GiB M4: `audio` loaded in 15.5 s after caches existed; Qwen4 answered in 0.4 s warm (13.5 s reload) and Glimmer in 2.6 s; TTS 8.2 s WAV in 4.2 s; ASR ~0.4 s; diarization found both synthetic speakers with `speakers: 2`, and Hy-MT3 returned a French translation in 0.55 s.

## `amd-rdna35-64gb.yaml` (AMD Strix Point 64 GB, Vulkan + AVX-512 VNNI CPU Audio)

Tested end-to-end on Linux / **AMD Ryzen AI 9 HX 370 (Zen 5 AVX-512 VNNI) / Radeon 890M RADV Vulkan / 60.43 GiB UMA** (`--features vulkan`):

- **`audio` (unpooled, eager — always resident):** `tinyasr` (75-language INT4 Zipformer2/Zapformer + `tinylid` auto-LID running on Zen 5 AVX-512 VNNI CPU, ~200 MiB RAM, `0 MiB` VRAM) with attached `nemotron-3-diarization` (~204 MiB VRAM) and calibrated `ecapa-tdnn-voxceleb` `speaker_model` (~269 MiB VRAM) on Radeon 890M Vulkan, alongside standalone `voice-id` (`/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`). Because `audio` is unpooled, speech transcription + diarization + speaker identification runs **concurrently** alongside any 30–35B LLM without ever evicting it.
- **`tts` (unpooled, lazy):** `caramel` — Caramel-2 1.1B 48 kHz flow-matching TTS on Radeon 890M Vulkan (~2.2 GiB VRAM, `1.63×` RT at `steps=7, best_of=1`), loaded on demand without evicting the resident LLM.
- **`exclusive_pool: large` (one GPU LLM resident at a time, `kv_cache_dir: /dev/shm/lunatic-kv`):**
  - `coding` (eager, default): `qwen4` — Qwen4-35B-A3B `UD-IQ4_XS`, `ctx 32768`, `kv_cache: true`, `mmproj-F16.gguf` (`info`: 19.60 GiB).
  - `qwen36` (lazy): `qwen36` — Qwen3.6-35B-A3B `UD-IQ4_XS`, `ctx 32768`, `kv_cache: true`, `--slots 4 --no-draft`, sibling `mmproj-F16.gguf` (`info`: 20.63 GiB).
  - `glimmer` (lazy): `glimmer` — Muse Glimmer 1.5 30B `INT4-Q4_K` + auto-discovered `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K`, `ctx 16384`, `kv_cache: true` (`info`: 15.76 GiB + ~1.9 GiB drafter).
  - `inkling` (lazy): `inkling` — Inkling-2-Mini `UD-IQ4_XS` + `dspark` Q8_0 + `mmproj-F16.gguf`, `ctx 16384`, `kv_cache: true` (`info`: 15.30 GiB).
  - `dory2` (lazy): `dory2` — NVIDIA Dory 2.0 4B (`--quant q4_1`), `ctx 16384`, `kv_cache: true` (`info`: 3.89 GiB).

### Run and verify

```bash
./lunatic-local proxy recipes/proxy/amd-rdna35-64gb.yaml --check
./lunatic-local proxy recipes/proxy/amd-rdna35-64gb.yaml
```

Verified live on Radeon 890M (pre-built `.qsc` sidecars, `/dev/shm/lunatic-kv` tmpfs):
1. **Eager startup (`audio` + `coding`):** ready in **8.52 s** (`tinyasr` + Vulkan diarizer + `qwen4` resident together).
2. **Concurrent LLM + Audio+Diarization:** while `qwen4` processed a 3,231-token prompt (5.87 s), `tinyasr` + Vulkan `nemotron-3-diarization` transcribed and diarized a 22.84 s 2-speaker clip in parallel (**398.3 ms** cold EN pack load, `speakers: 2`, `diar_ms: 35.9 ms`) with zero pool eviction.
3. **Pooled LLM switches:** `qwen36` (9.63 s incl. load, dumping a **138.5 MiB** Qwen4 KV snapshot to `/dev/shm/lunatic-kv/qwen4.kv`) → `glimmer` (8.30 s) → `inkling` (6.29 s) → `dory2` (`num_loops: 2`, 6.36 s).
4. **Always-resident audio after 4 LLM switches:** German `tinyasr` auto-LID completed in **172.4 ms** (still `loaded`).
5. **Switch back to `qwen4` with KV snapshot restore:** reloaded in **10.19 s** and resumed Turn 2 with **`cached_tokens: 3,235 / 3,258`** (`x-lunatic-prefix-reason: prefix-hit`, 99.3% prefix hit across 4 full model switches).
6. **Multi-slot `qwen36` (`--slots 4`, `kv_cache: true`) across `qwen36 → dory2 → qwen36`:** dumped **2 concurrent conversations** (`5,428` tokens, `122.0 MiB`) to `/dev/shm/lunatic-kv/qwen36.kv` in **43.7 ms**, restored in **40.1 ms**, and resumed both in reversed order with **`cached_tokens: 2,743 / 2,765`** & **`2,685 / 2,707`** (`prefix-hit`).
7. **`glimmer` (+ DFlash-2), `inkling` (+ `dspark`) & `dory2` KV snapshot restore across switches:** `glimmer` dumped `2,454` tokens (`103.2 MiB`, `df2=true`) in **35.0 ms**, restored in **33.1 ms** (`cached_tokens: 2,454 / 2,472`, `prefix-hit`); `inkling` dumped `2,831` tokens (`draft=true`) in **206.1 ms**, restored in **506.3 ms** (`cached_tokens: 2,831 / 2,856`, `prefix-hit`); `dory2` dumped `2,673` tokens (`loops=2`, `2` anchors, `183.7 MiB`) in **46.9 ms**, restored in **59.8 ms** across `dory2 → qwen36 → dory2` (`cached_tokens: 2,673 / 2,691`). All five pooled LLMs in `amd-rdna35-64gb.yaml` preserve warm conversations across pool switches.
8. **Unpooled `caramel` TTS + standalone `voice-id` alongside eager `qwen4`:** lazy `caramel` synthesized a 48 kHz WAV (`steps=7, best_of=1`) in **2.75 s** (incl. first load), standalone `voice-id` extracted its 192-d embedding in **19.9 ms** (`speech_ms: 1300`), and `GET /v1/status` confirmed `qwen4`, `tinyasr`, `voice-id`, and `caramel` stayed `loaded` together with zero pool eviction.

## `apple-silicon-m4-16gb-dubbing.yaml` (ASR + Diarization → Hy-MT3 → Caramel-2)

Runs all four models simultaneously in one eager `dub` group (`cohere` `q4_1` with attached `nemotron-3-diarization`, `hy-mt3` `Q4_K_M`, and `caramel` `naklecha/caramel-2` 48 kHz TTS) behind one base URL for speaker-preserving foreign-language-to-English voice dubbing:

```bash
./lunatic-local proxy recipes/proxy/apple-silicon-m4-16gb-dubbing.yaml --check
./lunatic-local proxy recipes/proxy/apple-silicon-m4-16gb-dubbing.yaml
```

Measured end-to-end on Apple M4 (10-core, 16 GiB, macOS 26.6.2) on a 30.13 s 2-speaker 4-turn French dialogue (synthesized with macOS `say` `Amélie` + `Thomas`):

| Stage | Endpoint & Model | Wall time | Output / Notes |
|---|---|---:|---|
| 1. ASR + Diarization (`fr`) | `POST /v1/audio/transcriptions` (`cohere` + `nemotron-3-diarization`, `diarized_json`) | **590 ms** | 51× RT; 2 speakers (`A`, `B`), 4 turns verbatim |
| 2. Translation (`fr → en`) | `POST /v1/chat/completions` (`hy-mt3`, `temperature: 0`) | **1,926 ms** | 4 turns (~440–578 ms/turn) |
| 3. 48 kHz Dubbing (`en`) | `POST /v1/audio/speech` (`caramel`, `steps: 16`, `best_of: 1`, `A → female`, `B → male`) | **20,945 ms** | 27.20 s speech (RTF **0.77 / 1.30× RT**) |
| **Total dubbing (1+2+3)** | Single `lunatic-local proxy` group | **23,461 ms** | Faster than real time end-to-end (29.60 s dubbed WAV) |
| 4. Round-trip verify (`en`) | `POST /v1/audio/transcriptions` (`cohere` + `nemotron-3-diarization`, `diarized_json`) | **404 ms** | 2 speakers (`A`, `B`), all 4 English turns verbatim |

## Adding Voice ID (`speaker_model:` and standalone `voice-id`)

To add pure-CPU SpeechBrain ECAPA-TDNN speaker embeddings and diarised attribution (exported via `tools/voice_id_reference/export_ecapa.py` — see [`recipes/voice-id/README.md`](../voice-id/README.md)):

- Add a standalone `ecapa_tdnn_speaker` entry in `models:` inside its own unpooled `voice` group (`~171 MB` RSS on the CPU engine; native CUDA, Metal or Vulkan GPU when the build has one) to serve `POST /v1/audio/embeddings` and `POST /v1/audio/voiceprints/identify` without contending with GPU `exclusive_pool`s.
- Optionally add `speaker_model: { path: ../../models/ecapa-tdnn-voxceleb, attach_to: [cohere] }` to any group that already configures a `diarizer:` so diarised `/v1/audio/transcriptions` requests can opt into `identify_speakers=true` or `return_speaker_embeddings=true` (validating candidates, `model_key` and calibration before any pool switch).
