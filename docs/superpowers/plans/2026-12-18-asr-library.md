# ASR library integration implementation plan

**Spec:** ../specs/2026-12-18-intel-xmx-asr.md, extended by the approved library review. Execute inline, test first. Keep kernels in model/kernels/vk, dispatch in lunatic-asr, transports in cli. Preserve feature flags, explicit CLI Q4_1 vs library defaults, GPU-only inference and cache formats.

- [x] Replace CLI model and backend dispatch with AsrEngine; keep benchmark family checks.
- [x] Use VkDeviceProbe.supports_asr in library discovery. Check no-default and Vulkan builds.
- [x] Add opt-in real-model tests: all five Q4_1 and default, reference words, timestamp sanity, release/reload.
- [x] Test incremental pushes, silence after speech, overlap, bounded PCM, finalize and sustained throughput.
- [x] Check HTTP advertising and task overrides, reject unsupported translation, verify Spanish to English on Whisper.
- [x] Record sequential load and warm results, rerun locked release suite and review diff.

## B390 verification after merging 509f879

Ruling: reject translation on the four-decoder-layer Large v3 Turbo. The [Spanish Piper sample](https://github.com/rhasspy/piper-samples/tree/master/samples/es/es_ES/davefx/medium) remained Spanish despite the translation task token. Large v3 returned English, though it left 'arcoiris' untranslated. Cohere, Nemotron and Turbo now return HTTP 400 instead of silently transcribing. No claim of translation quality.

Ruling: keep rolling speech context until window pressure rather than trimming after each second. Early trimming omitted or added words on all five models. Longer context increases compute. A held-back trailing word avoids committing 'you' before 'your'; repeated flushes without new samples no longer count as agreement. Finalizing an already decoded tail reuses the hypothesis. Q4_1 streaming matched the 11 s reference on all five. Three consecutive copies (33 s, Nano) matched in 8.15 s across the 20 s window. This tests continuity, not varied long-form speech.

| Model | Q4_1 cache disabled load ms¹ | Q4_1 cached load ms² | Q4_1 warm ms | library default warm ms | first partial / stable audio s | stream wall s |
|---|---:|---:|---:|---:|---:|---:|
| Nano | 1007 | 103 | 62.6 | 76.1 | 0.5 / 1.0 | 1.85 |
| Full | 2693 | 329 | 142.2 | 189.0 | 0.5 / 1.0 | 4.20 |
| Nemotron | 1246 | 123 | 63.7 | 62.4 | 1.0 / 1.5 | 1.86 |
| Turbo | 1812 | 240 | 263.0 | 295.0 | 0.5 / 1.0 | 5.18 |
| Large v3 | 3438 | 316 | 600.8 | 741.3 | 0.5 / 1.0 | 9.71 |

¹ Model load logs from `LUNATIC_ASR_CACHE=0 perf_*`, not cold disk. ² Timed `AsrEngine::load` including device creation. Warm is median of three full-clip runs after one warmup; stream wall time excludes capture, using 0.5 s pushes. See README for reproduction. Larger windows can miss real-time deadlines on Large v3.

Locked release suite: 241 passed, 42 ignored. Both ignored `lunatic-asr` live tests passed separately with explicit Vulkan. CLI and JSONL: all four English clips per model. HTTP: six transcriptions per model plus capability checks and translation. No CUDA, Metal or physical AMD validation locally.
