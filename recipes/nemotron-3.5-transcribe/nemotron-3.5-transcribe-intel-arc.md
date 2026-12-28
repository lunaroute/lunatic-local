# NVIDIA Nemotron 3.5 Transcribe 30B-A4B on Intel Arc B390 (XMX, Vulkan)

> Also available on [Apple Silicon Metal (32+ GiB UMA)](nemotron-3.5-transcribe-apple-silicon.md),
> [AMD RDNA 3.5 (Radeon 890M)](nemotron-3.5-transcribe-rdna35.md) and
> [NVIDIA RTX 3090 CUDA](nemotron-3.5-transcribe-rtx3090.md).

Single-device (`device 0`) Linux Vulkan Speech-LLM inference for
**`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`** on Intel Xe2/Xe3 (**Arc B390**, Panther Lake,
Vulkan 1.3 / Mesa ANV, `8×16×16` FP16 XMX cooperative matrix, `coopmat.f16_m == 8`): the 63-layer
Parallel Expert Encoder (`32L` ASR Transformer + `31L` Diarizer + sub-pixel speaker head + fusion +
projector) feeding the 52-layer `nemotron_h_moe` hybrid LLM (`23` Mamba-2 + `23` 128-expert top-6
`ReLU²` MoE + `6` NoPE GQA attention) with its inline `blk.52.nextn.*` MTP block.

Loads NVIDIA's official GGUF pair directly:

- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf` (`pee` architecture; F16 PEE weights)
- `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf` (`nemotron_h_moe` 52-layer LLM)

Weights occupy about **`20.9 GiB`** GPU-resident plus about **`1.7–2 GiB`** of engine scratch
(`has_20gb` → `n_cap 2048`, 4 Mamba banks, `i_pf_big0` 1.0 GiB at vocab 131,072, MoE prefill
scratch), i.e. ~23 GiB total against the `23.2 GiB` effective budget a 31 GiB shared-memory Arc
laptop reports on this Framework 13 Pro (Core Ultra X7 358H). `NEMOTRON_MTP=0` saves ~1.0 GiB if
the budget is tight. Check with `./lunatic-local probe --type asr` and
`./lunatic-local info <model> --ctx 8192`.

## Architecture & Intel Vulkan kernels

- **Mel frontend:** the shared pure-Rust `Nemotron35MelFrontend` (`nemotron_transcribe.rs`).
- **32L ASR branch + 31L Diarizer (`PeeGpu`, `crates/model/src/nemotron_transcribe_gpu.rs`):**
  - **F16 GEMMs:** `qwen4_mm.comp`'s non-`RDNA3_WMMA` branch — the Intel XMX `8×16×16` SIMD16 path
    — via `pipe_q4_mm_acc(Q4_MM_F16, x_f16, OUT_MODE 1, 64, 64, f16_acc=false)` (`kernels::nemotron_pee`
    `pipe_pee_mm`); the layout is `pee_mm_layout(gpu)` (`bm 64, bn 64, wg 128, sg_m 4`, non-swapped).
    The `packHalf2x16` epilogue clears the RNE oracle tolerance here (no `DIAR_F16_RNE` variant
    needed).
  - **ASR attention:** `pee_attn_d128.comp` compiled twice — `pee_attn_d128_wmma.spv` (AMD RDNA
    Wave32 `16×16×16`) and `pee_attn_d128.spv` (generic threadwise, no cooperative matrix): the
    `shortAttentionRange` scheme over the workgroup's 32 queries at required subgroup 32, with the
    oracle's F16 storage points (unnormalized softmax weights rounded to F16 before `P·V`,
    normalized by the F32 weight sum, F16 output). `pipe_pee_attn` selects on `f16_m == 16`.
  - **Diarizer attention:** the existing `asr_attn_xmx` path (`pipe_diar_attn`), already used by
    Nemotron-3-Diarization on Intel.
  - **QKV + QK-norm + RoPE, speaker fusion, F16+bias→F32:** `nemotron_pee_ops.comp` (wg 128/256,
    lane-count agnostic; required subgroup 32 satisfied by `supports_asr()`).
  - **LayerNorm / GELU / bias / residual:** `whisper_ops` `WHISP_OP_ENC_LAYERNORM_F16`,
    `DIAR_OP_BIAS_ACT_F16`, `DIAR_OP_BIAS_GELU_ERF_F16`.
  - All 63 PEE layers + head are recorded into a cached `RecordedCmd` keyed by `t_mel`.
- **52-layer LLM (`NemotronHGpu`):** the existing Vulkan `nemotron_h_moe` engine; on Intel
  `mm_tile()` picks `64×64`, `nemotron_h_moe_mm.comp` runs its `8×16×16` XMX section, and the
  long-prefill watchdog split covers vendor `0x8086` (Xe's 5 s compute timeout). Audio embeddings
  splice into the SALM prompt through `prefill_embeddings`, which also prefills MTP KV.
- **Inline MTP speculative decode:** unchanged (`NEMOTRON_MTP=0` disables, `NEMOTRON_MTP_DRAFT=1..3`),
  compact Q4_0 full-vocab draft head, lossless verification against the BF16 trunk logits.
- **`LUNATIC_PEE_MM=generic`** swaps the PEE GEMMs to `pee_mm_generic.comp` (threadwise 64×64, wg
  128, `bm 64, bn 64`); `auto` (default) keeps the XMX `qwen4_mm` path. `NEMOTRON_PEE_DUMP=<path>`
  writes the encoder's f32 `[t_enc, 2688]` rows for the CPU reference tool.

## Measured on Intel Core Ultra X7 358H / Arc B390 (Panther Lake)

Framework Laptop 13 Pro, 30.9 GiB RAM, `effective GPU budget 23.2 GiB`, Mesa ANV Vulkan 1.4.363,
`--release --locked` (default Vulkan feature); FLEURS clips from `models/cohere-transcribe-2.0/tests/audio/`;
`perf_nemotron_transcribe --runs 5 --warmup 1` (medians exclude load); inline MTP on. Warm load is
about `10.5 s` (35.7 s first run while the `.qsc` sidecar is built).

| Workload (`IQ4_NL` LLM + `F16` PEE, inline MTP) | Mel | PEE enc | LLM decode | MTP accepted | Total / RTFx |
|---|---:|---:|---:|---:|---:|
| `10.02 s` EN transcribe (`en_us-1671`) | `2.0 ms` | `52.5 ms` (`126f`) | `26.9 tok/s` | `21/21` (`100%`) | **`1.095 s`** (**`9.1×`**) |
| `25.68 s` EN transcribe (`en_us-1852`) | `4.6 ms` | `243.5 ms` (`322f`) | `27.6 tok/s` | `39/42` (`92.9%`) | **`2.135 s`** (**`12.0×`**) |
| `10.02 s` DE transcribe (`de_de-1756`) | `2.9 ms` | `64.9 ms` (`126f`) | `28.5 tok/s` | `26/33` (`78.8%`) | **`1.294 s`** (**`7.7×`**) |
| `10.02 s` DE → EN translate (`--task translate`) | `2.4 ms` | `52.8 ms` (`126f`) | `25.6 tok/s` | `17/21` (`81.0%`) | **`0.956 s`** (**`10.5×`**) |
| `102.7 s` long-form (4× `en_us-1852`, `1285f`, `1355` prompt tokens) | `27.6 ms` | `650 ms` | `57.5 tok/s` | `114/117` (`97.4%`) | **`5.954 s`** (**`17.3×`**) |
| All 28 FLEURS clips (`488.4 s`, 14 languages, one process, `--wav-list`) | — | — | — | — | **`50.01 s`** sum (**`9.8×`** pooled) |

Baseline without MTP (`NEMOTRON_MTP=0`): `10.02 s` EN `1.588 s` (`6.3×`, `28.2 tok/s`), `102.7 s`
`8.894 s` (`11.5×`, `28.2 tok/s`), 28-clip sweep `75.25 s` (`6.5×` pooled); prefill on the long clip `482 tok/s` vs `515 tok/s` with MTP.

`LUNATIC_PEE_MM` A/B on `fr_fr-1765` (125 frames, warm): **XMX `auto` `enc = 55.5 ms` vs `generic`
`165.6 ms`** (3.0× slower threadwise); both oracle-clean (cosine `0.9999996`), so the default stays
the XMX path.

Anchor transcripts (greedy, default SALM prompt) are **byte-identical to the RDNA 3.5 recipe**:

- `10.02 s` EN: "Congress began funding the obscenity initiative in fiscal two thousand five and specified that the FBI must devote ten agents to adult pornography."
- `25.68 s` EN: "Appropriate use of blogs can empower students to become more analytical and critical. Through actively responding to internet materials, students can define their positions in the context of others' writing as well outline with their perspectives on particular issues. Proactive two thousand and two."
- `10.02 s` DE: "Am späten Sonntag kündigte der Präsident der Vereinigten Staaten Donald Trump in einer durch den Pressesekretär verlesenen Erklärung an, dass die US-Truppen Syrien verlassen würden."
- `10.02 s` DE → EN: "Late Sunday, US President Donald Trump announced in a statement read by the press secretary that US troops would leave Syria."

**Parity & validation:**

- **PEE oracle** (`tools/transcribe_reference/run_pee_reference.py --compare`, CPU PyTorch
  reference, `fr_fr-1765__row_000184.wav`, 125 frames): **cosine `0.9999996`, per-frame min
  `0.999993`, max abs `4.64e-3`, mean abs `1.73e-4`** (RDNA 890M: `0.9999994` / `0.999995` /
  `0.0044` / `2.8e-4`). The `LUNATIC_PEE_MM=generic` dump scores `0.9999996` / `0.999998` /
  `2.08e-3` / `1.57e-4`.
- **MTP losslessness:** identical transcripts with MTP on and off on `en_us-1671`, `en_us-1852`, the
  102.7 s long clip and all **28/28** FLEURS clips.
- **Long-form:** 102.7 s (three PEE context windows of 550/600/335 frames, 1355-token prompt) completes with no device
  reset; 1 s silence returns a finite 2-token transcript.
- **Kernel unit tests** (`cargo test --release --locked -p model --test nemotron_pee_ops`): 9/9 on
  this device, including the generic F16 GEMM (bit-exact vs CPU on `1280×64×5120`, `192×17×1280`,
  `64×1×512`), the XMX GEMM with the same tails (`cos 1.000000`), the generic attention with the
  oracle's F16 weight rounding (`cos 1.000000`), and the `L=1/7/17/35` edge cases.

## Commands

```bash
# Build (default Vulkan feature on Linux x86_64)
cargo build --release --locked --bin lunatic-local --bin perf_nemotron_transcribe

# Download the official GGUF pair (about 20 GB) and the Cohere FLEURS test clips
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-GGUF \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-IQ4_NL.gguf \
  --local-dir models/nemotron-3.5-transcribe-30b-a4b
hf download CohereLabs/cohere-transcribe-2.0 --include "tests/*" --local-dir models/cohere-transcribe-2.0

# Hardware fit
./target/release/lunatic-local probe --type asr

# CLI transcription and translation; OpenAI-compatible HTTP server
./target/release/lunatic-local transcribe models/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en
./target/release/lunatic-local transcribe models/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate
./target/release/lunatic-local serve models/nemotron-3.5-transcribe-30b-a4b --host 127.0.0.1 --port 8080

# Warm benchmark + per-stage timings
NT_DEBUG=1 ./target/release/perf_nemotron_transcribe \
  --model models/nemotron-3.5-transcribe-30b-a4b --wav audio.wav --lang en --runs 5 --warmup 1

# PEE oracle parity (CPU PyTorch; ~2 GB torch install, run once per clip)
uv venv .venv-tx && uv pip install --python .venv-tx/bin/python torch numpy soundfile gguf
NEMOTRON_PEE_DUMP=/tmp/clip.pee.f32 ./target/release/perf_nemotron_transcribe \
  --model models/nemotron-3.5-transcribe-30b-a4b --wav clip.wav --lang fr --runs 1 --warmup 0
.venv-tx/bin/python tools/transcribe_reference/run_pee_reference.py \
  --encoder models/nemotron-3.5-transcribe-30b-a4b/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-Encoder-F16.gguf \
  --wav clip.wav --compare /tmp/clip.pee.f32
```

## Notes

- Only `--quant f16` (F16 PEE encoder GGUF) and the `IQ4_NL` LLM GGUF are supported on Vulkan; the
  engine has no `--ctx` — the knob is `NEMOTRON35_MAX_CTX` (default `16384`).
- Run **one** instance at a time: ~23 GiB resident leaves no room for a second on a 31 GiB laptop.
- `LUNATIC_PEE_MM=generic|auto` and `NEMOTRON_PEE_DUMP=<path>` are diagnostic hooks; `NT_DEBUG=1`
  prints the `NT_PLAN` load line (heap / `has_20gb` / `n_cap` / banks) and the `NT_PROFILE` timing
  line.
- `perf_nemotron_transcribe --parity` / `--dflash` are CUDA-only; the Vulkan path uses inline MTP.
- `--diarizer` / `--speaker-model` attachments are not available for this model.

Implementation design and task plan: [design spec](../../docs/superpowers/specs/2026-12-27-nemotron-transcribe-intel-arc-design.md) · [implementation plan](../../docs/superpowers/plans/2026-12-27-nemotron-transcribe-intel-arc.md). Benchmarks table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#nemotron-35-transcribe-30b-a4b-on-intel-arc-b390-xmx-vulkan).
