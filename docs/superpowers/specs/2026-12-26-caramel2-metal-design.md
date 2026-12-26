# Caramel-2 on Apple Silicon Metal — design

Date: 2026-12-26

## Intent

Run Cloudy's `naklecha/caramel-2` text-to-speech model natively in
`lunatic-local` on Apple Silicon: `lunatic-local speak`, `serve` and
`/v1/audio/speech` produce 48 kHz speech from Caramel-2 the same way they
already serve Qwen3-TTS-12Hz, with the M5 Neural Accelerator (NAX) used for
the matrix work it fits. The port covers everything `caramel.py` does: the
model, best-of-N take selection, and the complete mastering chain.

Caramel-2 is a 1.1B-parameter TTS model distilled from VoxCPM2. It is the
first open model in lunatic-local whose quality comes from a flow-matching
decoder rather than codec tokens, so it needs a new engine; it shares the TTS
surface, not the Qwen3-TTS engine.

Sources used for this design:

- Model files: `naklecha/caramel-2` on Hugging Face, revision
  `c9d3330b16626cbbf49339387c67386326aed792` (`config.json`,
  `tokenizer.json`, `model.safetensors` 415 BF16 tensors,
  `vocoder.safetensors` 145 F32 tensors, `voices.safetensors` 10 tensors).
  Licence Apache-2.0; the `NOTICE` file requires crediting Cloudy
  (https://cloudy.so) under Section 4(d).
- Reference implementation: `caramel.py` from the same revision (859 lines,
  MLX 0.32.5). Every formula below was read from that file; line numbers are
  not given because the file is small enough to read whole.
- MLX semantics checked in the MLX source at tag `v0.32.5`: `conv1d` weight
  layout `(C_out, K, C_in/groups)` and `conv_transpose1d` weight layout
  `(C_out, K, C_in)` (`mlx/ops.cpp`, `run_conv_checks` and `conv_transpose`).
- Weights are downloaded to `models/caramel-2/` on the development
  machine as the first implementation step (the five files above,
  2.4 GB) and the fixtures are produced by `tools/caramel_reference/dump_fixtures.py`
  with MLX on that machine. Disk space is 21 GiB free, enough.
- ASR for the end-to-end check: `models/whisper-large-v3-turbo` is on the
  development machine; the round-trip test runs Whisper Large v3 Turbo
  through `lunatic-asr` and is skipped unless an ASR checkpoint is given
  by environment variable.
- Development machine: Apple M4, 16 GiB, macOS 26.6.2, MLX 0.32.5 installed
  under Homebrew Python 3, no `ffmpeg`. This machine produces the reference
  fixtures and measures the M4 (`simdgroup_matrix`) path; the M5 NAX path is
  compile-verified here, is unmeasured until an M5 runs the recipe's
  benchmark commands, and the `simdgroup_matrix` numbers from M4 are the
  published baseline for goal 7.

## Goals

1. `lunatic-local speak <caramel_dir> "text"` writes a 48 kHz mono WAV using
   the model's two voices, six tones, pause tags, seeded takes and best-of-N
   selection, matching `caramel.py`'s CLI options.
2. `lunatic-local serve <caramel_dir>` exposes `/v1/audio/speech` with
   buffered WAV and streamed PCM (320 ms chunks like the reference), the
   JSONL worker, `/v1/models` metadata and `/health`.
3. Output quality matches the reference: the same tokenization, the same
   generation rules, the same candidate scorer and the same mastering chain
   (including the Opus round trip when `ffmpeg` is installed).
4. M5 uses NAX (`mpp::tensor_ops::matmul2d`) for every matrix multiply in
   the transformer stacks; M1–M4 use `simdgroup_matrix`. Both paths share one
   shader file and produce the same numerics (same staging, FP32
   accumulation); `LUNATIC_ENABLE_NAX=0` opts out as elsewhere in the repo.
5. A pure-CPU FP32 implementation (`--cpu`, `TtsEngine::load_cpu`) is the
   reference oracle for GPU parity tests and a working fallback.
6. `lunatic-local catalog`, `probe` and `info` know the model; the proxy
   accepts a Caramel-2 directory as a TTS model.
7. Measured numbers on M4 are recorded in the recipe and `AGENTS.md`.

## Non-goals

- Vulkan or CUDA engines. The reference is Mac-only and so is this port.
- Voice cloning from new audio. The two published voices are the only
  voices (they are fixed KV prefixes in `voices.safetensors`).
- Quantised weights. The checkpoint is BF16 and is used as stored. Q8 would
  halve the estimator's weight traffic and is the natural follow-up; it is
  not part of this work.
- Reproducing MLX's random noise from a seed. Same-numbered seeds give a
   different take than `caramel.py`; fixtures inject noise for parity.
- Extending `perf_tts`. Timing comes from `speak` output, the JSONL
  `"timing"` object and the HTTP JSON error-free path.
- Fine-tuning, training, or rendering other VoxCPM-family checkpoints whose
  config differs from this one in ways the loader rejects.

## Constraints

- Weights load zero-copy from the safetensors files by mmap (no sidecar,
  no conversion step, instant startup). Kernels therefore see `q_proj`,
  `k_proj`, `v_proj` and `gate_proj`, `up_proj` as separate tensors rather
  than the fused `qkv_proj` / `gate_up_proj` the reference builds in memory.
- Activations and accumulation are FP32; weights are BF16. The reference
  computes in BF16, so outputs are close but not bit-identical (see
  Precision).
- One request at a time on the GPU (as the Qwen3-TTS server). Best-of-N
  takes run as one batch.
- No new Rust dependencies. DSP (filters, loudness, scoring) is implemented
  in-crate; the Opus round trip shells out to `ffmpeg` exactly as the
  reference does.
- Every shader op lives in one new `caramel.metal` selected by
  `#define OP <id>` (the `qwen3_tts.metal` convention) and is compiled with
  `vk::Gpu::native_pipe`.
- Catalog and probe change together (AGENTS.md maintainer note).

## Approaches considered

1. **Native Metal engine with a CPU oracle and MLX golden fixtures
   (chosen).** New `caramel.rs` (config, loader, tokenizer wrapper,
   schedule, CPU implementation, scoring, mastering) and `caramel_gpu.rs` +
   `caramel.metal` (Metal engine), wired into `lunatic-tts`, the CLI and the
   HTTP layer. The generic transformer kernels (linear, RMSNorm, RoPE,
   attention, SwiGLU) are adapted from `qwen3_tts.metal` and `dory2.metal`
   with Caramel's dimensions as push constants; the flow and vocoder ops are
   new. Chosen because it matches how every other model in the repo is
   served, has no runtime dependency on Python or MLX, and lets the M5 NAX
   path be built in from the start.
2. **Reuse the Qwen3-TTS Metal engine's pipeline objects.** Rejected: that
   engine is one monolithic struct shaped around its Talker, Code
   Predictor and 12 Hz vocoder (QK-norm, codec embeddings, Q8 weights,
   `.ttsc` cache); sharing it would mean refactoring a working engine to
   avoid writing the small generic kernels twice.
3. **Drive MLX from Rust through a Python side process.** Rejected: adds a
   Python and MLX runtime dependency, cannot share the HTTP server's
   streaming and cancellation path, and gives no path to M5-specific
   optimisation.
4. **CPU-only port.** Rejected as the engine: the reference needs roughly
   real time on a GPU. Kept as the oracle and `--cpu` fallback.

## Model, exactly

Notation: `B` takes (1..=4), `L` text tokens, `P = patch_size = 4`,
`F = feat_dim = 64`, `H = 2048` (LM hidden), `Hs = 1024` (encoder and flow
hidden). One patch is 4 frames at 25 Hz = 160 ms of audio.

### Config

`config.json` values used: `sample_rate 48000`, `patch_size 4`,
`feat_dim 64`, `max_length 8192` (KV cache ceiling), `fsq_dim 512`,
`fsq_scale 9`, `backbone {vocab_size 73448, hidden_size 2048,
intermediate_size 3072, num_layers 14, num_heads 16, num_kv_heads 2,
head_dim 128, rms_eps 1e-5, rope_theta 10000, max_pos 32768,
rope_orig_max_pos 32768, rope_short_factor[64], rope_long_factor[64],
residual_layers 4, residual_no_rope true}`, `encoder {hidden_size 1024,
intermediate_size 4096, num_layers 12, num_heads 16, head_dim 128}`, `flow`
same shape as `encoder`, `vocoder_rates [8, 6, 5, 2, 2, 2]`. The loader
reads all of these and errors if a required key is missing; layer counts
are cross-checked against the tensors present. A config with other
`num_heads`/`head_dim`/`kv_heads` values is rejected rather than
mis-executed (the kernels assume 16 query heads, 2 KV heads, 128 head dim).

### Text to tokens

Whitespace is collapsed (`\s+` → one space, trimmed). The text is split on
the literal pause tags `<p:200>`, `<p:500>`, `<p:900>`; each tag becomes its
fixed id (73442, 73443, 73444) and every other non-empty chunk is encoded by
`tokenizer.json` with no special tokens added (the file's post-processor
would prepend `<s>`; the reference does not). The id sequence is
`[1] + ids... + [101]` (`BOS_ID = 1`, `AUDIO_START_ID = 101`). A tone other
than `normal` prefixes the tone text in parentheses: `(warm, smiling,
cheerful tone)<text>`; the six tone strings are copied verbatim from
`STYLES`. Empty text is an error.

The tokenizer is a SentencePiece-style BPE (normalizer: prepend `▁`, replace
space by `▁`; no pre-tokenizer; `byte_fallback`, `ignore_merges`); the
repo's `tokenizer` crate loads this `tokenizer.json` through
`Tokenizer::from_hf_dir`. The task verifies ids against fixtures and adds
the normalizer preset if the crate lacks it.

### RoPE tables

Two tables. `lm_rope` has `cache_len = max_length = 8192` rows and
`local_rope` has 64 rows; both have `head_dim = 128` columns. With
`scale = max_pos / orig_max_pos = 1` and
`factor = sqrt(1 + log(scale)/log(orig_max_pos)) = 1`:

```
inv_freq[i] = theta^(-(2i)/128)                  for i in 0..64
ext        = rope_short_factor (max_pos == orig_max_pos)
freqs[p,i] = p / ext[i] * inv_freq[i]            p in 0..cache_len
cos[p]     = cos(concat(freqs[p], freqs[p]))     sin likewise
```

Row `p` is applied with GPT-NeoX rotate-half:
`q' = q*cos + rotate_half(q)*sin`, computed in FP32 (the reference casts q,k
to f32, rotates, casts back). The LM uses rows `pos` in `0..` starting at
the voice prefix length; the encoder and flow use rows `0..L-1` of the
64-row table (L ≤ 11).

### Weights and layout

`model.safetensors` is BF16. Key `feat_decoder.estimator.*` is renamed to
`estimator.*`; every other key is used as is. Linear weights are
`(out, in)` row-major; the kernels read them transposed or not as each
kernel prefers but never modify them. Tensors:

| Group | Tensors (per layer `N`) | Shape |
|---|---|---|
| `base_lm` | `embed_tokens.weight` | `[73448, 2048]` |
| | `layers.N.input_layernorm.weight`, `post_attention_layernorm.weight` | `[2048]` |
| | `self_attn.{q,k,v,o}_proj.weight` | `[2048,2048]`, `[256,2048]`, `[256,2048]`, `[2048,2048]` |
| | `mlp.{gate,up}_proj.weight`, `mlp.down_proj.weight` | `[3072,2048]`, `[3072,2048]`, `[2048,3072]` |
| | `norm.weight` | `[2048]` |
| `residual_lm` | same as `base_lm` layers without embeddings, 4 layers | same shapes |
| `feat_encoder` | `in_proj.{weight,bias}` `[1024,64]`, `[1024]`; `special_token` `[1,1,1,1024]`; `encoder.layers.N.*` 12 layers with `q,o` `[2048,1024]`, `k,v` `[256,1024]`, `gate,up` `[4096,1024]`, `down` `[1024,4096]`; `encoder.norm.weight` | |
| `estimator` | `in_proj`, `cond_proj` `[1024,64]` + bias; `out_proj` `[64,1024]` + bias `[64]`; `time_mlp` and `delta_time_mlp` `linear_{1,2}` `[1024,1024]` + bias; `decoder.layers.N.*` 12 layers as the encoder; `decoder.norm.weight` | |
| bridges | `enc_to_lm_proj` `[2048,1024]`+bias, `lm_to_dit_proj` and `res_to_dit_proj` `[1024,2048]`+bias, `fusion_concat_proj` `[2048,4096]`+bias, `stop_proj` `[2048,2048]`+bias, `stop_head` `[2,2048]` | |
| `fsq_layer` | `in_proj` `[512,2048]`+bias `[512]`, `out_proj` `[2048,512]`+bias `[2048]` | |

`voices.safetensors`: per voice `bk, bv` `[14,1,2,ref_len,128]`,
`rk, rv` `[4,1,2,ref_len,128]` (BF16) and `vec` `[64]` (F32). `ref_len` is
61 for `caramel-2-female` and 36 for `caramel-2-male`; the loader takes it
from the tensor.

Transformer block (identical in all four stacks; `causal` and RoPE usage
differ): `x += Attn(RMSNorm(x))`; `x += SwiGLU(RMSNorm(x))` with
`SwiGLU(x) = down(silu(gate(x)) * up(x))`. Attention: fused-free
`q = Wq x`, `k = Wk x`, `v = Wv x` (no bias), 16 query heads, 2 KV heads
(each KV head serves 8 query heads), `scale = 128^-0.5`, softmax in FP32,
`o = Wo·concat(heads)`. Each stack ends with a final RMSNorm applied to every
position.

### Prefill (per request, shared by all takes)

```
text_emb = embed_tokens[text_ids]                       [1, L, 2048]
enc_out  = base_lm(text_emb, causal, past_kv = (bk, bv), pos_offset = ref_len)
          # text K/V are written at slots ref_len..ref_len+L-1; queries attend
          # to the voice prefix and causally to the text
lm_h     = enc_out[:, -1]                              [1, 2048]
res_in   = fusion_concat_proj(concat(enc_out, zeros_like(enc_out)))   [1, L, 2048]
res_out  = residual_lm(res_in, causal, past_kv = (rk, rv))   # no RoPE
res_h    = res_out[:, -1]                               [1, 2048]
prefix_len = ref_len + L
cap        = min(4096, 6*(L-1) + 10)                    # max patches
cache_len  = smallest power of two >= prefix_len + cap + 4, <= 8192
cap        = min(cap, max(1, cache_len - prefix_len - 1))
```

A request whose `prefix_len + 4` exceeds `max_length` is an error (the
reference silently cuts the cap to one patch; we say so instead).

The per-take KV caches are `[layer][2][cache_len][128]` for k and v in each
LM (18 layers), initialised with the voice prefix at slots `0..ref_len`
and the text at `ref_len..prefix_len`; unused slots are zero.

### Per-patch loop

State carried between iterations: `lm_h`, `res_h` (each `[B, 2048]`),
`prefix_cond` (`[B, 4, 64]`, zeros for the first patch), the two KV caches.
`noise[i]` is `[B, 4, 64]` standard normal, seeded per take (`seed + k`).

Schedule for `steps = N >= 2` and schedule name `cosine125_180` (default),
`cosine130_185`, `linear120_185` or `flat125`:
`SCHEDULES[name] = (kind, lo, hi)`; `t = linspace(1, 0, N+1)` warped by
`t += cos(pi/2 * t) - 1 + t`; `dt[j] = t[j] - t[j+1]`; `zero = max(1,
int((N+1)*0.04))`; weights `w[j] = 0` for `j < zero`, else for
`u = j' / max(1, N - zero - 1)`: cosine `u = (1 - cos(pi u))/2`, linear as
is, flat `u = 0`, `w = lo + (hi-lo)*u`.

Time embedding for step value `t`: `half = 512`,
`freq[i] = exp(i * -(ln 10000)/(half-1))`, `ang = 1000 * t * freq`,
`sin_emb = concat(sin(ang), cos(ang))` (the reference stores it as BF16;
we round the table to BF16 too so the MLP sees the same inputs).
`dt0 = delta_time_mlp(sin_emb(0))`; `t_emb[j] = time_mlp(sin_emb(t[j])) +
dt0`, all `[1024]`. `TimeMLP(x) = linear_2(silu(linear_1(x)))`.

Flow step for iteration `i`:

```
mu        = concat(lm_to_dit_proj(lm_h), res_to_dit_proj(res_h))   [B, 2, 1024]
both_mu   = concat(mu, zeros_like(mu))                             [2B, 2, 1024]
cp        = cond_proj(prefix_cond)                                [B, 4, 1024]
both_cond = concat(cp, cp)                                        [2B, 4, 1024]
x         = noise[i]                                              [B, 4, 64]
for j in zero..N:
    vel     = velocity(x, both_mu, t_emb[j], both_cond)            [2B, 4, 64]
    pos, neg = vel[:B], vel[B:]
    st      = sum(pos*neg) / (sum(neg*neg) + 1e-8)  per take      [B]
    base    = neg * st
    guided  = base + w[j] * (pos - base)
    x       = x - dt[j] * guided                                  (FP32, then stored FP32)
pred = x
```

`velocity(x, both_mu, t_emb, both_cond)`:
`xp = in_proj(x)`; `seq = concat([both_mu, broadcast(t_emb) as one
token, both_cond, concat(xp, xp)], dim=1)` → `[2B, 11, 1024]`; run the
12-layer `decoder` stack non-causally with `local_rope` rows `0..10`; return
`out_proj(hidden[:, 7:11])` → `[2B, 4, 64]`. Note the two guidance branches
share `xp` (the positive and negative inputs are the same noisy patch; the
conditioning differs only through `both_mu` being zero for the negative
branch).

Autoregressive step for iteration `i`, position `pos = prefix_len + i`:

```
stop  = argmax(stop_head(silu(stop_proj(lm_h))))        [B]   (from the previous lm_h)
emb   = enc_to_lm_proj(feat_encoder(pred))             [B, 2048]
    feat_encoder: h = in_proj(pred[:, None])           [B, 1, 4, 1024]
                  cls = special_token broadcast        [B, 1, 1, 1024]
                  out = encoder(concat(cls, h).reshape(B, 5, 1024), non-causal)
                  return out[:, 0]                     [B, 1024]
nlm   = base_lm.step(emb, pos)  with mask "keys at index <= pos" (writes k,v at slot pos)
nlm_q = fsq_layer(nlm)                                 [B, 2048]
    fsq_layer: h = tanh(in_proj(x)); h = round(h * 9) / 9; return out_proj(h)
rin   = fusion_concat_proj(concat(nlm_q, emb))         [B, 2048]
nres  = residual_lm.step(rin, pos, same mask, no RoPE)
lm_h, res_h = nlm_q, nres                              [B, 2048] each
prefix_cond = pred
yield pred
if i > 2 and stop == 1: break (for a single take); for a batch see Takes
```

`stop` at `i = 0` is computed from the prefill's `lm_h` (not FSQ-rounded).

### Takes (best-of-N)

`B = best_of` in 1..=4. Prefill once, then replicate `lm_h`, `res_h`,
`prefix_cond` and both KV caches `B` times; `noise[i]` is `[B, 4, 64]` with
take `k` drawn from seed `seed + k`. The loop runs until every take has
stopped, or `i + 1 >= runaway_cap`, where `runaway_cap` starts at `cap`
and becomes `min(cap, int(median(finish_lens) * 1.35) + 4)` once at least
`(B+1)//2` takes have finished. A take's patches are those appended before
its stop (`i > 2 and stop_k == 1`); `stopped` is whether it stopped at all.
Takes that have stopped keep receiving steps in the reference (their state
is computed but discarded); the GPU engine may skip nothing — it keeps the
batch rectangular, which is the cheaper choice on a GPU.

### Vocoder

All weights F32. Input: patches concatenated along time, `[1, T*4, 64]`
(F32). `causal` convolutions keep the last `pad` input frames per key as
left context for the next chunk (`"in"`, `(block, unit)`, `"out"`); the
first chunk pads with zeros. `conv1d` is cross-correlation with weight
`(C_out, K, C_in/groups)`; `causal` depthwise `k = 7`, dilation `d`:
`out[t, c] = b[c] + sum_{j<7} w[c, j, 0] * x[t - (6-j)*d, c]`.
Pointwise: `out[t, o] = b[o] + sum_i w[o, 0, i] * x[t, i]`.
`snake(x, a) = x + sin(a*x)^2 / (a + 1e-9)`.

```
x = causal_conv(x, in0.w [64,7,1], in0.b, pad 6, groups 64)
x = pointwise(x, in1.w [2048,1,64], in1.b)                      C: 64 -> 2048
for block b with stride s, up_w [C_out, K, C_in], p = ceil(s/2), trim = 2p - (s mod 2):
    x = snake(x * sr_scale + sr_bias, up_a)
    x = conv_transpose1d(x, up_w, stride s)      out length (L-1)*s + K
    tail = x[-trim:]; x = x[:-trim]
    if state has block b: x[:trim] += state[b]   # overlap-add from the previous chunk
    state[b] = tail
    x += up_b
    for dil in (1, 3, 9):
        y = snake(x, a0)
        y = causal_conv(y, w1 [C,7,1], b1, pad 6*dil, dil, groups C)
        x += pointwise(snake(y, a2), w3 [C,1,C], b3)
x = tanh(causal_conv(snake(x, out.a), out.w [1,7,32], out.b, pad 6))   -> [1, L*1920, 1]
```

Blocks: `(C_in -> C_out, s, K, trim)` = `(2048->1024, 8, 16, 8)`,
`(1024->512, 6, 12, 6)`, `(512->256, 5, 10, 5)`, `(256->128, 2, 4, 2)`,
`(128->64, 2, 4, 2)`, `(64->32, 2, 4, 2)`. Upsampling is `8*6*5*2*2*2 =
1920`, so 25 Hz frames become 48 kHz. Output is mono F32 samples.

The reference streams by decoding every 2 patches (320 ms) with carried
state and flushes a final single patch; the buffered path decodes the whole
utterance at once. Both give the same samples for steady-state frames and
differ only in the first chunk's left context (zeros either way), so the
engine streams with `chunk_frames` frames per chunk (multiple of 4, default
8) and must produce samples identical to the buffered path for the same
patches. That is a test.

### Candidate scoring

`_score_candidates(candidates, ref_vec, sr)`: candidates are
`(patches [T,4,64], wav, stopped)`. If there is one, it wins.

```
ref_vec   = voice `vec`; normalise to unit length
sos_voice = butter(3, [80, 3400], bandpass, fs=48000)     sos_mid = butter(3, [150, 3400], ...)
win = 1440, hop = 480; lag_lo = 120, lag_hi = 738, fry_lag = 607
med_dur   = median(durations of stopped candidates, else of all)
for each candidate with len(wav) >= 4*win:
    frames = 30 ms frames every 10 ms of sosfilt(sos_voice, wav)       [n_f, 1440]
    frms   = frame RMS; p90 = percentile(frms, 90); voiced = frames with frms > max(0.012, 0.25*p90)
    if len(voiced) >= 4:   v = voiced - row means
        ac[t, lag] = sum_k v[t, k] * v[t, k + lag]       (the reference uses rfft/irfft with
                                                            n=4096; direct summation is identical)
        r = ac[:, lag_lo:lag_hi] / (ac[:, 0] + 1e-8); peaks = row max; lags = argmax + lag_lo
        hnr = median(peaks); fry_frac = mean(lags > fry_lag)
    else: hnr = 0, fry_frac = 1
    inner = RMS frames of sosfilt(sos_mid, wav), dropping 15 frames at each end if > 40 frames
    mp90 = percentile(inner, 90) + 1e-8; quiet = inner[inner <= percentile(inner, 35)]
    bleed = percentile(quiet, 75) / mp90 (0 if none); bleed_pen = max(0, bleed - 0.03)
    flat = patches.reshape(-1, 64); active = rows with norm >= percentile(norms, 25) (all if <= 4 rows)
    cand_vec = active.mean(0); sim = dot(cand_vec, ref_vec) / (|cand_vec| + 1e-8)
    dur_dev = |dur - med_dur| / max(med_dur, 1); stop_pen = 0 if stopped else 3.5
    score = 2.6*hnr - 2.2*fry_frac - 3.5*bleed_pen + 1.6*sim - 2.2*dur_dev - stop_pen
best = first candidate with the highest score
```

Percentiles are numpy's default linear interpolation. The Butterworth
design and `sosfilt` follow scipy (`signal.butter(..., output="sos")`,
`signal.sosfilt`, which keeps the input dtype): implement the analog
prototype, low-pass to band-pass transform, bilinear transform and
second-order section pairing, and verify coefficients against a scipy
fixture to 1e-9. Filtering runs in F64 as numpy does after the F32 input
is widened.

### Mastering

`_master_audio(audio, 48000, -16.0)` in F64, returning F32:

```
if peak < 0.001: return as is
y = sosfilt(butter(2, 72, highpass), x)                      # order-2 high-pass at 72 Hz
w = 2*pi*2700/rate; a = 10^(1/40); alpha = sin(w)/1.6; mid = -2*cos(w)
y = lfilter([1 + alpha*a, mid, 1 - alpha*a], [1 + alpha/a, mid, 1 - alpha/a], y)   # +1 dB, Q 0.8
if ffmpeg found (PATH or /opt/homebrew/bin/ffmpeg, unless LUNATIC_CARAMEL_NO_FFMPEG=1):
    scale = min(1, 0.80 / peak(y))
    y = ffmpeg(encode scale*y as libopus voip 48k VBR 20 ms in ogg, then decode to f32le 48k mono) / scale
before = integrated_loudness(pad(y, 0.4 s))                  # ITU-R BS.1770, pyloudnorm Meter(48000)
gain = min(24, -16 - before) if finite(before) and before > -55 else 0
peaks = max |y| per 1 ms block; ceiling = 10^(-1.35/20)
repeat up to 3 times:
    factor = 10^(gain/20); trim = min(0, 20*log10(ceiling / max(peaks*factor, 1e-9)))
    if min(trim) < 0:   held  = minimum_filter1d(trim, size 45, origin 10, mode nearest)
                        smooth = gaussian_filter1d(held, sigma 4, truncate 2.5, mode nearest)
                        env    = interp(smooth at 1 ms blocks to samples)
                        out    = y * 10^((gain + env)/20)
    else: out = y * factor
    after = integrated_loudness(pad(out, 0.4 s))
    if not finite(after) or not finite(before) or before <= -55 or gain >= 24 or (-16 - after) < 0.06: break
    gain = min(24, gain + (-16 - after))
if peak(out) > ceiling: out *= ceiling / peak(out)
```

`lfilter` is a direct-form II transposed biquad with scipy's arithmetic
order. The two scipy filters (`minimum_filter1d` with `origin`,
`gaussian_filter1d` with `truncate`) are implemented to scipy's semantics
and checked against fixtures printed by scipy on this machine. The
integrated loudness follows pyloudnorm: K-weighting biquads for 48 kHz,
400 ms blocks with 75 % overlap, absolute gate at -70 LUFS, relative gate
10 LU below the ungated loudness, channel weight 1.0 for mono. The Opus
round trip runs `ffmpeg` twice with piped stdin/stdout using the same
arguments as the reference.

## Precision

Weights stay BF16 as stored. Activations, accumulation, RoPE, the ODE state
and the vocoder are FP32. The reference keeps activations and the ODE state
in BF16, so our values are more precise but not equal. Two discontinuities
make equality impossible in general: the FSQ rounding and the stop head
argmax. Consequences, stated so nobody chases them:

- Prefill states, one flow step and one autoregressive step match the
  reference closely (tolerances below).
- A whole utterance generated from the same injected noise matches for the
  first patches and then may diverge (a different stop step or a flipped
  FSQ level). Parity for whole utterances is functional: the ASR
  transcript of our audio for a fixture sentence equals the transcript of
  the reference audio.

Tolerances (fixtures from `caramel.py` with injected noise; see Testing):
prefill `lm_h`/`res_h` relative RMS error <= 1e-2; one velocity evaluation
<= 1e-2 relative RMS; `nlm_q` after one autoregressive step equal in >= 99 %
of elements and relative RMS <= 1e-2; vocoder output on identical patches
>= 40 dB SNR; scorer picks the same take; mastered loudness within 0.1 LU
of the reference's output for the same input (without ffmpeg on this
machine, with ffmpeg when present).

## CPU implementation

`model::caramel::CaramelCpu` implements everything above in FP32 with
plain loops (no BLAS). It serves `--cpu` and `TtsEngine::load_cpu`, and is
the oracle for the Metal parity tests. Dense products use the obvious
blocked loop; the repo's existing `Qwen3TtsCpu` is the pattern. It is not
optimised for speed; a short sentence is allowed to take tens of seconds.

## Metal engine

`model::caramel_gpu::CaramelGpu`, one `.metal` file (`caramel.metal`),
ops selected with `#define OP <id>` and `Params` push constants
(`n0..n5, f0, f1`) as `qwen3_tts_gpu.rs` does. Weights are imported
zero-copy from the safetensors mmaps with `Gpu::import_from_mmap`; biases
and norms are small separate buffers. Activations are FP32 `Buf`s allocated
once per cache length bucket. Each op declares its buffers in a comment
block as the Qwen3-TTS shaders do.

Kernels:

| Op | Purpose | Notes |
|---|---|---|
| linear | `y = x·W^T (+b)` for `M` rows, any `(in, out)` | M=1 GEMV and `M>1` small-M GEMM share the op; NAX or `simdgroup_matrix` per the Matrix multiply section; separate bindings for `q,k,v` (three output segments) and `gate,up` |
| rmsnorm | RMSNorm with weight, eps | fused into `linear` consumers where it saves a pass |
| rope_write | apply RoPE rows to q,k; write k,v at slot `pos`; mask `idx <= pos` | one op for the LM step |
| attn_step | single-query causal attention over KV cache (16 q heads / 2 kv heads / 128) | FP32 softmax |
| attn_prefill | multi-query attention with a read-only prefix and causal text block | used only by prefill (`M <= ~200`) |
| attn_small | non-causal attention for `[rows*heads]` queries, `L in {5, 11}` | encoder and flow |
| swiglu | `down(silu(gate)*up)` activation part | fused with `linear` where convenient |
| fsq | FSQ bottleneck | two linears plus tanh/round; elementwise op |
| elementwise | residual add, final norm, `stop` head (silu + 2-row linear + argmax), `mu` concat, flow update (`st`, guided, `x - dt*guided`) | a few tiny ops |
| conv_dw | causal depthwise conv k=7 with dilation and carried left context | vocoder |
| conv_1x1 | pointwise conv `C->C'` with bias (a small GEMM, `M = frames`) | vocoder; `linear` op reused with F32 weights |
| conv_transpose | transposed conv, stride `s`, kernel `K`, with overlap tail carried | vocoder |
| snake | snake activation with per-channel `a`, optional scale/bias before | vocoder |
| vocoder_tail | overlap-add of the carried tail, bias add, tanh out | vocoder |

Command recording follows `qwen3_tts_gpu.rs`: per-step dynamic values
(position, step index, take count) live in a device `FrameState` buffer
so a `RecordedCmd` can be replayed. One recorded command per flow step
(replayed `N - zero` times with the step index advanced in `FrameState`),
one per autoregressive step, one per vocoder chunk; the schedule
(`dt`, `w`) and the time embeddings for all steps are uploaded once per
`steps`/schedule pair and cached, as the reference caches them.

The flow step's batch is `[2B, 11]` rows (both guidance branches of all
takes in one pass: 22 rows for one take, 88 for four), so the estimator's
weights are read once per step. The autoregressive step's batch is `B`.

### Matrix multiply and M5 NAX

All linear layers in the four stacks and the bridges use the `linear` op
with BF16 weights and FP32 activations. On `Apple10+` (M5 and later) with
`gpu.has_nax()` and `LUNATIC_ENABLE_NAX != "0"`, the op's inner kernel uses
`mpp::tensor_ops::matmul2d` with a `multiply_accumulate` descriptor as
`crates/model/src/neutrino/fv51.metal` does for `OP_Projection`
(`execution_simdgroup`, FP32 accumulators, threadgroup-staged B tiles,
tile rows 8/16/32 chosen from `M`, columns 16/32, depth 32). On M1–M4 and
when NAX is disabled it uses `simdgroup_matrix` 8x8 half products with FP32
accumulation as `qwen3_tts.metal` OP 0 and `dory2.metal` do. Both paths:

- stage the FP32 activation rows and the BF16 weights as `half` in
  threadgroup memory (bf16 -> f16 by bit expansion, exact for the
  magnitude range of these tensors), so the two paths see identical inputs
  and differ only in the MMA primitive;
- accumulate in FP32 and write FP32;
- tile the output in rows of 32 (`M <= 32` one tile; `M = 88` three tiles)
  and columns of 32, with K split across SIMD groups and reduced through
  threadgroup memory when `K / 32 > 8`.

The attention, softmax, elementwise and vocoder kernels do not use NAX.
Prefill (`M` text tokens) and the per-patch batches use the same kernel.
The NAX variant is compiled on every Mac (the shader is one file; the
family and NAX flags arrive as `#define`s from `vk::Gpu`), and a unit test
compiles each NAX op with `LUNATIC_APPLE_FAMILY 10` and `LUNATIC_HAS_NAX 1`
prepended on M4 hardware, the way `neutrino/metal.rs` tests exercise the
NAX macro paths. That test is the M4 evidence; M5 numbers come from an
M5 run of the recipe's benchmark commands.

The M5-specific W8A8 int8 prefill that Dory 2 enables for Q8 weights has
no counterpart here (weights are BF16) and is out of scope.

### Memory

Weights 2.20 GiB (model) + 12 MiB (vocoder) + 4.5 MiB (voices), resident
through `Gpu::new()`'s residency set. KV caches: 18 layers × 2 heads ×
128 × 4 B = 18 KiB per position for k and v together, so 9.4 MiB per take
at `cache_len 512` and 151 MiB per take at 8192; four takes at 512 take
38 MiB. Activations and scratch stay under 200 MiB at `B = 4`,
`steps = 16`. Peak GPU memory for a typical request is about 2.5 GiB; the
probe row budgets 3.5 GiB.

## API surface

### `lunatic-tts`

- `ModelFamily::Caramel2` (`as_str` → `"caramel2"`), `TtsModelType::Caramel2`.
- `inspect_model` recognises `"model": "caramel-2"` in `config.json` and
  fills `ModelInfo { family: Caramel2, arch: "caramel2", variant: Caramel2,
  sample_rate: 48000, languages: ["english"], speakers: ["caramel-2-female",
  "caramel-2-male"], supports_voice_cloning: false, supports_instruct: true
  (tone), supports_streaming: true, default_quant: "bf16" }`.
- `SynthesizeOptions` gains `tone: Option<&str>`, `steps: Option<usize>`,
  `best_of: Option<usize>`, `schedule: Option<&str>`; for Caramel,
  `voice` selects the voice (required), `instruct` is accepted as a synonym
  of `tone`, `max_tokens` is the patch cap (`0` or omitted = the model's
  automatic cap), `seed` defaults to 697, `streaming_chunk_frames` is in
  25 Hz frames (multiple of 4, default 8 = 320 ms). `temperature`,
  `top_k`, `top_p` and `repetition_penalty` are refused unless left at
  their defaults; `language` must be `auto`, `en` or `english`.
- `TtsEngine` gains `BackendEngine::CaramelCpu` and `CaramelMetal`;
  `synthesize_stream` branches on `info.family`. `encode_speaker` and
  `validate_request_budget` refuse Caramel models (no cloning; budget is
  the patch cap). The Caramel path returns `TtsTiming` with
  `prep_ms` (tokenise + prefill), `prefill_ms`, `talker_ms` (autoregressive
  steps), `predictor_ms` (flow steps), `vocoder_ms`, `ttfa_ms`, and the
  HTTP layer adds `score_ms` and `master_ms` from the engine's result.
- Buffered synthesis for Caramel runs `best_of` takes (default 4), scores
  them, masters the winner and returns it; streaming runs one take
  (`best_of` forced to 1, as the reference's `stream()`), no scoring, and
  masters each chunk? No: mastering needs the whole utterance for
  loudness, so streamed PCM is unmastered vocoder output, exactly as the
  reference's `stream()` yields it.

### CLI

`lunatic-local speak <caramel_dir> "text" [--voice caramel-2-female|
caramel-2-male] [--tone normal|thinking|happy|excited|serious|shout]
[--schedule cosine125_180|cosine130_185|linear120_185|flat125] [--seed N]
[--steps N] [--best-of 1..4] [--max-tokens N] [--chunk-frames N] [--out
file.wav] [--cpu] [--stdin-jsonl]`. The Qwen3-TTS flags `--lang`,
`--instruct` (as tone), `--quant` (only `bf16`/`f16` accepted), `--ref-audio`,
`--temp`, `--top-k`, `--top-p`, `--rep-penalty` are accepted for a Caramel
model only at their defaults or with their Caramel meaning; anything else
exits with a clear error. `speak` prints `Saved <path> (<dur>s audio in
<elapsed>s)` like the reference.

### HTTP and JSONL

`POST /v1/audio/speech` and the JSONL worker accept the new optional
fields `tone`, `steps`, `best_of`, `schedule` alongside `input`, `voice`,
`max_tokens`, `seed`, `response_format`, `stream`, `chunk_frames`.
Validation: `voice` required and one of the two; `tone` one of the six;
`steps 2..=64`; `best_of 1..=4`; `schedule` one of the four; `stream`
implies `best_of = 1`; `stream` with `response_format: "wav"` stays an
error; `ref_audio`/`ref_audio_base64` → 400. `steps` defaults to 16 for
buffered WAV and to 7 for streamed PCM (the reference's `stream()` uses
7 and its `generate()` uses 16); an explicit `steps` overrides either.
A Caramel field sent to a Qwen3-TTS model → 400 naming the field. Responses use the existing
shapes; WAV is 16-bit PCM at 48 kHz through `encode_wav_pcm16(pcm, sr)`
for both `speak` and HTTP (the two `encode_wav_pcm16_24k` call sites take
the model's rate; the reference writes PCM_24, which the −1.35 dBFS
mastered ceiling does not need), PCM
streams carry `X-Sample-Rate: 48000`. `/v1/models` reports `sample_rate:
48000`, `speakers`, `tones`, `supports_best_of: true`, `supports_instruct:
true`.

### Catalog, probe, proxy, docs

- `catalog.rs`: `ModelSpec { id: "caramel-2", name: "Caramel-2 1.1B", kind:
  Tts, arch: "caramel2", params: "1.1B + conv vocoder", fixed_gib: 2.3,
  features: "2 voices, 6 tones, pause tags, best-of-N, 48 kHz streaming
  PCM/WAV, zero-copy BF16 safetensors (Apple Silicon Metal only)", quants:
  [bf16 2.2 GiB, recommended] }` with `hardware_ids: ["apple-silicon"]`.
- `probe.rs`: the TTS fit marks it runnable on `apple-silicon` when the
  Metal working set allows 3.5 GiB; the existing Qwen3-TTS text and tests
  are unchanged.
- Proxy: no code change is expected (TTS directories route through
  `inspect_model`); a test in `proxy/tests.rs` confirms a Caramel
  directory is accepted as a TTS model and `ctx` is rejected for it.
- `AGENTS.md` TTS section gets a Caramel-2 subsection (commands, fields,
  env vars, measured numbers), `README.md` a row, `NOTICE` the Cloudy
  attribution (Apache-2.0 §4(d)), and `recipes/caramel-2/caramel-2-
  apple-silicon.md` the recipe with the fixture commands.

## Testing

Fixtures live under `crates/model/tests/fixtures/caramel2/` (small `.npy`
files; a few hundred KiB, no audio) and are produced by
`tools/caramel_reference/dump_fixtures.py`, which runs `caramel.py` with
MLX, patches `mx.random.normal` to draw from `numpy.random.default_rng`
and save the noise it injects, and writes:

1. `tokens.json`: ids for ten strings, including pause tags, punctuation,
   digits and both tones.
2. `prefill.npz`: for each voice, one text: ids, `lm_h`, `res_h`,
  `base_lm` K/V at three text positions.
3. `step.npz`: for seed 697: the injected `noise[0]`, `velocity` at step
   `zero`, the ODE result after all steps (`pred`), `emb`, `nlm_q`, `res_h`
   and the stop logits after the autoregressive step.
4. `patches.npz`: all patches and the stop index for a short sentence with
   the injected noise, one take.
5. `vocoder.npz`: the buffered waveform for those patches and the two-chunk
   streamed waveform.
6. `score.npz`: patches and waveforms of two takes and the reference's
   `score` components; `master.npy`: `_master_audio` output without ffmpeg
   and the scipy filter/limiter intermediates it depends on.

Tests:

- CPU unit tests: token ids, prompt formatting, schedule tables, RoPE
  tables, time embeddings, FSQ, conv shapes and overlap trim, Butterworth
  coefficients, biquads, loudness of a known sine (−23 dBFS 997 Hz sine
  gives -23.0 LUFS ±0.1), scorer on fixtures.
- CPU vs fixtures: prefill, one flow step, one autoregressive step, the
  full short utterance, the vocoder, the scorer, mastering.
- Metal vs CPU on synthetic random weights and the real checkpoint:
  `linear` for `M in {1, 4, 11, 22, 88}` across the shapes used, RoPE
  tables, attention ops, FSQ, the elementwise ops, each vocoder op on
  random data, then whole prefill / flow step / autoregressive step /
  vocoder chunk at the tolerances above. NAX compile test as described.
- End to end on the real checkpoint through `lunatic-tts`: a short
  sentence produces 48 kHz audio of the expected duration range, the
  stream path equals the buffered path on the same patches, cancellation
  stops promptly, `best_of = 4` picks the same take as the reference's
  scorer on its fixtures.
- ASR round trip: `lunatic-asr` transcribes our audio for a fixture
  sentence to the same words as the reference's audio for that sentence
  (Whisper Large v3 Turbo on this machine; the test is `#[ignore]` and
  reads the checkpoint directory from `LUNATIC_TEST_ASR_DIR`).
- HTTP: `serve` tests exercise WAV, streamed PCM and the error cases.

Measurement (M4, this machine): `speak` with `--best-of 1` and the default
four takes on the reference's three example lengths (5, 14 and 32 words),
time to first sound when streaming, and per-stage `timing` breakdown. The
bar is the model card's M3 Pro table: one take in about real time. The
recipe records both this engine and `caramel.py` on the same M4.

## What is left to the builder

- Kernel grid sizes, threadgroup memory layouts, how many `Item`s each
  recorded command holds, and which elementwise ops fuse into neighbours.
- Whether the tokenizer crate needs a new normalizer preset for this
  `tokenizer.json` (decide by the token fixture).
- Exact tile choices for the NAX descriptor per `M` (rows 8/16/32) after a
  first measurement on M5; on M4 the choice only affects the fallback.
- Tolerances may be tightened after the first fixture comparison; they may
  not be loosened without a written reason.
- File-level test layout (`crates/model/tests/caramel2_*.rs`).

Shortcut: streamed PCM is unmastered vocoder output (mastering needs the
whole utterance for loudness); upgrade if a streaming limiter is wanted.
