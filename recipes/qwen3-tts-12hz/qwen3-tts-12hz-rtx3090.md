# Qwen3-TTS-12Hz on NVIDIA Ampere CUDA (RTX 3090 / RTX A6000)

Native zero-`cuBLAS` CUDA (`sm_86`) text-to-speech for **Qwen3-TTS-12Hz** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`, `0.6B-CustomVoice`, `1.7B-CustomVoice`). The CUDA engine (`crates/cuda/src/qwen3_tts.rs`, kernels in `crates/cuda/cu/tts_ops.cu`) mirrors the Apple Silicon Metal engine's precision (FP16 matrix weights — or `Q8_0` Talker/Code Predictor weights with `--quant q8_0` — FP32 activations/LayerNorms, FP16 KV caches) and reuses the same backend-neutral `.lunatic-tts-<quant>-v1.ttsc` packed-weight cache.

The same kernels are plain `sm_80+` code (no Tensor-Core-only instructions) and compile into the dual-arch (`sm_120a + sm_86`) cubins; `catalog` lists the CUDA targets (`nvidia-ampere`, `nvidia-blackwell`, `nvidia-dgx-spark`, `nvidia-n1x`), though this guide's measurements are from RTX 3090 (`sm_86`) only.

---

## Download

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice
# Voice cloning: Qwen/Qwen3-TTS-12Hz-0.6B-Base (or 1.7B-Base) + a reference WAV
```

## Build

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_tts
```

## Commands

```bash
# Preset voice (CustomVoice)
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "Hello from the RTX 3090." --voice ryan --lang english --quant q8_0 --out out.wav

# Voice cloning (Base) — CPU FP32 ECAPA-TDNN X-vector encoder + GPU Talker/CP/Vocoder
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-1.7B-Base \
  "Hello from my local model." --ref-audio ref.wav --lang english --out speech.wav

# HTTP server: /v1/audio/speech (WAV or streaming 24 kHz PCM)
./target/release/lunatic-local serve ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice --host 127.0.0.1 --port 18081
curl -fsS http://127.0.0.1:18081/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello from lunatic-local.","voice":"ryan","language":"english","response_format":"wav"}' \
  --output welcome-http.wav

# CPU FP32 reference oracle on the same machine
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice "Hello." --voice ryan --cpu --out cpu.wav

# Benchmark (TTFA / RTF / stage breakdown / ASR round-trip)
./target/release/perf_tts --model ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --text "The quick brown fox jumps over the lazy dog." --voice ryan --lang english \
  --quant q8_0 --runs 3 --warmup 1 --chunk-frames 4
./target/release/perf_tts ... --asr-model ~/Models/cohere-transcribe-2.0-nano --asr-lang en
```

`--device <N>` (or `LUNATIC_CUDA_DEVICE`) selects the GPU ordinal. `--chunk-frames` (1..=16) trades TTFA for larger vocoder chunks (default `4` = 320 ms of audio per emitted chunk).

---

## Measured Speed, Memory, and Parity

All figures below were **measured** on Ubuntu 24.04 (Linux 6.8, `--release --locked --no-default-features --features cuda`, dual-arch `sm_120a + sm_86`), CUDA 13.5, driver `620.70.06`, on **`1× NVIDIA GeForce RTX 3090`** (`24 GiB` GDDR6X, `sm_86`, 82 SMs, 350 W), 8-core AMD EPYC 7262 host, with `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` (`voice=ryan`, `--seed 42`, `--chunk-frames 4`, warm `.ttsc`, `perf_tts --runs 5 --warmup 1`, all runs ended with `eos=5/5`):

| Input / quant | TTFA | `prep` | `prefill` | `talker` | `predictor` | `vocoder` | **Total** | **RTF (RTFx)** | Frames/s | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| "Hello there." (27 frames, 2.16 s) · `q8_0` greedy (`--temp 0`) | **25.7 ms** | 0.2 ms | 6.9 ms | 39.3 ms | 87.3 ms | 16.4 ms | **142.4 ms** | **0.066 (15.17×)** | 189.6 | 3.38 GiB |
| Long sentence (112 frames, 8.96 s audio) · `q8_0` greedy | **28.5 ms** | 0.9 ms | 8.8 ms | 150.2 ms | 358.7 ms | 65.4 ms | **576.7 ms** | **0.064 (15.54×)** | 194.2 | 3.38 GiB |
| Long sentence (111 frames) · `q8_0` `--temp 0.6` (`--max-tokens 160`) | 29.9 ms | 0.9 ms | 8.9 ms | 149.0 ms | 386.9 ms | 65.4 ms | 610.6 ms | 0.069 (14.54×) | 181.8 | 3.38 GiB |
| "Hello there." (33 frames) · `f16` greedy | 28.4 ms | 0.3 ms | 4.0 ms | 56.3 ms | 141.5 ms | 20.6 ms | 219.4 ms | 0.083 (12.03×) | 150.4 | 3.42 GiB |
| Long sentence (115 frames) · `f16` greedy | 30.8 ms | 0.9 ms | 5.6 ms | 195.7 ms | 492.9 ms | 67.6 ms | 758.4 ms | 0.082 (12.13×) | 151.6 | 3.42 GiB |

- **Speedup vs the CPU FP32 oracle on the same 8-core host:** RTF **50–56** (0.02× real time) — `q8_0` CUDA is **~350–950× faster** end-to-end. GPU memory: 1,692 MiB resident for `0.6B` `f16` (`q8_0` smaller); host peak RSS ~3.4 GiB. CLI smoke (`lunatic-local speak ... "Hello from the RTX 3090."`): 6.00 s audio (75 frames) in 406.8 ms, TTFA 31.0 ms, RTF 0.068 (14.75×), `stop=eos`.
- **Per-frame cost (long `q8_0` greedy, 112 frames, 5.15 ms/frame):** `predictor` 3.20 ms/frame (214 µs/step), `talker` decode 1.26 ms/token, `vocoder` 0.58 ms/frame (28 chunks × ~2.34 ms), `prefill` 8.8 ms once (TTFA 28.5 ms).
- **Vocoder per-chunk profile (`LUNATIC_TTS_PROFILE=1`, 4-frame chunk, marks aggregated per name):** pre-transformer layers 0.52 ms, decoder-block `db_up` (transposed-conv upsamplers) 0.20 ms, `db_conv1` (snake + dilated k=7 convs) 1.07 ms, `db_conv2` (snake + 1×1 convs) 0.26 ms, `db_snake0` 0.02 ms, `db_res_add` 0.09 ms, stateless upsamplers+ConvNeXt 0.26 ms, init/out convs 0.24 ms, RVQ 0.03 ms.
- **Optimizations (first CUDA version 1.54 s → 0.58 s on the long `q8_0` run, 2.68×; short run 451 → 142 ms; TTFA 50 → 28.5 ms):**
  - **Prompt text projection** in FP32 on the GPU (`tts_gemm_f32`): `prep` 197 → <1 ms.
  - **CUDA Graphs:** 28-layer single-token **Talker decode** captured once (position read from a device `u32` buffer); the full **15-step Code Predictor chain** captured as one graph with an on-GPU sampler (`tts_sample`: greedy or `1 <= top_k <= 64`, lower-id tie-break, top-p), per-step embedding gather (`tts_cp_gather_embed`), and fused next-Talker embedding (`tts_next_embed` into `t_x`). ~950 kernel launches + 15 syncs per token → 2 graph replays + 2 syncs.
  - **Pipelined FP32 tiled GEMM** for prefill and multi-token steps (`tts_gemm_{q8_0,f16}_tile32_q{1,2}`): BK=128 (8× fewer barrier rounds than BK=32), unrolled `float4`/`uint32` vector staging (8 independent loads per thread instead of serialized scalar LDG→STS chains), explicit sequential `fmaf` chains (bit-deterministic across tile variants), and a tile height of 16 tokens (8 for small m) so the small-out shapes (`out_dim = 1024`) get 2× more blocks. `PREFILL_CHUNK` 16 → 64 so typical prompts prefill in one chunk. Talker prefill **22.6 → 8.8 ms** (q8) and **35.6 → 5.6 ms** (f16).
  - **2-row GEMV kernels** (`tts_gemv_q8_0_warp2` / `tts_gemv_f16_warp2`) for the Code Predictor step 0 (m=2): weights read once for both tokens. Predictor **390.8 → 358.7 ms** (q8) and **793 → 492.9 ms** (f16).
  - **Precomputed RoPE cos/sin tables** (f32 `float2` per (pos, i), built in f64 on the host from config `rope_theta`) used by the fused `tts_rope_attn` decode kernel (fallback to in-kernel `powf`/`cosf`/`sinf` when absent): **6.03 → 5.63 µs at 9 keys**.
  - **M=1 decode attention (`tts_attn`) and fused `tts_rope_attn`:** `tts_attn` was rewritten as 8 warps with 4-key tiles (4 dots reduced together), vectorized `uint2` K/V loads, `__expf` softmax, single cross-warp merge (**61 → 14.9 µs at 513 keys**). `tts_rope_attn` merges per-head QK-RMSNorm + RoPE + f16 KV write + attention with the current token's K/V in shared memory, a warp-per-vector prologue (warps 0–2 do Q/K/V norm+rope via warp shuffles, no block barriers) and a single-barrier cross-warp merge: **4.80 µs at 9 keys, 17.73 µs at 513 keys**. `tts_gemv_down_gu_q8_0_warp` / `tts_gemv_down_gu_f16_warp` fuse SwiGLU + down-proj GEMV (shared `s_swi[6144]`). All fusion applies only when `seq_len == 1`; prefill / vocoder / CP step 0 keep separate kernels because fusing the KV write into attention would race across token blocks.
  - **Vectorized RMSNorm / add-RMSNorm** (`float4`, 256 threads): 5.0 → 2.8 µs/call.
  - **Warp-per-row coalesced GEMVs** (`tts_gemv_q8_0_warp` / `tts_gemv_f16_warp`, 8 rows/block, no block sync, ~550–770 GB/s).
  - **Tensor-Core vocoder (`HMMA.16816.F32.F16`):** `tts_gemm_hmma_f16` (ConvNeXt pw1/pw2, pre-transformer layers, pointwise 1×1 residual convs), `tts_conv_hmma_f16` (k=7 causal convs, dilation-aware), and `tts_conv_t_oa_hmma_f16` for the overlap-add transposed-conv upsamplers (`k == 2*stride`): a single 33-row shared X tile is fed to both the `W[rem]` (current token) and `W[rem+s]` (previous token) terms via `ldmatrix` row offsets 1 and 0, accumulating into one FP32 tile and preserving the exact bias + `carry_in`/`carry_out` semantics. All stage f32 activations as f16 in shared, accumulate in FP32, write f32. Vocoder **596 → 65 ms** (decoder-block upsamplers 0.96 → 0.20 ms per 4-frame chunk). HMMA is deliberately scoped to the vocoder: Talker/CP intermediates can reach ~5×10⁴ (f16 overflow), so those keep FP32 kernels.
  - Talker sampling stays on the host with the shared `TtsRng`; Code Predictor sampling runs on GPU from the same per-frame uniforms, so greedy output matches the CPU oracle and seeded runs are bit-deterministic.

### Parity & Tests (RTX 3090)

- **Prompt assembly:** CUDA FP32 GPU projection vs CPU FP32 reference — max abs diff **3e-6** on a 20-token prompt.
- **Talker prefill (F16 CUDA vs CPU FP32):** logits max abs diff **0.006** (RMS 5.7), hidden **0.010**. Greedy `c0` matched.
- **Code Predictor:** per-step logits worst diff **0.01–0.03**; all 16 greedy codes matched across the first 5 generated frames (a 6th-frame code can differ on an fp16 near-tie of ~0.0008).
- **Vocoder (identical frames, HMMA f16-staged):** CUDA vs CPU max sample diff **< 1e-3**; a full 4-frame greedy synthesis WAV matched the CPU oracle to **5e-6**. The HMMA transposed-conv upsampler matches the CPU reference to **< 3e-3** (tested with `in_c=128, out_c=40, s=2, t_len=40`, i.e. non-multiple-of-64 channels and both the output and carry rows).
- **Intelligibility:** `perf_tts --asr-model cohere-transcribe-2.0-nano --asr-lang en` round-trip returned the exact input sentence (`The quick brown fox jumps over the lazy dog.`).
- **Determinism / cache:** repeating the same seeded request produced bit-identical PCM (including the prefix-cached `prefix_hit=9` run); the tiled GEMMs use sequential `fmaf` chains so cold vs prefix-cached prefill remain bit-identical across tile sizes.
- **Tests passing on RTX 3090 (`QWEN3_TTS_DIR` set):** `cuda --test qwen3_tts_cuda` (4/4 + 5 ignored micro-benchmarks: kernel parity incl. HMMA gemm/conv/conv_t_oa, tiled conv/gemm, sampler semantics, live model parity vs CPU oracle), `lunatic-tts --test cuda_live` (3/3: device enumeration, deterministic synthesis + prefix reuse, greedy CUDA-vs-CPU audio match), plus the CLI `catalog`/`probe` unit tests (72/72).
- **Checked and left as-is (measured, no net gain):** fusing residual-add+RMSNorm into the decode GEMVs via a last-block atomic epilogue (neutral: last-block epilogue tail + fence/atomic ≈ separate 2.8 µs kernel), wider-lane GEMV variants (8-code Q8 / 16-half F16: within ±10%), a 1-barrier double-buffered sampler rewrite (30 vs 25 µs at `top_k=25` — extra per-thread merge work exceeds the saved barrier), and a Q8 `tile32` prefill heuristic without vectorized staging.

*Validated on `0.6B-CustomVoice` (this host). `Base` uses the same CUDA engine with the CPU FP32 X-vector encoder and `xvec_speaker` prefill; `1.7B` uses the same kernels with the `small_to_mtp_projection` path and 2048-wide Talker hidden — both are unmeasured here.*


## Verified on RTX 4090 (`sm_89`)

`perf_tts`, `--chunk-frames 4`, warm `.ttsc`, 5 runs (`3` for 1.7B): `0.6B q8_0` TTFA **20.3 ms**, `"Hello there."` `27` frames in **114.0 ms** (`RTF 0.053`, `18.95×`, `236.9 fps`), long sentence `81` frames in **334.4 ms** (`RTF 0.052`, `19.38×`); `0.6B f16` `RTF 0.070–0.071` (`14.1×`, TTFA `23.8 ms`); `1.7B q8_0` `RTF 0.068–0.075` (`13.4–14.8×`, TTFA `28.5 ms`); `1.7B f16` `RTF 0.103` (`9.69×`, TTFA `33.5 ms`). `perf_tts --asr-model cohere-transcribe-2.0-nano` round-trips **exactly** for both 0.6B and 1.7B (`The quick brown fox jumps over the lazy dog.`); peak RSS `3.18 GiB` (0.6B) and `3.93–6.17 GiB` (1.7B). `qwen3_tts_cuda` 4/4 and `lunatic-tts cuda_live` 3/3 pass on `sm_89`. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
