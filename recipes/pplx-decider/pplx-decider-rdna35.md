# Perplexity Decider v1.3 / Flash v1.3 and Nemotron-3.5-Decision-8B on AMD Strix Point

Verified 2026-12-31 on an AMD Ryzen AI 9 HX 370 (Radeon 890M, RADV STRIX1, Mesa 26.3.1, Vulkan
1.4.363, Linux 7.3.10, 60.43 GiB UMA / 36.29 GiB GPU heap) with `--features vulkan`, single
instance, `/dev/shm` free. This covers the pure decision model families that were added/verified on
Intel Arc B390:

- `pplx-decider-v4` (`pplx-decider-flash-v1.3` 5B, `pplx-decider-v1.3` 27B): hybrid causal-GDN +
  non-causal `hd=256` bidirectional full-attention, 255-way readout, protocol v4 (`noul` / `choice` /
  `score` / `locate`), optional 1.6 MP `qwen3vl_merger` vision.
- `Nemotron-3.5-Decision-8B` (`mistral3`): GGUF or direct HF safetensors (`BF16` / `NVFP4`).

Both Vulkan engines run their dense projections on the int8 cooperative-matrix GEMMs:
Intel Xe uses `gemm_kq_xmx` (token-tile-major), AMD RDNA 3/3.5 uses `gemm_kq_wmma` (row-major — its
non-swap path keeps the GRP=2 L2 swizzle), with per-32-block Q8 activations (`VIT_OP_QUANT_Q8`) and
`LUNATIC_DECIDER_INT8=0` to opt out.

On AMD RDNA 3/3.5 the engines additionally repack eligible dense weights at load into per-128-block
int8 codes + f32 scales for `gemm_decider_i8_128.comp` (4 k32 sub-blocks accumulated in int32 WMMA
and scaled once per 128; activations quantized per 128 by `ND_OP_QUANT_Q8_128`; directions with
unconverted weights keep the original GEMM). Q8_0 weights repack at the same 1 byte/weight and are
always eligible; Q4_K/Q5_K/Q6_K/IQ4_XS expand to 1 byte/weight and are converted only for
`k <= 12,288` (Nemotron-3.5-Decision-8B FFN-down `k = 14,336` keeps the packed on-the-fly kernel,
where the expansion would cost more than the epilogue saves). The path is automatic on RDNA when the
repacked `blk.*` weights fit the GPU heap with 1 GiB headroom (`LUNATIC_DECIDER_B256=0` opts out;
`LUNATIC_DECIDER_INT8=0` still disables all int8 paths). It adds ~0.8–1.7 s to `serve` startup and
~1.7 GiB extra GPU memory for sub-8-bit checkpoints on these models. F16 fallbacks use `qwen4_mm`
with `SWAP_GRID` on both vendors (`LUNATIC_DECIDER_SWAP=0` opts out).

## 1. Checkpoints

The Perplexity HF repositories are private; public GGUF conversions of Decider Flash v1.3 carry the
same protocol v4 metadata (`qwen35.decision.type`, `qwen35.attention.causal=false`, fused
`attn_qkv_gate` / `ssm_beta_alpha`, expanded `output.weight` readout rows):

```bash
mkdir -p models/pplx-decider-flash-v1.3/q8 models/nemotron-decision-hf/nvfp4
curl -fL -o models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-IQ4_XS.gguf \
  "https://huggingface.co/strangelab/pplx-decider-flash-v1.3-IQ4_XS-GGUF/resolve/main/pplx-decider-flash-v1.3-IQ4_XS.gguf"
curl -fL -o models/pplx-decider-flash-v1.3/mmproj-pplx-decider-flash-v1.3-BF16.gguf \
  "https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF/resolve/main/mmproj-pplx-decider-flash-v1.3-BF16.gguf"
curl -fL -o models/pplx-decider-flash-v1.3/q8/pplx-decider-flash-v1.3-Q8_0.gguf \
  "https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF/resolve/main/pplx-decider-flash-v1.3-Q8_0.gguf"
cp models/pplx-decider-flash-v1.3/mmproj-pplx-decider-flash-v1.3-BF16.gguf models/pplx-decider-flash-v1.3/q8/
curl -fL -o models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf \
  "https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF/resolve/main/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf"
# optional HF NVFP4 directory (imports once into .lunatic-nemotron-decision-v1-native.{gguf,qsc})
for f in config.json model.safetensors tokenizer.json; do
  curl -fL -o "models/nemotron-decision-hf/nvfp4/$f" \
    "https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/resolve/main/$f"
done
```

- `strangelab/pplx-decider-flash-v1.3-IQ4_XS-GGUF`: plain IQ4_XS (2.91 GB), same fused layout;
  `qwen35.decision.type = "pplx-decider"`, `output.weight` Q6_K.
- `vblanco/pplx-decider-flash-v1.3-GGUF`: BF16 / Q8_0 (5.16 GB, recommended) / Q6_K, plus
  `mmproj-pplx-decider-flash-v1.3-BF16.gguf` (676 MB, 65,536..1,638,400 pixels).
- `ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`: Q4_K_M (5.77 GB); `lunatic-local info` reports
  5.21 GiB at `--ctx 4096`.
- `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`: `model.safetensors` 7.09 GB + `config.json` +
  `tokenizer.json`; first `serve` imports it into `.lunatic-nemotron-decision-v1-native.{gguf,qsc}`
  (2.15 + 5.05 GB).
- The `pplx-decider-v1.3` 27B checkpoint (`ConjunctionCreature/pplx-decider-v1.3-GGUF`, int4
  20.5 GB) was not downloaded; it uses the same engine path (64 layers, hidden 5120, ff 17408).
- MACaQ-format GGUF files require the MACaQ runtime transforms (upstream non-goal); plain GGUF
  quants (BF16 / Q8_0 / Q6_K / Q4_K_M / IQ4_XS) are supported.

## 2. Serve and query

```bash
./target/release/lunatic-local info models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf --ctx 4096
./target/release/lunatic-local serve models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 18110 --ctx 4096
# or the HF NVFP4 dir:
./target/release/lunatic-local serve models/nemotron-decision-hf/nvfp4 --quant native \
  --host 127.0.0.1 --port 18110 --ctx 4096

./target/release/lunatic-local info models/pplx-decider-flash-v1.3/q8/pplx-decider-flash-v1.3-Q8_0.gguf --ctx 4096
./target/release/lunatic-local serve models/pplx-decider-flash-v1.3/q8/pplx-decider-flash-v1.3-Q8_0.gguf \
  --host 127.0.0.1 --port 18111 --ctx 4096
```

`GET /v1/models` reports `surfaces: ["decisions", "systemone"]`; chat/generation endpoints return HTTP
400 (`this model is a decision-only model; use /v1/decisions or /v1/systemone`). Both `/v1/systemone`
(presence-weighted JSON schema, JSON-array batches `[req1, req2]`) and `/v1/decisions` (OpenAI
Decisions items, including `input_image` on pplx-decider) work on both models.

For vision on `pplx-decider-v4`: PNG/JPEG 280..=1568 px with `TypeSafe-Danger-Zone-Images: true`
and `"images": ["data:image/jpeg;base64,..."]` (JSON) or multipart; `"state": null` is allowed for
image-only questions; `--max-pixels <N>` / `LUNATIC_MAX_PIXELS` caps the ViT input (max 1,638,400).
The sibling/`--mmproj` projector loads lazily; the 24-layer `Qwen3Vl` ViT (`proj_dim=2560`) encodes
through the Vulkan vision stack. Default question mode is `separate` (reordering questions gives
identical answers), or `LUNATIC_PPLX_DECIDER_MODE=isolated` for a shared sequence.

## 3. Measured on Radeon 890M

Warm medians unless noted. The Ryzen AI 9 HX 370 APU clocks fluctuate ~1.3x between runs; A/B pairs
use the same boot/config.

### Nemotron-3.5-Decision-8B (`mistral3`, Vulkan)

`/v1/systemone`; default `state_sees_own_question` layout. Reference (Intel non-int8) values from
[`../nemotron-3.5/nemotron-3.5-arc-b390.md`](../nemotron-3.5/nemotron-3.5-arc-b390.md):
4-question request (`587` input tokens): `dup 0.998801`, `outage 0.999136`, `owner billing 0.998620`,
`urgency high 0.982658`; warm latency `877 ms` with `LUNATIC_DECIDER_INT8=0` (Xe) / measured `1,981 ms`
on Radeon 890M.

| Request | Input tokens | Default (`b256` int8 + `SWAP_GRID`) | `LUNATIC_DECIDER_INT8=0` (F16 + `SWAP_GRID`) | Speedup |
|---|---:|---:|---:|---:|
| 4 questions (`duplicate` / `owner` / `outage` / `urgency`) | 587 | **1,096 ms** | 1,981 ms | 1.81× |
| `long536` single `noul` | 446 | **837 ms** | 1,146 ms | 1.37× |
| 1,146-token state, single `noul` | 1,146 | **2,553 ms** | 5,139 ms | 2.01× |
| HF `NVFP4` dir (`--quant native`), 4 questions | 599 | **1,889 ms** | (no int8 format; stays F16 `qwen4_mm`) | — |

- `serve` load time on the cached Q4_K_M `.qsc`: **1.17 s** with `LUNATIC_DECIDER_B256=0` → **2.89 s**
  with the default (in-memory per-128 repack of the eligible tensors; +~1.7 GiB GPU memory). The
  conversion is not cached on disk yet.
- Answers track the Intel non-int8 reference within ~1 probability point: default `duplicate 0.998804`,
  `owner billing 0.998641`, `outage 0.999115`, `urgency high ~0.973` (same winners); HF NVFP4:
  `duplicate 0.998891`, `outage 0.999203`, `owner billing 0.998179`.
- Real-checkpoint GPU-vs-CPU parity test (Q4_K_M file re-quantised to Q8_0 in memory):
  `NEMOTRON_DECISION_GGUF=<gguf> cargo test --release --locked --features vulkan -p model --test nemotron_decision nemotron_decision_real_8b_gpu_vs_cpu_parity -- --ignored --nocapture`
  gives **`cos=0.999991 mad=0.077622`** with the default `b256` path (vs `cos=1.000000 mad=0.029489`
  with `LUNATIC_DECIDER_INT8=0`), same argmax; Q=1 vs Q=3 exact batch invariance (`<= 1e-6`) is kept.
- HF NVFP4 vs GGUF Q4_K_M on the same questions agree within quantization noise.

### Perplexity Decider Flash v1.3 (`pplx-decider-v4`, Vulkan)

3-question short request (one `noul`, one `choice`, one `score` over a short state) and a
1,151-token state with one `noul` question, `--ctx 4096`, default `separate` mode:

| Checkpoint | Mode | Short 3-question | 1,151-token state, 1 question |
|---|---|---:|---:|
| `Q8_0` (5.16 GB) | default (`b256` int8 + `SWAP_GRID`) | **287.9 ms** | **1,140.7 ms** |
| `Q8_0` | `LUNATIC_DECIDER_INT8=0` (F16 + `SWAP_GRID`) | 430.7 ms | 1,578.4 ms |
| `IQ4_XS` (2.91 GB) | default (`b256` int8 + `SWAP_GRID`) | **289.5 ms** | **1,138.4 ms** |
| `IQ4_XS` | `LUNATIC_DECIDER_INT8=0` (F16 + `SWAP_GRID`) | 385.3 ms | 1,516.9 ms |
| `IQ4_XS` | `LUNATIC_DECIDER_INT8=0 LUNATIC_DECIDER_SWAP=0` (pre-`SWAP_GRID` baseline) | 715.9 ms | 1,600.1 ms |

- `serve` load time (cached `.qsc`): Q8_0 **2.54 s** → **3.30 s** with `b256`; IQ4_XS **2.23 s** →
  **3.41 s** (Q8_0 repacks in ~0.8 s via the direct F16-scale/code path; IQ4_XS/Q5K dequants on CPU).
- `SWAP_GRID` on `qwen4_mm` is the largest RDNA win on the F16 fallback (IQ4_XS short 3-question
  `715.9 → 385.3 ms`, ~1.9×); int8 WMMA + `b256` adds a further 12–19% end-to-end on Q8_0/IQ4_XS.
  `LUNATIC_DECIDER_SWAP` only affects the F16 `qwen4_mm` path on RDNA; `gemm_kq_wmma` /
  `gemm_decider_i8_128` stay row-major by default (faster than their swap grids on this GPU).
- `isolated` mode (Q8_0, 3 questions, 173 input tokens): **221 ms**.
- Long state: Q8_0 3,013 tokens takes **3,297 ms** (was 4,304 ms); no device reset.
- Vision (`mmproj-pplx-decider-flash-v1.3-BF16.gguf`, 1448×1100 = 1.59 MP, one `noul` question over
  `state: "Describe this image."`): Q8_0 cold **3,223 ms** (incl. lazy ViT load), warm **1,682 ms**,
  `input_tokens: 1605`, same answer (`is_newspaper 0.001930`).
- Probability shift from `b256` (vs old per-32 int8): Q8_0 short `billing 0.5657 → 0.5629`,
  `dup 0.6871 → 0.6829`; IQ4_XS `billing 0.6588 → 0.6715`, `dup 0.6463 → 0.6402` (same top answers);
  use `LUNATIC_DECIDER_B256=0` for the old path or `LUNATIC_DECIDER_INT8=0` for exact F16 numerics.
- `/v1/decisions` Q8_0 2-question request (209 tokens): **241.9 ms** (pre-`b256`; JSON-array and
  order-invariance paths verified after the change). `/v1/systemone` JSON-array batches and
  isolated/default top choices agree.

Other decision-capable models' `/v1/decisions` and `/v1/systemone` on Radeon 890M are covered by
their RDNA 3.5 recipes (`qwen35-qwen36-rdna35.md`, `qwen4-35b-a3b-rdna35.md`,
`muse-glimmer-1.5-rdna35.md`, `flint-v1.1-rdna35.md`, `inkling-2-mini-rdna35.md`, and the AMD
section of `dory2-4b-apple-silicon.md`); Qwen4-35B-A3B `UD-IQ4_XS` was re-checked here with
`--no-draft` and `mmproj-F16`: `/v1/systemone` (3 questions, 336 input tokens) 411 ms warm and
`/v1/decisions` (2 questions) 653 ms.

### Dense GEMM A/B (kernel level)

`cargo test --release --locked -p kernels --test gemm_kq_q8 decider_dense_gemm_bench -- --ignored --nocapture --test-threads=1`
on Radeon 890M (Q8_0 for pplx shapes, Q4_K for Nemotron shapes). The bench measures F16 `qwen4_mm`
with `SWAP_GRID` vs the int8 cooperative-matrix GEMM (`gemm_kq_wmma`, row-major) — `n = 288` tokens,
mean of interleaved runs:

| Shape (`m × k × n`) | F16 `qwen4_mm` (swap) | int8 `gemm_kq_wmma` | Speedup |
|---|---:|---:|---:|
| `flash-q` 8192×2560×288 | 2.12 ms | **1.58 ms** | 1.34× |
| `flash-qkv_gate` 12288×2560×288 | 3.12 ms | **2.37 ms** | 1.32× |
| `flash-ff-gate/up` 9216×2560×288 | 2.37 ms | **1.85 ms** | 1.28× |
| `flash-ff-down` 2560×9216×288 | 2.79 ms | 2.87 ms | 0.97× |
| `flash-qkv_gate-700` 12288×2560×700 | 8.63 ms | **4.84 ms** | 1.78× |
| `flash-ff-down-700` 2560×9216×700 | 5.53 ms | 5.54 ms | 1.00× |
| `ned8b-q` 4096×4096×288 | 1.94 ms | **1.74 ms** | 1.11× |
| `ned8b-ff-gate/up` 14336×4096×288 | 5.57 ms | **4.28 ms** | 1.30× |
| `ned8b-ff-down` 4096×14336×288 | 7.77 ms | **4.61 ms** | 1.69× |
| `ned8b-ff-down-700` 4096×14336×700 | 17.75 ms | **9.69 ms** | 1.83× |

F16 `qwen4_mm` row-major (no `SWAP_GRID`) is 2–4× slower on these shapes (e.g. `flash-q`
6.47 → 2.20 ms with swap), which is why `LUNATIC_DECIDER_SWAP` must stay enabled on RDNA.

## 4. AMD Strix watchdog timeout fix

Before this support, both decision engines submitted the entire multi-layer graph (34 layers for
Nemotron-3.5-Decision-8B, 32 for pplx-decider-flash) as one Vulkan command buffer. On Radeon 890M
the full 34-layer forward takes ~1.9 s at 256 tokens and >2 s at **257+ tokens**, crossing amdgpu's
default 2 s compute ring timeout:

```
amdgpu 0000:c5:00.0: ring comp_1.0.1 timeout, signaled seq=...
radv/amdgpu: The CS has been cancelled because the context is lost. This context is guilty of a hard recovery.
```

The timed-out submission leaves the readback buffer stale/zero (`noul = 0.5`), and the next request
fails with `vulkan: The logical device has been lost`. On Intel Arc the 5 s job timeout masked this
for short prompts; on Radeon 890M the cutoff is exactly `n_tok > 256` (256 returns 0.9987, 257 returns
0.5 / wedges).

Both engines now split the dispatch list into watchdog-sized chain submissions
(`gpu.record_chain(&items, batch)` / `gpu.submit_chain(&chain)`, with a continuation barrier on every
chunk) using a token-scaled batch:

```text
batch = clamp(32 * 1024 / n_tok, 16, 128)
```

`PplxDeciderGpu` already chunked on Linux (128-item `run_items` chunks); it now also uses the
token-scaled `record_chain` path in both `eval_readouts` and `eval_locate_hidden`, so 3K-token and
1.59 MP vision requests stay under the 2 s watchdog. `NemotronDecisionGpu` caches its recorded
`RecordedChain` per `(n_tok, max_q_tiles, n_segs, n_ro)` key; `submit_chain` adds an explicit
continuation memory barrier between chunks so results match a single submission.

Verified on Radeon 890M: Nemotron-3.5-Decision-8B `/v1/systemone` now completes at 1,146 tokens
(2.55 s with `b256`; 5.1 s with `INT8=0`), 2,896 tokens (10.9 s pre-`b256`) and the full 4-question
587-token request; pplx-decider-flash completes up to 3,013 tokens (3.30 s with `b256`) with
deterministic repeated answers. In addition, `pipe_nd_op`/`pipe_nd_attn` now use the driver's native
Wave64 subgroup on RDNA 3/3.5 instead of forcing Wave32 (the kernels' 32-lane `warp_sum`
reductions remain valid per half-wave), worth ~2–5% end-to-end.

## 5. Tests

```bash
cargo test --release --locked --features vulkan -p model --test pplx_decider -- --test-threads=1        # 9 passed
cargo test --release --locked --features vulkan -p model --test pplx_locate -- --test-threads=1         # 5 passed, 1 ignored
cargo test --release --locked --features vulkan -p model --test nemotron_decision -- --test-threads=1   # 5 passed, 1 ignored
cargo test --release --locked --features vulkan -p serve --test pplx_decider_serve -- --test-threads=1  # 2 passed
NEMOTRON_DECISION_GGUF=$PWD/models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf \
  cargo test --release --locked --features vulkan -p model --test nemotron_decision \
  nemotron_decision_real_8b_gpu_vs_cpu_parity -- --ignored --nocapture --test-threads=1
```

All synthetic GPU-vs-CPU parity tests pass on Radeon 890M, including
`pplx_decider_gpu_int8_gemm_matches_cpu_and_order_invariance` (Q8_0 synthetic weights, `n_tok >= 64`,
asserts the int8 cooperative-matrix path is active, max_err `0.0186` with `b256` vs `0.0119` with
`LUNATIC_DECIDER_B256=0`, checks reversed-order invariance) and
`nemotron_decision_multi_quant_and_layouts_gpu_vs_cpu` (F16/BF16/Q8_0/Q4K/Q6K/IQ4_XS/NVFP4 across all
three attention layouts; the RDNA `b256` tolerance is `cos > 0.995, mad < 0.8`, tighter `0.9995/0.15`
with `LUNATIC_DECIDER_B256=0`). Both engines' `LUNATIC_DECIDER_INT8=0`, `LUNATIC_DECIDER_B256=0` and
`LUNATIC_DECIDER_SWAP=0` switches are wired for RDNA too.

## 6. Limits

- Single slot, `--tp 1`, Vulkan/Metal only; CUDA engines for these pure decision models are not
  implemented (`pplx-decider-v4`) / have their own implementation (`Nemotron-3.5-Decision-8B`).
- The int8 W8A8 + `b256` paths shift probabilities by up to ~2 points versus F16 (same top answers
  in every tested prompt); use `LUNATIC_DECIDER_B256=0` to revert to the per-32 int8 path, or
  `LUNATIC_DECIDER_INT8=0` for F16 numerics (the F16 path still uses `qwen4_mm` `SWAP_GRID`).
- `b256` repacks eligible weights at every startup (not cached on disk): +0.8–1.7 s load time on these
  models and +~1.7 GiB GPU memory for sub-8-bit checkpoints. `LUNATIC_DECIDER_B256=0` disables it.
  On RDNA with a `pplx-decider-v4` locate adapter configured, `serve` automatically disables `b256`
  (`new_with_b256(..., locate.is_none())`) because the locate path uses the F16 pipes.
- Real `locate-span` adapter weights are not publicly redistributable; only synthetic tests cover
  Locate on this machine.
- The 27B `pplx-decider-v1.3` real checkpoint was not downloaded here; it is the same Vulkan engine
  (`layers=64 hidden=5120 ff=17408 hd=256`).
- MACaQ-format GGUF files require the MACaQ runtime transforms (upstream non-goal); plain GGUF
  quants (BF16 / Q8_0 / Q6_K / Q4_K_M / IQ4_XS) are supported.
