# Arc B390 decision engines: Xe int8 XMX dense GEMMs, proxy mode, and the Xe job-watchdog chain fix (2027-01-01)

## Intent

`pplx-decider-v4` (`PplxDeciderGpu`) and `Nemotron-3.5-Decision-8B` (`NemotronDecisionGpu`) ran their
dense projections through the F16 `qwen4_mm` kernel on Linux Vulkan, even though Intel Arc Xe2/Xe3
has the int8 XMX paths (`gemm_kq_xmx`, `gemm_kq_q6k_xmx`) already used by prefill, and neither had
been verified end-to-end in `lunatic-local proxy` on this machine. Goal: move the decision GEMMs onto
int8 XMX where it wins, verify both model families in proxy mode with real checkpoints, and record
the numbers, decisions, rejected alternatives (the occasional `The logical device has been lost`
turned out to be a real watchdog bug) and follow-up risks.

PRs: #441 (int8 XMX dense GEMMs in both engines), #449 (`record_chain` watchdog fix + proxy-mode
verification docs). Recipes: [`recipes/pplx-decider/pplx-decider-arc-b390.md`](../../../recipes/pplx-decider/pplx-decider-arc-b390.md),
[`recipes/nemotron-3.5/nemotron-3.5-arc-b390.md`](../../../recipes/nemotron-3.5/nemotron-3.5-arc-b390.md),
[`recipes/proxy/README.md`](../../../recipes/proxy/README.md).

## Diagnosis (measured on Arc B390)

Hardware: Core Ultra X7 358H / Arc B390 (Xe3), 23.16 GiB Vulkan heap, `f16_m == 8`, int8 XMX
`8×16×32 S8→S32` (`coop_mat_i8_xmx`), 102 GB/s DRAM, GPU `power_profile` = `power_saving`
(900–2500 MHz; absolute timings swing ~3×, all A/B below are paired/alternating).

1. **Dense GEMMs were on the F16 tile.** Both engines called `pipe_q4_mm_acc_grid` (64×64, F16
   activations, `SWAP_GRID` on Xe). The existing `gemm_kq_xmx` int8 tile takes per-32-block Q8
   activations (`VIT_OP_QUANT_Q8`) and already backed Qwen3.5 dense prefill (#433). Isolated kernel
   A/B at the decision shapes (`decider_dense_gemm_bench`, `crates/kernels/tests/gemm_kq_q8.rs`,
   n = 288 / 700): 1.27–2.60× at n=288 and 1.33–1.68× at n=700 on the pplx Flash shapes
   (`8192×2560×288 q` 2.49 → 0.96 ms, `12288×2560 qkv_gate` 1.82 → 1.31, `9216×2560` FF gate/up
   1.30 → 1.03, `2560×9216` FF down 1.64 → 1.05), and 1.36–1.66× on the Nemotron-8B Q4_K shapes
   (the t128 variant was slower at these token counts).
2. **IQ4_XS F16 was slow.** On the unmodified path `IQ4_XS` was ~1.7× slower than `Q8_0` at the same
   prompts (3-question 376 vs 220 ms); int8 brings both to ~190 ms.
3. **Proxy mode worked, with two limits found:**
   - `pplx` `/v1/systemone` JSON-array batches (`[req1, req2]`) pass through (200, 237–346 ms for 2);
     **Nemotron rejects array bodies upstream** (`400 {"detail":"request body must be a JSON object"}`)
     — array batching is a `pplx-decider-v4` feature.
   - With no `default_model` and several decision models, an omitted selector on `/v1/systemone`
     returns `400 multiple models support this endpoint` and `/props` returns only
     `{"models_autoload":true}`. With `default_model` set, `/props`, `/v1/models/default` and omitted
     selectors resolve to it; an omitted `/v1/chat/completions` still picks the sole `Text`-kind model.
4. **Sporadic `The logical device has been lost` (HTTP 500) on a freshly switched child (~1–2 % of
   first requests), and deterministic on long contexts.** Xe kernel log showed `Timedout job` for the
   child PID. Reproduced deterministically with a Nemotron state sized by token count:
   729 / 1,028 / 1,329-token states returned OK in 1.7 / 3.0 / 4.6 s; a **1,628-token** state returned
   HTTP 500 at 5.4 s. Also reproduced with `LUNATIC_DECIDER_INT8=0` (6,000 chars: 3.5 s vs 3.0 s
   int8), and a `Timedout job` log exists for 17:02, before any int8 code was built — **pre-existing**.
   Root cause: `NdWorkspace::submit` recorded the whole 34-layer forward (546 dispatches on the int8
   path) into one command buffer and submitted it as **one GPU job**; the Xe job watchdog kills any
   single submission over ~5 s, and the `power_saving` iGPU can make a whole forward exceed that.
   `PplxDeciderGpu` never hit it because on Vulkan it already submits `items.chunks(128)` via
   `run_items`.
5. Minor proxy/protocol observations: cold `/props` reports `modalities.vision:false` even for a pplx
   model with a sibling `mmproj` (`/v1/models` correctly advertises `vision:true`; live `/props` uses
   the child); JSON `"images"` on `/v1/systemone` are accepted without
   `TypeSafe-Danger-Zone-Images: true` for plain `noul`/`choice` questions (only `assets`/`box`
   enforce the header, despite the blanket doc wording).

## Decisions

1. **Both engines use int8 XMX dense GEMMs** for `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` weights with
   `k % 256 == 0` (`LUNATIC_DECIDER_INT8=0` opts out; macOS NAX, RDNA WMMA and the Nemotron HF NVFP4
   dir keep their existing paths).
   - `VIT_OP_QUANT_Q8` steps are emitted after each RMSNorm / attn-gate / GDN-gate / SwiGLU; the two
     packed-F16-output pplx GDN projections (`qkv_gate` / `gate`) write F32 to a scratch and pack via
     `PF_OP_F32_TO_F16`.
   - `PplxDeciderGpu` switches at `n_tok >= 64` (below that F16 wins and avoids the quant steps).
   - `NemotronDecisionGpu` uses the int8 path for every batch size: the 64×64 tile and each output's
     k-loop are independent of `n_tok`, so the documented exact Q=1 vs Q=3 batch invariance
     (`<= 1e-6`) still holds; a `n_tok` threshold would break it.
   - t64 tile (not t128); token-tile-major grid (`PcGemm.pad = 1` when `n_tok > 64` for pplx, always
     on Xe for Nemotron).
2. **Nemotron submits a `record_chain` of 32-dispatch chunks** (`gpu.record_chain(&items, 32)` +
   `submit_chain` in `NdWorkspace::submit`): one queue submit per chunk with a continuation barrier
   (18 chunks for 546 steps), keeping every GPU job far below the ~5 s watchdog. 1,628- and
   2,228-token states now succeed (6.5–6.7 s and 11.3–11.7 s); warm short requests are unchanged
   (~440 ms).
3. **W8A8 tolerances on Xe int8 formats** are relaxed in the tests (`cos > 0.9995, mad < 0.15` vs the
   F32 CPU oracle; strict thresholds stay when `LUNATIC_DECIDER_INT8=0`), and a synthetic Q8_0 pplx
   test asserts the int8 path is active, matches CPU (`max_err 0.012`) and is exactly order-invariant.
4. **Proxy guidance documented** (`recipes/proxy/README.md`): one group per decision model in a
   shared `exclusive_pool` on this 23 GiB heap, set `default_model` for agents that omit selectors,
   array batches are pplx-only.

## Rejected

- **t128 XMX tile for the decision shapes**: slower than t64 at n = 288 / 700 (bench above), so t64.
- **A `n_tok` threshold in the Nemotron int8 path**: would make Q=1 and Q=N use different kernels and
  break the exact batch-invariance guarantee.
- **Auto-restarting a child that returns device-lost 500 in the proxy**: deferred. The root trigger
  for the observed resets is fixed by chunked submissions; the proxy still treats a 500 as an
  application error (a broken child stays routed until another model is requested). Noted as a
  remaining risk rather than adding state-machine work.
- **Int8 XMX for NVFP4 weights**: `gemm_kq_xmx` has no NVFP4 format (dequant is a per-16-block E4M3
  scale + LUT, memory-bound); the HF NVFP4 dir stays on `qwen4_mm`.
- **Enabling `robustBufferAccess` or auditing other engines' giant submissions**: out of scope here.

## Measurements

### Paired A–B–A–B `/v1/systemone` (`--ctx 4096`, 2 alternating server pairs, 4 requests/point)

| Model | Prompt | `LUNATIC_DECIDER_INT8=0` | default | speedup |
|---|---|---:|---:|---:|
| pplx Flash `Q8_0` | tiny 1-Q (68 tok) | 89 ms | **68 ms** | 1.31× |
| pplx Flash `Q8_0` | short 3-Q `separate` (288 tok) | 220 ms | **188 ms** | 1.17× |
| pplx Flash `Q8_0` | 438-token state, 1-Q | 352 ms | **313 ms** | 1.12× |
| pplx Flash `IQ4_XS` | tiny 1-Q | 151 ms | **73 ms** | 2.08× |
| pplx Flash `IQ4_XS` | short 3-Q | 376 ms | **192 ms** | 1.96× |
| pplx Flash `IQ4_XS` | 438-token state, 1-Q | 553 ms | **311 ms** | 1.78× |
| Nemotron Decision 8B `Q4_K_M` | tiny 1-Q (127 tok) | 243 ms | **173 ms** | 1.40× |
| Nemotron Decision 8B `Q4_K_M` | short 3-Q | 877 ms | **681 ms** | 1.29× |
| Nemotron Decision 8B `Q4_K_M` | 506-token state, 1-Q | 1,253 ms | **1,019 ms** | 1.23× |

- Isolated kernel A/B (t64 vs F16 `qwen4_mm` 64×64): pplx shapes `q` 2.60×, `qkv_gate` 1.39×,
  FF gate/up 1.27×, FF down 1.56× at n=288 (1.33–1.68× at n=700); Nemotron-8B shapes 1.50× (`q`),
  1.59× (FF gate/up), 1.36–1.66× (FF down).
- W8A8 shifts probabilities ≤2 points, same top answers in every tested prompt: pplx 3-Q `team=support`
  `0.999262 → 0.999268`, `urgent` `0.485 → 0.507`, `frustration` `1.434 → 1.423`; Nemotron 3-Q
  `team=support` `0.998509 → 0.998487`, `urgent` `0.126 → 0.106`, `frustration` `1.538 → 1.551`.
- Real 8B GPU-vs-CPU parity (`nemotron_decision_real_8b_gpu_vs_cpu_parity`): `cos=0.999999 mad=0.074`
  with int8 vs `cos=1.000000 mad=0.029469` with `LUNATIC_DECIDER_INT8=0`, same argmax.

### Watchdog fix (Nemotron, `--ctx 4096`)

| state tokens | before (`record_items` single submit) | after (`record_chain` 32) |
|---:|---|---|
| 729 | 1.7 s | — |
| 1,028 | 3.0 s (int8) / 3.5 s (`INT8=0`) | — |
| 1,329 | 4.6 s | — |
| 1,628 | **HTTP 500 `logical device is lost` (5.4 s)** | **6.5–6.7 s** |
| 2,228 | (exceeds watchdog) | **11.3–11.7 s** |
| warm 127-tok request | 423–440 ms | 423–440 ms (unchanged) |

Post-fix switch stress: 60 requests alternating two Nemotron groups (`exclusive_pool`) 0 failures;
pre-fix the same pattern hit 0–2 failures per ~40–90 fresh requests, and `Timedout job` logs in the
Xe kernel log matched every failure.

### Proxy mode on Arc B390 (`lunatic-local proxy`, group per model in `exclusive_pool: big`)

| Check | Result |
|---|---|
| `proxy <yaml> --check` | accepts pplx IQ4_XS/Q8_0 GGUF, Nemotron Q4_K_M GGUF, Nemotron NVFP4 HF dir (`--quant native`), `hy-mt3` chat; reports `decision`/`text` kinds |
| cold `/v1/models` | `surfaces: ["decisions","systemone"]`; `vision` true (pplx, sibling `mmproj`) / false (Nemotron); `locate: false`; `n_ctx_train` 262144 (pplx) / 131072 (Nemotron) |
| switch latency | stop 0.08–0.14 s; cold load 2.4–2.9 s (pplx, includes `mmproj` load) / 1.0–1.7 s (Nemotron) |
| warm `/v1/systemone` 3-Q | pplx IQ4_XS 197 ms, pplx Q8_0 205 ms; Nemotron Q4_K_M ~440–660 ms; Nemotron NVFP4 HF 854 ms |
| `/v1/decisions` | 200 (`pplx` 171 ms; Nemotron 1.4 s cold) |
| vision via proxy (pplx, JSON base64 640×488 NYT) | 200, 613 prompt tokens, 3.3 s, `newspaper 0.9915`, `headline 0.9936` |
| `/v1/systemone` array batch ×2 | pplx 200 in 237–346 ms; conflicting models in array → `400 conflicting model selectors in batch array`; Nemotron → upstream `400 request body must be a JSON object` |
| `default_model` | `/props` and `/v1/models/default` resolve to it; omitted `/v1/systemone` 200; omitted chat → sole text-kind model (`hy-mt3` 200) |
| wrong surface (chat on decision model) | `400 model '...' does not support this endpoint`, resident group not evicted |
| live request + switch | pplx 438-token request (3.3 s) drained before the Nemotron switch; both 200 |
| long Nemotron through proxy | 2,228-token state 200 in 11.5 s (after the chain fix) |

## Remaining headroom

- Int8 `gemm_kq_xmx` at the decision shapes reaches ~12.5 TOPS int8 (~25 % of peak) and dense GEMMs
  are ~85 % of request GPU time; the remaining ~15 % (attention, GDN scan, norms, quantize steps,
  dispatch) has not been profiled further. No NVFP4 int8 XMX format exists; HF NVFP4 stays F16.
- Post-fix chunk count is fixed at 32 dispatches: generous headroom up to `--ctx 4096`, but a
  16K-token Nemotron state (~4.6 s per chunk at 8K, ~2× at 16K) would approach the 5 s watchdog again;
  an adaptive chunk count based on `n_tok` would be the next step if larger contexts are served.
- Proxy behavior when a child returns a 500 (e.g. a genuine GPU hang rather than the fixed watchdog
  trigger): the child stays loaded and keeps returning 500 until another model is requested; a proxy
  health-probe/restart on device-lost could be added.
- Cold `/props` still says `modalities.vision:false` for pplx-with-mmproj (cold template; `/v1/models`
  is correct); `/v1/systemone` JSON images are accepted without the header for non-box/non-asset
  questions, so the docs are stricter than the code.
- Nemotron `/v1/systemone` array batching is unsupported upstream; splitting arrays in the proxy for
  that engine would be proxy-side work with no `pplx-decider-v4` parity claim.

## Verification

```bash
# isolated kernel A/B (t64 / t128 vs F16 qwen4_mm at decision shapes)
cargo test --release --locked -p kernels --test gemm_kq_q8 decider_dense_gemm_bench -- --ignored --nocapture
# engines
cargo test --release --locked --features vulkan -p model --test pplx_decider        # 9 passed (incl. int8 XMX Q8_0 parity + order invariance, max_err 0.012)
cargo test --release --locked --features vulkan -p model --test nemotron_decision   # 5 passed, 1 ignored (incl. exact Q=1 vs Q=3 invariance)
cargo test --release --locked --features vulkan -p model --test pplx_locate --test all_engines_batch_parity
cargo test --release --locked --features vulkan -p serve --test pplx_decider_serve -- --test-threads=1
# real 8B GPU-vs-CPU parity (int8 default vs opt-out)
NEMOTRON_DECISION_GGUF=models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf \
  cargo test --release --locked --features vulkan -p model --test nemotron_decision \
  nemotron_decision_real_8b_gpu_vs_cpu_parity -- --ignored --nocapture
```

Proxy checks were run with ad-hoc `/tmp` scripts (config: one group per model + `exclusive_pool`,
same shape as `recipes/proxy/README.md`) and `lunatic-local proxy <yaml> --check`.

## Non-goals

- NVFP4 int8 XMX GEMM, RDNA WMMA enablement for the decision engines (untested on hardware here), or
  changes to macOS NAX paths.
- Proxy auto-restart on device-lost, multiplexing several decision models into one group, or proxy-side
  splitting of Nemotron array batches.
- `pplx-decider-v4` `locate-span` adapter weights (private) and the 27B pplx checkpoint (not
  downloaded; disk was 97 % full).
- Multipart `/v1/systemone` image requests through the proxy (JSON base64 path was verified).
- Auditing every Vulkan engine for other single-submission command buffers; `NdWorkspace` was the one
  observed failing.
