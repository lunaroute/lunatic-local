# Perplexity Decider v1.3 / Flash v1.3 and Nemotron-3.5-Decision-8B on Intel Arc B390

Verified 2027-01-01 on a Framework Laptop 13 Pro: Intel Core Ultra X7 358H (Arc B390 Xe3, 30.9 GiB
RAM, 23.16 GiB Vulkan heap, Mesa ANV Vulkan 1.4, Intel XMX), `--features vulkan`, single instance,
`/dev/shm` free. This covers the three pure decision model families added in #430 (plus the HF
safetensors support for Nemotron-3.5-Decision-8B):

- `pplx-decider-v4` (`pplx-decider-flash-v1.3` 5B, `pplx-decider-v1.3` 27B): hybrid causal-GDN +
  non-causal `hd=256` bidirectional full-attention, 255-way readout at `<|fim_suffix|>`, protocol
  v4 (`noul` / `choice` / `score` / `locate`), optional 1.6 MP `qwen3vl_merger` vision.
- `Nemotron-3.5-Decision-8B` (`mistral3`): GGUF or direct HF safetensors (`BF16` / `NVFP4`).

The engines are the same Vulkan shader stack as Metal (no Intel-specific shader was needed); on
Intel Xe their `qwen4_mm` dense projections now dispatch token-tile-major (`SWAP_GRID`, see
**Intel Xe tuning** below).

## 1. Checkpoints

Perplexity's HF repositories (`perplexity-ai/pplx-decider-v1.3`, `perplexity-ai/pplx-decider-flash-v1.3`)
are private, so real-weight verification here uses public GGUF conversions of Decider Flash v1.3
(protocol v4 metadata preserved: `qwen35.decision.type`, `qwen35.attention.causal=false`, fused
`attn_qkv_gate` / `ssm_beta_alpha`, expanded `output.weight` readout rows):

```bash
mkdir -p models/pplx-decider-flash-v1.3
curl -fL -o models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-Q8_0.gguf \
  "https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF/resolve/main/pplx-decider-flash-v1.3-Q8_0.gguf"
curl -fL -o models/pplx-decider-flash-v1.3/mmproj-pplx-decider-flash-v1.3-BF16.gguf \
  "https://huggingface.co/vblanco/pplx-decider-flash-v1.3-GGUF/resolve/main/mmproj-pplx-decider-flash-v1.3-BF16.gguf"
curl -fL -o models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-IQ4_XS.gguf \
  "https://huggingface.co/strangelab/pplx-decider-flash-v1.3-IQ4_XS-GGUF/resolve/main/pplx-decider-flash-v1.3-IQ4_XS.gguf"
```

- `vblanco/pplx-decider-flash-v1.3-GGUF`: BF16 (9.7 GB), Q8_0 (5.16 GB, recommended), Q6_K (4.0 GB),
  MACaQ IQ4_XS/IQ2_XS (need the MACaQ runtime, not supported — non-goal in the design spec), plus
  `mmproj-pplx-decider-flash-v1.3-BF16.gguf` (676 MB, 65,536..1,638,400 pixels). Fused
  `attn_qkv_gate` / `ssm_beta_alpha`; readout rows live in `output.weight` at the answer-code ids.
- `strangelab/pplx-decider-flash-v1.3-IQ4_XS-GGUF`: 2.91 GB plain IQ4_XS, same fused layout,
  `qwen35.decision.type = "pplx-decider"` (detected via `causal=false` + `pplx-decider*`), `output.weight` Q6_K.
- `ConjunctionCreature/pplx-decider-v1.3-GGUF` carries the 27B (`int4` 20.5 GB + `mmproj` 0.93 GB);
  it fits a 23 GiB heap on paper (`probe`: 16.8 GiB for the catalog Q4_1/IQ4_XS row) but was not
  downloaded on this 97 %-full disk — the 27B is the same engine and code path.
- Locate adapter: Perplexity's `locate-span/` folder (rank-64 LoRA + `SpanHead` v3) is only in the
  private repo and is not redistributed publicly. `serve --locate <dir>` (or a sibling `locate-span/`)
  attaches it lazily; without it `/v1/models` reports `capabilities.locate.supported=false` and a
  `"type": "locate"` question returns HTTP 400 (`locate questions are not supported by this model
  (no locate-span adapter configured)`). The Vulkan locate kernels (`ND_OP_LORA_ADD`,
  `pplx_lora_b_add`) pass their synthetic GPU-vs-CPU tests on Arc.
- Nemotron-3.5-Decision-8B: the existing `models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf`
  plus the `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` HF directory (7.09 GB `model.safetensors`
  + `config.json` + `tokenizer.json`) — first `serve` imports it once into
  `.lunatic-nemotron-decision-v1-native.{gguf,qsc}` (2.15 + 5.05 GB).

## 2. Serve and query

```bash
./target/release/lunatic-local info models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-Q8_0.gguf --ctx 4096
# pplx-decider-v4 (GGUF): ... layers=32 hidden=2560 ff=9216 heads=16/4 hd=256 ctx_limit=262144
#   codes=255 temp=1.330296 readout=output.weight rows | vision=true (sibling mmproj)
#   weights=3.54 GiB kv=0.00 GiB scratch=0.38 GiB total=3.91 GiB

./target/release/lunatic-local serve models/pplx-decider-flash-v1.3/pplx-decider-flash-v1.3-Q8_0.gguf \
  --host 127.0.0.1 --port 8095 --ctx 4096
# serving on ... (ctx 4096, vulkan (pplx-decider-v4), vision=mmproj)
```

`GET /v1/models` reports `surfaces: ["decisions", "systemone"]`, `vision: true`,
`capabilities: {decisions: true, vision: true, locate: false, ...}`. Chat/generation endpoints return
HTTP 400 (`this model is a decision-only model; use /v1/decisions or /v1/systemone`). Both
`/v1/systemone` (presence-weighted JSON schema) and `/v1/decisions` (OpenAI Decisions items) work,
including JSON-array `/v1/systemone` batches and `/v1/decisions` with `input_image`.

```bash
# protocol v4, three question types over one state
curl -fsS http://127.0.0.1:8095/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "default",
  "state": "My integration keeps failing with a 401 since we rotated our API key. Please help.",
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this request?",
             "criteria": {"billing": "Charges and refunds", "support": "Technical integration errors", "sales": "Questions about buying a product"}},
    "urgent": {"type": "noul", "instructions": "Is the customer blocked right now?"},
    "frustration": {"type": "score", "criteria": ["calm", "mildly annoyed", "frustrated", "angry"]}
  }
}'
# {"team": {"choice": "support", 0.999}, "urgent": {"noul": 0.485}, "frustration": {"score": 1.43, ...}}
```

- **Images:** PNG/JPEG 280..=1568 px with `TypeSafe-Danger-Zone-Images: true` and
  `"images": ["data:image/jpeg;base64,..."]` (JSON) or multipart; `"state": null` is allowed for
  image-only questions; `--max-pixels <N>` / `LUNATIC_MAX_PIXELS` caps the ViT input (default and
  maximum `1,638,400`).
- **Modes:** default `separate` (each question its own sequence; reordering questions gives identical
  answers — verified `answers_1 == answers_2`), or `LUNATIC_PPLX_DECIDER_MODE=isolated` (one shared
  sequence, cheaper with many questions, state sees the questions).
- **Vision:** the sibling `mmproj-pplx-decider-flash-v1.3-BF16.gguf` is auto-discovered; the
  `Qwen3Vl` 24-layer ViT loads lazily (`proj_dim=2560`).
- **Proxy:** `models.<id>.path` pointing at the GGUF (and `args: ["--max-pixels", "262144"]`) or the
  Nemotron HF dir works; `proxy <yaml> --check` accepts both as `decision` entries with
  `surfaces: ["decisions","systemone"]` and pre-load `vision`/`locate` capabilities.

## 3. Measured on Arc B390

`/v1/systemone` warm medians (one warmup ignored), `--ctx 4096`, default `separate` mode, 3 questions
(one `noul`, one `choice`, one `score`) over a short state, and a 628-token state with 1 question.
Values are Int8/FP16 GPU times as returned by HTTP; the GPU `xe` `power_saving` profile still makes
absolute numbers swing ~1.3x between server starts, so the A/B columns are comparable.

### Perplexity Decider Flash v1.3 (`pplx-decider-v4`, Vulkan)

| Checkpoint | Mode | short 3-question | 628-tok 1-question |
|---|---|---:|---:|
| `Q8_0` (5.16 GB) | `separate`, `LUNATIC_DECIDER_SWAP=0` | 336–365 ms | 529–576 ms |
| `Q8_0` | `separate`, default (`SWAP_GRID`) | **226–229 ms** (**~1.5×**) | **397–400 ms** |
| `Q8_0` | `isolated` | **144 ms** | — |
| `IQ4_XS` (2.91 GB) | `separate`, `SWAP_GRID=0` / default | 391–393 → 382–384 ms | 590 → 569–572 ms |

- `separate` vs `isolated`: both answer `team=support` (`0.999`); `urgent`/`frustration` probabilities
  shift between modes as documented by Perplexity (1.5–2.2 % of top answers differ across the suite).
- Vision: 640×488 NYT page (`764` prompt tokens) `0.83 s`, answers `headline 0.994` / `newspaper 0.997`;
  1448×1100 (1.59 MP, 1600 merged tokens, `3,224` prompt tokens) `5.15 s`, answers `0.995` / `0.997`.
- Long state: `6,226` input tokens across 3 separate sequences `7.8 s` (no device reset; answers correct).
- `output.weight` readout rows are extracted on CPU at load (a few dozen rows); no `.qsc` readout copy
  is uploaded.

### Nemotron-3.5-Decision-8B (`mistral3`, Vulkan)

| Checkpoint | `LUNATIC_DECIDER_SWAP=0` | Default (`SWAP_GRID`) | 628-tok 1-question (off → on) |
|---|---:|---:|---:|
| GGUF `Q4_K_M` (existing `models/nemotron-decision/`) | 959–1,290 ms | **822–974 ms** | 1,827–2,352 → 1,606–1,646 ms |
| HF `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`--quant native`) | 940–1,292 ms | **920 ms** | 1,803–2,250 → 1,748 ms |

- HF NVFP4 vs GGUF Q4_K_M on the same 3 questions: `dup 0.99913` vs `0.99907`, `billing 0.9988` vs
  `0.9987`, `urgency 1.94` vs `1.92` — parity within quantization noise. `/v1/decisions` and
  `/v1/systemone` agree on the same question.
- Real-checkpoint GPU-vs-CPU parity test passes on Arc:
  `NEMOTRON_DECISION_GGUF=<gguf> cargo test --release --locked --features vulkan -p model --test nemotron_decision nemotron_decision_real_8b_gpu_vs_cpu_parity -- --ignored --nocapture`
  → `cos=1.000000 mad=0.029469` (Q4_K_M decode re-quantised to Q8_0 in memory by the test harness).
- HF import: `info models/nemotron-decision-hf/nvfp4 --ctx 4096` → `34 layers, hidden 4096, ff 14336,
  heads 32/8 hd 128, ctx_limit 131072, vocab 131072, quant=native weights=4.71 GiB`; first serve
  builds `.lunatic-nemotron-decision-v1-native.{gguf,qsc}` (7.2 GB) next to `model.safetensors`.

## 4. Intel Xe tuning

`qwen4_mm` dense projections in both decision engines now dispatch token-tile-major on `coop_mat_i8_xmx`
(`SWAP_GRID`: grid `(token tiles, row tiles)` so one 64-row weight tile's token tiles reuse it from L2;
bit-identical outputs — verified answers equal with `LUNATIC_DECIDER_SWAP=0` and `=1` for both model
families). `LUNATIC_DECIDER_SWAP=0` opts out. The measured A/B is in the tables above: pplx flash Q8_0
short 3-question 336–365 → **226 ms (~1.5×)**, Nemotron Q4_K_M short 822–974 ms (~1.2–1.3×) and
long 1.8–2.3 s → 1.6 s (~1.15–1.4×); NVFP4 (memory-bound LUT dequant) moves less (~1.02–1.1×).

**Intel Xe int8 XMX dense GEMMs (2027-01-01):** both engines now route their dense projections with
`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` weights (`k % 256 == 0`) through `gemm_kq_xmx` (t64, token-tile-major
grid) with per-32-block Q8 activations (`VIT_OP_QUANT_Q8`) emitted after each RMSNorm / attn-gate /
GDN-gate / SwiGLU, and `PF_OP_F32_TO_F16` packing where the consumer wants packed F16 output (GDN
`qkv_gate` / `gate`; `PplxDeciderGpu` switches at `n_tok >= 64`). `LUNATIC_DECIDER_INT8=0` opts out;
macOS (NAX) and the HF `NVFP4` dir (`mistral3` has no int8 format) keep their existing paths; AMD RDNA
3/3.5 now also takes the int8 WMMA path (`gemm_kq_wmma`, see [`pplx-decider-rdna35.md`](pplx-decider-rdna35.md)). Isolated kernel A/B (`crates/kernels/tests/gemm_kq_q8.rs decider_dense_gemm_bench`, `t64` vs F16
`qwen4_mm` 64×64, n=288): pplx `q 8192×2560` 2.49 → 0.96 ms (2.60×), `qkv_gate 12288×2560` 1.82 → 1.31 ms
(1.39×), FF gate/up 1.30 → 1.03 ms (1.27×), FF down 2560×9216 1.64 → 1.05 ms (1.56×); Nemotron-8B
`q 4096×4096` 1.50×, FF gate/up 1.59×, FF down 1.36–1.66×; the t128 variant was slower at n=288/700, so
t64 is used. Paired A–B–A–B `/v1/systemone` medians (`--ctx 4096`, two alternating server pairs, 4
requests per point):

| Checkpoint | Prompt | `LUNATIC_DECIDER_INT8=0` | default | speedup |
|---|---|---:|---:|---:|
| pplx flash `Q8_0` | tiny 1-question (68 tok) | 89 ms | **68 ms** | 1.31× |
| pplx flash `Q8_0` | short 3-question (`separate`, 288 tok) | 220 ms | **188 ms** | 1.17× |
| pplx flash `Q8_0` | 628-token state, 1 question | 352 ms | **313 ms** | 1.12× |
| pplx flash `IQ4_XS` | tiny 1-question | 151 ms | **73 ms** | 2.08× |
| pplx flash `IQ4_XS` | short 3-question | 376 ms | **192 ms** | 1.96× |
| pplx flash `IQ4_XS` | 628-token state, 1 question | 553 ms | **311 ms** | 1.78× |
| Nemotron Decision 8B `Q4_K_M` | tiny 1-question (127 tok) | 243 ms | **173 ms** | 1.40× |
| Nemotron Decision 8B `Q4_K_M` | short 3-question | 877 ms | **681 ms** | 1.29× |
| Nemotron Decision 8B `Q4_K_M` | 628-token state (506 tok) | 1,253 ms | **1,019 ms** | 1.23× |

`IQ4_XS` gains most because its F16 `qwen4_mm` path is slow; `Q8_0` is already well served by the F16
kernel (both land at ~190 ms / ~311 ms with int8). W8A8 activation quantization shifts probabilities by
0–2 percentage points (`team=support 0.99926 → 0.99927`, `urgent 0.485 → 0.507`; Nemotron `urgent
0.126 → 0.106`), same top answers in every tested prompt — the same order as `separate` vs `isolated`.
On the real 8B checkpoint `nemotron_decision_real_8b_gpu_vs_cpu_parity` gives `cos=0.999999 mad=0.074`
with int8 active vs `cos=1.000000 mad=0.0295` opt-out (same argmax). `nemotron_decision`'s Q=1 vs Q=3
exact batch invariance (`<= 1e-6`) still holds because the 64×64 tile and per-token k-loop are
independent of `n_tok`. Design, measurements, proxy-mode verification and the Xe watchdog fix:
[`docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md`](../../docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md).

Vulkan keeps the generic F16 `qwen4_mm` tiles (`64×64` for `N <= 512`, `64×128` above) and does not
use the Metal M5 NAX `matmul2d`/INT8 NAX paths (`use_nax_summary=false`), so there is no 64-token
bucketing and command buffers are streamed in 128-item chunks rather than cached by shape. The
softmax/attention (`nemotron_decision_attn.comp` HD=256, `n_head` heads, `BC=16`) and the Qwen3.5
M-RoPE / attn-gate ops (`nemotron_decision_ops.comp` op 5/6/7) run through the shared shader stack.

## 5. Tests

```bash
cargo test --release --locked --features vulkan -p model --test pplx_decider -- --test-threads=1   # 9 passed
cargo test --release --locked --features vulkan -p model --test pplx_locate -- --test-threads=1    # 5 passed, 1 ignored
cargo test --release --locked --features vulkan -p model --test nemotron_decision -- --test-threads=1  # 5 passed, 1 ignored
cargo test --release --locked --features vulkan -p serve --test pplx_decider_serve -- --test-threads=1  # 2 passed
```

All synthetic GPU-vs-CPU parity tests (`pplx_decider_gpu_matches_cpu_separate_and_isolated`,
`pplx_decider_gpu_int8_gemm_matches_cpu_and_order_invariance` (Q8_0 synthetic weights, n_tok >= 64,
asserts the int8 XMX path is active on Xe: max_err `0.012` vs CPU, exact reversed-order invariance),
`pplx_decider_nd_attn_hd256_matches_cpu`, `pplx_decider_q35_mrope_and_gate_ops_match_cpu`,
`pplx_decider_hf_import_round_trip_bf16_q8_q4_and_vision`, `pplx_locate_gpu_matches_cpu_split_and_fused_gdn`,
`nemotron_decision_hf_bf16_and_nvfp4_fp8_import_rope_perm_and_gpu_parity`, and the serve HF-dir tests)
pass on this Arc B390.

## 6. Limits

- Single slot, `--tp 1`; multi-slot and CUDA engines are upstream non-goals for `pplx-decider-v4`
  (`PplxDeciderGpu` is Metal + Vulkan only).
- Real `locate-span` adapter weights are not publicly redistributable; only synthetic tests cover
  Locate on this machine.
- The `pplx-decider-v1.3` 27B real checkpoint was not downloaded (disk: this machine is at 97 %);
  it is the same Vulkan engine with `layers=64 hidden=5120 ff=17408 hd=256`.
- MACaQ-format GGUF files require the MACaQ runtime transforms (upstream non-goal); plain GGUF
  quants (BF16 / Q8_0 / Q6_K / Q4_K_M / IQ4_XS) are supported.
