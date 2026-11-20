# Design: a local Qwen inference server for Intel GPUs

Date: 2026-11-19 (rev 2, post-review)
Status: approved; see `docs/superpowers/plans/` for the implementation plans

## Intent and why

A single local inference server that replaces `llama-server` on this machine,
specialized for Qwen models on Intel GPUs, speaking the client dialects so
existing tools work unchanged: `/v1/messages` (Anthropic), `/v1/chat/completions`,
`/v1/completions`, and `/v1/responses`.

The why: `llama-server` leaves measurable performance on the table here. Decode
runs at 82 GB/s against a measured 103.3 GB/s ceiling, and its per-op dispatch
structure keeps narrow stages at 55 GB/s where a pure streaming read of the same
bytes reaches 89.5 GB/s. Specializing on one hardware family and one model family
is what buys that back.

Decoder choice: **repack once into a kernel-native sidecar**. Keeps the "point it
at any `.gguf`" contract and the layout measured at 100–103.5 GB/s, with the
sidecar as a cache rather than an authoritative format.

## Goals

- **G1 Decode.** At ctx 8192, ≥ **6.3 tok/s** plain decode on
  `Qwen3.8-27B-UD-IQ4_XS` (llama.cpp: 5.88 at its 4096 default), 6.6 as stretch;
  ≥ 10.0 tok/s with MTP (llama.cpp: 9.56). Ceiling at 8k is 6.8 tok/s, so these
  are stated against the ceiling, not against hope.
- **G2 Prompt processing.** pp512 ≥ 284 t/s and pp4096 ≥ 263 t/s eventually.
  M3's exit floor is ≥ 150 t/s at an 8k prompt, because that is what makes an
  agent client usable; full parity is a later milestone.
- **G3 Dialects.** All four endpoints with SSE streaming; tool calls on
  `/v1/messages` and `/v1/chat/completions`. `/v1/responses` ships stateless at M5.
- **G4 Lightweight.** One static binary under ~10 MB, no runtime dependency
  beyond the Vulkan loader.
- **G5 Cheap start.** Weights are mmap'd from the **sidecar** and imported as
  host memory, never copied into a separate device allocation. First load builds
  the sidecar (target ≤ 60 s); later loads target < 2 s. If host import is
  unavailable, the documented fallback is allocate+copy at 3–5 s, not < 2 s.
- **G6 No format fork.** The source `.gguf` is authoritative and unmodified.

## Non-goals (v1)

Training, fine-tuning, LoRA, multi-GPU, NVIDIA/AMD backends, vision or audio
input, MoE architectures (`qwen3moe`, `qwen35moe`), embeddings endpoint,
speculative decoding with a separate draft model (MTP heads only), continuous
batching beyond a second slot.

## Anti-goals

- Needing a converted model before it runs.
- Copying 14 GB of weights into RAM, destroying the headroom for context.
- **Changing weight values at any point** — in the sidecar, or by re-quantizing.
- Silently diverging from llama.cpp with no way to detect it.
- Pulling in a large dependency tree "because it was easier".

## Constraints (measured on this machine)

| Fact | Value | Consequence |
|---|---|---|
| Streaming ceiling | 103.3 GB/s | 7.1 tok/s at 14.34 GB/token |
| GPU-addressable (GTT) `pages_limit` | 15.43 GiB, **soft** | llama.cpp loads 32k (≈15.5 GiB) today, so treat it as a throttle, not a wall |
| `maxStorageBufferRange` | 4095 MiB | one buffer per tensor |
| Subgroup size | 32 (min 16) | warp = 32, dp4a via `dotPacked4x8EXT` |
| Page cache | load-bearing | pp falls 284 → 185 t/s when weights are evicted |
| llama.cpp decode | 5.88 tok/s / 9.56 with MTP | the number to beat |
| Our GEMV ≥600 MB | 100–103.5 GB/s | the layout to keep |
| Our GEMV at 47 MB | 55.9 GB/s (pure read of same bytes: 89.5) | the regime the engine must escape |

Model facts (`Qwen3.8-27B-UD-IQ4_XS.gguf`, arch `qwen35`):

- 65 blocks: **48 linear-attention** (gated SSM) + **17 full-attention**
  (blocks 3,7,…,63 and 64). Full attention: 24 heads / 4 KV heads, head dim 256,
  rope dim 64, sections `[11,11,10,0]`, freq base 1e7.
- 1 MTP layer (`blk.64.nextn.*`).
- 12 ggml types by size (GB): IQ4_XS 8.06, Q5_K 2.07, **IQ3_S 1.31**, Q4_K 0.97,
  IQ3_XXS 0.66, **Q3_K 0.66**, Q6_K 0.35, IQ2_S 0.15, IQ2_XS 0.06, IQ4_NL 0.05,
  Q8_0 0.04, Q2_K 0.02, plus F32 norms/biases. The sub-4-bit types total
  **2.86 GB**, which is why they get native decoders rather than an F16 expansion
  (F16 would add ~11 GB and cut the decode ceiling to ~6.1 tok/s).
- Tokenizer: gpt2 BPE, pre-tokenizer `qwen35`. Template: Jinja in the GGUF, with
  vision macros that text-only paths must tolerate.

## Memory budget (computed, published by the binary)

Per token: 68 KB of KV (17 layers × 4 KV heads × 256 × 2 B × 2). Per slot, fixed:
151 MiB SSM state (48 layers × 6144 × 128 × 4 B). Plus ~200 MiB prefill ubatch at
ub 1024 and a ~300 MB driver reserve.

| config | weights | KV | state | ubatch+driver | total |
|---|---|---|---|---|---|
| 1 slot @ 8192 | 13.36 GiB | 0.52 | 0.15 | 0.49 | **14.52 GiB** |
| 1 slot @ 32768 | 13.36 GiB | 2.08 | 0.15 | 0.49 | 16.08 GiB (over; works per llama.cpp precedent, warn) |
| 2 slots @ 4096 | 13.36 GiB | 0.52 | 0.30 | 0.49 | 14.67 GiB |
| 2 slots @ 8192 | 13.36 GiB | 1.04 | 0.30 | 0.49 | 15.19 GiB (marginal, warn) |

Default is **1 slot @ 8192**. The binary prints this table and *warns* rather
than refusing, because the limit is soft. A second slot is allowed; 4 slots is
not a thing at any useful context and is removed from scope.

## Approaches considered

1. **Decode GGUF in place, zero copy** — forfeits the wide-load layout that
   produced 100 GB/s. Rejected.
2. **Repack once into a kernel-native sidecar (chosen)** — keeps the GGUF
   contract, keeps the measured layout, costs one sidecar per model.
3. **Own format with an offline converter** — cheapest kernel, but breaks the
   drop-in premise and same-file A/B against `llama-server`. Rejected.

## Design

### Crates

```
qwen-engine/            (workspace, replaces the current single crate)
  crates/gguf/          mmap parser: metadata, tensor index, vocab
  crates/quant/         per-type decoders -> canonical blocks (CPU reference too)
  crates/sidecar/       build/read the repacked cache
  crates/vk/            Vulkan compute (carried over from qwen-engine/src)
  crates/kernels/       GLSL + host-side pipeline wrappers
  crates/model/         graph, weights, KV + recurrent state, scheduler   (M2)
  crates/serve/         HTTP, dialects, SSE                              (M3)
  crates/cli/           the `qwen` binary
```

### Canonical layouts: layout changes, values never do

**One canonical format per source block layout (15).** An earlier revision of
this section merged similar types (IQ4_XS + IQ4_NL, IQ2_S + IQ2_XS, Q2_K + Q3_K);
that is wrong and was corrected during implementation: their block layouts differ
in bytes per block and in field packing, so one layout cannot hold both without
changing values. Kernels are still written per *family*, so a new model using a
variant costs no new kernel:

| family | canonical formats | block bytes / elems |
|---|---|---|
| `Scalar` | `F32`, `F16` | 4/1, 2/1 |
| `Q8` | `Q8` | 34/32 |
| `KQuant` (6-bit scales **and mins**) | `Q2K` 84/256, `Q3K` 110/256, `Q4K` 144/256, `Q5K` 176/256, `Q6K` 210/256 | |
| `IqGrid` (grid + sign tables) | `Iq2Xxs` 66/256, `Iq2Xs` 74/256, `Iq2S` 82/256, `Iq3Xxs` 98/256, `Iq3S` 110/256 | |
| `Table4` (4-bit codes + 16-entry table) | `Iq4Nl` 18/32, `Iq4Xs` 136/256 | |

Every decoder is verified **bit-exactly** against ggml itself: a C harness
(`tools/ggml_fixtures/`) quantizes with ggml, dequantizes with ggml, and the Rust
decoder must reproduce the same f32 bits. 13 fixtures are committed, so CI needs
no C toolchain.

Alignment: `align = max(4096, minImportedHostPointerAlignment, 128)` — the
import requirement dominates the kernel requirement, and both go in the sidecar
header so a driver change bumps the format version.

Sidecar header: magic, format version, `align`, source size+mtime+inode, SHA-256
(computed at build only), hparams fingerprint, tensor table (name, canonical
format, shape, code offset, params offset). Freshness checks size+mtime+inode;
SHA is forensic only, so a warm start never hashes 13.36 GiB.

Disk: one sidecar ≈ the size of the GGUF. After a build, the GGUF is
`fadvise(DONTNEED)`-ed so the box doesn't hold 28 GB of file cache.

### Fusion lives in the sidecar, not the command buffer

Barriers cannot merge grids and every block depends on the previous one, so
decode is ~65 sequential stages with a dispatch each. The only lever available at
format-design time is to make each stage's grids as wide as possible:

- Physically concatenate `q|k|v` and `gate|up` **within a block** into single
  matrices in the sidecar. That is free at decode time and cannot be added later
  without a format version bump.
- Whether independent dispatches actually overlap without a barrier on ANV is
  unverified. Treat the persistent work-queue kernel (single resident grid,
  stage handoff via atomics) as the designed fallback, and decide between them
  from the M2 measurement, not from theory.

### Prefill

Weight tiles are dequantized to fp16 in shared memory, then multiplied with
`KHR_coopmat` fp16. One GEMM kernel serves every canonical format, which is worth
more than the peak of a per-format int8 path. llama.cpp runs this model with
flash attention silently disabled, so nothing can lean on FA at long prompts.
Timeboxed in its own milestone; a documented sub-parity v1 is acceptable, an
undocumented one is not.

### Correctness: three gates, no token-exact knife-edge

1. **Per-decoder fixtures (exact).** A one-time C harness links `ggml` and dumps
   dequantized blocks for each of the 12 types; the Rust decoder must match
   bit-exactly. Runs on every commit.
2. **Per-format GEMV parity (tolerance).** Each decode kernel is checked against
   the CPU reference on real sidecar tensors: max abs error per canonical format
   recorded in the test file.
3. **End-to-end agreement (statistical).** Fixed prompt suite, greedy, comparing
   against llama.cpp **default Vulkan path** (explicitly not `GGML_VK_FORCE_MMVQ=1`):
   first-32-token agreement ≥ 99 % of the suite, with any divergence triaged
   against gate 1 before being accepted.

Logits come from llama-server `/v1/completions` logprobs. Tiny random-weight
per-type GGUFs are generated for CI so every decoder is exercised without the
27B present.

### API layer

One internal request type (messages, tools, sampling params, stop conditions),
rendered through the model's own chat template via minijinja with vision stubs.
Sampler defaults and the template rendering both match `llama-server` verbatim;
sampled-core (top-p/top-k/min-p/penalties) is in the served path, not a later
add-on. Per-dialect SSE transcripts are golden fixtures, including `stop_reason`,
`usage`, and tool-argument deltas.

Concurrency: requests queue on a slot; a busy server returns 503 with
`Retry-After` unless streaming has begun. Disconnect cancels generation and frees
KV + SSM state. No batching across requests in v1 — the memory table above is why.

### Calls made here (check while reading)

- tokio + hyper for HTTP/SSE (~2–3 MB) over a hand-rolled server.
- Native decoders for sub-4-bit types, not F16 expansion: 2.86 GB at 3 bpw becomes
  ~13 GB at f16 and costs ~1 tok/s of ceiling.
- Prefill = dequant-to-fp16 + coopmat fp16, accepting sub-parity v1.
- 1 slot @ 8192 default; 2 slots allowed, 4 removed.
- `/v1/responses` stateless at M5, not M3.

## Phasing

- **M1 Load and speak the model.** GGUF, all 12 decoders, sidecar builder/reader,
  Vulkan harness, decode GEMV per format, tokenizer, template. Exit: sidecar built
  for the 27B, GEMV parity per format, tokenize/detokenize fixture-diff clean.
- **M2 The graph.** 48 linear + 17 full attention blocks, KV + SSM state, RoPE,
  RMSNorm, sampling. Exit: first honest tok/s, dispatch strategy chosen from
  measurement, G1 re-baselined.
- **M2.5 Prefill.** GEMM + attention prefill to the M3 floor (≥150 t/s at 8k).
- **M3 Daily driver.** Server, `/v1/messages` + `/v1/chat/completions`, streaming,
  tool calls. Exit: an agent client runs against it for a day.
- **M4 Coverage.** Remaining dialect edges, `/v1/completions`, sampled-parity
  smoke test, second slot validated.
- **M5 MTP.** `blk.64` drafting with KV truncation and SSM state snapshot/restore
  (GPU-side, 151 MiB/step/slot). `/v1/responses` stateless. G1's MTP target.

## Left to the builder

- Kernel tiling: rows per warp, local size, rows-per-dispatch targets.
- Prefill GEMM shape strategy and ubatch defaults.
- Test layout for fixtures and how they are regenerated.
- Whether the persistent work-queue kernel replaces per-stage dispatch (decided by
  the M2 measurement against a recorded threshold, not by taste).
