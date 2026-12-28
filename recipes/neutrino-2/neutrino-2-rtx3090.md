# Neutrino-2 on NVIDIA RTX 3090 (`sm_86`): CUDA `TP = 1` and `TP = 2`

Fermion Research's **Neutrino-2** (`neutrino2`, `FV51MAC1`) now runs on NVIDIA CUDA:
zero-`cuBLAS` kernels in `crates/cuda/cu/neutrino_ops.cu`, the engine in
`crates/cuda/src/neutrino.rs`, and portable host helpers in
`crates/model/src/neutrino/host.rs`. Apple Silicon Metal (`crates/model/src/neutrino/`)
is unchanged.

## Checkpoint

A directory with:

- `neutrino-2-mac.weights` (4.84 GB, `FV51MAC1`, the same FV51 checkpoint used on Metal)
- `config.json` (`"model_type": "neutrino2"`, EOS `200006`)
- `tokenizer.json` (vocab `200058`)

Optional EAGLE3 draft: `neutrino-2-draft-mac-v4.weights` (`FEAG3M01`, ~137 MB) from
`FermionResearch/Neutrino-2-Draft`, auto-discovered next to the weights or passed with
`--draft <file>`; `--no-draft` disables it.

The CUDA engine decodes the fused cyclic 4–8 bit expert payloads on the fly inline (no
expanded LUT codes, no `LUNATIC_NEUTRINO_FUSED` toggle; `LUNATIC_NEUTRINO_FUSED=0` is refused).

## Commands

```bash
# Hardware / memory estimate
./lunatic-local probe
./lunatic-local info models/neutrino-2 --ctx 32768 --tp 1
./lunatic-local info models/neutrino-2 --ctx 32768 --tp 2

# TP=1 (one RTX 3090)
./lunatic-local serve models/neutrino-2 --ctx 32768 --tp 1 \
  --host 127.0.0.1 --port 8080

# TP=2 (two RTX 3090s; zero-NCCL host-mapped exchange ring)
./lunatic-local serve models/neutrino-2 --ctx 32768 --tp 2 --devices 0,1 \
  --host 127.0.0.1 --port 8080

curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "default", "temperature": 0, "max_tokens": 32,
  "messages": [{"role": "user", "content": "The capital of France is"}]
}'
```

Replay harness:

```bash
echo '[[371,151451,149879,151194,149884],[152717,13,149879]]' | \
  ./perf_neutrino --weights models/neutrino-2/neutrino-2-mac.weights --ctx 2048 --tp 2
```

Limits: text only (HTTP 422 on image input), one slot (`--slots > 1` and `LUNATIC_SLOTS > 1`
are refused), FP16 KV, context `1..=131_072`, `--tp 1` or `--tp 2` (`--tp 3+` refused),
`--pp` not supported, `--draft` auto-discovered or explicit, `--n-draft` is chosen
automatically (`--n-draft 0` or `--no-draft` disables draft).

## TP=2 layout

- **Experts are expert-parallel**: rank 0 holds experts `0..63`, rank 1 holds `64..127`. The
  fused payload spans are sliced at load (`gu` / `dn` spans and scales re-indexed per rank), and
  each visit's router output is filtered in place (`neu_route_tp`): local routes are remapped to
  `0..63`, peer routes get id `128` and router weight `0`. The down-rotation skips zeroed slots.
  The residual convolution is linear, so each rank computes a partial conv output (`curp`) and
  the two partials are summed over the exchange; `mid` is added afterwards (`neu_add_rows`).
- **Attention is head-sharded by KV group**: rank 0 owns q heads `0..11` / KV heads `0..3`,
  rank 1 owns q heads `12..23` / KV heads `4..7` (q/og/rel/k/v projection row groups and the KV
  cache are halved per rank; `o_proj` and the O rank-correction are replicated). After the
  attention kernel each rank pushes its 12 heads (1536 f32, asymmetric half-exchange) to the
  peer; `o_proj`, `RotOut` and the output rank correction then run on the full `att` vector on
  both ranks, bit-identical.
- **Communication**: zero-NCCL, PCIe, host-mapped write-combined ring (`4` slots, monotonic
  sequence `step_gen * syncs_per_step + sync_idx` in a device-side state buffer, so the whole
  body is captured in one CUDA graph per rank). Decode (`rows == 1`) uses one single-CTA
  `neu_xchg_fast` kernel per exchange (posted `st.global.wt.v4` writes, `st.release.sys` flag,
  `ld.acquire.sys` spin, `ld.global.cv` read); verify and prefill (`rows > 1`) use
  `neu_xchg_pack` + stream-ordered `cuMemcpyDtoHAsync` into the peer inbox + `neu_xchg_sum`.
  Exactly 2 exchanges per visit (`att` + `curp`) = 96 per token.
- **Draft, head, embeddings, router gate, Rotate/Depth/gates/RotateOutput**: replicated on both
  ranks (identical inputs after each exchange, so proposed tokens need no communication).

## Measured on 1× / 2× RTX 3090 (`sm_86`, 82 SMs, 24 GiB, CUDA UMX 13.5)

Decode (`--no-draft`, `ctx 4096`, 96 greedy steps after a 5-token prompt, best of 3;
`bench_decode_tp1_vs_tp2`):

| Mode | Decode | Notes |
|---|---|---|
| `TP = 1` | **~113 tok/s** (`8.8 ms/tok`) | ~1250 kernels/token in one CUDA graph |
| `TP = 2` (`--tp 2 --devices 0,1`) | **~121 tok/s** (`8.3 ms/tok`) | + 96 host-mapped exchanges/token (~6.5 us each); most dense ops are replicated |

`TP = 1` parity: greedy output of `The capital of France is` → `" Paris.\n\nThe capital of France
is Paris.\n\nThe capital of France is"` (both with and without the EAGLE3 draft).
`TP = 2` matches `TP = 1` greedy tokens exactly (max logit difference `~0.007`, same argmax) on
the short fixture; longer runs can flip near-tie tokens (expert-parallel partial-sum float
association).

Tuning notes (both `sm_86` and generally): fused packed expert GEMV is 8-warp (`block 256`) and
reads the one-shot payloads with `ld.global.cs` streaming loads (~670 GB/s, ~80% of the 3090's
843 GB/s); `neu_attn_proj` uses a packed 1D `(task, row-group)` grid (no empty CTAs), dynamic
split count (block 384) and `ld.global.cs`; `neu_nf4` uses block 1024 for small `n_rows`
(`o_proj`) and dynamic splits; `neu_gate_route` uses 128 single-logit CTAs (block 512) with the
TP=2 expert filter fused into its router epilogue; `block_sum8`/`block_sum_n` do a single
barrier; down-rotation splits the 9 h-terms over 4 warp groups (512 threads); `neu_attn_dec_fused`
is kept in `neutrino_ops.cu` but the two-kernel `neu_attn_dec_part` + `neu_attn_dec_sum` path is
used (`n_splits` 4 local / `clamp(ceil(ctx/1024),2,16)` global); `neu_update_kv` sharding and
runtime head/draft skip for TP=2 rank 1 (only logits/draft picks come from rank 0).

`TP = 1` parity: greedy output of `The capital of France is` → `" Paris.\n\nThe capital of France
is Paris.\n\nThe capital of France is"` (both with and without the EAGLE3 draft).
`TP = 2` matches `TP = 1` greedy tokens exactly (max logit difference `~0.007`, same argmax) on
the short fixture; longer runs can flip near-tie tokens (expert-parallel partial-sum float
association).

Important per-token costs on `sm_86` (`TP = 1`): `neu_expert_gemv` ~3.1 ms
(fused cyclic LUT decode; `neu_expert_gemm1`/`gemm` for verify/prefill), `neu_attn_proj`
~1.0 ms, replicated `neu_rotate`/`neu_depth`/`neu_dense_h`/`neu_nf4` ~0.6 ms each, and
`neu_tail` (head tier 3) ~0.16 ms. The fused expert GEMV is ALU/latency bound (~50 cycles per
warp-symbol), not bandwidth bound; TP=2 halves the expert and projection work but the replicated
dense ops and the exchange ring dominate the remaining critical path.

## Tests

```bash
# kernel scalar-reference tests (no checkpoint needed; includes TP=2 exchange round trip)
Cargo: CUDA_SM=sm_86 cargo test --release --locked --no-default-features --features cuda \
  -p cuda --test neutrino_kernels
# real checkpoint: TP=1 greedy text, TP=2 vs TP=1 parity, timing
NEUTRINO_MODEL_DIR=/path/to/neutrino-2 \
  cargo test --release --locked --no-default-features --features cuda -p cuda \
  --test neutrino_cuda -- --ignored --nocapture
# 0 ptxas spills on every arch:
for a in sm_86 sm_120a sm_121a; do
  nvcc -arch=$a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v \
    crates/cuda/cu/neutrino_ops.cu -o /dev/null 2>&1 | grep -E "bytes spill" \
    | grep -v "0 bytes spill stores, 0 bytes spill loads"
done
```

Design spec: `docs/superpowers/specs/2026-12-28-neutrino-cuda-rtx3090-design.md`,
plan: `docs/superpowers/plans/2026-12-28-neutrino-cuda-rtx3090.md`.
