# Qwen4 RTX 3090: coding and agentic sampled decode

Follow-up to the [TP=1/2 hill-climb](qwen4-35b-a3b-rtx3090-hillclimb.md).
The retained change accelerates **sampled DFlash-2 on the Qwen4 GGUF CUDA engine
at local TP=2/4 on Ampere/Ada**. TP=2 is measured below; TP=4 has synthetic parity
coverage, not a performance claim. TP=1, greedy decoding, MTP, HF Qwen4, and other
architectures keep their existing paths.

The measurements below describe fixed-64 compaction. The later
[requested-k follow-up](qwen4-35b-a3b-rtx3090-adaptive-topk.md) adds another
1.5–1.6% on the coding tests; current defaults select the sampler's effective k.
The reproduction commands below pin fixed-64 selection for the historical comparison.

## Retained optimization

Previously each sampled verification round downloaded every rank's full
`[rows, local_vocab]` FP32 logits, concatenated them on the CPU, and selected the
sampler's top candidates. `tp_vocab_top64` now performs two **exact** reductions:

1. 64 CTAs per row retain each partition's top 64 values and global token IDs.
2. A second pass retains the rank's top 64. Only these 512 bytes per row are
   downloaded, rather than roughly 485 KiB per row for a 248K-vocabulary TP=2 model.
3. Rank zero merges candidates in ascending global-ID order and runs the same
   host sampler, with the same seed, temperature, top-p, min-p and tie handling.

This does **not** introduce a new sampling cap: the existing host sampler already
uses at most 64 candidates (`top_k=0` means 64 there). Every global top-64 candidate
must be among its rank's top 64. No model weights, activations, logits, quantization,
verification arithmetic or random draws are changed.

Nonfinite logits and padded IDs are excluded, as before. Signed-zero candidates
fall back to dense transfer to preserve the historical CPU sampler's combination
of `total_cmp` sorting and numeric `>` admission. Tiny shards and shards above
262,144 entries also retain the dense path. Dense and compact rank payloads can
coexist. Scratch is allocated lazily, about **0.51 MiB/rank** at a 16-row verify cap.

Enabled by default on `Sm86` (including Ada using the Ampere cubin). Disable with:

```bash
LUNATIC_Q4_TP_SAMPLE_TOP64=0 ./lunatic-local serve <gguf> --tp 2 --draft <dflash.gguf> ...
```

Other architectures remain unchanged. Nonzero presence penalties already bypass
this speculative path. The old dense-logits `TpDraftSync` interface remains intact
for Qwen3.5 and Flint.

## Repeated coding throughput

Hardware: RTX 3090 GPUs 3+4, PCIe x16, no NVLink, AMD EPYC 7262. Existing local
`Qwen4-35B-A3B-UD-IQ4_XS` shards/sidecars plus
`MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`; `VramSharded` PLE, FP16 KV, block 8,
`ctx=8192`, `chunk=2048`. No clocks, power settings, checkpoint files or sidecars
were changed. The accompanying JSON's `model_artifacts` records sizes and SHA-256
fingerprints of both source shards, the trunk sidecar, and the drafter GGUF/sidecar.
These were collected afterward from the unchanged installed inputs.

Three fresh processes per configuration, shuffled controls, one discarded full
control process before each repeat, 512 fixed output tokens. Sampling: `T=0.6`,
`top_k=20`, `top_p=0.95`, fixed seed. These are decode rates excluding prefill.

| Coding workload | Dense-logits control | Exact compaction | Change |
|---|---:|---:|---:|
| Async worker pool + tests | 298.55 tok/s | **349.39 tok/s** | **+17.0%** |
| Code-review patch + regression tests | 228.84 tok/s | **258.19 tok/s** | **+12.8%** |
| Coding-agent tool-call JSON | 250.83 tok/s | **290.12 tok/s** | **+15.7%** |

Prefill stayed flat: `pp2048` **7,407.68 → 7,404.09 tok/s**. Plain greedy decode
stayed flat: **237.36 → 237.20 tok/s**. Every same-workload output fingerprint was
identical across controls, candidates and repeats, including the unmodified plain
and greedy DFlash workloads. Draft acceptance counts also stayed unchanged.

The fixed-length completion harness is a performance/regression workload, not a
code-quality evaluation. Existing Ampere DFlash output can differ from plain
`M=1` output because their numerical paths differ; this change preserves the
**previous DFlash output**, not a new claim of DFlash/plain equivalence.

## Cached multi-turn HTTP workload

`bench_agent_loop.py`, one append-only agent, three turns, synthetic repository
context plus tool results, `--ctx 32768 --slots 1 --chunk 2048`, 512 output tokens
per turn. Actual prompts were 9,611 / 11,809 / 14,020 tokens. Sampling was `T=0.6`,
`top_k=20`, `top_p=0.95`, seed 42; identical run ID and conversation construction.
Two control and two optimized server processes in **A–B–B–A** order, each with a
short discarded warmup request. Table entries are medians of the two processes.

| Turn | Cached tokens | Control decode | Compact decode | Change |
|---|---:|---:|---:|---:|
| 1, cold prompt | 0 | 186.36 tok/s | **207.13 tok/s** | **+11.1%** |
| 2, tool follow-up | 10,122 | 207.40 tok/s | **232.04 tok/s** | **+11.9%** |
| 3, tool follow-up | 12,320 | 232.20 tok/s | **260.81 tok/s** | **+12.3%** |

Whole three-turn wall time fell **9.666 → 8.899 s**: **7.9% less time / 8.6% more
end-to-end throughput**. TTFT was unchanged within run variation: cold about
1.565 s; warm about 0.33–0.36 s. Cache counts, prompt/output token counts, and
SHA-256 fingerprints of content and reasoning matched on every corresponding
turn. This improves decoding, not prefix-cache hit rate or prefill latency.

## Rejected TP=1/2 experiments

- **Accepted-state replay and drafter KV-commit graphs:** short screens showed
  roughly 0–1.5%, but repeat TP=1 code runs were essentially flat. In HTTP testing
  the first control was slower; the final warmed control matched the graph runs
  within about 0.2%. Both graph changes were reverted rather than promoting a
  warmup artifact. The rejected patch is preserved in the accompanying results.
- **32K draft shortlist:** same outputs but lower throughput, particularly the
  LRU and asyncio workloads. Keep the existing 57,344-row default.
- **96K draft shortlist:** same outputs, small one-process LRU/patch gains but
  essentially flat asyncio/tool-JSON rates. Not enough evidence to change defaults.
- **Existing tree-8 mode:** LRU/tool JSON looked 11%/16% faster, but all four
  speculative output fingerprints changed and asyncio was slightly slower.
  Recorded as an output-changing trade-off, not an equivalent-work improvement.

TP=1 defaults remain unchanged. Its HTTP graph experiment used greedy decoding;
do not compare it to the TP=2 sampled table as an isolated TP scaling measurement.

## Verification and reproduction

- `tp_topk`: exact CPU-oracle comparisons of both GPU passes, adversarial winners
  concentrated in one partition, ties, subnormals, nonfinite values, padding,
  multiple rows and shard offsets; embedded-export check.
- `tp2_qwen4_parity`: 10 tests, including extended **TP=2 and TP=4** dense/compact
  seeded DFlash comparisons, ring wrap, reset, cached follow-up and early stop;
  existing PLE, MTP, segmented-logit, sparse-boundary and host-KV checks remain green.
- Three host tests cover indexed/dense seeded sampler equivalence and mixed
  dense/compact rank rows. Fourteen Python harness tests pass.
- New kernel: **56 registers, zero stack/spill bytes** on `sm_86` and `sm_121a`.
  CUDA-only release CLI/benchmark build, three-architecture CUDA workspace/tests
  check, and CPU-only CLI check pass. Vulkan-only decision workspace references
  in the CLI/server were feature-gated to restore CUDA-only builds.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin perf_qwen4 --bin lunatic-local
CUDA_SM=sm_86 LUNATIC_REQUIRE_GPU=1 cargo test --release --locked \
  --no-default-features --features cuda -p cuda \
  --test tp_topk --test tp2_qwen4_parity -- --test-threads=1
```

Candidate JSON for reproducing the fixed-64 measurements:

```json
{"baseline":{"LUNATIC_Q4_TP_SAMPLE_TOP64":"0","LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K":"0","LUNATIC_Q4_TP_SAMPLE_WARP":"0","LUNATIC_Q4_FUSED_AR_HC8":"0"},"fixed_64":{"LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K":"0","LUNATIC_Q4_TP_SAMPLE_WARP":"0","LUNATIC_Q4_FUSED_AR_HC8":"0"}}
```

```bash
python3 scripts/bench_qwen4_3090.py --model <gguf> --draft <dflash.gguf> \
  --candidates candidates.json --devices 3,4 --tp 2 --coding --sampled \
  --gen 512 --pp 2048 --repeats 3 --warmup-process --require-identical \
  --out <new-directory>
```

### Reproduce the HTTP comparison

Run four **fresh server processes**, in order `SETTING=0,1,1,0`, with a separate
`OUT` directory for each run. Keep the same run ID and seed across all four.
From the repository root, set `MODEL`, `DRAFT`, `SETTING` and `OUT`, then run:

```bash
mkdir -p "$OUT"
LUNATIC_Q4_TP_SAMPLE_TOP64="$SETTING" LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K=0 \
LUNATIC_Q4_TP_SAMPLE_WARP=0 LUNATIC_Q4_FUSED_AR_HC8=0 \
  target/release/lunatic-local serve "$MODEL" \
  --draft "$DRAFT" --tp 2 --devices 3,4 --ctx 32768 --chunk 2048 --slots 1 \
  --no-mmproj --host 127.0.0.1 --port 18389 >"$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null' EXIT
URL=http://127.0.0.1:18389
DEADLINE=$((SECONDS + 180))
until curl -fsS "$URL/health" >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || exit 1
  (( SECONDS < DEADLINE )) || exit 1
  sleep 0.3
done

# Exactly one discarded warmup request per server, before the measured loop.
curl -fsS "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"default","messages":[{"role":"user","content":"Implement a Python LRU cache with TTL, locking and thorough unit tests. Return code only."}],"temperature":0.6,"top_p":0.95,"top_k":20,"seed":42,"reasoning_effort":"none","max_tokens":128}' \
  >"$OUT/warmup.json"
python3 scripts/bench_agent_loop.py --url "$URL" --model auto \
  --agents 1 --turns 3 --pattern append_only --base-tokens 8000 \
  --turn-growth-tokens 1000 --no-cold-intruder --max-tokens 512 \
  --stagger-s 0 --tool-pause-s 0 --effort none --temperature 0.6 \
  --top-p 0.95 --top-k 20 --seed 42 --timeout-s 300 \
  --run-id q4-3090-agentic-tp2 --json "$OUT/result.json"
kill "$SERVER_PID"
wait "$SERVER_PID"
trap - EXIT
```

Compare corresponding turn fingerprints, token counts and cached-token counts
before interpreting rates. The first-process effect in the rejected TP=1 trial
shows why the final control and identical warmup procedure matter.

The [machine-readable results](qwen4-35b-a3b-rtx3090-agentic.json) retain candidate
settings, binary/model hashes, per-run metrics/fingerprints, HTTP records, the exact
warmup payload and rejected graph patch. Full local logs are in
`/tmp/qwen4-3090-agentic/`.
