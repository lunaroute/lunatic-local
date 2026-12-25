# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) on 4× RTX 3090 (`TP=4`) — Short/Long-Context Prefill & Decode, and the Sharded DSA Top-K Fix

**Date:** 2026-12-25
**Architecture:** `nemochonk` consolidated checkpoint (`consolidated-00001..00004.safetensors`, `59.0 GiB`):
40 blocks (32 GDP 3-Householder recurrent + 8 DSA `fp8_ds_mla` sparse MQA), 28 Latent Shortcut-MoE
`512 x 10` layers, depth-3 MTP, Tekken v15 `262,144` vocab.
**Hardware:** `4× NVIDIA GeForce RTX 3090` (`24 GB`, `sm_86`, `936 GB/s`, `NODE` PCIe topology, no
P2P/NVLink), AMD EPYC 7262, driver `620.70.10`, CUDA `13.5`, zero `cuBLAS` / zero `NCCL`.
**Build:** `CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda -p lunatic-local --bin lunatic-local --bin perf_nemochonk`.

---

## 1. Method

```bash
# short context
perf_nemochonk --model models/NemoChonk-Nano-95B-A7B-Preview --ctx 8192 --chunk 1024 \
  --tp 4 --devices 0,1,2,3 --pp 1024 --n-gen 0 --no-draft --runs 3
perf_nemochonk … --ctx 8192 --chunk 1024 --tp 4 --devices 0,1,2,3 --pp 4096 --n-gen 128 --no-draft --runs 3
perf_nemochonk … --ctx 8192 --chunk 1024 --tp 4 --devices 0,1,2,3 --n-gen 128 --runs 3          # MTP depth-3

# long context (real full prefill, cold / warm-append / branch-hit)
perf_nemochonk … --ctx 135168 --chunk 2048 --tp 4 --devices 0,1,2,3 \
  --agentic-bench 16384,32768,131072 --n-gen 64 [--no-draft]

# very long active context (seeded synthetic state + 29-token append)
perf_nemochonk … --ctx 1048576 --chunk 1024 --tp 4 --devices 0,1,2,3 \
  --maxctx-bench 131072,262144,524288,1048576 --n-gen 128 [--no-draft]

# long-context retrieval gate
perf_nemochonk … --niah 16384 | --niah 131072 --no-draft
```

`fp8_ds_mla` KV, `13.91 GiB` weights/rank plain (`14.36 GiB` with MTP), load `31–36 s`, `14.90 GiB`/card
VRAM at 8K, `15.91` at 128K (chunk 2048), `21.78` (MTP) / `20.20` (plain) at 1M (24 GB cards, `23.58 GiB`
heap).

## 2. Measured results

### 2.1 Short context (`--ctx 8192 --chunk 1024`)

| Workload | Result |
|---|---:|
| Prefill `pp1024` | **`2,582 tok/s`** (`0.40 s`) |
| Prefill `pp4096` | **`2,662 tok/s`** (`1.54 s`) |
| Plain `M=1` decode (`tg128`, `4.7 ms/tok`) | **`212.0 tok/s`** |
| MTP depth-3 decode (`tg128`, `1.49 tok/verify`) | **`219.5 tok/s`** |

### 2.2 Long context (`--chunk 2048`, cold full prefill, `--agentic-bench`)

| ctx | Cold prefill | Cold TTFT | Decode plain | Decode MTP depth-3 | Warm append-hit TTFT | Branch-hit TTFT |
|---:|---:|---:|---:|---:|---:|---:|
| `16384` | `2,530 tok/s` | `6.48 s` | `170.2 tok/s` | `163.3 tok/s` (`1.68 tok/verify`) | `77 ms` (`84×`) | `135 ms` |
| `32768` | `2,489 tok/s` | `13.17 s` | `172.0 tok/s` | `158.3 tok/s` (`1.38 tok/verify`) | `83 ms` (`158×`) | `147 ms` |
| `131072` | `1,934 tok/s` (plain run `2,065`) | `67.8 s` (`63.5 s`) | `167.3 tok/s` | `159.2 tok/s` (`1.55 tok/verify`) | `98 ms` (`692×`) | `202 ms` |

### 2.3 Very long active context (`--ctx 1048576 --chunk 1024`, seeded state, 29-token append)

| active ctx | Append-hit TTFT (MTP / plain) | Decode MTP depth-3 | Decode plain |
|---:|---:|---:|---:|
| `131072` | `77 ms` / `72 ms` | `181.1 tok/s` (`1.94 tok/verify`) | `168.8 tok/s` |
| `262144` | `75 ms` / `70 ms` | `188.3 tok/s` (`2.07 tok/verify`) | `159.1 tok/s` |
| `524288` | `93 ms` / `86 ms` | `149.5 tok/s` (`1.62 tok/verify`) | `143.4 tok/s` |
| `1048576` | `112 ms` / `103 ms` | `137.7 tok/s` (`1.97 tok/verify`) | `111.2 tok/s` |

Long-context retrieval: `--niah 16384` and `--niah 131072` both **PASS**.

### 2.4 Observations

- Prefill holds `~2.5–2.7k tok/s` up to 32K and `~1.9–2.1k` at 128K (chunk 2048; `~32 ms/token` of
  chunked all-reduce + attention at 128K).
- Plain `M=1` decode is nearly context-flat (`212 → 167 tok/s` from 8K to 128K) and only degrades in
  the `512K–1M` active-context regime (`143 → 111 tok/s`), where the DSA indexer/top-K and KV
  footprint grow.
- MTP depth-3 at this TP=4 configuration is **neutral to slightly slower** than plain
  (`1.4–2.0 tok/verify`; draft `~1–2 ms` + verify `~9.5 ms` per round vs `4.7 ms` plain step). The
  earlier "+MTP is faster" expectation from TP=1 / 1M runs does not hold with 4-way TP here; pass
  `--no-draft` unless the prompt accepts ≥ ~1.9 tok/verify.
- Warm append-hit TTFT is `72–112 ms` from 128K to 1M (`99.98–99.997%` cached).

## 3. Sharded DSA indexer top-K bug (found by the 128K plain run)

### 3.1 Symptoms and evidence

1. `perf_nemochonk --tp 4 --agentic-bench 131072 --no-draft` crashed with
   `CUDA_ERROR_ILLEGAL_ADDRESS` (the MTP variant ran, and all shorter contexts ran, because only
   `m ∈ 2..4` chunks with `valid_len > shard_len` framed the OOB differently).
2. `--niah 131072` **failed** with the sharded path enabled (`answer="Lumberjack_test()"`) and
   **passed** with `LUNATIC_NO_DSA_SHARD=1` — on `main` and on the parent commit `408911e`
   (pre-existing).
3. Kernel tracing (`CUDA_LAUNCH_BLOCKING` + launch log) localised the fault to
   `tp4_push_sum_bf16_fast` inside an `m=3` chunk's DSA block; the AR trace showed all 80
   collectives of the chunk issued, so the fault was a *sticky* async error from an earlier kernel
   in the stream — `nc_dsa_topk_gather`.
4. Dump of `dsa_topk` / `dsa_scores_local` in `step_m1` showed the shard decode produced a different
   top-2048 set than `LUNATIC_NO_DSA_SHARD=1`, and with `LUNATIC_NO_CUDA_GRAPH=1` the sharded
   16K NIAH **passed** — pointing at host-baked arguments in the captured `M=1` graph.

### 3.2 Root cause

`NemoChonkCuda::launch_dsa_mixer` passed `valid_len = base_pos + 1 - key_offset` to
`nc_dsa_topk_gather`, which reads `sc[0..valid_len + row]` from a `score_stride`-wide u16 row:

1. **Unclamped:** at long contexts `valid_len` exceeds the rank's shard (`len` keys), so the radix
   scan ran past the local shard and past `dsa_scores_local` (picking up garbage keys — and reading
   an unmapped page once the extra workspace buffers shifted the allocation layout).
2. **Host-baked:** `valid_len` was a host value, so the CUDA-graph-replayed `M=1` decode step reused
   the capture-time value for every later position (stale causal length → wrong top-K → retrieval
   failure, and non-deterministic greedy output across runs).

`nc_dsa_topk_gather` / `merge` / the sharded u16_h4 score kernel are individually exact
(`nemochonk_kernels`), and a new 4-GPU exchange test confirms the real ring protocol — the bug was
purely in the causal length argument.

### 3.3 Fix (`61d3016`, PR #198)

- `NcDsaTopkGatherArgs` gains `pos_ptr` (device position `const i32* [1]`) and `shard_len`
  (`104 -> 120` bytes; `params.rs` assert + `.cu` `static_assert` in lockstep).
- Kernel computes `valid_len = clamp(pos + 1 - key_offset + row, 0, shard_len)` where
  `pos = pos_ptr ? pos_ptr[0] : base_pos` — graph-replay safe and bounded inside the local shard.
- Runner passes the same `pos_ptr` used by the score kernel, plus `shard_len = len`.

### 3.4 Regression tests

| Test | Covers |
|---|---|
| `crates/cuda/tests/dsa_shard_exchange.rs` | 4-GPU `nc_dsa_topk_gather` → `nc_dsa_topk_merge` over the real `Tp4Comm` ring with the runner's sizes (`k_local = topk = 2048`, `len = 4096`, `stride = 10240`), including the graph-replay form (`base_pos = valid_len = 0`, only `pos_ptr` current) vs the CPU top-2048 |
| `nemochonk_kernels::dsa_indexer_u16_h4_shard_slice_matches_full_range` | `nc_dsa_indexer_scores_u16_h4` with `_pad = key_offset`, `max_seq_kv = len` equals the full-range scores at the same keys |
| `nemochonk_kernels::dsa_topk_merge_tp4_full_size_matches_cpu` | TP=4 merge branch at `n = topk = 2048` (98 KB dynamic smem) |
| `nemochonk_parity` / `nemochonk_gguf_parity` / `nemochonk_kernels` | 10/10, 5/5, 13/13 locally; CI green |

### 3.5 Invariant for future work

Any argument to a decode-path kernel that depends on the token position (`valid_len`, `base_pos`
when the position advances inside a CUDA-graph bucket) must be derived from a device pointer
(`pos_ptr`), not computed on the host at capture time; and any per-rank index range into a sharded
buffer must be clamped to the shard length. Prefill (`m > MAX_SPEC_W`) keeps the replicated
full-range path.

## 4. Documentation

- `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md` §4.1 (tables, host/method) and §4.2 (fix).
- `docs/BENCHMARKS.md` §10 (summary + link).
- `AGENTS.md` — `nemochonk` family bullet: 4× RTX 3090 TP=4 numbers, DSA shard invariant.
