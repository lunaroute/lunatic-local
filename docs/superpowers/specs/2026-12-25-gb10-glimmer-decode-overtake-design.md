# GB10 Glimmer 1.5 — Beat TensorFold on Every Decode Metric

**Status (2026-12-25): both parts measured to no-go.** Part 1 (acceptance) is drafter-bound: chat ×1 ceiling `~42 tok/s` with DFlash-2 block-16 vs TensorFold `59.3`. Part 2 (batched-round sync) does not exist: host time per batched round is `54 µs` of `~140 ms`. The two measurement sections below supersede the designs. The one shipped change is `W = 16 @ B <= 16` (`sm121a_batch_draft_w`), which put every batch at the measured `M ≈ 256` knee. Pre-fill was never the problem.

**Date:** 2026-12-25 · **Hardware:** `sparky1` (1× NVIDIA DGX Spark `GB10`, `sm_121a`, 48 SMs, 121.7 GiB LPDDR5x, `233.5 GB/s` measured streaming read) · **Model:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` (`DFlash-2` drafter)

## Intent

TensorFold's latest release beats `lunatic-local` on all four decode points on this box while we lead on every prefill point we have measured. The goal is to lead on all eight of their published metrics without regressing prefill, quality (`glimmer_quality.py` `24/24`), `--gpu-parity`, or any existing recipe number.

| Metric (1× GB10, NVFP4) | TensorFold | Ours (2026-12-25) | Gap | Owner |
|---|---:|---:|---:|---|
| Code ×1 | `103.9` | `107–110` HTTP `T=0` · `94–98` `compare_glimmer.py` median | tie / `−6%` on their harness | Part 1 |
| Chat ×1 | `59.3` | `44.4` | **`−25%`** | Part 1 |
| 16× code (agg / steady) | `1,090 / 1,192` | `707 / 993` | `−17%` steady | Parts 1 + 2 |
| 16× chat (agg) | `694` | `240 / 547` (`T=0`) | `−21%` | Parts 1 + 2 |
| Prefill 4K / 32K | `3,324 / 3,279` | `4,436–4,570 / 3,844–3,967` | **`+34% / +18%`** | hold; re-verify |
| Prefill 106K / 450K | `2,512 / 1,542` | not measured (`64K 3,350–3,464`, `128K 2,674–2,759`, `256K 1,930–1,949`) | unknown | measure |

## Measurement: the batched path is GPU-bound and already at its `M` knee (supersedes Part 2)

Probe (`LUNATIC_BATCH_PROBE`, `C = 16`, `W = 16`, HF NVFP4): host time after the verify sync returns (`read preds + cands`, acceptance walk, `commit_taps_paged_rows` enqueue, `observe_tokens`) is **`54 µs`** per round; scheduler gap from `step_batched_spec` return to the next call's propose enqueue is **`0 µs`**. A round is `~140 ms` of GPU time. The host-serialisation tax hypothesised in the original Part 2 does not exist; a device-side acceptance kernel would recover `0.04%`.

Marginal verify cost, `C = 1` tree path (`GLIMMER_PROFILE`, prose): `M = 16 / 32 / 64 → 70.2 / 74.8 / 90.2 ms`, i.e. `~68 ms` fixed weight stream + **`~0.35 ms` per row**. Extrapolates to `~150 ms` at `M = 256`, matching the measured batched round.

Shipped knobs on the `C = 16` wave (`bench_glimmer_concurrency.py`, code, `T = 0`):

| Setting | E2E / decode / steady `tok/s` |
|---|---|
| default | `709.8 / 860.6 / 1001.3` |
| `LUNATIC_NO_W4A4_ATTN_PREFILL=1` | `643.7 / 775.7 / 860.6` (`−14%`: the `M >= 128` `W4A4` path is a `+16%` win, correctly on) |
| `LUNATIC_NO_BF16_PREFILL_H=1` | `705.0 / 846.8 / 980.0` (`−2%`) |
| `LUNATIC_NO_MXFP8_FA3=1` | `710.0 / 860.9 / 1001.5` (nil: prefill-only) |
| `LUNATIC_NO_L2_SWIZZLE=1` | `712.9 / 863.8 / 1005.1` (nil) |
| `LUNATIC_GLIMMER_KV_Q8=1` | `703.3 / 828.8 / 966.3` (`−3%`) |

Draft width sweep at `C = 16` (`M = B × W`): `W = 6 / 8 / 12 / 16 → M = 96 / 128 / 192 / 256` gives steady `669 / 837 / 954 / 987 tok/s`: monotonic, the knee is **at or above** `M = 256`. At `C = 32`: `W = 4 / 8 / 16 → M = 128 / 256 / 512` gives `1007 / 1395 / 1362`: the knee is **`M ≈ 256`**, and `M = 512` is worse. The shipped `sm121a_batch_draft_w` puts every batch at that knee (`W = 16 @ B <= 16`, `W = 8 @ B = 32`).

**Part 2 decision:** no engine change. Throughput on this box saturates at `~1,000` steady (`C = 16`) to `~1,400` (`C = 32`) with `M ≈ 256` rounds; each round is `~68 ms` of weight stream plus `~0.35 ms` per row of attention/epilogue, and every dispatch knob is at its optimum. Raising `C = 16` steady to TensorFold's `1,192` needs either a cheaper `M = 256` round (the marginal row cost is attention over Global KV + SWA and the `M > 128` epilogues; no existing kernel avoids it) or higher per-row acceptance at `M = 256`, which the drafter bound above caps.

## Measurement: why the drafter is the chat ×1 ceiling (supersedes Part 1)

Prose prompt (`Explain why a rainbow forms…`, 256 tokens, HF NVFP4, `ctx 32,768`), `sparky1`:

| Lever | tok/round | tok/s |
|---|---:|---:|
| tree 16 / 32 / 64 (default `temp 0.65`) | `3.19 / 3.36 / 4.18` | `39.0 / 39.7 / 41.7` |
| tree 32, `tree_temp` `0.3 / 0.5 / 0.65 / 1.0` | `3.45 / 3.59 / 3.36 / 3.59` | `40.8 / 42.5 / 39.7 / 42.5` |
| tree 64, `tree_temp` `0.3 / 0.5 / 0.65 / 1.0` | `3.75 / 3.64 / 4.18 / 3.75` | `37.6 / 36.3 / 41.7 / 37.4` |
| Viterbi `gamma` `0 / 0.2 / 0.5` | — | `39.6 / 39.4 / 39.6` |
| SAM `min_m` `14 → 8` | `3.36 / 3.36` | flat (no n-gram fires on prose) |
| linear chain (`TREE=0`) | `2.60` | `32.1` |
| plain `M = 1`, no drafter | `1.0` | `14.7` |

Per-round cost (`GLIMMER_PROFILE`): tree 32 `propose 9.2 + verify 74.7 + commit 0.8 ms`; tree 64 `verify 90.2 ms` (`+21%` for `2×` the rows: the `30B` weight stream dominates and extra rows are nearly free).

Rank probe (linear chain, `145` valid-prefix queries): the target's next token is at drafter rank `0` **`58.6%`**, rank `<= 1` `69.7%`, rank `<= 4` `80.0%`, in the top-16 **`90.3%`**, outside it `9.7%`.

Consequences, each measured, none inferred:
1. **Widening the top-k is not the lever.** Only `9.7%` of correct tokens are outside the top-16; the maximum recoverable gain is far below the `+35%` needed.
2. **More siblings help acceptance but not throughput.** Tree 64 lifts tok/round `3.36 → 4.18` (`+24%`) but its verify costs `+21%`, a wash.
3. **The engine ceiling with this drafter on prose is `~42 tok/s`.** With a `74.7 ms` verify floor, `59.3 tok/s` needs `~4.4` accepted tokens per `M = 32` round, i.e. rank-0 drafter accuracy around `75–80%` on prose versus the measured `58.6%`.
4. **Even a zero-cost `M = 64` row expansion would reach `~56 tok/s`** (`4.18 / 74.7 ms`), still short of `59.3`.

TensorFold's previous chat figure (`43.5`) matches ours (`44`) to `1%`; their `59.3` is a `36%` gain on identical hardware. The measurement above says that gain cannot come from scheduling, tree shape, candidate width, Viterbi discount or n-gram lookup on this drafter. It is either a drafter with materially higher rank-0 accuracy on prose, or a different measurement definition (prompt set, thinking on/off, temperature, decode-only vs E2E).

**Part 1 decision:** no engine change. Re-open only if a better DFlash drafter checkpoint becomes available; the probe (`top_ids` rank distribution) is the acceptance gate to apply to it.

## Why decode is acceptance, not scheduling

Measured with `perf_glimmer` on the live box (HF NVFP4, `ctx 32,768`):

| Prompt | Mode | tok/round | rounds for 255 tok |
|---|---|---:|---:|
| code (LRU cache) | 32-node tree | `7.73` | 33 |
| LRU-512 (default) | 32-node tree | `8.52` | 60 (for 511) |
| prose (rainbow) | 32-node tree | **`3.36`** | 76 |
| prose | 16-node tree | `3.19` | 80 |
| prose | linear chain | `2.60` | 98 |

Every verify round streams the whole 30B target once (`~75 ms` at `M <= 32`; `propose 9.4 + verify 75.1 + commit 1.0 ms`). That cost is independent of how many drafts are accepted, so a *smaller* tree strictly increases weight reads per emitted token. The ceiling with perfect acceptance is `~16 tok / 75 ms ≈ 200 tok/s`; code sits at `45%` of it and prose at `22%`. Single-stream throughput therefore moves only when **accepted tokens per weight read** moves.

For `C >= 2` there is a second, independent cost: `step_batched_spec_slots_with_samples` synchronises after every `[B*W]` verify, walks acceptance on the host, then enqueues `commit_taps_paged_rows` + `observe_tokens`, returns to the scheduler, and only on the next call enqueues the next proposal. The GPU is idle for that whole host stretch once per round. The `steady` metric exceeds `agg` by `~30%` at `C = 16`, consistent with roughly `15–20 ms` of idle per `~130 ms` round plus the wave tail.

## Goals / non-goals / anti-goals

**Goals**
- Chat ×1 `> 60 tok/s` and code ×1 `> 105 tok/s` on the `compare_glimmer.py` harness (`512` tok, 5-trial median, `T = 0`), and `> 1,200` steady / `> 1,100` aggregate at `16×` code and `> 700` at `16×` chat.
- Keep prefill `4K`/`32K` numbers; record `106K` and `450K`.
- Keep `glimmer_quality.py` `24/24`, `--gpu-parity`, and multi-slot parity.

**Non-goals**
- Beating prefill by more than today's margin.
- Any change to the `T > 0` sampling kernels' numerics.

**Anti-goals (failure even if faster)**
- Any change to greedy output text. Tree width, draft source, and batch width alter only *which* drafts are proposed; the target verifies, so greedy text must stay identical. Any design that can change emitted tokens is rejected.
- Raising TTFT at `C = 1` above `~100 ms` for a `68`-token prompt.
- Regressing the `B = 64` row (`1,555` decode) — the GB10 box serves real concurrency.

## Approaches considered

**1. Shrink the tree on low-acceptance streams** — rejected. Measured above: the 16-node tree and linear chain are both *slower* on prose because the weight read dominates.

**2. Acceptance-first (chosen, Part 1).** Make the draft smarter at equal verify cost:
- **Adaptive tree width** per stream on a rolling `tok/round` EMA: `64` nodes when the EMA is high, `32` when low, `16` only when the stream is near `ctx_cap` (fewer than `16` free rows). The 64-node `uint64_t` tree exists (`LUNATIC_GLIMMER_TREE=64`, `+11%` on JSON at `temp = 0.55`); it is currently opt-in and global.
- **Fuse the CPU `SuffixDrafter` into the DFlash proposal** instead of choosing one or the other. Today `finish_chat_stream_after_prefill` tries `sam.propose_with_min_match` first and only runs DFlash when it is not confident; a prose stream with repeated phrasing gets a burst only when the SAM finds a `>= 8`-gram. Instead, the SAM's best continuation seeds the *first draft step* of the DFlash tree (one extra root child when `match_len >= 4`), so the target verifies the n-gram and the model's own top-k in the same pass. Lossless: the target still decides.
- **Confirm the harness setting.** `compare_glimmer.py` runs `reasoning_effort=low`; our HTTP row that beats `103.9` runs `none`. Part 1 records both and quotes the one TensorFold matches (their blog does not say; we assume `T = 0` and report `T = 0.6` alongside).

**3. Zero-sync batched rounds (chosen, Part 2).** Remove the host from the per-round critical path at `C >= 2`:
- A small kernel `gl_df2_batch_accept` compares `[B*W]` target preds against `[B*W]` draft candidates and writes, per slot, `acc` (accepted count) and the `bonus` token, with no host round trip.
- `commit_taps_paged_rows` and `observe_tokens` take per-slot counts from a **device** buffer instead of host slices. `observe_tokens`'s dynamic shortlist update is the one piece that is genuinely host state (`dyn_map`/`static_set`); it moves to a device-side ring with a fixed-size readback that is consumed **one round later**, so it never blocks the current round.
- The host reads only `B` `(acc, bonus)` pairs plus the committed tokens per round, and the next proposal is enqueued *before* that readback, so the drafter runs while the host walks results.

**Why this order.** Part 1 moves every row including ×1, which Part 2 cannot touch, and is lower risk (host-side, no graph-boundary change). Part 2 is orthogonal and only pays at `C >= 2`.

## Design — Part 1 (acceptance)

### Adaptive tree width (`GlimmerCuda`)
- Add `tree_ema_x10: u32` to `GlimmerCuda` (initialised `80 = 8.0 tok/rnd`), updated after every tree round: `ema = (ema * 7 + cur * 3) / 10`.
- `tree_decode_nodes()` becomes `tree_decode_nodes_for(ema)`: `>= 110 → 64`, `>= 50 → 32`, else `32` (never `16` unless `rem_ctx < 32`). Hysteresis: width changes only after `3` consecutive rounds on the same side of a threshold, to avoid oscillation on mixed code/prose.
- `eff_tree_m` selection in `finish_chat_stream_after_prefill` already picks `64/48/32/16` by `rem_ctx`; it reads the EMA instead of the env default. `LUNATIC_GLIMMER_TREE` keeps overriding for A/B.
- Multi-slot batched path is untouched (Part 2 owns it).

### Fusing the suffix drafter into the DFlash proposal
- `SuffixDrafter::propose_with_min_match` returns the candidate and a `confident` flag; add `seed_candidate(anchor, cap) -> Option<&[u32]>` that returns the best SAM/n-gram continuation when `match_len >= 4` regardless of confidence.
- `enqueue_propose_tree_block` / `propose_tree_block` take an optional `seed: &[u32]` (up to `15` tokens). The selector writes the seed as the **first child chain** of the root (`tree_parents[i] = i - 1`, `i = 1..=seed.len()`) before the model's own top-k fill, and the Viterbi DP runs unchanged. The `gl_df2_selector_tree` ancestor-mask layout (`frame[2]`, 16 masks from word 3) already supports an arbitrary parent array.
- The SAM's `recent` window is updated from committed tokens as today.
- When `seed.len() + 1 >= cap` the SAM path still fires a plain burst (unchanged behaviour for copy/extraction tasks).

### Verification
- `glimmer_quality.py` `24/24` on `--ctx 32768` and `--slots 16`.
- `perf_glimmer --gpu-parity` on NVFP4 and `Q8_0`.
- `cargo test -p cuda --test glimmer_multislot_parity` and `--test glimmer_cuda_parity`.
- Record `scripts/compare_glimmer.py` (`code`, `prose`, `copy`) and `scripts/bench_glimmer_concurrency.py` (`C = 1,4,8,16,32`, `T = 0` and `T = 0.6`) before/after.

## Design — Part 2 (zero-sync batched rounds)

- New kernel `gl_df2_batch_accept` in `crates/cuda/cu/dflash_ops.cu` (`0` spills on `sm_121a`): inputs `[total_m]` preds (`i32`), `[total_m]` draft candidates (`i32`), `w`, `b`; outputs `[B]` `acc`, `[B]` `bonus`, and `[total_m]` `keep_flags` (`1` for rows `< 1 + acc`).
- `commit_taps_paged_rows` gains a device-count variant: it launches per slot using `keep_flags` as a gather mask (`gather_src_rows` already supports non-contiguous rows; the mask compaction happens in the kernel so `take` is the per-slot `max_rows`, not the host count). Scratch is sized for the worst case `W`, so no allocation change.
- `observe_tokens`'s dynamic shortlist moves to a device ring (`d_dyn_ring`, `d_dyn_map` as a `vocab`-wide `u32` index, `~808 KB`) with a small kernel that does the insert/evict and the shortlist-row copy; the host `static_set` becomes a device bitmap. The host reads the `dyn_cursor` once per **`16`** rounds for telemetry only.
- `step_batched_spec_slots_with_samples` returns `Vec<Vec<u32>>` built from one `[B]` `(acc, bonus)` readback plus one `[sum(1+acc)]` token gather; the next `enqueue_propose_viterbi_batch` is issued before that readback.
- Scheduler (`crates/serve/src/lib.rs`): unchanged API. The `tx.send` loop stays on the host; it is off the GPU path.

### Verification
- Byte-identical emitted tokens vs. the current implementation across a `10`-wave `C = 16` run (greedy), and identical `acc` distributions for `T > 0` seeded runs.
- `glimmer_multislot_parity` (slot-order invariance, paged decode vs single-slot) and `glimmer_quality.py` `24/24` on `--slots 64`.
- `0` `ptxas` spills on `sm_121a` for `dflash_ops.cu`.

## Prefill measurement (hold)

Run `perf_glimmer --pp 106496` and `--pp 450561` (clamped to `--ctx`) and record. If `450K` is below `1,542`, the lever is the `MXFP8` FA3 shadow's `clamp_mxfp8_shadow` backfill at long context, not a new kernel.

## Out of scope (named)

- A larger or retrained drafter model (upstream change).
- `T > 0` kernel numerics.
- Admission scheduling: continuous admission is correct behaviour and the benchmark wave admits all requests at once.

## Order

1. Part 1 → measure → commit.
2. Part 2 → measure → commit.
3. Prefill `106K` / `450K` measurement → update recipe + `docs/BENCHMARKS.md`.

Each part is independently shippable and independently measurable.
