# Nemotron-3.5-Decision lossless state K/V cache (M4 / Metal)

## Summary

`StateSeesNoQuestions` packs one shared state segment that attends only to itself plus question
segments that attend to state + themselves. Its state K/V rows are therefore independent of the
question suffixes. The opt-in Metal cache stores exact F16 per-layer K/V for one state and reuses
it for any question suffix set with the same state token IDs and positions; it never quantizes K/V
or approximates attention. Default `StateSeesOwnQuestion` and `StateSeesAllQuestions` remain
uncached and evict the entry.

## Mechanism

- New `crates/model/src/nemotron_decision_state.rs` owns the single-entry cache, exact packing
  metadata parser (`detect_shared_state_plan`), and cache-key fingerprint.
- Key fields: exact state token IDs and positions, model/sidecar source identity, full Decision
  config/precision/kernel version and layout.
- `NdWorkspace` keeps `k.full`/`v.full` authoritative (tiled contract); capture runs after all
  projection tiles/RoPE. Flat suffixes copy cache + suffix into combined K/V; tiled suffixes
  scatter suffix rows at `state_len + offset` and attention reads the combined rows.
- Fit guard checks base GPU bytes + cache + capture workspace + suffix workspace/combined-KV extra
  against 95% of the device working set. Cache hits release the large capture workspace, leaving
  only cache + suffix workspace. Cache build/scratch that does not fit falls back to normal.
- Cache invalidation: any key mismatch, non-shared layout, cache disable, or failed capture/suffix
  eval drops the cache and suffix workspace. `LUNATIC_NEMOTRON_DECISION_STATE_CACHE=0` opts out.

## Parity evidence (raw real model, M4 Max)

Env-gated test: `LUNATIC_DECISION_REAL_GGUF=<model.gguf> cargo test --release --locked --features
metal -p model --lib real_shared_state_cache_bit_parity -- --ignored --nocapture`.

- 32,512 state / 32,704 Q8 / 32,536 Q1 (tiled capture, flat suffix): all 34 layers state-only
  captured K/V byte-identical to full-pass K/V; fresh vs cache-build and cache-hit hidden + logits
  bit-identical for Q8 and Q1 (488 s).
- 2,560 state / 4,960 Q8 / 2,860 Q1 with 2,400-token suffix (tiled capture + tiled suffix scatter):
  all 34 layers byte-identical; hidden + logits bit-identical (26.6 s).
- 65,024 state / 65,216 Q8 / 65,048 Q1 (tiled capture, flat suffix, in-memory two-cache K/V
  compare): 34/34 layers byte-identical; Q8/Q1 hidden + logits bit-identical (1661 s).
- 100,352 state / 100,544 Q8 / 100,376 Q1 (tiled capture, flat suffix, disk-spooled full-pass K/V
  compare): 34/34 layers byte-identical; Q8 build/hit hidden + logits bit-identical; Q1 hit
  bit-identical to the fresh Q8 pass's first-question readout (2469.7 s on M4).

## Timing and memory

M4 Max 36 GiB, file sidecar, final tiled + workspace-shrink branch:

| State | Cold build | Q1 hit | Q8 hit | Peak footprint | Steady vmmap | IOAccelerator |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,520 | 159.8 s | 0.52 s | 3.65 s | 6.47 GB | 4.7–4.8 GiB | 4.5–4.6 GiB |
| 65,029 | 545.1 s (fresh 552.7) | 0.88 s | 6.40 s | 12.60 GB | 9.0–9.1 GiB | 8.8–9.0 GiB |
| 100,351 | 1210.5 s (fresh 1233.0) | 1.26 s | 9.50 s | 19.32 GB | 13.8 GiB | 13.6–13.7 GiB |

Fresh 32K tiled baseline: Q1 162.0 s, Q8 164.7 s, steady 1.8 GiB, peak vmmap 3.4 GiB, IOAccel
1.6 GiB. File-backed clean `.qsc` 5.4G mapped (mincore 5.76 GB), GGUF mincore 87 MB, swapouts 0.
Cache build replaces the ~1.4 GiB capture workspace with the 4.22 GiB exact K/V cache plus ~0.13
GiB suffix combined-K/V scratch; hits keep only cache + suffix workspace.

Fresh 64K: 552.7 s, steady 3.2 GiB, peak 3.5 GiB, IOAccel 3.0 GiB, swapouts 0, `.qsc` 5.76 GB /
GGUF 20 MB. Fresh 100K: 1233.0 s, steady 4.7 GiB, peak 5.0 GiB, IOAccel 4.4 GiB, swapouts 0,
`.qsc` 5.76 GB / GGUF 20 MB. Cached 64K swapouts stayed 0; at 100K writable swapped out was
68–73 MB (nonzero), `.qsc` mincore resident fell from 5.76 GB to 4.89 GB under pressure and GGUF
mincore from 20 MB fresh to 5.7 MB. Report file-backed resident separately; do not claim it was
freed DRAM.

## Independent Apple7 verification

Bounded HTTP trace by @01a2ceed on pinned 1a52ea0e (fork note 24faf972): both routes exact JSON
across ten off/on comparisons; per-route counters first→repeat→wider Q8→changed→original
(0/1,1/1,2/1,2/2,2/3) proved hit, retention across Q8 suffix growth, eviction and miss; repeat Q1
7.11→1.30 s, wider Q8 13.07→7.27 s (/systemone) and 7.32→1.30 s/13.26→7.27 s (/decisions);
first misses +0.43–0.50 s; swapouts 0. Synthetic cache/workspace tests 2/2.

## Limits and next lever

Opt-in shared layout only, Metal only. Cache-budget fallback is unit-tested but not forced through
HTTP; concurrent/cancelled request isolation and default enablement need a separate bounded gate.
Next lever: split-source attention binding to avoid copying cached state K/V into combined scratch
per layer (suggested by @01a2ceed; requires attention kernel work and bit-exact proof).
