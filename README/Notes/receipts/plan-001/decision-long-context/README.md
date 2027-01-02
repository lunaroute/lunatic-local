# Receipts: the decision attention kernel's promotion gate

| File | What it is |
| --- | --- |
| `decision_gate.py` | builds the candidate states, runs the stock server to pick the near-threshold and clear cases, freezes them, and later compares the stock and kernel servers on the frozen set |
| `decision_gate_set.json` | the frozen held-out set: nine cases chosen at 4,096 tokens by their stock margins (sha256 of the file `7531bf93362a6817c01eaeae1e5a6e18ba1354a71e106cac2a34a5017a3c8b06`) |

Usage (a `lunatic-local` build of the branch under test):

```
python3 decision_gate.py search  ./lunatic-local <Decision-8B.gguf> 4096 set.json
python3 decision_gate.py compare ./lunatic-local <Decision-8B.gguf> set.json 8192,16384,32768 result.json
```

`search` runs the stock server (the kernel is opt-in, so the environment carries no `LUNATIC_DEC_ATTN`); `compare` starts one server without the variable and one with `LUNATIC_DEC_ATTN=1`. Every state is deterministic in its case number and the filler is seeded, so both servers see the same bytes.

The result files as run on the M5 Ultra with the PR 452 branch build (cfe53022):

| File | What it holds |
| --- | --- |
| `decision_gate_result_a.json` | the frozen set at 8,192 and 16,384 tokens: 27 comparisons each, no choice flip, largest probability delta 0.00055 and 0.00131 |
| `decision_gate_result_32k.json` | the frozen set at 32,768 tokens: 27 comparisons, no flip, largest delta 0.00052 |
| `decision_gate_result_100k_070.json` | case 70 at 100,000 tokens: 3 comparisons, 2 choice flips (stock's margins 0.000), largest delta 0.0660 |
- `decision_gate.py compare <binary> <model> decision_gate_set.json 8192,16384 out.json` on PR 452 head 58e12a46 (M5 Ultra, 2027-01-01): the frozen set again. With the default three-question layout at 8,192 tokens (state packed three times, 24,576 rows, accelerator path): 27 comparisons, 0 flips, largest probability delta 0.000554, median 11.6 s stock against 8.1 s; the same at 16,384 tokens packs 49,152 rows and takes the tile path (delta 0.000000, 36.6 against 36.2 s). With `LUNATIC_NEMOTRON_DECISION_LAYOUT=state_sees_no_questions` at 16,384 tokens (state packed once, accelerator path): 27 comparisons, 0 flips, largest delta 0.001493, median 12.3 s stock against 7.3 s. Files: `decision_gate_result_58e12a46_8k16k.json`, `decision_gate_result_58e12a46_16k_noq.json`.
- `decision_gate.py compare <binary> <model> decision_gate_set.json 16384,32768 out.json` on PR 452 head 5bb5d358 (the attention path chosen by the longest key span; M5 Ultra, 2026-01-01): the default three-question layout, which packs the state three times. 16,384 tokens (49,152 rows, key span 16.4K, accelerator path): 27 comparisons, 0 flips, largest probability delta 0.001312, median 35.8 s stock against 21.2 s; 32,768 tokens (98,304 rows, key span 32.8K, accelerator path): 27 comparisons, 0 flips, largest delta 0.000523, median 123.9 s stock against 64.4 s. On the previous heads these requests took the tile path because the cap counted packed rows. File: `decision_gate_result_5bb5d358_16k32k_default.json`.
- `decision_gate.py compare <scratch build with the cap at 131,072> <model> decision_gate_set.json 100000 out.json 62,16` (M5 Ultra, 2026-01-01): cases 062 and 016 at 100K. Stock margins 0.000 on all six questions; four of six choices differ with the accelerator path, largest probability delta 0.072; stock 2,084 and 1,879 s, accelerator 475 and 511 s. File: `decision_gate_result_100k_062_016.json`.

Decision dense copies as merged (PR 465, `596a56ed`, on the tiled workspace of PR 460), measured on the M5 Ultra on 2027-01-01 through the server with the same binary and `LUNATIC_DEC_F16=0|1`, two pairs each, an 8,000-word state, Q4_K_M: one question 10.16 / 10.25 → 9.92 / 9.96 s (−2.6%); eight questions 27.26 / 26.82 → 26.07 / 26.00 s (−3.7%). Answers byte-identical with eight questions (the saved JSON compared), same printed probabilities with one. The tiled regression `nemotron_decision_dense_copies_match_the_quantized_kernel_in_tiles` (2,049 rows: one full tile on the copies, a one-row tail on the quantized pipes) passes on that head with logits bit-identical.

## Layout ruling, stock engine, frozen set (27 questions over 9 cases)

Default layout (`StateSeesOwnQuestion`) against `state_sees_no_questions`. Same binary (`tmp/lunatic-local.dec465head`, PR #465 head `60e4fc41`), Q4_K_M, lock `/tmp/qween-gpu.lock`.

| length | choice flips | largest margin move | median s (default / no-questions) | receipts |
|---|---|---|---|---|
| 8,192 | 0 | 0.4 (case 16 is_duplicate 0.88 to 0.57) | see 8k JSONs | `decision_layout_8k_{default,no_questions}.json` |
| 16,384 | 2: case 7 urgency 0 (0.42) to 1 (0.10); case 9 owner billing (0.04) to sales (0.51) | 0.465 | 35.9 / 12.2 | `decision_layout_16384.*.json` |

The median time gap is not a kernel effect: the no-questions layout prefills fewer tokens, so the time difference is the layout's token count. Treat it as a workload difference, not a speedup of the same work.

Ruling input: stock default stays. `state_sees_no_questions` is not a drop-in at 16K because it flips two choices, including a near-tie (case 9) that moves by 0.47 margin.

### Layout ruling, all lengths (stock engine, 27 questions, same binary)

| length | choice flips | largest margin move | median s default / no-questions (token count differs) |
|---|---|---|---|
| 8,192 | 0 | 0.4 | see `decision_layout_8k_*.json` |
| 16,384 | 2 (case 7 urgency, case 9 owner) | 0.465 | 35.9 / 12.2 |
| 32,768 | 4 (cases 4 urgency, 7 urgency, 9 owner, 16 is_duplicate) | 0.46 | 123.9 / 41.6 |
| 65,536 | 1 (case 4 urgency, margin 0.552 to 0.087) | 0.594 | 460.2 / 151.4 |

Flips are not monotone in length (0, 2, 4, 1), so this is near-tie sensitivity, not a length trend. No length passes the zero-flip gate. Shared layout stays opt-in; stock default unchanged.

### Roofline pass split, 32,768-token state, stock tile path (M5 Ultra, 2027-01-01)

Fork binary `tmp/lunatic-local.ndhead` (head `13d6627e`, hooks `ND_ABLATE`), `/v1/systemone` with three questions over one state of about 32K tokens, `Q = 1`. Each arm drops one dispatch class from the recorded list; timings only (ablated answers are not meaningful). Receipts: `roofline_32768/*.txt`.

| Arm | Dispatch class removed | Request s | Class cost s | Share |
|---|---|---:|---:|---:|
| full (twice) | none | 106.65, 106.55 | | |
| attn | attention (34 dispatches) | 20.27 | 86.3 | 81% |
| mm | dense matrix multiplies | 87.38 | 19.3 | 18% |
| quant | activation quantizations | 105.71 | 0.9 | 0.9% |
| other | other ops | 105.67 | 0.9 | 0.9% |

The four class costs sum to 107.4 s against 106.6 s full, so unattributed host and submission time is under 1 s (about 1%). Host gaps are not separately instrumented; this bound is what the ablation can show.

Roofline gate (plan lane, #1483: a kernel starts only on a bucket with at least 25% of time and 1.5x headroom against the measured f16 matrix peak):

- Attention: 81% of time, passes the share test. Sustained stock tile rate at 32K is 15.5 TFLOPS (section above); the M5 Ultra f16 matrix peak is 95.4 TFLOPS (MLX, `mlx_roof.py`, receipts `decode-roofline/README.md`), so headroom is about 6x on the stock tile path. The opt-in accelerator path (`LUNATIC_DEC_ATTN=1`, cap 32,768) measured 37.6 TFLOPS at 32K, still about 2.5x below peak, so it passes the headroom test and remains the open lever, within its existing exactness and cap rules.
- Dense multiplies: 18% of time, fails the 25% share test. Closed with this number. Existing 16-bit copy work (PR 465) already covers the gate and up projections.
- Quantization and other ops: under 1% each. Closed.

Peak used: the f16 matrix peak is the MLX number (95.4 TFLOPS) measured on this chip on 2026-12-31. The plain simdgroup_matrix kernel (6.4 TFLOPS) is a lower bound, not a roof.

### Track A flip gate on current main, 8K / 16K / 32K (M5 Ultra, 2027-01-01)

Binary built from `upstream/main` `3f517fa3` (after PR 472 and PR 474). Frozen 27-question set (9 cases), `decision_gate.py compare`, stock vs `LUNATIC_DEC_ATTN=1`, same server path. Receipt `decision_gate_result_main3f51_8k16k32k.json`.

| Length | Choice flips | Max probability delta | Stock s per request (case 004) | Kernel s per request | Speedup |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 0 of 27 | 0.00055 | 11.5 | 8.2 | 1.4x |
| 16,384 | 0 of 27 | 0.00131 | 34.4 | 21.2 | 1.6x |
| 32,768 | 0 of 27 | 0.00052 | 121.7 | 62.5 | 1.95x |

Zero flips, so no near-tie listing is needed. Gate for default promotion on accelerator-matrix devices at states up to 32,768 tokens (plan lane #1511, Track A) is met on M5 Ultra. Per-request times are whole `/v1/systemone` calls, not attention alone.

### PR 476 default-on gate (M5 Ultra, 2027-01-01)

Head `93afdaab` (default-on accelerator decision attention up to 32,768 tokens). Binary built from that head. Frozen-style single `/v1/systemone` request, Q=1 (`is_duplicate`, `owner`, `urgency`), one ~8K and one ~32K-token state, env unset (default) vs `LUNATIC_DEC_ATTN=0`. Receipts in `pr476/`.

| Length | Default total s | Off total s | Speedup | Discrete answer diffs | Max float delta |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 7.83 | 10.54 | 1.35x | 0 | 0.0011 |
| 32,768 | 55.39 | 186.58 | 3.37x (single run, not the gate) | 0 | 0.0009 |

Default takes the accelerator path. Answers match with zero choice or predicate flips. The gating number at 32K is the paired run from the 8K/16K/32K gate above: 121.7 s off → 62.5 s on (1.95x). The 186.6 s off time here is one noisy run and is not a speedup claim. Answers are the required evidence here; the times are directional.

### Track B: accelerator decision attention per-stage split at 32K (M5 Ultra, 2027-01-01)

Base: upstream `3f517fa3`, NAX branch (`LUNATIC_DEC_ATTN=1`, head size 128). One `/v1/systemone` request, Q=1, one 32,768-token state, 34 layers, 32 query heads. Ablations are timing-only patches of `nemotron_decision_attn.metal` built in a clean worktree (`ndk_profile.py`); each removes one stage. Receipt `ndk_profile/timing_nax_branch.log`.

Note: the first timing pass (`timing_invalid_tile_path_not_nax.log`) did not set `LUNATIC_DEC_ATTN=1`, so it timed the tile path and is excluded. Only the second pass is valid.

| Arm | Total s | Delta vs stock | Share of request |
|---|---:|---:|---:|
| stock (run 1 / run 2) | 54.49 / 56.51 | baseline (mean 55.5) | 100% |
| QK^T matmul removed | 42.30 | −13.2 (range −12.2 to −14.2) | ~24% (22–26%) |
| PV matmul removed | 48.69 | −6.8 | ~12% |
| softmax exp removed | 55.94 | ≈0 | ~0% |
| in-loop barriers removed | 53.64 | −1.9 | ~3% |

Headroom. Attention matmul FLOPs at 32K: QK and PV each 2·L²·D·H per layer = 8.8e12 per layer, times 34 layers = 3.0e14 each, 6.0e14 total. Derived rates: QK ≈ 23 TFLOPS (≈4.1× headroom under the 95.4 TFLOPS f16 peak); PV ≈ 43 TFLOPS (≈2.2×). Both clear the 1.5× headroom gate. FLOP counts are from the derivation above, not a counter, so the rates are estimates.

Gate decision (plan lane #1511 Track B, gate ≥25% share and ≥1.5× headroom):
- QK^T matmul: borderline on share (≈24%, range 22–26%), passes headroom. Next candidate if the lane wants a kernel; the gate says start only at ≥25%, so it is not opened here.
- PV matmul: closed, 12% share.
- Softmax exp: closed, no measurable share.
- In-loop barriers: closed, 3% share.
- Unmeasured: staging and the remaining ~35 s of this request (dense multiplies and other ops share it). Not ablated here; the previous whole-pass split already puts dense multiplies at 18% (tile path).

Not measured: non-NAX (M2 Ultra / M4 Max) receipts, pending the machines returning.

### Track B follow-up: staging ablation and QK repeat pairs (plan-lane #1531)

Same base (`3f517fa3`, NAX branch, `LUNATIC_DEC_ATTN=1`, `DEC_QS=1`, Q=1, 32,768-token state). Driver `ndk_profile/ndk_profile2.py`; log `ndk_profile/timing3_kvconst_and_noscore_pairs.log`. Assertions: the driver checks `LUNATIC_DEC_ATTN=1` and `DEC_QS=1` in the child env, and the patched kernel is built from a clean worktree with the source restored after build.

- **kvconst (staging)**: both `matmul2d` K and V operand tensors take row stride 0 (same compute, K/V rows not distinct in memory). Output is wrong by design; timing only. Alternating pairs vs stock: 58.23→51.11 (−12.2%), 57.42→50.06 (−12.8%), 57.26→50.40 (−12.0%). Median share **12.2%**, below the 25% gate, closed. Caveat: K-operand loads also belong to the QK bucket and V-operand loads to PV, so this number overlaps those buckets and is not additive.
- **noscore (QK matmul) repeat**: five stock/noscore pairs (two from run 2, three fresh): 22.4%, 25.1%, 23.4%, 24.2%, 24.0%. Median **24.0%**, below the 25% gate. Headroom stays about 4x (≈22 TFLOPS derived vs 95.4 f16 peak), so it fails on share alone; the gate is a joint test. Closed at 24.0%.
- PV matmul ~12%, in-loop barriers ~3%, softmax exp ~0: closed from run 2 (not re-ablated here).
- Not ablated: the residual. Stock (median 57.1 s) minus QK (≈13.4 s), PV (≈7 s) and barriers (≈2 s) and the dense projections (≈19 s, from the roofline) leaves roughly 13 s, about 23% of the request. It is the Q-staging, score write-out, reductions and output path of the NAX kernel. That residue was never isolated by a timing-only ablation, so it is the one unclosed number. Closing it needs another ablation arm (score write-out + reductions removed); the plan lane decides whether to spend that run.

Verdict on the gate (≥25% share and ≥1.5× headroom): no ablated bucket passes. QK is the nearest at 24.0%. The attention kernel is not the next target unless the residual ablation produces a bucket that passes.

### 64K accelerator-attention gate (plan-lane #1551, M5 Ultra, 2027-01-02)

One bounded run on the frozen 27-question set at 64K, stock vs `LUNATIC_DEC_ATTN=1`. The cap stays 32,768 and PR 476 is unchanged until this clears zero flips; any flip closes the lift.

**Trap (cost one launch):** the gate needs a binary whose `ATTENTION_LONG_CONTEXT_MAX_TOKENS` is raised. With the stock cap, `max_keys <= 32,768` is false at 64K (the longest key span is ~65.6K), so the `LUNATIC_DEC_ATTN=1` arm silently runs the tile path and the gate is vacuous. The first launch used the stock-cap binary (`tmp/lunatic-local.main3f51`, 3f517fa3) and was killed after stock case 004 (858.7 s). The relaunched gate uses a scratch binary (`tmp/lunatic-local.cap131k`) built from 3f517fa3 with the const at 131,072 (one-line change, worktree reverted clean after the build). Provenance verified by byte diff against `main3f51`: 84 bytes differ in five clusters (2409..2424 Mach-O `LC_UUID`; 12144217..12144219 and 12144357..12144362, the inlined const at its two use sites; 25012081..25012112 and 25106929..25106960, ad-hoc code-signature regions); no other bytes differ, so the stock arm is behaviorally identical.

Sanity check at 40,960 tokens (same binary, frozen case 0): stock 179.02 s vs attn=1 90.59 s (1.98x), identical picks (is_duplicate=True, owner=billing, urgency=1).

Frozen set `tmp/one/decision_gate_set.json` (sha256 7531bf93362a6817c01eaeae1e5a6e18ba1354a71e106cac2a34a5017a3c8b06), length 65,536 (server ctx 67,584), Q=1, default layout. Result: `decision_gate_result_cap131k_64k.json` (in flight at the time of writing; the receipt lands with the gate).

### Second opinion (hardcore): the 100K receipts may not carry an FP-order conclusion (M5 Ultra, 2027-01-02)

Two S-tier reviewers (gpt-6.3-astra high, claude-fable-5-2 medium; brief `tmp/second-opinions/64k-exactness-brief.md`, verdicts `tmp/second-opinions/64k-exactness/review-{1,2}.md`) independently found the same pattern in the 100K stock arm: all nine margins are exactly 0.000 and the picks are identical across three different cases (`true` / `sales` / `1`), which is what the server's uniform-probability fallback produces (`noul >= 0.5` -> `true`; three-way tie -> last tied max `sales`; expected score 1). If stock logits were invalid, the fallback executed and the "flips" at 100K are not FP reduction-order artifacts. **Unconfirmed** — the raw candidate logits were never recorded; a stock-arm raw-logits diagnostic (print raw logits before temperature scaling, fallback status, actual key span) is the discriminating experiment, pending plan-lane approval.

Separately, a concrete u32 overflow sits at that boundary (source-confirmed): `nemotron_decision_ops.metal:226` `uint off = tok * n_ff + p * 2u` wraps at `tok >= 2^32 / 14,336 = 299,594` (`mistral3.feed_forward_length = 14,336`, confirmed from the GGUF header). Three 100K sequences are ~300K packed rows. At 64K (196,608 rows) it does not trigger; the tiled workspace on current main may be immune. The 100K runs used scratch builds of PR 452 head `5bb5d358` (pre-tiled).

Both reviewers also flagged harness corrections for the promotion gate: record the actual maximum key span (the gate records requested tokens, not measured span), force `LUNATIC_DEC_ATTN=0` vs `1` explicitly (on a default-on build the unset-vs-1 harness can compare NAX against itself), compare urgency argmax rather than the rounded expected score, and read the Δp curve rather than the flip count. And both agreed bit-exactness between the NAX and tile paths is unattainable without making them the same kernel (the 64-key vs 32-key online-softmax step rounds probabilities to FP16 relative to different running maxima; matching summation order is insufficient).

Recommendation from both reviewers: keep 32,768 until the 64K gate is shown non-vacuous (kernel arm ≈ half of stock time, `max_delta_p > 0`, stock margins non-degenerate), the 100K stock output is explained, and the selector counts key span (it does on `3f517fa3` / the cap-131,072 scratch binary: `max_keys <= cap` at `nemotron_decision_gpu.rs:1420`; the roofline branch's packed-rows selector is not what that binary was built from).

**Margin collapse 32K -> 100K (receipt-only evidence, no GPU needed).** The 32K stock margins in `decision_gate_result_main3f51_8k16k32k.json` are healthy and non-zero on all nine questions (0.141 to 0.998; e.g. case 70 is_duplicate 0.376, urgency 0.141; case 62 urgency 0.196). The 100K stock margins in `decision_gate_result_100k_062_016.json` and `decision_gate_result_100k_070.json` are exactly 0.0 on all nine questions (Python float 0.0, not a rounded print). Nine independent questions landing within 5e-7 of equality by chance is not credible; the 100K stock output was degenerate (uniform-probability fallback or all-equal logits), not near-tied. The 6-decimal server rounding alone cannot explain nine simultaneous exact zeros. The raw-logits diagnostic would still prove which of the two degenerate modes executed and is the discriminating experiment.
