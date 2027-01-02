# Decision-8B long context: the attention kernel

Nemotron-3.5-Decision-8B (`ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF`, Q4_K_M, 5.77 GB) is a bidirectional encoder: every query attends every key, so a state of n tokens costs 4,096 n² FLOP per layer in attention (32 heads of 128, 4 key-value heads), and the decision request multiplies that by its layout (the default `StateSeesOwnQuestion` packs the state once per question). This note is about the attention kernel of that engine on Apple Silicon with the Neural Accelerators (`nemotron_decision_attn.metal`); memory and workspace are in `decision-model-memory.md`, and the request layout is the main lane's decision.

## Stock on the M5 Ultra

Through the server (`serve <gguf> --ctx 65536`, in-memory sidecar, `/v1/systemone` with a `noul`, a `choice` and a `score` question over a padded state, GPU lock held, one run each):

| State | Q = 1 | Q = 8 |
| --- | ---: | ---: |
| 6,000 words | 10.3 s | 27.4 s |
| 12,000 words | 32.0 s | 87.8 s |
| 24,000 words | 99.9 s | 304.7 s |

The time grows 3.1 times per doubling of the state, so attention dominates. The stock kernel is the `simdgroup_float8x8` tile path: 32 queries per threadgroup, 32 keys per step, every key and value tile loaded into threadgroup memory twice. Drained alone with synthetic data (one layer's attention over 32 heads; `dec_engine.mm` in the receipts) it runs at 16.0 to 17.1 TFLOPS from 8K to 32K keys on this GPU. The shader's existing `matmul2d` block is never compiled: its guard is `#if USE_M5_NAX && ((BR == 32u && HD == 128u) || ...)`, and `BR` and `HD` are constants, not macros, so the preprocessor reads both as 0.

## The kernel

`nemotron_decision_attn.metal` gains a Neural-Accelerator path (specialization constant 2) for head size 128, selected by `pipe_nd_attn` on a Metal device with the accelerators: one threadgroup of four simdgroups (128 threads) per (head, 32-query tile); `matmul2d` forms the scores of 64 keys per step with Q, K and V read straight from device memory; the online softmax runs in FP32 through 8 KiB of threadgroup memory carved from the tile path's buffers; P returns to a second `matmul2d` as 16-bit, one 32-channel output per simdgroup. The scaled queries are parked as 16-bit in the threadgroup's own output rows until the output overwrites them, which is why the query and output buffers now carry 128 rows of slack and the push carries the token count: rows after the last token are zeroed and rows of another segment are never touched. Same storage and accumulation precision as the tile path (16-bit products, FP32 sums, FP32 softmax, 16-bit probabilities), a different order of sums. The stock path stays for other head sizes, devices without the accelerators, and `LUNATIC_DEC_ATTN=0`; `LUNATIC_DEC_ATTN=1` forces the kernel on any Metal device that has the accelerators.

Two designs were tried first and are recorded so nobody repeats them. A kernel that gave one threadgroup four query tiles and read K and V once per 128 queries instead of once per 32 ran at 5.6 TFLOPS: four small score matmuls, a softmax done by one simdgroup per tile while the other seven waited, and a P V matmul per simdgroup over 64 rows cost more than the re-reads it saved. A second one with 64 rows per threadgroup spent 235 of 257 ms in its P V matmul. The design above is the structure of the Qwen3.5 attention kernel (`decode-roofline.md`) at head size 128.

Drained alone (`dec_engine.mm`), one layer's attention over 32 heads:

| Keys | Stock path | Kernel |
| --- | ---: | ---: |
| 8,192 | 64.5 ms, 17.1 TFLOPS | 27.4 ms, 40.2 TFLOPS |
| 16,384 | 267.8 ms, 16.4 TFLOPS | 113.3 ms, 38.8 TFLOPS |
| 32,768 | 1,098.2 ms, 16.0 TFLOPS | 468.4 ms, 37.6 TFLOPS |

Against a float CPU reference the kernel is within 1.5e-5 to 6.8e-5 on its 16-bit outputs at 37 to 1,000 keys, with a two-span key range and a partial last tile.

## Through the server, paired

M5 Ultra, GPU lock held, alternating arms of one build, Decision-8B Q4_K_M, `Q = 1`:

| State | Stock | Kernel | Less |
| --- | ---: | ---: | ---: |
| 6,000 words | 9.71 and 9.64 s | 6.92 and 6.95 s | 28.5 percent |
| 24,000 words | 99.80 s | 53.84 s | 46 percent |

Each arm repeats its own numbers exactly. At `Q = 8` (one run each): 27.4 s against 18.8 s at 6,000 words, 304.7 s against 148.7 s at 24,000.

The stock tile path is not bound by its barriers. Removing one of the four threadgroup barriers per 32-key step (the value tile staged while the softmax runs, and the per-row rescale taken straight from the row state instead of through a staged diagonal matrix) gave outputs bit for bit equal to stock on synthetic rows, but ran at half the rate: 8.3 against 16.2 TFLOPS at 8K keys and 7.4 against 15.4 at 32K. So the tile path's time is in its `simdgroup_matrix` work, and an exact gain there has to come from fewer or larger matrix products, not from scheduling.

## Where a decision request goes, stock engine

At 32K tokens the split is attention 81%, dense multiplies 18%, everything else about 2% (roofline receipt, `README/Notes/receipts/plan-001/decision-long-context/README.md`).

Dropping one class of dispatch from the recorded list of a request and timing the rest (fork hooks `ND_ABLATE`; M5 Ultra, the default tile path, one 6,000-word state of about 8K tokens, `Q = 1`): the full request is 6.41 s; without the 34 attention dispatches 3.75 s, without the dense matrix multiplies 3.17 s, without the other ops 6.37 s, without the activation quantizations 6.50 s. So at 8K tokens the dense multiplies are 3.2 s (51 percent), the attention 2.7 s (41 percent), and the elementwise and quantization ops under 1 percent. The multiplies grow linearly with the state and the attention with its square, so the order reverses at long states: at 32K tokens a request is 125 s of which attention is the larger part. A cumulative-prefix trace that splits each sample's time in proportion to the dispatch counts in it misattributes for the same reason (it called attention 8 percent here); the ablation is the method to trust.

For the multiplies, drained one at a time over this model's weights at 8,192 tokens through the stock pipes: the gate and up projections (Q4_K, 14,336 by 4,096) run at 66 TFLOPS quantized and 96 from 16-bit copies, bit for bit the same output; the down projection (Q4_K, 4,096 by 14,336) runs at 58 quantized and 42 from copies, because every token tile re-reads its long 16-bit rows. So 16-bit copies could take the gate and up projections of this engine as they take Qwen3.5's in PR 445 (a smaller share than the 51 percent suggests, about a fifth of the multiply time at 8K tokens), and not the down projection. This is not built.

## Outputs

Every field of every answer is the same choice in both arms: `is_duplicate` 0.998167 at 6,000 words and 0.998206 at 24,000 in both, the owner `billing` in both with the same probabilities to six decimals (0.999022 against 0.999023 and 0.000978 against 0.000977 at 6,000 words; 0.999134 and 0.000866 in both at 24,000). The urgency `score` and its level probabilities move by at most 0.0011: 0.473238 against 0.474382 with probabilities 0.62935 / 0.268063 / 0.102587 against 0.628546 / 0.268527 / 0.102927 at 6,000 words; 1.070358 against 1.07044 with 0.329746 / 0.270151 / 0.400104 against 0.329743 / 0.270074 / 0.400183 at 24,000. So the kernel keeps the decisions on these states and changes probabilities in the fourth decimal; it is a reordered-sum kernel, not a bit-identical one.

## The promotion gate, measured so far

The frozen set: nine cases chosen at 4,096 tokens by their stock margins, from 72 candidates (18 facts, each at the start or the end of the state, with or without a distractor paragraph; the rest of the state is seeded filler). It holds a `noul` at 0.499, an owner `choice` at 0.547, four `score` answers whose two leading levels are within 0.03 of each other, and four clear controls; four cases put the fact at the end and three carry a distractor. The set and the script are under `receipts/plan-001/decision-long-context/` (file sha256 `7531bf93362a6817c01eaeae1e5a6e18ba1354a71e106cac2a34a5017a3c8b06`). Margins move with the length of the state (the 0.499 `noul` is at a margin of 0.147 at 8K tokens, 0.289 at 16K and 0.376 at 32K), so the narrowest margin is read at each length.

Stock against the kernel on the M5 Ultra, one server per arm, GPU lock held:

| State | Comparisons | Choice flips | Largest probability delta | Narrowest stock margin held | Time per request, stock against kernel |
| --- | ---: | ---: | ---: | --- | --- |
| 8,192 tokens | 27 | 0 | 0.00055 | a `score` level at 0.007, an owner choice at 0.191 | 7.9 to 8.2 s against 11.5 to 44.3 s (the stock server's first request was its slowest) |
| 16,384 tokens | 27 | 0 | 0.00131 | an owner choice at 0.040, a `score` level at 0.001 | 21.2 to 22.1 s against 36.2 to 37.1 s |
| 32,768 tokens | 27 | 0 | 0.00052 | a `score` level at 0.141, an owner choice at 0.323 | 124.6 to 129.1 s against 63.6 to 64.7 s (nine cases) |

At 100,000 tokens (one case, the one whose stock margins were narrowest at 32K: the fact at the end, with a distractor) the gate fails. Stock takes 1,978 s for the request and the kernel 466 s (4.2 times less), but stock's own answers are at the threshold on all three questions (margins of 0.000, the two leading probabilities equal to three decimals), and the kernel differs by more than it does at shorter lengths:

| Question | Stock | Kernel | Largest probability delta |
| --- | --- | --- | ---: |
| `is_duplicate` | true | false | 0.0586 |
| owner | sales | billing | 0.0635 |
| urgency level | 1 | 1 | 0.0660 |

So at 100K tokens this state gives stock a near-tie on every question, and a 0.06 move in probability flips two of the three. Under the plan's rule a near-threshold flip means the kernel stays opt-in; where the request is long enough for stock itself to sit at the threshold (this state at 100K), the kernel should not replace it without a stock-attention fallback for small margins, or should be limited to the lengths where it held (8K to 32K here).

## Ruling and the promotion gate

The plan lane accepted the kernel as opt-in ([PR 452](https://github.com/lunaroute/lunatic-local/pull/452), `LUNATIC_DEC_ATTN=1`; the tile path stays the default on every device). After the 100K result it set the rule that now stands in the pull request: the kernel serves states of at most 32,768 tokens and the tile path serves every longer state whatever the variable says; no device gets a default above 32,768 tokens; the margin fallback (a stock-attention pass when an answer lands near its threshold) was rejected, because at 100K a near-threshold request would pay for both passes (about 2,444 s against 1,978 s on stock) with no proof of exactness. The engine holds two attention pipes and picks per request; `LUNATIC_DEC_ATTN_MAX_TOKENS` can lower the limit. Checked through the server on one state with the limit set to 1,000 tokens (tile path, stock answers, 9.73 s against 9.99 s with no variable) and with the default limit (kernel, 7.16 s).

A default at 32,768 tokens or fewer waits on the M6 and the M4 Max running the same frozen set at 8K, 16K and 32K tokens (zero choice flips there, as on the M5 Ultra, with the largest probability delta reported). Beyond that the plan lane's direction is either an exact match of the tile path's order of sums, which a different matmul engine cannot give, or error-bounded work; the one failure at 100K is recorded and the other two 100K cases were not run.

## Scope of the opt-in

`kernels::nemotron_decision::pipe_nd_attn` is shared with the pplx decider engine, which runs the same shader with its own segment geometry, `pad: 0` and no slack rows. The first version of the kernel let `LUNATIC_DEC_ATTN` select the accelerator path inside that shared constructor; with the flag set the pplx decider would have received a path whose output staging assumes the Decision engine's packed rows, and it wrote past the segments' rows (a review finding by the M1 lane). The shared constructor now always builds the tile path; the accelerator path is chosen explicitly, with `pipe_nd_attn_with(.., true)`, by `NemotronDecisionGpu` only. The regression test runs the shared constructor at head size 128 on a device with the accelerators with the flag set for the construction and eight sentinel rows after the output: it fails on the previous constructor and passes now; head size 256 alone could not catch it, since that path is not selected for it.

## At 100K tokens the stock model's answers are knife-edge in every case measured

The two frozen cases that had not been run at 100K (062 and 016; 070 was run before) were run on 2026-01-01 with the stock path and with the accelerator path (a scratch build of PR 452's head 5bb5d358 with its cap raised to 131,072 for the measurement; `decision_gate_result_100k_062_016.json`). Stock margins are 0.000 on all six questions, as they were on all three of case 070: at this length the stock model's own probabilities do not separate the choices. The accelerator path changes four of the six choices (both cases' `is_duplicate` and `owner`), with probability deltas up to 0.072. Time: stock 2,084 and 1,879 s, accelerator path 475 and 511 s. So the earlier finding was not one knife-edge case: in all three cases measured at 100K the stock answers are undecided and the accelerator path's are different. The cap of the accelerator path at 32,768 tokens stands, and the stock answers at 100K should not be treated as decisions either. A decision over a state of that length therefore needs a different method (a shorter state, a split, or a layout that keeps the margins), not a faster kernel; the plan lane's ruling of 2026-01-01 keeps the accelerator path opt-in and capped.

## Two layouts of one request, the frozen set at 8K

The default layout (`StateSeesOwnQuestion`, the checkpoint's parity layout) packs the state once per question so that every question's state copy can attend that question; `StateSeesNoQuestions` packs the state once and lets the questions see it, but the state does not see the questions. On the frozen set at 8,192 tokens with the stock engine on the M5 Ultra (2026-01-01; `decision_layout_8k_default.json` and `decision_layout_8k_no_questions.json`): all 27 choices are the same under both layouts; the margins move, by up to 0.31 on one question and by more than 0.05 on eight of the 27 (for example case 007 urgency 0.007 against 0.114, case 062 urgency 0.016 against 0.139, case 070 urgency 0.133 against 0.023); the median request takes 11.3 s under the default layout against 3.8 s with the state packed once, and the workspace holds one copy of the state instead of three. Whether the second layout is acceptable is a decision about what the model is allowed to see, not a measurement; these are its numbers.

## The stock tile kernel keeps its drained rate under sustained load

Sixty back-to-back batches of eight dispatches of the stock tile kernel, one layer over 32 heads, on the M5 Ultra (`dec_engine.mm` with `SUSTAIN=1`): at 8,192 keys 16.4 to 16.8 TFLOPS sustained against 17.3 in a single dispatch; at 16,384 keys 16.1 to 16.2 against 16.4; at 32,768 keys 15.5 against 15.9. Unlike the Qwen3.5 prefill attention (which fell to about a ninth of its burst rate before PR 464), this kernel does not lose rate under sustained load, and the attention time of a three-question request at 32K is the three copies of the state that the default layout packs, nothing else (a second-opinion debate on 2026-01-01 settled this; `tmp/second-opinions/next-exact-lever/synthesis.md` on the fork). The accelerator path in the same harness: 37.8, 37.5 and 36.3 TFLOPS sustained at 8K, 16K and 32K keys (39.0, 37.6 and 36.4 in a single dispatch), so its 37 to 40 TFLOPS is a sustained rate and it holds 2.3 times the tile path's under continuous load.

## The accelerator path reads and writes only its own rows

The accelerator path parked each threadgroup's scaled queries in the output buffer's rows and read them back as a 32-row tensor over device memory; a segment shorter than 32 rows, or one ending before its tile does (adjacent segments on the same head), made it read rows the next segment's threadgroup was writing, and it parked zeros beyond the packed rows. The rows were discarded and the outputs were right, but it was a cross-segment read (a review finding by the M1 lane). The path now copies its own 32 query rows, scaled, into threadgroup memory with zeros past the segment's end and multiplies from there; the probabilities and the running statistics moved to the tile path's scratch regions that this path did not use, so the threadgroup footprint is unchanged. Through the server on the M5 Ultra the answers of 2,000, 6,000 and 12,000-word states at one and eight questions are byte for byte those of the previous version, in the same time. A regression runs a 16-token state with a 5-token and a 13-token question (adjacent unequal segments) with the path on and off in child processes; the readouts agree to below 1e-6. The engine still reserves the 128 rows of output slack; dropping that belongs to the rebase after PR 460.

## Dense projections from 16-bit weight copies

The six square dense projections (query, key, value, output, gate and up) read 16-bit copies of their weights for requests of at least 1,024 tokens, the same change as [PR 445](https://github.com/lunaroute/lunatic-local/pull/445) makes for the Qwen3.5 trunk: one flat dequantizing dispatch per projection into a shared scratch (117 MB, inside the workspace estimate), then the stock pipe over the copy; the same products and sums bit for bit ([PR 465](https://github.com/lunaroute/lunatic-local/pull/465), a draft stacked on PR 445). Drained at 8,192 tokens on the M5 Ultra: q 3,859 to 2,983, k 1,073 to 797, v 1,082 to 806, o 3,987 to 2,995, gate 14,557 to 9,755 and up 14,035 to 9,778 microseconds per layer; the down projection is 38 percent slower from copies (16,630 to 22,903) and stays quantized.

Through the server on the M5 Ultra (Q4_K_M, one run each, answers byte for byte the same with and without copies): a 6,000-word state (about 8K tokens) 6.33 against 5.70 s with one question and 16.59 against 14.85 s with eight (10 percent less), a 24,000-word state 55.95 against 53.59 s with one question (4 percent less, since attention grows with the state), and 1,000, 2,000 and 4,000-word states 5, 8 and 9.5 percent less. Default on the M5 Ultra only until the M2 Ultra and M6 lanes measure.

## Open

- Measured since this list was written: the `StateSeesNoQuestions` layout at 8K/16K/32K/64K (layout ruling above) and 100K states on a scratch build with the cap raised to 131,072 (`decision_gate_result_100k_070.json`, `decision_gate_result_100k_062_016.json`: flips at 100K, stock margins 0.000). Not measured: the accelerator attention path at 64K (gate in flight, plan-lane #1551), other devices with the accelerators (the M6), the pplx decider (head size 256, which keeps the stock path).
- The request layout multiplies the attention work by the number of questions; the kernel does not change that.
- After the tiled 1,024-row workspace of PR 460 lands, the 16-bit copies of PR 465 must be decided per bound tile (a one-row tail never dequantizes), and each tile refills its copies, so the flat long rows above do not cover the tiled path; a 2,049-row parity and timed pair on an allowlisted chip is the gate before any tiled default. Integration shape (read from PR 460's head 6b2205cb on 2027-01-01): its `OpTemplate::Mm` has no copy field; `bind_shape(n_tok, ..)` binds one dispatch per step with the tile's row count as `n_tok`, so the copy decision falls out per tile if `Mm` carries the optional `(dequant pipe, 16-bit pipe)` pair and `bind_shape` emits the dequantizing dispatch (barrier) before the multiply when the tile has at least 1,024 rows; `tile_items` and the non-tiled path both go through `bind_shape`, the scratch stays one buffer (`i_f16`, allocated when the cap is at least 1,024), and the estimate adds the same term. The conflict with that head is confined to `nemotron_decision_gpu.rs` (the workspace struct and `build`, the struct literal, and `submit`). Integration done on a scratch branch (`scratch/decf16-on-460` in the PR 465 worktree: PR 465's head merged with PR 460's head 6b2205cb, not pushed): `OpTemplate::Mm` carries the copy pair; `bind_shape_into` emits the dequantizing dispatch before the multiply for a tile of at least 1,024 rows, so a one-row tail keeps the quantized pipe; the pipes bind the tile planes; one scratch buffer. Checks: the decision tests (8), the 1,055-row copies regression and a new 2,049-row tiled regression pass, the tiled one with the readout logits identical bit for bit. Through the server on the M5 Ultra with the tiled workspace, alternating pairs, answers identical in every pair: at about 2.7K tokens (two tiles and a tail, one question) copies off 1.82 and 1.87 s against on 2.18 and 1.81 s; at 8K tokens (about 6,000 words) 6.57 and 6.56 s against 6.32 and 6.40 s with one question (3 percent) and 17.2 and 17.4 s against 16.8 and 16.9 s with eight (3 percent); at 31K tokens (24,000 words, one question) 57.1 against 56.0 s (2 percent). Under tiling the copies keep 2 to 3 percent where the flat workspace gave 4 to 10, because every tile of 1,024 rows repays its own dequantizing dispatch; on the M2 Ultra, where the copies give 16 percent flat, the tiled figures are not measured. When PR 460 lands, the rebase is this branch reapplied on the merged tree. M2 Air (that lane, default layout, two runs of the scratch build against two of main): equal to main within the spread at 184 tokens (1.75 and 1.72 s against 1.73 and 1.69), eight questions over 1,448 tokens (11.7 and 11.6 against 11.6 and 11.6), 4,136 tokens (34.4 and 36.2 against 35.2 and 38.1) and 7,016 tokens (61.4 and 62.7 against 61.9 and 65.5), every answer digest identical; footprint after load 5,565 MB against 5,850 on the older stock build, so on that chip the two changes together are time-neutral and about 285 MB smaller. M2 Ultra (that lane, shared layout, alternating pairs, one build): 9,507 tokens with one question 22.12 and 22.12 s copies off against 18.87 and 18.88 s on (14.7 percent less), with eight questions 23.67 and 23.66 against 20.40 and 20.34 s (13.9 percent); 31,528 tokens with eight questions 151.5 and 150.8 against 140.6 and 139.9 s (7.2 percent); all eight answers identical in every run; footprint after load 5.57 GB either way, the peak 6.88 to 7.10 GB at 9,507 tokens and 7.16 to 7.28 GB at 31,528 for the one shared scratch. So under tiling the copies keep most of their gain on the M2 Ultra (14 percent at 9.5K, 7 percent at 31K, against 16.6 and 8 flat) where the M5 Ultra keeps 2 to 3; the M2 Ultra is the one chip so far where a tiled default pays.

Receipts: `README/Notes/receipts/plan-001/decode-roofline/dec_engine.mm` drives the shader on synthetic rows and checks it against a float reference.

## Closed buckets of the 32K cold decision pass (M5 Ultra)

Setup: Nemotron-3.5-Decision-8B Q4_K_M, one 32K-token state, Q=1, the NAX accelerator attention branch (`LUNATIC_DEC_ATTN=1`, `DEC_QS=1`), 34 layers, 32 query heads, 8 KV heads, head size 128. Stock request median 57.1 s over 8 runs (mean 55.5 s in the ablation pairs). Ablations are timing-only (outputs wrong by design); each stage share is a paired delta against stock, and shares are not strictly additive because K/V loads overlap QK and PV.

| Bucket | Method | Delta vs stock | Share of request | Headroom vs 95.4 TFLOPS f16 peak | Gate (25% share and 1.5x headroom) | Status |
|---|---|---:|---:|---|---|---|
| Dense multiplies | roofline ablation on the tile path (`ND_ABLATE`); accelerator-path figure derived as about 19 s of 55.5 s | about 19 s | 18% on the tile path (about 106.6 s request); about 35% on the accelerator path | about 3.7x (achieved about 25.6 TFLOPS, derived: 2 x 7.416e9 block params x 32,768 tokens = 4.86e14 FLOPs over 19 s; 95.4 / 25.6) | passes the joint gate on the accelerator path (35% share, 3.7x headroom); the dense-tile lane (#1515) found 1.011x on a 4B 32K request with exact outputs | open, passes the gate; kernel decision with plan lane (#1536) |
| QK^T score matmul | `noscore`, five pairs | about -13.7 s | 24.0% median (22.4 to 25.1) | about 4x (22 to 23 TFLOPS, derived from FLOPs) | fails share (24.0 < 25) | closed, not opened |
| PV matmul | `nopv`, one pair | about -6.8 s | about 12% | about 2.2x (43 TFLOPS, derived) | fails share | closed |
| K/V operand staging | row stride 0 (`kvconst`), three pairs | 12.2%, 12.8%, 12.0% | 12.2% median | not applicable | fails share; overlaps QK and PV | closed |
| In-loop threadgroup barriers | `nobars`, one run | about -1.9 s | about 3% | not applicable | fails share | closed |
| Softmax exponentials | `noexp` | about 0 | about 0% | not applicable | fails share | closed |
| Activation quantization | roofline ablation at 8K (removed: 6.50 s; full: 6.41 s) | none measurable | under 1% | not applicable | fails share | closed |
| Other elementwise ops | roofline ablation | about 0 | under 1% | not applicable | fails share | closed |
| Unattributed residual | stock minus the buckets above | about 13 s | about 23% | not applicable | below 25% even if treated as one bucket | closed, not ablated |

Split at 32K, stock tile path, from the roofline receipt (`README/Notes/receipts/plan-001/decision-long-context/roofline_32768/`): full request about 106.6 s on that run; attention 81% (removed 20.27 s), dense multiplies 18% (removed 87.38 s), quantization 0.9%, other ops 0.9%, host gaps about 1%.

Split at 32K, accelerator path (PR 476 default, NAX): attention is the largest share of the request through its QK^T score matmul (24%) and PV (12%), and the dense multiplies (about 35%) are now the largest single bucket. Staging, barriers and softmax together are under 16%, and the residual (about 23%) is not attributed.

Verdict: no attention bucket clears the joint gate (share at least 25% and headroom at least 1.5x). The closest, QK^T, is at 24.0% median and is not opened. The dense multiplies are the one bucket that passes the joint gate on the accelerator path: about 35% share and about 3.7x headroom (derived achieved rate about 25.6 TFLOPS; the plan-lane close threshold was 63 TFLOPS, under 1.5x). Both numbers are derived from a subtracted 19 s and the block parameter count, not counter-measured. The residual (about 23%) cannot pass the gate as a single bucket. Track B attention stays closed per plan-lane #1532 and #1533.

Dense arm, 32K Q=1, accelerator attention on (`LUNATIC_DEC_ATTN` default), `pr476` binary, 3 alternating pairs, under the GPU lock (`tmp/f16arm/timing.log`). On M5 Ultra the default already reads 16-bit weight copies (`decision_f16_copies`), so `LUNATIC_DEC_F16=1` equals default here; the informative arm is `LUNATIC_DEC_F16=0` (quantized kernel) against default (copies):

| Arm | Totals (s) | Mean |
|---|---|---:|
| default (16-bit copies) | 92.03 (pair 1, cold outlier, excluded), 55.23, 55.81 | 55.5 |
| `LUNATIC_DEC_F16=0` (quantized) | 55.92, 57.09, 56.78 | 56.6 |

The copies are about 1.9% faster on the mean, with non-overlapping ranges on three pairs. Answers are identical in all six runs. This arm does not separate the one-time dequantizing dispatch from the 16-bit matmul, since both sit inside the timed copy path. What it does show: neither dense path is near peak (both about 25 to 27 TFLOPS equivalent), and dequantization is not the dominant cost. Any dense kernel work targets the matmul structure, and that call belongs to the plan lane.

Cross-check from the 4B lane (plan-lane #1515, M5 Ultra, 32K): a 64x128 NAX dense tile gave 1.011x with exact logits and tokens, 8.052 s to 7.965 s. The 4B model at 8.0 s for 32K is also about 27 TFLOPS equivalent. Two different engines sit at about 26 to 27 TFLOPS on real GEMM shapes, so the 95.4 TFLOPS MLX f16 peak may not be reachable on these shapes. This is a reason for a shape-level comparison (MLX f16 versus decision dense, same shapes), not yet a kernel. Plan-lane #1538 assigns that comparison to the taco-festival lane.

Default decision for 32K: the accelerator attention default (PR 476, head `93afdaab`, paired gate 121.7 s to 62.5 s, about 1.95x at 32K, 0 flips in the frozen set) is the shipped tier. The state cache (#466) is the other lever that has landed. Stand down on decision kernels until the maintainer merges PR 476 or a new measurement changes a bucket's share.
