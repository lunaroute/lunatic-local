# Nemotron on Intel Arc B390

Core Ultra X7 358H, 32 GB UMA, Mesa ANV 26.3.1 on AC. One Vulkan process at a time, context 32,768, one slot. [Raw Responses observations, Decision payloads and latencies](nemotron-3.5-arc-b390-2026-12-21.json). Nano-4B and Decision-8B are Q4_K_M; Lightning-30B-A3B (IQ4_XS) is covered at the end; Super and other quants are not covered.

| Hugging Face checkpoint | Revision | File SHA-256 | `info` estimate |
|---|---|---|---:|
| `lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF` | `f4732c3cd1c961777138b226030e6c17f6f7db84` | `083af225449463dd7c38bebc888f9dcad187b834d8b15e08c297dda37c968b50` | 3.75 GiB |
| `ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF` | `be8a762f2ec4572a4e1498fd080c122e4cdbda04` | `70d8ea741be0d1a896dac4b4dc57c750ac62a994dc919e5c47e6c72e8c0a0768` | 5.21 GiB |

## Nano generation

Mean Responses decode tok/s over two fresh processes per build in A/B/B/A order (`2faa256` → `b352cbf`). Same prompts, seed 42, text hashes, token counts and zero cached tokens across runs. Each paired gain exceeded both within-build spreads. No external draft. The standard greedy coding prompt stopped at 30/96 in two baseline runs; the greedy control uses the essay instead, without changing the length check.

| Request | Base | Candidate | Change |
|---|---:|---:|---:|
| Sampled code, 128 tokens | 32.82 | 35.56 | +8.3% |
| Sampled prose, 128 tokens | 32.27 | 35.51 | +10.0% |
| Greedy prose, 96 tokens | 32.85 | 36.63 | +11.5% |

A separate final rerun after the long-prompt fix (`nano_final` in the archive, F1/F4 `2faa256`, F2/F3 `430074c`) matched all short fingerprints. Sampled code 32.80 → 35.36 (+7.8%) and prose 31.53 → 34.81 (+10.4%) cleared repeat noise again. Greedy 33.86 → 36.50 did **not** clear the 2.48 tok/s base spread in both pairs; treat its gain as inconclusive. The earlier B1/B4 base and B2/B3 candidate measurements above are not pooled with this run.

The scalar decoder already computes the next ID. The profiled greedy request discarded 90 full 512 KiB reads before the change and needed none afterwards. For sampled code/prose the median transfer took 1,771/3,540 µs before and 26/24 µs after (127 rows per case). Only decode logits prefer coherent cached Intel UMA memory. The shared prefill scratch, bank updates, verification and sampling arithmetic are unchanged.

Two inherited parity failures were not quantization errors. On first use the Mamba scan saw nonzero values in 16,384/16,384 dense Q5_0 and 728/16,384 MoE Q8 synthetic state entries. Initializing the engine like a reset raised CPU/prefill cosine from 0.997363 to 0.999999 and 0.024605 to 1.000000 respectively. The real Nano CPU check gave the same top ID (1050) in both builds: prefill cosine 1.000000, max error 0.006479; scalar 0.999837, max error 0.191158. This is not bit-exact CPU/GPU parity. In a separate base/candidate GPU comparison, all 8,650,752 f32 scores matched bit-for-bit (33- and 512-token prompts using `(193*i + 997) % 30000`, one prefill and 32 scalar steps each). The next full row after greedy generation matched replay with public `step` calls.

### Long prompts

Both the original base and `b352cbf` lost the Vulkan device on the first long request. Linux `xe` reported a timed-out job; the local compute limit was 5 s. `430074c` splits Intel Linux prefills above 512 tokens into submissions of at most 64 dispatches with continuation barriers. This preserves the 2,048-token chunks, matrix shapes and recurrent state. With the split, processing a late chunk took 6.3 s in total across four submissions, without a reset.

In the archive, `SL` is the base with only the split and `FL` is `430074c`. Both matched on the 9,129- and 9,130-token inputs (256 outputs, zero cached each). This is a functional check, not a long speed comparison or a guarantee at 32K. Reproduce on the fixed revision after the short requests:

```sh
(git show 2faa256:crates/model/src/sample.rs; git show 2faa256:crates/vk/shaders/gemv_q8.comp) > /tmp/nano-prefix.txt
python3 scripts/bench_qwen4_b390.py --port 18099 --context-file /tmp/nano-prefix.txt
```

## Decision inference

No generation or performance change for Decision. The default `state_sees_own_question` layout was used. In separate profiling, four 4,096-element readouts took a median 0.49 ms to transfer and 2.42 ms to score against 256 labels, a small fraction of end-to-end latency. We did not change the layout or arithmetic for a speed claim.

Mean HTTP wall ms across four fresh processes (same code path). Each served `/v1/decisions` then `/v1/systemone`; only the very first request per process is cold. Warm means the engine and workspace are reused, not a prefix-cache hit. Every probability matched by question name across ordering and repeats within its own endpoint. The two APIs serialize state differently.

| Endpoint | First single | Four | Reversed four | Warm single | Warm four |
|---|---:|---:|---:|---:|---:|
| `/v1/decisions` | 503 | 1,421 | 1,512 | 444 | 1,543 |
| `/v1/systemone` | 401 | 1,336 | 1,337 | 397 | 1,324 |

**Intel Xe `SWAP_GRID` (#430 follow-up, 2027-01-01):** the `qwen4_mm` dense projections now
dispatch token-tile-major on `coop_mat_i8_xmx` (`LUNATIC_DECIDER_SWAP=0` opts out; bit-identical
answers): 3-question warm `959–1,290 → 822–974 ms`, 628-token 1-question `1,827–2,352 → 1,606–1,646 ms`.
**Intel Xe int8 XMX dense GEMMs (2027-01-01):** the same seven per-layer projections now run
`gemm_kq_xmx` (t64, token-tile-major grid) with per-32-block Q8 activations (`VIT_OP_QUANT_Q8` after
each RMSNorm and SwiGLU) for `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_XS` weights with `k % 256 == 0`
(`LUNATIC_DECIDER_INT8=0` opts out; the HF `NVFP4` dir has no int8 XMX format and stays on `qwen4_mm`).
The tile stays 64×64 for every batch size, so Q=1 vs Q=3 remains exact (`<= 1e-6`).
**Watchdog-sized submissions (2027-01-01):** the Vulkan `mistral3` engine used to record the whole
34-layer forward into one command buffer and submit it as a single job. On this `power_saving` iGPU
the Xe job watchdog kills any submission over ~5 s with `The logical device has been lost`, so long
contexts broke: a 1,628-token state (10,000 chars) returned HTTP 500 in 5.4 s, while 729 / 1,028 /
1,329-token states were fine at 1.7 / 3.0 / 4.6 s (the same failure also hit `LUNATIC_DECIDER_INT8=0`
and predates the int8 path). `NdWorkspace::submit` now records the forward with `record_chain` in
32-dispatch chunks (`submit_chain`, one queue submit per chunk with a continuation barrier, 9→18
chunks for 546 steps); 1,628-token and 2,228-token states now succeed at `6.5–6.7 s` and
`11.3–11.7 s`, warm short requests are unchanged (`423–440 ms`), and the exact Q=1/Q=3 invariance test
still passes. Paired A–B–A–B
`/v1/systemone` medians (2 alternating server pairs, 4 requests per point): GGUF `Q4_K_M` tiny 127-tok
`243 → 173 ms` (`1.40×`), short 3-question `877 → 681 ms` (`1.29×`), 628-token state (506 tok)
`1,253 → 1,019 ms` (`1.23×`). W8A8 shifts probabilities ~1–2 points (`urgent 0.126 → 0.106`, `team
support 0.99926 → 0.99927`, same top answers); real-checkpoint GPU-vs-CPU parity `cos=0.999999
mad=0.074` with int8 vs `cos=1.000000 mad=0.029` opt-out (same argmax), so the test's Xe int8 tolerance
is `cos > 0.9995, mad < 0.15`. Design, measurements, proxy-mode verification and the watchdog fix:
[`docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md`](../../docs/superpowers/specs/2027-01-01-arc-b390-decision-engines-proxy-watchdog.md).
**HF safetensors dir:** `nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4` (`model.safetensors` 7.09 GB +
`config.json` + `tokenizer.json`) imports once into `.lunatic-nemotron-decision-v1-native.{gguf,qsc}`
(2.15 + 5.05 GB) and serves on `vulkan (nemotron-decision)`: `info --ctx 4096` → `34 layers, hidden 4096,
ff 14336, heads 32/8 hd 128, ctx_limit 131072, vocab 131072, quant=native weights=4.71 GiB`; 3-question
warm `920 ms` (`1,292 ms` with `LUNATIC_DECIDER_SWAP=0`), 628-token `1,748 ms`, answers match the GGUF
Q4_K_M within quantization noise (`dup 0.99913` vs `0.99907`, `billing 0.9988` vs `0.9987`, `urgency 1.94`
vs `1.92`). Real 8B GPU-vs-CPU parity on Arc (`NEMOTRON_DECISION_GGUF=<gguf> cargo test --release --locked
--features vulkan -p model --test nemotron_decision nemotron_decision_real_8b_gpu_vs_cpu_parity -- --ignored`):
`cos=1.000000 mad=0.029469` with `LUNATIC_DECIDER_INT8=0` (`cos=0.999999 mad=0.074` with the default int8 XMX dense GEMM). The Perplexity `pplx-decider-v4` models on the same Vulkan stack are
covered in [`recipes/pplx-decider/pplx-decider-arc-b390.md`](../pplx-decider/pplx-decider-arc-b390.md).
**AMD Strix Point (Radeon 890M RADV)** runs the same GGUF and HF NVFP4 checkpoints with `qwen4_mm`
`SWAP_GRID` and int8 `gemm_kq_wmma` (row-major) plus token-scaled `record_chain` submissions so
amdgpu's 2 s ring timeout no longer wedges >256-token requests — see
[`recipes/pplx-decider/pplx-decider-rdna35.md`](../pplx-decider/pplx-decider-rdna35.md).

## Nemotron-3.5-Lightning-30B-A3B (IQ4_XS, inline MTP)

`nemotron_h_moe`: 52 trunk blocks + inline `blk.52.nextn.*` MTP (53 blocks in the file), 128 experts top-6, hidden 2688, expert FF 1856; `bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF: NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf` (`17.62 GiB`; experts `IQ4_NL`/`Q4_0`, dense `IQ4_XS`/`IQ4_NL`/`Q5_K`/`Q8_0`). Runs on the same Vulkan `nemotron_h` engine on Intel XMX with **no kernel change**; `Q4_K_M` (`23.5 GiB`) does not fit this 23.16 GiB heap, the `IQ4_XS` quant does.

```bash
hf download bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF \
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf --local-dir models/nemotron-lightning-30b
./target/release/lunatic-local info models/nemotron-lightning-30b/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf --ctx 4096
./target/release/lunatic-local serve models/nemotron-lightning-30b/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-IQ4_XS.gguf \
  --host 127.0.0.1 --port 18094 --ctx 4096          # `--no-draft` for plain M=1
```

`info --ctx 4096`: weights `17.43` GiB, kv `0.03`, state `0.23`, fixed `0.48` → **`18.17 GiB / card`** of the `23.16 GiB` heap (first run builds the `.qsc` sidecar, 417 tensors). Engine line: `vulkan (nemotron_h/mtp)` by default, `vulkan (nemotron_h/plain)` with `--no-draft`; `serve` uses the inline MTP draft by default. Measured greedy (`temperature: 0`, default 8-thread CPU for tokenization; GPU is the Arc):

| Check | Result |
|---|---|
| Decode, counting prompt (`Count from 1 to 30: 1, 2, 3,`, 48 tok) | MTP **`20.4 ms/tok` = `48.9 tok/s`** vs `--no-draft` `26.0 ms/tok` = `38.4 tok/s` (**1.27×**) |
| Decode, prose (`Write a short paragraph … Roman Empire.`, 64 tok) | MTP **`23.1 ms/tok` = `43.2 tok/s`** vs `--no-draft` `26.0 ms/tok` = `38.4 tok/s` (1.12×) |
| Output parity | MTP and `--no-draft` produced **identical outputs** on both prompts (48 and 299 chars) |
| Prefill | `624` tok `1.15 s` (≈545 tok/s), `2,984` tok `5.56 s` (≈537 tok/s), `11,864` tok (ctx 32768) `44.2 s` (≈268 tok/s), no device reset |
| Long-context recall | prompt with needle `The secret code is 7519.` at 2,984 and at 11,864 tokens → **` 7519.`** both times |
| `/v1/decisions` | works (`dup 0.804`, `team billing`), `2.6 s` cold |

The `nemotron_h_moe` MoE expert path (IQ4_NL/Q4_0 experts on `Q4_MOE_IQ4NL`/`Q4_MOE_Q4_0` grouped prefill + `gemv_id_misc` decode) and the Mamba-2 + NoPE-GQA layers need no Intel-specific shader; the same 64-dispatch submission split that Nano-4B needs for long prefills (>512 tokens) applies here (11.9K-token prefill completes).

## Reproduction

Set `NANO` and `NEMOTRON_DECISION_GGUF` to the respective absolute GGUF paths. Build each revision separately and reuse its checkpoint's `.qsc`. Do not run the server concurrently with the tests.

```sh
export NEMOTRON_DECISION_GGUF
cargo build --release --locked --features vulkan -p lunatic-local --bin lunatic-local --bin perf_nemotron
cargo test --release --locked -p model --test nemotron_h --test nemotron_decision -- --include-ignored --test-threads=1 --nocapture
target/release/perf_nemotron --vulkan --model "$NANO" --ctx 32768 --pp 512 --n-gen 128 --check-cpu-parity
target/release/lunatic-local serve "$NANO" --host 127.0.0.1 --port 18099 --ctx 32768 --slots 1 --no-mmproj
```

In another terminal, run these calls from the checkout with the [strict SSE checker](../../scripts/bench_qwen4_b390.py). Decode is `(tokens - 1) / (last_delta - first_delta)`; wall rate includes the prompt.

```sh
PYTHONPATH=scripts python3 - <<'PY'
import bench_qwen4_b390 as b
b.run(18099, 'warmup', 'List all US states in alphabetical order.', 0, 24)
for case in [('code', b.CODE, 1, 128), ('prose', b.PROSE, .7, 128), ('greedy', b.PROSE, 0, 96)]:
    print(b.run(18099, *case))
PY
```

For Decision, substitute `"$NEMOTRON_DECISION_GGUF"` in the serve command. POST each archived `four_question_request` as JSON to the named endpoint, taking first just `duplicate`, then all four, reversed, `duplicate` and all four again. Check `answers` by name including each option's probability, not just the winner. The ignored real-model parity test prints a hardcoded Q8_0 label; the path supplied here was Q4_K_M (four candidate scores, cosine 1.000000, max error 0.029469).
