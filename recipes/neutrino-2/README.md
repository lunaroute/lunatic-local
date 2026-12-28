# Neutrino-2 on Apple silicon (and NVIDIA CUDA)

Powered by Neutrino, Fermion Research

> **NVIDIA CUDA (RTX 3090 `TP=1` / `TP=2`, Blackwell, DGX Spark)** is documented in
> [`neutrino-2-rtx3090.md`](neutrino-2-rtx3090.md): the same `FV51MAC1` checkpoint directory
> runs through a zero-`cuBLAS` CUDA engine (`crates/cuda/src/neutrino.rs`,
> `crates/cuda/cu/neutrino_ops.cu`) with fused expert decode, NF4/NF5 projections, FP16 KV,
> optional EAGLE3 draft and `--tp 1|2`. `probe`/`catalog`/`info` list `neutrino-2` on both
> Apple Silicon and the CUDA targets. The notes below cover the Apple Silicon Metal backend.

Lunatic reads the FV51 Mac checkpoint directly with Rust and Metal.
The runtime is independent of the Fermion library and Python. This experimental
backend supports text, one GPU, one slot, greedy or sampled generation, and
FP16 KV. With the optional v4 EAGLE3 checkpoint, greedy decoding verifies
several proposed tokens in one target pass. Sampling uses the target alone.

## Run locally

Review the [Fermion Community License](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md)
before obtaining the [checkpoint](https://huggingface.co/FermionResearch/Neutrino-2).
Supply a directory with `neutrino-2-mac.weights`, `config.json` and `tokenizer.json`.
Use the Neutrino-2 tokenizer and config (`model_type` of `neutrino2`, EOS 200006).
Symlinks work. The repository does not include these files.

The published checkpoint is the [FermionResearch/Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2)
`neutrino-2-mac.weights` (4.8 GB) and, for speculation, the
[FermionResearch/Neutrino-2-Draft](https://huggingface.co/FermionResearch/Neutrino-2-Draft)
`neutrino-2-draft-mac-v4.weights` (138 MB) in the same directory.

To enable speculation, put `neutrino-2-draft-mac-v4.weights` in the same
directory or pass `--draft /path/to/neutrino-2-draft-mac-v4.weights` to
`serve`. The test used the separate v4 checkpoint from the local Fermion
model cache. Check for `EAGLE3` at startup. Use `--no-draft` to disable it.
The engine selects the proposal length automatically.

On an M4 Max at 32K context, Metal buffers used 14,466 MiB with the draft
checkpoint. The weights and tokenizer remain local to the user.
Allow additional memory for loading, CPU embeddings and macOS. Run `info` to
check the directory and estimate the working set before loading the payloads.
The loader checks this estimate against Metal's recommended working set.

**Low-memory (fused) mode.** Expanding the 4.8 GB cyclic bitstream once into
16-bit lookup codes costs 11.4 GiB of Metal buffers, which does not fit a
16 GB Mac. When the expanded estimate is larger than Metal's recommended
working set, the loader instead keeps the packed payload and decodes the
cyclic codes inside the expert kernels (`LUNATIC_NEUTRINO_FUSED=1` forces it,
`LUNATIC_NEUTRINO_FUSED=0` forces expansion). Fused decode is bit-identical to
the expanded path for every bit rate (see
`neutrino::metal::tests::fused_expert_matches_expanded_codes`, which checks the
rate 4-8 sweep and a real checkpoint payload against `OP_Expand`), and the
Apple10/NAX and portable prefill kernels are compile-checked in the same test.

Measured on an Apple M4 (10 GPU cores, 16 GiB, macOS 26.6) with fused decode:
5,642 MiB of Metal buffers plain / 5,936 MiB with EAGLE3 at 8K context (6,410 MiB
plain at 32K), `176-209 tok/s` cold prompt processing on 460-3.3K prompts,
`7.4K / 42K tok/s` warm prompt reuse from the convolution prefix checkpoints,
`26.2 / 23.7 tok/s` plain prose generation (`28.1 tok/s` on Python code), and
**`28.3 / 25.5 tok/s` prose / `44.7 tok/s` Python code with EAGLE3**. Sixteen
gigabytes is the floor: `probe` lists the model as Recommended at 8.0 GiB
estimated, and an 8 GB Mac is rejected.

**Where the time goes on an M4** (`neutrino::metal::tests::profile_decode_split`):
62 ms per token initially (47.8 ms in the 96 `Expert` dispatches). Switching the
fused expert kernels to 192 threads (6 SIMD groups, exact divisor of 36 and 18
blocks) processing one whole 16-symbol block per iteration with coalesced
`uint2`/`uint4` loads, shift-register decoding specialized on the threadgroup-uniform
rate (4..=8), inline LUT consumption, and `fma` accumulation took the 96 `Expert`
dispatches to **16.8 ms** and the decode body to **31.5 ms** (with 7.7 ms in the
496 NF4/FP16 attention projections, 1.8 ms Depth/Rotate, 1.8 ms elementwise,
0.3 ms Attention, and ~2.7 ms dispatch overhead at `1.9-2.4 us` per dispatch).
Prefill `ExpertTile::unpack` uses a half-block decoder (`fused_half_block`) so
each 16-symbol block is decoded once per 32-column tile instead of twice.


```sh
export NEUTRINO_MODEL_DIR=/path/to/neutrino-2
cargo build --release --locked --features metal --bin lunatic-local --bin perf_neutrino
target/release/lunatic-local info "$NEUTRINO_MODEL_DIR" --ctx 32768
LUNATIC_ICB=1 target/release/lunatic-local serve "$NEUTRINO_MODEL_DIR" \
  --ctx 32768 --slots 1 --host 127.0.0.1 --port 18765
```

`LUNATIC_ICB=1` enables the existing Metal indirect command buffer path for
this process. Omit it to use the standard command submission path.

```sh
curl -sS http://127.0.0.1:18765/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"neutrino-2","messages":[{"role":"user","content":"Hello"}],"temperature":0,"reasoning_effort":"none","max_tokens":32}'
```

## Implementation

- Validate the file directory, tensor lengths and expert offsets before GPU
  access. Expand cyclic 4–8 bit symbols into one 16-bit code per four
  coefficients. The code selects a rotated vector and four independent signs.
  This trades working memory for less work during generation.
- Share 24 sets of weights across 48 layer visits. Keep each visit's attention
  and convolution state separate. Reserve one extra prefill chunk in local
  attention rings so writes cannot evict keys needed by earlier rows.
- Process up to 512 prompt tokens per chunk. Group routes by expert.
  Pack up to 32 inputs into contiguous rows for each group. Both expert
  projections use the same route table. The output returns to the original
  token and route. Only the last prompt row needs the vocabulary head.
- Use the same FP32 matrix accumulation for expert weights and NF4 attention
  projections during prefill. Metal 4 on Apple GPU family 9 or later uses
  Metal Performance Primitives; earlier devices use SIMD-group matrices. The
  two paths decode weights into alternating buffers in threadgroup memory.
- Prefill attention uses a `simdgroup_half8x8` tiled FlashAttention-2 kernel
  (`32×32` query/key tiles, `25.5 KiB` threadgroup memory), skipping relative
  position bias loads on global tiles beyond distance 1,024 while preserving
  per-row length scaling, the zero-valued attention sink, local ring wrap,
  and the output sigmoid gate.
- Decode and EAGLE3 verification use register-direct FP32-accumulated expert
  kernels (skipping route compaction at `M=1` and `Gather` for both `M=1` and
  verification via a 4-slot scalar route table), single-pass FP32 NF4
  attention projections, and row-batched dense, low-rank correction, and
  message-gate kernels. Repeat passes in the middle loop reuse the unchanged
  layer-6 depth projection and local normalized input.
- Greedy verification skips the monotonic `tanh` and full-logit buffer write
  in `OP_Unpermute`, and independent draft projections (`q/k/v` and `gate/up`)
  dispatch without serial barriers.
- Split causal convolutions into blocks of 16 rows. Each block reads its
  three preceding inputs. Only the first block reads and advances the live
  history. Interior checkpoints save the three raw inputs at each boundary.
- Reuse an exact extension of the live sequence. For revised prompts, restore
  the latest checkpoint within the matching token prefix. Each checkpoint
  saves convolution history and shares live attention rows. The system
  header has a separate checkpoint. Keep one snapshot per 64 rows,
  including boundaries inside each batch. Up to 16 such checkpoints can
  add 58.5 MiB of host memory. The GPU uses the same history buffer for
  speculative rollback and intermediate prompt snapshots.
  Changed tokens invalidate later checkpoints. Once local attention wraps,
  reuse is limited by the oldest row still present, including writes for
  rejected draft tokens. There is no cache of generated answers.
- Use four intermediate states from the target to condition the draft head.
  Select a verification batch of 3, 5 or 10 rows from recent acceptance and
  draft confidence. Check each proposal against the full target vocabulary.
  On a mismatch or early stop, restore convolution history at the last
  committed row and move the KV cursor back to that row.

## Validate the backend

Run these tests on a Mac with the target and draft files in
`NEUTRINO_MODEL_DIR`. The GPU tests compare both expert kernels with
scalar products. They check route coverage, attention layouts, prompt edits,
ring wrap, draft rejection and context limits.

```sh
cargo test --release --locked -p model --lib --features metal neutrino:: -- --include-ignored --test-threads=1
cargo test --release --locked -p serve --lib --features metal inkling
```

For a next-token comparison, pass one JSON pair `[prompt_ids, continuation_ids]`
per line to `perf_neutrino`. Use a nonempty prompt, at least two continuation
tokens and at most 2,048 tokens in total. The runner feeds the supplied
tokens back even if its own first choice differs. Its timings include
logit transfers and finite-value checks.

```sh
target/release/perf_neutrino "$NEUTRINO_MODEL_DIR/neutrino-2-mac.weights" <target/traces.jsonl >target/replay.jsonl
```

## Compare local servers

Use Python 3.12 and two single-slot servers with the same context limit.
Start the candidate on port 18765 and the reference on port 18766.
Use greedy decoding and disable reasoning on both servers. For Fermion 0.3.27,
the default uses Balanced KV. To compare plain FP16 execution use
`--no-spec --kv fp16` on Fermion and `--no-draft` on Lunatic.

```sh
mkdir -p target/public
curl -fL https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz -o target/public/HumanEval.jsonl.gz
curl -fL https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl -o target/public/gsm8k.jsonl
curl -fL https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip -o target/public/longbench.zip
python3 -B scripts/bench_neutrino_public.py target/public target/docs.jsonl --ports 18765 18766 --tokens 16 --longbench multifieldqa_en qasper qmsum
python3 -B scripts/bench_neutrino_public.py target/public target/more.jsonl --ports 18765 18766 --tokens 16 --longbench 2wikimqa repobench-p triviaqa
python3 -B scripts/bench_neutrino_public.py target/public target/replies.jsonl --ports 18765 18766 --per-suite 6 --tokens 128
```

The client warms both servers, rotates the first server and issues one
request at a time. Use a new output file for each run. Each LongBench
task uses its first complete document and question. A run fails if a
server reports cached tokens or the prompt lengths differ. The client
divides total prompt tokens by total time to first visible text, including
tokenization and the first generated text. This measures latency only.

For HumanEval and GSM8K the client saves local replies and measures
generation after the first token. It checks final numeric answers on
GSM8K. It never executes generated HumanEval code. The small sample in
the example is for timing. Remove `--per-suite` for the larger workload.
