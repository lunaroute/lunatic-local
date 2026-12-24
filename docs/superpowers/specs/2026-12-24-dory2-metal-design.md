# Dory 2.0 4B on Apple Silicon Metal — design

Date: 2026-12-24

## Intent

Run NVIDIA's `NVIDIA-Nemotron-Labs-Dory2.0-4B` natively in lunatic-local on
Apple Silicon. Dory 2.0 is a 4B-parameter dense text model that runs its middle
24 layers one to four times ("loops"); more loops cost more compute per token
and give better answers. One checkpoint serves every loop count.

The work covers plain inference at any loop count, the two inference options
NVIDIA describes (last-loop KV caching and loop-draft self-speculative
decoding), and the server wiring: chat template, thinking on/off, tool calls,
catalog and probe entries.

Sources used for this design:

- Model card and files: `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` and
  `…-BF16` on Hugging Face. Licence OpenMDW-1.1. Only one GGUF is published:
  BF16, 8.2 GB.
- Reference implementation: llama.cpp fork `shan18/llama.cpp`, branch
  `nemotron-academia`, file `src/models/dory2.cpp` (upstream PR
  ggml-org/llama.cpp#32766). The model card pins commit
  `c7a2009584dce855eb7dece379010e89f1ceb521`; fixtures are recorded from that
  commit. The maths below was read at the branch tip `957aeb2`, where the
  Dory-specific files have the same last-changed dates as at the pin.
- Second reference for per-request loop counts and loop-draft:
  `fladhak/vllm`, branch `dory2-rebase-20261103`
  (upstream PR vllm-project/vllm#69214). vLLM needs CUDA, so it cannot be run
  on the development machine.

## Goals

1. `lunatic-local` serves the BF16 GGUF on Apple Silicon Metal through the
   existing HTTP APIs, at loop counts 1–4.
2. Loop count is set at server start (default 2, NVIDIA's recommendation) and
   can be overridden per request.
3. Both KV cache modes: `per_loop` (default) and `last_loop`.
4. Loop-draft self-speculative decoding: the same weights draft at a low loop
   count and verify at the request's loop count.
5. Chat works as the model card describes: ChatML template, thinking on/off,
   tool calling in the model's own format.
6. `lunatic-local catalog`, `probe` and `info` know the model.
7. Outputs are checked against NVIDIA's llama.cpp build wherever it can serve
   as a reference.

## Non-goals

- Vulkan, CUDA or CPU-lane serving. The engine is Metal-only.
- Quantised or NVFP4 weights; safetensors loading.
- Chunk-parallel DeltaProduct prefill. Prefill runs the recurrence token by
  token inside one kernel, with the matrix multiplies batched over the chunk.
- More than one slot (`num_slots() == 1`).
- A segmented `eval_logits_batch`. The engine provides the safe sequential
  fallback that `AGENTS.md` invariant 7 requires.
- Mixed loop counts inside one batch.
- Rendering the GGUF's Jinja template. The repo hard-codes templates per
  dialect, and this engine follows that.

## Anti-goals

- Changing the behaviour of any existing engine.
- Reusing cached state across loop counts or cache modes. State computed at
  one loop count is wrong at another.
- Tests in the default `cargo test` run that need the 8.2 GB model.
- Performance claims that were not measured on the commit being submitted.

## Constraints

- Only Metal on an M4 Max (64 GB) can be tested by the author.
- Upstream merges almost daily. The change must touch as little shared code as
  possible and rebase cleanly.
- `AGENTS.md` invariant 6: a shared Metal shader (`crates/vk/metal_shaders/`)
  must have a matching Vulkan shader. New kernels therefore live in an
  engine-private Metal file, as nemochonk's do
  (`crates/model/src/nemochonk.metal`, compiled per `#define OP`).
- `AGENTS.md` asks that `catalog.rs` and `probe.rs` change in the same commit
  as a new model.
- No weights or licence-restricted files are committed.

## Approaches

1. **New `dory2` engine with a private Metal kernel file (chosen).** Shared
   kernels are reused unchanged where they fit; Dory-only kernels are private.
   Touches little shipping code, needs no Vulkan work, and every line can be
   tested on the development machine. Costs some duplicated wiring and stays
   Metal-only until ported.
2. **Extend the Nemotron-H engine** with a DeltaProduct mixer and the loop.
   Least new wiring, but puts looping and a second architecture into an engine
   in daily use, in files upstream edits often.
3. **Generalise nemochonk's DeltaProduct kernels and inkling's loop** into
   shared, size-parameterised kernels with Vulkan mirrors. Cleanest end state,
   but refactors two shipping engines and half of it cannot be tested here.

Nat chose approach 1 on 2026-12-24.

## The model

Values are from the GGUF header and `config.json`.

| Item | Value |
|---|---|
| `general.architecture` | `dory2` |
| Hidden size | 3072 |
| Vocabulary | 131,072; embedding and output head are separate tensors |
| Context | 262,144 |
| Physical layers | 52: 23 DeltaProduct (`M`), 6 attention (`*`), 23 MLP (`-`) |
| `dory2.layer_pattern` | `M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-` |
| Blocks | input = layers 0–13, recurrent = 14–37, output = 38–51 |
| Attention | 24 query heads, 8 key/value heads, head size 128, no positional encoding |
| DeltaProduct | 3 Householder steps, 8 key heads × 64, 96 value heads × 32, conv kernel 4 |
| MLP | 3072 → 12288 → 3072, `relu(x)²`, no bias |
| Loop conditioning | 256-wide vector, adapter rank 256, max loops 4 |
| Norm | RMSNorm, eps 1e-5, weight applied directly |
| Tokenizer | `tokenizer.ggml.model = gpt2`, `pre = pixtral` |
| Stop tokens | ids 2 (`</s>`) and 11 (`<|im_end|>`) |

Tensor names, shapes and dtypes are listed in the appendix.

### Forward pass

`K` is the loop count, `kmax` is `dory2.loop_conditioning.max_loops` (4).

```
h = Embed[token]                          # no scaling, no position embedding
for p in 0..=13: h = Layer_p(h, cond=None)
h_in = h; s = h_in
for k in 0..K:
    c_k    = Cond(progress=(k+1)/K, budget=min(K,kmax)/kmax)
    x_loop = s + h_in
    x      = x_loop
    if k > 0:
        x = RMSNorm(x_loop; loop_entry_norm) * (1 + EntryGamma(c_k)) + EntryBeta(c_k)
        if loop_input_mixing: x = x + h_in * InputMix(c_k)
    for p in 14..=37: x = Layer_p(x, cond=c_k)        # loop k's own caches
    beta  = sigmoid(StateUpdate(x_loop)) * softplus(state_alpha)   # per channel
    s_new = s + beta * (x - s)
    gate  = ExitGate(c_k) + (1 if k == 0 else 0)      # a plain linear, no sigmoid
    s     = s + gate * (s_new - s)
h = s
c_out = Cond(1.0, min(K,kmax)/kmax)
for p in 38..=51: h = Layer_p(h, cond=c_out)
logits = output.weight · RMSNorm(h; output_norm)
```

```
Layer_p(x, cond):
    y = RMSNorm(x; attn_norm)
    if cond:
        y = y * (1 + Gamma_p(c)) + Beta_p(c)
        y = y + AdUp_p(AdDown_p(y) * AdGate_p(c))
        g = 1 + Gate_p(c)
    y = Mixer_p(y)                 # MLP, attention or DeltaProduct
    if cond: y = y * g
    return x + y
```

```
Cond(progress, budget):
    freq_i = exp(-ln(100) * i / 128), i = 0..127
    E(v)   = concat(cos(100*v*freq), sin(100*v*freq))            # 256
    c      = W_down · silu(W_up · concat(E(progress), E(budget)) + b_up) + b_down
```

Every conditioning quantity depends only on the weights, `K` and `k`. The
engine computes them on the CPU in f32 at load, for every `K` in 1..=4: the
per-layer `Gamma`, `Beta`, `Gate` and `AdGate` vectors, and the per-loop
`EntryGamma`, `EntryBeta`, `InputMix` and `ExitGate` vectors. The GPU never
evaluates the conditioning MLP.

### Attention layer

Queries 24 × 128, keys and values 8 × 128; query head `h` uses key/value head
`h / 3`. Scale `1/√128`, causal mask, no positional encoding, no biases, no
query/key norm.

### DeltaProduct layer

For the conditioned, normalised input `y`:

1. Project: `q = W_q y` (512), `k = W_k y` (1536), `v = W_v y` (9216),
   `z = W_z y` (3072), `a = W_a y` (96), `b = W_b y` (288).
   `k` is ordered `[step][key head][64]`, `v` is `[step][value head][32]`,
   `b` is `[step][value head]`.
2. Concatenate in channel order `v0 v1 v2 | k0 k1 k2 | q` (11,264 channels).
3. Causal depthwise convolution, kernel 4, no bias, over the current and the
   three previous concatenated vectors (history starts at zero). The last
   weight column multiplies the current token. Then SiLU on every channel.
4. Split back. L2-normalise each 64-wide key head and query head:
   `x / sqrt(sum(x²) + 1e-6)`. Values are not normalised.
5. Value head `h` uses key head `h / 12`.
6. Per value head: `g = ssm_a ⊙ softplus(a + ssm_dt.bias)`. `ssm_a` is stored
   as `−exp(A_log)`, so `g ≤ 0`. `β_j = sigmoid(b_j)` for each step `j`.
7. Per value head, with state `S` of 64 × 32 (key × value):

   ```
   S = exp(g) * S                       # once per token, before step 0
   for j in 0..3:
       u = Sᵀ k_j                       # 32
       S = S + k_j ⊗ (β_j * (v_j − u))
   o = (1/8) * Sᵀ q                     # read once, after step 2
   ```
8. `y = o ⊙ silu(z)`, then RMSNorm over 8 groups of 384 channels (eps 1e-5),
   times `ssm_norm`.
9. `out = W_out y`, no bias.

State carried per DeltaProduct layer instance: the last three concatenated
vectors from step 2 (before the convolution; 3 × 11,264 f32) and `S`
(96 × 64 × 32 f32). That is 921,600 bytes per instance.

### State under looping

Each loop is a separate visit to the 24 recurrent layers with shared weights.

- **DeltaProduct state** is separate for every visit in both cache modes:
  `12 + 11·K` instances (56 at `K = 4`, about 52 MB).
- **Attention KV, `per_loop`:** every visit has its own cache: `3 + 3·K`
  caches.
- **Attention KV, `last_loop`:** the three attention layers in the recurrent
  block keep one cache each, shared by all loops: 6 caches at any `K`. Each
  loop writes its keys and values for the tokens of the current batch over the
  previous loop's, then attends. Tokens from earlier batches are therefore
  seen with their final loop's keys and values, and tokens of the current
  batch with the current loop's. A consequence, which the reference asserts in
  a test: results in this mode depend on how the input was split into batches.

KV size per token per cache is `2 × 8 × 128` elements.

## Engine design

### Shape

A new engine, `Dory2Gpu`, structured like the Nemotron-H engine (one block
kind per layer, read from `dory2.layer_pattern`), added to the server as a new
`ModelGraph` variant and matched at the same sites as Nemotron-H.

| Piece | Location |
|---|---|
| Config from GGUF, CPU f32 reference forward, toy-GGUF writer | `crates/model/src/dory2.rs` |
| Metal engine | `crates/model/src/dory2_gpu.rs` |
| Private Metal kernels | `crates/model/src/dory2.metal` |
| Chat template renderer and tool-call parser | `crates/serve/src/dory2_chat.rs` |
| Server wiring | `crates/serve/src/lib.rs`, `http.rs` |
| Catalog, probe, info | `crates/cli/src/catalog.rs`, `probe.rs`, `main.rs` |
| Fixture recorder | `tools/dory2_reference/` |
| Tests | `crates/model/tests/dory2*.rs`, fixtures under `crates/model/tests/fixtures/` |
| User docs | `AGENTS.md`, `README.md`, `recipes/dory2-4b/` |

### Numerics

Weights stay BF16 exactly as stored (the sidecar keeps BF16 canonical).
Activations, DeltaProduct state and conditioning are f32, which matches the
llama.cpp reference. The KV element type is the builder's call (f16 matches
the reference default).

### Kernels

Existing shared kernels are used unchanged where they fit; the builder
confirms fit before relying on them (see "Left to the builder"). New private
kernels in `dory2.metal`:

- DeltaProduct convolution, preparation (normalise, gates), recurrence
  (3 steps, 64 × 32 state, grouped key heads) and gated grouped norm.
- Layer conditioning (scale/shift, low-rank adapter, output gate).
- Loop seam (entry norm and conditioning, input mixing, state update, exit
  gate).

The recurrence kernel loops over the tokens of a chunk inside the kernel and
can write a state checkpoint after each token (the nemochonk pattern), which
speculation uses to roll back.

### Lanes

A *lane* is one complete set of caches for one loop count and cache mode: the
attention KV caches and DeltaProduct states for every layer visit, plus the
token history they represent.

- The engine has one **target lane**. When a request arrives with a different
  loop count or cache mode from the lane's, the lane is reset and the prompt
  is prefilled again. Prefix reuse is only ever within a lane; the prefix
  report shows zero reuse after such a reset.
- Loop-draft adds one **draft lane** at the draft loop count.
- The input block (layers 0–13) takes no loop conditioning, so its caches and
  outputs are the same at every loop count. Sharing them between lanes is an
  optimisation the builder may take; it is not required.

Lane buffers are allocated at load for `LUNATIC_DORY_MAX_LOOPS` (default 4)
at the server's context length, and `info` reports memory for that maximum.
A request above the maximum gets HTTP 400. The server's default context for a
GGUF is 2,048 tokens, so the default footprint is small; at the full 262,144
tokens and 4 loops the `per_loop` KV alone is about 15 GiB at f16.

### Prefix reuse

DeltaProduct state cannot be truncated to an earlier position; it can only be
restored from a snapshot. Chat turns also never extend the previous prompt
exactly, because the template rewrites the thinking of earlier assistant
turns. The lane therefore keeps **anchors**: snapshots of every DeltaProduct
instance's state at a token position, with the KV simply truncated to that
position on restore (about 31 MB per anchor at 2 loops, 52 MB at 4).

- An anchor is taken during prefill at the end of the last user turn, before
  the assistant header, and at the end of an explicitly primed prefix
  (`prime_prefix`).
- A new request restores the longest anchor whose tokens are a prefix of the
  new prompt and prefills from there; with none, it prefills from token 0.
- The lane keeps a small ring of anchors (the builder picks the count; the
  nemochonk prefix ring keeps 16).

In `last_loop` mode a restored prefix was built with a different batch split
from a cold prefill, so warm and cold results can differ. This is the same
dependence on history that the mode has in the reference; it is documented in
the recipe and the mode keeps prefix reuse.

### Loop count and cache mode

- Server start: `LUNATIC_DORY_LOOPS` (1–4, default 2) and
  `LUNATIC_DORY_KV_MODE` (`per_loop` default, `last_loop`). The GGUF's own
  `dory2.num_loops` (4) is the upper bound, not the default.
- Per request: top-level `num_loops` in the body of
  `/v1/chat/completions`, `/v1/responses` and `/v1/messages`;
  `vllm_xargs.num_loops` is accepted as an alias so clients written for
  NVIDIA's vLLM instructions work. Out-of-range values return HTTP 400 naming
  the allowed range. Other engines ignore the field.
- The value travels as a new optional field on the prepared prompt and the
  queued request, the way `prediction_tokens` does.

### Last-loop mode

Implemented as the reference does: the three recurrent attention layers use
one cache each, written by every loop for the current batch. Prefill chunk
size is therefore part of the result in this mode; the engine uses one fixed
chunk size and tests set it explicitly.

### Loop-draft

- Enabled with `LUNATIC_DORY_DRAFT_LOOPS` (0 = off; must be below the
  request's loop count, otherwise drafting is skipped for that request) and
  `LUNATIC_DORY_DRAFT_TOKENS` (default 3, maximum bounded by the checkpoint
  count).
- The draft lane shares only weights with the target lane.
- Cycle: bring the draft lane up to the verified tokens; draft `w` tokens one
  at a time; the target verifies them in one batch of `w + 1` tokens (the
  pending verified token followed by the drafts), which also yields the next
  token after the last accepted draft; accept the longest valid prefix; roll
  both lanes back to the accepted length (truncate KV, restore DeltaProduct
  checkpoints).
- Acceptance: greedy accepts while the draft token equals the target argmax;
  sampled decoding uses the existing exact acceptance in
  `model::sample::accept_or_resample_*`.
- In `last_loop` mode the verify batch is a batch like any other, so output
  with drafting differs from output without it. That is inherent to the mode
  and is documented, not tested for identity.
- Shipped off by default. The default changes only on a measured decode gain
  on the submitted commit, with drafting on and off alternated in one session.

### Chat

- New `ModelDialect::Dory2`, selected by `general.architecture == "dory2"`.
  Dory's tokenizer type is `pixtral`, which the server currently treats as
  "Mistral" in three places: `model_dialect()` and `render_for_model_effort`
  in `crates/serve/src/lib.rs`, and the OpenAI streaming driver in
  `crates/serve/src/http.rs`. Each of those must test the dialect before the
  tokenizer type.
- The shared tokenizer crate merges by token-id rank and ignores the GGUF's
  merge list; llama.cpp ranks by the merge list. The first implementation
  task is a parity test over a mixed corpus (digits, mixed case, CJK, code,
  the chat template's special tokens) against the reference's tokenisation.
  If they disagree, Dory gets a merge-list mode in the tokenizer crate, used
  only for this architecture.
- The renderer mirrors `chat_template.jinja` by hand:
  - A system block is always emitted, empty if there is no system message.
  - Tools are listed in the system block in the template's XML form.
  - Generation prompt: `<|im_start|>assistant\n<think>\n` with thinking on,
    `<|im_start|>assistant\n<think></think>` with it off.
  - Assistant turns before the last user message keep only the text after
    `</think>`.
  - Tool results go in a user turn inside `<tool_response>` tags, consecutive
    results merged.
- Thinking follows the server's existing request fields. `reasoning_effort`
  of `low` or `medium` sets the template's `medium_effort` flag (appends
  `{reasoning effort: efficient}` to the last user message). *Claude's call.*
- Tool calls are parsed from
  `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
  If an existing parser in the repo handles exactly this format it is reused.
- Default sampling when the request gives none: temperature 1.0, top-p 0.95
  (the GGUF's `general.sampling.*`), if the server has a per-model default
  mechanism; otherwise documented in the recipe.

### Catalog, probe, info

One catalog entry, arch `dory2`, BF16, Apple Silicon Metal. `info` reports
weights plus state for the configured context, loop count and cache mode,
using the per-token KV and per-instance state sizes above.

## Verification

1. **CPU reference on toy weights.** `dory2.rs` has a plain f32 forward and a
   writer for a tiny synthetic GGUF with the real layer pattern scaled down.
   Runs in the default test suite with no downloads. The Metal engine is
   compared with it per kernel and end to end, at `K` 1–4 and both cache
   modes, including chunked prefill followed by decode.
2. **llama.cpp fixtures on the real model.** `tools/dory2_reference/` records
   prompt tokens, generated tokens and per-token log-probabilities (top
   candidates included) from NVIDIA's llama.cpp build at the model card's
   pinned commit, greedy, at `K` 1–4 in `per_loop`, and at `K` 2 and 4 in
   `last_loop`. The build has the prebuilt-UI download switched off and
   builds only `llama-server`.
   - `llama-server` splits a prompt at more places than its batch size: by
     default it also breaks at user-message starts and a few tokens before
     the prompt end. The recorder therefore runs it with
     `--ctx-checkpoints 0 -b N -ub N`, and each fixture stores the exact
     batch boundaries it used. For `last_loop` the Rust test replays that
     partition explicitly.
   - The Rust tests are `#[ignore]`, read the model from `DORY2_GGUF` and
     feed the fixture's tokens (teacher forcing). At every step the engine's
     top token must equal the reference's, except where the reference's top
     two candidates are closer than a stated margin; the log-probability of
     the chosen token must be within a stated tolerance. The test prints the
     count of exact matches and of near-tie exceptions.
   - Both the CPU reference (short prompts) and the Metal engine are checked
     this way.
3. **Tokenizer.** The parity corpus described under "Chat", plus the fixture
   prompts.
4. **Loop-draft.** With greedy decoding in `per_loop` mode on the toy model,
   generated tokens are identical with drafting on and off; this runs in the
   default suite, and rollback is tested by forcing rejections. On the real
   model, batched verification can sum in a different order from single-token
   decode (`AGENTS.md` records this for other engines), so the ignored test
   reports the match rate and requires every difference to be a near-tie by
   the same margin as check 2.
5. **Lane isolation.** In `per_loop` mode, a request at a different loop
   count after a cached prompt gives the same output as a cold start at that
   loop count, and a request that restores an anchor gives the same output as
   a cold start.
6. **Batch invariants.** The engine joins the `eval_logits_batch` invariant
   tests listed in `AGENTS.md` section 5 in `per_loop` mode. `last_loop` is
   tested for determinism under a fixed partition instead, because its
   results depend on the partition by design.
7. **Server.** Live requests against a running server: chat with thinking on
   and off, a tool call round trip, `num_loops` per request, and the 400 for
   an out-of-range value.

Loop-draft has no runnable reference on the development machine. Its
correctness rests on check 4 and on the draft lane being, by construction,
the ordinary engine at a lower loop count.

## Delivery

Three stacked pull requests to `lunaroute/lunatic-local`, each rebased on
upstream immediately before opening:

1. Core engine: `per_loop`, loop count at start and per request, chat,
   catalog/probe/info, checks 1–3 and 5–7.
2. `last_loop` cache mode.
3. Loop-draft, with measured decode speed drafting on and off.

Before PR 3 is built, measure on the real model how often the 1-loop model's
top token agrees with the 2-, 3- and 4-loop model's (teacher-forced over the
fixture texts). A rough model from tensor sizes puts break-even for 3 drafted
tokens at about 0.84, 0.73 and 0.65 per-token agreement for 2, 3 and 4 loops.
If measured agreement is below break-even at every loop count, PR 3 is not
built and that result is reported instead.

Each PR reports measured prefill and decode speed at `K` 1–4 on the M4 Max,
next to NVIDIA's llama.cpp build on the same machine. There is no speed
target; kernels are made correct first and tuned only where the measurement
shows a gap worth closing.

The catalog and recipe state what was tested: Apple M4 Max, macOS 26. Tests
that need a GPU skip when none is present, as the existing private-kernel
tests do.

## Left to the builder

- Which shared kernels fit unchanged (BF16 matrix multiply, attention with
  24/8 heads of 128 and no positional encoding, RMSNorm). Where one does not
  fit, add a private kernel; do not edit the shared one. Known so far: the
  shared BF16 multiply has an f32-activation mode that no text engine uses
  yet, the shared `relu²` writes only f16 or 8-bit output (so Dory needs a
  private one), and the shared attention kernel indexes KV with 32 bits
  (enough for one lane at full context, not for two lanes in one pool).
- KV element type and layout; chunk size; checkpoint storage layout.
- How fused the conditioning and seam kernels are.
- Log-probability tolerance for the fixtures, set from the observed spread
  and stated in the test.
- Exact catalog memory figures, from measurement.

## Appendix: tensors

Matrices are BF16; 1-D tensors, `*_norm.weight`, `ssm_conv1d.weight` and
`ssm_a` are F32. 774 tensors in total.

Global:

| Tensor | Shape (in → out) |
|---|---|
| `token_embd.weight` | 131072 × 3072 |
| `output_norm.weight` | 3072 |
| `output.weight` | 3072 → 131072 |
| `loop_cond_up.{weight,bias}` | 512 → 256 |
| `loop_cond_down.{weight,bias}` | 256 → 256 |
| `loop_entry_norm.weight` | 3072 |
| `loop_entry_gamma`, `loop_entry_beta`, `loop_exit_gate`, `loop_input_mix` `.{weight,bias}` | 256 → 3072 |
| `state_update.{weight,bias}` | 3072 → 3072 |
| `state_alpha.weight` | 3072 |

Per layer `p`:

| Layers | Tensor | Shape (in → out) |
|---|---|---|
| all | `blk.p.attn_norm.weight` | 3072 |
| `p ≥ 14` | `blk.p.loop_gamma`, `loop_beta`, `loop_gate` `.{weight,bias}` | 256 → 3072 |
| `p ≥ 14` | `blk.p.loop_adapter_gate.{weight,bias}` | 256 → 256 |
| `p ≥ 14` | `blk.p.loop_adapter_down.weight` | 3072 → 256 |
| `p ≥ 14` | `blk.p.loop_adapter_up.weight` | 256 → 3072 |
| MLP | `blk.p.ffn_up.weight` | 3072 → 12288 |
| MLP | `blk.p.ffn_down.weight` | 12288 → 3072 |
| attention | `blk.p.attn_q.weight`, `attn_output.weight` | 3072 → 3072 |
| attention | `blk.p.attn_k.weight`, `attn_v.weight` | 3072 → 1024 |
| DeltaProduct | `blk.p.attn_q.weight` | 3072 → 512 |
| DeltaProduct | `blk.p.attn_k.weight` | 3072 → 1536 |
| DeltaProduct | `blk.p.attn_v.weight` | 3072 → 9216 |
| DeltaProduct | `blk.p.attn_gate.weight` | 3072 → 3072 |
| DeltaProduct | `blk.p.ssm_alpha.weight` | 3072 → 96 |
| DeltaProduct | `blk.p.ssm_beta.weight` | 3072 → 288 |
| DeltaProduct | `blk.p.ssm_a` | 96 |
| DeltaProduct | `blk.p.ssm_dt.bias` | 96 |
| DeltaProduct | `blk.p.ssm_conv1d.weight` | 4 × 11264 |
| DeltaProduct | `blk.p.ssm_norm.weight` | 3072 |
| DeltaProduct | `blk.p.ssm_out.weight` | 3072 → 3072 |
