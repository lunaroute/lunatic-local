# Qwen4-35B-A3B on Apple M3 Max (Metal 4, 96 GB unified memory): interleaved agent conversations

This recipe covers serving **Qwen4-35B-A3B** (`qwen4exp`) on a **30-core M3 Max with 96 GB unified memory**
through the Metal 4 backend, for agent clients that alternate between several conversations and resend the
full history each turn. `--slots N` keeps up to N prompt histories on the GPU so a returning conversation
prefills only its new tokens. Requests still prefill and decode **one at a time**; this is not continuous
batching.

---

## Key points on M3 Max

- **Serial prompt histories + multi-anchor branching (`--slots N`):** at `--slots 1` (the default) a conversation's
  attention cache is overwritten by the next conversation, so eight alternating agents re-read their whole history on
  every return. With `--slots 8`, up to 8 independent attention banks (`kv` + `idx_pool`) are maintained via
  append-only delta copies alongside a pool of lightweight recurrent branch anchors (`~123 MiB` each in FP16 GDN) at
  turn boundaries, prompt boundaries, and periodic `8,192`-token prefill strides.
- **Prompt + turn + fork + retry hits:** both `prompt_end` (with cached prompt-end logits for `< 3 ms` identical-retry
  hits and tool-call JSON re-serialization resilience) and `turn_end` anchors are retained, while branches from older
  turns or shared system/tool prefixes fork into a free/LRU bank without invalidating the parent conversation.
- **Working-set admission:** startup refuses `--slots` values that exceed 95% of Metal's recommended working
  set after weights and live buffers are resident. It reports the cost per history and never shortens
  `--ctx` silently.
- **Full speculative decoding compatibility:** `--slots N` works with `--no-draft`, `ShadowBurstDrafter` (`BurstEdit`),
  `blk.40` MTP, and `DFlash 2` speculative drafters.
- **Decode slices (`LUNATIC_DECODE_SLICE=<tokens>`, opt-in, `--slots >= 3`):** a request that has written a slice
  steps aside for a queued request whose prompt is already cached (`<= 1,024` uncached tokens) and resumes through
  its pinned history bank, so cached conversations write by turns instead of waiting for each other's whole answer.
  A request that has not produced a token yet is served after a quarter slice. Unset or `0` leaves scheduling as it was.

---

## Memory budget (`lunatic-local info`)

Model: `Qwen4-35B-A3B-abliterated-Mix-31G.gguf` (`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`, 30,881,001,728
bytes; IQ3_S/IQ4_XS/Q4_K experts, Q8_0 dense, IQ4_NL embeddings and PLE). Q8_0 KV is selected automatically
above 8K context. Metal recommended working set: 77.76 GiB.

| `--ctx` | `--slots` | Weights | KV | State | Fixed | `info` total |
|---:|---:|---:|---:|---:|---:|---:|
| 32,768 | 1 | 29.43 GiB | 0.37 GiB | 0.18 GiB | 0.29 GiB | **30.26 GiB** |
| 32,768 | 8 | 29.43 GiB | 3.17 GiB | 1.41 GiB | 0.29 GiB | **34.30 GiB** |
| 131,072 | 1 | 29.43 GiB | 1.46 GiB | 0.18 GiB | 0.29 GiB | **31.36 GiB** |
| 131,072 | 4 | 29.43 GiB | 7.04 GiB | 0.70 GiB | 0.29 GiB | **37.46 GiB** |
| 131,072 | 8 | 29.43 GiB | 12.67 GiB | 1.41 GiB | 0.29 GiB | **43.79 GiB** |

*At startup, `--ctx 131072 --slots 8` reported `8 serial prompt histories, 1.44 GiB each`. Each history
reserves capacity for the full context, even when its prompt is short. The PLE table is a zero-copy `mmap`.
Measured machine-wide peak wired memory during the 8×6 run below was 46.9 GB with `--slots 8` and 34.4 GB with
one history. These are system peaks, not process RSS.*

---

## Verified results (macOS 27.0, Rust 1.100.1, `--ctx 131072 --no-draft`)

### 1. Single requests: needle retrieval at 2K / 32K / 128K (`3507e1c`, `--slots 1`)

HTTP SSE, greedy, thinking off, one cold request each. Prompt: harness filler with a needle at one third of
the depth and the question at the end.

| Prompt | TTFT | Prefill | Decode | Needle |
|---:|---:|---:|---:|---|
| 2,049 tok | 2.61 s | 785 t/s | 45.1 t/s | found |
| 32,780 tok | 44.03 s | 745 t/s | 46.9 t/s | found |
| 130,572 tok | 182.46 s | 716 t/s | 41.4 t/s | found |

### 2. Eight alternating tool-calling agents, six rounds (`cbdf244`, `--slots 8` vs `--slots 1` control)

Each agent starts with its own ~33K-token prompt and adds ~4K tokens of tool output per return. Requests go
round robin, one at a time, with streamed `read_file` tool calls. Time is to the first streamed event.

| Configuration | First turn (median) | Return (median) | Worst return | Returns reusing full history | Tool calls |
|---|---:|---:|---:|---:|---:|
| `--slots 1` (control, `3507e1c`) | 42.72 s | 61.95 s | 339.92 s | 0/40 | 44/48 |
| **`--slots 8` (`cbdf244`)** | **43.91 s** | **5.97 s** | **6.39 s** | **40/40** | **47/48** |

| Round | Context | `--slots 1` median return | `--slots 8` median return |
|---:|---:|---:|---:|
| 2 | ~37K | 48.52 s | 5.82 s |
| 3 | ~41K | 54.08 s | 6.02 s |
| 4 | ~45K | 61.62 s | 5.86 s |
| 5 | ~49K | 69.23 s | 5.88 s |
| 6 | ~53K | 74.72 s | 5.93 s |

*The control ran on `3507e1c` with the same history policy as `--slots 1`, not on `cbdf244` itself. One
control return took 339.92 s with no memory pressure; its cause is unknown, and without it the control median
is 61.73 s. The single missed tool call in each run was a prose answer to the same request, not a failed
request. Swap did not grow in either run.*

---

## Quick start

```bash
cargo build --release --bin lunatic-local           # macOS builds the Metal 4 backend
bin=target/release/lunatic-local
model=/path/to/Qwen4-35B-A3B-abliterated-Mix-31G.gguf

"$bin" sidecar build "$model"                       # once
"$bin" info "$model" --ctx 131072 --slots 8         # check the budget first
"$bin" serve "$model" --ctx 131072 --slots 8 --host 127.0.0.1 --port 8099
```

Use `--slots 1` (the default) for a single conversation. `--slots N` supports both speculative decoding
(`ShadowBurstDrafter` / `blk.40` MTP / `DFlash 2`) and `--no-draft`. For a single-slot control, restart the
same binary with `--slots 1`; don't run two servers on one GPU.

### Verify reuse & branching

Send distinct conversations A and B, then resend A with an appended assistant reply and user turn (or branch
from an earlier turn of A, or retry A identically). `usage.prompt_tokens_details.cached_tokens` reports the
reused prefix length.

Synthetic regressions (no real weights):

```bash
cargo test -p model --test qwen4_q4km interleaved_metal_slots_restore_logits -- --nocapture
cargo test -p model --test qwen4_q4km qwen4_multislot_branching_periodic_anchors_exact_retry_and_mtp_parity -- --nocapture
cargo test -p model --test qwen4_q4km qwen4_parked_generation_resumes_in_segments_identically_to_one_run -- --nocapture
```

---

## Notes & Current Scope

- **Sequential execution:** requests still prefill and decode one at a time on a single Metal command stream;
  `--slots N` retains `N` GPU-resident attention banks + up to `3N` recurrent branch/turn anchors rather than
  running continuous multi-sequence batch decode.
- **Decode slices are turn-taking, not batching:** with `LUNATIC_DECODE_SLICE=16`, total throughput is unchanged;
  what changes is that every cached request starts and keeps streaming. A paused answer holds one history bank until
  it resumes, and at most `slots - 2` answers are paused at once (one more request then runs to completion). A
  request still reading a long uncached prompt is not preempted and nobody steps aside for it or for an image
  request. Each request still logs one `done` line (preceded by `sliced ... slices=N`), and
  `LUNATIC_QUEUE_MAX_WAIT_SECS` still promotes a request that has waited too long to start.
- **Branching & periodic checkpoints:** branches at turn/prompt boundaries hit in `O(1)` (`0` prefix tokens
  re-prefilled); mid-prompt branches snap to the nearest `8,192`-token periodic prefill anchor (`< 8K` delta),
  forking into a separate free/LRU bank without invalidating the parent conversation.
- **Identical retries:** resending an identical prompt hits the prompt-end checkpoint (`cached_tokens == prompt_tokens`,
  `0` prefill tokens) for both `T = 0` and `T > 0`.
- **Append-only delta KV sync:** extending an active conversation copies only newly appended `[prev_len..new_len]`
  KV and completed 4-token index-pool blocks rather than re-copying the entire history.
