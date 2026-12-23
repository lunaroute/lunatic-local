# Proxy mode: one address, explicit model residency

## Intent

Let an agent use the same local HTTP address for chat, decisions, transcription,
translation and speech synthesis. The caller selects a **model ID**, not a port or a
process. An operator decides which models fit together on this machine, including
context sizes, quantizations and device flags. Switching large models must not
interrupt a stream or require enough memory for both models at once.

## Decisions and approaches

- **Chosen: named groups and exclusive pools.** A group starts and stops as a
  unit. Groups in one pool take turns. Groups outside pools stay resident once
  started. Startup is independent of residency. Names have no built-in meaning.
- **Whole-machine profiles** could describe asymmetric combinations but repeat
  model lists and make a request for a model in several profiles ambiguous.
- **Automatic eviction or a hybrid memory planner** could adapt to free memory,
  but a model's footprint varies with backend, context, caches and other processes.
  The operator prefers a separate YAML configuration per machine.

Use the existing `lunatic-local serve` as a child per model. For speaker labels,
use a group-level diarizer attached to eligible ASR children, not a standalone
HTTP service. These are the agreed choices. The CLI details, validation, routing
fallbacks, scheduling and failure defaults below are design proposals for review.

**Out of scope:** estimating what fits, idle eviction, hot reload, remote upstreams,
public administration APIs, merging transcripts with a separate diarization job,
and changes to inference kernels. A group makes several models available together;
it does not run a transcription → translation → speech pipeline.

## Operator experience

```sh
lunatic-local quickstart                           # general agent guide
lunatic-local proxy --example-config > models.yaml  # use a new file
# Edit paths, flags and groups for this machine.
lunatic-local proxy models.yaml --check
lunatic-local proxy models.yaml
```

`quickstart` is the general agent guide, not a config generator. This checkout
has a README quick start but no CLI command by that name. Cover `probe`, `info`,
single-model `serve` and API discovery, then briefly explain the proxy YAML
(`models`, `groups`, `startup`, `exclusive_pool`, `diarizer`) and the commands above.

`proxy --example-config` prints one valid YAML document with explanatory comments
to stdout, without a banner or Markdown. It needs no config file, hardware probe
or installed models. It neither writes files nor starts the server.
Document the flag in `proxy --help` and the full
schema, defaults and request examples in the shipped `README.md` and `AGENTS.md`.
Include a small-machine variant and how to verify residency with `/v1/models`.
No change to the ordinary `serve` command line.

```yaml
host: 127.0.0.1
port: 8080
default_model: qwen4
wait_timeout_s: 300

models:
  qwen4:
    name: Qwen4 Coding Assistant
    path: ./models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    ctx: 65536
    args: ["--no-draft"]
  flint:
    name: RecursiveSI Flint
    path: ./models/flint-Q4_K_M.gguf
    ctx: 32768
  whisper:
    path: ./models/whisper-large-v3
    args: ["--quant", "q4_1"]
  cohere:
    path: ./models/cohere-transcribe-2.0-nano
  hy-mt3:
    path: ./models/Hy-MT3-1.8B-Q4_K_M.gguf
    ctx: 8192
  tts:
    path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice

groups:
  audio:
    models: [whisper, cohere, hy-mt3, tts]
    startup: eager
    diarizer:
      path: ./models/Nemotron-3-Diarization
      attach_to: [cohere]
  coding:
    models: [qwen4]
    startup: lazy
    exclusive_pool: large
  reasoning:
    models: [flint]
    startup: lazy
    exclusive_pool: large
```

The example assumes hardware that supports the chosen models. On startup only
`audio` loads. Requesting `qwen4`, then `whisper`, then `flint` starts Qwen4,
leaves it alone during transcription, then replaces it with Flint. The audio
children keep running. To fit a smaller machine, put `audio` in `large` too:
requesting any of its members then replaces the large LLM with the whole group.
`hy-mt3` uses chat completions, not the Whisper audio translations endpoint.

### Configuration contract

- `host` (IP, default `127.0.0.1`), `port` (1–65535, default `8080`), optional
  `default_model` (an existing model ID) and `wait_timeout_s` (positive integer,
  default `300`) belong to the proxy. Warn when binding off loopback: there is no
  authentication layer. Configuration is local and trusted; requests cannot set
  flags, paths, ports, executables or environment variables.
- Require nonempty `models` and `groups` mappings. Keys are unique, nonblank,
  case-sensitive strings. Group and pool names are arbitrary internal labels.
  Public model IDs also travel in CLI arguments, URLs and HTTP headers: use one
  or more `/`-separated segments matching `[A-Za-z0-9][A-Za-z0-9._:+-]*` (e.g.
  `team/qwen4:fast`); reserve `default` for lookup. `name` is free-form display
  text only and defaults to the ID. `path` is required.
  Resolve paths, including relative paths in child arguments, from the YAML's
  directory, not the caller's working directory. No shell or variable expansion.
- `ctx` is a positive `u32` for text/decision models; omit to inherit the same
  defaults as `serve` (currently 2048 for GGUF, 32768 for a directory). `args` is
  an optional string array, one argument per element, e.g. `["--tp", "2",
  "--devices", "0,1"]`. Accept known `serve` options and their arity only. Reject
  extra positionals, duplicates, missing values, help/version, other modes and
  overrides of `--host`, `--port`, `--served-model-name`, `--ctx` or `--diarizer`.
  Keep backend-specific weight and runtime validation in `serve`.
- Each group requires a nonempty ordered `models` list. Every ID must belong to
  exactly one group. `startup` defaults to `lazy`; `eager` loads at proxy start,
  not permanently if pooled. At most one eager group per `exclusive_pool`.
  Pool names are nonblank strings, independent of device names and `--slots`.
  No pool means no automatic eviction, including after a lazy first load.
- Use a strict YAML reader with duplicate-key detection, typed fields, one document
  and unknown-field errors. Validate references, paths, model metadata and flags
  before binding or spawning. `--check` runs the same checks, reports resolved
  membership and diarizer eligibility, and exits zero on warnings, nonzero on
  errors. Include the field and offending ID in diagnostics. No loading weights,
  constructing sidecars, binding ports or promising that the combination fits.

## Diarization is a capability of a transcription model

`diarizer` is optional on **any** group. Require a valid Nemotron-3-Diarization
checkpoint `path`. Omitting `attach_to` considers all ASR members; if present it
must be a nonempty list of distinct ASR IDs from this group. It narrows, never
forces, eligibility. Unknown or out-of-group references, non-ASR targets and a
bad checkpoint are configuration errors, not silent omissions.

Use `lunatic_asr::inspect_model`, `diarization_support`, `is_diarizer_dir` and
existing device-selection rules, not names or substring matching on paths.
Cohere Transcribe 2.0 and Nemotron 3.5 ASR have aligned word times. Whisper
(including Turbo) and Nemotron 3.5 Transcribe 30B have estimated word times.
Check the **selected device**, not just the build or the first GPU. Respect
`serve`'s device selection, including `--device` and `LUNATIC_CUDA_DEVICE`.
For automatic attachment follow the validated diarizer targets in `catalog` and
`probe`: Apple Silicon Metal or NVIDIA Blackwell `sm_120a`. CPU and Vulkan are
unsupported. CUDA's loader can also select Ampere `sm_86` and Spark `sm_121a`,
but neither is validated for this model here. Warn and skip attachment on those
or an unconfirmed device; do not change standalone `serve` or expand the catalog.

Only eligible, selected children get `--diarizer <path>`. Warn if a configured
attachment is incompatible or if none qualify; **ordinary ASR remains available**.
Each attachment loads a separate copy. Report that count in `--check` so the
operator can limit it with `attach_to`. An actual child load failure is a group
failure, not permission to silently retry without the requested capability.

Expose effective configuration under `capabilities.audio_diarization` for each
ASR ID, including before its first load. For example, on a supported device:

```json
[
  {"id":"cohere","capabilities":{"audio_diarization":{"supported":true}}},
  {"id":"whisper","capabilities":{"audio_diarization":{"supported":false,"reason":"estimated_word_timestamps"}}}
]
```

Use a stable reason when false: check timestamp eligibility first, then
`not_configured`, `not_selected`, `unsupported_backend` or `unvalidated_device`.
Support means the model is configured for diarization, not that it is resident.
Reuse `asr_http::diar_request` semantics (`diarized_json`, or `verbose_json` with
`diarize=true`, `1` or `yes`). Reject unsupported requests with HTTP 400 **before
switching groups**. Do not silently remove speaker labels or change models. Keep
the child's existing validation as the final check.

## Discovery and routing

- `GET /v1/models` and `/models` list all configured IDs in stable order. Preserve
  the current list envelope and single-ID routes, including percent-decoding.
  Never wake a model on GET. Use `status.value` = `unloaded`, `loading`, `loaded`,
  `draining` or `failed`. Expose configured display name, context where applicable,
  surfaces and known capabilities. Do not expose file paths or raw child flags.
- For cold entries use ASR/TTS inspectors and GGUF/checkpoint metadata, including
  decision-only models. Do not invent runtime-dependent capabilities such as an
  actually loaded vision projector. When ready, use the child's `/v1/models`
  entry for runtime limits and capabilities; overlay public ID, name, proxy state
  and effective diarization. Discard runtime-only claims on unload.
- `GET /v1/models/default` (also `/models/default`) resolves `default_model` or
  the sole model, otherwise 404. `/props` and `/v1/props` describe the default
  text model, or the sole text model if no text default exists. Return known
  properties while cold, live child properties when ready, and only
  `{"models_autoload":true}` if ambiguous or audio-only. Always override the
  single-child `models_autoload` flag to `true` here. Keep Pi discovery stable:
  never choose the most recently loaded model or start one to populate `/props`.
- Route the current `serve` POST paths: `/v1/completions`, `/v1/chat/completions`,
  `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/decisions`,
  `/v1/systemone`, their existing unversioned aliases (`/responses`, `/decisions`,
  `/systemone`), and `/v1/audio/{transcriptions,translations,speech}`. No generic
  forwarding of unknown routes.
- Read the JSON top-level `model`, SystemOne multipart `request` JSON's `model`,
  or audio form `model`. ASR also accepts query `model` for raw audio; a nonempty
  form field overrides it as in `asr_http`. Reuse existing parsers. An explicit
  unknown ID is 404. Wrong surface or malformed selector is 400. For an omitted
  selector or `default`, choose `default_model` if it supports that endpoint,
  otherwise the sole compatible model. If ambiguous or none, return 400 asking
  for a model ID. Never use availability or a requested feature to substitute a
  different model.
- Before eviction validate the route, body size, JSON object or multipart framing
  needed to read routing fields, selector, surface, and ASR task and diarization
  compatibility (share `asr_http::request_task` and query/form precedence). Do not
  duplicate endpoint validators: a bad prompt, voice, codec, streaming option or
  audio file can still cause a switch and a child-side 4xx.
- Bound request buffering, including concurrent uploads and queued bytes. Honor
  the current ceilings: 32 MiB for text/decisions, 256 MiB for ASR, 16 MiB for
  TTS. Reject oversized bodies with 413 and exhausted admission capacity with
  503. Relay original body bytes, path and query with a recomputed length (TTS
  requires it). Forward content types including boundaries, session and image
  opt-in headers, not connection-specific headers, caller credentials or Host.
  Relay end-to-end status, headers (including prefix-cache metrics) and body.
  Stream SSE and PCM immediately with backpressure. Propagate HTTP body errors
  and premature transport EOF as failures. A clean HTTP EOF stays clean: the
  proxy neither inspects nor synthesizes application-level SSE terminators. Never
  replay an inference request automatically.

## Scheduling and process ownership

Use a single owner of transitions per pool; unpooled groups each have their own.
The proxy owns the registry and HTTP traffic, not inference. Reuse the existing
Rust/Tokio/Hyper stack. Avoid a global lock across network I/O or process waits.

1. Bind the public listener after validation and initiate eager groups. A lazy
   group's first inference triggers the same activation. Coalesce concurrent
   requests for that group into one launch. Start members in listed order. Do not
   admit requests until **every** child is ready.
2. Launch the current executable directly with `serve <path> --host 127.0.0.1
   --port 0 --served-model-name <id>` plus the resolved flags. Have each of the
   text, ASR and TTS listeners report its actual `local_addr()` on a private
   child-only channel after binding. Do not reserve and release a port, scrape
   human logs, or trust an unrelated service. Require HTTP 200 from `/health`
   and a matching ID and surface from `/v1/models` before publishing readiness.
3. Grant each admitted request a lease on the whole group, through the **last
   response byte**, not just response headers. On disconnect remove a waiter or
   drop the upstream request/stream and release its lease. Keep GET discovery
   independent. A switch must not cut off a live response in any group member.
4. First waiting request for a different group closes admission to the current
   group. Queue in arrival order, batching consecutive requests for the same
   group. Later arrivals cannot starve a switch. When all leases drain, terminate
   and reap **all** old children before spawning any replacement. If all switch
   waiters cancel before stopping, resume serving the resident group. Other pools
   continue independently.
5. `wait_timeout_s` caps each request's pre-dispatch wait, including draining and
   loading. Remove expired requests with 504, never kill an active stream to meet
   that deadline. Bound each group launch separately by the same duration from
   launch start, including eager loads. A cancelled waiter does not cancel a
   launch already in progress. No new proxy generation timeout after dispatch.

### Failure and shutdown

- A partial launch, startup timeout or invalid readiness reply stops and reaps
  the entire attempted group. Mark it failed and return 503 to its remaining
  waiters. A later request can retry from cold; no automatic reload of the old
  group or tight respawn loop. A crashed child also makes the group unavailable:
  drain surviving siblings before cleanup. A broken upstream request gives 502
  before headers or a broken stream after headers. Never silently reroute it.
- A text worker can fail while its HTTP listener stays up. On an upstream 503 or
  unexpected transport failure, check that same child's `/health` with a short
  timeout. Forward the original result; if health fails, handle the group as a
  crash after draining live responses. Ignore stale checks from an old child.
  No background polling or restarts on ordinary application errors.
- Use SIGTERM, allow a bounded grace for exit and profile flushing, then kill and
  wait if necessary. If exit cannot be confirmed, block the pool rather than
  risk overlapping groups. Preserve `.qsc`, `.asrc`, TTS caches and profiles;
  only process-local KV and warm state are lost on a switch.
- `/health` reports proxy liveness, not whether every lazy model is running.
  Report `starting` during eager activation, `degraded` on group failures and
  `ok` otherwise, HTTP 200 while accepting requests. Failures must not block
  unrelated groups. Log group transitions, latency and exit causes, not prompts,
  uploads or secrets. On SIGINT/SIGTERM stop admission, reject pending requests,
  allow a bounded drain, then terminate and reap all children, including those
  still loading. Arrange for children to exit on loss of the parent as well.

## Verification and implementation latitude

- CPU tests: check that `quickstart` includes general guidance and points to
  `proxy --example-config`. Parse that flag's stdout as YAML and validate the
  example against temporary fixtures. Cover duplicate keys, invalid membership,
  two eager groups in a pool, reserved flags, config-relative paths, `--check`
  without side effects, overrides and defaults.
- Test cold discovery and correct routing with JSON, multipart (including a late
  `model` field), raw audio, aliases, unknown IDs, ambiguous defaults, body limits
  and incompatible requests. Verify no GET or rejected selector triggers a switch.
- With small fake child servers, record launches and exits. Verify eager plus
  pinned-lazy groups, single launch on concurrent misses, group readiness,
  Qwen4 → Flint → Qwen4 without overlap, fairness, queue timeout, cancellation,
  sibling streams, independent pools, partial failure, crash, retry and shutdown.
  Exercise SSE and chunked PCM with a slow reader and an aborted connection.
- Test eligibility with mock devices and metadata, including no compatible ASR,
  restricted attachment, unvalidated devices and multiple copies. Also test a
  live but unhealthy child and distinguish failed transport from clean SSE EOF.
  Run direct `serve` regressions and optional live checks on supported hardware
  for transcription with/without speakers, streamed audio and actual memory
  release across a switch. Record backend coverage; fake children do not prove
  GPU fit.
- Builder choices: internal module boundaries, maintained YAML parser compatible
  with strict checks, child notification transport, queue and byte ceilings,
  shutdown grace periods and diagnostic wording. Document chosen limits. No new
  model family or hardware target is introduced.
