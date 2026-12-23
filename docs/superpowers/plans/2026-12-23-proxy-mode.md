# Proxy Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Serve several configured model IDs at one address, keeping chosen groups resident and switching mutually exclusive groups without interrupting active responses.

**Architecture:** The CLI validates a machine-local registry, answers discovery requests itself and forwards inference to supervised copies of `lunatic-local serve`. One asynchronous owner per exclusive pool (or private unpooled group) controls admission, readiness and teardown. A response owns its group's lease until completion or disconnect.

**Tech Stack:** Rust 2024, `yaml-rust2` 0.11, existing `serde_json`, Tokio 1, Hyper 1 HTTP/1.1, `hyper-util`, `http-body-util`, `bytes`, `libc` and `tempfile`. Linux and macOS.

**Spec:** [2026-12-23-proxy-mode-design.md](../specs/2026-12-23-proxy-mode-design.md) at `b214e2c`. Read it alongside this plan.

## Global Constraints

- `quickstart` is the general agent guide. Only `proxy --example-config` prints a standalone annotated YAML document. Neither writes a file.
- `proxy models.yaml --check` and startup share validation. No loading weights, constructing sidecars, binding ports or promising that the combination fits during checks.
- Defaults: `127.0.0.1:8080`, `wait_timeout_s: 300`, `startup: lazy`, text `ctx` 2048 for GGUF and 32768 for a directory. No automatic memory scheduling or idle eviction.
- One group per ID, at most one eager group per exclusive pool. Never overlap old and new groups in one pool; never stop a live response to meet a switch deadline.
- Preserve ordinary `serve`, `.qsc`, `.asrc`, TTS caches and profiles. No new model family, backend, standalone diarization API, auth system or remote upstreams.
- GETs never start models. Validate routing before eviction. Limit requests to 32 MiB for text/decisions, 256 MiB for ASR and 16 MiB for TTS. Never replay inference.
- Only attach a diarizer to selected eligible ASR children on Apple Silicon Metal or NVIDIA Blackwell `sm_120a`. Do not change direct-service eligibility.

## Review Focus

1. An agent invokes `--check` from a different directory and includes a space in a draft path: use the YAML directory and preserve one argv element (Task 1).
2. Device 0 is Blackwell but the selected GPU is Ampere: advertise no diarization and start plain ASR (Task 2).
3. A late multipart `model` overrides a query selector after binary audio: route the form choice or reject it before draining anything (Task 3).
4. A queued switch is abandoned while a stream is open and new requests arrive for the incumbent: admit them again without restarting it (Task 5).
5. A client disappears before upstream headers or mid-PCM: close the child connection and release exactly one lease, without marking a healthy worker failed (Task 6).

---

## File map and test loop

One feature, seven reviewable increments. Work in `.worktrees/feat-proxy-mode` on `feat/proxy-mode`. In paths below `P` is `crates/cli/src/proxy`. Private interfaces are visible to sibling modules only. `Result<T>` means `anyhow::Result<T>` unless an error type is given.

| Files | Responsibility |
|---|---|
| `crates/cli/Cargo.toml`, `Cargo.lock`, `crates/cli/src/{lib,main}.rs`, `P/mod.rs` | Dependencies, help, command dispatch and lifecycle |
| `P/{config.rs,example.yaml,registry.rs}` | Typed YAML, reusable sample, metadata and exact child argv |
| `P/{route.rs,discovery.rs}`, `crates/cli/src/asr_http.rs`, `crates/serve/src/decisions.rs` | Request selection, shared parsing and discovery snapshots |
| `P/{child.rs,upstream.rs}`, `crates/serve/src/http.rs`, `crates/cli/src/{asr_http,tts_http}.rs` | Private child channel, readiness, HTTP client and reaping |
| `P/{pool.rs,http.rs}` | Exclusive residency and streaming public HTTP |
| `P/{fixtures.rs,tests.rs}`, inline module tests | Temporary checkpoints, fake subprocesses and loopback tests; no production test switch |
| `README.md`, `AGENTS.md` | Shipped operator and agent instructions |

Run from the worktree root in Bash. Register each test module in its parent at the red step. The code blocks show assertions on test fixtures, not complete test bodies. Define these shell helpers in each new shell; each `pt` run must report the named tests actually ran, not just zero failures. For red runs require a missing planned symbol or the expected failed assertion, not an unrelated build error. Update the lockfile with an unlocked build only when changing dependencies.

```sh
set -o pipefail
P=crates/cli/src/proxy
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0
pt() { cargo test --locked -p lunatic-local --no-default-features --features cpu --lib "$@"; }
buildcli() { cargo build --locked -p lunatic-local --no-default-features --features cpu --bin lunatic-local; }
cli=target/debug/lunatic-local
```

### Task 1: Strict configuration and reusable template

**Files:** Create `P/{mod.rs,config.rs,example.yaml}`. Modify `crates/cli/{Cargo.toml,src/lib.rs}`, `Cargo.lock`. Test in `P/config.rs`.

**Interfaces:** Consumes the spec's configuration contract and actual `serve` flags in `crates/cli/src/main.rs`. Produces `proxy::EXAMPLE: &str`, `Config::parse(yaml: &str, base: &Path) -> Result<Config>` and `Config::read(file: &Path) -> Result<Config>`.

- [ ] **1. Write `proxy::config::tests` first.** Use the spec's six-model example and a minimal `models: {a: {path: a.gguf}}` / `groups: {g: {models: [a]}}` document. In `relative_argv` supply `args: ["--draft", "my drafts/d.gguf"]` and an absolute temporary base. In `rejects_invalid_config` table-test duplicate keys at each depth, two documents, unknown fields, bad scalar types, invalid IDs, `default`, empty/duplicate/missing membership, two eager peers, bad ports/timeouts/ctx and malformed/reserved args.

```rust
// defaults_and_example
assert_eq!(minimal.addr.to_string(), "127.0.0.1:8080");
assert_eq!(minimal.wait, Duration::from_secs(300));
assert!(!minimal.groups["g"].eager);
assert_eq!((demo.models.len(), demo.groups.len()), (6, 3));
// relative_argv
assert_eq!(cfg.models["a"].args, ["--draft", base.join("my drafts/d.gguf").to_str().unwrap()]);
// rejects_invalid_config: one row per invalid document and expected field
assert!(Config::parse(input, base).unwrap_err().to_string().contains(field));
```

- [ ] **2. Red:** `pt proxy::config` → missing `Config`/`EXAMPLE`.
- [ ] **3. Implement `Config::parse` and `read` in `P/config.rs`.** Add `yaml-rust2 = { version = "0.11", default-features = false }` to the CLI. Use `YamlLoader::load_from_str` (rejects duplicate keys), consume typed fields and reject leftover keys. Use `SocketAddr`, `Duration`, `Option<String>` default ID and `BTreeMap<String, Model>` / `BTreeMap<String, Group>`. `Model` holds display name, `PathBuf`, `Option<u32>` ctx and `Vec<String>` args; `Group` holds ordered IDs, eager bool, optional pool and optional `Diarizer { path: PathBuf, attach_to: Option<Vec<String>> }`. Validate ID segments per spec; group/pool names need only be nonblank. Check positive ranges and representable deadlines. Join paths to the absolute config directory, without changing process cwd.
- [ ] **4. Implement `config::normalize_args(args: &mut [String], base: &Path) -> Result<()>`.** Whitelist the flags actually read by `serve` including global flags used there, distinguish switches from value flags and resolve `--draft`, `--ple`, `--mmproj`. Reject positional, repeated, missing, mode-changing and proxy-owned arguments, including flags disguised as values. Store the sample once in `P/example.yaml` with comments identifying placeholder paths and the small-machine change; `include_str!` it in `P/mod.rs`. Export `proxy` from `lib.rs` for CPU/Vulkan/Metal/CUDA builds using the existing speech-module feature guard.
- [ ] **5. Green:** `cargo build -p lunatic-local --no-default-features --features cpu --bin lunatic-local && pt proxy::config` → all parser cases pass; inspect the lockfile for unrelated changes.
- [ ] **6. Commit:** `git add Cargo.lock crates/cli/{Cargo.toml,src/lib.rs} "$P"/{mod.rs,config.rs,example.yaml} && git commit -m 'feat(proxy): validate machine-local YAML groups and serve arguments'`.

### Task 2: Cold registry, diarization and agent-facing CLI checks

**Files:** Create `P/{registry.rs,fixtures.rs}`. Modify `P/mod.rs`, `crates/cli/src/{lib,main}.rs`. Test in `P/registry.rs` and `lib.rs`.

**Interfaces:** Consumes Task 1 `Config::read` and `EXAMPLE`. Produces `proxy::check(path: &Path) -> Result<String>`, `Registry::inspect(config: Config) -> Result<Registry>`, `Registry::report(&self) -> String` and `Entry { id: String, group: String, kind: Kind, argv: Vec<String>, cold: Value }`. `Registry` retains `config`, sorted `entries` by ID and `warnings: Vec<String>`. `Kind` is `Text | Decision | Asr { translate: bool } | Tts`.

- [ ] **1. Write `cold_registry`, `selected_device`, `attachment_rules`, `quickstart_is_guidance` tests.** `fixtures::demo() -> (TempDir, Config)` materializes the sample relative to a temp directory: GGUF v3 headers as in `cli/src/budget.rs`, tiny `config.json` fixtures from `lunatic-{asr,tts}/src/lib.rs` inspection tests and `model::nemotron3_diar::MODEL_TYPE`. Add a decision-only GGUF variant. Test no eligible ASR, no filter, two eligible IDs, duplicate/nonmember/non-ASR filters, a bad diarizer path and CPU mode. For `selected_device` inject CUDA capabilities `[Some((12,0)), Some((8,6))]` without mutating process env. For `attachment_rules` inject Metal, CPU and Spark as well as Blackwell.

```rust
// cold_registry, quickstart_is_guidance
assert_eq!(reg.entries["qwen4"].cold["context_length"], 65536);
assert_eq!(reg.entries["whisper"].cold["capabilities"]["audio_diarization"]["reason"], "estimated_word_timestamps");
assert!(!dir.path().join("models/flint-Q4_K_M.qsc").exists());
assert!(guide.contains("probe") && guide.contains("serve") && guide.contains("proxy --example-config"));
// selected_device, attachment_rules
assert_eq!(diar_device(AsrDeviceArg::Gpu(1), Some("0"), &caps, false), DiarDevice::Unvalidated);
assert_eq!(diar_device(AsrDeviceArg::Auto, Some("1"), &caps, false), DiarDevice::Unvalidated);
assert_eq!(diar_device(AsrDeviceArg::Gpu(0), Some("1"), &caps, false), DiarDevice::Eligible);
assert!(!entry.argv.iter().any(|a| a == "--diarizer"));
assert_eq!(eligible.argv.iter().filter(|a| a.as_str() == "--diarizer").count(), 1);
```

- [ ] **2. Red:** `pt proxy::registry` and `pt quickstart_is_guidance` → missing registry and help topic.
- [ ] **3. Implement `Registry::inspect` in `P/registry.rs`.** Validate paths and inspect ASR/TTS directories first; reuse `format_asr_model_entry` and `format_tts_model_entry`. For text use `Gguf::open_header_only` (`mistral3` plus `mistral3.decision.type=nvidia-nemotron-decision` is decisions-only), `NemoChonkConfig::is_nemochonk_dir`, or HF config metadata for Qwen4/Inkling as in `serve::Engine`. Reject unknown metadata and audio `ctx`. Populate cold IDs, `display_name`, endpoints, surfaces, context and known capabilities without runtime guesses. Build argv starting with `serve`, absolute path, `--host 127.0.0.1 --port 0 --served-model-name <id>`, resolved text ctx and validated args. Never open an engine.
- [ ] **4. Implement `registry::diar_device(device: AsrDeviceArg, env: Option<&str>, caps: &[Option<(i32,i32)>], metal: bool) -> DiarDevice` and attachment selection.** Use `asr::parse_device_arg`; preserve actual CUDA ordinal slots including failed queries. Follow `lunatic-asr` auto selection (explicit, `LUNATIC_CUDA_DEVICE`, first supported), not the host's primary card. Return `Eligible`, `Unsupported` or `Unvalidated`. Check Metal device 0, feature gates and `diarization_support`/`is_diarizer_dir`; enforce the spec's reason precedence and `attach_to` rules. Append `--diarizer` only when eligible. Report groups, attachments, copy count and warnings, including zero matches. Probe devices only when needed.
- [ ] **5. Wire `quickstart`, `proxy --example-config` and `proxy FILE --check` in `main.rs` before global serve flags mutate the environment.** Add `HelpTopic::{Quickstart,Proxy}`, `topic_from_cmd`, `render_help`, overview and usage entries. Match raw arguments exactly; no mixed modes. Print `EXAMPLE` unchanged, guide text separately, and `proxy::check` output for checks. Implement `check` in `P/mod.rs` as `Config::read` → `Registry::inspect` → `report`; reject unexpected arguments. No listener yet. Keep the no-backend build consistent with the module guard.
- [ ] **6. Green:** `pt proxy::registry && pt quickstart_is_guidance && buildcli && "$cli" quickstart && "$cli" proxy --example-config | cmp - "$P/example.yaml"` → tests pass, guide describes discovery and proxy fields, template identical.
- [ ] **7. Commit:** `git add crates/cli/src/{lib,main}.rs "$P"/{mod,registry,fixtures}.rs && git commit -m 'feat(proxy): inspect model capabilities and expose quickstart, example and check'`.

### Task 3: Discovery and pre-dispatch routing

**Files:** Create `P/{route.rs,discovery.rs}`. Modify `P/mod.rs`, `crates/cli/{Cargo.toml,src/asr_http.rs}`, `crates/serve/src/decisions.rs`, `Cargo.lock`. Test in both new modules.

**Interfaces:** Consumes `&Registry` and `Kind` from Task 2. Produces `route::limit(path: &str) -> Option<usize>`, `route::select<'a>(r: &'a Registry, uri: &Uri, ct: &str, body: &[u8]) -> Result<&'a Entry, Problem>`, `Problem(StatusCode, String)`, `discovery::get(r: &Registry, views: &Views, path: &str) -> Result<Value, Problem>`. `Views` stores `groups: BTreeMap<String, View>` and `starting: BTreeSet<String>` of pending initial eager loads. `View { phase: Phase, live: BTreeMap<String, Live> }` indexes `Live { addr: SocketAddr, model: Value, props: Option<Value> }` by ID.

- [ ] **1. Write `discovery_never_loads`, `routing_table`, `late_audio_selector` and `bad_requests` tests.** Use `fixtures::demo`, a synthetic loaded snapshot and no processes. Table all spec routes/aliases, `default`, no selector, ambiguous ASR, decisions-only, TTS JSON/form, SystemOne's first `request` part, raw ASR and malformed JSON/multipart. Put `model=cohere` after a binary file with `?model=whisper`; repeat with `task=translate` and incompatible diarization.

```rust
// discovery_never_loads: check cold, loaded and unloaded again
assert_eq!(list["data"].as_array().unwrap().len(), 6);
assert_eq!(props["models_autoload"], true);
assert_eq!(decoded["id"], "team/qwen4:fast");
assert!(!list.to_string().contains("--no-draft"));
// routing_table, late_audio_selector, bad_requests
assert_eq!(route::select(&reg, &uri, &ct, &form).unwrap().id, "cohere");
assert_eq!(failure.0, StatusCode::BAD_REQUEST);
assert_eq!(unknown.0, StatusCode::NOT_FOUND);
```

- [ ] **2. Red:** `pt proxy::route` and `pt proxy::discovery` → missing route/view APIs.
- [ ] **3. Implement `limit` and `select` in `P/route.rs`.** Add Hyper 1 `http1,server,client` directly to CLI. Share `serve::decisions::MAX_BODY_BYTES` by making it public and lift ASR's local limit to `pub(crate) const MAX_ASR_BODY_BYTES`; use existing `MAX_TTS_BODY_BYTES`. Share `asr_http` query/form handling, `request_task` and `diar_request` via crate visibility, not a second interpretation. Check multipart framing before using the permissive ASR parser, including its boundary sniff fallback. Use `serve::decisions::parse_multipart` for SystemOne/TTS. Reject malformed selectors rather than treating them as omitted. Resolve explicit ID, compatible default, then sole compatible endpoint as specified; validate task and diarization only after selection. Never parse and re-encode the forwarded bytes.
- [ ] **4. Implement `discovery::get` in `P/discovery.rs`.** Missing views mean `unloaded`; other phases are `loading`, `loaded`, `draining`, `failed`. Overlay live metadata as specified, without path/argv leakage or stale runtime claims. Use `serve::http::percent_decode_path_segment`, stable sorted list envelope and distinct `/models/default` vs `/props` fallbacks. Set `models_autoload:true`; `/health` prioritizes failures (`degraded`), then initial eager activation (`starting`), otherwise `ok`. Unknown GETs are 404.
- [ ] **5. Green:** `cargo build -p lunatic-local --no-default-features --features cpu --bin lunatic-local && pt proxy::route && pt proxy::discovery && pt asr_http` → all pass.
- [ ] **6. Commit:** `git add Cargo.lock crates/cli/{Cargo.toml,src/asr_http.rs} crates/serve/src/decisions.rs "$P"/{mod,route,discovery}.rs && git commit -m 'feat(proxy): discover cold models and validate selectors before switching'`.

### Task 4: Child ownership, readiness and cancellable loopback transport

**Files:** Create `P/{child.rs,upstream.rs}`. Modify `P/{mod,fixtures}.rs`, `crates/cli/{Cargo.toml,src/main.rs,src/asr_http.rs,src/tts_http.rs}`, `crates/serve/src/http.rs`, `Cargo.lock`. Test in `P/child.rs`.

**Interfaces:** Consumes `Entry` and `Live`. Produces `child::spawn(entry: &Entry, exits: &mut JoinSet<Result<ExitStatus>>) -> Result<Worker>` with `Worker { ready: oneshot::Receiver<Result<Live>>, stop: oneshot::Sender<()> }`; `upstream::send(addr: SocketAddr, req: Request<Full<Bytes>>) -> Result<(Response<Incoming>, Driver)>` (async) and `upstream::healthy(addr: SocketAddr) -> bool` (async).

- [ ] **1. Write `child_handshake`, `bad_readiness`, `parent_loss` and `termination` tests.** In `P/fixtures.rs` re-exec the libtest binary with `--ignored --exact proxy::fixtures::child --nocapture` via a `#[cfg(test)]` command constructor. The ignored test binds loopback port zero and exercises the real private channel. Pass ID and temporary control directory to that child only. Make the fixture a no-op without its test marker, including under `--include-ignored`. Use per-ID gate files and a lifecycle log for delayed ready, bad ID/surface, exit, unhealthy status, stalled responses and ignored SIGTERM. Use bounded waits for observed events, not fixed sleeps. Simulate parent loss by closing the parent socket while the fake is still loading.

```rust
// child_handshake, bad_readiness, parent_loss, termination
assert!(live.addr.ip().is_loopback() && live.addr.port() != 0);
assert_eq!(live.model["id"], entry.id);
assert!(bad.ready.await.unwrap().is_err());
assert!(exits.join_next().await.unwrap().unwrap().is_ok());
assert!(exits.is_empty());
```

- [ ] **2. Red:** `pt proxy::child` → missing `spawn` and channel helpers.
- [ ] **3. Implement `serve::http::{watch_proxy_parent() -> anyhow::Result<()>, report_proxy_addr(addr: SocketAddr) -> anyhow::Result<()>}`.** On Unix only for `LUNATIC_PROXY_CHILD=1`, use a private Unix stream pair, child end installed as stdin. Watch EOF on a duplicated descriptor in a blocking thread before `serve` starts loading; exit on parent loss. Write the actual loopback port as two big-endian bytes after binding, using `listener.local_addr()` at all three listener sites. Standalone calls are no-ops. Keep `serve_with_opts` and speech signatures unchanged.
- [ ] **4. Implement `upstream::send` and `healthy` in `P/upstream.rs`.** Mirror `serve`'s `bytes`, `http-body-util`, `hyper-util` Tokio dependencies; enable Tokio `net,macros,io-util,process,signal,sync,time` alongside `rt-multi-thread`. Use a new Hyper HTTP/1 client handshake per call. `Driver` aborts the connection task on drop, including while awaiting headers. Limit internal GET metadata to 1 MiB and health checks to 2 s. Require 200, expected ID and matching surfaces; fetch `/props` only for text/decision children.
- [ ] **5. Implement `spawn` in `P/child.rs`.** Use `current_exe`, argv, `process_group(0)`, `kill_on_drop(true)` and `OwnedFd` → `Stdio`. Set `LUNATIC_PROXY_CHILD=1` only on that command. Keep the parent end alive until reaped. Accept only a nonzero two-byte port, always connecting to `127.0.0.1`. Each monitor owns one `tokio::process::Child` and selects on readiness, stop and exit even during initialization. Send readiness once. On stop, lost owner or startup error send SIGTERM, allow 10 s, then kill if necessary and always `wait`. Return reaping failures through the join set. No log scraping or shell.
- [ ] **6. Green:** `cargo build -p lunatic-local --no-default-features --features cpu --bin lunatic-local && pt proxy::child && pt tts_http && pt asr_http` → readiness and exit cases pass without orphan processes.
- [ ] **7. Commit:** `git add Cargo.lock crates/cli/{Cargo.toml,src/main.rs,src/asr_http.rs,src/tts_http.rs} crates/serve/src/http.rs "$P"/{mod,fixtures,child,upstream}.rs && git commit -m 'feat(proxy): supervise loopback serve children with private readiness and exit tracking'`.

### Task 5: Fair group switching and recovery

**Files:** Create `P/pool.rs`. Modify `P/{mod,fixtures}.rs`. Test in `P/pool.rs` using Task 4's children.

**Interfaces:** Consumes `Registry`, `Views`, `child::spawn` and `upstream::healthy`. Produces `Pools::start(reg: Arc<Registry>) -> Pools`, `Pools::acquire(&self, entry: &Entry, deadline: tokio::time::Instant) -> Result<Lease, Problem>` (async), `Lease { addr: SocketAddr, ... }`, `Lease::suspect(&self)`, `Pools::shutdown(&self)` (async) and `Pools::views: Arc<std::sync::RwLock<Views>>` shared by owners.

- [ ] **1. Write `eager_and_single_flight`, `fair_drain`, `abandoned_switch`, `partial_failure`, `stale_health`, `shutdown_loading` tests.** Gate the last audio member; hold two sibling leases. Test audio both in `large` and unpooled. Queue B then A behind resident A, release leases separately. Repeat cancelling B and expiring B (504); in both cases require the later A to proceed before the original A lease ends. Check an unrelated pool still serves, unpooled lazy stays warm, a failed member fails all its waiting requests (503), a fresh request retries, and old health results cannot fail a replacement. Exercise unexpected death and the blocked-pool path for an unconfirmed reap.

```rust
// single-flight, fair_drain, abandoned_switch
assert_eq!(starts_while_loading, 1);
assert!(!pending.is_finished()); // one sibling lease still held
assert_eq!(ordered_starts, ["qwen4", "flint", "qwen4"]);
assert!(last_old_exit < first_new_start);
assert_eq!(resident_pid_after_cancel, original_pid);
assert_eq!(expired.0, StatusCode::GATEWAY_TIMEOUT);
assert!(later_a_admitted_while_stream_open);
// partial_failure, shutdown_loading
assert_eq!(failed.0, StatusCode::SERVICE_UNAVAILABLE);
assert_eq!(remaining_children, 0);
```

- [ ] **2. Red:** `pt proxy::pool` → missing `Pools`.
- [ ] **3. Implement `Pools::start`, `acquire` and lease drop in `P/pool.rs`.** Key owners by distinct `Private(group)`/`Shared(pool)` variants. Publish group view changes under a short write lock, never over awaits. Each owner selects over commands, FIFO waiters, readiness, exits and deadlines. Use a reply oneshot per waiter; cancellation wakes the owner to prune it. Tag leases by generation and release exactly once, including failed reply delivery. Serve the consecutive front batch only; a different head stops admission until the group drains or that switch disappears.
- [ ] **4. Implement transitions, `Lease::suspect` and `Pools::shutdown`.** Seed `Views.starting` before accepting work; remove each eager name when its first attempt settles. Launch members sequentially, publish `loaded` only after all ready. One deadline per launch independent of waiter deadlines; cancellation does not abort a started launch. On switch, stop all old workers and join every monitor before starting any replacement. On failure drain healthy siblings, reap the whole group, mark failed, reject that attempt's waiters and require new demand to retry. Block the pool if reaping is unconfirmed. Probe only on suspicion, asynchronously and generation-checked. Shutdown rejects pending work, cancels launches, allows 30 s for live leases then stops and joins every worker and owner.
- [ ] **5. Green:** `pt proxy::pool` → all cases pass; repeat `pt fair_drain` and `pt abandoned_switch` with parallel clients and verify recorded event order.
- [ ] **6. Commit:** `git add "$P"/{mod,pool,fixtures}.rs && git commit -m 'feat(proxy): switch groups fairly after draining requests and reaping workers'`.

### Task 6: Bounded HTTP relay and cancellation

**Files:** Create `P/{http.rs,tests.rs}`. Modify `P/{mod,fixtures}.rs`. Test through actual loopback sockets in `P/tests.rs`.

**Interfaces:** Consumes Tasks 3–5 `route`, `discovery::get`, `Pools`, `Lease`, `Driver`, `upstream::send`. Produces `http::serve(listener: tokio::net::TcpListener, registry: Arc<Registry>, shutdown: oneshot::Receiver<()>) -> Result<()>` (async), with pool ownership inside the listener lifetime.

- [ ] **1. Write `proxy::tests::{no_wake,relay_bytes,limits,stream_switch,disconnect,upstream_failure}`.** Bind port zero in tests; the fake echoes received target, headers and byte count, and can gate first headers and final chunks. Include chunked uploads, SSE without terminal event but clean HTTP EOF, truncated PCM, a simultaneous unrelated request, a warm 4xx, 503 with healthy/unhealthy probes and admission exhaustion. Test accounting with small injected semaphore capacities, not 512 MiB allocations.

```rust
// no_wake, limits, relay_bytes
assert!(launches_before_valid_post.is_empty());
assert_eq!(limits_bytes, [32 << 20, 256 << 20, 16 << 20]);
assert_eq!((oversized, exhausted), (413, 503));
assert_eq!(upstream_body, input_bytes);
assert!(seen_session && seen_image_opt_in && !seen_credentials);
// stream_switch, disconnect, upstream_failure
assert!(first_frame_before_release && !replacement_started);
assert!(upstream_saw_disconnect && replacement_ready);
assert!(truncated_body.is_err() && clean_eof.is_ok());
assert_eq!(post_attempts, 1);
```

- [ ] **2. Red:** `pt proxy::tests` → missing relay.
- [ ] **3. Implement `http::serve` and `async fn handle(req: Request<Incoming>, state: Arc<State>) -> Response<Body>` in `P/http.rs`.** `State` holds the registry, pools and admission semaphores; `Body` is `http_body_util::combinators::UnsyncBoxBody<Bytes, hyper::Error>`. Use Hyper HTTP/1 `service_fn` and TokioIo. GET reads views only. For POST, validate path, cap at 64 outstanding requests and 512 MiB total reserved upload/queued bodies using nonblocking owned permits. Reserve known length or the route ceiling for chunked input and use `Limited` regardless of length. Fail 413/503 before dispatch. Apply the request deadline through admission, not to generation. Use JSON errors for proxy failures, including 502 before upstream headers. Keep body bytes intact, send origin-form path/query, generated Host/length, content type, `X-Session-Id`, `X-Lunatic-Session` and `TypeSafe-Danger-Zone-Images`. Strip hop-by-hop fields including `Connection` tokens in both directions.
- [ ] **4. Implement `Relay` as `hyper::body::Body<Data=Bytes, Error=hyper::Error>` and box with local responses.** Own `Incoming`, `Driver` and `Lease` through EOF/drop. Poll upstream frames on demand; forward status, end-to-end headers and transport errors unchanged. Call `suspect` on 503 or transport errors, not downstream cancellation. Stop accepting on shutdown, gracefully stop connections, await pool shutdown and bound connection cleanup. No detached connection task may keep leases alive indefinitely.
- [ ] **5. Green:** `pt proxy::tests && pt proxy::` → fake children and socket tests pass, including disconnect before headers and mid-PCM, without hangs.
- [ ] **6. Commit:** `git add "$P"/{mod,http,tests,fixtures}.rs && git commit -m 'feat(proxy): relay bounded requests and hold group leases through streaming responses'`.

### Task 7: Run mode, signals and shipped instructions

**Files:** Modify `crates/cli/src/main.rs`, `P/mod.rs`, `README.md`, `AGENTS.md`. Create `crates/cli/tests/proxy_cli.rs`.

**Interfaces:** Consumes `Config::read`, `Registry::inspect` and `http::serve`. Produces `proxy::run(path: &Path) -> Result<()>` and the complete command surface in the spec.

- [ ] **1. Write `cli_contract` and `lazy_start_and_shutdown`.** Use `env!("CARGO_BIN_EXE_lunatic-local")`, a temp directory, an ASR config-only fixture and relative paths from a different cwd. Exercise help, guide, YAML stdout, `--check` while its public port is occupied, invalid input, and startup on loopback. Use bounded readiness polling and a child cleanup guard as in `crates/cli/tests/diar_server.rs`; run once per SIGINT/SIGTERM.

```rust
assert_eq!(example.stdout, lunatic_local::proxy::EXAMPLE.as_bytes());
assert!(check.status.success() && !invalid.status.success());
assert_eq!(health["status"], "ok");
assert_eq!(models["data"][0]["status"]["value"], "unloaded");
assert!(exit.success() && port_released);
```

- [ ] **2. Red:** `cargo test -p lunatic-local --locked --no-default-features --features cpu --test proxy_cli` → bare `proxy FILE` does not yet serve.
- [ ] **3. Implement `proxy::run` and dispatch it.** Validate first, warn for non-loopback, initialize the CLI's Tokio runtime, install Unix signal listeners before any child starts, bind the configured socket and send shutdown on either signal. Always await `http::serve`, including accept errors. Log transitions, elapsed time and exit causes, not request contents, credentials or full argv.
- [ ] **4. Document the verified CLI sequence in `README.md` and `AGENTS.md`.** Include all fields, defaults, flags and limits, path/ID rules, machine-specific examples, how to avoid overwriting an existing YAML, group memory and repeated diarizer costs, validation vs actual fit, cold/live discovery, selection and failure behavior, and curl examples for switching, transcription and HY-MT3 chat. Keep direct `serve` instructions.
- [ ] **5. Green and regression:** run the following. Require successful builds, nonzero tests run and zero failures; record skips separately.

```sh
buildcli && cargo test --locked --no-default-features --features lunatic-local/cpu \
  -p lunatic-local -p serve --lib --bin lunatic-local --test proxy_cli --test pure --test responses
git diff --check
```

- [ ] **6. Platform checks:** on equipped Linux run `cargo test --workspace --locked --features vulkan,cuda`; on macOS use `cargo test --workspace --locked --features metal`. On available supported hardware run `probe`, `info` for the LLMs, `proxy models.yaml --check`, then `proxy models.yaml`. Verify plain and diarized ASR, streaming PCM, and Qwen4 → Flint → Qwen4 during SSE using `/v1/models`, process exit order and device memory. Send SIGTERM, verify no child remains and sidecars persist. Report any unrun platform or model combination; CPU fixtures alone do not establish memory fit.
- [ ] **7. Commit:** `git add crates/cli/src/main.rs "$P/mod.rs" crates/cli/tests/proxy_cli.rs README.md AGENTS.md && git commit -m 'feat(cli): run proxy mode and document agent and operator workflows'`.
