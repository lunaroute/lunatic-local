//! The `lunatic-local` binary's library half, so the budget maths and CLI parser are testable.

#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod asr;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod asr_http;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod diar;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod diar_format;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod tts_http;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod voice_http;
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
pub mod proxy;
pub mod budget;
pub mod catalog;
#[cfg(feature = "cuda")]
pub mod glimmer_bench_cuda;
pub mod probe;

/// File `serve --kv-snapshot` uses for `model_id` under `dir` (the proxy's `kv_cache_dir`, or
/// `LUNATIC_KV_SNAPSHOT_DIR`): IDs may contain `/` and `:`, which file names cannot.
pub fn kv_snapshot_file(dir: &std::path::Path, model_id: &str) -> std::path::PathBuf {
    let safe: String = model_id
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' })
        .collect();
    dir.join(format!("{safe}.kv"))
}

/// `serve` treats these `--kv-snapshot` values as disabled instead of a path.
pub fn kv_snapshot_disabled(value: &str) -> bool {
    matches!(value.trim(), "0" | "off" | "false" | "none")
}

pub fn version_string() -> String {
    format!("lunatic-local {}", env!("CARGO_PKG_VERSION"))
}

/// Server-lifetime request counters for `GET /status` (`/v1/status`) on ASR, TTS, and Voice ID servers.
pub(crate) struct ServiceStatus {
    started_ms: u128,
    submitted: std::sync::atomic::AtomicU64,
    completed: std::sync::atomic::AtomicU64,
    failed: std::sync::atomic::AtomicU64,
}

pub(crate) struct StatusGuard<'a> {
    status: &'a ServiceStatus,
    done: bool,
}

impl ServiceStatus {
    pub(crate) fn new() -> Self {
        let started_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        Self {
            started_ms,
            submitted: std::sync::atomic::AtomicU64::new(0),
            completed: std::sync::atomic::AtomicU64::new(0),
            failed: std::sync::atomic::AtomicU64::new(0),
        }
    }

    pub(crate) fn begin(&self) -> StatusGuard<'_> {
        self.submitted.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        StatusGuard { status: self, done: false }
    }

    pub(crate) fn json(&self, model: &str, kind: &str) -> serde_json::Value {
        use std::sync::atomic::Ordering::Relaxed;
        serde_json::json!({
            "status": "ok",
            "model": model,
            "type": kind,
            "started_ms": self.started_ms,
            "requests": {
                "submitted": self.submitted.load(Relaxed),
                "completed": self.completed.load(Relaxed),
                "cancelled": 0u64,
                "failed": self.failed.load(Relaxed),
            },
            "metrics": {
                "decode_tokens": 0u64,
                "decode_wall_ms": 0u64,
                "emitted_tokens": 0u64,
            },
        })
    }
}

impl StatusGuard<'_> {
    pub(crate) fn finish_ok(&mut self) {
        if !self.done {
            self.done = true;
            self.status.completed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

impl Drop for StatusGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.status.failed.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

pub const BOOL_FLAGS: &[&str] = &[
    "--help",
    "-h",
    "--version",
    "-V",
    "--no-draft",
    "--stdin-jsonl",
    "--no-mmproj",
    "--bf16",
    "--nvfp4-moe",
    "--kv-bf16",
    "--kv-fp8",
    "--kv-q8",
    "--host-kv",
    "--no-host-kv",
    "--ple-gpu",
    "--ple-cpu",
    "--no-moe-profile",
    "--all-quants",
    "--all",
    "--json",
    "--leading-space-words",
    "--cpu",
    "--vad",
    "--no-vad",
    "--no-whisper-filter",
    "--return-speaker-embeddings",
    "--identify-speakers",
    "--oneshot",
];

/// Resolve effective `(tp, pp, peer)` for `serve`:
/// - When `--peer` (or `LUNATIC_PEER`) is set, `--tp` defaults to `2` and explicit `--tp != 2`
///   or `--pp > 1` fails fast with a clear error.
/// - When `--peer` is absent, `--tp` and `--pp` default to `1`.
pub fn resolve_serve_peer_tp_pp(
    peer_raw: Option<&str>,
    tp_arg: Option<usize>,
    tp_env: Option<usize>,
    pp_arg: Option<usize>,
    pp_env: Option<usize>,
) -> anyhow::Result<(usize, usize, Option<String>)> {
    let pp = pp_arg.or(pp_env).unwrap_or(1);
    if let Some(raw) = peer_raw {
        let trimmed = raw.trim();
        anyhow::ensure!(!trimmed.is_empty(), "--peer requires a non-empty <host[:port]>");
        anyhow::ensure!(
            pp == 1,
            "--peer does not support pipeline parallelism (--pp {pp}); only --pp 1 --tp 2 is supported"
        );
        if let Some(tp) = tp_arg.or(tp_env) {
            anyhow::ensure!(
                tp == 2,
                "--peer requires --tp 2 (got --tp {tp})"
            );
        }
        return Ok((2, 1, Some(trimmed.to_string())));
    }
    let tp = tp_arg.or(tp_env).unwrap_or(1);
    Ok((tp, pp, None))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelpTopic {
    Overview,
    Catalog,
    Probe,
    Serve,
    Worker,
    Info,
    Bench,
    Transcribe,
    Diarize,
    EmbedVoice,
    IdentifyVoice,
    Speak,
    Sidecar,
    Quickstart,
    Proxy,
}

fn topic_from_cmd(cmd: &str) -> Option<HelpTopic> {
    match cmd {
        "catalog" => Some(HelpTopic::Catalog),
        "probe" => Some(HelpTopic::Probe),
        "serve" => Some(HelpTopic::Serve),
        "worker" => Some(HelpTopic::Worker),
        "info" => Some(HelpTopic::Info),
        "bench" => Some(HelpTopic::Bench),
        "transcribe" => Some(HelpTopic::Transcribe),
        "diarize" => Some(HelpTopic::Diarize),
        "embed-voice" => Some(HelpTopic::EmbedVoice),
        "identify-voice" => Some(HelpTopic::IdentifyVoice),
        "speak" => Some(HelpTopic::Speak),
        "sidecar" => Some(HelpTopic::Sidecar),
        "quickstart" => Some(HelpTopic::Quickstart),
        "proxy" => Some(HelpTopic::Proxy),
        _ => None,
    }
}

/// Detect `--help`, `-h`, or `help [command]` anywhere in `args` (excluding `argv[0]`).
pub fn detect_help_topic(args: &[String]) -> Option<HelpTopic> {
    let has_help_flag = args.iter().any(|a| a == "--help" || a == "-h");
    let pos = parse_positional(args, BOOL_FLAGS);
    if pos.first().copied() == Some("help") {
        return Some(pos.get(1).and_then(|c| topic_from_cmd(c)).unwrap_or(HelpTopic::Overview));
    }
    if has_help_flag {
        return Some(pos.first().and_then(|c| topic_from_cmd(c)).unwrap_or(HelpTopic::Overview));
    }
    None
}

pub fn render_help(topic: HelpTopic) -> String {
    let ver = version_string();
    match topic {
        HelpTopic::Overview => format!(
            "{ver} — High-throughput local LLM/VLM inference & calibrated decision server
Backends: Apple Silicon Metal 4 (macOS), Vulkan XMX/WMMA (Linux), NVIDIA CUDA sm_120a/sm_86/sm_121a (Linux)
Architectures: nemochonk (Mistral 5 Nano), hunyuan-dense (Hy-MT3-1.8B, Metal, Vulkan & CUDA), muse-glimmer (Muse Glimmer 1.5, CUDA, Metal & Vulkan), qwen35, qwen35moe (Qwen 3.5/3.6/3.8), qwen4/qwen4exp, nemotron_h/nemotron_h_moe (Nemotron 3/3.5), mistral3 (Nemotron-3.5-Decision), pplx-decider-v4 (Perplexity Decider v1.3 / Flash v1.3, Metal & Vulkan), inkling2_loop, flint, dory2 (Dory 2.0 4B, Metal & CUDA), mmproj ViT

USAGE:
  lunatic-local <COMMAND> [OPTIONS]

COMMANDS:
  probe [OPTIONS]                 Detect this machine's hardware & list runnable models/quantizations (LLM, ASR & TTS)
  catalog [OPTIONS]               List all supported hardware targets, models (LLM, ASR & TTS) & quantizations
  serve <model.gguf | ckpt_dir>   Start the local HTTP server (OpenAI, Anthropic, SystemOne, ASR & TTS APIs)
  worker --listen <addr>          Run Rank-1 CUDA cluster worker for two-node RoCEv2 RDMA TP=2 (`--peer`)
  info <model.gguf | ckpt_dir>    Inspect model architecture & estimate GPU memory budget before loading
  sidecar build <model.gguf>      Prebuild the lossless aligned .qsc zero-copy weight cache
  bench <model.gguf>              Run raw GPU matvec bandwidth sweep across model weight formats
  transcribe <model_dir> <wav>    Speech to text with Cohere or Whisper (including x86_64 CPU) or Nemotron
                                  --diarizer <diar_dir> labels speakers (Cohere and Nemotron ASR, Metal / AMD RDNA / Intel Arc Vulkan / CUDA)
  diarize <diar_dir> <audio>      Who spoke when (RTTM or JSON) with Nemotron-3-Diarization (Metal / AMD RDNA / Intel Arc Vulkan / CUDA)
  embed-voice <spk_dir> <audio>   Speaker embedding vector (SpeechBrain ECAPA-TDNN, Metal / Vulkan / CUDA / CPU)
  identify-voice <spk_dir> <audio> --candidates <file.json>
                                  Stateless open-set voiceprint identification (Metal / Vulkan / CUDA / CPU)
  speak <model_dir> <text>        Text to speech with Qwen3-TTS-12Hz (Apple Silicon Metal / AMD RDNA & Intel Arc Vulkan / NVIDIA CUDA + CPU oracle)
  quickstart                      Print the general agent guide (probe, info, serve, discovery & proxy YAML)
  proxy <config.yaml>             Serve several configured model IDs at one address (--example-config, --check)
  help [command]                  Show general help or detailed help for a specific command

GLOBAL OPTIONS:
  -h, --help                      Print help information (use `lunatic-local <COMMAND> --help` for details)
  -V, --version                   Print version (`{ver}`)

KEY `serve` OPTIONS:
  --host <IP>                     Bind IP address [default: 127.0.0.1]
  --port <PORT>                   Listen TCP port [default: 8080]
  --ctx <TOKENS>                  Context length per slot [default: 2048 for GGUF (decision-only: fit-checked up to model max), 32768 for HF dir]
  --slots <N>                     KV slots [default: 1]; on Linux Vulkan Qwen4/Qwen3.x, N > 1 decodes N concurrent
                                  greedy sequences (up to 8 rows) (M=B batched rows; sampled/multimodal requests use c=1);
                                  on Metal Qwen4, retains N prompt history banks + branch/turn anchors (and on Apple M5+,
                                  2 to 4 also decode that many Qwen4 text requests together)
  --slot-ctx <TOKENS>             Per-extra-slot context cap override for Muse Glimmer Metal `--slots 2..=4`
                                  (env LUNATIC_GLIMMER_SLOT_CTX; default: auto-sized up to `--ctx` from Metal working set)
  --draft <PATH>                  Draft GGUF (including Wave32 Qwen3.x DFlash and Muse Glimmer DFlash-2),
                                  or native Inkling Inco DFlash2 directory (CUDA, TP=1, one slot)
  --no-draft                      Disable automatic speculative decoding / MTP
  --n-draft <N>                   Override speculative draft depth per verification step
  --spec-margin <FLOAT>           Near-lossless top-1 logit margin overdrive (e.g. 0.7 on Inkling CUDA)
  --spec-reject <on|off>          Exact multi-child tree rejection sampling for T > 0 [default: on]
                                  (`off` uses single-draw verification; LUNATIC_SPEC_REJECT=0|1)
  --reasoning-effort <LEVEL>      Default reasoning effort: none | minimal | low | medium | high | xhigh | max
  --default-temperature <T>       Temperature for requests that omit `temperature` [default: 1.0,
                                  matching OpenAI / Anthropic]; `0` restores greedy decoding
  --served-model-name <NAME>      Override advertised model ID in /v1/models and API responses
  --mmproj <MMPROJ.gguf>          Explicit multimodal ViT projector GGUF (auto-discovered if sibling exists)
  --no-mmproj                     Disable automatic sibling mmproj vision loading
  --kv-bf16 | --kv-fp8            Use BF16 or FP8 KV cache compression (CUDA / supported engines)
  --kv-q8                         Use Q8_0 KV compression (Muse Glimmer Metal & general CUDA TP=1)
  --host-kv | --no-host-kv        Force or disable CUDA UVA pinned host-RAM KV spill for Qwen4 (default: auto)
  --bf16                          Prefer BF16 where supported (not Qwen4 HF routed experts)
  --nvfp4-moe                     CUDA Qwen4 HF: down-quantize FP8 experts to NVFP4 instead of MXFP8
  --chunk <TOKENS>                Prefill chunk size override
  --tp <1|2|4>                    CUDA GPU count (model-dependent; Glimmer Q4_K supports TP=1|2|4) [default: 1]
  --peer <HOST[:PORT]>            Two-node CUDA RDMA TP=2 peer (`host` auto-launches worker via SSH; `host:port` connects directly; env LUNATIC_PEER)
  --pp <1..8>                     Pipeline-parallel stage count for Qwen4 / Qwen3.8-Flash-Next (e.g. --pp 4 --tp 2 on 8x GPU) [default: 1]
  --devices <d0[,d1,...]>         CUDA device ordinals (e.g. `0,1,2,3` for TP=4)
  --ple <PATH>                    Explicit Qwen4 PLE / n-gram table path (e.g. `ngram/*.gguf_file` or `engram/*.gguf_file`)
  --ple-gpu | --ple-cpu           Place Qwen4 Per-Layer Embeddings in GPU VRAM (CUDA only) or host pread
  --sidecar <auto|memory|file>    macOS Metal: where the re-laid-out weights live [default: auto = reuse a
                                  valid .qsc, else write .qsc when disk allows, else memory if the model fits]
  --moe-stream <auto|on|off>      Stream routed MoE experts from NVMe (.moe.qsc) when model exceeds RAM [default: auto]
  --moe-cache-mb <MiB>            Override wired GPU slot-pool budget for streamed MoE experts
  --moe-cache-bias <FLOAT>        Optional tail-rank (ranks 5..8) residency tie-breaker (e.g. 0.35; 0 = lossless) [default: 0]
  --moe-profile <PATH>            Explicit persistent MoE routing stats profile path [default: <model>.moe.prof]
  --no-moe-profile                Disable reading and writing persistent <model>.moe.prof routing telemetry
  --kv-snapshot <PATH>           Qwen4 (Metal/Vulkan/CUDA): save the active conversation's KV cache + anchors to PATH at shutdown and reload it at startup
                                  (off disables; or set LUNATIC_KV_SNAPSHOT_DIR for <dir>/<model name>.kv; proxy: kv_cache_dir + kv_cache)

HTTP ENDPOINTS (`lunatic-local serve`):
  GET  /v1/models                 Active model ID, supported surfaces (`chat`, `decisions`, `systemone`), vision status
  POST /v1/chat/completions       OpenAI Chat Completions (JSON & SSE `stream: true`, `reasoning_effort`, images)
  POST /v1/messages               Anthropic Messages API (JSON & SSE streaming, `system`, base64 images)
  POST /v1/systemone              TypeSafe Jev / SystemOne calibrated multi-question decisions (`noul`, `choice`, `score`, `box`)
  POST /v1/decisions              OpenAI Decisions API (`predicate`, `choice`, `score`) with shared-prefix caching

EXAMPLES:
  # Detect this machine's GPU/RAM and see which LLMs & ASR models can run here
  lunatic-local probe
  lunatic-local probe --ctx 16384 --json

  # Browse all supported hardware targets, models, and quantizations
  lunatic-local catalog
  lunatic-local catalog --hardware apple-silicon --type llm
  lunatic-local catalog --hardware intel-arc --type asr
  lunatic-local probe --type asr --json

  # Check memory footprint for 8K context before serving
  lunatic-local info Qwen3.5-4B-IQ4_XS.gguf --ctx 8192

  # Serve a GGUF locally on port 8080 (Linux, or a Mac with too little RAM, writes <model>.qsc on first run)
  lunatic-local serve Qwen3.5-4B-IQ4_XS.gguf --port 8080 --ctx 8192

  # Serve with reasoning disabled by default for low-latency direct replies
  lunatic-local serve Qwen3.5-4B-IQ4_XS.gguf --port 8080 --ctx 8192 --reasoning-effort none

  # Serve NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) on NVIDIA RTX PRO 6000 (96 GB, up to 1M ctx)
  lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview --port 8080 --ctx 131072

  # Serve Inkling-2-Mini on NVIDIA CUDA (1x RTX 5090/3090 or 2x RTX 3090 PCIe TP=2)
  lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 32768
  lunatic-local serve /path/to/Inkling-2-Mini --draft /path/to/Inkling-2-Mini-DFlash2 --slots 1
  lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --devices 0,1 --port 8080 --ctx 32768

See `AGENTS.md` (included in release archives) for complete HTTP JSON schemas and automation patterns.
"
        ),
        HelpTopic::Catalog => format!(
            "{ver} — `catalog` command

USAGE:
  lunatic-local catalog [OPTIONS]

DESCRIPTION:
  Lists all supported hardware targets (macOS & Linux), all supported models grouped by type
  (LLM, ASR and TTS), and the relevant/recommended quantizations for each (hardware, model) pair.

OPTIONS:
  --hardware <ID>                 Filter by hardware target ID or name substring
                                  (e.g. apple-silicon, nvidia-blackwell, nvidia-dgx-spark,
                                   nvidia-n1x, nvidia-ampere, amd-rdna-apu, amd-rdna-dgpu, intel-arc)
  --type <llm|asr>                Filter by model type
  --model <NAME>                  Filter by model ID or name substring
  --all-quants                    Include the 23-format .qsc summary for LLMs only
  --json                          Emit machine-readable JSON
"
        ),
        HelpTopic::Probe => format!(
            "{ver} — `probe` command

USAGE:
  lunatic-local probe [OPTIONS]

DESCRIPTION:
  Detects the current machine's OS, CPU, system RAM, GPUs (Apple Silicon Metal, NVIDIA CUDA
  multi-GPU / DGX Spark GB10 & N1X UMA, AMD RDNA Vulkan RADV, Intel Arc Vulkan ANV), and effective GPU
  memory budget, then estimates which catalog presets fit. This is not an installed-model scan.
  Vulkan ASR also requires compatible subgroup sizes and FP16 cooperative matrix tiles.

OPTIONS:
  --ctx <TOKENS>                  Context length for LLM fit estimate [default: 8192]
  --slots <N>                     Concurrent KV slots for fit estimate [default: 1]
  --type <llm|asr>                Filter output by model type
  --peer <HOST[:PORT]>            Include a two-node cluster peer (env LUNATIC_PEER)
  --all                           Also display models/quantizations that exceed memory (with shortfall)
  --json                          Emit machine-readable JSON (ideal for agents & automation)
"
        ),
        HelpTopic::Serve => format!(
            "{ver} — `serve` command

USAGE:
  lunatic-local serve <model.gguf | ckpt_dir> [OPTIONS]

DESCRIPTION:
  Loads a GGUF checkpoint or a HuggingFace safetensors directory (CUDA) and starts an HTTP/1.1 server
  exposing OpenAI, Anthropic, and SystemOne decision endpoints.
  GGUF weights are re-laid out losslessly for the GPU. Linux keeps the result in `<model>.qsc`; macOS
  does it in memory when the model fits (see --sidecar).
  For a speech checkpoint directory, serves /v1/audio/transcriptions instead. Whisper Large v3
  (not Turbo) also supports /v1/audio/translations to English. Check GET /v1/models for surfaces.
  ASR options: --quant <format> (default q4_1), --mode verbatim|clean (default verbatim), --max-tokens <N>,
  --device <N|cpu> (CPU Cohere Nano / Whisper work on x86_64 without a GPU),
  --vad / --no-vad / --vad-model <path> / --vad-threshold <F> / --vad-min-speech-ms <MS> /
  --vad-min-silence-ms <MS> / --vad-pad-ms <MS> (Silero VAD v5/v6 CPU pre-filter; auto-enabled
  for Whisper when weights are present, opt-in for Cohere; HTTP accepts vad_filter, vad_threshold,
  vad_min_speech_ms, vad_min_silence_ms, vad_pad_ms),
  --no-whisper-filter / --no-speech-threshold <F> / --logprob-threshold <F> /
  --compression-ratio-threshold <F> (Whisper built-in silence/loop gate; overridable per HTTP/JSONL request).
  --diarizer <diar_dir> (Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan or NVIDIA CUDA; Cohere or Nemotron ASR) also loads
  Nemotron-3-Diarization: response_format=diarized_json, or verbose_json with diarize=true, labels words
  and turns with speakers.
  --speaker-model <spk_dir> (needs --diarizer) attaches an `ecapa_tdnn_speaker` checkpoint:
  requests with identify_speakers=true + candidates, or return_speaker_embeddings=true, add
  speaker_identities / speaker_embeddings; GET /v1/models reports capabilities.voice_id.
  For an `ecapa_tdnn_speaker` checkpoint directory, serves the standalone Voice ID API instead
  (POST /v1/audio/embeddings, POST /v1/audio/voiceprints/identify); see `lunatic-local help embed-voice`.

OPTIONS:
  --host <IP>                     Bind address [default: 127.0.0.1] (use 0.0.0.0 for LAN access)
  --port <PORT>                   TCP port [default: 8080]
  --ctx <TOKENS>                  Context window per slot [default: 2048 for GGUF (decision-only: fit-checked up to model max), 32768 for HF dir]
  --slots <N>                     KV slots [default: 1]; on Linux Vulkan Qwen4/Qwen3.x, N > 1 decodes N concurrent
                                  greedy sequences (up to 8 rows) (M=B batched rows; sampled/multimodal requests use c=1);
                                  on Metal Qwen4, retains N prompt history banks + branch/turn anchors (and on Apple M5+,
                                  2 to 4 also decode that many Qwen4 text requests together)
  --slot-ctx <TOKENS>             Per-extra-slot context cap override for Muse Glimmer Metal `--slots 2..=4`
                                  (env LUNATIC_GLIMMER_SLOT_CTX; default: auto-sized up to `--ctx` from Metal working set)
  --reasoning-effort <LEVEL>      Default reasoning effort (`none`, `low`, `medium`, `high`, `xhigh`, `max`)
  --default-temperature <T>       Temperature when a request omits `temperature` (default `1.0`, as in
                                  the OpenAI / Anthropic APIs); `0` keeps greedy decoding
  --served-model-name <NAME>      Override advertised model ID in `/v1/models` and API responses
  --mmproj <PATH>                 Path to multimodal `mmproj-*.gguf` vision encoder (auto-detected if sibling)
  --no-mmproj                     Disable multimodal vision encoder even if sibling `mmproj` is present
  --draft <PATH>                  Draft GGUF (including Wave32 Qwen3.x DFlash and Muse Glimmer DFlash-2),
                                  or native Inkling Inco DFlash2 directory (CUDA, TP=1, one slot)
  --no-draft                      Disable speculative decoding / built-in MTP
  Muse Glimmer 1.5                One text slot, up to 1M context tokens. CUDA Blackwell TP=1: NVFP4 and all
                                  23 .qsc quants, auto-discovered block-16 DFlash-2. Native Metal (IQ2–4,
                                  K-quants, Q4/5/8, F16/BF16/F32) and Vulkan. Greedy or sampled DFlash-2
                                  where supported; --n-draft 1..15 fixes the proposal limit.
                                  CUDA RTX 3090 (sm_86) Q4_K TP=1|2|4: FP16 KV, greedy-only DFlash-2.
                                  TP=2|4 requires Q4_K. Other CUDA formats use the general TP=1 engine.
  --n-draft <N>                   Draft tokens proposed per verification step
  --spec-margin <F>               Logit margin threshold for near-lossless speculative acceptance
  --spec-reject <on|off>          Exact multi-child tree rejection sampling for T > 0 [default: on]
                                  (`off` restores single-draw verification; LUNATIC_SPEC_REJECT=0|1)
  --chunk <TOKENS>                Prefill chunk size override
  --sidecar <auto|memory|file>    macOS Metal only: where the re-laid-out weights live [default: auto]
                                  auto: reuse a valid `<model>.qsc`; otherwise write `<model>.qsc`
                                    when the directory is writable and free disk covers image +
                                    max(image, 1 GiB), else build in memory when weights, KV and
                                    any drafter fit with 8 GiB RAM spare (a failed file build on
                                    a roomy Mac also falls back to memory)
                                  memory: always build in memory, ignoring any `.qsc`
                                  file: reuse `<model>.qsc`, building it when missing or stale
                                  Also applies to drafters. MoE streaming always uses its .moe.qsc file.
                                  LUNATIC_SIDECAR sets the same choice; the flag wins.
  --bf16                          Prefer BF16 (Qwen4 HF: dense, lm_head and MTP only)
  --nvfp4-moe                     CUDA Qwen4 HF: opt into lossy 4-bit RTN for FP8 experts (default MXFP8).
                                  BF16/F32 experts still use NVFP4 RTN with a warning.
  --kv-bf16 | --kv-fp8            KV cache precision override
  --kv-q8                         Q8_0 KV compression (Muse Glimmer Metal & general CUDA TP=1)
  --host-kv | --no-host-kv        Force or disable CUDA UVA pinned host-RAM KV spill for Qwen4 (default: auto)
  --tp <1|2|4>                    CUDA tensor parallelism degree (model-dependent) [default: 1]
  --peer <HOST[:PORT]>            Two-node CUDA RDMA TP=2 peer (`host` auto-launches over SSH; `host:port` connects directly; env LUNATIC_PEER; defaults --tp 2)
  --pp <1..8>                     CUDA pipeline-parallel stages (1..8, e.g. --pp 4 --tp 2 for 8x RTX 3090) [default: 1]
  --devices <d0[,d1,...]>         Explicit CUDA GPU indices (e.g. `0`, `0,1` or `0,1,2,3`)
  --ple <PATH>                    Explicit Qwen4 PLE / n-gram table file (`*.gguf` or `*.gguf_file`)
  --ple-gpu | --ple-cpu           Qwen4 PLE table placement override (`--ple-gpu` is CUDA only)

ENDPOINTS:
  GET  /v1/models
  POST /v1/chat/completions
  POST /v1/messages
  POST /v1/systemone   (also aliased at POST /systemone)
  POST /v1/decisions   (also aliased at POST /decisions)
"
        ),
        HelpTopic::Worker => format!(
            "{ver} — `worker` command

USAGE:
  lunatic-local worker --listen <ADDR:PORT> [--oneshot] [--device <N>]

DESCRIPTION:
  Runs the Rank-1 CUDA cluster worker process for two-node RoCEv2 RDMA TP=2.
  When the head node runs `lunatic-local serve <model> --peer <host>`, it launches this worker
  automatically over passwordless SSH (`--listen 0.0.0.0:0 --oneshot`). Start it manually with a
  fixed `--listen <ip:port>` to accept direct `--peer <ip:port>` connections.

OPTIONS:
  --listen <ADDR:PORT>            TCP bind address and port [default: 0.0.0.0:0]
  --oneshot                       Serve one session and exit (also exits if stdin closes)
  --device <N>                    CUDA GPU ordinal [default: 0 or LUNATIC_CUDA_DEVICE]
"
        ),
        HelpTopic::Info => format!(
            "{ver} — `info` command

USAGE:
  lunatic-local info <model.gguf | ckpt_dir> [--ctx <TOKENS>] [--slots <N>] [--tp <1|2|4>]

DESCRIPTION:
  Reads GGUF, Qwen 3.5/3.6/3.8 HF `NVFP4` (`modelopt` / `compressed-tensors`), or Mistral 5
  (`NemoChonk`) consolidated metadata without loading full weights onto the GPU, prints layer
  composition (full/sparse-attention vs linear/GDN/GDP blocks, hidden size, architecture), and
  estimates per-GPU memory footprint (weights + KV cache + recurrent state + fixed scratch)
  against detected GPU memory.

OPTIONS:
  --ctx <TOKENS>                  Context length to budget for [default: 8192]
  --slots <N>                     KV slots [default: 1]; on Linux Vulkan Qwen4/Qwen3.x, N > 1 budgets min(N, 8) concurrent
                                  decode slots (+1 scratch region); otherwise Metal/Vulkan Qwen4 retains
                                  N prompt history banks + branch/turn anchors
  --tp <1|2|4>                    Tensor-parallel shard count (model-dependent) [default: 1]
  --kv-q8                         Estimate Q8_0 KV for Muse Glimmer Metal or general CUDA TP=1
  --ple <PATH>                    Explicit Qwen4 PLE / n-gram table file for budget estimation
"
        ),
        HelpTopic::Speak => format!(
            "{ver} — `speak` command

USAGE:
  lunatic-local speak <model_dir> <text> [OPTIONS]
  lunatic-local speak <model_dir> --stdin-jsonl [OPTIONS]

DESCRIPTION:
  Synthesizes 24 kHz mono PCM16 WAV speech using Qwen3-TTS-12Hz (0.6B/1.7B Base X-vector
  voice cloning or CustomVoice preset speakers). Accelerated on Apple Silicon Metal (macOS),
  Linux Vulkan (AMD RDNA / Intel Arc) and NVIDIA CUDA, with a pure-Rust CPU FP32 reference oracle (`--cpu`).

OPTIONS:
  --out <FILE>                    Output WAV file path [default: out.wav]
  --voice <NAME>                  Preset speaker name (CustomVoice models only)
  --ref-audio <WAV>               Reference WAV clip for X-vector voice cloning (Base models only)
  --lang <LANG>                   Language (`auto`, `english`, `spanish`, `chinese`, ...) [default: auto]
  --instruct <TEXT>               Style/emotion instruction (1.7B CustomVoice only)
  --quant <q8_0|f16>              Execution precision [default: q8_0]
  --seed <N>                      Deterministic sampling seed [default: 42]
  --temp <F>                      Sampling temperature (0.0 = greedy) [default: 0.6]
  --top-k <N>                     Top-k cutoff (0 = full vocab) [default: 25]
  --top-p <F>                     Nucleus top-p cutoff [default: 0.9]
  --rep-penalty <F>               Signed repetition penalty (last 64 codec-0 frames) [default: 1.5]
  --max-tokens <N>                Max 12.5 Hz codec frames [default: 320]
  --chunk-frames <N>              Streaming vocoder chunk size (1..=16) [default: 4]
  --device <N|cpu>                GPU device ordinal or 'cpu' for CPU FP32 oracle
  --cpu                           Force CPU FP32 reference oracle
  --stdin-jsonl                   Warm-model JSON-lines worker mode

ENVIRONMENT:
  LUNATIC_TTS_CACHE=0             Disable .ttsc packed weight cache
  LUNATIC_TTS_CACHE_DIR=<DIR>     Store .ttsc cache files in a custom directory
  LUNATIC_TTS_DEADLINE_S=<N>      Override per-request HTTP/JSONL wall deadline in seconds (0 = none)
"
        ),
        HelpTopic::Sidecar => format!(
            "{ver} — `sidecar` command

USAGE:
  lunatic-local sidecar build <model.gguf> [--align <BYTES>]

DESCRIPTION:
  Builds (or verifies freshness of) the lossless `<model>.qsc` sidecar file next to `<model>.gguf`.
  The sidecar separates quantized codes and scale parameters into page-aligned contiguous streams
  for zero-copy unified-memory / Vulkan host-pointer import without altering a single weight bit.
  On Linux `lunatic-local serve` also runs this when `<model>.qsc` is missing or stale. On macOS `serve`
  reuses the file if it is valid but does not need it: see `--sidecar` in `lunatic-local serve --help`.

OPTIONS:
  --align <BYTES>                 Stream alignment in bytes [default: 16384 on macOS, 4096 on Linux]
"
        ),
        HelpTopic::Transcribe => format!(
            "{ver} — transcribe WAV audio using a local Hugging Face checkpoint

USAGE:
  lunatic-local transcribe <model_dir> <audio.wav> [OPTIONS]
  lunatic-local transcribe <model_dir> --stdin-jsonl [OPTIONS]

MODELS:
  Cohere Transcribe 2.0 Nano / Full, NVIDIA Nemotron 3.5 ASR Streaming 0.6B,
  and Whisper Large v3 / Turbo on NVIDIA CUDA, Intel Arc XMX, AMD RDNA WMMA
  or Apple Silicon Metal. Cohere Transcribe 2.0 (Nano / Full) and Whisper
  Large v3 / Turbo also run on x86_64 CPU (AVX2/FMA/AVX-512 + VNNI when
  available, scalar fallback).

OPTIONS:
  --device <N|cpu>    Select a CUDA device, or `cpu` for Cohere / Whisper on CPU
  --lang <code>       Language hint, e.g. en or de
  --task <task>       transcribe (default) or translate (Whisper Large v3 to English)
  --quant <format>    q4_1 (default), q4_0, q5_0, q8_0, f16, bf16
                      Cohere / Whisper also accept hybrid (F16 encoder, Q8_0 decoder)
  --mode <mode>       Cohere: verbatim (default) or clean
  --max-tokens <N>    Cohere / Whisper: maximum generated tokens per chunk (default 448)
  --vad               Enable Silero VAD v5/v6 speech filter before ASR (auto-discovered or --vad-model)
  --no-vad            Disable Silero VAD even if weights are discovered (Whisper default)
  --vad-model <path>  Path to ggml-silero-v5/v6*.bin or silero-vad*.safetensors
  --vad-threshold <F> Speech probability threshold [default: 0.5]
  --vad-min-speech-ms <MS>   Minimum speech span in ms [default: 100]
  --vad-min-silence-ms <MS>  Minimum silence split in ms [default: 500]
  --vad-pad-ms <MS>          Pre/post-roll speech padding in ms [default: 400]
  --no-whisper-filter        Disable Whisper built-in silence/loop suppression
  --no-speech-threshold <F>  Whisper silence cutoff paired with logprob (0..=1, 1 disables) [default: 0.6]
  --logprob-threshold <F>    Whisper mean token logprob cutoff (<= 0) [default: -1.0]
  --compression-ratio-threshold <F>  Whisper hallucination-loop ratio cutoff (> 0) [default: 2.4]
  --diarizer <dir>    Apple Silicon Metal / AMD RDNA / Intel Arc Vulkan / NVIDIA CUDA: label speakers with Nemotron-3-Diarization
                      (Cohere and Nemotron ASR only; Whisper word times are estimated)
  --min-speaker-s <S> With --diarizer: drop speaker slots with less than S seconds of total speech
                      in the clip [default: 5] (distinct from Voice ID's --min-speech-ms)
  --response-format <f>  With --diarizer: text (`Speaker A:` turns, default),
                      verbose_json or diarized_json
  --speaker-model <dir>  With --diarizer: attach a `ecapa_tdnn_speaker` checkpoint for Voice ID
  --identify-speakers    Identify diarised speakers against --candidates (needs --response-format
                         diarized_json or verbose_json)
  --return-speaker-embeddings  Add per-speaker embeddings to the response
  --candidates <file.json>     Candidate profiles JSON array (with --identify-speakers)
  --threshold <F>        accept_threshold override (with --identify-speakers)
  --margin <F>           ambiguity_margin override (with --identify-speakers)
  --min-speech-ms <MS>   min_speech_ms override (with --identify-speakers)
  Speaker embeddings and voiceprints for a `ecapa_tdnn_speaker` directory use `embed-voice`,
  `identify-voice` or `serve <spk_dir>` (Vulkan/CUDA when available, else CPU, independent of ASR).
"
        ),
        HelpTopic::Diarize => format!(
            "{ver} — `diarize` command

USAGE:
  lunatic-local diarize <diar_dir> <audio> [OPTIONS]

DESCRIPTION:
  Finds who spoke when with Nemotron-3-Diarization (up to 8 speakers, lettered A, B, ...) on
  Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan and NVIDIA CUDA (RTX 3090 / RTX PRO 6000 / RTX 5090 / RTX 5060 Ti / DGX Spark GB10). Decodes
  audio the same way `transcribe` does (WAV at any rate or channel count; MP3, M4A, OGG, Opus
  and WebM through ffmpeg). Prints timing to stderr and the speaker segments to stdout. For a
  transcript with speakers, use `lunatic-local transcribe <asr_dir> --diarizer <diar_dir> <audio>`.

OPTIONS:
  --device <N>                    Select a CUDA GPU ordinal (or set LUNATIC_CUDA_DEVICE)
  --format <rttm|json>            Output: RTTM `SPEAKER` lines, or JSON segments and timing [default: rttm]
  --threshold <F>                 Speaker probability threshold [default: 0.5]
  --min-speaker-s <S>             Drop speakers with less than S seconds of speech in total; a clip where
                                  nobody reaches S keeps its main speaker [default: 5]
  --probs-out <FILE>              Also write per-frame speaker probabilities as NPY (`<f4`, shape (n, 8))
  --speaker-model <spk_dir>       Attach an `ecapa_tdnn_speaker` checkpoint for Voice ID (needs --format json)
  --identify-speakers             Identify diarised speakers against --candidates (fails closed unless the
                                  checkpoint has an operating_point or --accept-threshold and --margin are set)
  --return-speaker-embeddings     Add per-speaker embeddings to the JSON output
  --candidates <file.json>        Candidate profiles JSON array (with --identify-speakers)
  --accept-threshold <F>          Voice ID accept_threshold override (--threshold stays the diariser's)
  --margin <F>                    Voice ID ambiguity_margin override
  --min-speech-ms <MS>            Voice ID min_speech_ms override
  --threshold applies to `diarize` only; `--min-speaker-s` also works on `transcribe --diarizer`
  and as the `min_speaker_s` field on diarised `/v1/audio/transcriptions` requests.
  Speaker embeddings and voiceprints (`ecapa_tdnn_speaker` directory) use `embed-voice` and
  `identify-voice` instead; `serve <spk_dir>` mounts the standalone Voice ID HTTP API.
"
        ),
        HelpTopic::EmbedVoice => format!(
            "{ver} — `embed-voice` command

USAGE:
  lunatic-local embed-voice <spk_dir> <audio> [OPTIONS]

DESCRIPTION:
  Prints the speaker embedding vector of one clip with the SpeechBrain ECAPA-TDNN engine
  (`config.json` `model_type: \"ecapa_tdnn_speaker\"`): the native CUDA engine on an NVIDIA GPU
  when one is available (RTX 3090: ~9 ms per clip, 700x faster than the CPU engine), else the
  native Metal engine on Apple Silicon (or Vulkan on Linux AMD RDNA / Intel Xe), else the CPU
  engine. VAD is
  measurement-only: the embedding is computed from the passed PCM with or without
  `--vad-model`. Text-only models and non-speaker directories are rejected.

OPTIONS:
  --device <N|cpu|auto> CUDA device ordinal (or 0 for the single Metal / Vulkan device), \"cpu\" for the
                        CPU engine, or \"auto\" (default: CUDA, then Metal / Vulkan, when available;
                        LUNATIC_CUDA_DEVICE sets the default CUDA ordinal)
  --vad-model <path>   Silero VAD model (ggml-silero-v5/v6*.bin or silero-vad*.safetensors) for speech_ms
  --json               Print one JSON object: object, model_key, dimension, embedding, duration_ms, speech_ms
"
        ),
        HelpTopic::IdentifyVoice => format!(
            "{ver} — `identify-voice` command

USAGE:
  lunatic-local identify-voice <spk_dir> <audio> --candidates <file.json> [OPTIONS]

DESCRIPTION:
  Stateless open-set speaker identification of one clip against an inline JSON array of
  candidate profiles (`id`, optional `name`, `model_key`, `embeddings`). Prints one of
  matched, unknown, ambiguous, insufficient_audio or unavailable. Fails closed unless
  `config.json` has an `operating_point` or both `--threshold` and `--margin` are passed.

OPTIONS:
  --candidates <file.json>   Candidate profiles JSON array (same schema as the HTTP API)
  --threshold <F>            accept_threshold override, in [-1, 1]
  --margin <F>               ambiguity_margin override, in [0, 2]
  --min-speech-ms <MS>       min_speech_ms override
  --device <N|cpu|auto>      Speaker engine device (CUDA ordinal, Vulkan 0, \"cpu\" or \"auto\", default auto)
  --vad-model <path>         Silero VAD model for speech_ms
  --json                     Print one JSON object: status, voiceprint_id, name, speech_ms
"
        ),
        HelpTopic::Quickstart => format!(
            "{ver} — Agent quickstart

GENERAL WORKFLOW:
  lunatic-local probe [--json]                Detect this machine's hardware and runnable models
  lunatic-local catalog                       List supported models and quantizations
  lunatic-local info <model> --ctx N          Check the memory budget before loading
  lunatic-local serve <model> --port 8080 --ctx 8192
                                              Serve one model; poll GET /v1/models (or /props) until HTTP 200
  GET /v1/models reports the model ID, context window, surfaces and capabilities.

PROXY MODE (one address, several configured model IDs):
  (set -o noclobber; lunatic-local proxy --example-config > models.yaml)   # new file only, refuses overwrite; edit it first
  lunatic-local proxy models.yaml --check             # validate paths, metadata, flags and diarizer eligibility
  lunatic-local proxy models.yaml                     # serve the configured models
  YAML fields: models, groups, startup (lazy|eager), exclusive_pool, diarizer, default_model,
  host (default 127.0.0.1), port (default 8080) and wait_timeout_s (default 300).
  Request a model by its configured ID; GET /v1/models never starts a model.
  Children inherit the proxy environment (no YAML env field); set variables such as
  LUNATIC_CUDA_DEVICE in the parent shell before both --check and startup.
"
        ),
        HelpTopic::Proxy => format!(
            "{ver} — `proxy` command

USAGE:
  lunatic-local proxy <config.yaml> --check
  lunatic-local proxy --example-config
  lunatic-local proxy <config.yaml>

DESCRIPTION:
  Serve several configured model IDs at one address. `--example-config` prints one annotated YAML
  document to stdout and needs no config file, hardware probe or installed models. `--check`
  validates the same YAML, paths and flags as startup and reports resolved groups, diarizer
  attachments/copies and warnings without loading weights, building sidecars or binding ports.
  YAML fields: models, groups, startup (lazy|eager), exclusive_pool, diarizer, default_model,
  host (default 127.0.0.1), port (default 8080) and wait_timeout_s (default 300).
  Request a model by its configured ID; GET /v1/models reports residency and never starts a
  model. Children inherit the proxy environment (no YAML env field); set variables such as
  LUNATIC_CUDA_DEVICE in the parent shell before both --check and startup.
"
        ),
        HelpTopic::Bench => format!(
            "{ver} — `bench` command

USAGE:
  lunatic-local bench <model.gguf> [--iters <N>] [--chunk-gib <GIB>] [--align <BYTES>]

DESCRIPTION:
  Runs a raw GPU matrix-vector (`M=1` decode) memory-bandwidth sweep over all supported quantized
  weight tensors in `<model.gguf>`, reporting composed throughput (GB/s and implied tok/s) plus
  per-quantization-format bandwidth.
  For full end-to-end prefill (`--pp`), decode, `--lookup`, and `--dflash` + Weaver speculative
  benchmarks on macOS/Vulkan, use the companion `perf_graph` binary (`./perf_graph --help`).

OPTIONS:
  --iters <N>                     Timed iterations per chunk [default: 3]
  --chunk-gib <GIB>               Max weight working set uploaded per sweep chunk [default: 8]
  --align <BYTES>                 Sidecar alignment if building `.qsc` [default: 16384 macOS / 4096 Linux]
"
        ),
    }
}

/// Extract positional arguments while honoring boolean flags (which do not consume the next arg).
pub fn parse_positional<'a>(args: &'a [String], bool_flags: &[&str]) -> Vec<&'a str> {
    let mut positional = Vec::new();
    let mut skip_next = false;
    for a in args {
        if skip_next {
            skip_next = false;
            continue;
        }
        if a == "-h" || a == "-V" {
            continue;
        }
        if a.starts_with("--") {
            if !bool_flags.contains(&a.as_str()) {
                skip_next = true;
            }
            continue;
        }
        positional.push(a.as_str());
    }
    positional
}

#[cfg(test)]
mod tests {
    #[test]
    fn parse_positional_handles_no_draft_and_bf16_bool_flags() {
        let args: Vec<String> = [
            "serve",
            "--no-draft",
            "--bf16",
            "--nvfp4-moe",
            "--kv-bf16",
            "--kv-fp8",
            "/models/Inkling-2-Mini",
            "--host",
            "0.0.0.0",
            "--reasoning-effort",
            "high",
            "--port",
            "8080",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "/models/Inkling-2-Mini"]);
    }

    #[test]
    fn parse_positional_handles_host_kv_bool_flags_before_model() {
        for flag in ["--host-kv", "--no-host-kv"] {
            let args: Vec<String> = ["serve", flag, "/models/Qwen4-35B-A3B-NVFP4", "--port", "8080"]
                .into_iter()
                .map(String::from)
                .collect();
            let pos = super::parse_positional(&args, super::BOOL_FLAGS);
            assert_eq!(pos, vec!["serve", "/models/Qwen4-35B-A3B-NVFP4"], "flag={flag}");
        }
    }

    #[test]
    fn parse_positional_handles_no_mmproj_before_model() {
        let args: Vec<String> = ["serve", "--no-mmproj", "/models/Qwen3.6-35B-A3B.gguf", "--port", "8080"]
            .into_iter()
            .map(String::from)
            .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "/models/Qwen3.6-35B-A3B.gguf"]);
    }

    #[test]
    fn parse_positional_handles_ple_flag_before_and_after_model() {
        let args: Vec<String> = [
            "serve",
            "--ple",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file",
            "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "--reasoning-effort",
            "xhigh",
            "--tp",
            "2",
            "--pp",
            "4",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"]);
    }

    #[test]
    fn parse_positional_handles_moe_streaming_and_profile_flags() {
        let args: Vec<String> = [
            "serve",
            "--sidecar",
            "memory",
            "--moe-stream",
            "on",
            "--moe-cache-mb",
            "4096",
            "--moe-cache-bias",
            "0.35",
            "--no-moe-profile",
            "Qwen4-35B-A3B-Q4_K_M.gguf",
            "--moe-profile",
            "/tmp/qwen4.moe.prof",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let pos = super::parse_positional(&args, super::BOOL_FLAGS);
        assert_eq!(pos, vec!["serve", "Qwen4-35B-A3B-Q4_K_M.gguf"]);
    }

    #[test]
    fn version_string_matches_pkg_version() {
        assert_eq!(super::version_string(), format!("lunatic-local {}", env!("CARGO_PKG_VERSION")));
    }

    #[test]
    fn help_detection_covers_top_level_and_subcommands() {
        use super::{detect_help_topic, render_help, HelpTopic};
        let v = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };

        assert_eq!(detect_help_topic(&v(&["--help"])), Some(HelpTopic::Overview));
        assert_eq!(detect_help_topic(&v(&["-h"])), Some(HelpTopic::Overview));
        assert_eq!(detect_help_topic(&v(&["help"])), Some(HelpTopic::Overview));
        assert_eq!(detect_help_topic(&v(&["serve", "--help"])), Some(HelpTopic::Serve));
        assert_eq!(detect_help_topic(&v(&["serve", "-h"])), Some(HelpTopic::Serve));
        assert_eq!(detect_help_topic(&v(&["--help", "serve"])), Some(HelpTopic::Serve));
        assert_eq!(detect_help_topic(&v(&["help", "serve"])), Some(HelpTopic::Serve));
        assert_eq!(detect_help_topic(&v(&["info", "--help"])), Some(HelpTopic::Info));
        assert_eq!(detect_help_topic(&v(&["bench", "--help"])), Some(HelpTopic::Bench));
        assert_eq!(detect_help_topic(&v(&["transcribe", "--help"])), Some(HelpTopic::Transcribe));
        assert_eq!(detect_help_topic(&v(&["sidecar", "build", "--help"])), Some(HelpTopic::Sidecar));
        assert_eq!(detect_help_topic(&v(&["serve", "m.gguf", "--port", "8080"])), None);

        let overview = render_help(HelpTopic::Overview);
        assert!(overview.contains("/v1/systemone"));
        assert!(overview.contains("/v1/decisions"));
        assert!(overview.contains("/v1/chat/completions"));
        assert!(overview.contains("--spec-reject <on|off>"));
        assert!(render_help(HelpTopic::Serve).contains("--reasoning-effort"));
        assert!(render_help(HelpTopic::Serve).contains("--default-temperature <T>"));
        assert!(render_help(HelpTopic::Serve).contains("--sidecar <auto|memory|file>"));
        assert!(render_help(HelpTopic::Serve).contains("--spec-reject <on|off>"));
        assert!(render_help(HelpTopic::Transcribe).contains("--device <N|cpu>"));
        assert_eq!(
            super::parse_positional(&v(&["serve", "--spec-reject", "off", "m.gguf", "--port", "8080"]), super::BOOL_FLAGS),
            vec!["serve", "m.gguf"]
        );
    }

    #[test]
    fn diarisation_is_in_help() {
        use super::{detect_help_topic, render_help, HelpTopic};
        let v = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert_eq!(detect_help_topic(&v(&["diarize", "--help"])), Some(HelpTopic::Diarize));
        assert_eq!(detect_help_topic(&v(&["help", "diarize"])), Some(HelpTopic::Diarize));
        let d = render_help(HelpTopic::Diarize);
        for opt in [
            "--format <rttm|json>", "--threshold <F>", "--min-speaker-s <S>", "--probs-out <FILE>",
            "--device <N>", "--speaker-model <spk_dir>", "--accept-threshold <F>", "--identify-speakers",
        ] {
            assert!(d.contains(opt), "diarize help lacks {opt}");
        }
        let overview = render_help(HelpTopic::Overview);
        assert!(overview.contains("  diarize <diar_dir> <audio>"), "overview command list lacks diarize");
        assert!(overview.contains("--diarizer"), "overview lacks --diarizer");
        let t = render_help(HelpTopic::Transcribe);
        assert!(t.contains("--diarizer <dir>") && t.contains("--response-format"));
        for opt in ["--speaker-model <dir>", "--identify-speakers", "--return-speaker-embeddings"] {
            assert!(t.contains(opt), "transcribe help lacks {opt}");
        }
        assert!(render_help(HelpTopic::Serve).contains("--diarizer <diar_dir>"));
        assert!(render_help(HelpTopic::Serve).contains("--speaker-model <spk_dir>"));
    }

    #[test]
    fn voice_id_commands_are_in_help() {
        use super::{detect_help_topic, render_help, HelpTopic};
        let v = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert_eq!(detect_help_topic(&v(&["embed-voice", "--help"])), Some(HelpTopic::EmbedVoice));
        assert_eq!(detect_help_topic(&v(&["identify-voice", "--help"])), Some(HelpTopic::IdentifyVoice));
        assert_eq!(detect_help_topic(&v(&["help", "identify-voice"])), Some(HelpTopic::IdentifyVoice));
        let embed = render_help(HelpTopic::EmbedVoice);
        for opt in ["embed-voice <spk_dir> <audio>", "--vad-model <path>", "--json"] {
            assert!(embed.contains(opt), "embed-voice help lacks {opt}");
        }
        let identify = render_help(HelpTopic::IdentifyVoice);
        for opt in ["--candidates <file.json>", "--threshold <F>", "--margin <F>", "--min-speech-ms <MS>", "--json"] {
            assert!(identify.contains(opt), "identify-voice help lacks {opt}");
        }
        let overview = render_help(HelpTopic::Overview);
        assert!(overview.contains("  embed-voice <spk_dir> <audio>"));
        assert!(overview.contains("  identify-voice <spk_dir> <audio>"));
        assert!(render_help(HelpTopic::Serve).contains("/v1/audio/voiceprints/identify"));
    }

    #[test]
    fn quickstart_is_guidance() {
        use super::{detect_help_topic, render_help, HelpTopic};
        let v = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };
        assert_eq!(detect_help_topic(&v(&["quickstart", "--help"])), Some(HelpTopic::Quickstart));
        assert_eq!(detect_help_topic(&v(&["proxy", "--help"])), Some(HelpTopic::Proxy));
        assert_eq!(detect_help_topic(&v(&["help", "proxy"])), Some(HelpTopic::Proxy));
        let guide = render_help(HelpTopic::Quickstart);
        assert!(guide.contains("probe") && guide.contains("serve") && guide.contains("proxy --example-config"));
        assert!(guide.contains("/v1/models"));
        for field in ["models", "groups", "startup", "exclusive_pool", "diarizer"] {
            assert!(guide.contains(field), "quickstart lacks {field}");
        }
        assert!(render_help(HelpTopic::Proxy).contains("--check"));
        assert!(render_help(HelpTopic::Overview).contains("proxy <config.yaml>"));
    }

    #[test]
    fn worker_and_peer_cli_parsing_and_validation() {
        use super::{detect_help_topic, parse_positional, render_help, resolve_serve_peer_tp_pp, HelpTopic, BOOL_FLAGS};
        let v = |s: &[&str]| -> Vec<String> { s.iter().map(|x| x.to_string()).collect() };

        assert_eq!(detect_help_topic(&v(&["worker", "--help"])), Some(HelpTopic::Worker));
        assert_eq!(detect_help_topic(&v(&["help", "worker"])), Some(HelpTopic::Worker));
        assert!(render_help(HelpTopic::Worker).contains("--listen <ADDR:PORT>"));
        assert!(render_help(HelpTopic::Worker).contains("--oneshot"));
        assert!(render_help(HelpTopic::Serve).contains("--peer <HOST[:PORT]>"));
        assert!(render_help(HelpTopic::Probe).contains("--peer <HOST[:PORT]>"));

        assert_eq!(
            parse_positional(&v(&["worker", "--listen", "0.0.0.0:0", "--oneshot", "--device", "0"]), BOOL_FLAGS),
            vec!["worker"]
        );
        assert_eq!(
            parse_positional(&v(&["serve", "--peer", "sparky2", "model.gguf", "--ctx", "8192"]), BOOL_FLAGS),
            vec!["serve", "model.gguf"]
        );

        // --peer defaults tp=2, pp=1
        assert_eq!(
            resolve_serve_peer_tp_pp(Some("sparky2"), None, None, None, None).unwrap(),
            (2, 1, Some("sparky2".to_string()))
        );
        assert_eq!(
            resolve_serve_peer_tp_pp(Some("192.168.100.11:29500"), Some(2), None, Some(1), None).unwrap(),
            (2, 1, Some("192.168.100.11:29500".to_string()))
        );
        // Reject explicit --tp != 2 or --pp > 1 or empty --peer
        assert!(resolve_serve_peer_tp_pp(Some("sparky2"), Some(1), None, None, None).is_err());
        assert!(resolve_serve_peer_tp_pp(Some("sparky2"), Some(4), None, None, None).is_err());
        assert!(resolve_serve_peer_tp_pp(Some("sparky2"), None, Some(1), None, None).is_err());
        assert!(resolve_serve_peer_tp_pp(Some("sparky2"), None, None, Some(2), None).is_err());
        assert!(resolve_serve_peer_tp_pp(Some("sparky2"), None, None, None, Some(2)).is_err());
        assert!(resolve_serve_peer_tp_pp(Some("   "), None, None, None, None).is_err());
        // Without --peer, defaults stay tp=1, pp=1
        assert_eq!(
            resolve_serve_peer_tp_pp(None, None, None, None, None).unwrap(),
            (1, 1, None)
        );
        assert_eq!(
            resolve_serve_peer_tp_pp(None, Some(4), None, Some(2), None).unwrap(),
            (4, 2, None)
        );
    }
}
