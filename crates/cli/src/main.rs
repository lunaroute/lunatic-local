#[cfg(not(feature = "vulkan"))]
use anyhow::bail;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

const DEFAULT_SIDECAR_ALIGN: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };

fn sidecar_path(model: &Path) -> PathBuf {
    model.with_extension("qsc")
}

mod glimmer;

fn open_or_build(g: &gguf::Gguf, align: u64) -> Result<sidecar::Sidecar> {
    anyhow::ensure!(!glimmer::matches(g), "Muse Glimmer uses raw GGUF; use serve instead of the .qsc tools");
    let model = &g.path;
    let sc = sidecar_path(model);
    let stale = match sidecar::Sidecar::open(&sc) {
        Ok(s) => s.needs_rebuild(g) || s.header().align < align,
        Err(_) => true,
    };
    if stale {
        println!("building sidecar {} (one pass over the weights)...", sc.display());
        let sr = std::fs::metadata(model)?.len() as f64 / 1e9;
        let h = sidecar::build(g, &sc, align)?;
        println!("built: {} tensors, {:.2} GB source, align {}", h.tensors.len(), sr, h.align);
    }
    sidecar::Sidecar::open(&sc)
}

/// Conservative fixed allowance for norm/table/alignment/readout overhead when resolving a
/// decision model's default context before loading it. The weight estimate already includes every
/// tensor (including token embeddings and the output head) so file-sidecar import windows and the
/// in-memory sidecar image are both covered; shrinking this reserve requires a measured import
/// base rather than the GGUF tensor sum.
#[cfg(feature = "vulkan")]
const DECISION_FIT_RESERVE_BYTES: u64 = 128 * 1024 * 1024;
/// Keep estimated (base + workspace) below this percentage of the device working set.
#[cfg(feature = "vulkan")]
const DECISION_FIT_MARGIN_PCT: u64 = 95;

/// Measured working set of the device that would run the Decision engine, plus whether that
/// backend adds int8 XMX workspace scratch. Returns `None` when no Vulkan/Metal device is present
/// or when CUDA would take the model (the Decision CUDA engine has its own workspace layout).
/// The CLI default fit uses GGUF/HF weight bytes plus a fixed import/alignment reserve; the hot
/// pre-allocation guard in `NemotronDecisionGpu` instead uses the measured `gpu.allocated` base
/// (which includes imported `.qsc` ranges) plus the exact workspace estimate.
#[cfg(feature = "vulkan")]
fn decision_device_working_set() -> Option<(u64, bool)> {
    #[cfg(feature = "cuda")]
    if let Ok(dev) = cuda::runtime::Device::get(0) {
        if cuda::runtime::Context::primary(&dev).is_ok() {
            return None;
        }
    }
    #[cfg(feature = "vulkan")]
    if let Ok(gpu) = vk::Gpu::new() {
        let heap = gpu.device_local_heap_bytes();
        if heap > (1u64 << 30) {
            return Some((heap, model::nemotron_decision_gpu::workspace_uses_int8(&gpu)));
        }
    }
    None
}

/// Largest fitting decision context, scanning every distinct workspace-growth cap from the model
/// max down. The scan is robust to a piecewise workspace estimate (flat vs tiled scratch) where a
/// monotone binary search could under-select on a tight heap; the 2048 fallback is only an
/// advertised cap when nothing fits (every later workspace growth is still runtime-guarded and
/// rejected with a client error before allocation), matching the historical default.
#[cfg(feature = "vulkan")]
fn choose_decision_ctx(model_max: usize, mut fits: impl FnMut(usize) -> bool) -> usize {
    if fits(model_max) {
        return model_max;
    }
    let step = model::nemotron_decision_gpu::WORKSPACE_GROWTH_QUANTUM;
    let mut k = model_max / step;
    while k >= 1 {
        let ctx = k.saturating_mul(step);
        if fits(ctx) {
            return ctx;
        }
        k -= 1;
    }
    model_max.min(2048)
}

/// Default `--ctx` for a decision-only model when the caller did not specify one. Returns `None`
/// for every non-decision path so the historical 2048/32768 defaults stay untouched. The chosen
/// context is the largest 64-token-multiple that fits the measured working set using the exact
/// `NdWorkspace` buffer bound for that context; if nothing fits, fall back to the old default.
#[cfg(not(feature = "vulkan"))]
fn decision_default_ctx(_model: &Path, _bf16: bool) -> Result<Option<u64>> {
    // CUDA has its own workspace layout; do not depend on the Vulkan estimator.
    Ok(None)
}

#[cfg(feature = "vulkan")]
fn decision_default_ctx(model: &Path, bf16: bool) -> Result<Option<u64>> {
    let (model_max, weights_bytes, n_embd, q_dim, kv_dim, n_ff) = if model.is_dir() {
        if !model::nemotron_decision_hf::is_nemotron_decision_hf_dir(model) {
            return Ok(None);
        }
        let sum = model::nemotron_decision_hf::summarize_nemotron_decision_hf(model)?;
        let quant = match std::env::var("LUNATIC_NEMOTRON_DECISION_QUANT") {
            Ok(v) if !v.trim().is_empty() => model::nemotron_decision_hf::NemotronDecisionQuant::parse(&v)?,
            _ if bf16 => model::nemotron_decision_hf::NemotronDecisionQuant::Bf16,
            _ => model::nemotron_decision_hf::NemotronDecisionQuant::Native,
        };
        // The HF summary's trunk estimate omits embeddings and the output head, but the cached
        // sidecar image/import covers them; bound both at 2 bytes per element (BF16) so the
        // default-context fit does not undercount.
        let weights_bytes = sum
            .estimated_weight_bytes(quant)
            .saturating_add((sum.vocab_size as u64).saturating_mul(sum.n_embd as u64).saturating_mul(4));
        (
            sum.ctx_len as usize,
            weights_bytes,
            sum.n_embd as usize,
            (sum.n_head as usize).saturating_mul(sum.head_dim as usize),
            (sum.n_kv as usize).saturating_mul(sum.head_dim as usize),
            sum.n_ff as usize,
        )
    } else {
        let Ok(g) = gguf::Gguf::open(model) else {
            return Ok(None);
        };
        if !model::nemotron_decision::is_nemotron_decision_gguf(&g) {
            return Ok(None);
        }
        let cfg = model::nemotron_decision::NemotronDecisionConfig::from_gguf(&g)?;
        // Count every tensor: a file-sidecar import window can span the whole sidecar image and
        // the in-memory sidecar also materializes token_embd/output. This matches the measured
        // base_gpu_bytes guard (which includes imported ranges) rather than the GPU-only weights.
        let weights_bytes: u64 = g.tensors.iter().map(|t| t.nbytes).sum();
        (
            cfg.ctx_len as usize,
            weights_bytes,
            cfg.n_embd as usize,
            cfg.q_dim() as usize,
            cfg.kv_dim() as usize,
            cfg.n_ff as usize,
        )
    };
    if model_max == 0 {
        return Ok(None);
    }
    let Some((heap, use_i8)) = decision_device_working_set() else {
        return Ok(None);
    };
    let limit = heap.saturating_mul(DECISION_FIT_MARGIN_PCT) / 100;
    let fits = |ctx: usize| -> bool {
        let cap_n = model::nemotron_decision_gpu::workspace_growth_cap(ctx, 0);
        let workspace = model::nemotron_decision_gpu::estimate_workspace_bytes_for_dims(
            cap_n,
            model::nemotron_decision_gpu::WORKSPACE_CAP_SEGS,
            model::nemotron_decision_gpu::WORKSPACE_CAP_B,
            n_embd,
            q_dim,
            kv_dim,
            n_ff,
            use_i8,
            // The 16-bit weight scratch is enabled per device at load; counting it on every
            // Metal host keeps the fit verdict on the safe side.
            cfg!(target_os = "macos"),
        );
        weights_bytes
            .saturating_add(workspace)
            .saturating_add(DECISION_FIT_RESERVE_BYTES)
            <= limit
    };
    let chosen = choose_decision_ctx(model_max, fits);
    eprintln!(
        "lunatic-local: decision-only default --ctx {chosen} (model max {model_max}; working set {:.2} GiB, weights {:.2} GiB, {DECISION_FIT_MARGIN_PCT}% margin, reserve {:.2} GiB); pass --ctx to override",
        heap as f64 / (1024.0 * 1024.0 * 1024.0),
        weights_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        DECISION_FIT_RESERVE_BYTES as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    Ok(Some(chosen as u64))
}

fn usage() -> ! {
    eprintln!(
        "usage:
  lunatic-local probe [--ctx N] [--slots N] [--type llm|asr|tts] [--peer <host[:port]>] [--all] [--json]
  lunatic-local catalog [--hardware <id>] [--type llm|asr|tts] [--model <name>] [--all-quants] [--json]
  lunatic-local serve <model.gguf | ckpt_dir> [--host <ip>] [--port N] [--ctx N] [--slots N] [--peer <host[:port]>] [--reasoning-effort <level>] ...
  lunatic-local worker --listen <addr:port> [--oneshot] [--device N]
  lunatic-local transcribe <asr_model_dir> <audio.wav> [--lang en|auto] [--task transcribe|translate] [--mode verbatim|clean] [--quant q4_1|...] [--device N|cpu]
  lunatic-local transcribe <asr_model_dir> --diarizer <diar_dir> [--min-speaker-s 5] [--speaker-model <spk_dir>] <audio> [--response-format text|verbose_json|diarized_json]
  lunatic-local diarize <diar_dir> <audio> [--format rttm|json] [--threshold 0.5] [--min-speaker-s 5] [--probs-out file.npy] [--speaker-model <spk_dir> --accept-threshold <F> --margin <F> --min-speech-ms <MS> --candidates <file.json> --identify-speakers] [--return-speaker-embeddings]
  lunatic-local embed-voice <spk_dir> <audio> [--vad-model <path>] [--json]
  lunatic-local identify-voice <spk_dir> <audio> --candidates <file.json> [--threshold <F>] [--margin <F>] [--min-speech-ms <MS>] [--vad-model <path>] [--json]
  lunatic-local speak <tts_model_dir> [<text>] [--out out.wav] [--voice <name>] [--ref-audio <wav>] [--lang auto|english|...] [--quant q8_0|f16] [--seed N] [--stdin-jsonl]
  lunatic-local info <model.gguf | nemochonk_dir | neutrino_dir> [--ctx N] [--slots N] [--tp 1|2|4]
  lunatic-local sidecar build <model.gguf> [--align N]
  lunatic-local bench <model.gguf> [--iters N]
  lunatic-local quickstart
  lunatic-local proxy <config.yaml> | lunatic-local proxy <config.yaml> --check | lunatic-local proxy --example-config

Run 'lunatic-local --help' or 'lunatic-local <command> --help' for full options and examples."
    );
    std::process::exit(2)
}

/// Exit 2 with the reason when `--diarizer <diar_dir>` cannot label words from the ASR model `info`
/// (`None`: `asr_dir` is not an ASR checkpoint). Runs before anything is loaded.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
fn check_diarizer(asr_dir: &Path, info: Option<&lunatic_asr::ModelInfo>, diar_dir: &Path, device: Option<&str>) {
    let refusal = if !cfg!(any(feature = "cuda", feature = "vulkan")) {
        Some("diarisation needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA".to_string())
    } else if device.is_some_and(|d| d.trim().eq_ignore_ascii_case("cpu")) {
        Some("--diarizer needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA (not --device cpu)".to_string())
    } else if let Some(info) = info {
        lunatic_asr::diarization_support(info).err().or_else(|| {
            (!lunatic_asr::is_diarizer_dir(diar_dir))
                .then(|| format!("{} is not a Nemotron-3-Diarization checkpoint", diar_dir.display()))
        })
    } else {
        Some(format!("{} is not an ASR checkpoint, so --diarizer has no words to label", asr_dir.display()))
    };
    if let Some(msg) = refusal {
        eprintln!("{msg}");
        std::process::exit(2);
    }
}

/// Exit 2 with the reason when `--speaker-model <spk_dir>` cannot be used where it was passed.
#[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
fn check_speaker_model(diarizer: Option<&str>, speaker_dir: &Path) {
    let refusal = if diarizer.is_none() {
        Some("--speaker-model needs --diarizer: Voice ID attributes diarised speakers".to_string())
    } else {
        match lunatic_asr::inspect_speaker_model(speaker_dir) {
            Ok(Some(_)) => None,
            Ok(None) => Some(format!("{} is not an ecapa_tdnn_speaker checkpoint", speaker_dir.display())),
            Err(e) => Some(format!("{}: {e:#}", speaker_dir.display())),
        }
    };
    if let Some(msg) = refusal {
        eprintln!("{msg}");
        std::process::exit(2);
    }
}

fn tokio_main(
    addr: std::net::SocketAddr,
    default_effort: Option<String>,
    default_temperature: f32,
    engine: std::sync::Arc<std::sync::Mutex<serve::Engine>>,
) -> Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(serve::http::serve_with_opts(engine, addr, default_effort, default_temperature))
}

/// The `info` report for a Dory 2 model: shape, the loop settings `serve`
/// would use (`Dory2LoopSettings`, which the engine reads too) and the memory
/// estimate (`dory2_memory_bytes`) for this context length. `weights_bytes`
/// is the weight figure of a HF checkpoint directory, which keeps its own
/// formats, in place of the engine's BF16 copies.
fn dory2_info(
    name: &str,
    cfg: &model::dory2::Dory2Config,
    ctx: usize,
    weights_bytes: Option<u64>,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<String> {
    use model::dory2::{Dory2LayerKind::*, Dory2Quant};
    let model::dory2::Dory2LoopSettings { loops, max_loops, kv_mode } =
        model::dory2::Dory2LoopSettings::from_lookup(cfg.max_loops, lookup)?;
    let quant = Dory2Quant::from_lookup(lookup)?;
    let kv_mode = kv_mode.name();
    let count = |k| cfg.layers.iter().filter(|l| **l == k).count();
    let bytes = match weights_bytes {
        None => model::dory2::dory2_memory_bytes_quant(cfg, ctx, max_loops, quant),
        // A HF checkpoint's weights replace the engine's BF16 weight term.
        Some(w) => {
            model::dory2::dory2_memory_bytes(cfg, ctx, max_loops) - model::dory2::dory2_weight_bytes(cfg) + w
        }
    };
    let gib = bytes as f64 / (1u64 << 30) as f64;
    let q_note = if quant == Dory2Quant::Bf16 { String::new() } else { format!(", quant {}", quant.name()) };
    let mut out = format!(
        "{name}: {} blocks ({} attention, {} DeltaProduct, {} MLP), hidden {}, arch dory2 (looped)\n",
        cfg.layers.len(),
        count(Attn),
        count(Gdp),
        count(Mlp),
        cfg.n_embd,
    );
    out += &format!(
        "\n  loops {loops} (default), max loops {max_loops}, cache mode {kv_mode}{q_note}\n  ctx {ctx} x 1 slot (model limit {})\n",
        cfg.n_ctx_train,
    );
    if let Some(w) = weights_bytes {
        // The HF cache pair the budget priced: `--bf16` / `--quant bf16` or
        // `LUNATIC_HF_BF16=1` selects the BF16 copy.
        let hf = if lookup("LUNATIC_HF_BF16").as_deref() == Some("1") { "BF16" } else { "NVFP4 mixed" };
        out += &format!("  weights {:6.2} GiB (HF, {hf})\n", w as f64 / (1u64 << 30) as f64);
    }
    out += &format!("  memory  {gib:6.2} GiB ({bytes} bytes, weights + state + scratch)\n");
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(topic) = lunatic_local::detect_help_topic(&args) {
        print!("{}", lunatic_local::render_help(topic));
        return Ok(());
    }
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!("{}", lunatic_local::version_string());
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("quickstart") {
        if args.len() != 1 {
            eprintln!("usage: lunatic-local quickstart");
            std::process::exit(2);
        }
        print!("{}", lunatic_local::render_help(lunatic_local::HelpTopic::Quickstart));
        return Ok(());
    }
    #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
    if args.first().map(String::as_str) == Some("proxy") {
        match args[1..].iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
            ["--example-config"] => {
                print!("{}", lunatic_local::proxy::EXAMPLE);
                return Ok(());
            }
            [file, "--check"] => {
                print!("{}", lunatic_local::proxy::check(Path::new(file))?);
                return Ok(());
            }
            [file] if !file.starts_with('-') => {
                lunatic_local::proxy::run(Path::new(file))?;
                return Ok(());
            }
            _ => {
                eprintln!("usage: lunatic-local proxy <config.yaml> | lunatic-local proxy <config.yaml> --check | lunatic-local proxy --example-config");
                std::process::exit(2);
            }
        }
    }
    let flag_opt = |name: &str| -> Option<u64> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse().ok())
    };
    let flag = |name: &str, default: u64| -> u64 { flag_opt(name).unwrap_or(default) };
    let flag_str = |name: &str| -> Option<String> {
        args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
    };
    let no_draft = args.iter().any(|a| a == "--no-draft");
    let bf16 = args.iter().any(|a| a == "--bf16");
    let kv_bf16 = args.iter().any(|a| a == "--kv-bf16");
    let kv_fp8 = args.iter().any(|a| a == "--kv-fp8");
    let host_kv = args.iter().any(|a| a == "--host-kv");
    let no_host_kv = args.iter().any(|a| a == "--no-host-kv");
    anyhow::ensure!(
        !(host_kv && no_host_kv),
        "--host-kv and --no-host-kv cannot both be set"
    );
    if host_kv {
        unsafe { std::env::set_var("LUNATIC_HOST_KV", "1") };
    } else if no_host_kv {
        unsafe { std::env::set_var("LUNATIC_HOST_KV", "0") };
    }
    if args.iter().any(|a| a == "--nvfp4-moe") {
        // Set before creating any worker threads, like the other CUDA overrides.
        unsafe { std::env::set_var("LUNATIC_QWEN4_NVFP4_MOE", "1") };
    }
    let kv_q8 = args.iter().any(|a| a == "--kv-q8");
    if kv_q8 {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_GLIMMER_KV_Q8", "1") };
    }
    if args.iter().any(|a| a == "--slot-ctx") {
        let raw = flag_str("--slot-ctx")
            .filter(|v| !v.starts_with('-'))
            .context("--slot-ctx requires a positive integer value")?;
        let val: u32 = raw
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid --slot-ctx value '{raw}' (expected positive integer)"))?;
        anyhow::ensure!(val > 0, "--slot-ctx must be > 0 (got 0)");
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_GLIMMER_SLOT_CTX", val.to_string()) };
    }
    if let Some(ple) = flag_str("--ple") {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_PLE_PATH", ple) };
    }
    let ple_gpu = args.iter().any(|a| a == "--ple-gpu");
    let ple_cpu = args.iter().any(|a| a == "--ple-cpu");
    if ple_gpu {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_PLE_MODE", "gpu") };
    } else if ple_cpu {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_PLE_MODE", "cpu") };
    }
    if args.iter().any(|a| a == "--leading-space-words") {
        // FIXME: Audit that the environment access only happens in single-threaded code.
        unsafe { std::env::set_var("LUNATIC_ASR_LEADING_SPACE_WORDS", "1") };
    }
    if args.iter().any(|a| a == "--sidecar") {
        let mode = flag_str("--sidecar").context("--sidecar requires auto, memory or file")?;
        let parsed = sidecar::SidecarMode::parse(&mode)?;
        anyhow::ensure!(
            cfg!(target_os = "macos") || parsed != sidecar::SidecarMode::Memory,
            "--sidecar memory needs Apple Silicon Metal"
        );
        unsafe { std::env::set_var(sidecar::SidecarMode::ENV, mode) };
    }
    if let Some(ms) = flag_str("--moe-stream") {
        unsafe { std::env::set_var("LUNATIC_MOE_STREAM", ms) };
    }
    if args.iter().any(|a| a == "--moe-cache-mb") {
        let mc = flag_opt("--moe-cache-mb").context("--moe-cache-mb requires a nonnegative integer")?;
        mc.checked_mul(1 << 20).context("--moe-cache-mb overflows bytes")?;
        unsafe { std::env::set_var("LUNATIC_MOE_CACHE_MB", mc.to_string()) };
    }
    if let Some(cb) = flag_str("--moe-cache-bias") {
        unsafe { std::env::set_var("LUNATIC_MOE_CACHE_BIAS", cb) };
    }
    if args.iter().any(|a| a == "--no-moe-profile") {
        unsafe { std::env::set_var("LUNATIC_MOE_PROFILE", "off") };
    } else if let Some(mp) = flag_str("--moe-profile") {
        unsafe { std::env::set_var("LUNATIC_MOE_PROFILE", mp) };
    }
    if args.iter().any(|a| a == "--spec-reject") {
        let mode = flag_str("--spec-reject").context("--spec-reject requires on or off")?;
        let val = match mode.to_ascii_lowercase().as_str() {
            "on" | "1" | "true" => "1",
            "off" | "0" | "false" => "0",
            _ => anyhow::bail!("invalid --spec-reject value {mode:?} (expected on or off)"),
        };
        unsafe { std::env::set_var("LUNATIC_SPEC_REJECT", val) };
    }
    let positional = lunatic_local::parse_positional(&args, lunatic_local::BOOL_FLAGS);

    match positional.first().copied() {
        Some("catalog") => {
            let kind = flag_str("--type")
                .map(|s| lunatic_local::catalog::ModelKind::parse(&s))
                .transpose()?;
            let filter = lunatic_local::catalog::CatalogFilter {
                hardware: flag_str("--hardware"),
                kind,
                model: flag_str("--model"),
                all_quants: args.iter().any(|a| a == "--all-quants"),
                json: args.iter().any(|a| a == "--json"),
            };
            print!("{}", lunatic_local::catalog::render_catalog(&filter)?);
        }
        Some("probe") => {
            let peer_cli = if args.iter().any(|a| a == "--peer") {
                Some(flag_str("--peer").context("--peer requires <host[:port]>")?)
            } else {
                None
            };
            let peer_raw = peer_cli
                .or_else(|| std::env::var("LUNATIC_PEER").ok().filter(|s| !s.trim().is_empty()));
            if let Some(ref p) = peer_raw {
                #[cfg(feature = "cuda")]
                {
                    let _ = cuda::cluster::PeerSpec::parse(p)?;
                }
                #[cfg(not(feature = "cuda"))]
                anyhow::ensure!(!p.trim().is_empty(), "--peer requires a non-empty <host[:port]>");
            }
            let kind = flag_str("--type")
                .map(|s| lunatic_local::catalog::ModelKind::parse(&s))
                .transpose()?;
            let opts = lunatic_local::probe::ProbeOptions {
                ctx: flag("--ctx", 8192) as u32,
                slots: flag("--slots", 1) as u32,
                kind,
                show_all: args.iter().any(|a| a == "--all"),
                json: args.iter().any(|a| a == "--json"),
            };
            let host = if let Some(ref p) = peer_raw {
                lunatic_local::probe::detect_cluster_host(p)?
            } else {
                lunatic_local::probe::detect_host()
            };
            print!("{}", lunatic_local::probe::render_probe(&host, &opts)?);
        }
        Some("worker") => {
            #[cfg(feature = "cuda")]
            {
                let listen = flag_str("--listen").unwrap_or_else(|| "0.0.0.0:0".to_string());
                let oneshot = args.iter().any(|a| a == "--oneshot");
                let device = flag_opt("--device")
                    .map(|v| v as usize)
                    .or_else(|| {
                        std::env::var("LUNATIC_CUDA_DEVICE")
                            .ok()
                            .and_then(|s| s.trim().parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if oneshot {
                    cuda::cluster::spawn_stdin_eof_watcher();
                }
                cuda::engine::run_cluster_worker(&listen, oneshot, device)?;
            }
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!("`lunatic-local worker` requires a CUDA build (--features cuda)");
        }
        Some("sidecar") => {
            let model = positional.get(2).context("model path required")?;
            let align = flag("--align", DEFAULT_SIDECAR_ALIGN);
            let sc = open_or_build(&gguf::Gguf::open(Path::new(model))?, align)?;
            println!("ok: {} tensors, codes+params, align {}", sc.header().tensors.len(), sc.header().align);
        }
        Some("info") => {
            let model = Path::new(positional.get(1).context("model path required")?);
            if model.is_dir() {
                #[cfg(feature = "cuda")]
                if model.join("neutrino-2-mac.weights").is_file() {
                    let ctx = flag("--ctx", 2048) as usize;
                    let tp = flag("--tp", 1) as u32;
                    anyhow::ensure!(flag("--slots", 1) == 1, "Neutrino-2 requires one slot");
                    anyhow::ensure!(tp == 1 || tp == 2, "Neutrino-2 CUDA supports --tp 1 or --tp 2 (got --tp {tp})");
                    anyhow::ensure!((1..=131_072).contains(&ctx), "invalid Neutrino-2 context {ctx}");
                    let draft = if !no_draft && flag_opt("--n-draft") != Some(0) {
                        if let Some(path) = flag_str("--draft") {
                            anyhow::ensure!(Path::new(&path).is_file(), "Neutrino-2 draft file not found: {path}");
                            true
                        } else {
                            model.join(model::neutrino::DRAFT_FILE).is_file()
                        }
                    } else {
                        false
                    };
                    let est = model::neutrino::host::working_set_cuda(ctx, draft, tp)?;
                    let mode = if draft { "EAGLE3" } else { "plain" };
                    let directory = model::neutrino::open(&model.join("neutrino-2-mac.weights"))?;
                    println!("Neutrino-2 CUDA (Powered by Neutrino, Fermion Research)");
                    println!("FV51MAC1, {} tensors, {mode}, FP16 KV, TP={tp}, {ctx} context", directory.len());
                    println!("Estimated VRAM per GPU (upper bound incl. scratch): {} MiB", est >> 20);
                    return Ok(());
                }
                #[cfg(all(target_os = "macos", feature = "vulkan"))]
                if model.join("neutrino-2-mac.weights").is_file() {
                    let ctx = flag("--ctx", 32_768) as usize;
                    anyhow::ensure!(flag("--slots", 1) == 1 && flag("--tp", 1) == 1,
                        "Neutrino-2 requires one Metal GPU and one slot");
                    let draft = if !no_draft && flag_opt("--n-draft") != Some(0) {
                        if let Some(path) = flag_str("--draft") {
                            anyhow::ensure!(
                                Path::new(&path).is_file(),
                                "Neutrino-2 draft file not found: {path}"
                            );
                            true
                        } else {
                            model.join(model::neutrino::DRAFT_FILE).is_file()
                        }
                    } else {
                        false
                    };
                    let bytes = model::neutrino::metal::working_set(ctx, draft, false)?;
                    let fused = model::neutrino::metal::working_set(ctx, draft, true)?;
                    let mode = if draft { "EAGLE3" } else { "plain" };
                    let directory = model::neutrino::open(&model.join("neutrino-2-mac.weights"))?;
                    println!("Neutrino-2 Metal (Powered by Neutrino, Fermion Research)");
                    println!("FV51MAC1, {} tensors, {mode}, FP16 KV, {ctx} context", directory.len());
                    println!(
                        "Estimated GPU working set with scratch: {} MiB ({} MiB fused)",
                        bytes >> 20,
                        fused >> 20
                    );
                    return Ok(());
                }
                if model::nemotron_decision_hf::is_nemotron_decision_hf_dir(model) {
                    let ctx = flag("--ctx", 32768) as usize;
                    let slots = flag("--slots", 1) as usize;
                    anyhow::ensure!(slots == 1, "Nemotron-3.5-Decision supports only 1 slot (got --slots {slots})");
                    let quant = if let Some(q) = flag_str("--quant") {
                        model::nemotron_decision_hf::NemotronDecisionQuant::parse(&q)?
                    } else if bf16 {
                        model::nemotron_decision_hf::NemotronDecisionQuant::Bf16
                    } else {
                        model::nemotron_decision_hf::NemotronDecisionQuant::from_env()?
                    };
                    let sum = model::nemotron_decision_hf::summarize_nemotron_decision_hf(model)?;
                    let w_gib = sum.estimated_weight_bytes(quant) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let scratch_gib = 0.65;
                    println!(
                        "Nemotron-3.5-Decision (HF dir{}): {}\n  layers={} hidden={} ff={} heads={}/{} hd={} ctx_limit={} vocab={}\n  quant={} weights={:.2} GiB kv=0.00 GiB scratch={:.2} GiB total={:.2} GiB (at --ctx {})",
                        if sum.is_nvfp4 { ", NVFP4+FP8" } else { ", BF16" },
                        model.display(),
                        sum.n_layer,
                        sum.n_embd,
                        sum.n_ff,
                        sum.n_head,
                        sum.n_kv,
                        sum.head_dim,
                        sum.ctx_len,
                        sum.vocab_size,
                        quant.suffix(),
                        w_gib,
                        scratch_gib,
                        w_gib + scratch_gib,
                        ctx.min(sum.ctx_len as usize),
                    );
                    return Ok(());
                }
                if model::pplx_decider_hf::is_pplx_decider_v4_hf_dir(model) {
                    let ctx = flag("--ctx", 32768) as usize;
                    let slots = flag("--slots", 1) as usize;
                    anyhow::ensure!(slots == 1, "pplx-decider-v4 supports only 1 slot (got --slots {slots})");
                    let quant = if let Some(q) = flag_str("--quant") {
                        model::pplx_decider_hf::PplxDeciderQuant::parse(&q)?
                    } else if bf16 {
                        model::pplx_decider_hf::PplxDeciderQuant::Bf16
                    } else {
                        model::pplx_decider_hf::PplxDeciderQuant::from_env()?
                    };
                    let sum = model::pplx_decider_hf::inspect_pplx_decider_v4_hf_dir(model)?;
                    let w_gib = sum.estimated_weight_bytes(quant) as f64 / (1024.0 * 1024.0 * 1024.0);
                    let v_gib = sum.vision_bytes_bf16 as f64 / (1024.0 * 1024.0 * 1024.0);
                    let scratch_gib = 0.50;
                    println!(
                        "pplx-decider-v4 (HF dir): {}\n  layers={} hidden={} ff={} heads={}/{} hd={} ctx_limit={} codes={} temp={:.6}\n  vision={} (max_pixels={}, ~{:.2} GiB lazy)\n  quant={} weights={:.2} GiB kv=0.00 GiB scratch={:.2} GiB total={:.2} GiB (at --ctx {})",
                        model.display(),
                        sum.n_layer,
                        sum.n_embd,
                        sum.n_ff,
                        sum.n_head,
                        sum.n_kv,
                        sum.head_dim,
                        sum.ctx_len,
                        sum.n_codes,
                        sum.temperature,
                        sum.has_vision,
                        sum.max_pixels,
                        v_gib,
                        quant.suffix(),
                        w_gib,
                        scratch_gib,
                        w_gib + scratch_gib,
                        ctx.min(sum.ctx_len as usize),
                    );
                    return Ok(());
                }
                if model::dory2_hf::is_dory2_hf_dir(model) {
                    let ctx = flag("--ctx", 8192) as usize;
                    let slots = flag("--slots", 1) as usize;
                    anyhow::ensure!(slots == 1, "Dory 2 supports only 1 slot (got --slots {slots})");
                    let quant_cli = flag_str("--quant");
                    // `--bf16` (or `--quant bf16`) prices the BF16 cache pair, as `serve` picks it.
                    let hf_bf16 = bf16 || quant_cli.as_deref() == Some("bf16");
                    let budget = model::dory2_hf::estimate_dory2_hf_budget(model, ctx, hf_bf16)?;
                    let cfg = model::dory2_hf::hf_config(model)?;
                    let lookup = |k: &str| {
                        if k == "LUNATIC_DORY_QUANT" && quant_cli.is_some() {
                            quant_cli.clone()
                        } else if k == "LUNATIC_HF_BF16" && hf_bf16 {
                            Some("1".to_string())
                        } else {
                            std::env::var(k).ok()
                        }
                    };
                    print!(
                        "{}",
                        dory2_info(&model.display().to_string(), &cfg, ctx, Some(budget.weights_bytes), &lookup)?
                    );
                    return Ok(());
                }
                if model::glm5_config::Glm5Config::is_glm5_dir(model) {
                    let cfg = model::glm5_config::Glm5Config::from_dir(model)?;
                    let ctx = flag("--ctx", 32_768) as usize;
                    let slots = flag("--slots", 1) as usize;
                    let tp = flag("--tp", 2).max(1) as usize;
                    anyhow::ensure!(slots == 1, "GLM-5.3-Flash supports only --slots 1 (got --slots {slots})");
                    anyhow::ensure!(matches!(tp, 1 | 2), "GLM-5.3-Flash supports --tp 1 or 2 (got --tp {tp})");
                    let (w_bytes, kv_bytes) = cfg.estimate_memory_bytes(ctx, tp);
                    let w_gib = w_bytes as f64 / (1u64 << 30) as f64;
                    let kv_gib = kv_bytes as f64 / (1u64 << 30) as f64;
                    let scratch_gib = 2.0f64;
                    println!(
                        "GLM-5.3-Flash ({}, {} layers: {} KDA + {} DSA, {} routed experts, TP={})",
                        if cfg.is_nvfp4 { "NVFP4" } else { "BF16" },
                        cfg.num_hidden_layers,
                        cfg.num_kda_layers(),
                        cfg.num_dsa_layers(),
                        cfg.n_routed_experts,
                        tp
                    );
                    println!(
                        "  ctx={ctx}  weights/rank={w_gib:.2} GiB  kv+state/rank={kv_gib:.2} GiB  scratch≈{scratch_gib:.2} GiB  total/rank≈{:.2} GiB",
                        w_gib + kv_gib + scratch_gib
                    );
                    return Ok(());
                }
                if model::nemochonk_config::NemoChonkConfig::is_nemochonk_dir(model) {
                    let cfg = model::nemochonk_config::NemoChonkConfig::from_dir(model)?;
                    let ctx = flag("--ctx", 131_072) as usize;
                    let slots = flag("--slots", 1) as usize;
                    let tp = flag("--tp", 1).max(1) as usize;
                    anyhow::ensure!(
                        slots == 1,
                        "native NemoChonk supports only 1 slot (got --slots {slots})"
                    );
                    #[cfg(all(target_os = "macos", feature = "vulkan"))]
                    anyhow::ensure!(tp == 1, "native NemoChonk Metal is single-GPU only (TP=1)");
                    #[allow(unused_variables)]
                    let chunk = flag_opt("--chunk").map(|c| c as usize).unwrap_or(
                        if cfg!(all(target_os = "macos", feature = "vulkan")) {
                            model::nemochonk_config::default_metal_chunk(false)
                        } else {
                            512
                        },
                    );
                    let mut heap_gib = lunatic_local::budget::LIMIT_GIB;
                    #[cfg(feature = "cuda")]
                    {
                        let mut min_gib = f64::INFINITY;
                        for i in 0..tp.max(1) {
                            if let Ok(dev) = cuda::runtime::Device::get(i) {
                                if let Ok(total) = dev.total_mem() {
                                    let gib = total as f64 / (1u64 << 30) as f64;
                                    if gib > 1.0 {
                                        min_gib = min_gib.min(gib);
                                    }
                                }
                            }
                        }
                        if min_gib.is_finite() {
                            heap_gib = min_gib;
                        }
                    }
                    #[cfg(all(target_os = "macos", feature = "vulkan"))]
                    if let Ok(gpu) = vk::Gpu::new() {
                        let gib = gpu.device_local_heap_bytes() as f64 / (1u64 << 30) as f64;
                        if gib > 1.0 {
                            heap_gib = gib;
                        }
                    }
                    let kv_bf16 = args.iter().any(|a| a == "--kv-bf16");
                    let bf16 = args.iter().any(|a| a == "--bf16");
                    #[cfg(all(target_os = "macos", feature = "vulkan"))]
                    let (weights_bytes, kv_bytes, state_bytes, fixed_bytes) = {
                        let mut opts = model::nemochonk::NemoChonkMetalOpts::default();
                        opts.fp8_weights = !bf16;
                        opts.kv_fp8 = !kv_bf16;
                        let est = model::nemochonk::estimate_metal_budget_bytes(&cfg, ctx, chunk, opts)?;
                        (est.weights as usize, est.kv as usize, est.state as usize, est.fixed as usize)
                    };
                    #[cfg(not(all(target_os = "macos", feature = "vulkan")))]
                    let (weights_bytes, kv_bytes, state_bytes, fixed_bytes) = {
                        let mxfp8_b = |elems: usize| elems + elems / 32;
                        let lin_b = |elems: usize| if bf16 { elems * 2 } else { mxfp8_b(elems) };
                        let emb = cfg.vocab_size * cfg.dim * 2 + lin_b(cfg.vocab_size * cfg.dim);
                        let moe_blocks = cfg.blocks.iter().filter(|b| b.ffn == model::nemochonk_config::NemoFfnKind::LatentMoE).count()
                            + usize::from(cfg.mtp_n_layers > 0 && cfg.mtp_is_moe);
                        let dense_blocks = cfg.blocks.iter().filter(|b| b.ffn == model::nemochonk_config::NemoFfnKind::Dense).count();
                        let moe_per = cfg.moe_num_experts
                            * (cfg.moe_expert_hidden_dim * (cfg.moe_latent_dim / 2 + cfg.moe_latent_dim / 32)
                                + cfg.moe_latent_dim * (cfg.moe_expert_hidden_dim / 2 + cfg.moe_expert_hidden_dim / 32))
                            + (cfg.moe_num_experts + cfg.moe_latent_dim) * cfg.dim * 2
                            + lin_b(cfg.moe_latent_dim * cfg.dim)
                            + 2 * lin_b(cfg.moe_expert_hidden_dim * cfg.moe_num_shared_experts * cfg.dim);
                        let dense_per = 2 * lin_b(cfg.hidden_dim * cfg.dim);
                        let gdp_per = lin_b((cfg.gdp_conv_dim() + cfg.gdp_o_dim() + cfg.gdp_v_heads * (1 + cfg.gdp_num_householder)) * cfg.dim)
                            + lin_b(cfg.dim * cfg.gdp_o_dim());
                        let dsa_per = lin_b(((cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim + cfg.n_heads * cfg.head_dim
                            + cfg.dsa_n_heads * cfg.dsa_head_dim)
                            * cfg.dim)
                            + (cfg.dsa_head_dim + cfg.dsa_n_heads) * cfg.dim * 2;
                        let mtp_fuse = if cfg.mtp_n_layers > 0 { lin_b(cfg.dim * cfg.dim * 2) } else { 0 };
                        let wb = emb + moe_blocks * moe_per + dense_blocks * dense_per
                            + cfg.num_gdp_blocks() * gdp_per + (cfg.num_dsa_blocks() + cfg.mtp_n_layers) * dsa_per + mtp_fuse;
                        let trunk_fp8 = cfg.dsa_fp8_kv_cache && !kv_bf16;
                        let t_kv_row = if trunk_fp8 { 2 * cfg.head_dim + 16 } else { 2 * cfg.head_dim * 2 };
                        let m_kv_row = if cfg.mtp_fp8_kv_cache && !kv_bf16 { 2 * cfg.head_dim + 16 } else { 2 * cfg.head_dim * 2 };
                        let idx_row = cfg.dsa_head_dim + 4;
                        let kb = ctx * slots * (cfg.num_dsa_blocks() * (t_kv_row + idx_row)
                            + cfg.mtp_n_layers * (m_kv_row + idx_row));
                        let sb = slots * cfg.num_gdp_blocks()
                            * (cfg.gdp_v_heads * cfg.gdp_v_head_dim * cfg.gdp_qk_head_dim * 4
                                + cfg.gdp_conv_dim() * (cfg.gdp_conv_kernel - 1) * 2);
                        // Replicated weights: token embeddings, MoE gate/down + routed up_proj and MTP
                        // fusion; the vocabulary-parallel LM head and GD/DS/FFN/expert/shared weights
                        // split across TP ranks.
                        let rep = cfg.vocab_size * cfg.dim * 2
                            + moe_blocks * ((cfg.moe_num_experts + cfg.moe_latent_dim) * cfg.dim * 2 + lin_b(cfg.moe_latent_dim * cfg.dim))
                            + mtp_fuse;
                        let wb_rank = if tp > 1 {
                            rep + wb.saturating_sub(rep) / tp
                        } else {
                            wb
                        };
                        let sb_rank = sb / tp.max(1);
                        let fb = (640usize << 20) + 16 * sb_rank + 128 * ctx * 2;
                        (wb_rank, kb, sb_rank, fb)
                    };
                    let gib = |b: usize| b as f64 / (1u64 << 30) as f64;
                    let total_gib = gib(weights_bytes + kv_bytes + state_bytes + fixed_bytes);
                    println!(
                        "{}: {} blocks ({} DSA-attention, {} GDP-linear), hidden {}, arch nemochonk (MTP depth {})",
                        model.display(),
                        cfg.blocks.len(),
                        cfg.num_dsa_blocks(),
                        cfg.num_gdp_blocks(),
                        cfg.dim,
                        cfg.mtp_depth,
                    );
                    println!(
                        "\n  ctx {} x {} slot(s) @ TP={}\n  weights {:6.2} GiB\n  kv      {:6.2} GiB\n  state   {:6.2} GiB\n  fixed   {:6.2} GiB\n  ------------------\n  total   {:6.2} GiB / card   (GPU heap {:.2} GiB / card)",
                        ctx,
                        slots,
                        tp,
                        gib(weights_bytes),
                        gib(kv_bytes),
                        gib(state_bytes),
                        gib(fixed_bytes),
                        total_gib,
                        heap_gib
                    );
                    if total_gib > heap_gib * 0.96 {
                        println!("  warning: over the soft limit; lower --ctx if load fails");
                    }
                    return Ok(());
                }
                #[cfg(feature = "cuda")]
                if cuda::glimmer_hf::is_glimmer_hf_dir(model) {
                    let ctx = flag("--ctx", 8192) as u32;
                    let slots = flag("--slots", 1) as u32;
                    let tp = flag("--tp", 1).max(1) as u32;
                    let bf16 = args.iter().any(|a| a == "--bf16");
                    let draft = flag_str("--draft");
                    let disable_draft = no_draft || flag_opt("--n-draft") == Some(0);
                    let host = lunatic_local::probe::detect_host();
                    let mut heap_gib = host.budget_per_gpu_gib(tp);
                    if heap_gib <= 1.0 {
                        heap_gib = lunatic_local::budget::LIMIT_GIB;
                    }
                    let (est, b, df_info) = lunatic_local::budget::report_glimmer_hf(
                        model,
                        ctx,
                        slots,
                        tp,
                        kv_q8,
                        bf16,
                        disable_draft,
                        draft.as_deref().map(Path::new),
                        heap_gib,
                    )?;
                    let kv_label = if est.kv_q8 { "FP16 SWA + Q8_0 global" } else { "FP16" };
                    println!(
                        "{}: {} blocks ({} SWA-{}, {} global), hidden {}, arch {} ({})",
                        model.display(),
                        est.n_blocks,
                        est.n_swa,
                        est.n_swa_win,
                        est.n_global,
                        est.hidden,
                        est.arch,
                        if est.is_nvfp4 {
                            "HF NVFP4"
                        } else if bf16 {
                            "HF BF16"
                        } else {
                            "HF BF16->Q8_0"
                        },
                    );
                    if let Some((dp, df_gib)) = &df_info {
                        println!("  dflash2 {} (~{df_gib:.2} GiB incl. KV/scratch)", dp.display());
                    }
                    println!(
                        "\n  ctx {} x {} slot(s) @ TP={} ({kv_label} KV)\n  weights {:6.2} GiB\n  kv      {:6.2} GiB\n  state   {:6.2} GiB\n  fixed   {:6.2} GiB\n  ------------------\n  total   {:6.2} GiB / card   (GPU heap {:.2} GiB / card)",
                        ctx,
                        slots,
                        tp,
                        b.weights_gib,
                        b.kv_gib,
                        b.state_gib,
                        b.fixed_gib,
                        b.total_gib,
                        b.limit_gib
                    );
                    if b.warn {
                        println!("  warning: over the soft limit; lower --ctx or pass --kv-q8 if load fails");
                    }
                    return Ok(());
                }
                #[cfg(feature = "cuda")]
                if cuda::qwen35_hf::is_qwen35_hf_dir(model) {
                    let ctx = flag("--ctx", 8192) as usize;
                    let slots = flag("--slots", 1) as usize;
                    let tp = flag("--tp", 1).max(1) as usize;
                    let bf16 = args.iter().any(|a| a == "--bf16");
                    let est = cuda::qwen35_hf::estimate_hf_budget(model, ctx, slots, tp, bf16)?;
                    let mut heap_gib = lunatic_local::budget::LIMIT_GIB;
                    if let Ok(dev) = cuda::runtime::Device::get(0) {
                        if let Ok(total) = dev.total_mem() {
                            let gib = total as f64 / (1u64 << 30) as f64;
                            if gib > 1.0 {
                                heap_gib = gib;
                            }
                        }
                    }
                    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
                    let total_gib = gib(est.weights_bytes + est.kv_bytes + est.state_bytes + est.fixed_bytes);
                    println!(
                        "{}: {} blocks ({} full-attention, {} linear), hidden {}, arch {} (MTP {})",
                        model.display(),
                        est.n_blocks,
                        est.n_attn,
                        est.n_gdn,
                        est.hidden,
                        est.arch,
                        if est.has_mtp { "yes" } else { "no" },
                    );
                    println!(
                        "\n  ctx {} x {} slot(s) @ TP={}\n  weights {:6.2} GiB\n  kv      {:6.2} GiB\n  state   {:6.2} GiB\n  fixed   {:6.2} GiB\n  ------------------\n  total   {:6.2} GiB / card   (GPU heap {:.2} GiB / card)",
                        ctx,
                        slots,
                        tp,
                        gib(est.weights_bytes),
                        gib(est.kv_bytes),
                        gib(est.state_bytes),
                        gib(est.fixed_bytes),
                        total_gib,
                        heap_gib
                    );
                    if total_gib > heap_gib * 0.96 {
                        println!("  warning: over the soft limit; lower --ctx if load fails");
                    }
                    return Ok(());
                }
            }
            let g = gguf::Gguf::open(model)?;
            if model::pplx_decider::is_pplx_decider_v4_gguf(&g) {
                let ctx = flag("--ctx", 32768) as usize;
                let slots = flag("--slots", 1) as usize;
                anyhow::ensure!(slots == 1, "pplx-decider-v4 supports only 1 slot (got --slots {slots})");
                let cfg = model::pplx_decider::PplxDeciderConfig::from_gguf(&g)?;
                let q = &cfg.qwen35;
                let n_ff = match q.ffn {
                    model::qwen35::Qwen35Ffn::Dense { n_ff } => n_ff,
                    _ => 0,
                };
                let mut gpu_weights = 0u64;
                for t in &g.tensors {
                    if t.name == "token_embd.weight" || t.name == "output.weight" || t.name == "readout.weight" {
                        continue;
                    }
                    gpu_weights += t.nbytes;
                }
                let scratch_gib = 0.375;
                let w_gib = gpu_weights as f64 / (1u64 << 30) as f64;
                let dir = Path::new(model).parent().unwrap_or(Path::new("."));
                let has_mmproj = std::fs::read_dir(dir)
                    .map(|it| {
                        it.filter_map(|e| e.ok()).any(|e| {
                            let n = e.file_name().to_string_lossy().to_string();
                            n.starts_with("mmproj") && n.ends_with(".gguf")
                        })
                    })
                    .unwrap_or(false);
                println!(
                    "pplx-decider-v4 (GGUF): {}\n  layers={} hidden={} ff={} heads={}/{} hd={} ctx_limit={} codes={} temp={:.6} readout={}\n  vision={} (sibling mmproj; max_pixels={})\n  weights={:.2} GiB kv=0.00 GiB scratch={:.2} GiB total={:.2} GiB (at --ctx {})",
                    model.display(),
                    q.n_layer(),
                    q.n_embd,
                    n_ff,
                    q.head_count,
                    q.head_count_kv,
                    q.head_dim,
                    q.ctx_len,
                    cfg.n_codes(),
                    cfg.temperature,
                    if cfg.has_compact_readout { "readout.weight" } else { "output.weight rows" },
                    has_mmproj,
                    cfg.max_pixels,
                    w_gib,
                    scratch_gib,
                    w_gib + scratch_gib,
                    ctx.min(q.ctx_len as usize),
                );
                return Ok(());
            }
            if model::dory2::is_dory2_gguf(&g) {
                let ctx = flag("--ctx", 8192) as usize;
                let slots = flag("--slots", 1) as usize;
                anyhow::ensure!(slots == 1, "Dory 2 supports only 1 slot (got --slots {slots})");
                let quant_cli = flag_str("--quant");
                let cfg = model::dory2::Dory2Config::from_gguf(&g)?;
                let lookup = |k: &str| {
                    if k == "LUNATIC_DORY_QUANT" && quant_cli.is_some() {
                        quant_cli.clone()
                    } else {
                        std::env::var(k).ok()
                    }
                };
                print!("{}", dory2_info(&model.display().to_string(), &cfg, ctx, None, &lookup)?);
                return Ok(());
            }
            let arch = g.meta.get_str("general.architecture").unwrap_or("qwen35");
            if glimmer::matches(&g) {
                let draft = flag_str("--draft");
                let path = draft.as_deref().map(Path::new).filter(|_| !no_draft && flag_opt("--n-draft") != Some(0));
                let tp = flag("--tp", 1).max(1) as u32;
                return glimmer::info(&g, flag("--ctx", 8192), flag("--slots", 1), path, tp);
            }
            let hp = lunatic_local::budget::Hparams::from_model(&g)?;
            let ctx = flag("--ctx", 8192) as u32;
            let slots = flag("--slots", 1) as u32;
            let tp = flag("--tp", 1).max(1) as u32;
            let hidden = g.meta.get_u32(&format!("{arch}.embedding_length")).unwrap_or(0);
            let (limit_gib, is_cuda, apple_family) = {
                #[allow(unused_mut)]
                let mut detected: Option<f64> = None;
                #[allow(unused_mut)]
                let mut cuda_ok = false;
                #[allow(unused_mut)]
                let mut apple_family: Option<u32> = None;
                #[cfg(feature = "cuda")]
                {
                    if let Ok(dev) = cuda::runtime::Device::get(0) {
                        if let Ok(c) = cuda::runtime::Context::primary(&dev) {
                            if let Ok((_, total)) = c.mem_info() {
                                let gib = total as f64 / (1u64 << 30) as f64;
                                if gib > 1.0 {
                                    detected = Some(gib);
                                    cuda_ok = true;
                                }
                            }
                        }
                    }
                }
                #[cfg(feature = "vulkan")]
                if detected.is_none() {
                    if let Ok(gpu) = vk::Gpu::new() {
                        let gib = gpu.device_local_heap_bytes() as f64 / (1u64 << 30) as f64;
                        if gib > 1.0 {
                            detected = Some(gib);
                        }
                        let fam = gpu.apple_family();
                        if fam > 0 {
                            apple_family = Some(fam);
                        }
                    }
                }
                (detected.unwrap_or(lunatic_local::budget::LIMIT_GIB), cuda_ok, apple_family)
            };
            println!(
                "{}: {} blocks ({} full-attention, {} linear), hidden {}, arch {}",
                model.display(),
                g.tensors
                    .iter()
                    .filter(|t| t.name.starts_with("blk."))
                    .filter_map(|t| t.name.split('.').nth(1))
                    .filter_map(|s| s.parse::<u32>().ok())
                    .max()
                    .map(|m| m + 1)
                    .unwrap_or(0),
                hp.full_attn,
                hp.ssm_layers,
                hidden,
                arch,
            );
            let mut b = lunatic_local::budget::report_gguf_tp_backend_with_family(
                &g,
                ctx,
                slots,
                tp,
                limit_gib,
                is_cuda,
                apple_family,
            )?;
            // MTP (default on): an auto-discovered external Qwen3.x donor (`mtp-*.gguf` sibling /
            // `MTP/`) contributes its `blk.{mi}.*` nextn block (not part of the trunk GGUF), and
            // both inline and donor MTP upload a `QWEN35_MTP_VOCAB`-row Q4_K draft LM head copy.
            // Dense `qwen35` only: Vulkan MoE planning enables inline MTP only and disables external
            // donor drafts (`plan_vulkan_moe` -> `plan.draft == false` -> `n_draft = 0`), so a donor
            // found beside a `qwen35moe` trunk is never loaded.
            let q35_cfg = if arch == "qwen35" {
                model::qwen35::Qwen35Config::from_gguf(&g).ok()
            } else {
                None
            };
            let mtp_on = !no_draft && flag_opt("--n-draft") != Some(0);
            let ext_mtp = q35_cfg
                .as_ref()
                .filter(|_| mtp_on)
                .and_then(|c| {
                    (!c.has_mtp_block())
                        .then(|| model::qwen35::external_mtp_footprint(model, c.n_embd))
                        .flatten()
                });
            let mtp_head_bytes = q35_cfg
                .as_ref()
                .filter(|_| mtp_on)
                .filter(|c| c.has_mtp_block() || ext_mtp.is_some())
                .map(|c| {
                    let mtp_vocab = std::env::var("QWEN35_MTP_VOCAB")
                        .ok()
                        .and_then(|v| v.parse::<u32>().ok())
                        .unwrap_or(65_536);
                    if mtp_vocab == 0 || c.n_embd % 256 != 0 {
                        0
                    } else {
                        (mtp_vocab.min(c.vocab_size) as u64) * (c.n_embd as u64) * 9 / 16
                    }
                })
                .unwrap_or(0);
            let mtp_extra = ext_mtp.as_ref().map_or(0, |(_, _, bytes)| *bytes) + mtp_head_bytes;
            if mtp_extra > 0 {
                let gib = mtp_extra as f64 / (1u64 << 30) as f64;
                b.weights_gib += gib;
                b.total_gib += gib;
                b.warn = b.total_gib > limit_gib * lunatic_local::budget::MARGIN;
            }
            println!(
                "\n  ctx {} x {} slot(s) @ TP={} (per-card footprint)\n  weights {:6.2} GiB\n  kv      {:6.2} GiB\n  state   {:6.2} GiB\n  fixed   {:6.2} GiB\n  ------------------\n  total   {:6.2} GiB / card   (GPU heap {:.2} GiB / card)",
                ctx, slots, tp, b.weights_gib, b.kv_gib, b.state_gib, b.fixed_gib, b.total_gib, b.limit_gib
            );
            if let Some((mp, mi, bytes)) = &ext_mtp {
                println!(
                    "  mtp     {} (blk.{mi} nextn block +{:.2} GiB, Q4_K draft head +{:.2} GiB; both included in weights)",
                    mp.display(),
                    *bytes as f64 / (1u64 << 30) as f64,
                    mtp_head_bytes as f64 / (1u64 << 30) as f64
                );
            } else if mtp_head_bytes > 0 {
                println!(
                    "  mtp     inline nextn block; Q4_K draft head +{:.2} GiB included in weights",
                    mtp_head_bytes as f64 / (1u64 << 30) as f64
                );
            }
            if arch == "qwen4exp" && g.meta.get_u32_array("qwen4exp.ple.layers").is_some_and(|v| !v.is_empty()) {
                if !is_cuda && matches!(std::env::var("LUNATIC_PLE_MODE").ok().as_deref(), Some("gpu" | "vram" | "1")) {
                    eprintln!(
                        "warning: --ple-gpu is CUDA-only; this backend keeps the Qwen4 PLE table in host memory and refuses the flag"
                    );
                }
                let ple_note = if b.ple_vram_gib > 0.0 && tp >= 2 {
                    format!("VramSharded across {tp} GPUs, {:.2} GiB/card included in weights", b.ple_vram_gib)
                } else if b.ple_vram_gib > 0.0 {
                    format!("VramFull, {:.2} GiB VRAM included in weights", b.ple_vram_gib)
                } else if is_cuda {
                    "host paged, 0 GiB VRAM (HostPread)".to_string()
                } else {
                    "zero-copy mmap".to_string()
                };
                if g.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
                    println!("  ple     embedded in {} ({ple_note})", model.display());
                } else if let Some(ple_p) = model::qwen4::default_ple_path(model) {
                    println!("  ple     {} ({ple_note})", ple_p.display());
                } else {
                    println!("  warning: standalone Qwen4 PLE table not found next to model (place engram/*.gguf_file or ngram/*.gguf_file in ./, ./engram/, or ./ngram/, or pass --ple <path>)");
                }
            }
            #[cfg(all(target_os = "linux", feature = "vulkan"))]
            if !is_cuda && tp == 1 && matches!(arch, "qwen4exp" | "qwen35moe") {
                let gpu = vk::Gpu::new()?;
                let nd = if no_draft { 0 } else { flag("--n-draft", u64::MAX) as usize };
                if let Some(plan) = serve::plan_vulkan_moe(&g, &gpu, ctx, slots as usize, nd,
                    flag_str("--draft").as_deref().map(Path::new), flag_str("--mmproj").as_deref().map(Path::new),
                    args.iter().any(|a| a == "--no-mmproj"), true, None)? {
                    println!("  {}", plan.summary());
                    return Ok(());
                }
            }
            let no_mmproj = args.iter().any(|a| a == "--no-mmproj");
            if !no_mmproj {
                let mm_path = flag_str("--mmproj")
                    .map(PathBuf::from)
                    .or_else(|| serve::discover_mmproj(model));
                if let Some(mp) = mm_path {
                    let mm_gib = std::fs::metadata(&mp).map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0)).unwrap_or(0.0);
                    if arch == "muse-glimmer" && is_cuda {
                        println!(
                            "  vision  {} (lazy on Rank 0: 0 MiB idle, +1.97 GiB W8A8 default / +3.78 GiB F16 on first image)",
                            mp.display()
                        );
                    } else if arch == "muse-glimmer" {
                        println!(
                            "  vision  {} ({:.2} GiB file; ~1.6 GiB Q8_0 ViT + scratch)",
                            mp.display(),
                            mm_gib
                        );
                    } else {
                        println!(
                            "  vision  {} (lazy: 0 MiB idle, +{:.2} GiB on first image)",
                            mp.display(),
                            mm_gib * 1.15
                        );
                    }
                }
            }
            if b.warn {
                if let Some(sb) = lunatic_local::budget::moe_streaming_budget(&g, &b, is_cuda) {
                    if sb.fits_via_streaming {
                        println!(
                            "  moe-stream: runnable via NVMe expert streaming (pinned trunk {:.2} GiB + KV/state {:.2} GiB <= {:.2} GiB GPU heap; {:.2} GiB routed experts streamed via .moe.qsc + .moe.prof)",
                            sb.pinned_trunk_gib,
                            b.kv_gib + b.state_gib + b.fixed_gib,
                            b.limit_gib,
                            sb.routed_experts_gib
                        );
                    } else {
                        println!("  warning: over the soft limit (even pinned MoE trunk {:.2} GiB + KV exceeds {:.2} GiB GPU heap)", sb.pinned_trunk_gib, b.limit_gib);
                    }
                } else {
                    println!("  warning: over the soft limit; this may still load, but it may not");
                }
            }
        }
        Some("bench") => {
            #[cfg(feature = "vulkan")]
            {
                let model = Path::new(positional.get(1).context("model path required")?);
                let g = gguf::Gguf::open(model)?;
                #[cfg(target_os = "macos")]
                if glimmer::matches(&g) {
                    let n = if no_draft { 0 } else { flag("--n-draft", u64::MAX) as usize };
                    return glimmer::bench(&g, flag("--pp", 512), flag("--n-gen", 64), flag("--iters", 3),
                        flag_str("--draft").as_deref().map(Path::new), n);
                }
                let gpu = vk::Gpu::new()?;
                let align = flag("--align", DEFAULT_SIDECAR_ALIGN);
                #[cfg(target_os = "macos")]
                let sc = model::weight_image::open(&g, &gpu, align, 0)?;
                // Refuses Muse Glimmer, and rebuilds a file whose alignment is below `--align`.
                #[cfg(not(target_os = "macos"))]
                let sc = open_or_build(&g, align)?;
                let iters = flag("--iters", 3) as u32;
                let chunk_gib: u64 = flag("--chunk-gib", 8);
                let mut skipped: Vec<String> = Vec::new();
                let mut total_bytes = 0u64;
                let mut total_composed = 0f64;
                let mut per_fmt: std::collections::BTreeMap<String, (u64, f64)> = Default::default();
                let names: Vec<String> = sc
                    .tensors()
                    .iter()
                    .map(|e| e.name.clone())
                    .filter(|n| n != "token_embd.weight" && !n.contains("nextn"))
                    .collect();
                let mut i = 0usize;
                while i < names.len() {
                    let mut chunk: Vec<kernels::Plan> = Vec::new();
                    let mut bytes = 0u64;
                    while i < names.len() && (chunk.is_empty() || bytes < chunk_gib << 30) {
                        let plan = match kernels::Resident::plan(&sc, &names[i]) {
                            Ok(p) => p,
                            Err(_) => {
                                let e = sc.tensor(&names[i]).unwrap();
                                let n = e.canonical.name().to_string();
                                if !skipped.contains(&n) {
                                    skipped.push(n);
                                }
                                i += 1;
                                continue;
                            }
                        };
                        bytes += plan.bytes;
                        chunk.push(plan);
                        i += 1;
                    }
                    let mut residents = Vec::new();
                    for plan in &chunk {
                        let k = plan.weights_per_row as usize;
                        let x: Vec<f32> = (0..k).map(|j| ((j as f32) * 0.011).sin() * 1.5).collect();
                        let act = kernels::Resident::make_act_k(&gpu, k, &x)?;
                        residents.push((kernels::Resident::upload(&gpu, &sc, plan, &act)?, act));
                    }
                    let items: Vec<(&vk::Pipe, &[u8], u32)> = residents.iter().map(|(r, _)| r.dispatch()).collect();
                    gpu.run_many(&items, 1)?;
                    let composed = gpu.run_many(&items, iters)?;
                    total_composed += composed;
                    total_bytes += bytes;
                    for (r, _) in &residents {
                        r.run(&gpu, 1)?;
                        let secs = r.run(&gpu, iters)?;
                        let e = per_fmt.entry(r.canonical.name().to_string()).or_default();
                        e.0 += r.bytes;
                        e.1 += secs;
                    }
                    drop(residents);
                }
                println!("\ncomposed (chunked one-submission, sequential dispatches):");
                println!(
                    "  {:.2} GB of weights in {:.1} ms  ->  {:.1} GB/s  =  {:.2} tok/s of pure matvec",
                    total_bytes as f64 / 1e9,
                    total_composed * 1e3,
                    total_bytes as f64 / total_composed / 1e9,
                    1.0 / total_composed
                );
                println!("\nper-format (isolated dispatches):");
                for (name, (bytes, secs)) in &per_fmt {
                    println!("  {:<9} {:7.2} GB  {:7.1} GB/s", name, *bytes as f64 / 1e9, *bytes as f64 / secs / 1e9);
                }
                if !skipped.is_empty() {
                    println!("no kernel yet for: {}", skipped.join(", "));
                }
            }
            #[cfg(not(feature = "vulkan"))]
            bail!("`bench` matvec sweep is Vulkan-only; use `perf_inkling --model <ckpt_dir>` for CUDA benchmarks");
        }
        Some("serve") => {
            let model_str = positional.get(1).context("model path required")?;
            let model_path = Path::new(model_str);
            let peer_cli = if args.iter().any(|a| a == "--peer") {
                Some(flag_str("--peer").context("--peer requires <host[:port]>")?)
            } else {
                None
            };
            let peer_raw = peer_cli
                .or_else(|| std::env::var("LUNATIC_PEER").ok().filter(|s| !s.trim().is_empty()));
            let tp_cli = flag_opt("--tp").map(|v| v as usize);
            let tp_env = std::env::var("LUNATIC_TP").ok().and_then(|s| s.parse::<usize>().ok());
            let pp_cli = flag_opt("--pp").map(|v| v as usize);
            let pp_env = std::env::var("LUNATIC_PP").ok().and_then(|s| s.parse::<usize>().ok());
            let (tp, _pp_resolved, peer) = lunatic_local::resolve_serve_peer_tp_pp(
                peer_raw.as_deref(),
                tp_cli,
                tp_env,
                pp_cli,
                pp_env,
            )?;
            if let Some(ref p) = peer {
                anyhow::ensure!(
                    !args.iter().any(|a| a == "--cpu"),
                    "--peer requires CUDA GPUs and cannot be combined with --cpu"
                );
                let slots_check = flag_opt("--slots")
                    .or_else(|| {
                        std::env::var("LUNATIC_SLOTS")
                            .ok()
                            .and_then(|s| s.parse::<u64>().ok())
                    })
                    .unwrap_or(1);
                anyhow::ensure!(
                    slots_check == 1,
                    "--peer cluster TP=2 requires --slots 1 (got --slots {slots_check})"
                );
                #[cfg(feature = "cuda")]
                {
                    let _ = cuda::cluster::PeerSpec::parse(p)?;
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = p;
                    anyhow::bail!("--peer cluster TP=2 requires a CUDA build (--features cuda)");
                }
            }
            let host_str = flag_str("--host").unwrap_or_else(|| "127.0.0.1".to_string());
            let host_ip: std::net::IpAddr = host_str
                .parse()
                .with_context(|| format!("invalid --host IP address '{host_str}'"))?;
            let port = flag("--port", 8080);
            let bind_addr = std::net::SocketAddr::new(host_ip, port as u16);
            let served_model_name = flag_str("--served-model-name")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            // `--kv-snapshot <file>` (or `off`), else `LUNATIC_KV_SNAPSHOT_DIR/<model id>.kv`
            // (proxy children inherit the env var).
            if let Some(p) = flag_str("--kv-snapshot") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", if lunatic_local::kv_snapshot_disabled(&p) { "" } else { &p }) };
            } else if std::env::var("LUNATIC_KV_SNAPSHOT").map_or(true, |v| v.is_empty()) {
                let derived = std::env::var("LUNATIC_KV_SNAPSHOT_DIR").ok().filter(|d| !d.trim().is_empty()).map(|d| {
                    let name = served_model_name.clone().unwrap_or_else(|| {
                        model_path.file_stem().map_or_else(|| "model".into(), |s| s.to_string_lossy().into_owned())
                    });
                    lunatic_local::kv_snapshot_file(Path::new(&d), &name).to_string_lossy().into_owned()
                });
                if let Some(p) = derived {
                    // FIXME: Audit that the environment access only happens in single-threaded code.
                    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", p) };
                }
            }
            let diarizer_dir = flag_str("--diarizer");
            let speaker_model_dir = flag_str("--speaker-model");
            #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
            {
                let quant_opt = flag_str("--quant");
                let device = flag_str("--device");
                let info = lunatic_asr::inspect_model(model_path)?;
                if let Some(d) = &diarizer_dir {
                    check_diarizer(model_path, info.as_ref(), Path::new(d), device.as_deref());
                }
                if let Some(d) = &speaker_model_dir {
                    check_speaker_model(diarizer_dir.as_deref(), Path::new(d));
                }
                if let Some(info) = info {
                    anyhow::ensure!(
                        peer.is_none(),
                        "--peer is only supported for CUDA TP=2 LLM models, not ASR checkpoints"
                    );
                    let mode = flag_str("--mode").unwrap_or_else(|| "verbatim".into());
                    let max_tokens = flag("--max-tokens", 448) as usize;
                    let vad_flag = args.iter().any(|a| a == "--vad");
                    let no_vad_flag = args.iter().any(|a| a == "--no-vad");
                    let vad_model = flag_str("--vad-model");
                    let vad_opts = lunatic_local::asr::parse_vad_options(&args)?;
                    let whisper_filter = lunatic_local::asr::parse_whisper_filter_options(&args)?;
                    let diar_device = match lunatic_local::asr::parse_device_arg(device.as_deref())? {
                        lunatic_local::asr::AsrDeviceArg::Gpu(n) => Some(n),
                        _ => None,
                    };
                    serve::http::watch_proxy_parent()?;
                    let (vad_m, vad_default) = lunatic_local::asr::load_vad(
                        model_path,
                        info.family,
                        vad_flag,
                        no_vad_flag,
                        vad_model.as_deref(),
                    )?;
                    let vad_cfg = lunatic_local::asr_http::VadConfig {
                        model: vad_m,
                        default_enabled: vad_default,
                        default_skip_internal_vad: no_vad_flag,
                        default_options: vad_opts,
                        default_whisper_filter: whisper_filter,
                    };
                    let engine = lunatic_local::asr::load_engine(model_path, quant_opt.as_deref(), device.as_deref())?;
                    let speaker = match &speaker_model_dir {
                        Some(d) => Some(std::sync::Arc::new(lunatic_asr::voice_id::load_speaker_engine(Path::new(d), device.as_deref())?)),
                        None => None,
                    };
                    let name = served_model_name.unwrap_or(info.name);
                    let diar = lunatic_local::asr_http::load_diar_slot(diarizer_dir.as_deref().map(Path::new), diar_device)?;
                    return lunatic_local::asr_http::serve_asr_http(bind_addr, name, engine, diar, speaker, vad_cfg, mode, max_tokens);
                }
            }
            if diarizer_dir.is_some() {
                eprintln!("--diarizer needs an ASR checkpoint directory (Cohere Transcribe 2.0 or Nemotron 3.5 ASR)");
                std::process::exit(2);
            }
            if speaker_model_dir.is_some() {
                eprintln!("--speaker-model needs an ASR checkpoint directory with --diarizer (use `serve <spk_dir>` for standalone Voice ID)");
                std::process::exit(2);
            }
            #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
            {
                let quant_opt = flag_str("--quant");
                if let Some(info) = lunatic_tts::inspect_model(model_path)? {
                    anyhow::ensure!(
                        peer.is_none(),
                        "--peer is only supported for CUDA TP=2 LLM models, not TTS checkpoints"
                    );
                    let dev_raw = flag_str("--device");
                    let use_cpu = args.iter().any(|a| a == "--cpu")
                        || dev_raw.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("cpu"));
                    serve::http::watch_proxy_parent()?;
                    let engine = if use_cpu {
                        lunatic_tts::TtsEngine::load_cpu(model_path)?
                    } else {
                        let device = dev_raw
                            .as_deref()
                            .map(|s| s.parse::<usize>().with_context(|| format!("invalid --device '{s}'")))
                            .transpose()?;
                        lunatic_tts::TtsEngine::load(model_path, quant_opt.as_deref(), device)?
                    };
                    let name = served_model_name.unwrap_or(info.name);
                    return lunatic_local::tts_http::serve_tts_http(bind_addr, name, engine);
                }
            }
            #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
            {
                if let Some(info) = lunatic_asr::inspect_speaker_model(model_path)? {
                    anyhow::ensure!(
                        peer.is_none(),
                        "--peer is only supported for CUDA TP=2 LLM models, not Voice ID checkpoints"
                    );
                    serve::http::watch_proxy_parent()?;
                    let engine = lunatic_asr::voice_id::load_speaker_engine(model_path, flag_str("--device").as_deref())?;
                    let vad = match flag_str("--vad-model") {
                        Some(p) => Some(lunatic_asr::SileroVad::load(Path::new(&p))?),
                        None => None,
                    };
                    let name = served_model_name.unwrap_or(info.name);
                    return lunatic_local::voice_http::serve_voice_http(bind_addr, name, engine, vad);
                }
            }
            let default_effort = flag_str("--reasoning-effort");
            // Temperature for requests that omit `temperature` (OpenAI / Anthropic default to 1).
            // `--default-temperature 0` keeps the old greedy-when-omitted behaviour.
            let default_temperature: f32 = if args.iter().any(|a| a == "--default-temperature") {
                let s = flag_str("--default-temperature").context("--default-temperature requires a number")?;
                s.parse()
                    .ok()
                    .filter(|t: &f32| t.is_finite() && *t >= 0.0)
                    .with_context(|| format!("invalid value '{s}' for --default-temperature"))?
            } else {
                serve::http::DEFAULT_TEMPERATURE
            };
            if let Some(q) = flag_str("--quant") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_DORY_QUANT", &q) };
                unsafe { std::env::set_var("LUNATIC_PPLX_QUANT", &q) };
                unsafe { std::env::set_var("LUNATIC_NEMOTRON_DECISION_QUANT", &q) };
                if q.eq_ignore_ascii_case("q8") || q.eq_ignore_ascii_case("q8_0") {
                    unsafe { std::env::set_var("LUNATIC_GLM5_DENSE_Q8", "1") };
                }
            }
            let ctx_explicit = flag_opt("--ctx").is_some();
            let default_ctx = if ctx_explicit {
                if model_path.is_dir() { 32_768 } else { 2048 }
            } else {
                decision_default_ctx(model_path, bf16)?
                    .unwrap_or(if model_path.is_dir() { 32_768 } else { 2048 })
            };
            let ctx = flag("--ctx", default_ctx);
            let chunk = flag_opt("--chunk").map(|c| c as usize);
            if let Some(pp) = flag_opt("--pp") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_PP", pp.to_string()) };
            }
            let devices_spec = flag_str("--devices").or_else(|| std::env::var("LUNATIC_DEVICES").ok());
            if let Some(sl) = flag_opt("--slots") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_SLOTS", sl.to_string()) };
            }
            if let Some(sm) = flag_str("--spec-margin") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("INK_SPEC_MARGIN", sm) };
            }
            if let Some(mp) = flag_opt("--max-pixels") {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_MAX_PIXELS", mp.to_string()) };
            }
            let locate_dir = flag_str("--locate");
            let no_locate = args.iter().any(|a| a == "--no-locate");
            anyhow::ensure!(
                !(locate_dir.is_some() && no_locate),
                "cannot pass both --locate and --no-locate"
            );
            if no_locate {
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_LOCATE_DIR", "off") };
            } else if let Some(ref ld) = locate_dir {
                anyhow::ensure!(
                    model::pplx_locate::is_locate_adapter_dir(Path::new(ld)),
                    "--locate path '{ld}' is not a valid pplx-decider-locate-span-v1 directory"
                );
                // FIXME: Audit that the environment access only happens in single-threaded code.
                unsafe { std::env::set_var("LUNATIC_LOCATE_DIR", ld) };
            }
            let draft = flag_str("--draft");
            let mmproj = flag_str("--mmproj");
            let no_mmproj = args.iter().any(|a| a == "--no-mmproj");
            let n_draft_opt = flag_opt("--n-draft").map(|v| v as usize);
            let n_draft = if no_draft { 0 } else { n_draft_opt.unwrap_or(usize::MAX) };
            let slots_cli = flag_opt("--slots")
                .or_else(|| std::env::var("LUNATIC_SLOTS").ok().and_then(|s| s.parse::<u64>().ok()))
                .unwrap_or(1);
            if model_path.join("neutrino-2-mac.weights").is_file() {
                let cuda_ok = cfg!(feature = "cuda");
                let metal_ok = cfg!(all(target_os = "macos", feature = "vulkan"));
                anyhow::ensure!(
                    cuda_ok || metal_ok,
                    "Neutrino-2 weights require the CUDA or Metal backend"
                );
                anyhow::ensure!(slots_cli == 1 && !kv_fp8 && !kv_q8 && !kv_bf16 && !bf16,
                    "Neutrino-2 supports one slot and FP16 KV");
                anyhow::ensure!(
                    (1..=131_072).contains(&ctx),
                    "invalid Neutrino-2 context {ctx}"
                );
                anyhow::ensure!(n_draft_opt.unwrap_or(0) == 0 || no_draft,
                    "Neutrino-2 chooses draft length automatically. Use --draft FILE or --no-draft");
                if cuda_ok && !metal_ok {
                    anyhow::ensure!(
                        tp == 1 || tp == 2,
                        "Neutrino-2 CUDA supports --tp 1 or --tp 2 (got --tp {tp})"
                    );
                } else if metal_ok && !cuda_ok {
                    anyhow::ensure!(tp == 1, "Neutrino-2 Metal supports one GPU (got --tp {tp})");
                } else if cuda_ok {
                    anyhow::ensure!(tp == 1 || tp == 2, "Neutrino-2 supports --tp 1 or --tp 2 (got --tp {tp})");
                }
            }
            serve::http::watch_proxy_parent()?;
            let mut engine = {
                #[cfg(feature = "cuda")]
                if model_path.is_dir() && cuda::glimmer_hf::is_glimmer_hf_dir(model_path) {
                    anyhow::ensure!(
                        !kv_fp8 && !kv_bf16,
                        "Glimmer supports FP16 or --kv-q8 KV (pass --bf16 only for HF BF16 import)"
                    );
                    anyhow::ensure!(
                        (1..=64).contains(&slots_cli) && (slots_cli == 1 || tp == 1),
                        "Muse Glimmer CUDA supports --slots 1..=64 on TP=1 (--tp 1); got --slots {slots_cli} --tp {tp}"
                    );
                }
                if !model_path.is_dir() {
                    let g = gguf::Gguf::open(model_path)?;
                    if glimmer::matches(&g) {
                        anyhow::ensure!(
                            !kv_fp8 && !kv_bf16,
                            "Glimmer supports FP16 or --kv-q8 KV (pass --bf16 only for HF BF16 import)"
                        );
                        let path = draft
                            .as_deref()
                            .map(Path::new)
                            .filter(|p| n_draft != 0 && p.is_file());
                        glimmer::info(&g, ctx, slots_cli, path, tp as u32)?;
                    } else {
                        // Fail before the sidecar pass for layouts only CUDA loads (old-format Inkling),
                        // unless this process will actually dispatch the GGUF to CUDA. Mirrors
                        // `prefer_cuda` in `serve::Engine::open_with_all_opts` so `vulkan,cuda`
                        // builds running on Vulkan still reject the old layout up front.
                        let cuda_loads = {
                            #[cfg(feature = "cuda")]
                            {
                                !cfg!(feature = "vulkan") || tp > 1 || cuda::runtime::has_cuda_gpu()
                            }
                            #[cfg(not(feature = "cuda"))]
                            {
                                false
                            }
                        };
                        if !cuda_loads {
                            if let Some(arch) = g.meta.get_str("general.architecture") {
                                model::config::ensure_loadable_arch(arch)?;
                            }
                        }
                        // On macOS Metal the engine itself opens or builds the weights, maybe without a file.
                        #[cfg(all(feature = "vulkan", target_os = "macos"))]
                        let skip_v1 = true;
                        #[cfg(not(all(feature = "vulkan", target_os = "macos")))]
                        let skip_v1 = {
                            #[cfg(any(feature = "cuda", feature = "vulkan"))]
                            let arch = g.meta.get_str("general.architecture").unwrap_or("");
                            #[cfg(any(feature = "cuda", feature = "vulkan"))]
                            let sl = flag("--slots", 1);
                            #[cfg(feature = "cuda")]
                            let cuda_stream = cuda_loads
                                && tp == 1
                                && matches!(arch, "qwen4exp" | "qwen35moe")
                                && {
                                    let vram = cuda::runtime::min_device_total_vram_bytes(
                                        1,
                                        devices_spec.as_deref(),
                                    ) as u64;
                                    cuda::moe_stream::should_stream_moe_gguf(
                                        &g,
                                        vram,
                                        ctx.saturating_mul(sl).saturating_mul(16_384),
                                    )
                                };
                            #[cfg(not(feature = "cuda"))]
                            let cuda_stream = false;
                            #[cfg(feature = "vulkan")]
                            let vk_stream = !cuda_loads && {
                                let gpu = vk::Gpu::new().ok();
                                let deferred = gpu.as_ref().is_some_and(|d| d.is_integrated());
                                #[cfg(feature = "cuda")]
                                let deferred = deferred && !cuda::runtime::has_cuda_gpu();
                                let ws = gpu.as_ref().map_or(0, |d| d.device_local_heap_bytes());
                                matches!(arch, "qwen4exp" | "qwen35moe")
                                    && tp == 1
                                    && (deferred
                                        || model::moe_stream::should_stream_moe_gguf(
                                            &g,
                                            ws,
                                            ctx.saturating_mul(sl).saturating_mul(16_384),
                                        ))
                            };
                            #[cfg(not(feature = "vulkan"))]
                            let vk_stream = false;
                            cuda_stream || vk_stream
                        };
                        if !skip_v1 {
                            open_or_build(&g, DEFAULT_SIDECAR_ALIGN)?;
                        }
                    }
                }
                serve::Engine::open_with_cluster_opts(
                    model_path,
                    draft.as_deref().map(Path::new),
                    n_draft,
                    ctx as u32,
                    chunk,
                    bf16,
                    kv_bf16,
                    kv_fp8,
                    tp,
                    devices_spec.as_deref(),
                    mmproj.as_deref().map(Path::new),
                    no_mmproj,
                    peer.as_deref(),
                )?
            };
            if let Some(name) = served_model_name {
                engine.model_name = name;
            }
            let summary = engine.backend_summary();
            let has_vision = engine.supports_vision();
            let engine = std::sync::Arc::new(std::sync::Mutex::new(engine));
            println!(
                "serving on {bind_addr} (ctx {ctx}, {summary}{}; /v1/completions, /v1/chat/completions, /v1/responses, /v1/messages, /v1/messages/count_tokens, /v1/decisions, /v1/systemone)",
                if has_vision { ", vision=mmproj" } else { "" },
            );
            tokio_main(bind_addr, default_effort, default_temperature, engine)?;
        }
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
        Some("transcribe") => {
            use lunatic_local::asr_http::run_stdin_jsonl;
            let model_dir = Path::new(positional.get(1).context("model directory required")?);
            let lang = flag_str("--lang");
            let mode = flag_str("--mode").unwrap_or_else(|| "verbatim".into());
            let task = lunatic_asr::Task::from_str(&flag_str("--task").unwrap_or_else(|| "transcribe".into()))?;
            let quant_opt = flag_str("--quant");
            let max_tokens = flag("--max-tokens", 448) as usize;
            let device = flag_str("--device");
            let stdin_jsonl = args.iter().any(|a| a == "--stdin-jsonl");
            let vad_flag = args.iter().any(|a| a == "--vad");
            let no_vad_flag = args.iter().any(|a| a == "--no-vad");
            let vad_model = flag_str("--vad-model");
            let vad_opts = lunatic_local::asr::parse_vad_options(&args)?;
            let whisper_filter = lunatic_local::asr::parse_whisper_filter_options(&args)?;
            let diarizer_dir = flag_str("--diarizer");
            let min_speaker_s = flag_str("--min-speaker-s");
            let response_format = flag_str("--response-format");
            let speaker_model_dir = flag_str("--speaker-model");
            let identify_speakers = args.iter().any(|a| a == "--identify-speakers");
            let return_speaker_embeddings = args.iter().any(|a| a == "--return-speaker-embeddings");
            let candidates_path = flag_str("--candidates");
            let accept_threshold = flag_str("--threshold");
            let ambiguity_margin = flag_str("--margin");
            let min_speech_ms = flag_str("--min-speech-ms");
            let has_overrides =
                accept_threshold.is_some() || ambiguity_margin.is_some() || min_speech_ms.is_some();
            let voice_flags = speaker_model_dir.is_some()
                || identify_speakers
                || return_speaker_embeddings
                || candidates_path.is_some()
                || has_overrides;
            let model_info = lunatic_asr::inspect_model(model_dir)?;
            let mut diar_opts = lunatic_asr::DiarOptions::default();
            if let Some(d) = &diarizer_dir {
                check_diarizer(model_dir, model_info.as_ref(), Path::new(d), device.as_deref());
                let refusal = if stdin_jsonl {
                    Some("--diarizer does not work with --stdin-jsonl".to_string())
                } else {
                    response_format
                        .as_deref()
                        .filter(|f| !matches!(*f, "text" | "verbose_json" | "diarized_json"))
                        .map(|f| format!("--response-format must be text, verbose_json or diarized_json, got '{f}'"))
                };
                if let Some(msg) = refusal {
                    eprintln!("{msg}");
                    std::process::exit(2);
                }
                if let Some(v) = min_speaker_s.as_deref() {
                    match lunatic_local::asr_http::parse_min_speaker_s(v) {
                        Ok(s) => diar_opts.min_speaker_s = s,
                        Err(e) => {
                            eprintln!("{}", e.replacen("min_speaker_s", "--min-speaker-s", 1));
                            std::process::exit(2);
                        }
                    }
                }
            } else if min_speaker_s.is_some() {
                eprintln!("--min-speaker-s needs --diarizer");
                std::process::exit(2);
            } else if let Some(f) = response_format.as_deref().filter(|f| *f != "text") {
                eprintln!("--response-format {f} needs --diarizer");
                std::process::exit(2);
            }
            let mut voice: Option<lunatic_local::diar::DiarVoiceId> = None;
            if voice_flags {
                let refuse = |msg: &str| -> ! {
                    eprintln!("{msg}");
                    std::process::exit(2)
                };
                let Some(dir) = speaker_model_dir.as_deref() else {
                    refuse("--speaker-model <spk_dir> is required for Voice ID options");
                };
                if stdin_jsonl {
                    refuse("Voice ID options do not work with --stdin-jsonl");
                }
                if diarizer_dir.is_none() {
                    refuse("Voice ID options need --diarizer");
                }
                if !identify_speakers && !return_speaker_embeddings {
                    refuse("--speaker-model needs --identify-speakers or --return-speaker-embeddings");
                }
                if candidates_path.is_some() && !identify_speakers {
                    refuse("--candidates requires --identify-speakers");
                }
                if has_overrides && !identify_speakers {
                    refuse("--threshold, --margin and --min-speech-ms require --identify-speakers");
                }
                if identify_speakers && candidates_path.is_none() {
                    refuse("--identify-speakers requires --candidates <file.json>");
                }
                if !matches!(response_format.as_deref(), Some("diarized_json" | "verbose_json")) {
                    refuse("Voice ID options need --response-format diarized_json or verbose_json");
                }
                check_speaker_model(diarizer_dir.as_deref(), Path::new(dir));
                let voice_args = lunatic_local::diar::DiarVoiceIdArgs {
                    speaker_model: Some(dir),
                    candidates: candidates_path.as_deref(),
                    identify_speakers,
                    return_speaker_embeddings,
                    accept_threshold: accept_threshold.as_deref(),
                    ambiguity_margin: ambiguity_margin.as_deref(),
                    min_speech_ms: min_speech_ms.as_deref(),
                };
                voice = Some(lunatic_local::diar::load_voice_id(&voice_args, Path::new(dir))?);
            }
            let diar_device = match lunatic_local::asr::parse_device_arg(device.as_deref())? {
                lunatic_local::asr::AsrDeviceArg::Gpu(n) => Some(n),
                _ => None,
            };
            let mut engine = lunatic_local::asr::load_engine(model_dir, quant_opt.as_deref(), device.as_deref())?;
            let (vad_m, vad_default) = lunatic_local::asr::load_vad(
                model_dir,
                engine.info().family,
                vad_flag,
                no_vad_flag,
                vad_model.as_deref(),
            )?;
            let vad_cfg = lunatic_local::asr_http::VadConfig {
                model: vad_m,
                default_enabled: vad_default,
                default_skip_internal_vad: no_vad_flag,
                default_options: vad_opts,
                default_whisper_filter: whisper_filter,
            };
            let mut diar = lunatic_local::asr_http::load_diar_slot(diarizer_dir.as_deref().map(Path::new), diar_device)?;
            if stdin_jsonl {
                run_stdin_jsonl(&mut engine, &vad_cfg, lang.as_deref(), &mode, max_tokens)?;
            } else {
                let wav_path = Path::new(positional.get(2).context("WAV audio path required (or pass --stdin-jsonl)")?);
                let (pcm, _) = model::cohere_audio::load_wav_16k_mono(wav_path)?;
                let (text, tm) = if vad_cfg.default_enabled {
                    let filtered = vad_cfg.model.as_ref().unwrap().filter_speech(&pcm, &vad_cfg.default_options);
                    if !filtered.speech_detected() {
                        (String::new(), filtered.silent_timing())
                    } else {
                        let (text, mut tm) = engine.transcribe(&filtered.speech_pcm, &lunatic_asr::TranscribeOptions {
                            language: lang.clone(),
                            task,
                            mode,
                            max_tokens,
                            whisper_filter: vad_cfg.default_whisper_filter,
                            skip_vad: vad_cfg.default_skip_internal_vad,
                            ..Default::default()
                        })?;
                        filtered.remap_timing(&text, &mut tm);
                        (text, tm)
                    }
                } else {
                    engine.transcribe(&pcm, &lunatic_asr::TranscribeOptions {
                        language: lang.clone(),
                        task,
                        mode,
                        max_tokens,
                        whisper_filter: vad_cfg.default_whisper_filter,
                        skip_vad: vad_cfg.default_skip_internal_vad,
                        ..Default::default()
                    })?
                };
                let vad_str = if tm.vad_ms > 0.0 { format!(" vad={:.2}ms", tm.vad_ms) } else { String::new() };
                eprintln!(
                    "transcribed {:.2}s in {:.2} ms ({:.1}x RT |{vad_str} mel={:.2}ms enc={:.2}ms dec={:.2}ms {}toks)",
                    tm.audio_s, tm.total_ms, tm.rtfx(), tm.mel_ms, tm.enc_ms, tm.dec_ms, tm.n_tokens
                );
                if diarizer_dir.is_some() {
                    // Diarise the same decoded PCM the ASR engine transcribed.
                    let r = lunatic_local::asr_http::run_diar(&mut diar, &pcm, &diar_opts)?;
                    eprintln!("{}", lunatic_local::diar::timing_line(&r));
                    let l = lunatic_local::diar_format::label_words(&text, &tm, &r);
                    let attr = match &voice {
                        Some(v) => Some(
                            lunatic_asr::voice_id::attribute_diarized_speakers(
                                &pcm,
                                &r,
                                &v.engine,
                                v.candidates.as_deref(),
                                v.operating_point.as_ref(),
                                v.return_speaker_embeddings,
                            )
                            .map_err(|e| anyhow::anyhow!("{e}"))?,
                        ),
                        None => None,
                    };
                    match response_format.as_deref().unwrap_or("text") {
                        "diarized_json" => println!(
                            "{}",
                            lunatic_local::diar_format::format_diarized_json_with_voice_id(&text, &tm, &l, attr.as_ref())
                        ),
                        "verbose_json" => {
                            let leading_space_words = matches!(
                                std::env::var("LUNATIC_ASR_LEADING_SPACE_WORDS").ok().as_deref(),
                                Some("1" | "true" | "TRUE" | "yes")
                            );
                            println!(
                                "{}",
                                lunatic_local::diar_format::format_verbose_json_diarized_with_voice_id(
                                    &text, &tm, lang.as_deref(), task, leading_space_words, &l, attr.as_ref()
                                )
                            );
                        }
                        _ => println!("{}", lunatic_local::diar_format::format_speaker_text(&l)),
                    }
                } else {
                    println!("{text}");
                }
            }
        }
        #[cfg(any(feature = "cuda", feature = "vulkan"))]
        Some("diarize") => {
            let model_dir = Path::new(positional.get(1).context("diarizer model directory required")?);
            let audio = Path::new(positional.get(2).context("audio path required")?);
            let format = flag_str("--format").unwrap_or_else(|| "rttm".into());
            let threshold = flag_str("--threshold");
            let min_speaker_s = flag_str("--min-speaker-s");
            let speaker_model = flag_str("--speaker-model");
            let candidates = flag_str("--candidates");
            let accept_threshold = flag_str("--accept-threshold");
            let ambiguity_margin = flag_str("--margin");
            let min_speech_ms = flag_str("--min-speech-ms");
            let identify_speakers = args.iter().any(|a| a == "--identify-speakers");
            let return_speaker_embeddings = args.iter().any(|a| a == "--return-speaker-embeddings");
            let voice_flags = speaker_model.is_some()
                || identify_speakers
                || return_speaker_embeddings
                || candidates.is_some()
                || accept_threshold.is_some()
                || ambiguity_margin.is_some()
                || min_speech_ms.is_some();
            let voice_args = lunatic_local::diar::DiarVoiceIdArgs {
                speaker_model: speaker_model.as_deref(),
                candidates: candidates.as_deref(),
                identify_speakers,
                return_speaker_embeddings,
                accept_threshold: accept_threshold.as_deref(),
                ambiguity_margin: ambiguity_margin.as_deref(),
                min_speech_ms: min_speech_ms.as_deref(),
            };
            let voice = voice_flags.then_some(&voice_args);
            let opts = lunatic_local::diar::check_args(
                model_dir,
                &format,
                threshold.as_deref(),
                min_speaker_s.as_deref(),
                voice,
            )
            .unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(2)
            });
            let device = lunatic_local::diar::parse_diar_device(flag_str("--device").as_deref()).unwrap_or_else(|msg| {
                eprintln!("{msg}");
                std::process::exit(2)
            });
            let probs_out = flag_str("--probs-out");
            lunatic_local::diar::run(model_dir, audio, &format, &opts, probs_out.as_deref().map(Path::new), device, voice)?;
        }
        #[cfg(not(any(feature = "cuda", feature = "vulkan")))]
        Some("diarize") => {
            eprintln!("diarize needs Apple Silicon Metal, AMD RDNA/Intel Arc Vulkan or NVIDIA CUDA");
            std::process::exit(2);
        }
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
        Some("embed-voice") => {
            let model_dir = Path::new(positional.get(1).context("speaker model directory required")?);
            let audio = Path::new(positional.get(2).context("audio path required")?);
            let engine = lunatic_asr::voice_id::load_speaker_engine(model_dir, flag_str("--device").as_deref())?;
            let vad = match flag_str("--vad-model") {
                Some(p) => Some(lunatic_asr::SileroVad::load(Path::new(&p))?),
                None => None,
            };
            let (pcm, _) = model::cohere_audio::load_wav_16k_mono(audio)?;
            let emb = engine
                .embed_pcm(&pcm, lunatic_asr::SAMPLE_RATE, vad.as_ref())
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let min_speech_ms = lunatic_asr::voice_id::MIN_EMBED_SPEECH_MS;
            if emb.speech_ms < min_speech_ms {
                anyhow::bail!(
                    "insufficient_speech: audio contains {} ms of speech; at least {min_speech_ms} ms is required to embed",
                    emb.speech_ms
                );
            }
            if args.iter().any(|a| a == "--json") {
                println!(
                    "{}",
                    serde_json::json!({
                        "object": "audio.embedding",
                        "model_key": emb.model_key,
                        "dimension": emb.dimension,
                        "embedding": emb.vector,
                        "duration_ms": emb.duration_ms,
                        "speech_ms": emb.speech_ms,
                    })
                );
            } else {
                println!(
                    "{} dim={} duration_ms={} speech_ms={}",
                    emb.model_key, emb.dimension, emb.duration_ms, emb.speech_ms
                );
                println!("{}", serde_json::to_string(&emb.vector)?);
            }
        }
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
        Some("identify-voice") => {
            let model_dir = Path::new(positional.get(1).context("speaker model directory required")?);
            let audio = Path::new(positional.get(2).context("audio path required")?);
            let candidates_path = flag_str("--candidates").context("--candidates <file.json> is required")?;
            let engine = lunatic_asr::voice_id::load_speaker_engine(model_dir, flag_str("--device").as_deref())?;
            let info = engine.info().clone();
            let overrides = lunatic_local::voice_http::parse_match_overrides(
                flag_str("--threshold").as_deref(),
                flag_str("--margin").as_deref(),
                flag_str("--min-speech-ms").as_deref(),
            )
            .map_err(|e| anyhow::anyhow!("{e}"))?;
            let op = lunatic_asr::voice_id::resolve_operating_point(info.operating_point.as_ref(), &overrides)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let raw = std::fs::read_to_string(&candidates_path)
                .with_context(|| format!("read {candidates_path}"))?;
            let candidates = lunatic_asr::voice_id::validate_candidates_json(&raw, &info.model_key, info.dimension)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let vad = match flag_str("--vad-model") {
                Some(p) => Some(lunatic_asr::SileroVad::load(Path::new(&p))?),
                None => None,
            };
            let (pcm, _) = model::cohere_audio::load_wav_16k_mono(audio)?;
            let emb = engine
                .embed_pcm(&pcm, lunatic_asr::SAMPLE_RATE, vad.as_ref())
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let result = lunatic_asr::SpeakerRecognizer::match_embedding(&emb, &candidates, &op)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            if args.iter().any(|a| a == "--json") {
                println!(
                    "{}",
                    serde_json::json!({
                        "status": result.outcome.as_str(),
                        "voiceprint_id": result.voiceprint_id,
                        "name": result.name,
                        "speech_ms": result.speech_ms,
                    })
                );
            } else {
                let id = result.voiceprint_id.as_deref().map(|v| format!(" voiceprint_id={v}")).unwrap_or_default();
                let name = result.name.as_deref().map(|v| format!(" name={v}")).unwrap_or_default();
                println!("{} speech_ms={}{id}{name}", result.outcome.as_str(), result.speech_ms);
            }
        }
        #[cfg(any(feature = "cuda", feature = "vulkan", feature = "cpu"))]
        Some("speak") => {
            use lunatic_local::tts_http::{run_tts_stdin_jsonl, JsonlDefaults};
            fn parse_flag<T: std::str::FromStr>(val: Option<String>, name: &str, default: T) -> Result<T> {
                match val {
                    None => Ok(default),
                    Some(s) => s
                        .parse::<T>()
                        .map_err(|_| anyhow::anyhow!("invalid value '{s}' for {name}")),
                }
            }
            let model_dir = Path::new(positional.get(1).context("TTS model directory required")?);
            let lang = flag_str("--lang").unwrap_or_else(|| "auto".into());
            let voice = flag_str("--voice");
            let instruct = flag_str("--instruct");
            let ref_audio_path = flag_str("--ref-audio");
            let quant_opt = flag_str("--quant");
            let max_tokens_opt: Option<usize> = flag_str("--max-tokens")
                .map(|s| s.parse::<usize>().map_err(|_| anyhow::anyhow!("invalid value '{s}' for --max-tokens")))
                .transpose()?;
            let chunk_frames: usize = parse_flag(flag_str("--chunk-frames"), "--chunk-frames", 4)?;
            let seed: u64 = parse_flag(flag_str("--seed"), "--seed", 42)?;
            let temperature: f32 = parse_flag(flag_str("--temp"), "--temp", 0.6)?;
            let top_k: usize = parse_flag(flag_str("--top-k"), "--top-k", 25)?;
            let top_p: f32 = parse_flag(flag_str("--top-p"), "--top-p", 0.9)?;
            let rep_penalty: f32 = parse_flag(flag_str("--rep-penalty"), "--rep-penalty", 1.5)?;
            let tone = flag_str("--tone");
            let schedule = flag_str("--schedule");
            let steps: Option<usize> = flag_str("--steps")
                .map(|s| s.parse::<usize>().map_err(|_| anyhow::anyhow!("invalid value '{s}' for --steps")))
                .transpose()?;
            let best_of: Option<usize> = flag_str("--best-of")
                .map(|s| s.parse::<usize>().map_err(|_| anyhow::anyhow!("invalid value '{s}' for --best-of")))
                .transpose()?;
            let dev_raw = flag_str("--device");
            let use_cpu = args.iter().any(|a| a == "--cpu")
                || dev_raw.as_deref().is_some_and(|s| s.eq_ignore_ascii_case("cpu"));

            let mut engine = if use_cpu {
                lunatic_tts::TtsEngine::load_cpu(model_dir)?
            } else {
                let device = dev_raw
                    .as_deref()
                    .map(|s| s.parse::<usize>().with_context(|| format!("invalid --device '{s}'")))
                    .transpose()?;
                lunatic_tts::TtsEngine::load(model_dir, quant_opt.as_deref(), device)?
            };
            let ref_wav_bytes = ref_audio_path
                .as_deref()
                .map(|p| std::fs::read(p).with_context(|| format!("read ref-audio {p}")))
                .transpose()?;
            let caramel = engine.info().family == lunatic_tts::ModelFamily::Caramel2;
            if !caramel {
                for (flag, set) in [
                    ("--tone", tone.is_some()),
                    ("--schedule", schedule.is_some()),
                    ("--steps", steps.is_some()),
                    ("--best-of", best_of.is_some()),
                ] {
                    anyhow::ensure!(!set, "flag '{flag}' is only supported by Caramel-2 models");
                }
            }
            if args.iter().any(|a| a == "--stdin-jsonl") {
                let defaults = JsonlDefaults {
                    language: &lang,
                    voice: voice.as_deref(),
                    instruct: instruct.as_deref(),
                    tone: tone.as_deref(),
                    steps,
                    best_of,
                    schedule: schedule.as_deref(),
                    ref_wav: ref_wav_bytes.as_deref(),
                    max_tokens: max_tokens_opt,
                    chunk_frames,
                    seed,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty: rep_penalty,
                };
                run_tts_stdin_jsonl(&mut engine, &defaults)?;
            } else {
                let text = positional.get(2).context("text required (or pass --stdin-jsonl)")?;
                let out_path = flag_str("--out").unwrap_or_else(|| "out.wav".into());
                let spk = match &ref_wav_bytes {
                    Some(bytes) => {
                        let (pcm24, _) = lunatic_tts::prepare_reference_wav_24k(bytes)?;
                        Some(engine.encode_speaker(&pcm24)?)
                    }
                    None => None,
                };
                let max_tokens = if caramel { max_tokens_opt.unwrap_or(0) } else { max_tokens_opt.unwrap_or(320) };
                let (pcm, tm) = engine.synthesize(
                    text,
                    &lunatic_tts::SynthesizeOptions {
                        language: &lang,
                        voice: voice.as_deref(),
                        speaker: spk.as_ref(),
                        instruct: instruct.as_deref(),
                        tone: if caramel { tone.as_deref().or(instruct.as_deref()) } else { None },
                        steps: if caramel { Some(steps.unwrap_or(16)) } else { None },
                        best_of: if caramel { Some(best_of.unwrap_or(4)) } else { None },
                        schedule: if caramel { Some(schedule.as_deref().unwrap_or("cosine125_180")) } else { None },
                        max_tokens,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty: rep_penalty,
                        seed,
                        streaming_chunk_frames: chunk_frames,
                        ..Default::default()
                    },
                )?;
                let rms = if pcm.is_empty() {
                    0.0
                } else {
                    (pcm.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / pcm.len() as f64).sqrt()
                };
                anyhow::ensure!(
                    tm.stop_reason == lunatic_tts::StopReason::Eos && !pcm.is_empty() && rms >= 1e-4,
                    "synthesis did not complete cleanly (stop_reason={}, frames={}, samples={}, rms={rms:.2e}); refusing to write incomplete WAV",
                    tm.stop_reason.as_str(),
                    tm.frames,
                    pcm.len(),
                );
                if std::env::var_os("LUNATIC_TTS_TIMING").is_some() {
                    // Stage breakdown for tuning; the one-line summary above stays the default.
                    eprintln!(
                        "timing: prep {:.1} prefill {:.1} talker {:.1} predictor {:.1} vocoder {:.1} ms (cached prefix {} tok)",
                        tm.prep_ms, tm.prefill_ms, tm.talker_ms, tm.predictor_ms, tm.vocoder_ms, tm.prefix_cache_hit_tokens,
                    );
                }
                let wav = lunatic_tts::encode_wav_pcm16(&pcm, engine.info().sample_rate);
                std::fs::write(&out_path, &wav).with_context(|| format!("write {out_path}"))?;
                eprintln!(
                    "synthesized {:.2}s ({} frames) in {:.1} ms (ttfa={:.1}ms rtf={:.3} {:.2}x RT stop={}) -> {out_path}",
                    tm.audio_s(),
                    tm.frames,
                    tm.total_ms,
                    tm.ttfa_ms,
                    tm.rtf(),
                    tm.rtfx(),
                    tm.stop_reason.as_str(),
                );
            }
        }
        _ => usage(),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dory2_info_reports_loops_mode_and_the_engine_memory_figure() {
        let dir = std::env::temp_dir().join(format!("dory2-info-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("toy.gguf");
        let cfg = model::dory2::write_toy_dory2_gguf(&path, &model::dory2::Dory2ToyOpts { seed: 1, logit_bias: None }).unwrap();
        let g = gguf::Gguf::open(&path).unwrap();
        let cfg_read = model::dory2::Dory2Config::from_gguf(&g).unwrap();
        assert_eq!(cfg_read.layers.len(), cfg.layers.len());
        let none = |_: &str| None;
        let text = dory2_info("toy", &cfg_read, 4096, None, &none).unwrap();
        let want = model::dory2::dory2_memory_bytes(&cfg_read, 4096, 4);
        assert!(text.contains("loops 2 (default), max loops 4, cache mode per_loop"), "{text}");
        assert!(text.contains(&format!("({want} bytes")), "{text}");
        assert!(text.contains("ctx 4096 x 1 slot"), "{text}");
        assert!(!text.contains("(HF"), "{text}");
        let env = |k: &str| match k {
            "LUNATIC_DORY_LOOPS" => Some("3".to_string()),
            "LUNATIC_DORY_MAX_LOOPS" => Some("3".to_string()),
            _ => None,
        };
        let text = dory2_info("toy", &cfg_read, 4096, None, &env).unwrap();
        let want = model::dory2::dory2_memory_bytes(&cfg_read, 4096, 3);
        assert!(text.contains("loops 3 (default), max loops 3"), "{text}");
        assert!(text.contains(&format!("({want} bytes")), "{text}");
        let bad = |k: &str| (k == "LUNATIC_DORY_KV_MODE").then(|| "last_loop".to_string());
        // The same refusal `serve` gives at load.
        let err = dory2_info("toy", &cfg_read, 4096, None, &bad).unwrap_err();
        assert!(err.to_string().contains(model::dory2::DORY2_LAST_LOOP_UNSUPPORTED), "{err}");
        let too_many = |k: &str| (k == "LUNATIC_DORY_LOOPS").then(|| "5".to_string());
        assert!(dory2_info("toy", &cfg_read, 4096, None, &too_many).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dory2_info_reports_weights_from_the_hf_dir() {
        let dir = std::env::temp_dir().join(format!("dory2-info-hf-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("toy.gguf");
        model::dory2::write_toy_dory2_gguf(&path, &model::dory2::Dory2ToyOpts { seed: 1, logit_bias: None }).unwrap();
        let g = gguf::Gguf::open(&path).unwrap();
        let cfg = model::dory2::Dory2Config::from_gguf(&g).unwrap();
        let none = |_: &str| None;
        let text = dory2_info("toy", &cfg, 4096, Some(1 << 30), &none).unwrap();
        assert!(text.contains("1.00 GiB (HF, NVFP4 mixed)"), "{text}");
        let want = model::dory2::dory2_memory_bytes(&cfg, 4096, 4) - model::dory2::dory2_weight_bytes(&cfg) + (1 << 30);
        assert!(text.contains(&format!("({want} bytes")), "{text}");
        let hf_bf16 = |k: &str| (k == "LUNATIC_HF_BF16").then(|| "1".to_string());
        let text = dory2_info("toy", &cfg, 4096, Some(1 << 30), &hf_bf16).unwrap();
        assert!(text.contains("1.00 GiB (HF, BF16)"), "{text}");
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod decision_ctx_tests {
    use super::choose_decision_ctx;

    #[test]
    fn decision_ctx_scan_handles_tight_nonmonotone_heap() {
        // 2048 (flat scratch) does not fit, 2560 (tiled scratch) fits, and larger caps do not.
        let fits = |ctx: usize| match ctx {
            2560 => true,
            2048 | 3072 | 3584 | 4096 => false,
            _ => ctx <= 1024,
        };
        assert_eq!(choose_decision_ctx(4096, fits), 2560);
        // No cap fits: keep the historical 2048 default (capped by a smaller model max).
        assert_eq!(choose_decision_ctx(4096, |_| false), 2048);
        assert_eq!(choose_decision_ctx(1536, |_| false), 1536);
        // A fitting model max is returned exactly even when it is not a 512-token multiple.
        assert_eq!(choose_decision_ctx(3000, |ctx| ctx == 3000), 3000);
    }
}
