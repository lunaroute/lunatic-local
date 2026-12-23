//! Local hardware detection and model/quantization fit evaluator (`lunatic-local probe`).
//!
//! Supports macOS (Apple Silicon Metal + unified memory) and Linux (NVIDIA CUDA multi-GPU /
//! DGX Spark UMA, AMD RDNA Vulkan RADV discrete & UMA/TTM, Intel Arc Vulkan ANV discrete & UMA).

use crate::catalog::{
    estimate_mem_gib, find_hardware, BackendKind, MemoryModel, ModelKind, ModelSpec, QuantEntry,
    MODELS,
};
use anyhow::Result;
use serde_json::{json, Value};

const GIB: f64 = 1_073_741_824.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Apple,
    Nvidia,
    Amd,
    Intel,
    Other,
}

impl GpuVendor {
    pub fn as_str(self) -> &'static str {
        match self {
            GpuVendor::Apple => "apple",
            GpuVendor::Nvidia => "nvidia",
            GpuVendor::Amd => "amd",
            GpuVendor::Intel => "intel",
            GpuVendor::Other => "other",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GpuVendor::Apple => "Apple",
            GpuVendor::Nvidia => "NVIDIA",
            GpuVendor::Amd => "AMD",
            GpuVendor::Intel => "Intel",
            GpuVendor::Other => "Other",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DetectedGpu {
    pub index: usize,
    pub name: String,
    pub vendor: GpuVendor,
    pub backend: BackendKind,
    pub is_integrated: bool,
    pub vram_total_gib: f64,
    pub vram_free_gib: Option<f64>,
    /// Effective per-GPU memory budget usable for model weights + KV + scratch.
    pub effective_budget_gib: f64,
    /// Primary Vulkan UMA heap ceiling in GiB when distinct from TTM (e.g. RADV 36.29 GiB UMA heap vs 52.4 GiB TTM).
    pub uma_heap_gib: Option<f64>,
    /// Short hardware capability summary (e.g. "Apple9, Metal 4", "sm_120a, 170 SMs", "RADV, UMA").
    pub detail: String,
    /// Compute capability (major, minor) if NVIDIA CUDA.
    pub cuda_cc: Option<(i32, i32)>,
    pub supports_asr: bool,
}

#[derive(Debug, Clone)]
pub struct HostInfo {
    pub os: String,
    pub os_version: Option<String>,
    pub arch: String,
    pub cpu_model: Option<String>,
    pub ram_total_gib: f64,
    pub ram_available_gib: Option<f64>,
    pub gpus: Vec<DetectedGpu>,
    pub matched_target_id: Option<&'static str>,
    pub notes: Vec<String>,
    pub cpu_asr: bool,
    pub cpu_simd: Option<&'static str>,
    pub cpu_threads: usize,
}

fn detect_cpu_asr() -> (bool, Option<&'static str>) {
    if !cfg!(any(feature = "cuda", feature = "vulkan", feature = "cpu")) {
        return (false, None);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2")
            && std::is_x86_feature_detected!("fma")
            && std::is_x86_feature_detected!("f16c")
        {
            let simd = if std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512dq")
                && std::is_x86_feature_detected!("avx512vl")
            {
                "avx512"
            } else {
                "avx2"
            };
            return (true, Some(simd));
        }
    }
    (false, None)
}

fn cpu_threads() -> usize {
    model::cohere_asr_cpu::default_thread_count()
}

fn cpu_act_q8_default(simd: Option<&str>) -> bool {
    use model::cohere_asr_cpu::{auto_act_q8, SimdPath};
    let path = match simd {
        Some("avx512") => SimdPath::Avx512,
        Some("avx2") => SimdPath::Avx2,
        _ => SimdPath::Scalar,
    };
    auto_act_q8(path)
}

impl HostInfo {
    /// Primary GPUs matching the selected target backend.
    pub fn primary_gpus(&self) -> Vec<&DetectedGpu> {
        let Some(target_id) = self.matched_target_id else {
            return Vec::new();
        };
        let Some(target) = find_hardware(target_id) else {
            return Vec::new();
        };
        self.gpus
            .iter()
            .filter(|g| g.backend == target.backend)
            .collect()
    }

    /// Available tensor-parallelism degrees on this machine for the matched target.
    pub fn supported_tp_degrees(&self) -> Vec<u32> {
        let Some(target_id) = self.matched_target_id else {
            return Vec::new();
        };
        let Some(target) = find_hardware(target_id) else {
            return Vec::new();
        };
        let n = self.primary_gpus().len() as u32;
        if n == 0 {
            return Vec::new();
        }
        target
            .tp_modes
            .iter()
            .copied()
            .filter(|&tp| tp <= n)
            .collect()
    }

    /// Effective per-GPU budget for a given `tp` degree (minimum across the first `tp` GPUs).
    pub fn budget_per_gpu_gib(&self, tp: u32) -> f64 {
        let gpus = self.primary_gpus();
        if gpus.is_empty() {
            return 0.0;
        }
        let take = (tp.max(1) as usize).min(gpus.len());
        gpus.iter()
            .take(take)
            .map(|g| g.effective_budget_gib)
            .fold(f64::INFINITY, f64::min)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitStatus {
    Recommended,
    Fits,
    Tight,
    StreamingMoe,
    TooLarge,
}

impl FitStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            FitStatus::Recommended => "recommended",
            FitStatus::Fits => "fits",
            FitStatus::Tight => "tight",
            FitStatus::StreamingMoe => "streaming_moe",
            FitStatus::TooLarge => "too_large",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FitStatus::Recommended => "Recommended",
            FitStatus::Fits => "Fits",
            FitStatus::Tight => "Tight",
            FitStatus::StreamingMoe => "Streaming MoE",
            FitStatus::TooLarge => "Too large",
        }
    }

    pub fn runnable(self) -> bool {
        !matches!(self, FitStatus::TooLarge)
    }
}

#[derive(Debug, Clone)]
pub struct FitEntry {
    pub model: &'static ModelSpec,
    pub quant: &'static QuantEntry,
    pub tp: u32,
    pub est_mem_per_gpu_gib: f64,
    pub budget_per_gpu_gib: f64,
    pub est_mem_gib: f64,
    pub budget_gib: f64,
    pub memory_model: MemoryModel,
    pub target_id: &'static str,
    pub status: FitStatus,
    pub hint: String,
}

#[derive(Debug, Clone)]
pub struct ProbeOptions {
    pub ctx: u32,
    pub slots: u32,
    pub kind: Option<ModelKind>,
    pub show_all: bool,
    pub json: bool,
}

impl Default for ProbeOptions {
    fn default() -> Self {
        Self {
            ctx: 8192,
            slots: 1,
            kind: None,
            show_all: false,
            json: false,
        }
    }
}

/// Evaluate every catalog `(model, quant)` against a detected `HostInfo`.
pub fn evaluate_fit(host: &HostInfo, opts: &ProbeOptions) -> Vec<FitEntry> {
    let mut out = Vec::new();
    let gpu_asr = host.primary_gpus().first().is_some_and(|gpu| gpu.supports_asr);

    if let Some(target_id) = host.matched_target_id {
        let tp_degrees = host.supported_tp_degrees();
        if !tp_degrees.is_empty() {
            let memory_model = find_hardware(target_id)
                .map(|t| t.memory_model)
                .unwrap_or(MemoryModel::Unified);
            let uma = matches!(target_id, "intel-arc" | "amd-rdna-apu")
                && host.primary_gpus().first().is_some_and(|g| g.is_integrated);
            for model in MODELS {
                if model.kind == ModelKind::Asr && !gpu_asr {
                    continue;
                }
                if let Some(k) = opts.kind {
                    if model.kind != k {
                        continue;
                    }
                }
                if model.arch == "muse-glimmer"
                    && (opts.slots != 1 || !(1..=1_048_576).contains(&opts.ctx))
                {
                    continue;
                }
                if model.arch == "nemochonk" && target_id.starts_with("apple") && opts.slots != 1 {
                    continue;
                }
                for quant in model.quants {
                    if !quant.hardware_ids.contains(&target_id) {
                        continue;
                    }

                    let mut best: Option<FitEntry> = None;
                    for &tp in &tp_degrees {
                        let supported = if model.arch == "qwen4exp" && quant.name == "MXFP8" {
                            matches!(tp, 1 | 2)
                        } else if model.arch == "muse-glimmer" {
                            tp == 1
                                || (quant.name == "Q4_K" && matches!(tp, 2 | 4))
                                || (quant.name == "Q5_K_M" && target_id == "nvidia-blackwell" && matches!(tp, 2 | 4))
                                || (quant.name == "NVFP4" && target_id == "nvidia-blackwell" && tp == 2)
                        } else {
                            tp == 1 || (model.supports_tp && tp != 4)
                        };
                        if tp < quant.min_tp || !supported {
                            continue;
                        }
                        let mut budget = host.budget_per_gpu_gib(tp);
                        if uma && matches!(model.arch, "qwen4exp" | "qwen35moe") {
                            if let Some(heap_gib) = host.primary_gpus().first().and_then(|g| g.uma_heap_gib) {
                                budget = budget.min(heap_gib);
                            }
                            budget = budget.min(host.ram_available_gib.unwrap_or(budget));
                            budget = (budget - (budget * 0.05).max(0.5)).max(0.0);
                        }
                        let est = estimate_mem_gib(model, quant, opts.ctx, opts.slots, tp);
                        let ratio = if budget > 0.0 { est / budget } else { f64::INFINITY };
                        let status = if ratio <= 0.80 && quant.recommended {
                            FitStatus::Recommended
                        } else if ratio <= 0.90 {
                            FitStatus::Fits
                        } else if ratio <= 0.98 {
                            FitStatus::Tight
                        } else if tp == 1
                            && (target_id == "apple-silicon" || uma)
                            && matches!(model.arch, "qwen4exp" | "qwen35moe")
                            && quant.name != "MXFP8"
                        {
                            // Catalog estimate only: info validates the actual scales, strides and verify width.
                            let non_weight_gib = (est - quant.weights_gib).max(0.4);
                            let pinned_trunk_gib = quant.weights_gib * 0.18;
                            let routed_gib = quant.weights_gib * 0.82;
                            let min_pool_gib = if uma { 0.5 } else { (routed_gib * 0.25).max(1.0) };
                            let min_stream_gib = pinned_trunk_gib + non_weight_gib + min_pool_gib;
                            if budget > 0.0 && min_stream_gib <= budget * 0.95 {
                                FitStatus::StreamingMoe
                            } else {
                                FitStatus::TooLarge
                            }
                        } else {
                            FitStatus::TooLarge
                        };
                        let hint = build_hint(model, quant, target_id, tp, est, budget, status);
                        let entry = FitEntry {
                            model,
                            quant,
                            tp,
                            est_mem_per_gpu_gib: est,
                            budget_per_gpu_gib: budget,
                            est_mem_gib: est,
                            budget_gib: budget,
                            memory_model,
                            target_id,
                            status,
                            hint,
                        };
                        if status.runnable() {
                            best = Some(entry);
                            break;
                        }
                        best = Some(entry);
                    }

                    if let Some(entry) = best {
                        if entry.status.runnable() || opts.show_all {
                            out.push(entry);
                        }
                    }
                }
            }
        }
    }

    if host.cpu_asr && !gpu_asr && opts.kind != Some(ModelKind::Llm) {
        let budget = host.ram_available_gib.unwrap_or(host.ram_total_gib);
        for model in MODELS {
            if model.kind != ModelKind::Asr {
                continue;
            }
            if let Some(k) = opts.kind {
                if k != model.kind {
                    continue;
                }
            }
            for quant in model.quants {
                if !quant.hardware_ids.contains(&"x86-cpu") {
                    continue;
                }
                let est = estimate_mem_gib(model, quant, opts.ctx, opts.slots, 1);
                let ratio = if budget > 0.0 { est / budget } else { f64::INFINITY };
                let status = if ratio <= 0.80 && quant.recommended {
                    FitStatus::Recommended
                } else if ratio <= 0.90 {
                    FitStatus::Fits
                } else if ratio <= 0.98 {
                    FitStatus::Tight
                } else {
                    FitStatus::TooLarge
                };
                let hint = build_hint(model, quant, "x86-cpu", 1, est, budget, status);
                let entry = FitEntry {
                    model,
                    quant,
                    tp: 1,
                    est_mem_per_gpu_gib: est,
                    budget_per_gpu_gib: budget,
                    est_mem_gib: est,
                    budget_gib: budget,
                    memory_model: MemoryModel::SystemRam,
                    target_id: "x86-cpu",
                    status,
                    hint,
                };
                if entry.status.runnable() || opts.show_all {
                    out.push(entry);
                }
            }
        }
    }
    out
}

fn build_hint(
    model: &ModelSpec,
    quant: &QuantEntry,
    target_id: &str,
    tp: u32,
    est: f64,
    budget: f64,
    status: FitStatus,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if model.arch == "qwen4exp" && quant.name == "MXFP8" {
        let ple_mode = if tp == 1 && budget >= 75.0 { "auto GPU PLE" } else { "host PLE" };
        parts.push(format!("HF FP8; {ple_mode}, excludes draft; --nvfp4-moe trades precision for memory"));
    }
    if model.arch == "muse-glimmer" {
        parts.push("single-slot text only; excludes optional DFlash-2 (~1.88 GiB)".into());
        if (target_id == "nvidia-ampere" && quant.name == "Q4_K") || tp > 1 {
            parts.push("FP16 KV; greedy-only DFlash-2".into());
        }
        if !matches!(quant.name, "NVFP4" | "Q4_K" | "IQ2_XS" | "Q3_K_M") {
            parts.push("estimated fit; full checkpoint unverified".into());
        }
    }
    if tp > 1 {
        let devs: Vec<String> = (0..tp).map(|i| i.to_string()).collect();
        parts.push(format!("--tp {tp} --devices {}", devs.join(",")));
    }
    match status {
        FitStatus::TooLarge => {
            let short = (est - budget).max(0.0);
            parts.push(format!("needs +{short:.1} GiB/GPU"));
        }
        FitStatus::StreamingMoe => {
            parts.push("Estimated NVMe MoE expert streaming (.moe.qsc + .moe.prof warm cache); check info for the actual layout".to_string());
        }
        FitStatus::Tight => {
            if model.kind == ModelKind::Llm {
                parts.push("tight; try lower --ctx".to_string());
            } else {
                parts.push("tight".to_string());
            }
        }
        _ => {
            if !quant.notes.is_empty() {
                parts.push(quant.notes.to_string());
            }
        }
    }
    parts.join(" · ")
}

/// Detect the current machine's OS, CPU, RAM, GPUs, and matched hardware target.
pub fn detect_host() -> HostInfo {
    #[cfg(target_os = "macos")]
    {
        detect_macos()
    }
    #[cfg(target_os = "linux")]
    {
        detect_linux()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        HostInfo {
            os: std::env::consts::OS.to_string(),
            os_version: None,
            arch: std::env::consts::ARCH.to_string(),
            cpu_model: None,
            ram_total_gib: 0.0,
            ram_available_gib: None,
            gpus: Vec::new(),
            matched_target_id: None,
            notes: vec!["Unsupported OS: lunatic-local currently supports Linux and macOS.".into()],
            cpu_asr: detect_cpu_asr().0,
            cpu_simd: detect_cpu_asr().1,
            cpu_threads: cpu_threads(),
        }
    }
}

pub fn render_probe(host: &HostInfo, opts: &ProbeOptions) -> Result<String> {
    let entries = evaluate_fit(host, opts);

    if opts.json {
        let target_obj = host
            .matched_target_id
            .and_then(find_hardware)
            .map(|t| {
                json!({
                    "id": t.id,
                    "name": t.name,
                    "backend": t.backend.as_str(),
                    "memory_model": t.memory_model.as_str(),
                })
            });
        let serialize_entries = |kind: ModelKind| -> Vec<Value> {
            entries
                .iter()
                .filter(|e| e.model.kind == kind)
                .map(|e| {
                    json!({
                        "model_id": e.model.id,
                        "model": e.model.name,
                        "type": e.model.kind.as_str(),
                        "arch": e.model.arch,
                        "params": e.model.params,
                        "supports_translate": e.model.supports_translate(),
                        "transcribes": e.model.transcribes(),
                        "quant": e.quant.name,
                        "tp": e.tp,
                        "est_mem_per_gpu_gib": (e.est_mem_per_gpu_gib * 100.0).round() / 100.0,
                        "budget_per_gpu_gib": (e.budget_per_gpu_gib * 100.0).round() / 100.0,
                        "est_mem_gib": (e.est_mem_gib * 100.0).round() / 100.0,
                        "budget_gib": (e.budget_gib * 100.0).round() / 100.0,
                        "memory_model": e.memory_model.as_str(),
                        "target_id": e.target_id,
                        "status": e.status.as_str(),
                        "runnable": e.status.runnable(),
                        "hint": e.hint,
                    })
                })
                .collect()
        };
        let payload = json!({
            "host": {
                "os": host.os,
                "os_version": host.os_version,
                "arch": host.arch,
                "cpu": host.cpu_model,
                "ram_total_gib": (host.ram_total_gib * 100.0).round() / 100.0,
                "ram_available_gib": host.ram_available_gib.map(|v| (v * 100.0).round() / 100.0),
                "cpu_asr": {
                    "supported": host.cpu_asr,
                    "simd": host.cpu_simd,
                    "threads": host.cpu_threads,
                    "act_q8": cpu_act_q8_default(host.cpu_simd),
                    "avx_vnni": host.cpu_asr && model::cohere_asr_cpu::vnni_capabilities().0,
                    "avx_vnni_int8": host.cpu_asr && model::cohere_asr_cpu::vnni_capabilities().1,
                    "target_id": "x86-cpu",
                    "budget_gib": (host.ram_available_gib.unwrap_or(host.ram_total_gib) * 100.0).round() / 100.0,
                },
            },
            "gpus": host.gpus.iter().map(|g| json!({
                "index": g.index,
                "name": g.name,
                "vendor": g.vendor.as_str(),
                "backend": g.backend.as_str(),
                "integrated": g.is_integrated,
                "vram_total_gib": (g.vram_total_gib * 100.0).round() / 100.0,
                "vram_free_gib": g.vram_free_gib.map(|v| (v * 100.0).round() / 100.0),
                "effective_budget_gib": (g.effective_budget_gib * 100.0).round() / 100.0,
                "detail": g.detail,
                "supports_asr": g.supports_asr,
            })).collect::<Vec<_>>(),
            "matched_target": target_obj,
            "tp_degrees": host.supported_tp_degrees(),
            "notes": host.notes,
            "options": {
                "ctx": opts.ctx,
                "slots": opts.slots,
                "show_all": opts.show_all,
            },
            "models": {
                "llm": serialize_entries(ModelKind::Llm),
                "asr": serialize_entries(ModelKind::Asr),
                "tts": serialize_entries(ModelKind::Tts),
            }
        });
        return Ok(serde_json::to_string_pretty(&payload)? + "\n");
    }

    let mut out = String::new();
    out.push_str("lunatic-local — Machine Hardware Probe & Runnable Models\n");
    out.push_str("========================================================\n\n");

    // Host summary
    let os_ver = host
        .os_version
        .as_deref()
        .map(|v| format!(" {v}"))
        .unwrap_or_default();
    let cpu = host
        .cpu_model
        .as_deref()
        .map(|c| format!(" · {c}"))
        .unwrap_or_default();
    out.push_str(&format!("Host:   {}{} ({}){}\n", host.os, os_ver, host.arch, cpu));

    if let Some(avail) = host.ram_available_gib {
        out.push_str(&format!(
            "RAM:    {:.1} GiB total ({:.1} GiB available)\n",
            host.ram_total_gib, avail
        ));
    } else if host.ram_total_gib > 0.0 {
        out.push_str(&format!("RAM:    {:.1} GiB total\n", host.ram_total_gib));
    }

    if host.cpu_asr {
        out.push_str(&format!(
            "CPU ASR: {} (x86_64, {} threads{}){}{}\n",
            host.cpu_simd.unwrap_or("scalar"),
            host.cpu_threads,
            if cpu_act_q8_default(host.cpu_simd) {
                ", int8-act GEMV"
            } else {
                ""
            },
            if model::cohere_asr_cpu::vnni_capabilities().0 { ", AVX-VNNI available" } else { "" },
            if model::cohere_asr_cpu::vnni_capabilities().1 { ", AVX-VNNI-INT8 available" } else { "" },
        ));
    }

    if host.gpus.is_empty() {
        out.push_str("GPUs:   none detected\n");
    } else {
        out.push_str(&format!("GPUs:   {} detected\n", host.gpus.len()));
        for g in &host.gpus {
            let mem_str = if g.is_integrated {
                format!("effective GPU budget {:.1} GiB", g.effective_budget_gib)
            } else if let Some(free) = g.vram_free_gib {
                format!("{:.1} GiB VRAM ({:.1} GiB free)", g.vram_total_gib, free)
            } else {
                format!("{:.1} GiB VRAM", g.vram_total_gib)
            };
            out.push_str(&format!(
                "  [{}] {} ({}) · {} · {}\n",
                g.index,
                g.name,
                g.backend.label(),
                mem_str,
                g.detail
            ));
        }
    }

    match host.matched_target_id.and_then(find_hardware) {
        Some(t) => {
            let tps: Vec<String> = host.supported_tp_degrees().iter().map(|v| v.to_string()).collect();
            out.push_str(&format!(
                "Target: {} [id: {}] · TP={}\n",
                t.name,
                t.id,
                tps.join("|")
            ));
        }
        None => {
            out.push_str("Target: none (no supported GPU/backend matched)\n");
        }
    }

    for note in &host.notes {
        out.push_str(&format!("Note:   {note}\n"));
    }

    if host.matched_target_id.is_none() && !host.cpu_asr {
        out.push_str("\nRun 'lunatic-local catalog' to view all supported hardware targets.\n");
        return Ok(out);
    }

    let show_tp = host.supported_tp_degrees().iter().any(|&tp| tp > 1);

    for kind in [ModelKind::Llm, ModelKind::Asr, ModelKind::Tts] {
        if let Some(k) = opts.kind {
            if k != kind {
                continue;
            }
        }
        let rows: Vec<&FitEntry> = entries.iter().filter(|e| e.model.kind == kind).collect();
        let header = match kind {
            ModelKind::Llm => format!("\nLLM Models (ctx={}, slots={}):\n", opts.ctx, opts.slots),
            ModelKind::Asr => "\nASR Models:\n".to_string(),
            ModelKind::Tts => "\nTTS Models:\n".to_string(),
        };
        out.push_str(&header);

        let gpu_supports_asr = host.primary_gpus().first().is_some_and(|g| g.supports_asr);
        if kind == ModelKind::Asr && rows.is_empty() && !gpu_supports_asr {
            out.push_str("  ASR unavailable on the selected GPU. Vulkan requires SIMD32 and compatible XMX or WMMA tiles.\n");
            continue;
        }
        if kind == ModelKind::Tts && rows.is_empty() && host.matched_target_id != Some("apple-silicon") {
            out.push_str("  GPU TTS currently targets Apple Silicon Metal (pass --cpu to speak/serve for the CPU FP32 reference oracle).\n");
            continue;
        }
        if rows.is_empty() {
            out.push_str("  (no fitting models at this memory budget; pass --all to view shortfalls)\n");
            continue;
        }
        if kind == ModelKind::Asr {
            if !gpu_supports_asr {
                out.push_str("  Showing x86 CPU ASR rows; use --device cpu (or automatic fallback for Cohere and Whisper).\n");
                if let Some(r) = rows.first() {
                    out.push_str(&format!("  CPU ASR budget: {:.1} GiB system RAM\n", r.budget_gib));
                }
            } else if host.cpu_asr {
                out.push_str("  Note: CPU engines for Cohere and Whisper are also available with --device cpu.\n");
            }
        }

        if show_tp && kind == ModelKind::Llm {
            out.push_str(&format!(
                "  {:<24} {:<12} {:>3}  {:>11}  {:<12} {}\n",
                "Model", "Quant", "TP", "Est/GPU", "Status", "Notes"
            ));
            out.push_str(&format!("  {}\n", "-".repeat(86)));
            for r in rows {
                out.push_str(&format!(
                    "  {:<24} {:<12} {:>3}  {:>8.1} GiB  {:<12} {}\n",
                    r.model.name,
                    r.quant.name,
                    r.tp,
                    r.est_mem_per_gpu_gib,
                    r.status.label(),
                    r.hint
                ));
            }
        } else {
            let is_ram = rows.iter().any(|r| r.memory_model == MemoryModel::SystemRam);
            let mem_label = if is_ram { "Est RAM" } else { "Est Mem" };
            out.push_str(&format!(
                "  {:<26} {:<12} {:>11}  {:<12} {}\n",
                "Model", "Quant", mem_label, "Status", "Notes"
            ));
            out.push_str(&format!("  {}\n", "-".repeat(82)));
            for r in rows {
                out.push_str(&format!(
                    "  {:<26} {:<12} {:>8.1} GiB  {:<12} {}\n",
                    r.model.name,
                    r.quant.name,
                    r.est_mem_gib,
                    r.status.label(),
                    r.hint
                ));
            }
        }
    }

    if entries.iter().any(|e| e.model.supports_translate() && e.status.runnable()) {
        out.push_str("\nTranslation to English: Whisper Large v3 only (not Turbo).\n");
    }
    if !opts.show_all && !matches!(opts.kind, Some(ModelKind::Asr | ModelKind::Tts)) {
        out.push_str("\nTip: pass --all to include models that exceed memory, --ctx N to test larger context, or --json for JSON.\n");
    }
    Ok(out)
}

// ── Platform-specific detection ─────────────────────────────────────────────

#[cfg(target_os = "macos")]
fn detect_macos() -> HostInfo {
    let arch = std::env::consts::ARCH.to_string();
    let (cpu_asr, cpu_simd) = detect_cpu_asr();
    let cpu_threads = cpu_threads();
    let cpu_model = sysctl_string("machdep.cpu.brand_string");
    let os_version = sysctl_string("kern.osproductversion");
    let mut ram_total_gib = sysctl_u64("hw.memsize").map(|b| b as f64 / GIB).unwrap_or(0.0);
    let ram_available_gib = macos_available_ram_bytes().map(|b| b as f64 / GIB);
    let mut gpus = Vec::new();
    let mut notes = Vec::new();
    let mut matched_target_id = None;

    if arch != "aarch64" {
        notes.push("Intel Macs (x86_64) are not supported; Apple Silicon (M1-M5+) with Metal is required.".into());
        return HostInfo {
            os: "macOS".into(),
            os_version,
            arch,
            cpu_model,
            ram_total_gib,
            ram_available_gib,
            gpus,
            matched_target_id,
            notes,
            cpu_asr,
            cpu_simd,
            cpu_threads,
        };
    }

    #[cfg(feature = "vulkan")]
    {
        match vk::Gpu::new() {
            Ok(gpu) => {
                let rec_ws_gib = gpu.device_local_heap_bytes() as f64 / GIB;
                let total_from_metal = gpu.total_heap_bytes() as f64 / GIB;
                if total_from_metal > 0.0 {
                    ram_total_gib = total_from_metal;
                }
                let metal_ver = if gpu.has_metal4() { "Metal 4" } else { "Metal 3" };
                let nax = if gpu.has_nax() { ", NAX" } else { "" };
                let detail = format!("Apple{} family, {metal_ver}{nax}, UMA", gpu.apple_family());
                gpus.push(DetectedGpu {
                    index: 0,
                    name: gpu.device_name(),
                    vendor: GpuVendor::Apple,
                    backend: BackendKind::Metal,
                    is_integrated: true,
                    vram_total_gib: ram_total_gib,
                    vram_free_gib: ram_available_gib,
                    effective_budget_gib: rec_ws_gib,
                    uma_heap_gib: None,
                    detail,
                    cuda_cc: None,
                    supports_asr: true,
                });
                matched_target_id = Some("apple-silicon");
                if let Some(avail) = ram_available_gib {
                    if avail < rec_ws_gib * 0.65 {
                        notes.push(format!(
                            "Only {avail:.1} GiB RAM is currently free/reclaimable vs {rec_ws_gib:.1} GiB Metal working set; close memory-heavy apps before loading large models."
                        ));
                    }
                }
            }
            Err(e) => {
                notes.push(format!("Metal device probe failed: {e}"));
            }
        }
    }

    HostInfo {
        os: "macOS".into(),
        os_version,
        arch,
        cpu_model,
        ram_total_gib,
        ram_available_gib,
        gpus,
        matched_target_id,
        notes,
        cpu_asr,
        cpu_simd,
        cpu_threads,
    }
}

#[cfg(target_os = "macos")]
fn sysctl_string(name: &str) -> Option<String> {
    use std::ffi::{c_char, c_int, c_void, CString};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }
    let cname = CString::new(name).ok()?;
    let mut len: usize = 0;
    let rc = unsafe { sysctlbyname(cname.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null(), 0) };
    if rc != 0 || len == 0 {
        return None;
    }
    let mut buf = vec![0u8; len];
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            buf.as_mut_ptr() as *mut c_void,
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc != 0 {
        return None;
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8(buf).ok()
}

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    use std::ffi::{c_char, c_int, c_void, CString};
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
    }
    let cname = CString::new(name).ok()?;
    let mut val: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let rc = unsafe {
        sysctlbyname(
            cname.as_ptr(),
            (&mut val as *mut u64) as *mut c_void,
            &mut len,
            std::ptr::null(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<u64>() {
        Some(val)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn macos_available_ram_bytes() -> Option<u64> {
    // Query Mach VM statistics: (free + inactive + purgeable) * page_size.
    const HOST_VM_INFO64: i32 = 4;
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }
    unsafe extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info_out: *mut u32,
            host_info_out_cnt: *mut u32,
        ) -> i32;
    }
    let host = unsafe { mach_host_self() };
    let mut page_size: usize = 0;
    if unsafe { host_page_size(host, &mut page_size) } != 0 || page_size == 0 {
        return None;
    }
    let mut stats = VmStatistics64::default();
    let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;
    let kr = unsafe {
        host_statistics64(
            host,
            HOST_VM_INFO64,
            (&mut stats as *mut VmStatistics64) as *mut u32,
            &mut count,
        )
    };
    if kr != 0 {
        return None;
    }
    let avail_pages = stats.free_count as u64
        + stats.inactive_count as u64
        + stats.purgeable_count as u64;
    Some(avail_pages.saturating_mul(page_size as u64))
}

#[cfg(target_os = "linux")]
fn detect_linux() -> HostInfo {
    let arch = std::env::consts::ARCH.to_string();
    let (cpu_asr, cpu_simd) = detect_cpu_asr();
    let cpu_threads = cpu_threads();
    let os_version = read_linux_os_version();
    let cpu_model = read_linux_cpu_model();
    let (mut ram_total_gib, mut ram_available_gib) = read_linux_meminfo();
    #[cfg(all(target_os = "linux", feature = "vulkan"))]
    if let Some(bytes) = model::moe_stream::linux::available_bytes() {
        ram_available_gib = Some(bytes as f64 / GIB);
    }
    let mut notes = Vec::new();

    if let Some(cgroup_gib) = read_cgroup_v2_limit_gib() {
        if cgroup_gib > 0.0 && cgroup_gib < ram_total_gib {
            notes.push(format!(
                "cgroup v2 memory limit active ({cgroup_gib:.1} GiB vs {ram_total_gib:.1} GiB host RAM)."
            ));
            ram_total_gib = cgroup_gib;
            if let Some(avail) = ram_available_gib {
                ram_available_gib = Some(avail.min(cgroup_gib));
            }
        }
    }

    let mut gpus: Vec<DetectedGpu> = Vec::new();
    let mut matched_target_id: Option<&'static str> = None;
    let mut has_cuda_nvidia = false;

    // 1. Probe NVIDIA CUDA GPUs (dlopen libcuda.so.1)
    #[cfg(feature = "cuda")]
    {
        if let Ok(count) = cuda::runtime::Device::count() {
            for i in 0..count {
                if let Ok(dev) = cuda::runtime::Device::get(i) {
                    let name = dev.name().unwrap_or_else(|_| format!("NVIDIA GPU {i}"));
                    let cc = dev.compute_capability().ok();
                    let sms = dev.sm_count().ok();
                    let is_integrated = dev.is_integrated().unwrap_or(false)
                        || matches!(cc, Some((12, 1)));
                    let (free_bytes, total_bytes) = match cuda::runtime::Context::primary(&dev) {
                        Ok(ctx) => {
                            let (raw_free, total) = ctx
                                .mem_info()
                                .unwrap_or((0, dev.total_mem().unwrap_or(0)));
                            // On integrated GB10 (sm_121a), cuMemGetInfo omits reclaimable
                            // page cache; memory_for_slots() uses cgroup-bounded MemAvailable.
                            let free = if is_integrated {
                                ctx.memory_for_slots().ok().or_else(|| {
                                    ram_available_gib.map(|g| (g * GIB) as usize)
                                })
                            } else {
                                Some(raw_free)
                            };
                            (free, total)
                        }
                        Err(_) => (
                            if is_integrated {
                                ram_available_gib.map(|g| (g * GIB) as usize)
                            } else {
                                None
                            },
                            dev.total_mem().unwrap_or(0),
                        ),
                    };
                    let vram_total_gib = total_bytes as f64 / GIB;
                    let vram_free_gib = free_bytes.map(|b| b as f64 / GIB);
                    let effective_budget_gib = if is_integrated {
                        // DGX Spark / unified CUDA: cap by cgroup-safe RAM
                        let uma = ram_total_gib.min(vram_total_gib.max(ram_total_gib));
                        uma * 0.90
                    } else {
                        vram_total_gib
                    };
                    let cc_str = cc
                        .map(|(maj, min)| format!("sm_{maj}{min}"))
                        .unwrap_or_else(|| "sm_?".into());
                    let sm_str = sms.map(|s| format!(", {s} SMs")).unwrap_or_default();
                    let uma_str = if is_integrated { ", UMA" } else { "" };
                    let detail = format!("{cc_str}{sm_str}{uma_str}");

                    if matched_target_id.is_none() {
                        matched_target_id = match cc {
                            Some((12, 1)) => Some("nvidia-dgx-spark"),
                            Some((12, _)) => Some("nvidia-blackwell"),
                            Some((8, 6)) => Some("nvidia-ampere"),
                            Some((maj, min)) => {
                                notes.push(format!(
                                    "Detected NVIDIA {name} (sm_{maj}{min}), but native CUDA kernels target sm_86, sm_120a, and sm_121a."
                                ));
                                None
                            }
                            None => None,
                        };
                    }

                    has_cuda_nvidia = true;
                    gpus.push(DetectedGpu {
                        index: gpus.len(),
                        name,
                        vendor: GpuVendor::Nvidia,
                        backend: BackendKind::Cuda,
                        is_integrated,
                        vram_total_gib,
                        vram_free_gib,
                        effective_budget_gib,
                        uma_heap_gib: None,
                        detail,
                        cuda_cc: cc,
                        supports_asr: matches!(cc, Some((12, 0 | 1) | (8, 6))),
                    });
                }
            }
        }
    }

    // 2. Probe Vulkan GPUs (AMD RDNA, Intel Arc, and NVIDIA fallback if CUDA not present)
    #[cfg(feature = "vulkan")]
    {
        if let Ok(vk_devs) = vk::enumerate_devices() {
            let ttm_limit_gib = read_amd_ttm_limit_gib();
            for (index, d) in vk_devs.into_iter().enumerate() {
                if d.device_type == vk::VkDeviceKind::Cpu {
                    continue;
                }
                let vendor = match d.vendor_id {
                    0x1002 => GpuVendor::Amd,
                    0x8086 => GpuVendor::Intel,
                    0x10de => GpuVendor::Nvidia,
                    _ => GpuVendor::Other,
                };
                if vendor == GpuVendor::Nvidia && has_cuda_nvidia {
                    continue;
                }
                let is_integrated = d.device_type == vk::VkDeviceKind::Integrated;
                let dev_local_gib = d.device_local_bytes as f64 / GIB;
                let host_vis_gib = d.host_visible_bytes as f64 / GIB;
                let (vram_total_gib, effective_budget_gib, mem_note) = if is_integrated {
                    match vendor {
                        GpuVendor::Amd => {
                            let budget = ttm_limit_gib
                                .unwrap_or_else(|| dev_local_gib.max(host_vis_gib).max(ram_total_gib * 0.5))
                                .min(ram_total_gib);
                            let note = if ttm_limit_gib.is_some() {
                                "RADV, Integrated UMA (TTM limit)"
                            } else {
                                "RADV, Integrated UMA"
                            };
                            (ram_total_gib, budget, note)
                        }
                        GpuVendor::Intel => {
                            let heap_max = dev_local_gib.max(host_vis_gib);
                            let budget = if heap_max > 1.0 {
                                heap_max.min(ram_total_gib)
                            } else {
                                ram_total_gib * 0.75
                            };
                            (ram_total_gib, budget, "ANV, Integrated UMA")
                        }
                        _ => (ram_total_gib, dev_local_gib.max(ram_total_gib * 0.5), "Integrated UMA"),
                    }
                } else {
                    let driver = match vendor {
                        GpuVendor::Amd => "RADV, Discrete",
                        GpuVendor::Intel => "ANV, Discrete",
                        _ => "Vulkan, Discrete",
                    };
                    (dev_local_gib, dev_local_gib, driver)
                };
                // Gpu::new opens physical device zero, even if enumeration skipped a CPU ICD.
                let supports_asr = index == 0 && d.supports_asr;
                let cm = match (supports_asr, vendor) {
                    (true, GpuVendor::Intel) => ", XMX ASR",
                    (true, GpuVendor::Amd) => ", WMMA ASR",
                    _ if d.has_coopmat_ext => ", CoopMat",
                    _ => "",
                };
                let detail = format!(
                    "{mem_note}{cm}, Vulkan {}.{}.{}",
                    d.api_version.0, d.api_version.1, d.api_version.2
                );

                if matched_target_id.is_none() {
                    matched_target_id = match (vendor, is_integrated) {
                        (GpuVendor::Amd, true) => Some("amd-rdna-apu"),
                        (GpuVendor::Amd, false) => Some("amd-rdna-dgpu"),
                        (GpuVendor::Intel, _) => Some("intel-arc"),
                        _ => None,
                    };
                }

                let uma_heap_gib = if is_integrated {
                    let heap_max = dev_local_gib.max(host_vis_gib);
                    (heap_max > 1.0).then_some(heap_max.min(effective_budget_gib))
                } else {
                    None
                };

                gpus.push(DetectedGpu {
                    index: gpus.len(),
                    name: d.name,
                    vendor,
                    backend: BackendKind::Vulkan,
                    is_integrated,
                    vram_total_gib,
                    vram_free_gib: if is_integrated { ram_available_gib } else { None },
                    effective_budget_gib,
                    uma_heap_gib,
                    detail,
                    cuda_cc: None,
                    supports_asr,
                });
            }
        }
    }

    if gpus.is_empty() {
        notes.push("No CUDA or Vulkan GPUs detected. Ensure GPU drivers (libcuda.so.1 or Vulkan ICD) are installed.".into());
    }

    HostInfo {
        os: "Linux".into(),
        os_version,
        arch,
        cpu_model,
        ram_total_gib,
        ram_available_gib,
        gpus,
        matched_target_id,
        notes,
        cpu_asr,
        cpu_simd,
        cpu_threads,
    }
}

#[cfg(target_os = "linux")]
fn read_linux_os_version() -> Option<String> {
    let text = std::fs::read_to_string("/etc/os-release").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("PRETTY_NAME=") {
            return Some(rest.trim_matches('"').to_string());
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_cpu_model() -> Option<String> {
    let text = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("model name") {
            if let Some((_, val)) = rest.split_once(':') {
                let s = val.trim();
                if !s.is_empty() {
                    return Some(s.to_string());
                }
            }
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn read_linux_meminfo() -> (f64, Option<f64>) {
    let Ok(text) = std::fs::read_to_string("/proc/meminfo") else {
        return (0.0, None);
    };
    let mut total_kib: Option<u64> = None;
    let mut avail_kib: Option<u64> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next().and_then(|s| s.parse().ok());
        }
    }
    let total = total_kib.map(|k| k as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    let avail = avail_kib.map(|k| k as f64 / (1024.0 * 1024.0));
    (total, avail)
}

#[cfg(target_os = "linux")]
fn read_cgroup_v2_limit_gib() -> Option<f64> {
    let raw = std::fs::read_to_string("/sys/fs/cgroup/memory.max").ok()?;
    let trimmed = raw.trim();
    if trimmed == "max" {
        return None;
    }
    let bytes: u64 = trimmed.parse().ok()?;
    Some(bytes as f64 / GIB)
}

#[cfg(target_os = "linux")]
fn read_amd_ttm_limit_gib() -> Option<f64> {
    let raw = std::fs::read_to_string("/sys/module/ttm/parameters/pages_limit").ok()?;
    let pages: u64 = raw.trim().parse().ok()?;
    if pages == 0 {
        return None;
    }
    Some((pages * 4096) as f64 / GIB)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mock_mac(total_gib: f64, ws_gib: f64) -> HostInfo {
        HostInfo {
            os: "macOS".into(),
            os_version: Some("15.4".into()),
            arch: "aarch64".into(),
            cpu_model: Some("Apple M4 Max".into()),
            ram_total_gib: total_gib,
            ram_available_gib: Some(ws_gib * 0.9),
            gpus: vec![DetectedGpu {
                index: 0,
                name: "Apple M4 Max".into(),
                vendor: GpuVendor::Apple,
                backend: BackendKind::Metal,
                is_integrated: true,
                vram_total_gib: total_gib,
                vram_free_gib: Some(ws_gib * 0.9),
                effective_budget_gib: ws_gib,
                uma_heap_gib: None,
                detail: "Apple9 family, Metal 3, UMA".into(),
                cuda_cc: None,
                supports_asr: true,
            }],
            matched_target_id: Some("apple-silicon"),
            notes: Vec::new(),
            cpu_asr: false,
            cpu_simd: None,
            cpu_threads: 1,
        }
    }

    fn mock_cuda_pair(name: &str, vram_gib: f64, cc: (i32, i32), target: &'static str, count: usize) -> HostInfo {
        let gpus = (0..count)
            .map(|i| DetectedGpu {
                index: i,
                name: name.into(),
                vendor: GpuVendor::Nvidia,
                backend: BackendKind::Cuda,
                is_integrated: false,
                vram_total_gib: vram_gib,
                vram_free_gib: Some(vram_gib - 0.5),
                effective_budget_gib: vram_gib,
                uma_heap_gib: None,
                detail: format!("sm_{}{}", cc.0, cc.1),
                cuda_cc: Some(cc),
                supports_asr: true,
            })
            .collect();
        HostInfo {
            os: "Linux".into(),
            os_version: Some("Ubuntu 24.04".into()),
            arch: "x86_64".into(),
            cpu_model: Some("AMD Ryzen 9".into()),
            ram_total_gib: 64.0,
            ram_available_gib: Some(54.0),
            gpus,
            matched_target_id: Some(target),
            notes: Vec::new(),
            cpu_asr: false,
            cpu_simd: None,
            cpu_threads: 1,
        }
    }

    #[test]
    fn intel_uma_streaming_estimate() {
        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        let opts = ProbeOptions { ctx: 1024, show_all: true, ..Default::default() };
        for integrated in [true, false] {
            host.gpus[0].is_integrated = integrated;
            let rows = evaluate_fit(&host, &opts);
            let q8 = rows.iter().find(|e| e.model.name == "Qwen3.6-35B-A3B" && e.quant.name == "Q8_0").unwrap();
            assert_eq!(q8.status == FitStatus::StreamingMoe, integrated);
            assert!(rows.iter().filter(|e| e.status == FitStatus::StreamingMoe).all(|e| integrated && matches!(e.model.arch, "qwen4exp" | "qwen35moe")));
        }
        host.gpus[0].is_integrated = true;
        host.ram_available_gib = Some(1.0);
        assert!(evaluate_fit(&host, &opts).iter().all(|e| e.status != FitStatus::StreamingMoe));
    }

    #[test]
    fn amd_strix_uma_streaming_estimate() {
        let mut host = mock_mac(60.4, 52.4);
        host.os = "Linux".into();
        host.arch = "x86_64".into();
        host.matched_target_id = Some("amd-rdna-apu");
        host.ram_available_gib = Some(50.0);
        host.gpus[0].name = "AMD Radeon 890M Graphics (RADV STRIX1)".into();
        host.gpus[0].vendor = GpuVendor::Amd;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].uma_heap_gib = Some(36.29);
        let opts = ProbeOptions { ctx: 8192, show_all: true, ..Default::default() };
        let rows = evaluate_fit(&host, &opts);
        // Even with 50 GiB RAM free and 52.4 GiB TTM, RADV's 36.29 GiB UMA heap (~34.48 GiB safe budget)
        // matches `serve` / `info`: Q4/IQ4 fit resident while Q8_0 (37.2–38.1 GiB) selects StreamingMoe.
        let q4_iq4 = rows.iter().find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "IQ4_XS").unwrap();
        assert_eq!(q4_iq4.status, FitStatus::Recommended);
        for id in ["qwen4-35b-a3b", "qwen36-35b-a3b"] {
            let q8 = rows.iter().find(|e| e.model.id == id && e.quant.name == "Q8_0").unwrap();
            assert_eq!(q8.status, FitStatus::StreamingMoe, "{id} Q8_0 must report StreamingMoe on 64 GiB Strix Point");
        }
        // Discrete RDNA dGPU with 24 GiB VRAM never advertises UMA MoE streaming.
        host.matched_target_id = Some("amd-rdna-dgpu");
        host.gpus[0].is_integrated = false;
        host.gpus[0].effective_budget_gib = 24.0;
        host.gpus[0].uma_heap_gib = None;
        assert!(evaluate_fit(&host, &opts).iter().all(|e| e.status != FitStatus::StreamingMoe));
        // Tight cgroup (1 GiB free) on Strix APU marks oversized MoE unrunnable.
        host.matched_target_id = Some("amd-rdna-apu");
        host.gpus[0].is_integrated = true;
        host.gpus[0].effective_budget_gib = 52.4;
        host.gpus[0].uma_heap_gib = Some(36.29);
        host.ram_available_gib = Some(1.0);
        assert!(evaluate_fit(&host, &opts).iter().all(|e| e.status != FitStatus::StreamingMoe));
    }

    #[test]
    fn vulkan_asr_needs_more_than_a_memory_fit() {
        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        for supported in [false, true] {
            host.gpus[0].supports_asr = supported;
            let rows = evaluate_fit(&host, &ProbeOptions::default());
            assert_eq!(rows.iter().any(|e| e.model.kind == ModelKind::Asr), supported);
            assert!(rows.iter().any(|e| e.model.kind == ModelKind::Llm));
            let opts = ProbeOptions { kind: Some(ModelKind::Asr), show_all: true, ..Default::default() };
            let text = render_probe(&host, &opts).unwrap();
            if !supported {
                assert!(text.contains("ASR unavailable"));
                assert!(!text.contains("memory budget; pass"));
            } else {
                assert!(text.contains("Whisper Large v3 Turbo") && text.contains("Cohere Transcribe 2.0 Nano"));
            }
        }
    }

    #[test]
    fn diariser_is_runnable_on_apple_silicon_and_blackwell() {
        let mac = evaluate_fit(&mock_mac(16.0, 11.5), &ProbeOptions::default());
        let row = mac.iter().find(|e| e.model.id == "nemotron-3-diarization").expect("diariser on apple-silicon");
        assert!(row.status.runnable());
        let text = render_probe(&mock_mac(16.0, 11.5), &ProbeOptions { kind: Some(ModelKind::Asr), ..Default::default() }).unwrap();
        assert!(text.contains("Nemotron-3-Diarization"));
        let marked = |t: &str, name: &str| t.lines().any(|l| l.contains(name) && l.contains("diariser only"));
        assert!(marked(&text, "Nemotron-3-Diarization"), "diariser row must say it only diarises:\n{text}");
        assert!(!marked(&text, "Cohere Transcribe 2.0"), "a transcribing row must not carry the marker");
        assert!(text.contains("Cohere Transcribe 2.0"));

        for (name, vram) in [
            ("NVIDIA RTX PRO 6000 Blackwell", 96.0),
            ("NVIDIA GeForce RTX 5090", 32.0),
            ("NVIDIA GeForce RTX 5060 Ti", 16.0),
        ] {
            let bw = mock_cuda_pair(name, vram, (12, 0), "nvidia-blackwell", 1);
            let rows = evaluate_fit(&bw, &ProbeOptions::default());
            let row = rows
                .iter()
                .find(|e| e.model.id == "nemotron-3-diarization")
                .unwrap_or_else(|| panic!("diariser must be listed on {name}"));
            assert!(row.status.runnable(), "{name}");
            let bw_text = render_probe(&bw, &ProbeOptions { kind: Some(ModelKind::Asr), ..Default::default() }).unwrap();
            assert!(marked(&bw_text, "Nemotron-3-Diarization"), "{name}:\n{bw_text}");
        }

        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].supports_asr = true;
        let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
        assert!(!rows.iter().any(|e| e.model.id == "nemotron-3-diarization"));
        for (target, cc) in [("nvidia-ampere", (8, 6)), ("nvidia-dgx-spark", (12, 1))] {
            let cuda = mock_cuda_pair("CUDA", 24.0, cc, target, 1);
            let rows = evaluate_fit(&cuda, &ProbeOptions { show_all: true, ..Default::default() });
            assert!(!rows.iter().any(|e| e.model.id == "nemotron-3-diarization"), "{target}");
        }
        let cpu = evaluate_fit(&cpu_only_host(32.0), &ProbeOptions { show_all: true, ..Default::default() });
        assert!(!cpu.iter().any(|e| e.model.id == "nemotron-3-diarization"));
    }

    #[test]
    fn glimmer_mac_fit_and_window() {
        let opts = ProbeOptions::default();
        let small = evaluate_fit(&mock_mac(16.0, 12.0), &opts);
        let variants: Vec<_> = small.iter().filter(|e| e.model.arch == "muse-glimmer").map(|e| e.quant.name).collect();
        for name in ["IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M"] {
            assert!(variants.contains(&name), "missing {name}");
        }
        assert!(!variants.contains(&"IQ3_S"));
        let roomy = evaluate_fit(&mock_mac(64.0, 48.0), &opts);
        let all: Vec<_> = roomy.iter().filter(|e| e.model.arch == "muse-glimmer").collect();
        assert_eq!(all.len(), 14);
        assert!(all.iter().any(|e| e.quant.name == "Q8_0" && e.status.runnable()));
        let large = evaluate_fit(&mock_mac(32.0, 24.0), &opts);
        let g = large.iter().find(|e| e.model.arch == "muse-glimmer").unwrap();
        let longer = estimate_mem_gib(g.model, g.quant, opts.ctx + 8192, 1, 1);
        assert!((longer - g.est_mem_per_gpu_gib - 13.0 / 128.0).abs() < 1e-9);
    }

    #[test]
    fn glimmer_blackwell_nvfp4_fit_and_recommendation() {
        let host = mock_cuda_pair("NVIDIA RTX PRO 6000 Blackwell", 96.0, (12, 0), "nvidia-blackwell", 1);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 131_072, ..Default::default() });
        let nv = entries
            .iter()
            .find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "NVFP4")
            .expect("missing Muse Glimmer 1.5 NVFP4 on nvidia-blackwell");
        assert!(nv.status.runnable());
        assert!(nv.quant.recommended);
    }

    #[test]
    fn glimmer_cuda_tp_is_limited_by_quant_and_engine() {
        let opts = ProbeOptions { show_all: true, ..Default::default() };
        for (budget, tp, runnable) in [(24.0, 1, true), (10.0, 2, true), (6.0, 4, true), (4.0, 4, false)] {
            let host = mock_cuda_pair("RTX 3090", budget, (8, 6), "nvidia-ampere", 8);
            assert_eq!(host.supported_tp_degrees(), [1, 2, 4, 8]);
            let entries = evaluate_fit(&host, &opts);
            assert!(entries.iter().all(|e| e.tp != 4 || e.model.arch == "muse-glimmer"));
            let glimmer = entries.iter().filter(|e| e.model.arch == "muse-glimmer");
            assert!(glimmer.clone().all(|e| e.tp == 1 || e.quant.name == "Q4_K"));
            let rows: Vec<_> = glimmer.filter(|e| e.quant.name == "Q4_K").collect();
            assert_eq!(rows.len(), 1);
            assert_eq!((rows[0].quant.name, rows[0].tp, rows[0].status.runnable()), ("Q4_K", tp, runnable));
            assert!(rows[0].hint.contains("greedy-only"));
        }
        let host = mock_cuda_pair("RTX 5060 Ti", 16.0, (12, 0), "nvidia-blackwell", 2);
        let entries = evaluate_fit(&host, &opts);
        let nv = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "NVFP4").unwrap();
        assert_eq!(nv.tp, 2);
        assert!(nv.status.runnable());
        let q4k = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q4_K").unwrap();
        assert_eq!(q4k.tp, 2);
        assert!(q4k.status.runnable());
        let q5k = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q5_K_M").unwrap();
        assert_eq!(q5k.tp, 2);
        assert!(q5k.status.runnable());
        let multi_slot = ProbeOptions { slots: 2, ..opts };
        assert!(!evaluate_fit(&host, &multi_slot).iter().any(|e| e.model.arch == "muse-glimmer"));
    }

    #[test]
    fn mac_128gb_fits_nemochonk() {
        let host = mock_mac(128.0, 107.5);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 32_768, ..Default::default() });
        let nc = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b")
            .expect("missing NemoChonk on 128 GiB Apple Silicon");
        assert!(nc.status.runnable());
        assert!(nc.quant.recommended);
    }

    #[test]
    fn mac_64gb_too_small_for_nemochonk() {
        let host = mock_mac(64.0, 48.0);
        let entries = evaluate_fit(&host, &ProbeOptions { show_all: true, ctx: 32_768, ..Default::default() });
        let nc = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b")
            .expect("expected NemoChonk entry when show_all=true");
        assert!(!nc.status.runnable());
    }

    #[test]
    fn mac_16gb_fits_small_models_and_asr_but_not_qwen4_q8() {
        let host = mock_mac(16.0, 11.5);
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        assert!(entries.iter().any(|e| e.model.id == "qwen35-4b" && e.status.runnable()));
        let hy: Vec<_> = entries.iter().filter(|e| e.model.arch == "hunyuan-dense").collect();
        assert_eq!(hy.len(), 2);
        assert!(hy.iter().all(|e| {
            e.status.runnable()
                && e.quant
                    .hardware_ids
                    .contains(&"apple-silicon")
                && e.quant.hardware_ids.contains(&"intel-arc")
                && e.quant.hardware_ids.contains(&"nvidia-ampere")
        }));
        let cuda_host = mock_cuda_pair("Ampere", 24.0, (8, 6), "nvidia-ampere", 1);
        let cuda_entries = evaluate_fit(&cuda_host, &ProbeOptions::default());
        assert!(
            cuda_entries.iter().any(|e| e.model.arch == "hunyuan-dense" && e.status.runnable()),
            "Hy-MT3 CUDA engine must be advertised as runnable on Ampere"
        );
        assert!(entries.iter().any(|e| e.model.id == "flint-v1.1" && e.quant.name == "IQ4_XS" && e.status.runnable()));
        assert!(entries.iter().any(|e| e.model.kind == ModelKind::Asr && e.status.runnable()));
        assert!(!entries.iter().any(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "Q8_0"));
    }

    #[test]
    fn hf_mxfp8_only_uses_supported_cuda_tp_degrees() {
        for (vram, count, want_tp) in [(48.0, 1, Some(1)), (24.0, 2, Some(2)), (16.0, 8, None)] {
            let host = mock_cuda_pair("Ampere", vram, (8, 6), "nvidia-ampere", count);
            let entries = evaluate_fit(&host, &ProbeOptions::default());
            let fit = entries.iter().find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "MXFP8");
            assert_eq!(fit.map(|e| e.tp), want_tp);
            if let Some(f) = fit {
                assert!(f.hint.contains("host PLE"), "48GB/2x24GB MXFP8 hint must report host PLE: {}", f.hint);
            }
        }
    }

    #[test]
    fn dual_5060ti_unlocks_tp2_for_qwen4_nvfp4() {
        let host = mock_cuda_pair("RTX 5060 Ti", 16.0, (12, 0), "nvidia-blackwell", 2);
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        let qwen4_nvfp4 = entries
            .iter()
            .find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "NVFP4")
            .expect("Qwen4 NVFP4 should fit with TP=2 on 2x 16GB RTX 5060 Ti");
        assert_eq!(qwen4_nvfp4.tp, 2);
        assert!(qwen4_nvfp4.status.runnable());
        assert!(qwen4_nvfp4.hint.contains("--tp 2"));
    }

    #[test]
    fn dual_5060ti_unlocks_tp2_for_nemotron_lightning() {
        let host = mock_cuda_pair("RTX 5060 Ti", 16.0, (12, 0), "nvidia-blackwell", 2);
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        let q4m = entries
            .iter()
            .find(|e| e.model.id == "nemotron-35-lightning-30b-a3b" && e.quant.name == "Q4_K_M")
            .expect("Nemotron-3.5-Lightning Q4_K_M should fit at TP=2 on 2x 16GB RTX 5060 Ti");
        assert_eq!(q4m.tp, 2);
        assert!(q4m.status.runnable());
        assert!(q4m.hint.contains("--tp 2"));
        let q40 = entries
            .iter()
            .find(|e| e.model.id == "nemotron-35-lightning-30b-a3b" && e.quant.name == "Q4_0")
            .expect("Nemotron-3.5-Lightning Q4_0 should fit at TP=2");
        assert_eq!(q40.tp, 2);
        assert!(q40.status.runnable());
    }

    #[test]
    fn render_probe_json_and_text_split_llm_and_asr() {
        let host = mock_mac(64.0, 48.0);
        let text = render_probe(&host, &ProbeOptions::default()).unwrap();
        assert!(text.contains("LLM Models"));
        assert!(text.contains("ASR Models"));
        assert!(text.contains("Qwen4-35B-A3B"));
        assert!(text.contains("Whisper Large v3"));

        let json_str = render_probe(
            &host,
            &ProbeOptions {
                json: true,
                ..ProbeOptions::default()
            },
        )
        .unwrap();
        let v: Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(v["matched_target"]["id"], "apple-silicon");
        assert!(!v["models"]["llm"].as_array().unwrap().is_empty());
        let asr_rows = v["models"]["asr"].as_array().unwrap();
        assert_eq!(asr_rows.len(), 21); // 5 transcribers x 4 presets + the diariser's one f16 row
        let mut asr_models: Vec<&str> = asr_rows.iter().map(|r| r["model_id"].as_str().unwrap()).collect();
        asr_models.sort_unstable();
        asr_models.dedup();
        assert_eq!(asr_models.len(), 6);
        let diar: Vec<_> = asr_rows.iter().filter(|r| r["model_id"] == "nemotron-3-diarization").collect();
        assert_eq!(diar.len(), 1);
        assert_eq!(diar[0]["transcribes"], false);
        assert_eq!(diar[0]["runnable"], true);
        for (id, minimum) in [("cohere-transcribe-2.0", 4.02), ("whisper-large-v3", 2.65)] {
            let row = asr_rows.iter().find(|r| r["model_id"] == id && r["quant"] == "hybrid").unwrap();
            assert!(row["est_mem_per_gpu_gib"].as_f64().unwrap() >= minimum);
            assert_eq!(row["supports_translate"], id == "whisper-large-v3");
        }
    }

    fn cpu_only_host(ram_gib: f64) -> HostInfo {
        HostInfo {
            os: "Linux".into(),
            os_version: Some("Ubuntu 24.04".into()),
            arch: "x86_64".into(),
            cpu_model: Some("AMD Ryzen".into()),
            ram_total_gib: ram_gib,
            ram_available_gib: Some(ram_gib - 0.5),
            gpus: Vec::new(),
            matched_target_id: None,
            notes: Vec::new(),
            cpu_asr: true,
            cpu_simd: Some("avx2"),
            cpu_threads: 4,
        }
    }

    #[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "cpu")))]
    #[test]
    fn probe_hides_cpu_asr_without_asr_feature() {
        assert!(!detect_cpu_asr().0, "CLI without ASR feature must not advertise CPU ASR");
    }

    #[test]
    fn cpu_only_host_probe_lists_cpu_asr_rows() {
        let host = cpu_only_host(4.0);
        let opts = ProbeOptions { kind: Some(ModelKind::Asr), ..Default::default() };
        let entries = evaluate_fit(&host, &opts);
        assert_eq!(
            entries.len(),
            23,
            "expected 7 Nano + 4 Full + 7 Whisper Turbo + 5 fitting Whisper Large v3 CPU rows, got {}",
            entries.len()
        );
        let count = |id: &str| entries.iter().filter(|e| e.model.id == id).count();
        assert_eq!(count("cohere-transcribe-2.0-nano"), 7);
        assert_eq!(count("cohere-transcribe-2.0"), 4);
        assert_eq!(count("whisper-large-v3-turbo"), 7);
        assert_eq!(count("whisper-large-v3"), 5);
        for e in &entries {
            assert!(
                matches!(
                    e.model.id,
                    "cohere-transcribe-2.0-nano"
                        | "cohere-transcribe-2.0"
                        | "whisper-large-v3-turbo"
                        | "whisper-large-v3"
                ),
                "unexpected CPU ASR model {}",
                e.model.id
            );
            assert_eq!(e.target_id, "x86-cpu");
            assert_eq!(e.memory_model, MemoryModel::SystemRam);
            assert_eq!(e.tp, 1);
            assert!(e.status.runnable());
            assert!((e.budget_gib - 3.5).abs() < 1e-6);
        }
        let text = render_probe(&host, &opts).unwrap();
        assert!(text.contains("ASR Models"));
        assert!(text.contains("Cohere Transcribe 2.0 Nano"));
        assert!(text.contains("Cohere Transcribe 2.0 Full"));
        assert!(text.contains("Whisper Large v3 Turbo"));
        assert!(text.contains("Whisper Large v3"));
        assert!(!text.contains("ASR unavailable"));

        let json_opts = ProbeOptions { kind: Some(ModelKind::Asr), json: true, ..Default::default() };
        let v: Value = serde_json::from_str(&render_probe(&host, &json_opts).unwrap()).unwrap();
        assert!(v["matched_target"].is_null());
        assert_eq!(v["host"]["cpu_asr"]["supported"], true);
        assert_eq!(v["host"]["cpu_asr"]["simd"], "avx2");
        assert_eq!(v["host"]["cpu_asr"]["threads"], 4);
        assert_eq!(v["host"]["cpu_asr"]["act_q8"], true);
        let (unsigned, signed) = model::cohere_asr_cpu::vnni_capabilities();
        assert_eq!(v["host"]["cpu_asr"]["avx_vnni"], unsigned);
        assert_eq!(v["host"]["cpu_asr"]["avx_vnni_int8"], signed);
        assert_eq!(v["host"]["cpu_asr"]["target_id"], "x86-cpu");
        assert!(text.contains("CPU ASR: avx2 (x86_64, 4 threads, int8-act GEMV)"));
        assert_eq!(text.contains("AVX-VNNI available"), unsigned);
        assert_eq!(text.contains("AVX-VNNI-INT8 available"), signed);
        let rows = v["models"]["asr"].as_array().unwrap();
        assert_eq!(rows.len(), 23);
        for row in rows {
            assert_eq!(row["target_id"], "x86-cpu");
            assert_eq!(row["memory_model"], "system_ram");
            assert!(row["est_mem_gib"].is_number());
            assert!(row["budget_gib"].is_number());
            assert!(row["est_mem_per_gpu_gib"].is_number());
            assert!(row["budget_per_gpu_gib"].is_number());
        }
    }

    #[test]
    fn gpu_without_asr_keeps_llm_and_adds_cpu_asr() {
        let mut host = mock_cuda_pair("T400-like", 8.0, (7, 5), "nvidia-ampere", 1);
        host.arch = "x86_64".into();
        host.gpus[0].supports_asr = false;
        host.cpu_asr = true;
        host.cpu_simd = Some("avx2");
        host.cpu_threads = 4;
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        assert!(entries.iter().any(|e| e.model.kind == ModelKind::Llm));
        let asr: Vec<_> = entries.iter().filter(|e| e.model.kind == ModelKind::Asr).collect();
        assert_eq!(asr.len(), 28);
        assert!(asr.iter().all(|e| matches!(e.model.id,
            "cohere-transcribe-2.0-nano"
                | "cohere-transcribe-2.0"
                | "whisper-large-v3-turbo"
                | "whisper-large-v3"
        ) && e.target_id == "x86-cpu"));
        let text = render_probe(&host, &ProbeOptions::default()).unwrap();
        assert!(!text.contains("ASR unavailable"));
        assert!(text.contains("Cohere Transcribe 2.0 Nano"));
        assert!(text.contains("Cohere Transcribe 2.0 Full"));
        assert!(text.contains("Whisper Large v3 Turbo"));
        assert!(text.contains("--device cpu"));
        let json_str = render_probe(&host, &ProbeOptions { json: true, ..Default::default() }).unwrap();
        let v: Value = serde_json::from_str(&json_str).unwrap();
        assert!(!v["models"]["llm"].as_array().unwrap().is_empty());
        assert_eq!(v["models"]["asr"].as_array().unwrap().len(), 28);

        host.cpu_asr = false;
        host.cpu_simd = None;
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        assert!(!entries.iter().any(|e| e.model.kind == ModelKind::Asr));
        let text = render_probe(&host, &ProbeOptions::default()).unwrap();
        assert!(text.contains("ASR unavailable"));
    }

    #[test]
    fn dgx_spark_gb10_fits_qwen4_and_flash_next() {
        let host = HostInfo {
            os: "Linux".into(),
            os_version: Some("Ubuntu 24.04".into()),
            arch: "aarch64".into(),
            cpu_model: Some("NVIDIA Grace".into()),
            ram_total_gib: 128.0,
            ram_available_gib: Some(118.0),
            gpus: vec![DetectedGpu {
                index: 0,
                name: "NVIDIA GB10".into(),
                vendor: GpuVendor::Nvidia,
                backend: BackendKind::Cuda,
                is_integrated: true,
                vram_total_gib: 128.0,
                vram_free_gib: Some(118.0),
                effective_budget_gib: 115.2,
                uma_heap_gib: None,
                detail: "sm_121, 48 SMs, UMA".into(),
                cuda_cc: Some((12, 1)),
                supports_asr: true,
            }],
            matched_target_id: Some("nvidia-dgx-spark"),
            notes: Vec::new(),
            cpu_asr: false,
            cpu_simd: None,
            cpu_threads: 1,
        };
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        assert!(entries.iter().any(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "NVFP4" && e.status == FitStatus::Recommended));
        assert!(entries.iter().any(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "UD-IQ2_M" && e.status.runnable()));
        let gb10_mxfp8 = entries.iter().find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "MXFP8").expect("GB10 MXFP8 entry");
        assert!(gb10_mxfp8.hint.contains("auto GPU PLE") && !gb10_mxfp8.hint.contains("host PLE"), "contradictory GB10 MXFP8 hint: {}", gb10_mxfp8.hint);
        assert!(entries.iter().any(|e| e.model.id == "qwen38-flash-next" && e.quant.name == "IQ4_XS" && e.status.runnable()));
        let tts_text = render_probe(
            &host,
            &ProbeOptions {
                kind: Some(ModelKind::Tts),
                ..Default::default()
            },
        )
        .unwrap();
        assert!(tts_text.contains("GPU TTS currently targets Apple Silicon Metal"));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_live_host_probe_succeeds() {
        let host = detect_host();
        assert_eq!(host.os, "macOS");
        assert!(host.ram_total_gib > 4.0);
        assert!(host.ram_available_gib.unwrap_or(0.0) > 0.0);
    }

    #[test]
    fn mac_16gb_surfaces_oversized_35b_moe_via_nvme_streaming_but_rejects_oversized_dense() {
        let host = mock_mac(16.0, 11.84);
        let entries = evaluate_fit(&host, &ProbeOptions::default());
        // Qwen4-35B-A3B Q4_K_M (~21 GiB total) exceeds 11.84 GiB working set, so it becomes runnable via `StreamingMoe`!
        let q4_q4k = entries
            .iter()
            .find(|e| e.model.arch == "qwen4exp" && e.quant.name.starts_with("Q4_K"))
            .expect("Qwen4-35B-A3B Q4_K should be runnable via StreamingMoe on 16 GiB Mac");
        assert_eq!(q4_q4k.status, FitStatus::StreamingMoe);
        assert!(q4_q4k.status.runnable());
        assert!(q4_q4k.hint.contains("NVMe MoE expert streaming"));

        // Meanwhile a 30B dense model at Q4_K (~18 GiB dense trunk) must remain unrunnable on 16 GiB Mac!
        assert!(
            !entries
                .iter()
                .any(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q4_K"),
            "30B dense Q4_K must not be marked runnable via MoE streaming"
        );
    }
}
