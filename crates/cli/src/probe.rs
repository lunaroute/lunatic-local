//! Local hardware detection and model/quantization fit evaluator (`lunatic-local probe`).
//!
//! Supports macOS (Apple Silicon Metal + unified memory) and Linux (NVIDIA CUDA multi-GPU /
//! DGX Spark UMA, AMD RDNA Vulkan RADV discrete & UMA/TTM, Intel Arc Vulkan ANV discrete & UMA).

use crate::catalog::{
    estimate_mem_gib, find_hardware, BackendKind, MemoryModel, ModelKind, ModelSpec, QuantEntry,
    MODELS, QWEN35_MAX_SLOTS,
};
use anyhow::{anyhow, bail, ensure, Context as _, Result};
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
pub struct RoceRailSummary {
    pub dev_name: String,
    pub port_num: u8,
    pub netdev: String,
    pub ipv4: Option<String>,
    pub active_mtu: u32,
    pub rate: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ClusterProbeInfo {
    pub peer: String,
    pub peer_system: Option<String>,
    pub combined_ram_total_gib: f64,
    pub combined_effective_budget_gib: f64,
    pub per_node_budget_gib: f64,
    pub rails: Vec<RoceRailSummary>,
}

#[derive(Debug, Clone)]
pub struct PeerProbeSummary {
    pub system: Option<String>,
    pub ram_total_gib: f64,
    pub ram_available_gib: Option<f64>,
    pub matched_target_id: Option<String>,
    pub primary_gpu: Option<DetectedGpu>,
}

#[derive(Debug, Clone)]
pub struct HostInfo {
    pub os: String,
    pub os_version: Option<String>,
    pub arch: String,
    pub cpu_model: Option<String>,
    /// DMI / device-tree system identity (e.g. `NVIDIA DGX Spark (P4242)`).
    pub system_model: Option<String>,
    pub ram_total_gib: f64,
    pub ram_available_gib: Option<f64>,
    pub gpus: Vec<DetectedGpu>,
    pub matched_target_id: Option<&'static str>,
    pub notes: Vec<String>,
    pub cpu_asr: bool,
    pub cpu_simd: Option<&'static str>,
    pub cpu_threads: usize,
    pub cluster: Option<ClusterProbeInfo>,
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
            let target = find_hardware(target_id);
            let memory_model = target.map(|t| t.memory_model).unwrap_or(MemoryModel::Unified);
            let is_cuda = target.is_some_and(|t| t.backend == BackendKind::Cuda);
            let uma = matches!(target_id, "intel-arc" | "amd-rdna-apu")
                && host.primary_gpus().first().is_some_and(|g| g.is_integrated);
            let n_gpus = host.primary_gpus().len();
            for model in MODELS {
                if model.kind == ModelKind::Asr && !gpu_asr {
                    continue;
                }
                if let Some(k) = opts.kind {
                    if model.kind != k {
                        continue;
                    }
                }
                if model.arch == "muse-glimmer" {
                    let is_cuda_hw = matches!(
                        target_id,
                        "nvidia-blackwell" | "nvidia-dgx-spark" | "nvidia-n1x" | "nvidia-ampere"
                    );
                    let slots_ok = if is_cuda_hw {
                        (1..=64).contains(&opts.slots)
                    } else if target_id == "apple-silicon" {
                        (1..=4).contains(&opts.slots)
                    } else {
                        opts.slots == 1
                    };
                    if !slots_ok || !(1..=1_048_576).contains(&opts.ctx) {
                        continue;
                    }
                }
                if matches!(model.arch, "nemochonk" | "glm5_next") && opts.slots != 1 {
                    continue;
                }
                // Qwen35/Qwen36 batch `--slots 1..64` on CUDA `TP = 1`, and `--slots 1..8` greedy on
                // Apple Silicon Metal; Qwen4 GGUF batches `--slots 1..64` on CUDA `TP = 1|2|4` and
                // `--slots 1..8` on Apple Silicon Metal.
                let batches_here = model.batches_slots_on(target_id, 1);
                let mac_multislot = target_id == "apple-silicon"
                    && matches!(model.arch, "qwen35" | "qwen35moe" | "qwen4exp")
                    && opts.slots <= 8;
                if opts.slots > 1
                    && (matches!(model.arch, "qwen35" | "qwen35moe") || (model.arch == "qwen4exp" && (batches_here || target_id == "apple-silicon")))
                    && !(opts.slots as usize <= QWEN35_MAX_SLOTS && batches_here)
                    && !mac_multislot
                {
                    continue;
                }
                // One slot, and at most the trained context (`serve` refuses more at load).
                if model.arch == "dory2" && (opts.slots != 1 || !(1..=262_144).contains(&opts.ctx)) {
                    continue;
                }
                if model.arch == "neutrino2" && (opts.slots != 1 || !(1..=131_072).contains(&opts.ctx)) {
                    continue;
                }
                if model.arch == "pplx-decider-v4" && (opts.slots != 1 || !(1..=262_144).contains(&opts.ctx)) {
                    continue;
                }
                for quant in model.quants {
                    if !quant.hardware_ids.contains(&target_id) {
                        continue;
                    }

                    let mut best: Option<FitEntry> = None;
                    let is_cluster = host.cluster.is_some();
                    let peer_label = host.cluster.as_ref().map(|c| c.peer.as_str());
                    for &tp in &tp_degrees {
                        if is_cluster && tp > 1 && opts.slots > 1 {
                            continue;
                        }
                        let supported = if model.arch == "qwen4exp" && matches!(quant.name, "MXFP8" | "NVFP4") {
                            matches!(tp, 1 | 2) && !(opts.slots > 1 && is_cuda && tp > 1)
                        } else if model.arch == "qwen4exp" {
                            matches!(tp, 1 | 2 | 4)
                        } else if model.arch == "muse-glimmer" {
                            if opts.slots > 1 {
                                tp == 1
                            } else {
                                tp == 1
                                    || (matches!(quant.name, "Q4_K" | "Q8_0") && matches!(tp, 2 | 4))
                                    || (quant.name == "Q5_K_M"
                                        && matches!(target_id, "nvidia-blackwell" | "nvidia-dgx-spark")
                                        && matches!(tp, 2 | 4))
                                    || (quant.name == "NVFP4"
                                        && matches!(target_id, "nvidia-blackwell" | "nvidia-dgx-spark")
                                        && tp == 2)
                            }
                        } else if model.arch == "inkling2_loop" {
                            matches!(tp, 1 | 2 | 4)
                        } else if model.arch == "nemochonk" {
                            matches!(tp, 1 | 2 | 4)
                        } else if matches!(model.arch, "qwen35" | "qwen35moe") {
                            // Batched slots are TP=1 only.
                            tp == 1 || (opts.slots == 1 && model.supports_tp && tp != 4)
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
                        let est = estimate_mem_gib(model, quant, opts.ctx, opts.slots, tp, is_cuda);
                        let ratio = if budget > 0.0 { est / budget } else { f64::INFINITY };
                        let status = if ratio <= 0.80 && quant.recommended {
                            FitStatus::Recommended
                        } else if ratio <= 0.90 {
                            FitStatus::Fits
                        } else if ratio <= 0.98 {
                            FitStatus::Tight
                        } else if tp == 1
                            && (target_id == "apple-silicon" || uma || is_cuda)
                            && matches!(model.arch, "qwen4exp" | "qwen35moe" | "nemochonk")
                            // `--slots > 1` cannot combine with NVMe expert streaming (load error on CUDA).
                            && !(model.arch == "qwen4exp" && is_cuda && opts.slots > 1)
                            && !matches!(quant.name, "MXFP8" | "MXFP4+MXFP8")
                            && !(model.arch == "nemochonk" && target_id != "apple-silicon")
                        {
                            // Catalog estimate only: info validates the actual scales, strides and verify width.
                            let non_weight_gib = (est - quant.weights_gib).max(0.4);
                            let (trunk_frac, min_pool_frac) = if model.arch == "nemochonk" {
                                (0.115, 0.22)
                            } else {
                                (0.18, 0.25)
                            };
                            let pinned_trunk_gib = quant.weights_gib * trunk_frac;
                            let routed_gib = quant.weights_gib * (1.0 - trunk_frac);
                            let min_pool_gib = if uma && model.arch != "nemochonk" {
                                0.5
                            } else {
                                (routed_gib * min_pool_frac).max(1.0)
                            };
                            let min_stream_gib = pinned_trunk_gib + non_weight_gib + min_pool_gib;
                            if budget > 0.0 && min_stream_gib <= budget * 0.95 {
                                FitStatus::StreamingMoe
                            } else {
                                FitStatus::TooLarge
                            }
                        } else {
                            FitStatus::TooLarge
                        };
                        let hint = build_hint(model, quant, target_id, tp, n_gpus, est, budget, status, peer_label);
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
                        if status.runnable() && status != FitStatus::StreamingMoe {
                            best = Some(entry);
                            break;
                        }
                        if status == FitStatus::StreamingMoe
                            || best.as_ref().is_none_or(|b| b.status != FitStatus::StreamingMoe)
                        {
                            best = Some(entry);
                        }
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
                let est = estimate_mem_gib(model, quant, opts.ctx, opts.slots, 1, false);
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
                let hint = build_hint(model, quant, "x86-cpu", 1, 0, est, budget, status, None);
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
    n_gpus: usize,
    est: f64,
    budget: f64,
    status: FitStatus,
    peer: Option<&str>,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    if model.arch == "qwen4exp" && quant.name == "MXFP8" {
        let ple_mode = if tp == 1 && budget >= 75.0 { "auto GPU PLE" } else { "host PLE" };
        parts.push(format!("HF FP8; {ple_mode}, excludes draft; --nvfp4-moe trades precision for memory"));
    }
    // Qwen4 trunks whose shard-2 PLE cannot stay VRAM-resident at TP=2 need the host-paged table.
    if model.arch == "qwen4exp" && tp == 2 && matches!(quant.name, "Q8_0" | "Q6_K" | "Q4_K_M") {
        parts.push("host paged PLE (--ple-cpu) when half-PLE does not fit".into());
    }
    if model.arch == "qwen4exp" && tp == 4 {
        parts.push("auto 4-way VramSharded PLE".into());
    }
    if model.arch == "qwen4exp" && tp == 1 && matches!(target_id, "amd-rdna-apu" | "amd-rdna-dgpu") {
        parts.push("Linux Vulkan --slots N > 1 runs N concurrent greedy decode slots (M=B rows; sampled/multimodal use c=1)".into());
    }
    if model.arch == "qwen4exp" && tp == 1 && target_id == "apple-silicon" {
        parts.push("Apple Silicon Metal --slots 2..8 concurrent greedy decode (M5+ --slots 2..4 sampled lanes)".into());
    }
    if matches!(model.arch, "qwen35" | "qwen35moe") && tp == 1 && matches!(target_id, "amd-rdna-apu" | "amd-rdna-dgpu") {
        parts.push("Linux Vulkan --slots N > 1 runs N concurrent greedy decode slots (up to 8 rows; sampled/multimodal use c=1)".into());
    }
    if matches!(model.arch, "qwen35" | "qwen35moe") && tp == 1 && target_id == "apple-silicon" {
        parts.push("Apple Silicon Metal --slots 2..8 concurrent greedy decode (sampled/multimodal use c=1)".into());
    }
    // Native TP=4 + hybrid PP x TP scaling hints for Qwen4 / Qwen3.8 when 4+ cards are present.
    if model.arch == "qwen4exp" && tp == 2 && n_gpus >= 4 {
        if model.id == "qwen4-35b-a3b" {
            parts.push("or --tp 4 for 4 GPUs (VramSharded PLE)".into());
        } else {
            let pp = (n_gpus / 2).min(8);
            parts.push(format!("or --pp {pp} --tp 2 for {} GPUs", pp * 2));
        }
    }
    if model.arch == "muse-glimmer" {
        if target_id == "apple-silicon" && model.supports_vision_on(target_id) {
            parts.push("1..4 slots (M5+ NAX); Metal mmproj vision (50L ViT, lazy ~1.6 GiB Q8_0 + ~1.45 GiB scratch on first image); excludes optional DFlash-2 (~1.88 GiB)".into());
        } else if target_id == "intel-arc" && model.supports_vision_on(target_id) {
            parts.push("single slot; Vulkan mmproj vision on Intel Arc XMX (50L ViT, ~1.6 GiB Q8_0 resident from startup, XMX coopmat windowed attention, ~1.3 s ViT encode per 640x488 image; trunk stays K-quant/Q8_0/IQ4_XS GGUF); excludes optional DFlash-2 (~1.88 GiB)".into());
        } else if model.supports_vision_on(target_id) && tp == 1 && !target_id.starts_with("amd-rdna") {
            parts.push("1..64 slots (paged Global KV + batched DFlash-2); lazy CUDA vision (HF/mmproj, 0 MiB idle, +1.97 GiB W8A8 default / +3.78 GiB F16 on first image); excludes optional DFlash-2 (~1.88 GiB)".into());
        } else if model.supports_vision_on(target_id) && tp > 1 && !target_id.starts_with("amd-rdna") {
            parts.push("single slot; lazy CUDA vision on Rank 0 (mmproj, 0 MiB idle, +1.97 GiB W8A8 default / +3.78 GiB F16 on first image); excludes optional DFlash-2 (~1.88 GiB)".into());
        } else if target_id.starts_with("amd-rdna") && model.supports_vision_on(target_id) {
            parts.push("single slot; Vulkan mmproj vision on AMD RDNA Wave32 (50L ViT, ~1.6 GiB Q8_0 resident from startup; trunk stays K-quant/Q8_0/IQ4_XS GGUF); excludes optional DFlash-2 (~1.88 GiB)".into());
        } else {
            parts.push("single-slot text only; excludes optional DFlash-2 (~1.88 GiB)".into());
        }
        if (target_id == "nvidia-ampere" && quant.name == "Q4_K") || tp > 1 {
            parts.push("FP16 KV; greedy-only DFlash-2".into());
        }
        if !matches!(quant.name, "NVFP4" | "Q4_K" | "IQ2_XS" | "Q3_K_M" | "Q8_0" | "IQ4_XS") {
            parts.push("estimated fit; full checkpoint unverified".into());
        }
    }
    if matches!(model.arch, "qwen35" | "qwen35moe" | "qwen4exp") && (model.arch != "qwen4exp" || model.batches_slots_on(target_id, tp)) {
        if peer.is_some() && tp > 1 {
            parts.push("single slot only (--peer TP=2)".into());
        } else if model.batches_slots_on(target_id, tp) {
            parts.push(format!(
                "CUDA TP={tp} --slots 1..{QWEN35_MAX_SLOTS} (batched decode, serial prefill)"
            ));
        } else if target_id != "apple-silicon" {
            parts.push("single slot only".into());
        }
    }
    if tp > 1 {
        if let Some(peer) = peer {
            parts.push(format!("--peer {peer}"));
        } else {
            let devs: Vec<String> = (0..tp).map(|i| i.to_string()).collect();
            parts.push(format!("--tp {tp} --devices {}", devs.join(",")));
        }
    }
    if model.arch == "nemochonk" && target_id == "nvidia-ampere" {
        if tp == 1 && matches!(status, FitStatus::TooLarge) {
            parts.push("2x 3090: --tp 2 (DMix-* GGUF) or 4x 3090: --tp 4".into());
        } else if tp == 2 {
            parts.push("4x 3090: --tp 4".into());
        }
    }
    if model.arch == "qwen4exp" && quant.name == "Q8_0" && target_id == "nvidia-ampere" {
        if tp == 1 {
            parts.push("2x 3090: --tp 2; 4x 3090: --tp 4".into());
        } else if tp == 2 && n_gpus < 4 {
            parts.push("4x 3090 instead: --tp 4".into());
        }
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
            system_model: None,
            ram_total_gib: 0.0,
            ram_available_gib: None,
            gpus: Vec::new(),
            matched_target_id: None,
            notes: vec!["Unsupported OS: lunatic-local currently supports Linux and macOS.".into()],
            cpu_asr: detect_cpu_asr().0,
            cpu_simd: detect_cpu_asr().1,
            cpu_threads: cpu_threads(),
            cluster: None,
        }
    }
}

/// Parse the JSON emitted by a remote `lunatic-local probe --json` invocation.
pub fn parse_peer_probe_json(raw: &str) -> Result<PeerProbeSummary> {
    let v: Value = serde_json::from_str(raw).context("parse peer `probe --json` output")?;
    let ram_total_gib = v["host"]["ram_total_gib"]
        .as_f64()
        .ok_or_else(|| anyhow!("peer probe JSON missing host.ram_total_gib"))?;
    let ram_available_gib = v["host"]["ram_available_gib"].as_f64();
    let system = v["host"]["system"].as_str().map(String::from);
    let matched_target_id = v["matched_target"]["id"].as_str().map(String::from);
    let primary_gpu = v["gpus"]
        .as_array()
        .and_then(|arr| {
            arr.iter()
                .find(|g| g["backend"].as_str() == Some("cuda"))
                .or_else(|| arr.first())
        })
        .map(|g| {
            let vendor = match g["vendor"].as_str().unwrap_or("other") {
                "nvidia" => GpuVendor::Nvidia,
                "apple" => GpuVendor::Apple,
                "amd" => GpuVendor::Amd,
                "intel" => GpuVendor::Intel,
                _ => GpuVendor::Other,
            };
            let backend = match g["backend"].as_str().unwrap_or("cuda") {
                "cuda" => BackendKind::Cuda,
                "metal" => BackendKind::Metal,
                "vulkan" => BackendKind::Vulkan,
                _ => BackendKind::Cpu,
            };
            DetectedGpu {
                index: g["index"].as_u64().unwrap_or(0) as usize,
                name: g["name"].as_str().unwrap_or("NVIDIA GPU").to_string(),
                vendor,
                backend,
                is_integrated: g["integrated"].as_bool().unwrap_or(false),
                vram_total_gib: g["vram_total_gib"].as_f64().unwrap_or(ram_total_gib),
                vram_free_gib: g["vram_free_gib"].as_f64(),
                effective_budget_gib: g["effective_budget_gib"].as_f64().unwrap_or(ram_total_gib * 0.90),
                uma_heap_gib: None,
                detail: g["detail"].as_str().unwrap_or("").to_string(),
                cuda_cc: None,
                supports_asr: g["supports_asr"].as_bool().unwrap_or(false),
            }
        });
    Ok(PeerProbeSummary {
        system,
        ram_total_gib,
        ram_available_gib,
        matched_target_id,
        primary_gpu,
    })
}

/// Merge local `HostInfo`, remote `PeerProbeSummary`, and discovered local RoCEv2 rails into a
/// 2-node (`gpu_count = 2`, `tp_max = 2`) cluster `HostInfo` for fit evaluation.
pub fn merge_cluster_host(
    mut local: HostInfo,
    peer: &PeerProbeSummary,
    peer_label: &str,
    rails: Vec<RoceRailSummary>,
) -> Result<HostInfo> {
    let local_target = local
        .matched_target_id
        .ok_or_else(|| anyhow!("local host has no matched GPU target for --peer cluster probe"))?;
    let target = find_hardware(local_target)
        .ok_or_else(|| anyhow!("unknown local hardware target '{local_target}'"))?;
    ensure!(
        target.backend == BackendKind::Cuda,
        "--peer cluster probe requires a CUDA target (local target is '{local_target}')"
    );
    let local_gpu = local
        .gpus
        .iter()
        .find(|g| g.backend == BackendKind::Cuda)
        .cloned()
        .ok_or_else(|| anyhow!("no local CUDA GPU detected for --peer cluster probe"))?;
    let mut peer_gpu = peer
        .primary_gpu
        .clone()
        .filter(|g| g.backend == BackendKind::Cuda)
        .ok_or_else(|| anyhow!("peer '{peer_label}' reported no CUDA GPU"))?;

    if let Some(ref peer_target) = peer.matched_target_id {
        if peer_target != local_target {
            local.notes.push(format!(
                "Peer '{peer_label}' matched target '{peer_target}' while local node matched '{local_target}'; homogeneous nodes are recommended for TP=2."
            ));
        }
    }

    let per_node_budget = local_gpu
        .effective_budget_gib
        .min(peer_gpu.effective_budget_gib);
    let combined_ram_total_gib = local.ram_total_gib + peer.ram_total_gib;
    let combined_effective_budget_gib = per_node_budget * 2.0;

    peer_gpu.index = 1;
    if peer_gpu.detail.is_empty() {
        peer_gpu.detail = format!("peer: {peer_label}");
    } else {
        peer_gpu.detail = format!("{}, peer: {peer_label}", peer_gpu.detail);
    }

    let mut local_gpu0 = local_gpu;
    local_gpu0.index = 0;

    if rails.is_empty() {
        local.notes.push(
            "No active RoCEv2 RDMA rails detected locally; verify QSFP DAC link and IPv4 GIDs on both nodes."
                .into(),
        );
    }

    local.gpus = vec![local_gpu0, peer_gpu];
    local.cluster = Some(ClusterProbeInfo {
        peer: peer_label.to_string(),
        peer_system: peer.system.clone(),
        combined_ram_total_gib,
        combined_effective_budget_gib,
        per_node_budget_gib: per_node_budget,
        rails,
    });
    Ok(local)
}

#[cfg(feature = "cuda")]
fn shell_escape_posix(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('\'');
    for ch in s.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

/// Detect local + peer hardware over SSH and local active RoCEv2 rails for `lunatic-local probe --peer <host>`.
pub fn detect_cluster_host(peer_raw: &str) -> Result<HostInfo> {
    #[cfg(not(feature = "cuda"))]
    {
        let _ = peer_raw;
        bail!("`lunatic-local probe --peer` requires a CUDA build (--features cuda)");
    }
    #[cfg(feature = "cuda")]
    {
        let spec = cuda::cluster::PeerSpec::parse(peer_raw)?;
        let ssh_host = match &spec {
            cuda::cluster::PeerSpec::Ssh { host } => host.as_str(),
            cuda::cluster::PeerSpec::Direct { .. } => spec.tcp_host(),
        };
        let peer_ipv4 = spec
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let rails: Vec<RoceRailSummary> = cuda::rdma::discover_roce_rails(peer_ipv4)
            .unwrap_or_default()
            .into_iter()
            .map(|r| {
                let rate_path = format!(
                    "/sys/class/infiniband/{}/ports/{}/rate",
                    r.dev_name, r.port_num
                );
                let rate = std::fs::read_to_string(rate_path)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty());
                RoceRailSummary {
                    dev_name: r.dev_name,
                    port_num: r.port_num,
                    netdev: r.netdev,
                    ipv4: r.ipv4.map(|ip| ip.to_string()),
                    active_mtu: r.active_mtu,
                    rate,
                }
            })
            .collect();

        let remote_bin = match std::env::var("LUNATIC_PEER_BIN") {
            Ok(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => std::env::current_exe()
                .context("resolve current executable path for remote peer probe")?
                .to_string_lossy()
                .into_owned(),
        };
        let remote_cmd = format!(
            "env -u LUNATIC_PEER {} probe --json",
            shell_escape_posix(&remote_bin)
        );
        let output = std::process::Command::new("ssh")
            .args([
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                "--",
                ssh_host,
                &remote_cmd,
            ])
            .output()
            .with_context(|| format!("run ssh probe on peer '{ssh_host}'"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            bail!(
                "peer probe via ssh '{ssh_host}' failed (status {}): {} (ensure '{}' exists on '{ssh_host}' or set LUNATIC_PEER_BIN)",
                output.status,
                stderr.trim(),
                remote_bin
            );
        }
        let stdout = String::from_utf8(output.stdout)
            .with_context(|| format!("non-UTF-8 output from peer '{ssh_host}' probe"))?;
        let peer_summary = parse_peer_probe_json(&stdout)
            .with_context(|| format!("invalid JSON from peer '{ssh_host}' probe"))?;
        let local = detect_host();
        merge_cluster_host(local, &peer_summary, peer_raw.trim(), rails)
    }
}

#[cfg(any(target_os = "linux", test))]
const DMI_PLACEHOLDERS: &[&str] = &[
    "to be filled by o.e.m.",
    "system product name",
    "default string",
    "not specified",
    "undefined",
];

/// Normalize a DMI / device-tree string, dropping firmware placeholders.
#[cfg(any(target_os = "linux", test))]
fn sanitize_dmi_value(raw: &str) -> Option<String> {
    let cleaned = raw.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    if cleaned.is_empty() {
        return None;
    }
    let lower = cleaned.to_ascii_lowercase();
    if DMI_PLACEHOLDERS.contains(&lower.as_str()) {
        return None;
    }
    let normalized = cleaned.replace('_', " ");
    let collapsed = normalized.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

#[cfg(any(target_os = "linux", test))]
fn starts_with_ci(haystack: &str, prefix: &str) -> bool {
    haystack
        .get(..prefix.len())
        .is_some_and(|h| h.eq_ignore_ascii_case(prefix))
}

#[cfg(any(target_os = "linux", test))]
fn compose_system_model(
    sys_vendor: Option<&str>,
    product_name: Option<&str>,
    product_version: Option<&str>,
    board_name: Option<&str>,
    dt_model: Option<&str>,
) -> Option<String> {
    let vendor = sys_vendor.and_then(sanitize_dmi_value);
    let product = product_name.and_then(sanitize_dmi_value);
    let board = board_name.and_then(sanitize_dmi_value);
    let version = product_version.and_then(sanitize_dmi_value);
    let dt = dt_model.and_then(sanitize_dmi_value);

    let mut base = product
        .or(dt)
        .or_else(|| board.clone())
        .or_else(|| vendor.clone())?;
    if let Some(v) = vendor.as_deref() {
        if !starts_with_ci(&base, v) {
            base = format!("{v} {base}");
        }
    }
    let lower_base = base.to_ascii_lowercase();
    let suffix = [board.as_deref(), version.as_deref()]
        .into_iter()
        .flatten()
        .find(|s| !lower_base.contains(&s.to_ascii_lowercase()));
    Some(match suffix {
        Some(s) => format!("{base} ({s})"),
        None => base,
    })
}

/// ASCII alphanumeric word-boundary match, so `"N1"` matches `"NVIDIA N1"` / `"N1-SoC"`
/// but not `"Gen1"` / `"N100"`.
fn has_word_token(haystack: &str, needle_upper: &str) -> bool {
    let hay = haystack.to_ascii_uppercase();
    let needle = needle_upper.to_ascii_uppercase();
    if needle.is_empty() {
        return false;
    }
    let bytes = hay.as_bytes();
    let mut start = 0;
    while let Some(pos) = hay[start..].find(&needle) {
        let i = start + pos;
        let before_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric();
        let end = i + needle.len();
        let after_ok = end >= bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = i + 1;
    }
    false
}

/// Classify an `sm_121a` (GB10 / N1X) system into `"nvidia-dgx-spark"` or `"nvidia-n1x"`,
/// returning an optional highlight note for the matched board.
pub fn classify_sm121_target(
    gpu_name: &str,
    system_model: Option<&str>,
    cpu_model: Option<&str>,
    sms: Option<u32>,
    ram_total_gib: f64,
) -> (&'static str, Option<String>) {
    let system = system_model.unwrap_or("");
    let cpu = cpu_model.unwrap_or("");
    let has_n1x = [gpu_name, system, cpu]
        .iter()
        .any(|s| has_word_token(s, "N1X"));
    let has_n1 = [gpu_name, system, cpu]
        .iter()
        .any(|s| has_word_token(s, "N1"));
    if has_n1x || has_n1 {
        return ("nvidia-n1x", None);
    }

    let gpu_upper = gpu_name.to_ascii_uppercase();
    let sys_upper = system.to_ascii_uppercase();
    let gpu_gb10 = gpu_upper.contains("GB10") || gpu_upper.contains("JMJWOA");
    let sys_gb10 = ["DGX", "SPARK", "P4242", "GX10", "PGX", "ZGX", "GB10"]
        .iter()
        .any(|m| sys_upper.contains(m));
    let small_or_client = ram_total_gib < 96.0 || sms.is_some_and(|s| s < 48);
    if !gpu_gb10 && !sys_gb10 && small_or_client {
        return ("nvidia-n1x", None);
    }

    let sms_str = sms.map(|s| format!(", {s} SMs")).unwrap_or_default();
    let ram_str = if ram_total_gib > 0.0 {
        format!(", {ram_total_gib:.0} GiB UMA")
    } else {
        String::new()
    };
    let headline = if sys_upper.contains("DGX")
        || sys_upper.contains("SPARK")
        || sys_upper.contains("P4242")
    {
        "NVIDIA DGX Spark".to_string()
    } else if let Some(sys) = system_model.filter(|s| !s.trim().is_empty()) {
        sys.trim().to_string()
    } else if gpu_upper.contains("JMJWOA") {
        format!("NVIDIA DGX Spark ({gpu_name})")
    } else {
        "NVIDIA DGX Spark".to_string()
    };
    let note = format!(
        "{headline} (GB10 · sm_121a{sms_str}{ram_str}): native FP4/FP8 MMA, lossless FP16 KV up to 128K, auto GPU 20.5B PLE on Qwen4"
    );
    ("nvidia-dgx-spark", Some(note))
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
        let mut payload = json!({
            "host": {
                "os": host.os,
                "os_version": host.os_version,
                "arch": host.arch,
                "cpu": host.cpu_model,
                "system": host.system_model,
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
        if let Some(c) = &host.cluster {
            payload["cluster"] = json!({
                "peer": c.peer,
                "peer_system": c.peer_system,
                "nodes": 2,
                "combined_ram_total_gib": (c.combined_ram_total_gib * 100.0).round() / 100.0,
                "combined_effective_budget_gib": (c.combined_effective_budget_gib * 100.0).round() / 100.0,
                "per_node_budget_gib": (c.per_node_budget_gib * 100.0).round() / 100.0,
                "roce_rails": c.rails.iter().map(|r| json!({
                    "dev": r.dev_name,
                    "port": r.port_num,
                    "netdev": r.netdev,
                    "ipv4": r.ipv4,
                    "active_mtu": r.active_mtu,
                    "rate": r.rate,
                })).collect::<Vec<_>>(),
            });
        }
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

    if let Some(sys) = host.system_model.as_deref() {
        out.push_str(&format!("System: {sys}\n"));
    }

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

    if let Some(c) = &host.cluster {
        let peer_sys = c
            .peer_system
            .as_deref()
            .map(|s| format!(" · {s}"))
            .unwrap_or_default();
        out.push_str(&format!(
            "Cluster: 2 nodes (local + {}){} · {:.1} GiB combined RAM · {:.1} GiB/node effective budget ({:.1} GiB total)\n",
            c.peer,
            peer_sys,
            c.combined_ram_total_gib,
            c.per_node_budget_gib,
            c.combined_effective_budget_gib,
        ));
        if c.rails.is_empty() {
            out.push_str("RDMA:    0 active RoCEv2 rails detected locally\n");
        } else {
            let desc: Vec<String> = c
                .rails
                .iter()
                .map(|r| {
                    let ip = r.ipv4.as_deref().unwrap_or("no-ipv4");
                    let rate = r
                        .rate
                        .as_deref()
                        .map(|s| format!(", {s}"))
                        .unwrap_or_default();
                    format!("{} ({}, {}, MTU {}{})", r.dev_name, r.netdev, ip, r.active_mtu, rate)
                })
                .collect();
            out.push_str(&format!(
                "RDMA:    {} active RoCEv2 rail(s): {}\n",
                c.rails.len(),
                desc.join(", ")
            ));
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
        if kind == ModelKind::Tts && rows.is_empty() && host.matched_target_id.is_some() {
            out.push_str("  GPU TTS targets Apple Silicon Metal, 32-lane Vulkan (AMD RDNA, Intel Arc) and NVIDIA CUDA (pass --cpu to speak/serve for the CPU FP32 reference oracle).\n");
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
    let system_model = sysctl_string("hw.model");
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
            system_model,
            ram_total_gib,
            ram_available_gib,
            gpus,
            matched_target_id,
            notes,
            cpu_asr,
            cpu_simd,
            cpu_threads,
            cluster: None,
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
        system_model,
        ram_total_gib,
        ram_available_gib,
        gpus,
        matched_target_id,
        notes,
        cpu_asr,
        cpu_simd,
        cpu_threads,
        cluster: None,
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
pub(crate) fn sysctl_u64(name: &str) -> Option<u64> {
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
    let system_model = read_linux_system_model();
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
                            Some((12, 1)) => {
                                let (target, note) = classify_sm121_target(
                                    &name,
                                    system_model.as_deref(),
                                    cpu_model.as_deref(),
                                    sms.and_then(|s| u32::try_from(s).ok()),
                                    ram_total_gib,
                                );
                                if let Some(note) = note {
                                    if !notes.contains(&note) {
                                        notes.push(note);
                                    }
                                }
                                Some(target)
                            }
                            Some((12, _)) => Some("nvidia-blackwell"),
                            Some((8, 6 | 9)) => Some("nvidia-ampere"),
                            Some((maj, min)) => {
                                notes.push(format!(
                                    "Detected NVIDIA {name} (sm_{maj}{min}), but native CUDA kernels target sm_86, sm_89, sm_120a, and sm_121a."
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
                        supports_asr: matches!(cc, Some((12, 0 | 1) | (8, 6 | 9))),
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
        system_model,
        ram_total_gib,
        ram_available_gib,
        gpus,
        matched_target_id,
        notes,
        cpu_asr,
        cpu_simd,
        cpu_threads,
        cluster: None,
    }
}

#[cfg(target_os = "linux")]
fn read_linux_system_model() -> Option<String> {
    let read = |path: &str| std::fs::read_to_string(path).ok();
    let sys_vendor = read("/sys/devices/virtual/dmi/id/sys_vendor");
    let product_name = read("/sys/devices/virtual/dmi/id/product_name");
    let product_version = read("/sys/devices/virtual/dmi/id/product_version");
    let board_name = read("/sys/devices/virtual/dmi/id/board_name");
    let dt_model = read("/proc/device-tree/model");
    compose_system_model(
        sys_vendor.as_deref(),
        product_name.as_deref(),
        product_version.as_deref(),
        board_name.as_deref(),
        dt_model.as_deref(),
    )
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

    #[test]
    fn qwen4exp_cuda_rows_with_slots_allow_tp2_gguf_and_never_streaming() {
        let pair = mock_cuda_pair("NVIDIA GeForce RTX 3090", 24.0, (8, 6), "nvidia-ampere", 2);
        let opts = ProbeOptions { ctx: 4096, slots: 8, show_all: true, ..Default::default() };
        let rows: Vec<_> = evaluate_fit(&pair, &opts).into_iter().filter(|e| e.model.arch == "qwen4exp").collect();
        assert!(rows.iter().any(|e| e.tp == 2), "GGUF Qwen4 rows should support TP=2 with --slots 8");
        assert!(
            rows.iter().all(|e| !matches!(e.quant.name, "MXFP8" | "NVFP4") || e.tp == 1),
            "HF MXFP8/NVFP4 rows stay TP=1 for --slots > 1"
        );
        // An oversized Q8_0 on a 16 GB card would stream at slots=1; with slots>1 it is a load error instead.
        let small = mock_cuda_pair("NVIDIA GeForce RTX 5060 Ti", 16.0, (12, 0), "nvidia-blackwell", 1);
        let one = ProbeOptions { ctx: 4096, slots: 1, show_all: true, ..Default::default() };
        assert!(evaluate_fit(&small, &one).iter().any(|e| e.model.arch == "qwen4exp" && e.status == FitStatus::StreamingMoe));
        assert!(!evaluate_fit(&small, &opts).iter().any(|e| e.model.arch == "qwen4exp" && e.status == FitStatus::StreamingMoe));
    }

    #[test]
    fn qwen4exp_cuda_rows_follow_the_batched_slot_cap() {
        let spark = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        let ok = ProbeOptions { ctx: 8192, slots: 8, show_all: true, ..Default::default() };
        assert!(evaluate_fit(&spark, &ok).iter().any(|e| e.model.arch == "qwen4exp"), "8 slots batch on GB10");
        let too_many = ProbeOptions { ctx: 8192, slots: 65, show_all: true, ..Default::default() };
        assert!(!evaluate_fit(&spark, &too_many).iter().any(|e| e.model.arch == "qwen4exp"), "65 slots is a load error, not a fit row");
    }

    fn mock_mac(total_gib: f64, ws_gib: f64) -> HostInfo {
        HostInfo {
            os: "macOS".into(),
            os_version: Some("15.4".into()),
            arch: "aarch64".into(),
            cpu_model: Some("Apple M4 Max".into()),
            system_model: None,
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
            cluster: None,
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
            system_model: None,
            ram_total_gib: 64.0,
            ram_available_gib: Some(54.0),
            gpus,
            matched_target_id: Some(target),
            notes: Vec::new(),
            cpu_asr: false,
            cpu_simd: None,
            cpu_threads: 1,
            cluster: None,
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
    fn dory2_runs_on_rdna_vulkan_with_one_slot() {
        let mut host = mock_mac(60.4, 52.4);
        host.os = "Linux".into();
        host.arch = "x86_64".into();
        host.matched_target_id = Some("amd-rdna-apu");
        host.gpus[0].name = "AMD Radeon 890M Graphics (RADV STRIX1)".into();
        host.gpus[0].vendor = GpuVendor::Amd;
        host.gpus[0].backend = BackendKind::Vulkan;
        let d = evaluate_fit(&host, &ProbeOptions { ctx: 8192, ..Default::default() })
            .into_iter()
            .find(|e| e.model.id == "dory2-4b")
            .expect("Dory 2.0 4B on RDNA 3.5");
        assert!(d.status.runnable(), "{:?}", d.status);
        let two = evaluate_fit(&host, &ProbeOptions { ctx: 8192, slots: 2, ..Default::default() });
        assert!(two.iter().all(|e| e.model.id != "dory2-4b"), "Dory 2 is single-slot");
    }

    #[test]
    fn dory2_runs_on_intel_arc_vulkan_with_one_slot() {
        let mut host = mock_mac(30.9, 23.2);
        host.os = "Linux".into();
        host.arch = "x86_64".into();
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].name = "Intel(R) Arc(tm) B390 (PTL)".into();
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        let d = evaluate_fit(&host, &ProbeOptions { ctx: 8192, ..Default::default() })
            .into_iter()
            .find(|e| e.model.id == "dory2-4b")
            .expect("Dory 2.0 4B on Intel Arc Vulkan");
        assert!(d.status.runnable(), "{:?}", d.status);
        let two = evaluate_fit(&host, &ProbeOptions { ctx: 8192, slots: 2, ..Default::default() });
        assert!(two.iter().all(|e| e.model.id != "dory2-4b"), "Dory 2 is single-slot");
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
    fn transcribe_30b_is_runnable_on_amd_rdna() {
        let mut host = mock_mac(64.0, 48.0);
        host.matched_target_id = Some("amd-rdna-apu");
        host.gpus[0].vendor = GpuVendor::Amd;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].supports_asr = true;
        host.gpus[0].is_integrated = true;
        host.gpus[0].effective_budget_gib = 52.43;
        host.gpus[0].uma_heap_gib = Some(36.29);
        host.ram_available_gib = Some(50.0);
        let opts = ProbeOptions { kind: Some(ModelKind::Asr), show_all: true, ..Default::default() };
        let rows = evaluate_fit(&host, &opts);
        let row = rows
            .iter()
            .find(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b")
            .expect("Nemotron 3.5 Transcribe 30B must be listed on AMD RDNA APU");
        assert_eq!(row.quant.name, "IQ4_NL");
        assert!(row.status.runnable(), "status {:?} est {:.2} GiB", row.status, row.est_mem_per_gpu_gib);
        host.gpus[0].supports_asr = false;
        let rows = evaluate_fit(&host, &opts);
        assert!(!rows.iter().any(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b"));
    }

    #[test]
    fn transcribe_30b_is_runnable_on_intel_arc() {
        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].name = "Intel(R) Arc(tm) B390 (PTL)".into();
        host.gpus[0].supports_asr = true;
        let opts = ProbeOptions { kind: Some(ModelKind::Asr), show_all: true, ..Default::default() };
        let rows = evaluate_fit(&host, &opts);
        let row = rows
            .iter()
            .find(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b")
            .expect("Nemotron 3.5 Transcribe 30B must be listed on Intel Arc");
        assert_eq!(row.quant.name, "IQ4_NL");
        assert!(row.status.runnable(), "status {:?} est {:.2} GiB", row.status, row.est_mem_per_gpu_gib);
        host.gpus[0].supports_asr = false;
        let rows = evaluate_fit(&host, &opts);
        assert!(!rows.iter().any(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b"));
    }

    #[test]
    fn qwen35_nvfp4_runnable_on_intel_arc() {
        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].supports_asr = true;
        let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
        let row = |id: &str, quant: &str| {
            rows.iter()
                .find(|e| e.model.id == id && e.quant.name == quant)
                .unwrap_or_else(|| panic!("{id}/{quant} must be listed on Intel Arc"))
        };
        let e = row("qwen35-9b", "NVFP4");
        assert!(e.status.runnable(), "qwen35-9b/NVFP4 on Intel Arc: {:?}", e.status);
        let e = row("qwen35-27b", "NVFP4");
        assert!(e.status.runnable(), "qwen35-27b/NVFP4 on Intel Arc: {:?}", e.status);
        // MoE NVFP4 (Qwen3.6-35B-A3B) carries per-expert `.scale` hardware ids including intel-arc: the
        // `.scale`-free 18.35 GiB FreedomAISVR GGUF runs resident on a 23 GiB heap (verified on Arc B390).
        let e = row("qwen36-35b-a3b", "NVFP4");
        assert!(e.status != FitStatus::TooLarge, "qwen36-35b-a3b/NVFP4 on Intel Arc: {:?}", e.status);
    }

    #[test]
    fn qwen35_nvfp4_runnable_on_apple_silicon() {
        let host = mock_mac(64.0, 48.0);
        let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
        for id in ["qwen35-4b", "qwen35-9b", "qwen35-27b", "qwen36-35b-a3b"] {
            let e = rows
                .iter()
                .find(|e| e.model.id == id && e.quant.name == "NVFP4")
                .unwrap_or_else(|| panic!("{id}/NVFP4 must be listed on Apple Silicon"));
            assert!(e.status.runnable(), "{id}/NVFP4 on 64 GiB Apple Silicon: {:?}", e.status);
        }
    }

    #[test]
    fn nemotron_lightning_iq4xs_runnable_on_intel_arc() {
        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].supports_asr = true;
        let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
        let e = rows
            .iter()
            .find(|e| e.model.id == "nemotron-35-lightning-30b-a3b" && e.quant.name == "IQ4_XS")
            .expect("nemotron-35-lightning/IQ4_XS must be listed on Intel Arc");
        assert!(e.status.runnable(), "nemotron-35-lightning/IQ4_XS on Intel Arc: {:?}", e.status);
    }

    #[test]
    fn transcribe_30b_probe_on_apple_silicon() {
        let mac64 = mock_mac(64.0, 48.0);
        let opts_all = ProbeOptions { kind: Some(ModelKind::Asr), show_all: true, ..Default::default() };
        let rows64 = evaluate_fit(&mac64, &opts_all);
        let row64 = rows64
            .iter()
            .find(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b")
            .expect("Nemotron 3.5 Transcribe 30B must be listed on Apple Silicon");
        assert_eq!(row64.quant.name, "IQ4_NL");
        assert!(row64.status.runnable(), "64 GiB Mac status {:?} est {:.2} GiB", row64.status, row64.est_mem_per_gpu_gib);

        let mac16 = mock_mac(16.0, 10.67);
        let rows16_all = evaluate_fit(&mac16, &opts_all);
        let row16 = rows16_all
            .iter()
            .find(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b")
            .expect("Nemotron 3.5 Transcribe 30B must appear under --all on 16 GiB Mac");
        assert!(!row16.status.runnable(), "16 GiB Mac must not mark 30B runnable: {:?}", row16.status);
        let opts_def = ProbeOptions { kind: Some(ModelKind::Asr), show_all: false, ..Default::default() };
        assert!(!evaluate_fit(&mac16, &opts_def).iter().any(|e| e.model.id == "nemotron-3.5-transcribe-30b-a4b"));
    }

    #[test]
    fn ada_rtx_4090_matches_ampere_audio_rows() {
        let host = mock_cuda_pair("NVIDIA GeForce RTX 4090", 23.54, (8, 9), "nvidia-ampere", 1);
        let rows = evaluate_fit(&host, &ProbeOptions { kind: Some(ModelKind::Asr), ..Default::default() });
        for id in [
            "cohere-transcribe-2.0",
            "cohere-transcribe-2.0-nano",
            "whisper-large-v3",
            "whisper-large-v3-turbo",
            "nemotron-3.5-asr",
            "nemotron-3-diarization",
        ] {
            let row = rows.iter().find(|e| e.model.id == id).unwrap_or_else(|| panic!("{id} must be listed on RTX 4090"));
            assert!(row.status.runnable(), "{id} on RTX 4090: {:?}", row.status);
        }
        let tts = evaluate_fit(&host, &ProbeOptions { kind: Some(ModelKind::Tts), show_all: true, ..Default::default() });
        assert_eq!(
            tts.iter().filter(|e| e.model.kind == ModelKind::Tts).count(),
            9,
            "RTX 4090 must list the four Qwen3-TTS presets x 2 quants plus Caramel-2 1.1B"
        );
        assert!(tts.iter().any(|e| e.model.id == "caramel-2" && e.status.runnable()));
        assert!(evaluate_fit(&host, &ProbeOptions::default()).iter().any(|e| e.model.arch == "hunyuan-dense" && e.status.runnable()));
    }

    #[test]
    fn diariser_is_runnable_on_apple_amd_intel_and_cuda() {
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

        // Ampere (RTX 3090): the same CUDA engine runs on sm_86.
        for (name, vram, count) in [("NVIDIA GeForce RTX 3090", 24.0, 1), ("NVIDIA GeForce RTX 3090", 24.0, 4)] {
            let amp = mock_cuda_pair(name, vram, (8, 6), "nvidia-ampere", count);
            let rows = evaluate_fit(&amp, &ProbeOptions::default());
            let row = rows
                .iter()
                .find(|e| e.model.id == "nemotron-3-diarization")
                .unwrap_or_else(|| panic!("diariser must be listed on {name} (x{count})"));
            assert!(row.status.runnable(), "{name} (x{count})");
        }

        let mut host = mock_mac(32.0, 23.0);
        host.matched_target_id = Some("intel-arc");
        host.gpus[0].vendor = GpuVendor::Intel;
        host.gpus[0].backend = BackendKind::Vulkan;
        host.gpus[0].supports_asr = true;
        let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
        assert!(rows.iter().any(|e| e.model.id == "nemotron-3-diarization" && e.status.runnable()));
        for target in ["amd-rdna-apu", "amd-rdna-dgpu"] {
            host.matched_target_id = Some(target);
            host.gpus[0].vendor = GpuVendor::Amd;
            host.gpus[0].supports_asr = true;
            let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
            assert!(
                rows.iter().any(|e| e.model.id == "nemotron-3-diarization" && e.status.runnable()),
                "{target} must list a runnable diariser"
            );
            // Without Wave32 WMMA ASR support the diariser is hidden with the rest of the GPU ASR rows.
            host.gpus[0].supports_asr = false;
            let rows = evaluate_fit(&host, &ProbeOptions { show_all: true, ..Default::default() });
            assert!(!rows.iter().any(|e| e.model.id == "nemotron-3-diarization"), "{target} without ASR");
            host.gpus[0].supports_asr = true;
        }
        let mut text_host = mock_mac(32.0, 23.0);
        text_host.matched_target_id = Some("amd-rdna-apu");
        text_host.gpus[0].vendor = GpuVendor::Amd;
        text_host.gpus[0].backend = BackendKind::Vulkan;
        text_host.gpus[0].supports_asr = true;
        let amd_text = render_probe(&text_host, &ProbeOptions { kind: Some(ModelKind::Asr), ..Default::default() }).unwrap();
        assert!(marked(&amd_text, "Nemotron-3-Diarization"), "AMD diariser row must carry the marker:\n{amd_text}");
        for (target, cc) in [("nvidia-dgx-spark", (12, 1)), ("nvidia-n1x", (12, 1))] {
            let cuda = mock_cuda_pair("CUDA", 24.0, cc, target, 1);
            let rows = evaluate_fit(&cuda, &ProbeOptions { show_all: true, ..Default::default() });
            let row = rows
                .iter()
                .find(|e| e.model.id == "nemotron-3-diarization")
                .unwrap_or_else(|| panic!("diariser must be listed on {target}"));
            assert!(row.status.runnable(), "{target}");
        }
        let cpu = evaluate_fit(&cpu_only_host(32.0), &ProbeOptions { show_all: true, ..Default::default() });
        assert!(!cpu.iter().any(|e| e.model.id == "nemotron-3-diarization"));
    }

    #[test]
    fn tts_rows_on_amd_rdna_and_intel_arc() {
        for target in ["amd-rdna-apu", "amd-rdna-dgpu", "intel-arc"] {
            let mut host = mock_mac(32.0, 23.0);
            host.matched_target_id = Some(target);
            host.gpus[0].vendor = GpuVendor::Amd;
            host.gpus[0].backend = BackendKind::Vulkan;
            let rows = evaluate_fit(
                &host,
                &ProbeOptions { kind: Some(ModelKind::Tts), show_all: true, ..Default::default() },
            );
            assert_eq!(
                rows.iter().filter(|e| e.model.kind == ModelKind::Tts).count(),
                9,
                "{} must list the four Qwen3-TTS presets x 2 quants plus Caramel-2 (Vulkan)",
                target
            );
            let c = rows.iter().find(|e| e.model.id == "caramel-2").expect("caramel-2 on Vulkan");
            assert!(c.status.runnable(), "caramel-2 on {target}: {:?}", c.status);
        }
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
        let longer = estimate_mem_gib(g.model, g.quant, opts.ctx + 8192, 1, 1, false);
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
            assert!(entries
                .iter()
                .all(|e| e.tp != 4 || matches!(e.model.arch, "muse-glimmer" | "qwen4exp" | "inkling2_loop" | "nemochonk")));
            let glimmer = entries.iter().filter(|e| e.model.arch == "muse-glimmer");
            assert!(glimmer.clone().all(|e| e.tp == 1 || matches!(e.quant.name, "Q4_K" | "Q8_0")));
            let rows: Vec<_> = glimmer.filter(|e| e.quant.name == "Q4_K").collect();
            assert_eq!(rows.len(), 1);
            assert_eq!((rows[0].quant.name, rows[0].tp, rows[0].status.runnable()), ("Q4_K", tp, runnable));
            assert!(rows[0].hint.contains("greedy-only"));
        }
        // Glimmer Q8_0 fits 2x/4x 24 GiB RTX 3090 via TP=2/4.
        let host_2x3090 = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 2);
        let e2 = evaluate_fit(&host_2x3090, &opts);
        let q8 = e2.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q8_0").unwrap();
        assert_eq!(q8.tp, 2);
        assert!(q8.status.runnable());
        // Inkling-2-Mini NVFP4 is listed on Ampere too.
        let ink_nv = e2.iter().find(|e| e.model.arch == "inkling2_loop" && e.quant.name == "NVFP4").unwrap();
        assert!(ink_nv.status.runnable());
        let host = mock_cuda_pair("RTX 5060 Ti", 16.0, (12, 0), "nvidia-blackwell", 2);
        let entries = evaluate_fit(&host, &opts);
        let nv = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "NVFP4").unwrap();
        assert_eq!(nv.tp, 2);
        assert!(nv.status.runnable());
        let q4k = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q4_K").unwrap();
        assert_eq!(q4k.tp, 2);
        assert!(q4k.status.runnable());
        // CUDA TP>1 supports lazy Rank-0 CUDA vision; it must not borrow the AMD RDNA Vulkan-vision hint.
        assert!(!q4k.hint.contains("Vulkan mmproj vision"), "CUDA TP=2 hint: {}", q4k.hint);
        assert!(q4k.hint.contains("lazy CUDA vision on Rank 0"), "CUDA TP=2 hint: {}", q4k.hint);
        let q5k = entries.iter().find(|e| e.model.arch == "muse-glimmer" && e.quant.name == "Q5_K_M").unwrap();
        assert_eq!(q5k.tp, 2);
        assert!(q5k.status.runnable());
        let multi_slot = ProbeOptions { slots: 2, ..opts };
        let ms_entries: Vec<_> = evaluate_fit(&host, &multi_slot)
            .into_iter()
            .filter(|e| e.model.arch == "muse-glimmer")
            .collect();
        // Multi-slot Glimmer on CUDA requires TP=1 (never TP=2|4); on 16 GiB/card NVFP4 & Q4_K do not fit TP=1,
        // while compact IQ2_M fits TP=1 at slots=2!
        assert!(!ms_entries.is_empty());
        assert!(ms_entries.iter().all(|e| e.tp == 1));
        assert!(
            !ms_entries
                .iter()
                .find(|e| e.quant.name == "NVFP4")
                .unwrap()
                .status
                .runnable()
        );
        assert!(
            ms_entries
                .iter()
                .find(|e| e.quant.name == "IQ2_M")
                .unwrap()
                .status
                .runnable()
        );
        // Slots > 64 on CUDA and slots > 4 on Apple Silicon Metal are rejected (1..=4 allowed on Metal):
        let over_slots = ProbeOptions { slots: 65, ..opts };
        assert!(!evaluate_fit(&host, &over_slots).iter().any(|e| e.model.arch == "muse-glimmer"));
        let mac = mock_mac(128.0, 107.5);
        assert!(evaluate_fit(&mac, &multi_slot).iter().any(|e| e.model.arch == "muse-glimmer"));
        let mac_over = ProbeOptions { slots: 5, ..opts };
        assert!(!evaluate_fit(&mac, &mac_over).iter().any(|e| e.model.arch == "muse-glimmer"));

        // Qwen4-35B-A3B Q8_0 (~36.2 GiB trunk) fits on 2x RTX 3090 (TP=2) and scales to 4x RTX 3090 (--tp 4)
        // or fits directly at TP=4 on 4x 16 GiB cards.
        let host_4x3090 = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 4);
        let q8_3090 = evaluate_fit(&host_4x3090, &opts)
            .into_iter()
            .find(|e| e.model.arch == "qwen4exp" && e.quant.name == "Q8_0")
            .expect("missing Qwen4-35B-A3B Q8_0 on 4x RTX 3090");
        assert!(q8_3090.status.runnable());
        assert_eq!(q8_3090.tp, 2);
        assert!(q8_3090.hint.contains("--tp 4"), "expected --tp 4 hint on 4-GPU host, got: {}", q8_3090.hint);

        let host_4x16 = mock_cuda_pair("RTX 4060 Ti", 16.0, (8, 9), "nvidia-ampere", 4);
        let q8_4x16 = evaluate_fit(&host_4x16, &opts)
            .into_iter()
            .find(|e| e.model.arch == "qwen4exp" && e.quant.name == "Q8_0")
            .expect("missing Qwen4-35B-A3B Q8_0 on 4x 16 GiB");
        assert_eq!(q8_4x16.tp, 4);
        assert!(q8_4x16.status.runnable());
    }

    #[test]
    fn glimmer_dgx_spark_multislot_2_to_64_probe_and_catalog_parity() {
        let spark = mock_cuda_pair("NVIDIA GB10", 128.0, (12, 1), "nvidia-dgx-spark", 1);
        for slots in [2u32, 4, 8, 16, 32, 64] {
            let opts = ProbeOptions {
                ctx: 131_072,
                slots,
                show_all: false,
                ..Default::default()
            };
            let entries = evaluate_fit(&spark, &opts);
            let nv = entries
                .iter()
                .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == "NVFP4")
                .unwrap_or_else(|| panic!("missing muse-glimmer-1.5-30b/NVFP4 on DGX Spark at slots={slots}"));
            assert_eq!(nv.tp, 1);
            assert!(
                nv.status.runnable(),
                "expected NVFP4 runnable on DGX Spark at slots={slots}, got {:?}",
                nv.status
            );
            assert!(nv.hint.contains("1..64 slots"));
        }
    }

    #[test]
    fn qwen35_dgx_spark_multislot_1_to_64_probe_and_catalog_parity() {
        let spark = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        for slots in [1u32, 2, 8, 16, 32, QWEN35_MAX_SLOTS as u32] {
            let opts = ProbeOptions {
                ctx: 32_768,
                slots,
                show_all: false,
                ..Default::default()
            };
            let entries = evaluate_fit(&spark, &opts);
            let e = entries
                .iter()
                .find(|e| e.model.id == "qwen36-35b-a3b" && e.quant.name == "IQ4_XS")
                .unwrap_or_else(|| {
                    panic!("missing qwen36-35b-a3b/IQ4_XS on DGX Spark at slots={slots}")
                });
            assert_eq!(e.tp, 1);
            assert!(
                e.status.runnable(),
                "expected qwen36-35b-a3b/IQ4_XS runnable on DGX Spark at slots={slots}, got {:?}",
                e.status
            );
            assert!(e.hint.contains("--slots 1..64"), "slots={slots}: {}", e.hint);
        }
        // Every qwen35 catalog entry advertises the same advertised range.
        for m in MODELS.iter().filter(|m| matches!(m.arch, "qwen35" | "qwen35moe")) {
            assert!(m.features.contains("--slots 1..64"), "{}: {}", m.id, m.features);
        }
        // Batched slots: CUDA TP=1 up to 64, Apple Silicon Metal up to 8, TP>1 single-slot.
        let over = ProbeOptions {
            ctx: 32_768,
            slots: (QWEN35_MAX_SLOTS + 1) as u32,
            ..Default::default()
        };
        assert!(!evaluate_fit(&spark, &over)
            .iter()
            .any(|e| matches!(e.model.arch, "qwen35" | "qwen35moe")));
        let two = ProbeOptions {
            ctx: 32_768,
            slots: 2,
            show_all: true,
            ..Default::default()
        };
        let mac = mock_mac(128.0, 107.5);
        for slots in [2u32, 4, 8] {
            let mac_opts = ProbeOptions { ctx: 8192, slots, show_all: true, ..Default::default() };
            let rows = evaluate_fit(&mac, &mac_opts);
            assert!(rows.iter().any(|e| e.model.arch == "qwen35"), "mac qwen35 missing at slots={slots}");
            assert!(rows.iter().any(|e| e.model.arch == "qwen35moe"), "mac qwen35moe missing at slots={slots}");
            assert!(rows.iter().any(|e| e.model.arch == "qwen4exp"), "mac qwen4exp missing at slots={slots}");
        }
        let mac_nine = ProbeOptions { ctx: 8192, slots: 9, show_all: true, ..Default::default() };
        assert!(!evaluate_fit(&mac, &mac_nine)
            .iter()
            .any(|e| matches!(e.model.arch, "qwen35" | "qwen35moe" | "qwen4exp")));
        let pair = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 2);
        assert!(evaluate_fit(&pair, &two)
            .iter()
            .filter(|e| matches!(e.model.arch, "qwen35" | "qwen35moe"))
            .all(|e| e.tp == 1));
    }

    #[test]
    fn inkling_q6k_q8_0_need_tp2_or_tp4_on_rtx_3090() {
        let opts = ProbeOptions { show_all: true, ..Default::default() };
        // 1x RTX 3090: Q6_K / Q8_0 do not fit at TP=1; IQ4_XS does.
        let one = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 1);
        let e1 = evaluate_fit(&one, &opts);
        let find = |e: &[FitEntry], q: &str| -> FitEntry {
            e.iter()
                .find(|x| x.model.arch == "inkling2_loop" && x.quant.name == q)
                .cloned()
                .unwrap_or_else(|| panic!("missing inkling {q}"))
        };
        assert_eq!(find(&e1, "IQ4_XS").tp, 1);
        assert!(find(&e1, "IQ4_XS").status.runnable());
        for q in ["Q6_K", "Q8_0"] {
            let row = find(&e1, q);
            assert_eq!(row.tp, 1, "{q}");
            assert_eq!(row.status, FitStatus::TooLarge, "{q} on 1x 3090 must not fit");
        }
        // 2x RTX 3090: Q6_K and Q8_0 fit at TP=2.
        let two = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 2);
        let e2 = evaluate_fit(&two, &opts);
        for q in ["Q6_K", "Q8_0"] {
            let row = find(&e2, q);
            assert_eq!(row.tp, 2, "{q}");
            assert!(row.status.runnable(), "{q} on 2x 3090: {:?}", row.status);
        }
        // 4x RTX 3090 @ 512K: Q8_0 needs TP=4.
        let four = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 4);
        let e4 = evaluate_fit(&four, &ProbeOptions { ctx: 524_288, show_all: true, ..Default::default() });
        let row = find(&e4, "Q8_0");
        assert_eq!(row.tp, 4);
        assert!(row.status.runnable(), "Q8_0 on 4x 3090 @ 512K: {:?}", row.status);
        // Single 96 GiB Blackwell card fits Q6_K at TP=1 (string is not Ampere-only).
        let bw = mock_cuda_pair("RTX PRO 6000 Blackwell", 96.0, (12, 0), "nvidia-blackwell", 1);
        let eb = evaluate_fit(&bw, &opts);
        assert_eq!(find(&eb, "Q6_K").tp, 1);
        assert!(find(&eb, "Q6_K").status.runnable());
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
    fn neutrino_runs_on_a_16gb_mac_and_not_on_an_8gb_one() {
        let big = evaluate_fit(&mock_mac(16.0, 11.84), &ProbeOptions { ctx: 2048, show_all: true, ..Default::default() });
        let n = big
            .iter()
            .find(|e| e.model.id == "neutrino-2" && e.quant.name == "FV51")
            .expect("Neutrino-2 FV51 on a 16 GiB Mac");
        assert!(n.status.runnable(), "{:?}", n.status);
        assert_eq!(n.model.arch, "neutrino2");
        let small = evaluate_fit(&mock_mac(8.0, 5.0), &ProbeOptions { ctx: 2048, show_all: true, ..Default::default() });
        let n = small
            .iter()
            .find(|e| e.model.id == "neutrino-2" && e.quant.name == "FV51")
            .expect("Neutrino-2 listed with show_all on an 8 GiB Mac");
        assert!(!n.status.runnable(), "{:?}", n.status);
        // One slot and at most the 131,072 token limit `serve` enforces.
        let two = evaluate_fit(&mock_mac(64.0, 48.0), &ProbeOptions { ctx: 2048, slots: 2, show_all: true, ..Default::default() });
        assert!(two.iter().all(|e| e.model.id != "neutrino-2"));
        let at = |ctx| evaluate_fit(&mock_mac(128.0, 96.0), &ProbeOptions { ctx, show_all: true, ..Default::default() });
        assert!(at(131_072).iter().any(|e| e.model.id == "neutrino-2"));
        assert!(at(131_073).iter().all(|e| e.model.id != "neutrino-2"));
    }

    #[test]
    fn dory2_runs_on_a_64gb_mac_and_not_on_an_8gb_one() {
        let big = evaluate_fit(&mock_mac(64.0, 48.0), &ProbeOptions { ctx: 8192, show_all: true, ..Default::default() });
        let d = big
            .iter()
            .find(|e| e.model.id == "dory2-4b" && e.quant.name == "BF16")
            .expect("Dory 2.0 4B BF16 on a 64 GiB Mac");
        assert!(d.status.runnable(), "{:?}", d.status);
        assert_eq!(d.model.arch, "dory2");
        let small = evaluate_fit(&mock_mac(8.0, 5.0), &ProbeOptions { ctx: 8192, show_all: true, ..Default::default() });
        let d = small
            .iter()
            .find(|e| e.model.id == "dory2-4b" && e.quant.name == "BF16")
            .expect("Dory 2.0 4B BF16 listed with show_all on an 8 GiB Mac");
        assert!(!d.status.runnable(), "{:?}", d.status);
        // One slot only.
        let two = evaluate_fit(&mock_mac(64.0, 48.0), &ProbeOptions { ctx: 8192, slots: 2, show_all: true, ..Default::default() });
        assert!(two.iter().all(|e| e.model.id != "dory2-4b"));
        // `serve` refuses a context above the trained 262,144 tokens at load.
        let at = |ctx| evaluate_fit(&mock_mac(128.0, 96.0), &ProbeOptions { ctx, show_all: true, ..Default::default() });
        assert!(at(262_144).iter().any(|e| e.model.id == "dory2-4b"), "Dory missing at its trained context");
        assert!(at(262_145).iter().all(|e| e.model.id != "dory2-4b"), "Dory listed above its trained context");
    }

    #[test]
    fn dory2_runs_on_dgx_spark_and_matches_the_catalog() {
        let gb10 = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        for ctx in [32_768, 262_144] {
            let entries = evaluate_fit(&gb10, &ProbeOptions { ctx, ..Default::default() });
            let row = |quant: &str| {
                entries
                    .iter()
                    .find(|e| e.model.id == "dory2-4b" && e.quant.name == quant)
                    .unwrap_or_else(|| panic!("missing dory2-4b/{quant} on DGX Spark at ctx={ctx}"))
            };
            let nv = row("NVFP4 (mixed)");
            assert_eq!(nv.status, FitStatus::Recommended, "NVFP4 (mixed) at ctx={ctx}: {:?}", nv.status);
            assert_eq!(nv.tp, 1);
            let bf16 = row("BF16");
            assert!(bf16.status.runnable(), "BF16 at ctx={ctx}: {:?}", bf16.status);
            assert_ne!(bf16.status, FitStatus::StreamingMoe);
            assert_eq!(bf16.tp, 1);
        }
        // The catalog rows and this probe stay in lockstep. `nvidia-ampere` (RTX 3090, `sm_86`)
        // runs the same CUDA engine as the GB10: both checkpoints fit a 24 GiB card, NVFP4 is
        // the recommended one, and it stays a single slot.
        let ampere = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 1);
        for ctx in [32_768, 262_144] {
            let entries = evaluate_fit(&ampere, &ProbeOptions { ctx, ..Default::default() });
            let nv = entries.iter().find(|e| e.model.id == "dory2-4b" && e.quant.name == "NVFP4 (mixed)")
                .unwrap_or_else(|| panic!("missing dory2-4b/NVFP4 on RTX 3090 at ctx={ctx}"));
            assert_eq!(nv.status, FitStatus::Recommended, "NVFP4 (mixed) at ctx={ctx}: {:?}", nv.status);
            assert_eq!(nv.tp, 1);
            let bf16 = entries.iter().find(|e| e.model.id == "dory2-4b" && e.quant.name == "BF16")
                .unwrap_or_else(|| panic!("missing dory2-4b/BF16 on RTX 3090 at ctx={ctx}"));
            assert!(bf16.status.runnable(), "BF16 at ctx={ctx}: {:?}", bf16.status);
            assert_eq!(bf16.tp, 1);
        }
        // Only the CUDA targets verified with the real checkpoints list Dory 2.0.
        let n1x = mock_sm121_host("NVIDIA N1X", 128.0, 115.2, "nvidia-n1x");
        let blackwell = mock_cuda_pair("RTX PRO 6000 Blackwell", 96.0, (12, 0), "nvidia-blackwell", 1);
        for host in [&n1x, &blackwell] {
            let entries = evaluate_fit(host, &ProbeOptions { ctx: 32_768, show_all: true, ..Default::default() });
            assert!(
                entries.iter().all(|e| e.model.id != "dory2-4b"),
                "dory2-4b listed on {}",
                host.matched_target_id.unwrap_or("?")
            );
        }
    }

    #[test]
    fn mac_64gb_too_small_for_nemochonk() {
        let host = mock_mac(64.0, 48.0);
        let entries = evaluate_fit(&host, &ProbeOptions { show_all: true, ctx: 32_768, ..Default::default() });
        let nc_native = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == "MXFP4+MXFP8")
            .expect("expected consolidated NemoChonk entry when show_all=true");
        assert!(!nc_native.status.runnable());
        let nc_gguf = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == "UD-IQ3_XXS")
            .expect("expected GGUF NemoChonk entry on 64 GiB Mac");
        assert!(nc_gguf.status.runnable());
    }

    #[test]
    fn dgx_spark_2node_fits_glm5_nvfp4() {
        let host2 = mock_cuda_pair("NVIDIA GB10", 121.0, (12, 1), "nvidia-dgx-spark", 2);
        let entries2 = evaluate_fit(&host2, &ProbeOptions { ctx: 32_768, ..Default::default() });
        let g2 = entries2
            .iter()
            .find(|e| e.model.id == "glm-5.3-flash" && e.quant.name == "NVFP4")
            .expect("expected GLM-5.3-Flash NVFP4 on 2x DGX Spark");
        assert_eq!(g2.tp, 2);
        assert!(g2.status.runnable(), "2x DGX Spark should fit GLM-5.3-Flash NVFP4: {:?}", g2.status);

        let host1 = mock_cuda_pair("NVIDIA GB10", 121.0, (12, 1), "nvidia-dgx-spark", 1);
        let entries1 = evaluate_fit(&host1, &ProbeOptions { ctx: 32_768, show_all: true, ..Default::default() });
        let g1 = entries1
            .iter()
            .find(|e| e.model.id == "glm-5.3-flash" && e.quant.name == "NVFP4");
        assert!(g1.is_none_or(|e| !e.status.runnable()), "1x DGX Spark must not fit GLM-5.3-Flash NVFP4");
    }

    #[test]
    fn rtx3090_tp4_fits_nemochonk_consolidated() {
        let host = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 4);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 32_768, ..Default::default() });
        let nc = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == "MXFP4+MXFP8")
            .expect("expected NemoChonk consolidated entry on 4x RTX 3090");
        assert_eq!(nc.tp, 4);
        assert!(nc.status.runnable(), "4x 3090 NemoChonk TP=4 should fit: {:?}", nc.status);
    }

    #[test]
    fn rtx3090_tp2_runs_nemochonk_gguf_quants() {
        let host = mock_cuda_pair("RTX 3090", 24.0, (8, 6), "nvidia-ampere", 2);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 8_192, ..Default::default() });
        for quant in ["DMix-IQ2_XXS", "DMix-Q2_K"] {
            let nc = entries
                .iter()
                .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == quant)
                .unwrap_or_else(|| panic!("expected NemoChonk GGUF {quant} on 2x RTX 3090"));
            assert_eq!(nc.tp, 2, "{quant} should pick TP=2 on 2x 3090");
            assert!(nc.status.runnable(), "2x 3090 {quant} should fit: {:?}", nc.status);
        }
    }

    #[test]
    fn a6000_tp2_fits_nemochonk_consolidated() {
        let host = mock_cuda_pair("RTX A6000", 48.0, (8, 6), "nvidia-ampere", 2);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 32_768, ..Default::default() });
        let nc = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == "MXFP4+MXFP8")
            .expect("expected NemoChonk consolidated entry on 2x A6000");
        assert_eq!(nc.tp, 2);
        assert!(nc.status.runnable(), "2x A6000 NemoChonk TP=2 should fit: {:?}", nc.status);
    }

    #[test]
    fn mac_16gb_streams_nemochonk_dmix_iq2_xxs() {
        let host = mock_mac(16.0, 10.67);
        let entries = evaluate_fit(&host, &ProbeOptions { ctx: 8_192, ..Default::default() });
        let nc = entries
            .iter()
            .find(|e| e.model.id == "nemochonk-nano-95b-a7b" && e.quant.name == "DMix-IQ2_XXS")
            .expect("16 GiB Apple Silicon should stream NemoChonk DMix-IQ2_XXS");
        assert_eq!(nc.status, FitStatus::StreamingMoe);
        assert!(nc.status.runnable());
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
    fn dual_and_quad_3090_run_qwen4_q8_tp2_and_tp4() {
        let two = mock_cuda_pair("RTX 3090", 23.58, (8, 6), "nvidia-ampere", 2);
        let entries = evaluate_fit(&two, &ProbeOptions { ctx: 32768, ..Default::default() });
        let q8 = entries
            .iter()
            .find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "Q8_0")
            .expect("Qwen4 Q8_0 should be offered on 2x RTX 3090");
        assert_eq!(q8.tp, 2);
        assert!(q8.status.runnable(), "{:?} ({} GiB/card)", q8.status, q8.est_mem_per_gpu_gib);
        assert!(q8.hint.contains("--tp 2"), "{}", q8.hint);
        assert!(q8.hint.contains("--ple-cpu"), "{}", q8.hint);
        assert!(q8.hint.contains("--tp 4"), "{}", q8.hint);

        // On 4x RTX 3090 at 32K, TP=2 fits and hints `--tp 4`; at 128K, TP=4 is auto-selected directly!
        let four = mock_cuda_pair("RTX 3090", 23.58, (8, 6), "nvidia-ampere", 4);
        let entries_32k = evaluate_fit(&four, &ProbeOptions { ctx: 32768, ..Default::default() });
        let q8_32k = entries_32k
            .iter()
            .find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "Q8_0")
            .expect("Qwen4 Q8_0 should be offered on 4x RTX 3090 @ 32K");
        assert!(q8_32k.status.runnable());
        assert!(q8_32k.hint.contains("--tp 4"), "{}", q8_32k.hint);

        let entries_128k = evaluate_fit(&four, &ProbeOptions { ctx: 131072, ..Default::default() });
        let q8_128k = entries_128k
            .iter()
            .find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "Q8_0")
            .expect("Qwen4 Q8_0 should auto-select TP=4 on 4x RTX 3090 @ 128K");
        assert_eq!(q8_128k.tp, 4);
        assert!(q8_128k.status.runnable());
        assert!(q8_128k.hint.contains("--tp 4"), "{}", q8_128k.hint);

        // A single RTX 3090 cannot hold the 36.8 GiB Q8_0 trunk resident, so it runs via CUDA NVMe MoE streaming.
        let one = mock_cuda_pair("RTX 3090", 23.58, (8, 6), "nvidia-ampere", 1);
        let entries = evaluate_fit(&one, &ProbeOptions { ctx: 32768, show_all: true, ..Default::default() });
        let q8 = entries
            .iter()
            .find(|e| e.model.id == "qwen4-35b-a3b" && e.quant.name == "Q8_0")
            .expect("Qwen4 Q8_0 should be listed on 1x RTX 3090");
        assert_eq!(q8.tp, 1);
        assert_eq!(q8.status, FitStatus::StreamingMoe);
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
        assert_eq!(asr_rows.len(), 24); // 5 transcribers x 4 presets + Nemotron 3.5 Transcribe 30B IQ4_NL + diariser f16 + Voice ID embedder f16 + TinyASR int4
        let mut asr_models: Vec<&str> = asr_rows.iter().map(|r| r["model_id"].as_str().unwrap()).collect();
        asr_models.sort_unstable();
        asr_models.dedup();
        assert_eq!(asr_models.len(), 9);
        let diar: Vec<_> = asr_rows.iter().filter(|r| r["model_id"] == "nemotron-3-diarization").collect();
        assert_eq!(diar.len(), 1);
        assert_eq!(diar[0]["transcribes"], false);
        assert_eq!(diar[0]["runnable"], true);
        let speaker: Vec<_> = asr_rows
            .iter()
            .filter(|r| r["model_id"] == "speechbrain-ecapa-voxceleb")
            .collect();
        assert_eq!(speaker.len(), 1);
        assert_eq!(speaker[0]["transcribes"], false);
        assert_eq!(speaker[0]["runnable"], true);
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
            system_model: None,
            ram_total_gib: ram_gib,
            ram_available_gib: Some(ram_gib - 0.5),
            gpus: Vec::new(),
            matched_target_id: None,
            notes: Vec::new(),
            cpu_asr: true,
            cpu_simd: Some("avx2"),
            cpu_threads: 4,
            cluster: None,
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
            25,
            "expected 7 Nano + 4 Full + 7 Whisper Turbo + 5 fitting Whisper Large v3 CPU rows + Voice ID embedder + TinyASR, got {}",
            entries.len()
        );
        let count = |id: &str| entries.iter().filter(|e| e.model.id == id).count();
        assert_eq!(count("cohere-transcribe-2.0-nano"), 7);
        assert_eq!(count("cohere-transcribe-2.0"), 4);
        assert_eq!(count("whisper-large-v3-turbo"), 7);
        assert_eq!(count("whisper-large-v3"), 5);
        assert_eq!(count("speechbrain-ecapa-voxceleb"), 1);
        assert_eq!(count("tinyasr"), 1);
        for e in &entries {
            assert!(
                matches!(
                    e.model.id,
                    "cohere-transcribe-2.0-nano"
                        | "cohere-transcribe-2.0"
                        | "whisper-large-v3-turbo"
                        | "whisper-large-v3"
                        | "speechbrain-ecapa-voxceleb"
                        | "tinyasr"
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
        assert_eq!(rows.len(), 25);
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
        assert_eq!(asr.len(), 30);
        assert!(asr.iter().all(|e| matches!(e.model.id,
            "cohere-transcribe-2.0-nano"
                | "cohere-transcribe-2.0"
                | "whisper-large-v3-turbo"
                | "whisper-large-v3"
                | "speechbrain-ecapa-voxceleb"
                | "tinyasr"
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
        assert_eq!(v["models"]["asr"].as_array().unwrap().len(), 30);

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
            system_model: Some("NVIDIA DGX Spark (P4242)".into()),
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
            cluster: None,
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
        assert!(tts_text.contains("Qwen3-TTS-12Hz"), "{tts_text}");
        // Intel Arc XMX runs the same 32-lane TTS kernels through ANV subgroup size control.
        let mut vk = mock_mac(32.0, 23.0);
        vk.matched_target_id = Some("intel-arc");
        vk.gpus[0].vendor = GpuVendor::Intel;
        vk.gpus[0].backend = BackendKind::Vulkan;
        let vk_tts = render_probe(&vk, &ProbeOptions { kind: Some(ModelKind::Tts), ..Default::default() }).unwrap();
        assert!(vk_tts.contains("Qwen3-TTS-12Hz"), "{vk_tts}");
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

    #[test]
    fn classify_sm121_distinguishes_dgx_spark_oem_gb10_and_n1x_without_substring_false_positives() {
        let (target, note) = classify_sm121_target(
            "NVIDIA GB10",
            Some("NVIDIA NVIDIA_DGX_Spark (P4242)"),
            Some("Cortex-X925"),
            Some(48),
            121.7,
        );
        assert_eq!(target, "nvidia-dgx-spark");
        let note = note.expect("DGX Spark highlight note");
        assert!(note.contains("NVIDIA DGX Spark"), "{note}");
        assert!(note.contains("GB10"), "{note}");

        for board in [
            "LENOVO ThinkStation PGX",
            "ASUSTeK Ascent GX10",
            "HP ZGX Nano",
            "Dell Pro Max with GB10",
        ] {
            let (target, note) = classify_sm121_target(
                "NVIDIA GB10",
                Some(board),
                Some("Cortex-X925"),
                Some(48),
                128.0,
            );
            assert_eq!(target, "nvidia-dgx-spark", "{board}");
            let note = note.expect("OEM GB10 highlight note");
            assert!(note.contains(board), "note must highlight board {board}: {note}");
            assert!(note.contains("GB10"), "{note}");
        }

        let (target, note) = classify_sm121_target(
            "NVIDIA JMJWOA-Generic",
            None,
            Some("Cortex-X925"),
            Some(48),
            128.0,
        );
        assert_eq!(target, "nvidia-dgx-spark");
        let note = note.expect("JMJWOA GB10 highlight note");
        assert!(note.contains("JMJWOA-Generic"), "{note}");
        assert!(note.contains("GB10"), "{note}");

        for ram in [16.0, 32.0, 64.0, 128.0] {
            for gpu in ["NVIDIA N1X", "NVIDIA N1"] {
                let (target, _) = classify_sm121_target(
                    gpu,
                    None,
                    Some("Cortex-X925"),
                    Some(40),
                    ram,
                );
                assert_eq!(target, "nvidia-n1x", "{gpu} @ {ram} GiB");
            }
        }
        let (target, _) = classify_sm121_target(
            "NVIDIA Graphics",
            Some("ASUS Zenbook N1X"),
            Some("Cortex-X925"),
            Some(40),
            64.0,
        );
        assert_eq!(target, "nvidia-n1x", "DMI N1X laptop");
        let (target, _) = classify_sm121_target(
            "NVIDIA Graphics",
            None,
            Some("Cortex-X925"),
            Some(40),
            32.0,
        );
        assert_eq!(target, "nvidia-n1x", "sub-96 GiB / 40-SM sm_121a client SoC");

        // Word-boundary & DMI placeholder guards.
        let (target, _) = classify_sm121_target(
            "NVIDIA GB10",
            Some("Gen1 Board"),
            Some("Cortex-X925"),
            Some(48),
            121.7,
        );
        assert_eq!(target, "nvidia-dgx-spark", "Gen1 must not false-match N1");
        let (target, _) = classify_sm121_target(
            "NVIDIA GB10",
            Some("NVIDIA NVIDIA_DGX_Spark (P4242)"),
            Some("Intel N100"),
            Some(48),
            121.7,
        );
        assert_eq!(target, "nvidia-dgx-spark", "N100 must not false-match N1");
        assert!(has_word_token("NVIDIA N1", "N1"));
        assert!(has_word_token("N1-SoC", "N1"));
        assert!(!has_word_token("Gen1 Board", "N1"));
        assert!(!has_word_token("Intel N100", "N1"));
        assert_eq!(sanitize_dmi_value("To Be Filled By O.E.M."), None);
        assert_eq!(sanitize_dmi_value("System Product Name"), None);
        assert_eq!(
            sanitize_dmi_value("NVIDIA_DGX_Spark").as_deref(),
            Some("NVIDIA DGX Spark")
        );
    }

    fn mock_sm121_host(
        gpu_name: &str,
        ram_gib: f64,
        budget_gib: f64,
        target: &'static str,
    ) -> HostInfo {
        HostInfo {
            os: "Linux".into(),
            os_version: Some("Ubuntu 24.04".into()),
            arch: "aarch64".into(),
            cpu_model: Some("NVIDIA Grace".into()),
            ram_total_gib: ram_gib,
            ram_available_gib: Some((ram_gib - 10.0).max(1.0)),
            gpus: vec![DetectedGpu {
                index: 0,
                name: gpu_name.into(),
                vendor: GpuVendor::Nvidia,
                backend: BackendKind::Cuda,
                is_integrated: true,
                vram_total_gib: ram_gib,
                vram_free_gib: Some(budget_gib),
                effective_budget_gib: budget_gib,
                uma_heap_gib: None,
                detail: "sm_121a, 48 SMs, UMA".into(),
                cuda_cc: Some((12, 1)),
                supports_asr: true,
            }],
            matched_target_id: Some(target),
            notes: Vec::new(),
            system_model: Some("NVIDIA DGX Spark (P4242)".into()),
            cpu_asr: false,
            cpu_simd: None,
            cpu_threads: 1,
            cluster: None,
        }
    }

    #[test]
    fn n1x_and_dgx_spark_qwen3x_quant_fit_and_no_cuda_streaming_moe() {
        let n1x_target = find_hardware("nvidia-n1x").expect("nvidia-n1x hardware target");
        assert_eq!(
            n1x_target.name,
            "NVIDIA N1X / N1 Laptop & AI PC (Blackwell UMA · sm_121a)"
        );
        assert_eq!(
            MODELS
                .iter()
                .find(|m| m.id == "qwen35-122b-a10b")
                .expect("qwen35-122b-a10b catalog entry")
                .arch,
            "qwen35moe"
        );
        let gb10 = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        let entries = evaluate_fit(&gb10, &ProbeOptions::default());
        let row = |id: &str, quant: &str| {
            entries
                .iter()
                .find(|e| e.model.id == id && e.quant.name == quant)
                .unwrap_or_else(|| panic!("missing {id}/{quant} on DGX Spark"))
        };
        let q122 = row("qwen35-122b-a10b", "NVFP4");
        assert!(matches!(
            q122.status,
            FitStatus::Recommended | FitStatus::Fits
        ));
        assert!((q122.quant.weights_gib - 77.7).abs() < 0.01);
        for quant in [
            "NVFP4",
            "UD-IQ2_M",
            "UD-IQ3_XXS",
            "IQ4_XS",
            "Q4_K_M",
            "Q6_K",
            "Q8_0",
        ] {
            let e = row("qwen36-35b-a3b", quant);
            assert!(
                matches!(e.status, FitStatus::Recommended | FitStatus::Fits),
                "qwen36-35b-a3b/{quant} on DGX Spark: {:?}",
                e.status
            );
        }
        for quant in [
            "NVFP4",
            "UD-IQ2_XS",
            "UD-IQ3_XXS",
            "IQ4_XS",
            "Q4_K_M",
            "Q6_K",
            "Q8_0",
        ] {
            let e = row("qwen35-27b", quant);
            assert!(
                matches!(e.status, FitStatus::Recommended | FitStatus::Fits),
                "qwen35-27b/{quant} on DGX Spark: {:?}",
                e.status
            );
        }
        assert_eq!(
            MODELS
                .iter()
                .find(|m| m.id == "qwen38-flash-next")
                .unwrap()
                .arch,
            "qwen4exp"
        );

        let json = render_probe(
            &gb10,
            &ProbeOptions {
                json: true,
                ..Default::default()
            },
        )
        .unwrap();
        let v: Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["host"]["system"], "NVIDIA DGX Spark (P4242)");
        let text = render_probe(&gb10, &ProbeOptions::default()).unwrap();
        assert!(text.contains("System: NVIDIA DGX Spark (P4242)"));
        assert!(text.contains("NVIDIA DGX Spark (GB10"));

        let n1x = mock_sm121_host("NVIDIA N1X", 16.0, 14.4, "nvidia-n1x");
        let n1x_entries = evaluate_fit(
            &n1x,
            &ProbeOptions {
                show_all: true,
                ..Default::default()
            },
        );
        let n1x_row = |id: &str, quant: &str| {
            n1x_entries
                .iter()
                .find(|e| e.model.id == id && e.quant.name == quant)
                .unwrap_or_else(|| panic!("missing {id}/{quant} on N1X"))
        };
        for (id, quant) in [
            ("qwen35-4b", "NVFP4"),
            ("qwen35-4b", "IQ4_XS"),
            ("qwen35-9b", "NVFP4"),
            ("qwen35-9b", "IQ4_XS"),
            ("qwen35-27b", "UD-IQ2_XS"),
        ] {
            let e = n1x_row(id, quant);
            assert!(
                e.status.runnable(),
                "{id}/{quant} should fit 16 GiB N1X: {:?}",
                e.status
            );
        }
        let e_q8 = n1x_row("qwen36-35b-a3b", "Q8_0");
        assert_eq!(
            e_q8.status,
            FitStatus::TooLarge,
            "qwen36-35b-a3b/Q8_0 on 16 GiB N1X must not be runnable"
        );
        let e_nv = n1x_row("qwen36-35b-a3b", "NVFP4");
        assert_eq!(
            e_nv.status,
            FitStatus::StreamingMoe,
            "qwen36-35b-a3b/NVFP4 on 16 GiB N1X is runnable via CUDA NVMe MoE streaming"
        );
    }

    #[test]
    fn dgx_spark_glimmer_nvfp4_and_multiquant_catalog_parity() {
        let gb10 = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        for ctx in [32_768, 131_072, 1_048_576] {
            let entries = evaluate_fit(
                &gb10,
                &ProbeOptions {
                    ctx,
                    ..Default::default()
                },
            );
            let row = |quant: &str| {
                entries
                    .iter()
                    .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == quant)
                    .unwrap_or_else(|| {
                        panic!("missing muse-glimmer-1.5-30b/{quant} on DGX Spark at ctx={ctx}")
                    })
            };

            let nv = row("NVFP4");
            assert_eq!(
                nv.status,
                FitStatus::Recommended,
                "NVFP4 should be Recommended on DGX Spark at ctx={ctx}: {:?}",
                nv.status
            );
            assert!(nv.status.runnable());
            assert_eq!(nv.tp, 1);

            for quant in ["IQ2_M", "IQ4_XS", "Q4_K", "Q8_0"] {
                let e = row(quant);
                assert!(
                    e.status.runnable(),
                    "muse-glimmer-1.5-30b/{quant} should be runnable on DGX Spark at ctx={ctx}: {:?}",
                    e.status
                );
                assert_eq!(e.tp, 1);
            }
        }

        let n1x_16 = mock_sm121_host("NVIDIA N1X", 16.0, 14.4, "nvidia-n1x");
        let n1x_16_entries = evaluate_fit(
            &n1x_16,
            &ProbeOptions {
                show_all: true,
                ..Default::default()
            },
        );
        let n1x_iq2m = n1x_16_entries
            .iter()
            .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == "IQ2_M")
            .expect("missing muse-glimmer-1.5-30b/IQ2_M on 16 GiB N1X");
        assert!(n1x_iq2m.status.runnable());
        assert_eq!(n1x_iq2m.tp, 1);
        let n1x_nv_16 = n1x_16_entries
            .iter()
            .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == "NVFP4")
            .expect("missing muse-glimmer-1.5-30b/NVFP4 on 16 GiB N1X");
        assert_eq!(n1x_nv_16.status, FitStatus::TooLarge);
        assert_ne!(n1x_nv_16.status, FitStatus::StreamingMoe);

        let n1x_32 = mock_sm121_host("NVIDIA N1X", 32.0, 28.8, "nvidia-n1x");
        let n1x_32_entries = evaluate_fit(&n1x_32, &ProbeOptions::default());
        let n1x_nv_32 = n1x_32_entries
            .iter()
            .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == "NVFP4")
            .expect("missing muse-glimmer-1.5-30b/NVFP4 on 32 GiB N1X");
        assert_eq!(n1x_nv_32.status, FitStatus::Recommended);
        assert_eq!(n1x_nv_32.tp, 1);

        let entries = evaluate_fit(
            &gb10,
            &ProbeOptions {
                ctx: 32_768,
                ..Default::default()
            },
        );
        let nv = entries
            .iter()
            .find(|e| e.model.id == "muse-glimmer-1.5-30b" && e.quant.name == "NVFP4")
            .unwrap();
        assert!(
            nv.quant.notes.contains("meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
            "expected direct HF checkpoint in NVFP4 notes, got: {}",
            nv.quant.notes
        );
        assert!(
            nv.quant
                .notes
                .contains("Muse-Glimmer-1.5-30B-NVFP4-assistant"),
            "expected HF DFlash-2 assistant in NVFP4 notes, got: {}",
            nv.quant.notes
        );
        assert!(
            nv.quant.notes.contains("unsloth/Muse-Glimmer-1.5-30B-GGUF"),
            "expected GGUF checkpoint in NVFP4 notes, got: {}",
            nv.quant.notes
        );
        assert!(
            nv.hint.contains("meta-models/Muse-Glimmer-1.5-30B-NVFP4"),
            "expected probe hint to carry NVFP4 notes, got: {}",
            nv.hint
        );
        assert!(
            nv.hint.contains("lazy CUDA vision"),
            "expected CUDA TP=1 probe hint to advertise lazy CUDA vision, got: {}",
            nv.hint
        );
        assert!(
            nv.model.features.contains("multimodal vision"),
            "expected multimodal vision in muse-glimmer-1.5-30b features, got: {}",
            nv.model.features
        );
        assert!(
            nv.model.features.contains("1M"),
            "expected 1M context in muse-glimmer-1.5-30b features, got: {}",
            nv.model.features
        );
        assert!(
            nv.model.features.contains("tree-verified"),
            "expected tree-verified DFlash-2 in muse-glimmer-1.5-30b features, got: {}",
            nv.model.features
        );

        for target in ["nvidia-dgx-spark", "nvidia-n1x"] {
            let cat_json = crate::catalog::render_catalog(&crate::catalog::CatalogFilter {
                hardware: Some(target.into()),
                kind: Some(ModelKind::Llm),
                model: Some("muse-glimmer-1.5-30b".into()),
                all_quants: false,
                json: true,
            })
            .unwrap();
            let v: Value = serde_json::from_str(&cat_json).unwrap();
            let llms = v["hardware"][0]["models"]["llm"].as_array().unwrap();
            assert_eq!(llms.len(), 1);
            assert_eq!(llms[0]["id"], "muse-glimmer-1.5-30b");
            assert_eq!(llms[0]["vision"], true, "CUDA catalog target {target} must report vision=true");
            let quants = llms[0]["quantizations"].as_array().unwrap();
            assert_eq!(quants.len(), 15);
            let nv_q = quants.iter().find(|q| q["name"] == "NVFP4").unwrap();
            assert_eq!(nv_q["recommended"], true);
            assert_eq!(nv_q["min_tp"], 1);
            assert!(
                nv_q["notes"]
                    .as_str()
                    .unwrap()
                    .contains("meta-models/Muse-Glimmer-1.5-30B-NVFP4")
            );
        }
        let mac_cat: Value = serde_json::from_str(
            &crate::catalog::render_catalog(&crate::catalog::CatalogFilter {
                hardware: Some("apple-silicon".into()),
                kind: Some(ModelKind::Llm),
                model: Some("muse-glimmer-1.5-30b".into()),
                all_quants: false,
                json: true,
            })
            .unwrap(),
        )
        .unwrap();
        assert_eq!(mac_cat["hardware"][0]["models"]["llm"][0]["vision"], true);
        // Vulkan mmproj vision: AMD RDNA Wave32 WMMA or Intel Arc XMX (generic d_head-96 attention).
        for (target, vision) in [("amd-rdna-apu", true), ("amd-rdna-dgpu", true), ("intel-arc", true)] {
            let cat: Value = serde_json::from_str(&crate::catalog::render_catalog(&crate::catalog::CatalogFilter {
                hardware: Some(target.into()),
                kind: Some(ModelKind::Llm),
                model: Some("muse-glimmer-1.5-30b".into()),
                all_quants: false,
                json: true,
            })
            .unwrap())
            .unwrap();
            assert_eq!(cat["hardware"][0]["models"]["llm"][0]["vision"], vision, "{target}");
        }
    }

    #[test]
    fn dgx_spark_cluster_peer_probe_merges_two_nodes_and_enables_tp2() {
        let local = mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark");
        assert_eq!(local.supported_tp_degrees(), vec![1]);
        // Build peer JSON by rendering another DGX Spark with slightly smaller free budget.
        let peer_host = mock_sm121_host("NVIDIA GB10", 128.0, 112.0, "nvidia-dgx-spark");
        let peer_json = render_probe(
            &peer_host,
            &ProbeOptions {
                json: true,
                ..Default::default()
            },
        )
        .unwrap();
        let peer_summary = parse_peer_probe_json(&peer_json).unwrap();
        assert_eq!(peer_summary.matched_target_id.as_deref(), Some("nvidia-dgx-spark"));
        assert!((peer_summary.ram_total_gib - 128.0).abs() < 0.05);

        let rails = vec![
            RoceRailSummary {
                dev_name: "rocep1s0f1".into(),
                port_num: 1,
                netdev: "enp1s0f1np1".into(),
                ipv4: Some("192.168.100.10".into()),
                active_mtu: 1024,
                rate: Some("200 Gb/sec (4X HDR)".into()),
            },
            RoceRailSummary {
                dev_name: "roceP2p1s0f1".into(),
                port_num: 1,
                netdev: "enP2p1s0f1np1".into(),
                ipv4: Some("192.168.100.10".into()),
                active_mtu: 1024,
                rate: Some("200 Gb/sec (4X HDR)".into()),
            },
        ];

        let cluster = merge_cluster_host(local, &peer_summary, "sparky2", rails).unwrap();
        assert_eq!(cluster.gpus.len(), 2);
        assert_eq!(cluster.supported_tp_degrees(), vec![1, 2]);
        assert!((cluster.budget_per_gpu_gib(2) - 112.0).abs() < 0.05);

        // Qwen3.8-Flash-Next Q8_0 (124.6 GiB trunk) cannot fit resident on 1 Spark (112 GiB)
        // and promotes cleanly to TP=2 with `--peer sparky2` on the 256 GiB cluster.
        let entries = evaluate_fit(&cluster, &ProbeOptions::default());
        let flash_q8 = entries
            .iter()
            .find(|e| e.model.id == "qwen38-flash-next" && e.quant.name == "Q8_0")
            .expect("qwen38-flash-next Q8_0 row present");
        assert_eq!(flash_q8.tp, 2);
        assert!(flash_q8.status.runnable());
        assert!(
            flash_q8.hint.contains("--peer sparky2"),
            "cluster TP=2 hint must reference --peer sparky2: {}",
            flash_q8.hint
        );
        assert!(
            !flash_q8.hint.contains("--devices 0,1"),
            "cluster TP=2 hint must not suggest local --devices 0,1: {}",
            flash_q8.hint
        );
        assert!(
            flash_q8.hint.contains("single slot only") && !flash_q8.hint.contains("--slots 1..64"),
            "cluster TP=2 hint must advertise single slot only: {}",
            flash_q8.hint
        );

        // JSON output includes the `cluster` metadata block and 2 GPUs.
        let json_out = render_probe(
            &cluster,
            &ProbeOptions {
                json: true,
                ..Default::default()
            },
        )
        .unwrap();
        let v: Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(v["gpus"].as_array().unwrap().len(), 2);
        assert_eq!(v["tp_degrees"], json!([1, 2]));
        assert_eq!(v["cluster"]["peer"], "sparky2");
        assert_eq!(v["cluster"]["nodes"], 2);
        assert_eq!(v["cluster"]["roce_rails"].as_array().unwrap().len(), 2);
        assert!((v["cluster"]["combined_ram_total_gib"].as_f64().unwrap() - 256.0).abs() < 0.1);

        // Human text output mentions Cluster and RDMA rails.
        let text_out = render_probe(&cluster, &ProbeOptions::default()).unwrap();
        assert!(text_out.contains("Cluster: 2 nodes (local + sparky2)"));
        assert!(text_out.contains("RDMA:    2 active RoCEv2 rail(s)"));
        assert!(text_out.contains("rocep1s0f1"));
    }
}
