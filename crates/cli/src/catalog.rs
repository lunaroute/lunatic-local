//! Static catalog of supported hardware targets, models (grouped by LLM / ASR),
//! and relevant quantizations per (hardware, model).
//!
//! Used by both `lunatic-local catalog` and `lunatic-local probe`.

use anyhow::{bail, Result};
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    Llm,
    Asr,
    Tts,
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelKind::Llm => "llm",
            ModelKind::Asr => "asr",
            ModelKind::Tts => "tts",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelKind::Llm => "LLM",
            ModelKind::Asr => "ASR",
            ModelKind::Tts => "TTS",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "llm" | "llms" | "chat" => Ok(ModelKind::Llm),
            "asr" | "speech" | "audio" | "transcribe" => Ok(ModelKind::Asr),
            "tts" | "speak" | "voice" => Ok(ModelKind::Tts),
            other => bail!("unknown model type '{other}' (expected 'llm', 'asr', or 'tts')"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cuda,
    Vulkan,
    Cpu,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Metal => "metal",
            BackendKind::Cuda => "cuda",
            BackendKind::Vulkan => "vulkan",
            BackendKind::Cpu => "cpu",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BackendKind::Metal => "Metal 3/4",
            BackendKind::Cuda => "CUDA",
            BackendKind::Vulkan => "Vulkan 1.3",
            BackendKind::Cpu => "CPU",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryModel {
    Unified,
    Discrete,
    SystemRam,
}

impl MemoryModel {
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryModel::Unified => "unified",
            MemoryModel::Discrete => "discrete",
            MemoryModel::SystemRam => "system_ram",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            MemoryModel::Unified => "Unified Memory (UMA)",
            MemoryModel::Discrete => "Discrete VRAM",
            MemoryModel::SystemRam => "System RAM",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HardwareTarget {
    pub id: &'static str,
    pub name: &'static str,
    pub os: &'static str,
    pub backend: BackendKind,
    pub memory_model: MemoryModel,
    pub tp_modes: &'static [u32],
    pub summary: &'static str,
    pub all_formats_note: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct QuantEntry {
    pub name: &'static str,
    /// Approximate GPU-resident weight footprint in GiB at TP=1.
    pub weights_gib: f64,
    /// Preferred/tuned quantization for the listed hardware targets.
    pub recommended: bool,
    /// Minimum tensor-parallelism degree if required by model size/layout.
    pub min_tp: u32,
    /// Hardware target IDs where this quantization is relevant/supported.
    pub hardware_ids: &'static [&'static str],
    pub notes: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: ModelKind,
    pub arch: &'static str,
    pub params: &'static str,
    /// Approximate KV cache bytes per token per slot (FP16 baseline).
    pub kv_bytes_per_tok: f64,
    /// Approximate recurrent / SSM state bytes per slot (0 for pure attention / ASR).
    pub state_bytes_per_slot: f64,
    /// Fixed runtime overhead (ubatch + scratch + driver) in GiB.
    pub fixed_gib: f64,
    /// Approximate fraction of weights that are replicated across TP ranks (embed / head / norms).
    pub replicated_weight_frac: f64,
    pub supports_vision: bool,
    pub supports_tp: bool,
    pub features: &'static str,
    pub quants: &'static [QuantEntry],
}

const ALL_23_QSC: &str = "All 23 canonical .qsc formats: BF16, F16, F32, NVFP4, Q8_0, Q6_K, Q5_K, Q5_1, Q5_0, Q4_K, Q4_1, Q4_0, Q3_K, Q2_K, IQ4_XS, IQ4_NL, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, IQ1_S";

pub const GLIMMER_SCRATCH_GIB: f64 = 1.0;

// The general TP=1 engine remains available for mixed quantizations.
const GLIMMER_MULTI_QUANT_HW: &[&str] = &["apple-silicon", "nvidia-blackwell", "nvidia-dgx-spark", "nvidia-n1x", "nvidia-ampere"];
// Linux Vulkan `GlimmerGpu` prefills through `pipe_gemm_kq`: Q8_0, IQ4_XS, Q4_K and Q5_K via
// int8 cooperative matrices — RDNA3/3.5 WMMA (`coop_mat_i8_rdna3`, `gemm_kq_wmma.comp`) or Intel
// Xe2/Xe3 XMX 8x16x32 S8 (`coop_mat_i8_xmx`, `gemm_kq_xmx.comp`, affine per 32-block); the
// per-16-block-scale K-quants (Q2_K, Q3_K, Q6_K, mixed K_M files) stay on the dp4a `gemm_kq.comp`.
// Other IQ*/low-bit formats remain CUDA/Apple-only.
const GLIMMER_K_QUANT_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];
const GLIMMER_VK_INT8_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

// Hy-MT3-1.8B: native Metal on Apple Silicon, native Vulkan WMMA on AMD RDNA / Intel Arc, plus the
// zero-`cuBLAS` CUDA engine on `sm_86` (RTX 3090) and `sm_120a` (Blackwell). TP=1 only.
const HY_MT3_HW: &[&str] = &[
    "apple-silicon",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

// AtomicChat results.json checkpoint sizes, not nominal bits per weight.
const fn glimmer_profile_hw(name: &'static str, weights_gib: f64, hardware_ids: &'static [&'static str]) -> QuantEntry {
    QuantEntry {
        name, weights_gib, recommended: false, min_tp: 1,
        hardware_ids,
        notes: "AtomicChat / Unsloth GGUF; CUDA TP=1 1..64 slots (single slot on Metal/Vulkan)",
    }
}
const fn glimmer_profile(name: &'static str, weights_gib: f64) -> QuantEntry {
    glimmer_profile_hw(name, weights_gib, GLIMMER_MULTI_QUANT_HW)
}
const fn glimmer_k_profile(name: &'static str, weights_gib: f64) -> QuantEntry {
    glimmer_profile_hw(name, weights_gib, GLIMMER_K_QUANT_HW)
}
const fn glimmer_int8_profile(name: &'static str, weights_gib: f64) -> QuantEntry {
    QuantEntry {
        name,
        weights_gib,
        recommended: false,
        min_tp: 1,
        hardware_ids: GLIMMER_VK_INT8_HW,
        notes: "AtomicChat GGUF; Vulkan prefill via int8 coopmat (RDNA 3.5 WMMA or Intel Arc XMX 8x16x32, `gemm_kq_xmx` for Q8_0/IQ4_XS/Q4_K/Q5_K, dp4a for Q2_K/Q3_K/Q6_K); verified on Intel Arc B390 (INT4-Q4_K XMX prefill ~123 tok/s, 1.36× the dp4a path, `IQ4_XS` 98 tok/s); verified on AMD RDNA 3.5 Vulkan (181–191 tok/s pp512, 11.9–15.4 tok/s DFlash-2 tree); CUDA TP=1 1..64 slots (single slot on Metal/Vulkan)",
    }
}

// FP16 K + V, two 128-wide KV heads. For `slots > 1` on CUDA TP=1, `GlimmerCuda` retains the C=1
// fast-path bank alongside per-slot SWA rings (padded to 2,560 tokens on >= 60 GiB targets) and a
// shared 256-token paged Global KV pool (capped at 52 GiB).
pub fn glimmer_kv_gib(ctx: u32, slots: u32) -> f64 {
    const GIB: f64 = 1_073_741_824.0;
    let ctx_f = f64::from(ctx);
    let swa_toks = ctx_f.min(2048.0 + 64.0);
    let single = (13.0 * ctx_f + 39.0 * swa_toks) * 1024.0 / GIB;
    if slots <= 1 {
        single * f64::from(slots)
    } else {
        let paged_ctx = f64::from(ctx.div_ceil(256) * 256);
        let slot_swa_toks = 2048.0 + 512.0;
        let swa_slots = 39.0 * slot_swa_toks * f64::from(slots) * 1024.0 / GIB;
        let glob_pool = (13.0 * paged_ctx * f64::from(slots) * 1024.0 / GIB).min(52.0);
        single + swa_slots + glob_pool
    }
}

const ALL_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

const ALL_HW_PLUS_CPU: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
    "x86-cpu",
];

const X86_CPU_HW: &[&str] = &["x86-cpu"];

const APPLE_ONLY_HW: &[&str] = &["apple-silicon"];
// Dory 2.0 4B BF16: Apple Silicon Metal, 32-lane AMD RDNA 3/3.5 Vulkan (`dory2.comp`), and the
// zero-`cuBLAS` CUDA engine on NVIDIA DGX Spark `GB10` (`sm_121a`) and RTX 3090 (`sm_86`).
// The NVFP4 HF directory loads only on the CUDA engine (`DORY2_CUDA_HW`).
const DORY2_CUDA_HW: &[&str] = &["nvidia-dgx-spark", "nvidia-ampere"];
// Neutrino-2 FV51: Apple Silicon Metal and the zero-NCCL CUDA engine on NVIDIA RTX 3090 (`sm_86`,
// `TP = 1|2`) plus the Blackwell/DGX Spark targets (`sm_120a` / `sm_121a`).
const NEUTRINO_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-ampere",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
];
const DORY2_HW: &[&str] = &["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-dgx-spark", "nvidia-ampere"];

// NemoChonk GGUF (+ resident `.qsc` sidecar): Apple Silicon Metal and zero-cuBLAS CUDA
// (`sm_86` RTX 3090 TP=2/4 for the small quants, `sm_120a`/`sm_121a` Blackwell TP=1 or TP=4).
const NEMO_GGUF_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

const GLM5_NVFP4_HW: &[&str] = &["nvidia-dgx-spark", "nvidia-blackwell"];

// NemoChonk consolidated HF checkpoint: Apple Silicon Metal, Blackwell / DGX Spark / N1X and
// Ampere via CUDA TP=2/4 (single-GPU sm_86 cannot hold the ~52 GiB MXFP4+MXFP8 weights).
const NEMO_CONSOLIDATED_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

// Muse Glimmer `mmproj` vision on Vulkan needs the Wave32 WMMA windowed-attention kernel.
// Muse Glimmer Vulkan mmproj vision: AMD RDNA 3/3.5 Wave32 WMMA and Intel Arc XMX coopmat
// attention (`COHERE_OP_ENC_ATTN` windowed, d_head 96; verified on Arc B390: INT4-Q4_K +
// `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, chat / `/v1/decisions` / `/v1/systemone`,
// ~1.3 s ViT encode per 640x488 image).
const GLIMMER_VISION_VK_HW: &[&str] = &["amd-rdna-apu", "amd-rdna-dgpu", "intel-arc"];

const DIAR_HW: &[&str] = &["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-blackwell", "nvidia-ampere", "nvidia-dgx-spark", "nvidia-n1x"];

// Qwen3-TTS-12Hz: Apple Silicon Metal on macOS, 32-lane Vulkan (AMD RDNA Wave32 and Intel Arc
// Xe2/Xe3 via ANV `subgroupSizeControl`) on Linux, native CUDA on NVIDIA GPUs (`sm_86`/`sm_120a`/`sm_121a`).
const TTS_HW: &[&str] = &[
    "apple-silicon",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

// Nemotron 3.5 Transcribe 30B-A4B: zero-cuBLAS CUDA (IQ4_NL / NVFP4 GGUF), Apple Silicon Metal
// (32+ GiB UMA), and Linux Vulkan Intel Arc XMX (8x16x16) / AMD RDNA 3/3.5 Wave32 WMMA
// (F16 PEE encoder + IQ4_NL LLM GGUF).
const TRANSCRIBE_30B_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

const CUDA_HW: &[&str] = &[
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

/// Highest `--slots` supported for `qwen35` / `qwen35moe` on CUDA `TP = 1` (`serve --slots 1..64`);
/// mirrors `cuda::qwen35::MAX_BATCH_ROWS`.
pub const QWEN35_MAX_SLOTS: usize = 64;

// Dense Qwen3.5 NVFP4 GGUF: CUDA, Apple Silicon Metal, plus Linux Vulkan (AMD RDNA 3/3.5 and Intel
// Arc XMX — verified Qwen3.5-4B/9B native NVFP4 and Qwen3.8-27B ModelOpt F8_E4M3/NVFP4 with `.scale`
// companions on Radeon 890M, Arc B390, and Apple Silicon Metal via Qwen35Gpu).
const QWEN35_DENSE_NVFP4_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

// MoE Qwen3.6 NVFP4 GGUF: CUDA, Apple Silicon Metal, plus Linux Vulkan — AMD RDNA 3/3.5 (verified
// Qwen3.6-35B-A3B-NVFP4.gguf with per-expert & shared-expert `.scale` companions on Radeon 890M),
// Intel Arc XMX, and Apple Silicon Metal (per-expert `.scale`, fused `ffn_gate_up_exps`, and
// multislot parity verified via Qwen35Gpu). HF NVFP4 dirs stay CUDA-only.
const QWEN35_MOE_NVFP4_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

const BLACKWELL_HW: &[&str] = &[
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-n1x",
];

const METAL_AND_VULKAN_HW: &[&str] = &[
    "apple-silicon",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

/// `pplx-decider-v4` targets: Metal / Vulkan plus the native CUDA engine on DGX Spark (`GB10`) and Ampere / Ada (`sm_86`/`sm_89`).
const PPLX_DECIDER_HW: &[&str] = &[
    "apple-silicon",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
    "nvidia-dgx-spark",
    "nvidia-ampere",
];

// Qwen3.8-Flash-Next uses 512 experts / top-10 / n_ff 640, which `Qwen4Gpu` rejects on Linux
// Vulkan (256 experts / top-8 / FFN multiple of 256). Apple Metal and CUDA load it, so AMD is
// excluded until the Vulkan MoE kernels are widened.
const UMA_AND_LARGE_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-dgx-spark",
    "nvidia-n1x",
    "nvidia-ampere",
];

pub const HARDWARE_TARGETS: &[HardwareTarget] = &[
    HardwareTarget {
        id: "apple-silicon",
        name: "Apple Silicon (M1 / M2 / M3 / M4 / M5+)",
        os: "macOS 15+",
        backend: BackendKind::Metal,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "Native Metal 4 (macOS 26+) / Metal 3 (macOS 15), simdgroup_matrix (Apple7..10) + optional M5 NAX",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-blackwell",
        name: "NVIDIA Blackwell dGPU (RTX PRO 6000 / RTX 5090 / RTX 5070 Ti / RTX 5070 / RTX 5060 Ti · sm_120a)",
        os: "Linux x86_64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Discrete,
        tp_modes: &[1, 2],
        summary: "Native FP4/FP8 MMA, CUDA Graphs, zero-NCCL PCIe TP=1|2, multi-slot batching, up to 1M ctx on 96 GB RTX PRO 6000",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-dgx-spark",
        name: "NVIDIA DGX Spark (GB10 · sm_121a)",
        os: "Linux ARM64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1, 2],
        summary: "128 GiB unified LPDDR5x (256 GiB 2-node cluster via dual-rail RoCEv2 RDMA --peer), native FP4/FP8 MMA, cgroup-safe UMA budgeting",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-n1x",
        name: "NVIDIA N1X / N1 Laptop & AI PC (Blackwell UMA · sm_121a)",
        os: "Linux ARM64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "16–128 GiB unified LPDDR5x, native FP4/FP8 MMA, resident UMA fit budgeting + CUDA TP=1 NVMe MoE streaming (qwen4exp/qwen35moe)",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-ampere",
        name: "NVIDIA Ampere / Ada (RTX 3090 / RTX A6000 / RTX 4090 · sm_86 / sm_89)",
        os: "Linux x86_64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Discrete,
        tp_modes: &[1, 2, 4, 8],
        summary: "W8A16 + bit-exact NVFP4->BF16 HMMA + IMMA.16832, PCIe/NVLink TP=1|2|8, native Muse Glimmer Q4_K TP=1|2|4 + DFlash-2; sm_89 (RTX 4090) runs the sm_86 cubins",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "amd-rdna-apu",
        name: "AMD RDNA 3.5 APU (Radeon 890M / Strix Halo)",
        os: "Linux x86_64",
        backend: BackendKind::Vulkan,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "Vulkan RADV, Wave32 INT8/FP16 WMMA + ACE async compute, WMMA ViT and ASR, Qwen MoE NVMe streaming on UMA/TTM",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "amd-rdna-dgpu",
        name: "AMD RDNA 3 / RDNA 4 Discrete GPU",
        os: "Linux x86_64",
        backend: BackendKind::Vulkan,
        memory_model: MemoryModel::Discrete,
        tp_modes: &[1],
        summary: "Vulkan RADV, Wave32 WMMA + Wave64 GEMV",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "intel-arc",
        name: "Intel Arc Xe2 / Xe3 (Arc B390 / Panther Lake)",
        os: "Linux x86_64",
        backend: BackendKind::Vulkan,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "Vulkan ANV, 8x16x16 XMX CoopMat, explicit SIMD32, Q6KP screened LM head, XMX ViT and ASR (SIMD16 + SIMD32), 32-lane Qwen3-TTS, Qwen MoE NVMe streaming on UMA",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "x86-cpu",
        name: "x86_64 CPU (AVX2/FMA, AVX-512 dispatch)",
        os: "Linux / macOS x86_64",
        backend: BackendKind::Cpu,
        memory_model: MemoryModel::SystemRam,
        tp_modes: &[1],
        summary: "Pure-Rust CPU ASR for Cohere Transcribe 2.0 Nano/Full and Whisper Large v3 / v3 Turbo: AVX2/FMA (Zen/Haswell+), AVX-512 dispatch, int8-activation decoder GEMV, scalar fallback",
        all_formats_note: "Cohere Nano/Full and Whisper Large v3 / Turbo CPU presets: q4_0, q4_1, q5_0, q8_0, f16, bf16, hybrid (.asrc cache)",
    },
];

impl ModelSpec {
    pub fn supports_translate(&self) -> bool {
        self.id == "whisper-large-v3" || self.id == "nemotron-3.5-transcribe-30b-a4b"
    }

    /// True when multimodal vision input is supported for `self` on hardware target `hw_id`.
    /// Muse Glimmer: CUDA `TP=1` (lazy), Apple Silicon Metal (`mmproj`, lazy) or the Vulkan
    /// `mmproj` ViT on AMD RDNA Wave32 WMMA.
    pub fn supports_vision_on(&self, hw_id: &str) -> bool {
        self.supports_vision
            || (self.arch == "muse-glimmer"
                && (CUDA_HW.contains(&hw_id) || GLIMMER_VISION_VK_HW.contains(&hw_id) || hw_id == "apple-silicon"))
    }

    /// True when `serve --slots 2..` batches `self` on hardware target `hw_id` at TP degree `tp`:
    /// `Qwen35Cuda` and the Qwen4 GGUF CUDA engine at CUDA `TP = 1` only (`TP = 2` stays single-slot;
    /// Metal/Vulkan Qwen4 slots are gated elsewhere).
    pub fn batches_slots_on(&self, hw_id: &str, tp: u32) -> bool {
        if !CUDA_HW.contains(&hw_id) {
            return false;
        }
        match self.arch {
            "qwen35" | "qwen35moe" => matches!(tp, 1 | 2),
            "qwen4exp" => matches!(tp, 1 | 2 | 4),
            _ => false,
        }
    }

    /// False for the speaker diariser and the speaker embedder, which produce no text.
    pub fn transcribes(&self) -> bool {
        !matches!(self.arch, "nemotron3_diarization" | "ecapa_tdnn_speaker")
    }
}

// Cohere Nano/Full and Whisper Large v3 / Turbo add x86-cpu to the shared ASR presets plus
// runtime-only CPU formats.
const fn asr_cpu_presets([q4, q8, f16, hybrid]: [f64; 4]) -> [QuantEntry; 7] {
    let base = QuantEntry {
        name: "q4_1", weights_gib: q4, recommended: true, min_tp: 1,
        hardware_ids: ALL_HW_PLUS_CPU, notes: "CLI and HTTP default",
    };
    [
        base,
        QuantEntry { name: "hybrid", weights_gib: hybrid, recommended: false, hardware_ids: ALL_HW_PLUS_CPU, notes: "Rust default: F16 encoder / Q8_0 decoder", ..base },
        QuantEntry { name: "q8_0", weights_gib: q8, recommended: false, hardware_ids: ALL_HW_PLUS_CPU, notes: "8-bit", ..base },
        QuantEntry { name: "f16", weights_gib: f16, recommended: false, hardware_ids: ALL_HW_PLUS_CPU, notes: "full FP16 weights", ..base },
        QuantEntry { name: "q4_0", weights_gib: q4 * 0.95, recommended: false, min_tp: 1, hardware_ids: X86_CPU_HW, notes: "CPU runtime format" },
        QuantEntry { name: "q5_0", weights_gib: q4 * 1.15, recommended: false, min_tp: 1, hardware_ids: X86_CPU_HW, notes: "CPU runtime format" },
        QuantEntry { name: "bf16", weights_gib: f16, recommended: false, min_tp: 1, hardware_ids: X86_CPU_HW, notes: "CPU runtime format" },
    ]
}

pub const MODELS: &[ModelSpec] = &[
    // ── LLMs ────────────────────────────────────────────────────────────────
    ModelSpec {
        id: "qwen4-35b-a3b",
        name: "Qwen4-35B-A3B",
        kind: ModelKind::Llm,
        arch: "qwen4exp",
        params: "35B MoE (3B active)",
        kv_bytes_per_tok: 49_152.0, // sparse/hybrid full-attn KV + index
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.90,
        replicated_weight_frac: 0.08,
        supports_vision: true,
        supports_tp: true,
        features: "vision, DFlash2, mmap PLE, Apple Silicon Metal --slots 2..8 concurrent greedy decode (M5+ --slots 2..4 sampled lanes), Linux Vulkan --slots N concurrent greedy decode (M=B rows; sampled/multimodal use c=1)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 19.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native FP4 MMA on Blackwell (auto GPU 20.5B PLE on 96 GB RTX PRO 6000 & 128 GB DGX Spark GB10); HMMA on Ampere",
            },
            QuantEntry {
                name: "MXFP8",
                // 40 × 256 × 3 × 2048 × 512 routed weights: +14.06 GiB vs NVFP4.
                weights_gib: 33.3,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "HF FP8 experts rescaled to MXFP8; TP=1/2, auto GPU PLE on 96–128 GB Blackwell/GB10, excludes optional draft",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 18.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "auto GPU PLE on >=48 GiB CUDA / DGX Spark; paged via mmap on macOS (0 GiB VRAM)",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 20.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced speed & quality (Q8P screened LM head on CUDA)",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 28.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "Q6KP screened LM head on CUDA & Intel Arc + O(1) LPT MoE",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 36.8,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit (Q8P screened LM head on CUDA; 2x 3090 --tp 2 host PLE / 4x 3090 --tp 4 VramSharded PLE)",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 14.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16 GiB / 24 GiB systems",
            },
            QuantEntry {
                name: "UD-IQ2_M",
                weights_gib: 13.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "imatrix 2.7-bpw MoE; fits 16 GiB UMA (mmap PLE) & 266.7 tok/s DFlash-2 on DGX Spark GB10",
            },
        ],
    },
    ModelSpec {
        id: "qwen38-flash-next",
        name: "Qwen3.8-Flash-Next",
        kind: ModelKind::Llm,
        arch: "qwen4exp",
        params: "180B MoE (6B active)",
        kv_bytes_per_tok: 65_536.0,
        state_bytes_per_slot: 134_217_728.0,
        fixed_gib: 1.20,
        replicated_weight_frac: 0.06,
        supports_vision: false,
        supports_tp: true,
        features: "HF/GGUF NVFP4, mmap Engram PLE, TP=8 on 24 GiB Ampere, 128+ GiB UMA (512-expert/top-10/n_ff=640 shape: Apple Metal & CUDA only)",
        quants: &[
            QuantEntry {
                name: "UD-IQ2_XS",
                weights_gib: 54.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "trunk + compact Engram PLE; fits 128 GiB DGX Spark GB10",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 68.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "fits 128 GiB DGX Spark GB10 / 96 GiB UMA",
            },
            QuantEntry {
                name: "NVFP4",
                weights_gib: 78.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "78.9 GiB trunk (128.6 GiB full incl. Engram PLE); native FP4 MMA on Blackwell & GB10",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 96.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "compact 4-bit for 128 GiB UMA / multi-GPU",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 105.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "8x RTX 3090 (TP=8) or 128+ GiB UMA",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 124.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "124.6 GiB trunk; 128.6+ GiB UMA / multi-GPU",
            },
        ],
    },
    ModelSpec {
        id: "qwen35-122b-a10b",
        name: "Qwen3.5-122B-A10B",
        kind: ModelKind::Llm,
        arch: "qwen35moe",
        params: "122B MoE (10B active)",
        kv_bytes_per_tok: 40_960.0,
        state_bytes_per_slot: 67_108_864.0,
        fixed_gib: 1.00,
        replicated_weight_frac: 0.08,
        supports_vision: true,
        supports_tp: true,
        features: "vision, HF/GGUF NVFP4, inline MoE MTP + DFlash-2, T>=0 speculative sampling, BurstEdit, CUDA TP=1 --slots 1..64 (Metal & Linux Vulkan --slots 2..8 concurrent greedy decode; single slot on TP=2)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 77.7,
                recommended: true,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "nvidia/Qwen3.5-122B-A10B-NVFP4 + inline MTP; single-box 128 GiB DGX Spark GB10 / RTX PRO 6000",
            },
            QuantEntry {
                name: "UD-IQ2_M",
                weights_gib: 41.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "imatrix 2.7-bpw MoE for 128 GiB UMA / GB10",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 48.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 3-bit MoE for 128 GiB UMA / GB10",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 63.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced compact 4-bit for 96-128 GiB UMA",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 71.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit with inline MTP / DFlash-2",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 124.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit for 256+ GiB UMA / multi-GPU",
            },
        ],
    },
    ModelSpec {
        id: "qwen36-35b-a3b",
        name: "Qwen3.6-35B-A3B",
        kind: ModelKind::Llm,
        arch: "qwen35moe",
        params: "35B MoE (3B active)",
        kv_bytes_per_tok: 40_960.0,
        state_bytes_per_slot: 67_108_864.0,
        fixed_gib: 0.80,
        replicated_weight_frac: 0.08,
        supports_vision: true,
        supports_tp: true,
        features: "vision, HF/GGUF NVFP4, inline/external MTP, DFlash (B=16), T>=0 speculative sampling, BurstEdit, CUDA TP=1 --slots 1..64 (Metal & Linux Vulkan --slots 2..8 concurrent greedy decode; single slot on TP=2)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 21.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: QWEN35_MOE_NVFP4_HW,
                notes: "nvidia/Qwen3.6-35B-A3B-NVFP4 (HF dir CUDA-only) / NVFP4 GGUF incl. per-expert .scale on Apple Silicon Metal, AMD RDNA 3.5 Vulkan (Radeon 890M), Intel Arc B390 XMX & Blackwell/GB10",
            },
            QuantEntry {
                name: "UD-IQ2_M",
                weights_gib: 11.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16 GiB N1/N1X & laptops with DFlash; inline/external MTP",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 14.1,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 3-bit for 16-24 GiB systems",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 18.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 24 GiB GPUs & 32 GiB Macs",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 20.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "default balanced quant with inline MTP",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 27.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "Q6KP/Q8P screened LM head on CUDA & Intel Arc",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 36.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "qwen35-27b",
        name: "Qwen3.5 / 3.6 / 3.8-27B",
        kind: ModelKind::Llm,
        arch: "qwen35",
        params: "27B dense",
        kv_bytes_per_tok: 65_536.0,
        state_bytes_per_slot: 100_663_296.0,
        fixed_gib: 0.70,
        replicated_weight_frac: 0.08,
        supports_vision: true,
        supports_tp: true,
        features: "vision, hybrid GDN + full attention, DFlash-2 + external MTP, CUDA TP=1 --slots 1..64 (Metal & Linux Vulkan --slots 2..8 concurrent greedy decode; single slot on TP=2)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 19.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: QWEN35_DENSE_NVFP4_HW,
                notes: "nvidia/Qwen3.8-27B-NVFP4 & ggml-org Qwen3.8-27B-NVFP4.gguf; DFlash-2 + mtp-Qwen3.8-27B; native FP4 on Blackwell/GB10, HMMA on Ampere; GGUF incl. F8_E4M3/.scale on Apple Silicon Metal, AMD RDNA 3.5 Vulkan and Intel Arc B390 XMX, HF dir CUDA-only",
            },
            QuantEntry {
                name: "UD-IQ2_XS",
                weights_gib: 7.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16 GiB N1/N1X & laptops",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 10.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16-24 GiB systems",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 14.4,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 24 GiB single GPU / 24-32 GiB UMA",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 16.6,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced dense 4-bit",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 22.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 28.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "qwen35-9b",
        name: "Qwen3.5-9B",
        kind: ModelKind::Llm,
        arch: "qwen35",
        params: "9B dense",
        kv_bytes_per_tok: 32_768.0,
        state_bytes_per_slot: 50_331_648.0,
        fixed_gib: 0.55,
        replicated_weight_frac: 0.10,
        supports_vision: true,
        supports_tp: false,
        features: "vision, fast single-GPU / laptop UMA, NVFP4 + DFlash (B=16), CUDA TP=1 --slots 1..64 (Metal & Linux Vulkan --slots 2..8 concurrent greedy decode)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 5.4,
                recommended: true,
                min_tp: 1,
                hardware_ids: QWEN35_DENSE_NVFP4_HW,
                notes: "native FP4 on Blackwell/GB10/N1X; HMMA on Ampere; DFlash (B=16) + external MTP; GGUF on Apple Silicon Metal, AMD RDNA 3.5 Vulkan (Radeon 890M, MTP accepted) and Intel Arc B390 XMX (9B MTP NVFP4, inline MTP)",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 5.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 8-16 GiB systems",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 5.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 7.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 9.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "qwen35-4b",
        name: "Qwen3.5-4B",
        kind: ModelKind::Llm,
        arch: "qwen35",
        params: "4B dense",
        kv_bytes_per_tok: 24_576.0,
        state_bytes_per_slot: 33_554_432.0,
        fixed_gib: 0.48,
        replicated_weight_frac: 0.12,
        supports_vision: true,
        supports_tp: false,
        features: "vision, DFlash + Weaver tree, NVFP4 + external MTP, CUDA TP=1 --slots 1..64 (Metal & Linux Vulkan --slots 2..8 concurrent greedy decode)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 2.6,
                recommended: true,
                min_tp: 1,
                hardware_ids: QWEN35_DENSE_NVFP4_HW,
                notes: "native FP4 on Blackwell/GB10/N1X; DFlash (B=16) + external MTP; GGUF on Apple Silicon Metal and AMD RDNA 3.5 Vulkan (Radeon 890M)",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 2.3,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "99.8% DRAM ceiling on Apple M4",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 2.6,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 3.4,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 4.3,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "hy-mt3-1.8b",
        name: "Tencent Hy-MT3-1.8B",
        kind: ModelKind::Llm,
        arch: "hunyuan-dense",
        params: "1.8B",
        kv_bytes_per_tok: 32.0 * 4.0 * 128.0 * 4.0, // FP16 K and V
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.48,
        replicated_weight_frac: 0.0,
        supports_vision: false,
        supports_tp: false,
        features: "Text translation via chat, packed 128-wide Q without gate, tied embeddings, Metal + Vulkan WMMA prefill + CUDA (sm_86 / sm_120a), LUNATIC_HY_BATCH=16 concurrent batching (Metal/Vulkan), TP=1 only",
        quants: &[
            QuantEntry {
                name: "Q4_K_M", weights_gib: 1.26, recommended: true, min_tp: 1,
                hardware_ids: HY_MT3_HW, notes: "tencent/Hy-MT3-1.8B-GGUF",
            },
            QuantEntry {
                name: "Q8_0", weights_gib: 1.78, recommended: false, min_tp: 1,
                hardware_ids: HY_MT3_HW, notes: "tencent/Hy-MT3-1.8B-GGUF",
            },
        ],
    },
    ModelSpec {
        id: "muse-glimmer-1.5-30b",
        name: "Muse Glimmer 1.5 30B",
        kind: ModelKind::Llm,
        arch: "muse-glimmer",
        params: "30B",
        kv_bytes_per_tok: 13.0 * 1024.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: GLIMMER_SCRATCH_GIB,
        replicated_weight_frac: 0.0,
        supports_vision: false,
        supports_tp: true,
        features: "HF/GGUF NVFP4 (CUDA Blackwell TP=1|2 & DGX Spark GB10 up to 1M ctx, TP=1 1..64 slots w/ 256-tok paged Global KV & T>=0 batched DFlash-2), native CUDA TP=1|2|4 and macOS Metal multimodal vision (HF vision_config & GGUF mmproj, lazy 0 MiB idle, +1.97 GiB W8A8 / +3.78 GiB F16 on first image) plus Vulkan mmproj vision on AMD RDNA 3.5 and Intel Arc XMX (generic d_head-96 attention), Q4_K/Q8_0/K-quant TP=1|2|4, Metal and Vulkan RDNA 3.5/XMX; SWA-2048 + Global NoPE, tree-verified & T>=0 on-GPU DFlash-2, BurstEdit",
        quants: &[glimmer_profile("IQ2_XXS", 7.41), QuantEntry {
            name: "IQ2_XS",
            weights_gib: 8.12,
            recommended: false,
            min_tp: 1,
            hardware_ids: GLIMMER_MULTI_QUANT_HW,
            notes: "AtomicChat IQ2_XS/Q2_K/Q4_K/Q5_K; CUDA TP=1 1..64 slots (single slot on Metal)",
        },
        glimmer_profile("IQ2_S", 8.51),
        glimmer_profile("IQ2_M", 9.17),
        glimmer_k_profile("Q2_K", 9.96),
        glimmer_profile("IQ3_XXS", 10.38),
        glimmer_profile("IQ3_S", 11.67),
        QuantEntry {
            name: "Q3_K_M",
            weights_gib: 12.74,
            recommended: false,
            min_tp: 1,
            hardware_ids: GLIMMER_K_QUANT_HW,
            notes: "AtomicChat mixed Q3_K/Q4_K/Q5_K/Q6_K; CUDA TP=1 1..64 slots (single slot on Metal/Vulkan)",
        },
        glimmer_int8_profile("IQ4_XS", 14.18),
        QuantEntry {
            name: "Q4_K",
            weights_gib: 14.61,
            recommended: true,
            min_tp: 1,
            hardware_ids: ALL_HW,
            notes: "Meta QAD native INT4 GGUF (verified on AMD RDNA 3.5 @ 185.5 tok/s pp512 / 18.4 tok/s DFlash-2 tree / 30.6 BurstEdit, RTX 3090 CUDA TP=1|2|4, and CUDA TP=1 1..64 slots)",
        },
        QuantEntry {
            name: "NVFP4",
            weights_gib: 15.24,
            recommended: true,
            min_tp: 1,
            hardware_ids: CUDA_HW,
            notes: "Direct HF meta-models/Muse-Glimmer-1.5-30B-NVFP4 (+ Muse-Glimmer-1.5-30B-NVFP4-assistant & lazy 50L Tensor-Core CUDA ViT) & unsloth/Muse-Glimmer-1.5-30B-GGUF (+ mmproj*.gguf & 1.75 GiB NVFP4 DFlash-2; TP=1 1..64 slots paged Global KV + batched DFlash-2, tree-verified C=1 & T>=0 on-GPU DFlash-2, up to 1M ctx on DGX Spark GB10)",
        },
        glimmer_k_profile("Q4_K_M", 15.78),
        glimmer_k_profile("Q5_K_M", 18.46),
        glimmer_k_profile("Q6_K", 21.30),
        glimmer_int8_profile("Q8_0", 27.58)],
    },
    ModelSpec {
        id: "flint-v1.1",
        name: "Flint v1.1",
        kind: ModelKind::Llm,
        arch: "flint",
        params: "12B dense",
        kv_bytes_per_tok: 40_960.0,
        state_bytes_per_slot: 33_554_432.0,
        fixed_gib: 0.55,
        replicated_weight_frac: 0.10,
        supports_vision: false,
        supports_tp: true,
        features: "PLD/SuffixDrafter, fits 16 GiB Mac / RTX 5060 Ti",
        quants: &[
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 6.4,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16 GiB laptops & GPUs comfortably",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 7.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 9.8,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 12.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "inkling-2-mini",
        name: "Inkling-2-Mini",
        kind: ModelKind::Llm,
        arch: "inkling2_loop",
        params: "Looped Transformer",
        kv_bytes_per_tok: 43_008.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 1.50,
        replicated_weight_frac: 0.10,
        supports_vision: true,
        supports_tp: true,
        features: "vision, DSpark speculative, HF safetensors on CUDA; TP=2/4 on 24 GiB RTX 3090 (Q6_K/Q8_0)",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 7.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native Blackwell FP4 / Ampere dequant + DSpark",
            },
            QuantEntry {
                name: "BF16 (HF)",
                weights_gib: 17.3,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native HF safetensors directory on CUDA (18.2 GiB file, 17.3 GiB GPU weights + 0.6 GiB mtp.safetensors)",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 14.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 4-bit GGUF (14.65 GiB file; fits 1x 24 GiB RTX 3090)",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 15.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit GGUF (15.47 GiB file; fits 1x 24 GiB RTX 3090)",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 22.3,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision GGUF (23.0 GiB file, 22.3 GiB GPU weights): TP=2 on 24 GiB RTX 3090",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 25.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit GGUF (25.9 GiB file, 25.0 GiB GPU weights): TP=2 on RTX 3090, TP=4 for 256K+ context",
            },
        ],
    },
    ModelSpec {
        id: "nemotron-35-lightning-30b-a3b",
        name: "Nemotron-3.5-Lightning-30B-A3B",
        kind: ModelKind::Llm,
        arch: "nemotron_h_moe",
        params: "30B MoE (3B active)",
        kv_bytes_per_tok: 24_576.0,
        state_bytes_per_slot: 241_172_480.0,
        fixed_gib: 0.70,
        replicated_weight_frac: 0.12,
        supports_vision: false,
        supports_tp: true,
        features: "Mamba-2 + NoPE GQA, inline/external MTP, eval_logits_batch, TP=2",
        quants: &[
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 23.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "default fast 4-bit with inline MTP; fits 2x 16 GiB at TP=2",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 17.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "bartowski/unsloth 4-bit (IQ4_NL/Q4_0 experts, inline MTP); fits a 24 GiB UMA/iGPU heap — verified on Intel Arc B390 (18.17 GiB @ 4K, 49 tok/s MTP / 38 plain, ~540 tok/s prefill, 11.9K-token recall)",
            },
            QuantEntry {
                name: "Q4_0",
                weights_gib: 17.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "official NVIDIA GGUF; external MTP, lowest VRAM at TP=1/2",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 30.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "nemotron-3-nano-4b",
        name: "Nemotron-3-Nano-4B",
        kind: ModelKind::Llm,
        arch: "nemotron_h",
        params: "4B hybrid Mamba-2",
        kv_bytes_per_tok: 8_192.0,
        state_bytes_per_slot: 146_800_640.0,
        fixed_gib: 0.48,
        replicated_weight_frac: 0.15,
        supports_vision: false,
        supports_tp: false,
        features: "Mamba-2 + NoPE GQA + ReLU2, eval_logits_batch",
        quants: &[
            QuantEntry {
                name: "Q8_0",
                weights_gib: 3.9,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit, fits all devices",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 2.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 4-bit",
            },
        ],
    },
    ModelSpec {
        id: "dory2-4b",
        name: "Dory-2.0-4B",
        kind: ModelKind::Llm,
        arch: "dory2",
        params: "4B looped DeltaProduct / attention hybrid",
        // Fitted to `model::dory2::dory2_memory_bytes` at the 4-loop cap: KV is 61,440 bytes per token
        // (15 caches, `attn_caches(4)`: 3 recurrent-block attention layers x 4 loops + 3 in the input and
        // output blocks, each 8 KV heads x 128 x K and V, f16). `weights_gib` is the BF16 weight bytes the engine counts;
        // `fixed_gib` is the rest that does not grow with context (conditioning table, DeltaProduct
        // states, prefix anchors, prefill scratch). A test pins the estimate to the engine's figure.
        kv_bytes_per_tok: 61_440.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.59,
        replicated_weight_frac: 0.15,
        supports_vision: false,
        supports_tp: false,
        features: "1-4 loops per request (num_loops), per_loop KV cache, thinking + tool calls, single slot; Apple Silicon Metal, Vulkan (AMD RDNA 3/3.5 16x16x16 WMMA, Intel Arc Xe2/Xe3 8x16x16 XMX) & CUDA (sm_86 RTX 3090, sm_121a) NVFP4/Q8/BF16 QscLinear, no BurstEdit on CUDA, no last_loop",
        quants: &[
            QuantEntry {
                name: "BF16",
                weights_gib: 7.49,
                recommended: false,
                min_tp: 1,
                hardware_ids: DORY2_HW,
                notes: "NVIDIA GGUF as published (8.2 GB file); Tested on Apple M4 Max, macOS 26; AMD Radeon 890M (RDNA 3.5 Vulkan, 576/576 llama.cpp parity); Intel Arc B390 (Xe3 XMX Vulkan, 576/576 llama.cpp parity, 837 tok/s prefill & 13.3 tok/s decode at K=2); CUDA engine verified on NVIDIA GB10 (sm_121a) and RTX 3090 (sm_86), 288/288 llama.cpp parity on both.",
            },
            QuantEntry {
                name: "NVFP4 (mixed)",
                weights_gib: 3.29,
                recommended: true,
                min_tp: 1,
                hardware_ids: DORY2_CUDA_HW,
                notes: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 HF dir (NVFP4 + MXFP8 + BF16); CUDA on NVIDIA GB10 (sm_121a) and RTX 3090 (sm_86)",
            },
        ],
    },
    ModelSpec {
        id: "neutrino-2",
        name: "Neutrino-2",
        kind: ModelKind::Llm,
        arch: "neutrino2",
        params: "24B looped 128-expert MoE (FV51 cyclic 4-8 bit)",
        // Matches `model::neutrino::metal::working_set` with fused expert decode: KV is 32,768
        // bytes per token plus a 0.23 GiB capped local-attention term inside `fixed_gib`.
        // `weights_gib` is the engine's upper bound (two bits per weight); the published
        // checkpoint's packed payload is 3.81 GiB.
        kv_bytes_per_tok: 32_768.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 2.23,
        replicated_weight_frac: 0.15,
        supports_vision: false,
        supports_tp: true,
        features: "text only, one slot, FP16 KV, optional EAGLE3 draft, CUDA TP=1|2 (sm_86/sm_120a/sm_121a) or one Metal GPU",
        quants: &[QuantEntry {
            name: "FV51",
            weights_gib: 5.695,
            recommended: true,
            min_tp: 1,
            hardware_ids: NEUTRINO_HW,
            notes: "Fermion-2 checkpoint directory (4.8 GB); CUDA TP=1|2 (expert-parallel + head-sharded attention), fused decode 16 GB+, Metal 16 GB+.",
        }],
    },
    ModelSpec {
        id: "nemotron-35-super-120b-a12b",
        name: "Nemotron-3.5-Super-120B-A12B",
        kind: ModelKind::Llm,
        arch: "nemotron_h_moe",
        params: "120B LatentMoE (12B active)",
        kv_bytes_per_tok: 49_152.0,
        state_bytes_per_slot: 450_000_000.0,
        fixed_gib: 1.20,
        replicated_weight_frac: 0.08,
        supports_vision: false,
        supports_tp: false,
        features: "LatentMoE + Mamba-2 + MTP, high-RAM UMA",
        quants: &[
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 68.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "128+ GiB unified memory",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 62.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 4-bit for 96+ GiB UMA",
            },
        ],
    },
    ModelSpec {
        id: "nemotron-35-decision-8b",
        name: "Nemotron-3.5-Decision-8B",
        kind: ModelKind::Llm,
        arch: "mistral3",
        params: "8B bidirectional encoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.65,
        replicated_weight_frac: 0.12,
        supports_vision: false,
        supports_tp: false,
        features: "decision-only (/v1/decisions, /v1/systemone), BAT=0.0",
        quants: &[
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 4.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fast calibrated decision scoring",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 8.4,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "highest Brier/accuracy 8-bit",
            },
        ],
    },
    ModelSpec {
        id: "pplx-decider-v1.3",
        name: "Perplexity Decider v1.3 (27B)",
        kind: ModelKind::Llm,
        arch: "pplx-decider-v4",
        params: "27B hybrid GDN + noncausal decision encoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.75,
        replicated_weight_frac: 0.05,
        supports_vision: true,
        supports_tp: false,
        features: "decision-only protocol v4 (/v1/systemone, /v1/decisions), noul/choice/score up to 255 options, 1.6 MP vision, HF safetensors (--quant bf16|q8_0|q4_1) & GGUF",
        quants: &[
            QuantEntry {
                name: "Q8_0",
                weights_gib: 28.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "closest to BF16 reference (~28.5 GiB via GGUF or HF --quant q8_0)",
            },
            QuantEntry {
                name: "Q4_1 / IQ4_XS",
                weights_gib: 16.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "fits 24–36 GiB Macs/APUs via GGUF or HF --quant q4_1",
            },
            QuantEntry {
                name: "BF16",
                weights_gib: 49.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "lossless reference weights from HF directory (64+ GiB RAM)",
            },
        ],
    },
    ModelSpec {
        id: "pplx-decider-flash-v1.3",
        name: "Perplexity Decider Flash v1.3 (5B)",
        kind: ModelKind::Llm,
        arch: "pplx-decider-v4",
        params: "5B hybrid GDN + noncausal decision encoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.50,
        replicated_weight_frac: 0.05,
        supports_vision: true,
        supports_tp: false,
        features: "decision-only protocol v4 (/v1/systemone, /v1/decisions), noul/choice/score up to 255 options, 1.6 MP vision, HF safetensors (--quant bf16|q8_0|q4_1) & GGUF",
        quants: &[
            QuantEntry {
                name: "Q8_0",
                weights_gib: 5.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "recommended fast decision model (~5.2 GiB via GGUF or HF --quant q8_0)",
            },
            QuantEntry {
                name: "Q4_1 / IQ4_XS",
                weights_gib: 2.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "compact 4-bit (~2.9 GiB via GGUF or HF --quant q4_1)",
            },
            QuantEntry {
                name: "BF16",
                weights_gib: 9.7,
                recommended: false,
                min_tp: 1,
                hardware_ids: PPLX_DECIDER_HW,
                notes: "lossless reference weights from HF directory (16+ GiB RAM)",
            },
        ],
    },
    ModelSpec {
        id: "glm-5.3-flash",
        name: "GLM-5.3-Flash",
        kind: ModelKind::Llm,
        arch: "glm5_next",
        params: "321B MoE (18B active)",
        kv_bytes_per_tok: 11_904.0,
        state_bytes_per_slot: 149_528_576.0,
        fixed_gib: 2.0,
        replicated_weight_frac: 0.015,
        supports_vision: false,
        supports_tp: true,
        features: "45L hybrid (34 KDA + 11 NoPE MLA/DSA kpool=4), 4-stream mHC, 288 routed NVFP4 experts, 1M ctx; text-only v1 runs CUDA TP=2 on 2x DGX Spark (--peer) or 2x Blackwell",
        quants: &[QuantEntry {
            name: "NVFP4",
            weights_gib: 175.5,
            recommended: true,
            min_tp: 2,
            hardware_ids: GLM5_NVFP4_HW,
            notes: "nvidia/GLM-5.3-Flash-NVFP4 text-only (skips 24L vision & 13.5 GiB BF16 L45 MTP); ~88.5 GiB/Spark at TP=2 over dual-rail RoCEv2 RDMA",
        }],
    },
    ModelSpec {
        id: "nemochonk-nano-95b-a7b",
        name: "NemoChonk-Nano-95B-A7B",
        kind: ModelKind::Llm,
        arch: "nemochonk",
        params: "95B MoE (6.7B active)",
        kv_bytes_per_tok: 5_940.0,
        state_bytes_per_slot: 30_408_704.0,
        fixed_gib: 1.50,
        // Token embeddings (1.5 GiB) + router gate/down + routed up_proj + MTP fusion stay
        // replicated; the LM head is vocabulary-parallel and all FFN/expert weights are sharded.
        replicated_weight_frac: 0.035,
        supports_vision: false,
        supports_tp: true,
        features: "Mistral 5 Nano consolidated MXFP4 & GGUF resident .qsc + GDP + DSA + depth-3 MTP + NVMe expert streaming + 1M ctx; CUDA GGUF runs TP=1|2|4 (2x/4x 3090), consolidated TP=2|4",
        quants: &[
            QuantEntry {
                name: "DMix-IQ2_XXS",
                weights_gib: 24.9,
                recommended: true,
                min_tp: 1,
                hardware_ids: NEMO_GGUF_HW,
                notes: "GGUF (~2.8 GiB pinned Q5_K/Q6_K/Q8_0 trunk + ~21.7 GiB IQ2 routed experts); streams on 16–32 GiB Apple Silicon, 100%-resident on 36+ GiB Macs and 2x 24 GiB RTX 3090 (TP=2)",
            },
            QuantEntry {
                name: "DMix-Q2_K",
                weights_gib: 28.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: NEMO_GGUF_HW,
                notes: "48 GB Mac / 32 GB GPU GGUF (KL 0.0924; ~3.35 GiB pinned trunk + ~24.4 GiB Q2_K/IQ2 routed experts); streams on 16–36 GiB Apple Silicon, resident on 48+ GiB Macs and 2x 24 GiB RTX 3090 (TP=2)",
            },
            QuantEntry {
                name: "UD-Q2_K_XL",
                weights_gib: 35.7,
                recommended: false,
                min_tp: 1,
                hardware_ids: NEMO_GGUF_HW,
                notes: "GGUF (~3.2 GiB pinned trunk + ~32.0 GiB routed experts); streams on 24–36 GiB Apple Silicon, resident on 48+ GiB Macs and 2x/4x RTX 3090 (TP=2/4)",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 38.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: NEMO_GGUF_HW,
                notes: "GGUF (~3.3 GiB pinned trunk + ~34.7 GiB IQ3/MXFP4 routed experts); streams on 24–48 GiB Apple Silicon, resident on 64+ GiB Macs and 2x/4x RTX 3090 (TP=2/4)",
            },
            QuantEntry {
                name: "MXFP4_MOE",
                weights_gib: 49.7,
                recommended: false,
                min_tp: 1,
                hardware_ids: NEMO_GGUF_HW,
                notes: "GGUF (~4.3 GiB Q8_0 trunk + lossless native MXFP4 routed experts); streams on 32–64 GiB Apple Silicon, resident on 96+ GiB Macs and 4x RTX 3090 (TP=4)",
            },
            QuantEntry {
                name: "MXFP4+MXFP8",
                weights_gib: 51.9,
                recommended: true,
                min_tp: 1,
                hardware_ids: NEMO_CONSOLIDATED_HW,
                notes: "native Mistral consolidated-*.safetensors + depth-3 MTP: 96+ GB Apple Silicon (Metal 4), 96 GB RTX PRO 6000, 128 GB DGX Spark; CUDA TP=2/4 on multi-GPU Ampere/Blackwell (4x RTX 3090, 2x A6000/5090)",
            },
        ],
    },
    // ── ASR ─────────────────────────────────────────────────────────────────
    ModelSpec {
        id: "cohere-transcribe-2.0-nano",
        name: "Cohere Transcribe 2.0 Nano",
        kind: ModelKind::Asr,
        arch: "cohere_asr",
        params: "0.45B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.25,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "multilingual transcription, verbatim/clean modes; x86_64 CPU",
        quants: &asr_cpu_presets([0.25, 0.45, 0.85, 0.82]),
    },
    ModelSpec {
        id: "cohere-transcribe-2.0",
        name: "Cohere Transcribe 2.0 Full",
        kind: ModelKind::Asr,
        arch: "cohere_asr",
        params: "2.15B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.45,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "multilingual transcription, verbatim/clean modes; x86_64 CPU",
        quants: &asr_cpu_presets([1.2, 2.2, 4.0, 3.9]),
    },
    ModelSpec {
        id: "nemotron-3.5-asr",
        name: "Nemotron 3.5 ASR Streaming",
        kind: ModelKind::Asr,
        arch: "nemotron_asr",
        params: "0.6B Conformer-TDT",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.35,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "fast streaming-friendly Conformer ASR",
        quants: &[
            QuantEntry {
                name: "q4_1",
                weights_gib: 0.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "default fast 4-bit",
            },
            QuantEntry {
                name: "q5_0",
                weights_gib: 0.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "5-bit",
            },
            QuantEntry {
                name: "q8_0",
                weights_gib: 0.8,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "8-bit",
            },
            QuantEntry {
                name: "f16",
                weights_gib: 1.3,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "full FP16 weights",
            },
        ],
    },
    ModelSpec {
        id: "whisper-large-v3-turbo",
        name: "Whisper Large v3 Turbo",
        kind: ModelKind::Asr,
        arch: "whisper",
        params: "0.81B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.35,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "multilingual transcription only; x86_64 CPU",
        quants: &asr_cpu_presets([0.5, 0.85, 1.55, 1.5]),
    },
    ModelSpec {
        id: "whisper-large-v3",
        name: "Whisper Large v3",
        kind: ModelKind::Asr,
        arch: "whisper",
        params: "1.55B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        // 32-layer cross-attention KV + self-attention KV + encoder scratch on every backend.
        fixed_gib: 0.85,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "multilingual transcription and translation to English; x86_64 CPU",
        quants: &asr_cpu_presets([1.2, 1.9, 3.1, 2.45]),
    },
    ModelSpec {
        id: "nemotron-3.5-transcribe-30b-a4b",
        name: "Nemotron 3.5 Transcribe 30B-A4B",
        kind: ModelKind::Asr,
        arch: "nemotron_h_moe_transcribe",
        params: "30B MoE (4B active) + PEE",
        kv_bytes_per_tok: 3_072.0,
        state_bytes_per_slot: 50_331_648.0,
        fixed_gib: 1.60,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "40-language ASR + speech translation, 1-hour audio; zero-cuBLAS CUDA, Apple Silicon Metal (32+ GiB UMA), and Intel Arc XMX / AMD RDNA 3/3.5 Vulkan (F16 PEE encoder + LLM GGUF)",
        quants: &[
            QuantEntry {
                name: "IQ4_NL",
                weights_gib: 18.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: TRANSCRIBE_30B_HW,
                notes: "fits single 24 GiB RTX 3090 (19.8 GiB total w/ F16 PEE), 32+ GiB Apple Silicon Macs, and Intel Arc XMX / AMD RDNA iGPUs/dGPUs with Vulkan",
            },
            QuantEntry {
                name: "NVFP4",
                weights_gib: 20.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native NVFP4 GGUF (24–32 GiB GPU)",
            },
        ],
    },
    ModelSpec {
        id: "nemotron-3-diarization",
        name: "Nemotron-3-Diarization",
        kind: ModelKind::Asr,
        arch: "nemotron3_diarization",
        params: "~0.1B speaker diariser (31L, d=512)",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        // Step scratch plus 2 KiB of resident embeddings per 80 ms of audio (about 0.09 GiB per hour).
        fixed_gib: 0.20,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "speaker diarisation only, does not transcribe: up to 8 speakers, offline whole recordings; Apple Silicon Metal, AMD RDNA / Intel Arc Vulkan and NVIDIA CUDA (Ampere, Blackwell & DGX Spark GB10 / N1X) (diarize, transcribe --diarizer, serve --diarizer)",
        quants: &[QuantEntry {
            name: "f16",
            weights_gib: 0.19,
            recommended: true,
            min_tp: 1,
            hardware_ids: DIAR_HW,
            notes: "diariser only, use with --diarizer; f16 matrix weights; Apple Silicon Metal, AMD RDNA 3.5 / Intel Arc Vulkan & NVIDIA CUDA (RTX 3090 / RTX 4090 / RTX PRO 6000 / RTX 5090 / RTX 5060 Ti / DGX Spark GB10)",
        }],
    },
    ModelSpec {
        id: "speechbrain-ecapa-voxceleb",
        name: "SpeechBrain ECAPA-TDNN (Voice ID)",
        kind: ModelKind::Asr,
        arch: "ecapa_tdnn_speaker",
        params: "80-bin fbank + ECAPA-TDNN (192-d speaker embedding)",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.08,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "speaker embeddings and stateless voiceprint identification only, does not transcribe: 80-bin fbank + ECAPA-TDNN (embed-voice, identify-voice, serve <spk_dir>, --speaker-model) on Apple Silicon Metal, Linux Vulkan (AMD RDNA / Intel Xe) and NVIDIA CUDA, pure CPU elsewhere",
        quants: &[QuantEntry {
            name: "f16",
            weights_gib: 0.085,
            recommended: true,
            min_tp: 1,
            hardware_ids: ALL_HW_PLUS_CPU,
            notes: "speaker embedder only, use with embed-voice / identify-voice / serve <spk_dir> or --speaker-model; Metal on Apple Silicon, Vulkan (AMD RDNA / Intel Xe) on Linux, CUDA on NVIDIA, pure CPU everywhere else; verified on Intel Arc B390 Vulkan (cosine 1.0, 576× RT at 30 s with the 64-row GEMM tile)",
        }],
    },
    ModelSpec {
        id: "tinyasr",
        name: "TinyASR (TelegramMessenger)",
        kind: ModelKind::Asr,
        arch: "tinyasr",
        params: "38 INT4 Zipformer/Zapformer packs (75 languages)",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.14,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "75-language INT4 Zipformer2/Zapformer CPU ASR (~30–38 MiB/pack), exact word timestamps (--diarizer), tinylid auto-LID & --lang a,b,c shortlist, tinypar paragraph/line-break formatting (≥ 300 chars), dynamic LRU pack loading (LUNATIC_TINYASR_MAX_PACKS)",
        quants: &[QuantEntry {
            name: "int4",
            weights_gib: 0.035,
            recommended: true,
            min_tp: 1,
            hardware_ids: ALL_HW_PLUS_CPU,
            notes: "native CPU engine (Apple Silicon NEON/i8mm, x86 AVX-512/AVX2 + scalar fallback); pass a .tzf/.tzf.gz file or pack directory with silero_vad.onnx[.gz] and optional tinylid.bin[.gz]",
        }],
    },
    ModelSpec {
        id: "qwen3-tts-12hz-0.6b-base",
        name: "Qwen3-TTS-12Hz 0.6B Base",
        kind: ModelKind::Tts,
        arch: "qwen3_tts",
        params: "0.6B + 12Hz Vocoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.60,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "X-vector voice cloning, 24 kHz streaming PCM/WAV, .ttsc cache (Metal / Vulkan / CUDA)",
        quants: &[
            QuantEntry { name: "q8_0", weights_gib: 1.8, recommended: true, min_tp: 1, hardware_ids: TTS_HW, notes: "Q8_0 Talker/CP + F16 Vocoder (561 MiB .ttsc)" },
            QuantEntry { name: "f16", weights_gib: 2.4, recommended: false, min_tp: 1, hardware_ids: TTS_HW, notes: "F16 Talker/CP/Vocoder (1.0 GiB .ttsc)" },
        ],
    },
    ModelSpec {
        id: "qwen3-tts-12hz-0.6b-customvoice",
        name: "Qwen3-TTS-12Hz 0.6B CustomVoice",
        kind: ModelKind::Tts,
        arch: "qwen3_tts",
        params: "0.6B + 12Hz Vocoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.60,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "9 preset voices, 24 kHz streaming PCM/WAV, .ttsc cache (Metal / Vulkan / CUDA)",
        quants: &[
            QuantEntry { name: "q8_0", weights_gib: 1.8, recommended: true, min_tp: 1, hardware_ids: TTS_HW, notes: "Q8_0 Talker/CP + F16 Vocoder (561 MiB .ttsc)" },
            QuantEntry { name: "f16", weights_gib: 2.4, recommended: false, min_tp: 1, hardware_ids: TTS_HW, notes: "F16 Talker/CP/Vocoder (1.0 GiB .ttsc)" },
        ],
    },
    ModelSpec {
        id: "qwen3-tts-12hz-1.7b-base",
        name: "Qwen3-TTS-12Hz 1.7B Base",
        kind: ModelKind::Tts,
        arch: "qwen3_tts",
        params: "1.7B + 12Hz Vocoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.80,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "X-vector voice cloning, 24 kHz streaming PCM/WAV, .ttsc cache (Metal / Vulkan / CUDA)",
        quants: &[
            QuantEntry { name: "q8_0", weights_gib: 3.0, recommended: true, min_tp: 1, hardware_ids: TTS_HW, notes: "Q8_0 Talker/CP + F16 Vocoder (1.5 GiB .ttsc)" },
            QuantEntry { name: "f16", weights_gib: 4.5, recommended: false, min_tp: 1, hardware_ids: TTS_HW, notes: "F16 Talker/CP/Vocoder" },
        ],
    },
    ModelSpec {
        id: "qwen3-tts-12hz-1.7b-customvoice",
        name: "Qwen3-TTS-12Hz 1.7B CustomVoice",
        kind: ModelKind::Tts,
        arch: "qwen3_tts",
        params: "1.7B + 12Hz Vocoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.80,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "9 preset voices + style instruct, 24 kHz streaming PCM/WAV, .ttsc cache (Metal / Vulkan / CUDA)",
        quants: &[
            QuantEntry { name: "q8_0", weights_gib: 3.0, recommended: true, min_tp: 1, hardware_ids: TTS_HW, notes: "Q8_0 Talker/CP + F16 Vocoder (1.5 GiB .ttsc)" },
            QuantEntry { name: "f16", weights_gib: 4.5, recommended: false, min_tp: 1, hardware_ids: TTS_HW, notes: "F16 Talker/CP/Vocoder" },
        ],
    },
    ModelSpec {
        id: "caramel-2",
        name: "Caramel-2 1.1B",
        kind: ModelKind::Tts,
        arch: "caramel2",
        params: "1.1B flow-matching TTS + conv vocoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.25,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "2 voices, 6 tones, pause tags, best-of-N, 48 kHz streaming PCM/WAV, BF16 safetensors (Apple Silicon Metal, Linux Vulkan & NVIDIA CUDA)",
        quants: &[QuantEntry {
            name: "bf16",
            weights_gib: 2.30,
            recommended: true,
            min_tp: 1,
            hardware_ids: &["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-ampere", "nvidia-blackwell", "nvidia-dgx-spark", "nvidia-n1x"],
            notes: "BF16 safetensors (zero-copy mmap on Metal, one uploaded buffer + tensor subviews on Linux Vulkan, fused QKV/GateUp + CUDA Graphs on CUDA); no sidecar",
        }],
    },
];

pub fn find_hardware(id: &str) -> Option<&'static HardwareTarget> {
    HARDWARE_TARGETS.iter().find(|h| h.id == id)
}

/// Estimate per-GPU memory footprint in GiB for `(model, quant)` at `(ctx, slots, tp)` on a
/// CUDA (`cuda = true`) or Metal/Vulkan/CPU (`cuda = false`) target.
pub fn estimate_mem_gib(
    model: &ModelSpec,
    quant: &QuantEntry,
    ctx: u32,
    slots: u32,
    tp: u32,
    cuda: bool,
) -> f64 {
    const GIB: f64 = 1_073_741_824.0;
    let tp = tp.max(1) as f64;
    let weights_per_gpu = if tp <= 1.0 || !model.supports_tp {
        quant.weights_gib
    } else {
        let rep = quant.weights_gib * model.replicated_weight_frac;
        let sharded = quant.weights_gib * (1.0 - model.replicated_weight_frac);
        rep + sharded / tp
    };
    if model.arch == "muse-glimmer" {
        let kv = if !cuda && slots > 1 {
            let swa_ring = f64::from(ctx.min(2048 + 1024));
            let extra_ctx = f64::from(ctx.min(65_536));
            (39.0 * swa_ring * f64::from(slots)
                + 13.0 * (f64::from(ctx) + extra_ctx * f64::from(slots - 1)))
                * 1024.0
                / GIB
        } else {
            let kv_scale = if tp <= 1.0 { 1.0 } else { 0.5 }; // TP>=2 shards/replicates to 1 local KV head
            glimmer_kv_gib(ctx, slots) * kv_scale
        };
        return weights_per_gpu + kv + model.fixed_gib;
    }
    if model.arch == "nemochonk" {
        // Single MQA KV head + indexer caches are replicated per rank; GDP state and routed
        // experts are sharded. Fixed workspace/prefix-ring overhead stays per rank.
        let kv_gib = model.kv_bytes_per_tok * ctx as f64 * slots as f64 / GIB;
        let state_gib = model.state_bytes_per_slot * slots as f64 / GIB / tp;
        return weights_per_gpu + kv_gib + state_gib + model.fixed_gib;
    }
    if model.kind == ModelKind::Tts {
        return quant.weights_gib + model.fixed_gib;
    }
    if matches!(model.arch, "qwen35" | "qwen35moe") && cuda && tp <= 1.0 {
        // Two-arena CUDA `TP = 1` accounting (`serve --slots 2..64`): the c=1 arena always holds 1 KV
        // slot and the 5-bank FP32 GDN ring, and each batched slot adds 1 KV slot, an FP16 bank and an
        // equal-sized prefix snapshot copy. Metal/Vulkan keep the generic `slots` accounting (mirrors
        // `budget.rs`).
        let arena = if slots > 1 { slots.min(QWEN35_MAX_SLOTS as u32) } else { 0 };
        let arena = f64::from(arena);
        let kv_gib = model.kv_bytes_per_tok * ctx as f64 * (1.0 + arena) / GIB;
        let state_gib = (5.0 * model.state_bytes_per_slot + arena * model.state_bytes_per_slot / 2.0 * 2.0) / GIB;
        return weights_per_gpu + kv_gib + state_gib + model.fixed_gib;
    }
    let kv_gib = (model.kv_bytes_per_tok * ctx as f64 * slots as f64 / GIB) / tp.min(2.0);
    let state_gib = (model.state_bytes_per_slot * slots as f64 / GIB) / tp.min(2.0);
    weights_per_gpu + kv_gib + state_gib + model.fixed_gib
}

#[derive(Debug, Default, Clone)]
pub struct CatalogFilter {
    pub hardware: Option<String>,
    pub kind: Option<ModelKind>,
    pub model: Option<String>,
    pub all_quants: bool,
    pub json: bool,
}

fn quants_for_hw<'a>(model: &'a ModelSpec, hw_id: &str) -> Vec<&'a QuantEntry> {
    model
        .quants
        .iter()
        .filter(|q| q.hardware_ids.contains(&hw_id))
        .collect()
}

pub fn render_catalog(filter: &CatalogFilter) -> Result<String> {
    let hw_query = filter.hardware.as_deref().map(|s| s.to_ascii_lowercase());
    let model_query = filter.model.as_deref().map(|s| s.to_ascii_lowercase());

    let targets: Vec<&HardwareTarget> = HARDWARE_TARGETS
        .iter()
        .filter(|h| match &hw_query {
            Some(q) => h.id.contains(q.as_str()) || h.name.to_ascii_lowercase().contains(q.as_str()),
            None => true,
        })
        .collect();

    if targets.is_empty() {
        let valid: Vec<&str> = HARDWARE_TARGETS.iter().map(|h| h.id).collect();
        bail!(
            "no hardware target matching '{}'. Valid IDs: {}",
            filter.hardware.as_deref().unwrap_or(""),
            valid.join(", ")
        );
    }

    let filter_models = |kind: ModelKind, hw_id: &str| -> Vec<(&'static ModelSpec, Vec<&'static QuantEntry>)> {
        if let Some(k) = filter.kind {
            if k != kind {
                return Vec::new();
            }
        }
        MODELS
            .iter()
            .filter(|m| m.kind == kind)
            .filter(|m| match &model_query {
                Some(q) => m.id.contains(q.as_str()) || m.name.to_ascii_lowercase().contains(q.as_str()),
                None => true,
            })
            .filter_map(|m| {
                let qs = quants_for_hw(m, hw_id);
                if qs.is_empty() {
                    None
                } else {
                    Some((m, qs))
                }
            })
            .collect()
    };

    if filter.json {
        let hw_json: Vec<Value> = targets
            .iter()
            .map(|hw| {
                let llm_list = filter_models(ModelKind::Llm, hw.id);
                let asr_list = filter_models(ModelKind::Asr, hw.id);
                let tts_list = filter_models(ModelKind::Tts, hw.id);
                let serialize_models = |list: Vec<(&ModelSpec, Vec<&QuantEntry>)>| -> Vec<Value> {
                    list.into_iter()
                        .map(|(m, qs)| {
                            json!({
                                "id": m.id,
                                "name": m.name,
                                "type": m.kind.as_str(),
                                "arch": m.arch,
                                "params": m.params,
                                "vision": m.supports_vision_on(hw.id),
                                "supports_tp": m.supports_tp,
                                "features": m.features,
                                "supports_translate": m.supports_translate(),
                                "transcribes": m.transcribes(),
                                "quantizations": qs.into_iter().map(|q| json!({
                                    "name": q.name,
                                    "weights_gib": q.weights_gib,
                                    "recommended": q.recommended,
                                    "min_tp": q.min_tp,
                                    "notes": q.notes,
                                })).collect::<Vec<_>>(),
                            })
                        })
                        .collect()
                };
                json!({
                    "id": hw.id,
                    "name": hw.name,
                    "os": hw.os,
                    "backend": hw.backend.as_str(),
                    "memory_model": hw.memory_model.as_str(),
                    "tp_modes": hw.tp_modes,
                    "summary": hw.summary,
                    "all_formats_note": match filter.kind {
                        Some(ModelKind::Asr) => "ASR presets use .asrc packed weights, not .qsc",
                        Some(ModelKind::Tts) => "TTS presets use .ttsc packed weights, not .qsc",
                        _ => hw.all_formats_note,
                    },
                    "models": {
                        "llm": serialize_models(llm_list),
                        "asr": serialize_models(asr_list),
                        "tts": serialize_models(tts_list),
                    }
                })
            })
            .collect();
        return Ok(serde_json::to_string_pretty(&json!({ "hardware": hw_json }))? + "\n");
    }

    let mut out = String::new();
    out.push_str("lunatic-local — Supported Hardware, Models & Quantizations (Linux & macOS)\n");
    out.push_str("========================================================================\n");

    for (idx, hw) in targets.iter().enumerate() {
        let tp_str: Vec<String> = hw.tp_modes.iter().map(|t| t.to_string()).collect();
        out.push_str(&format!(
            "\n{}. {}  [id: {}]\n",
            idx + 1,
            hw.name,
            hw.id
        ));
        out.push_str(&format!(
            "   OS: {} · Backend: {} · Memory: {} · TP: {}\n",
            hw.os,
            hw.backend.label(),
            hw.memory_model.label(),
            tp_str.join("|")
        ));
        out.push_str(&format!("   {}\n", hw.summary));
        if filter.all_quants && !matches!(filter.kind, Some(ModelKind::Asr | ModelKind::Tts)) {
            out.push_str(&format!("   Formats: {}\n", hw.all_formats_note));
        }

        for kind in [ModelKind::Llm, ModelKind::Asr, ModelKind::Tts] {
            let list = filter_models(kind, hw.id);
            if list.is_empty() {
                continue;
            }
            out.push_str(&format!("\n   {} Models:\n", kind.label()));
            for (m, qs) in list {
                let q_str: Vec<String> = qs
                    .iter()
                    .map(|q| {
                        let star = if q.recommended { "*" } else { "" };
                        format!("{}{} (~{:.1} GiB)", q.name, star, q.weights_gib)
                    })
                    .collect();
                out.push_str(&format!(
                    "     {:<26} {:<19} {}\n",
                    m.name,
                    format!("[{}]", m.params),
                    q_str.join(", ")
                ));
                if m.supports_translate() {
                    out.push_str("       Also supports translation to English.\n");
                }
                if !m.transcribes() {
                    out.push_str("       Diarises only: labels speakers, does not transcribe; pair with an ASR model via --diarizer.\n");
                }
            }
        }
    }

    out.push_str("\nLegend: * = recommended quantization. Sizes are weights only; probe includes runtime overhead.\n");
    if !filter.all_quants && !matches!(filter.kind, Some(ModelKind::Asr | ModelKind::Tts)) {
        out.push_str("Tip: pass --all-quants to show full 23-format .qsc support, or --json for machine-readable output.\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4exp_batches_slots_on_cuda_tp1_tp2_tp4() {
        let m = MODELS.iter().find(|m| m.arch == "qwen4exp").unwrap();
        assert!(m.batches_slots_on("nvidia-dgx-spark", 1));
        assert!(m.batches_slots_on("nvidia-ampere", 1));
        assert!(m.batches_slots_on("nvidia-ampere", 2));
        assert!(m.batches_slots_on("nvidia-ampere", 4));
        assert!(!m.batches_slots_on("nvidia-ampere", 3), "TP=3 is unsupported");
        assert!(!m.batches_slots_on("apple-silicon", 1), "catalog slot gating is the CUDA batched arena");
    }

    #[test]
    fn caramel2_catalog_row_lists_apple_silicon_and_cuda() {
        let spec = MODELS.iter().find(|m| m.id == "caramel-2").expect("caramel-2 row");
        assert_eq!(spec.arch, "caramel2");
        assert_eq!(spec.quants.len(), 1);
        assert_eq!(spec.quants[0].name, "bf16");
        assert_eq!(
            spec.quants[0].hardware_ids,
            &["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-ampere", "nvidia-blackwell", "nvidia-dgx-spark", "nvidia-n1x"]
        );
        for hw in ["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-ampere", "nvidia-blackwell", "nvidia-dgx-spark"] {
            let text = render_catalog(&CatalogFilter { hardware: Some(hw.into()), kind: Some(ModelKind::Tts), model: None, all_quants: false, json: false }).unwrap();
            assert!(text.contains("Caramel-2"), "{hw}: {text}");
        }
        for hw in ["x86-cpu"] {
            let json = render_catalog(&CatalogFilter { hardware: Some(hw.into()), kind: Some(ModelKind::Tts), model: None, all_quants: false, json: true }).unwrap();
            assert!(!json.contains("caramel-2"), "{hw}: {json}");
        }
    }

    #[test]
    fn catalog_covers_all_hardware_and_both_model_kinds() {
        let text = render_catalog(&CatalogFilter::default()).unwrap();
        assert!(text.contains("Apple Silicon"));
        assert!(text.contains("NVIDIA Blackwell"));
        assert!(text.contains("NVIDIA DGX Spark"));
        assert!(text.contains("NVIDIA Ampere"));
        assert!(text.contains("AMD RDNA 3.5 APU"));
        assert!(text.contains("Intel Arc Xe2 / Xe3"));
        assert!(text.contains("LLM Models:"));
        assert!(text.contains("ASR Models:"));
        assert!(text.contains("Qwen4-35B-A3B"));
        assert!(text.contains("NemoChonk-Nano-95B-A7B"));
        assert!(text.contains("Nemotron-3.5-Lightning-30B-A3B"));
        assert!(text.contains("Nemotron-3.5-Decision-8B"));
        assert!(text.contains("Cohere Transcribe 2.0"));
        assert!(text.contains("Whisper Large v3"));
    }

    #[test]
    fn x86_cpu_catalog_lists_cohere_and_whisper_formats() {
        assert_eq!(MemoryModel::SystemRam.as_str(), "system_ram");
        let filter = CatalogFilter {
            hardware: Some("x86-cpu".into()),
            kind: Some(ModelKind::Asr),
            json: true,
            ..Default::default()
        };
        let j = render_catalog(&filter).unwrap();
        let v: Value = serde_json::from_str(&j).unwrap();
        let hw = &v["hardware"][0];
        assert_eq!(hw["id"], "x86-cpu");
        assert_eq!(hw["memory_model"], "system_ram");
        let rows = hw["models"]["asr"].as_array().unwrap();
        assert_eq!(
            rows.len(),
            6,
            "Cohere Nano/Full, Whisper Large v3 / Turbo, Voice ID embedder and TinyASR should be advertised on x86-cpu"
        );
        assert_eq!(rows[0]["id"], "cohere-transcribe-2.0-nano");
        assert_eq!(rows[1]["id"], "cohere-transcribe-2.0");
        assert_eq!(rows[2]["id"], "whisper-large-v3-turbo");
        assert_eq!(rows[3]["id"], "whisper-large-v3");
        assert_eq!(rows[4]["id"], "speechbrain-ecapa-voxceleb");
        assert_eq!(rows[5]["id"], "tinyasr");
        for row in rows.iter().filter(|r| !matches!(r["id"].as_str(), Some("speechbrain-ecapa-voxceleb" | "tinyasr"))) {
            let qs = row["quantizations"].as_array().unwrap();
            assert_eq!(qs.len(), 7);
            let names: Vec<&str> = qs.iter().map(|q| q["name"].as_str().unwrap()).collect();
            for want in ["q4_0", "q4_1", "q5_0", "q8_0", "f16", "bf16", "hybrid"] {
                assert!(names.contains(&want), "missing {want}: {names:?}");
            }
            assert_eq!(row["supports_translate"], row["id"] == "whisper-large-v3");
        }
        let text = render_catalog(&CatalogFilter {
            hardware: Some("x86-cpu".into()),
            kind: Some(ModelKind::Asr),
            ..Default::default()
        })
        .unwrap();
        assert!(text.contains("x86_64 CPU"));
        assert!(text.contains("Cohere Transcribe 2.0 Nano"));
        assert!(text.contains("Cohere Transcribe 2.0 Full"));
        assert!(text.contains("Whisper Large v3 Turbo"));
        assert!(text.contains("Whisper Large v3"));
        assert!(!text.contains("Nemotron"));
    }

    #[test]
    fn catalog_excludes_unloadable_vulkan_shapes_and_lists_glimmer_k_quants_on_amd() {
        let flash = MODELS.iter().find(|m| m.id == "qwen38-flash-next").unwrap();
        for q in flash.quants {
            assert!(!q.hardware_ids.contains(&"amd-rdna-apu"), "qwen38-flash-next/{} must not list AMD Vulkan", q.name);
        }
        let gl = MODELS.iter().find(|m| m.id == "muse-glimmer-1.5-30b").unwrap();
        for q in gl.quants {
            let is_k = matches!(q.name, "Q2_K" | "Q3_K_M" | "Q4_K" | "Q4_K_M" | "Q5_K_M" | "Q6_K");
            let is_vk_int8 = matches!(q.name, "Q8_0" | "IQ4_XS");
            assert_eq!(q.hardware_ids.contains(&"amd-rdna-apu"), is_k || is_vk_int8, "muse-glimmer-1.5-30b/{} AMD listing", q.name);
            assert_eq!(q.hardware_ids.contains(&"intel-arc"), is_k || is_vk_int8, "muse-glimmer-1.5-30b/{} Intel listing", q.name);
        }
        let amd = render_catalog(&CatalogFilter {
            hardware: Some("amd-rdna-apu".into()),
            kind: Some(ModelKind::Llm),
            ..Default::default()
        })
        .unwrap();
        assert!(!amd.contains("Qwen3.8-Flash-Next"), "{amd}");
        assert!(amd.contains("Muse Glimmer 1.5 30B"), "{amd}");
    }

    #[test]
    fn catalog_lists_dory2_on_apple_silicon_rdna_and_cuda() {
        let m = MODELS.iter().find(|m| m.id == "dory2-4b").expect("Dory 2.0 4B in the catalog");
        assert_eq!(m.arch, "dory2");
        assert_eq!(m.kind, ModelKind::Llm);
        assert!(m.quants[0].notes.contains("Tested on Apple M4 Max, macOS 26"));
        assert!(m.quants[0].notes.contains("AMD Radeon 890M (RDNA 3.5 Vulkan"));
        assert!(m.quants[0].notes.contains("RTX 3090 (sm_86), 288/288 llama.cpp parity on both."));
        assert!(m.quants[0].notes.contains("Intel Arc B390 (Xe3 XMX Vulkan, 576/576 llama.cpp parity"), "notes: {}", m.quants[0].notes);
        assert_eq!(m.quants.len(), 2);
        assert_eq!(m.quants[0].name, "BF16");
        assert!(!m.quants[0].recommended);
        assert_eq!(m.quants[0].hardware_ids, ["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-dgx-spark", "nvidia-ampere"]);
        let nvfp4 = m.quants.iter().find(|q| q.name == "NVFP4 (mixed)").expect("NVFP4 (mixed) quant");
        assert_eq!(nvfp4.weights_gib, 3.29);
        assert_eq!(nvfp4.hardware_ids, ["nvidia-dgx-spark", "nvidia-ampere"]);
        assert!(nvfp4.notes.contains("NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4"));
        assert_eq!(m.quants.iter().filter(|q| q.recommended).map(|q| q.name).collect::<Vec<_>>(), ["NVFP4 (mixed)"]);
        for needle in ["sm_121a", "QscLinear", "num_loops", "per_loop", "no BurstEdit", "no last_loop", "single slot"] {
            assert!(m.features.contains(needle), "features missing {needle:?}: {}", m.features);
        }
        for hw in ["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc"] {
            let text = render_catalog(&CatalogFilter { hardware: Some(hw.into()), kind: Some(ModelKind::Llm), ..Default::default() }).unwrap();
            assert!(text.contains("Dory-2.0-4B"), "{hw}: {text}");
            assert!(!text.contains("NVFP4 (mixed)"), "{hw}: {text}");
        }
        for hw in ["nvidia-dgx-spark", "nvidia-ampere"] {
            let cuda = render_catalog(&CatalogFilter { hardware: Some(hw.into()), kind: Some(ModelKind::Llm), ..Default::default() }).unwrap();
            assert!(cuda.contains("Dory-2.0-4B"), "{hw}: {cuda}");
            assert!(cuda.contains("NVFP4 (mixed)*"), "{hw}: {cuda}");
        }
    }

    /// Dory 2.0 4B's real dimensions (from the GGUF header; layer pattern as in the file).
    fn dory2_real_config() -> model::dory2::Dory2Config {
        use model::dory2::Dory2LayerKind::{Attn, Gdp, Mlp};
        let pattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";
        let layers: Vec<_> = pattern.chars().map(|c| match c { 'M' => Gdp, '*' => Attn, _ => Mlp }).collect();
        assert_eq!(layers.len(), 52);
        model::dory2::Dory2Config {
            n_embd: 3072, n_vocab: 131072, n_ctx_train: 262144, n_ff: 12288, n_head: 24, n_head_kv: 8,
            head_dim: 128, rms_eps: 1e-5, layers, n_input: 14, n_recurrent: 24, n_output: 14, max_loops: 4,
            cond_dim: 256, cond_max_loops: 4, adapter_rank: 256, input_mixing: true, gdp_householder: 3,
            gdp_key_heads: 8, gdp_key_dim: 64, gdp_val_heads: 96, gdp_val_dim: 32, gdp_conv_kernel: 4,
            eos_ids: vec![2, 11],
        }
    }

    #[cfg(all(target_os = "macos", feature = "vulkan"))]
    #[test]
    fn neutrino_catalog_estimate_matches_the_engine_memory_figure() {
        let m = MODELS.iter().find(|m| m.id == "neutrino-2").expect("Neutrino-2 in the catalog");
        for ctx in [2048usize, 32768, 131_072] {
            let want = model::neutrino::metal::working_set(ctx, false, true).unwrap() as f64
                / 1_073_741_824.0;
            let got = estimate_mem_gib(m, &m.quants[0], ctx as u32, 1, 1, false);
            assert!((got - want).abs() < 0.02, "ctx {ctx}: catalog {got} engine {want}");
        }
    }

    #[test]
    fn dory2_catalog_estimate_matches_the_engine_memory_figure() {
        let cfg = dory2_real_config();
        let m = MODELS.iter().find(|m| m.id == "dory2-4b").unwrap();
        for ctx in [2048u32, 8192, 262_144] {
            let want = model::dory2::dory2_memory_bytes(&cfg, ctx as usize, 4) as f64 / 1_073_741_824.0;
            let got = estimate_mem_gib(m, &m.quants[0], ctx, 1, 1, true);
            assert!((got - want).abs() / want < 0.005, "ctx {ctx}: catalog {got:.3} GiB vs engine {want:.3} GiB");
        }
    }

    #[test]
    fn catalog_json_is_valid_and_filters_work() {
        let j = render_catalog(&CatalogFilter {
            hardware: Some("apple-silicon".into()),
            kind: Some(ModelKind::Asr),
            model: None,
            all_quants: false,
            json: true,
        })
        .unwrap();
        let v: Value = serde_json::from_str(&j).unwrap();
        let hw = v["hardware"].as_array().unwrap();
        assert_eq!(hw.len(), 1);
        assert_eq!(hw[0]["id"], "apple-silicon");
        assert!(hw[0]["models"]["llm"].as_array().unwrap().is_empty());
        assert_eq!(hw[0]["models"]["asr"].as_array().unwrap().len(), 9);
    }

    #[test]
    fn speech_catalog_matches_backends_and_defaults() {
        for hw in HARDWARE_TARGETS {
            let filter = CatalogFilter { hardware: Some(hw.id.into()), kind: Some(ModelKind::Asr), json: true, ..Default::default() };
            let rendered: Value = serde_json::from_str(&render_catalog(&filter).unwrap()).unwrap();
            assert!(rendered["hardware"][0]["all_formats_note"].as_str().unwrap().contains(".asrc"));
            let rows = rendered["hardware"][0]["models"]["asr"].as_array().unwrap();
            if hw.id == "x86-cpu" {
                assert_eq!(rows.len(), 6, "x86-cpu");
                assert_eq!(rows[0]["id"], "cohere-transcribe-2.0-nano");
                assert_eq!(rows[1]["id"], "cohere-transcribe-2.0");
                assert_eq!(rows[2]["id"], "whisper-large-v3-turbo");
                assert_eq!(rows[3]["id"], "whisper-large-v3");
                assert_eq!(rows[4]["id"], "speechbrain-ecapa-voxceleb");
                assert_eq!(rows[5]["id"], "tinyasr");
                for row in rows {
                    if row["id"] == "speechbrain-ecapa-voxceleb" {
                        assert_eq!(row["quantizations"].as_array().unwrap().len(), 1);
                        assert_eq!(row["transcribes"], false);
                        continue;
                    }
                    if row["id"] == "tinyasr" {
                        assert_eq!(row["quantizations"].as_array().unwrap().len(), 1);
                        assert_eq!(row["transcribes"], true);
                        continue;
                    }
                    assert_eq!(row["quantizations"].as_array().unwrap().len(), 7);
                    assert_eq!(
                        row["supports_translate"],
                        row["id"] == "whisper-large-v3" || row["id"] == "nemotron-3.5-transcribe-30b-a4b"
                    );
                }
                continue;
            }
            let has_30b = TRANSCRIBE_30B_HW.contains(&hw.id);
            let expected = if has_30b { 6 } else { 5 }
                + usize::from(DIAR_HW.contains(&hw.id))
                + 2;
            assert_eq!(rows.len(), expected, "{}", hw.id);
            for row in rows {
                let id = row["id"].as_str().unwrap();
                if matches!(id, "nemotron-3-diarization" | "speechbrain-ecapa-voxceleb" | "tinyasr") {
                    continue;
                }
                let is_30b = id == "nemotron-3.5-transcribe-30b-a4b";
                let want_quants = if !is_30b {
                    4
                } else if CUDA_HW.contains(&hw.id) {
                    2
                } else {
                    1
                };
                assert_eq!(row["quantizations"].as_array().unwrap().len(), want_quants, "{} {id}", hw.id);
                assert_eq!(row["supports_translate"], id == "whisper-large-v3" || is_30b);
                let recommended: Vec<_> = row["quantizations"].as_array().unwrap().iter()
                    .filter(|q| q["recommended"] == true).map(|q| q["name"].as_str().unwrap()).collect();
                assert_eq!(recommended, [if is_30b { "IQ4_NL" } else { "q4_1" }]);
            }
        }
    }

    #[test]
    fn diariser_is_listed_on_apple_amd_intel_and_cuda() {
        for hw in HARDWARE_TARGETS {
            let filter = CatalogFilter { hardware: Some(hw.id.into()), kind: Some(ModelKind::Asr), json: true, ..Default::default() };
            let v: Value = serde_json::from_str(&render_catalog(&filter).unwrap()).unwrap();
            let rows = v["hardware"][0]["models"]["asr"].as_array().unwrap();
            let row = rows.iter().find(|r| r["id"] == "nemotron-3-diarization");
            if DIAR_HW.contains(&hw.id) {
                let row = row.unwrap_or_else(|| panic!("{} must list the diariser", hw.id));
                assert_eq!(row["transcribes"], false);
                assert_eq!(row["supports_translate"], false);
                let qs = row["quantizations"].as_array().unwrap();
                assert_eq!(qs.len(), 1);
                assert_eq!(qs[0]["name"], "f16");
            } else {
                assert!(row.is_none(), "{} must not list the diariser", hw.id);
            }
            for r in rows.iter().filter(|r| {
                !matches!(r["id"].as_str(), Some("nemotron-3-diarization" | "speechbrain-ecapa-voxceleb"))
            }) {
                assert_eq!(r["transcribes"], true, "{}", r["id"]);
            }
        }
    }

    #[test]
    fn speaker_embedder_is_listed_as_non_transcribing_cpu_row() {
        for hw in HARDWARE_TARGETS {
            let filter = CatalogFilter { hardware: Some(hw.id.into()), kind: Some(ModelKind::Asr), json: true, ..Default::default() };
            let v: Value = serde_json::from_str(&render_catalog(&filter).unwrap()).unwrap();
            let rows = v["hardware"][0]["models"]["asr"].as_array().unwrap();
            let row = rows
                .iter()
                .find(|r| r["id"] == "speechbrain-ecapa-voxceleb")
                .unwrap_or_else(|| panic!("{} must list the speaker embedder", hw.id));
            assert_eq!(row["transcribes"], false);
            assert_eq!(row["supports_translate"], false);
            assert_eq!(row["arch"], "ecapa_tdnn_speaker");
            let qs = row["quantizations"].as_array().unwrap();
            assert_eq!(qs.len(), 1);
            assert_eq!(qs[0]["name"], "f16");
            assert!((qs[0]["weights_gib"].as_f64().unwrap() - 0.085).abs() < 1e-9);
            assert_eq!(qs[0]["recommended"], true);
        }
    }

    #[test]
    fn estimate_mem_scales_with_tp_and_ctx() {
        let qwen4 = MODELS.iter().find(|m| m.id == "qwen4-35b-a3b").unwrap();
        let iq4 = qwen4.quants.iter().find(|q| q.name == "IQ4_XS").unwrap();
        let tp1_8k = estimate_mem_gib(qwen4, iq4, 8192, 1, 1, false);
        let tp2_8k = estimate_mem_gib(qwen4, iq4, 8192, 1, 2, false);
        let tp1_32k = estimate_mem_gib(qwen4, iq4, 32768, 1, 1, false);
        assert!(tp2_8k < tp1_8k, "TP=2 ({tp2_8k}) should use less per-GPU memory than TP=1 ({tp1_8k})");
        assert!(tp1_32k > tp1_8k, "32k ctx ({tp1_32k}) should use more memory than 8k ({tp1_8k})");
    }

    #[test]
    fn qwen35_nvfp4_lists_amd_vulkan() {
        for id in ["qwen35-4b", "qwen35-9b", "qwen35-27b", "qwen36-35b-a3b"] {
            let m = MODELS.iter().find(|m| m.id == id).unwrap();
            let q = m.quants.iter().find(|q| q.name == "NVFP4").unwrap();
            for hw in ["amd-rdna-apu", "amd-rdna-dgpu"] {
                assert!(q.hardware_ids.contains(&hw), "{id}/NVFP4 must list {hw}");
            }
        }
        let m36 = MODELS.iter().find(|m| m.id == "qwen36-35b-a3b").unwrap();
        let q36 = m36.quants.iter().find(|q| q.name == "NVFP4").unwrap();
        assert!(q36.hardware_ids.contains(&"intel-arc"), "qwen36-35b-a3b/NVFP4 must list intel-arc (MoE NVFP4 verified on Arc B390)");
        let m122 = MODELS.iter().find(|m| m.id == "qwen35-122b-a10b").unwrap();
        let q122 = m122.quants.iter().find(|q| q.name == "NVFP4").unwrap();
        assert!(!q122.hardware_ids.contains(&"amd-rdna-apu"), "qwen35-122b-a10b/NVFP4 is not verified on AMD");
    }

    #[test]
    fn qwen35_estimate_counts_the_c1_arena_and_batched_slots_on_cuda_tp1() {
        const GIB: f64 = 1_073_741_824.0;
        for m in MODELS.iter().filter(|m| matches!(m.arch, "qwen35" | "qwen35moe")) {
            let q = m.quants.iter().find(|q| q.name == "IQ4_XS").unwrap_or(&m.quants[0]);
            let ctx = 32_768u32;
            let kv_slot = m.kv_bytes_per_tok * ctx as f64 / GIB;
            let state = m.state_bytes_per_slot / GIB;
            // `--slots 1`: c=1 arena only — 1 KV slot and the 5-bank FP32 GDN ring.
            let one = estimate_mem_gib(m, q, ctx, 1, 1, true);
            let want1 = q.weights_gib + kv_slot + 5.0 * state + m.fixed_gib;
            assert!((one - want1).abs() < 1e-9, "{}: {one} vs {want1}", m.id);
            // `--slots 8`: c=1 arena + 8 batched slots — 9 KV slots, 5 FP32 c=1 banks + 8 batched
            // (FP16 bank + prefix snapshot).
            let eight = estimate_mem_gib(m, q, ctx, 8, 1, true);
            let want8 = q.weights_gib + 9.0 * kv_slot + (5.0 * state + 8.0 * state) + m.fixed_gib;
            assert!((eight - want8).abs() < 1e-9, "{}: {eight} vs {want8}", m.id);
            assert!(
                (eight - one - (8.0 * kv_slot + 8.0 * state)).abs() < 1e-9,
                "{}: delta {} vs {}",
                m.id,
                eight - one,
                8.0 * kv_slot + 8.0 * state
            );
            // Clamped at the engine cap (`MAX_BATCH_ROWS = 64`).
            let sixtyfour = estimate_mem_gib(m, q, ctx, 64, 1, true);
            assert!((estimate_mem_gib(m, q, ctx, 65, 1, true) - sixtyfour).abs() < 1e-9, "{}", m.id);
            // `TP > 1` has no batched arena: generic `slots / tp.min(2)` accounting.
            let w2 = if m.supports_tp {
                q.weights_gib * m.replicated_weight_frac
                    + q.weights_gib * (1.0 - m.replicated_weight_frac) / 2.0
            } else {
                q.weights_gib
            };
            let want_tp2 = w2 + (8.0 * kv_slot + 8.0 * state) / 2.0 + m.fixed_gib;
            let tp2 = estimate_mem_gib(m, q, ctx, 8, 2, true);
            assert!((tp2 - want_tp2).abs() < 1e-9, "{} TP=2: {tp2} vs {want_tp2}", m.id);
            // Non-CUDA targets (Metal/Vulkan) keep the generic per-slot accounting (no `Q35_STATE_SLOTS` ring).
            for (slots, want_mp) in [
                (1u32, q.weights_gib + kv_slot + state + m.fixed_gib),
                (8u32, q.weights_gib + 8.0 * kv_slot + 8.0 * state + m.fixed_gib),
            ] {
                let mp = estimate_mem_gib(m, q, ctx, slots, 1, false);
                assert!((mp - want_mp).abs() < 1e-9, "{} non-CUDA slots={slots}: {mp} vs {want_mp}", m.id);
            }
        }
    }

    #[test]
    fn tts_catalog_matches_apple_silicon_and_cuda_scope_and_notes() {
        assert_eq!(ModelKind::parse("tts").unwrap(), ModelKind::Tts);
        assert_eq!(ModelKind::parse("speak").unwrap(), ModelKind::Tts);
        assert_eq!(ModelKind::parse("voice").unwrap(), ModelKind::Tts);
        // Existing ASR aliases preserved.
        assert_eq!(ModelKind::parse("speech").unwrap(), ModelKind::Asr);
        assert_eq!(ModelKind::parse("audio").unwrap(), ModelKind::Asr);

        for hw_id in ["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-ampere", "nvidia-blackwell", "nvidia-dgx-spark", "nvidia-n1x"] {
            let json: Value = serde_json::from_str(&render_catalog(&CatalogFilter {
                hardware: Some(hw_id.into()),
                kind: Some(ModelKind::Tts),
                json: true,
                ..Default::default()
            }).unwrap()).unwrap();
            assert!(json["hardware"][0]["all_formats_note"].as_str().unwrap().contains(".ttsc"));
            let rows = json["hardware"][0]["models"]["tts"].as_array().unwrap();
            let caramel = usize::from(matches!(
                hw_id,
                "apple-silicon" | "amd-rdna-apu" | "amd-rdna-dgpu" | "intel-arc" | "nvidia-ampere" | "nvidia-blackwell" | "nvidia-dgx-spark" | "nvidia-n1x"
            ));
            assert_eq!(rows.len(), 4 + caramel, "{hw_id}");
            let total_quants: usize = rows.iter().map(|r| r["quantizations"].as_array().unwrap().len()).sum();
            assert_eq!(total_quants, 8 + caramel, "{hw_id}");
        }

        for hw in HARDWARE_TARGETS.iter().filter(|h| !TTS_HW.contains(&h.id)) {
            let other: Value = serde_json::from_str(&render_catalog(&CatalogFilter {
                hardware: Some(hw.id.into()),
                kind: Some(ModelKind::Tts),
                json: true,
                ..Default::default()
            }).unwrap()).unwrap();
            assert!(other["hardware"][0]["models"]["tts"].as_array().unwrap().is_empty(), "{}", hw.id);
        }
    }

    #[test]
    fn catalog_includes_tinyasr_on_apple_silicon() {
        let json: Value = serde_json::from_str(&render_catalog(&CatalogFilter {
            hardware: Some("apple-silicon".into()),
            kind: Some(ModelKind::Asr),
            json: true,
            ..Default::default()
        }).unwrap()).unwrap();
        let rows = json["hardware"][0]["models"]["asr"].as_array().unwrap();
        let row = rows.iter().find(|r| r["id"] == "tinyasr").expect("tinyasr row present");
        assert_eq!(row["arch"], "tinyasr");
        assert_eq!(row["transcribes"], true);
    }

    #[test]
    fn dgx_spark_catalog_advertises_tp1_and_tp2() {
        let spark = find_hardware("nvidia-dgx-spark").expect("nvidia-dgx-spark target present");
        assert_eq!(spark.tp_modes, &[1, 2]);
        assert!(
            spark.summary.contains("RoCEv2") || spark.summary.contains("--peer"),
            "nvidia-dgx-spark summary should mention 2-node RDMA --peer: {}",
            spark.summary
        );

        for arch in [
            "qwen35",
            "qwen35moe",
            "qwen4exp",
            "nemochonk",
            "glm5_next",
            "muse-glimmer",
            "nemotron_h_moe",
            "flint",
            "inkling2_loop",
            "neutrino2",
        ] {
            let any_tp2 = MODELS.iter().any(|m| {
                m.arch == arch
                    && m.supports_tp
                    && m.quants.iter().any(|q| q.hardware_ids.contains(&"nvidia-dgx-spark"))
            });
            assert!(any_tp2, "arch {arch} must have a TP=2-capable model on nvidia-dgx-spark");
        }

        for arch in ["dory2", "hunyuan-dense", "mistral3", "pplx-decider-v4"] {
            let any_tp = MODELS.iter().any(|m| m.arch == arch && m.supports_tp);
            assert!(!any_tp, "arch {arch} must stay TP=1 only");
        }
    }

    #[test]
    fn catalog_lists_pplx_decider_v13_and_flash_on_metal_vulkan_and_dgx_spark() {
        for id in ["pplx-decider-v1.3", "pplx-decider-flash-v1.3"] {
            let m = MODELS.iter().find(|m| m.id == id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(m.arch, "pplx-decider-v4");
            assert_eq!(m.kv_bytes_per_tok, 0.0);
            assert!(m.supports_vision);
            for hw in ["apple-silicon", "amd-rdna-apu", "amd-rdna-dgpu", "intel-arc", "nvidia-dgx-spark"] {
                assert!(
                    m.quants.iter().any(|q| q.hardware_ids.contains(&hw)),
                    "{id} missing quant for {hw}"
                );
            }
        }
    }
}
