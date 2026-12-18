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
}

impl ModelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ModelKind::Llm => "llm",
            ModelKind::Asr => "asr",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ModelKind::Llm => "LLM",
            ModelKind::Asr => "ASR",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "llm" | "llms" | "chat" => Ok(ModelKind::Llm),
            "asr" | "speech" | "audio" | "transcribe" => Ok(ModelKind::Asr),
            other => bail!("unknown model type '{other}' (expected 'llm' or 'asr')"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Metal,
    Cuda,
    Vulkan,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            BackendKind::Metal => "metal",
            BackendKind::Cuda => "cuda",
            BackendKind::Vulkan => "vulkan",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            BackendKind::Metal => "Metal 3/4",
            BackendKind::Cuda => "CUDA",
            BackendKind::Vulkan => "Vulkan 1.3",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryModel {
    Unified,
    Discrete,
}

impl MemoryModel {
    pub fn as_str(self) -> &'static str {
        match self {
            MemoryModel::Unified => "unified",
            MemoryModel::Discrete => "discrete",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            MemoryModel::Unified => "Unified Memory (UMA)",
            MemoryModel::Discrete => "Discrete VRAM",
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

const ALL_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-ampere",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

const CUDA_HW: &[&str] = &[
    "nvidia-blackwell",
    "nvidia-dgx-spark",
    "nvidia-ampere",
];

const BLACKWELL_HW: &[&str] = &[
    "nvidia-blackwell",
    "nvidia-dgx-spark",
];

const METAL_AND_VULKAN_HW: &[&str] = &[
    "apple-silicon",
    "amd-rdna-apu",
    "amd-rdna-dgpu",
    "intel-arc",
];

const UMA_AND_LARGE_HW: &[&str] = &[
    "apple-silicon",
    "nvidia-dgx-spark",
    "nvidia-ampere",
    "amd-rdna-apu",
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
        name: "NVIDIA Blackwell dGPU (RTX 5090 / RTX 5060 Ti · sm_120a)",
        os: "Linux x86_64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Discrete,
        tp_modes: &[1, 2],
        summary: "Native FP4/FP8 MMA, CUDA Graphs, zero-NCCL PCIe TP=1|2, multi-slot batching",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-dgx-spark",
        name: "NVIDIA DGX Spark (GB10 · sm_121a)",
        os: "Linux ARM64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "128 GiB unified LPDDR5x, native FP4/FP8 MMA, cgroup-safe UMA budgeting",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "nvidia-ampere",
        name: "NVIDIA Ampere (RTX 3090 / RTX A6000 · sm_86)",
        os: "Linux x86_64",
        backend: BackendKind::Cuda,
        memory_model: MemoryModel::Discrete,
        tp_modes: &[1, 2, 8],
        summary: "W8A16 + bit-exact NVFP4->BF16 HMMA + IMMA.16832, PCIe/NVLink TP=1|2|8",
        all_formats_note: ALL_23_QSC,
    },
    HardwareTarget {
        id: "amd-rdna-apu",
        name: "AMD RDNA 3.5 APU (Radeon 890M / Strix Halo)",
        os: "Linux x86_64",
        backend: BackendKind::Vulkan,
        memory_model: MemoryModel::Unified,
        tp_modes: &[1],
        summary: "Vulkan RADV, Wave32 INT8/FP16 WMMA + ACE async compute, UMA/TTM memory",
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
        summary: "Vulkan ANV, 8x16x16 XMX CoopMat, explicit SIMD32, Q6KP screened LM head, XMX ViT",
        all_formats_note: ALL_23_QSC,
    },
];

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
        features: "vision, DFlash2, mmap PLE",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 19.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native FP4 MMA on Blackwell; HMMA on Ampere",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 18.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "external PLE paged via mmap (0 GiB VRAM on macOS)",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 20.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced speed & quality",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 28.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "Q6KP screened LM head on Intel Arc",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 36.8,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit",
            },
            QuantEntry {
                name: "UD-IQ3_XXS",
                weights_gib: 14.5,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "fits 16 GiB / 24 GiB systems",
            },
        ],
    },
    ModelSpec {
        id: "qwen38-flash-next",
        name: "Qwen3.8-Flash-Next",
        kind: ModelKind::Llm,
        arch: "qwen35moe",
        params: "Large MoE",
        kv_bytes_per_tok: 65_536.0,
        state_bytes_per_slot: 134_217_728.0,
        fixed_gib: 1.20,
        replicated_weight_frac: 0.06,
        supports_vision: false,
        supports_tp: true,
        features: "TP=8 on 24 GiB Ampere, high-RAM UMA",
        quants: &[
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 105.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "8x RTX 3090 (TP=8) or 128+ GiB UMA",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 96.0,
                recommended: true,
                min_tp: 1,
                hardware_ids: UMA_AND_LARGE_HW,
                notes: "compact 4-bit for 128 GiB UMA / multi-GPU",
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
        features: "vision, PLD/SuffixDrafter",
        quants: &[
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
                weights_gib: 20.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "default balanced quant",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 27.6,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "Q6KP screened LM head on Intel Arc",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 36.0,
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
        features: "vision, hybrid GDN + full attention",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 14.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native FP4 on Blackwell; HMMA on Ampere",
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
                weights_gib: 15.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced dense 4-bit",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 21.8,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 28.4,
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
        features: "vision, fast single-GPU / laptop UMA",
        quants: &[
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
        features: "vision, DFlash + Weaver tree",
        quants: &[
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
        kv_bytes_per_tok: 49_152.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.70,
        replicated_weight_frac: 0.10,
        supports_vision: true,
        supports_tp: true,
        features: "vision, DSpark speculative, HF safetensors on CUDA",
        quants: &[
            QuantEntry {
                name: "NVFP4",
                weights_gib: 7.8,
                recommended: true,
                min_tp: 1,
                hardware_ids: BLACKWELL_HW,
                notes: "native Blackwell FP4 + DSpark",
            },
            QuantEntry {
                name: "BF16 (HF)",
                weights_gib: 15.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: CUDA_HW,
                notes: "native HF safetensors directory on CUDA",
            },
            QuantEntry {
                name: "IQ4_XS",
                weights_gib: 7.4,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "compact 4-bit GGUF",
            },
            QuantEntry {
                name: "Q4_K_M",
                weights_gib: 8.2,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "balanced 4-bit GGUF",
            },
            QuantEntry {
                name: "Q6_K",
                weights_gib: 11.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high precision GGUF",
            },
            QuantEntry {
                name: "Q8_0",
                weights_gib: 14.4,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "near-lossless 8-bit GGUF",
            },
        ],
    },
    // ── ASR ─────────────────────────────────────────────────────────────────
    ModelSpec {
        id: "cohere-transcribe-2.0",
        name: "Cohere Transcribe 2.0",
        kind: ModelKind::Asr,
        arch: "cohere_asr",
        params: "2B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.45,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "verbatim/clean modes, multilingual",
        quants: &[
            QuantEntry {
                name: "hybrid",
                weights_gib: 1.5,
                recommended: true,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "default mixed encoder/decoder quant",
            },
            QuantEntry {
                name: "q4_1",
                weights_gib: 1.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "smallest footprint",
            },
            QuantEntry {
                name: "q8_0",
                weights_gib: 2.2,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "high accuracy 8-bit",
            },
            QuantEntry {
                name: "f16",
                weights_gib: 4.0,
                recommended: false,
                min_tp: 1,
                hardware_ids: ALL_HW,
                notes: "full FP16 weights",
            },
        ],
    },
    ModelSpec {
        id: "nemotron-3.5-asr",
        name: "Nemotron 3.5 ASR",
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
        id: "whisper-large-v3",
        name: "Whisper Large v3",
        kind: ModelKind::Asr,
        arch: "whisper",
        params: "1.55B encoder-decoder",
        kv_bytes_per_tok: 0.0,
        state_bytes_per_slot: 0.0,
        fixed_gib: 0.45,
        replicated_weight_frac: 1.0,
        supports_vision: false,
        supports_tp: false,
        features: "Metal & Vulkan ASR",
        quants: &[
            QuantEntry {
                name: "hybrid",
                weights_gib: 1.4,
                recommended: true,
                min_tp: 1,
                hardware_ids: METAL_AND_VULKAN_HW,
                notes: "default mixed quant",
            },
            QuantEntry {
                name: "q4_1",
                weights_gib: 1.1,
                recommended: false,
                min_tp: 1,
                hardware_ids: METAL_AND_VULKAN_HW,
                notes: "compact 4-bit",
            },
            QuantEntry {
                name: "q8_0",
                weights_gib: 1.9,
                recommended: false,
                min_tp: 1,
                hardware_ids: METAL_AND_VULKAN_HW,
                notes: "8-bit",
            },
            QuantEntry {
                name: "f16",
                weights_gib: 3.1,
                recommended: false,
                min_tp: 1,
                hardware_ids: METAL_AND_VULKAN_HW,
                notes: "full FP16 weights",
            },
        ],
    },
];

pub fn find_hardware(id: &str) -> Option<&'static HardwareTarget> {
    HARDWARE_TARGETS.iter().find(|h| h.id == id)
}

/// Estimate per-GPU memory footprint in GiB for `(model, quant)` at `(ctx, slots, tp)`.
pub fn estimate_mem_gib(model: &ModelSpec, quant: &QuantEntry, ctx: u32, slots: u32, tp: u32) -> f64 {
    const GIB: f64 = 1_073_741_824.0;
    let tp = tp.max(1) as f64;
    let weights_per_gpu = if tp <= 1.0 || !model.supports_tp {
        quant.weights_gib
    } else {
        let rep = quant.weights_gib * model.replicated_weight_frac;
        let sharded = quant.weights_gib * (1.0 - model.replicated_weight_frac);
        rep + sharded / tp
    };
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
                let serialize_models = |list: Vec<(&ModelSpec, Vec<&QuantEntry>)>| -> Vec<Value> {
                    list.into_iter()
                        .map(|(m, qs)| {
                            json!({
                                "id": m.id,
                                "name": m.name,
                                "type": m.kind.as_str(),
                                "arch": m.arch,
                                "params": m.params,
                                "vision": m.supports_vision,
                                "supports_tp": m.supports_tp,
                                "features": m.features,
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
                    "all_formats_note": hw.all_formats_note,
                    "models": {
                        "llm": serialize_models(llm_list),
                        "asr": serialize_models(asr_list),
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
        if filter.all_quants {
            out.push_str(&format!("   Formats: {}\n", hw.all_formats_note));
        }

        for kind in [ModelKind::Llm, ModelKind::Asr] {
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
                        format!("{}{} (~{:.1}G)", q.name, star, q.weights_gib)
                    })
                    .collect();
                out.push_str(&format!(
                    "     {:<24} {:<19} {}\n",
                    m.name,
                    format!("[{}]", m.params),
                    q_str.join(", ")
                ));
            }
        }
    }

    out.push_str("\nLegend: * = recommended quantization for that hardware target.\n");
    if !filter.all_quants {
        out.push_str("Tip: pass --all-quants to show full 23-format .qsc support, or --json for machine-readable output.\n");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert!(text.contains("Cohere Transcribe 2.0"));
        assert!(text.contains("Whisper Large v3"));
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
        assert_eq!(hw[0]["models"]["asr"].as_array().unwrap().len(), 3);
    }

    #[test]
    fn estimate_mem_scales_with_tp_and_ctx() {
        let qwen4 = MODELS.iter().find(|m| m.id == "qwen4-35b-a3b").unwrap();
        let iq4 = qwen4.quants.iter().find(|q| q.name == "IQ4_XS").unwrap();
        let tp1_8k = estimate_mem_gib(qwen4, iq4, 8192, 1, 1);
        let tp2_8k = estimate_mem_gib(qwen4, iq4, 8192, 1, 2);
        let tp1_32k = estimate_mem_gib(qwen4, iq4, 32768, 1, 1);
        assert!(tp2_8k < tp1_8k, "TP=2 ({tp2_8k}) should use less per-GPU memory than TP=1 ({tp1_8k})");
        assert!(tp1_32k > tp1_8k, "32k ctx ({tp1_32k}) should use more memory than 8k ({tp1_8k})");
    }
}
