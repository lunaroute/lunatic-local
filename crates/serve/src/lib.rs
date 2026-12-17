//! The `lunatic-local` inference server: `/v1/chat/completions`, `/v1/messages`,
//! `/v1/decisions` (OpenAI Decisions), and `/v1/systemone` (TypeSafe Jev / OpenJev)
//! over hyper, auto-detecting model architecture and backend (`.gguf` -> Vulkan, HF dir -> CUDA).

use anyhow::{bail, Result};
use model::sample::SampleCfg;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizer::Tokenizer;

pub mod decisions;
pub mod http;
pub mod inkling_chat;
pub mod qwen4_chat;
pub mod responses;

#[cfg(feature = "cuda")]
pub enum CudaGraph {
    Engine(Box<cuda::CudaEngine>),
    Qwen4Hf(Box<cuda::Qwen4Cuda>),
    Qwen4HfTp2(Box<cuda::engine::Tp2Qwen4Hf>),
}

#[cfg(feature = "cuda")]
impl CudaGraph {
    pub fn reset(&mut self) -> Result<()> {
        match self {
            Self::Engine(r) => r.reset(),
            Self::Qwen4Hf(r) => r.reset(),
            Self::Qwen4HfTp2(r) => r.reset(),
        }
    }
    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        match self {
            Self::Engine(r) => r.reset_seq_slot(slot),
            Self::Qwen4Hf(r) => r.reset_seq_slot(slot),
            Self::Qwen4HfTp2(r) => r.reset_seq_slot(slot),
        }
    }
    pub fn has_draft(&self) -> bool {
        match self {
            Self::Engine(r) => r.has_mtp(),
            Self::Qwen4Hf(r) => r.has_draft(),
            Self::Qwen4HfTp2(r) => r.has_draft(),
        }
    }
    pub fn kv_fp8(&self) -> bool {
        match self {
            Self::Engine(r) => r.kv_fp8(),
            Self::Qwen4Hf(r) => r.kv_fp8(),
            Self::Qwen4HfTp2(r) => r.kv_fp8(),
        }
    }
    pub fn backend_summary(&self) -> String {
        match self {
            Self::Engine(r) => r.backend_summary(),
            Self::Qwen4Hf(r) => format!(
                "cuda qwen4-hf {}, kv={}",
                if r.has_draft() { "dflash2" } else { "plain" },
                if r.kv_fp8() { "fp8" } else { "bf16" }
            ),
            Self::Qwen4HfTp2(r) => format!(
                "cuda tp=2 ({:?}) qwen4-hf {}, kv={}",
                r.transport_mode(),
                if r.has_draft() { "dflash2" } else { "plain" },
                if r.kv_fp8() { "fp8" } else { "bf16" }
            ),
        }
    }
    pub fn is_inkling(&self) -> bool {
        match self {
            Self::Engine(r) => r.is_inkling(),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => false,
        }
    }
    pub fn is_qwen4(&self) -> bool {
        match self {
            Self::Engine(r) => r.is_qwen4(),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => true,
        }
    }
    pub fn is_flint(&self) -> bool {
        match self {
            Self::Engine(r) => r.is_flint(),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => false,
        }
    }
    pub fn num_slots(&self) -> usize {
        match self {
            Self::Engine(r) => r.num_slots(),
            Self::Qwen4Hf(r) => r.num_slots(),
            // `prefill_ragged_slots`/`step_batched_slots` bail on Qwen4HfTp2, so advertising
            // >1 slot would only route every batched wave into a failing Arm.
            Self::Qwen4HfTp2(_) => 1,
        }
    }
    pub fn slot_ctx_cap(&self) -> usize {
        match self {
            Self::Engine(r) => r.slot_ctx_cap(),
            Self::Qwen4Hf(r) => r.slot_ctx_cap(),
            Self::Qwen4HfTp2(r) => r.slot_ctx_cap(),
        }
    }
    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        match self {
            Self::Engine(r) => r.prime_prefix(prefix),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => Ok(0),
        }
    }
    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        if let Self::Engine(r) = self {
            r.set_prompt_hints(hints);
        }
    }
    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        match self {
            Self::Engine(r) => r.reusable_prefix_len(prompt),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => 0,
        }
    }
    pub fn last_prefix_hit(&self) -> usize {
        match self {
            Self::Engine(r) => r.last_prefix_hit(),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => 0,
        }
    }
    pub fn last_prefix_report(&self, prompt_tokens: usize) -> prefix_cache::PrefixReport {
        match self {
            Self::Engine(r) => r.last_prefix_report(),
            Self::Qwen4Hf(_) | Self::Qwen4HfTp2(_) => prefix_cache::PrefixReport::disabled(prompt_tokens),
        }
    }
    pub fn chat_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&cuda::CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<cuda::CudaSpecStats> {
        match self {
            Self::Engine(r) => r.chat_stream(ids, max_new, sample, sink).map(|(_, st)| st),
            Self::Qwen4Hf(r) => {
                r.reset()?;
                r.generate_stream(ids, max_new, sample, sink)
            }
            Self::Qwen4HfTp2(r) => {
                r.reset()?;
                r.generate_stream(ids, max_new, sample, sink)
            }
        }
    }
    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&cuda::CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<cuda::CudaSpecStats> {
        match self {
            Self::Engine(r) => r.generate_stream(ids, max_new, sample, sink).map(|(_, st)| st),
            Self::Qwen4Hf(r) => r.generate_stream(ids, max_new, sample, sink),
            Self::Qwen4HfTp2(r) => r.generate_stream(ids, max_new, sample, sink),
        }
    }
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        match self {
            Self::Engine(r) => r.eval_logits(ids),
            Self::Qwen4Hf(r) => r.eval_logits(ids).map(|v| (v, 0)),
            Self::Qwen4HfTp2(r) => r.eval_logits(ids).map(|v| (v, 0)),
        }
    }
    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        match self {
            Self::Engine(r) => r.prefill_ragged_slots(reqs),
            Self::Qwen4Hf(r) => r.prefill_ragged_slots(reqs),
            Self::Qwen4HfTp2(_) => bail!("multi-slot prefill_ragged_slots not supported on Qwen4HfTp2"),
        }
    }
    pub fn step_batched_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(cuda::CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        match self {
            Self::Engine(r) => r.step_batched_slots(slot_ids, toks, positions, samples),
            Self::Qwen4Hf(r) => r.step_batched_slots(slot_ids, toks, positions, samples),
            Self::Qwen4HfTp2(_) => bail!("multi-slot step_batched_slots not supported on Qwen4HfTp2"),
        }
    }
    pub fn can_batched_spec(&self, slot_ids: &[usize], positions: &[usize]) -> bool {
        match self {
            Self::Engine(_) | Self::Qwen4HfTp2(_) => false,
            Self::Qwen4Hf(r) => r.can_batched_spec(slot_ids, positions),
        }
    }
    pub fn step_batched_spec_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<u32>>> {
        match self {
            Self::Engine(_) | Self::Qwen4HfTp2(_) => anyhow::bail!("batched spec not supported for this CUDA engine"),
            Self::Qwen4Hf(r) => r.step_batched_spec_slots(slot_ids, toks, positions),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelDialect {
    Qwen,
    Flint,
    Inkling,
}

#[cfg(feature = "vulkan")]
pub type VisionImage = model::vision::EncodedImage;

#[cfg(not(feature = "vulkan"))]
pub struct VisionImage {
    pub n_tokens: usize,
}

/// Sentinel inserted into rendered prompts where an encoded image's token embeddings go.
pub const IMAGE_SENTINEL: &str = "\u{E000}LUNATIC_IMG\u{E001}";

/// Rendering of a literal `IMAGE_SENTINEL` typed by a user inside data text. Escaping keeps the
/// text instead of deleting it, while ensuring `split_prompt_with_images` only ever splits on
/// placeholders emitted for real images (so every sentinel in a rendered prompt maps to one entry
/// of the request's image list, in order).
pub(crate) const IMAGE_SENTINEL_TEXT: &str = "\\u{E000}LUNATIC_IMG\\u{E001}";

/// Neutralize literal sentinel text in a user-data string without deleting it.
pub(crate) fn escape_literal_sentinels(s: &str) -> String {
    s.replace(IMAGE_SENTINEL, IMAGE_SENTINEL_TEXT)
}

/// Private markers emitted by the image-sentinel renderers around `allow_special == false` data
/// segments that contain special-token-like text. `split_prompt_with_images` encodes guarded
/// spans without special recognition so literal user text cannot become control tokens.
pub(crate) const DATA_GUARD_OPEN: &str = "\u{E002}";
pub(crate) const DATA_GUARD_CLOSE: &str = "\u{E003}";

/// Wrap a rendered data segment in guard markers when it contains a substring the tokenizer
/// could promote to a control token. Safe payloads pass through unchanged so ordinary prompts
/// keep their exact rendered text and token ids. `IMAGE_SENTINEL` is kept outside the markers so
/// `split_prompt_with_images` never cuts a guarded span in half.
pub(crate) fn strip_data_guards(s: &str) -> String {
    s.replace(DATA_GUARD_OPEN, "").replace(DATA_GUARD_CLOSE, "")
}

pub(crate) fn guard_data_segment(text: String) -> String {
    // Only renderers emit genuine `IMAGE_SENTINEL` placeholders, and they keep them in
    // `allow_special` segments that never pass through here, so any sentinel left in data text is
    // literal user content.
    let text = escape_literal_sentinels(&text);
    fn risky(t: &str) -> bool {
        t.contains("<|")
            || t.contains("<think>")
            || t.contains("</think>")
            || t.contains("<tool_call>")
            || t.contains("</tool_call>")
    }
    if !risky(&text) {
        return text;
    }
    let mut out = String::with_capacity(text.len() + 2 * DATA_GUARD_OPEN.len());
    out.push_str(DATA_GUARD_OPEN);
    out.push_str(&text);
    out.push_str(DATA_GUARD_CLOSE);
    out
}

#[cfg(feature = "vulkan")]
pub enum VisionSlot {
    Loaded(model::vision::VisionEncoder),
    Lazy(std::path::PathBuf),
}

#[cfg(feature = "vulkan")]
pub enum ModelGraph {
    Qwen(model::Config, model::gpu::GpuDecode),
    Qwen35Metal(Box<model::qwen35_metal::Qwen35MetalEngine>),
    Qwen35(model::qwen35_gpu::Qwen35Gpu, usize),
    Qwen4(model::qwen4_gpu::Qwen4Gpu, usize),
    Flint(model::flint_gpu::FlintGpu),
    Inkling(model::inkling_gpu::InklingGpu, Option<model::dspark_gpu::DsparkGpu>),
}

pub enum Backend {
    #[cfg(feature = "vulkan")]
    Vulkan {
        g: gguf::Gguf,
        sc: sidecar::Sidecar,
        gpu: vk::Gpu,
        graph: ModelGraph,
        vision: Option<Mutex<VisionSlot>>,
    },
    #[cfg(feature = "cuda")]
    Cuda(CudaGraph),
}

/// Auto-discover a sibling `dflash` speculative drafter GGUF next to `model` (e.g. `qwen35-4b-dflash-Q4_K_M.gguf`).
#[cfg(feature = "vulkan")]
fn discover_dflash(model: &Path) -> Option<std::path::PathBuf> {
    let dir = model.parent()?;
    let stem = model.file_stem()?.to_str()?;
    let mut base = stem;
    for marker in ["-00001-of-", "-UD-", "-IQ", "-Q2_", "-Q3_", "-Q4_", "-Q5_", "-Q6_", "-Q8_", "-BF16", "-F16", "-NVFP4"] {
        if let Some(idx) = base.find(marker) {
            base = &base[..idx];
        }
    }
    let norm = base.to_ascii_lowercase().replace('.', "");
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<std::path::PathBuf> = None;
    for ent in entries.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
            continue;
        }
        let Some(fname) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let fl = fname.to_ascii_lowercase();
        if !fl.contains("dflash") {
            continue;
        }
        let fn_norm = fl.replace('.', "");
        if fn_norm.contains(&norm) {
            return Some(p);
        }
        if best.is_none() {
            best = Some(p);
        }
    }
    best
}

/// Auto-discover a sibling `dspark` speculative drafter GGUF next to `model` (e.g. `dspark-Inkling-2-Mini-Q8_0.gguf`).
#[cfg(feature = "vulkan")]
fn discover_dspark(model: &Path) -> Option<std::path::PathBuf> {
    let dir = model.parent()?;
    let stem = model.file_stem()?.to_str()?;
    let mut base = stem;
    for marker in ["-00001-of-", "-UD-", "-IQ", "-Q2_", "-Q3_", "-Q4_", "-Q5_", "-Q6_", "-Q8_", "-BF16", "-F16", "-NVFP4"] {
        if let Some(idx) = base.find(marker) {
            base = &base[..idx];
        }
    }
    let norm = base.to_ascii_lowercase().replace('.', "").replace('-', "");
    let entries = std::fs::read_dir(dir).ok()?;
    let mut best: Option<std::path::PathBuf> = None;
    for ent in entries.flatten() {
        let p = ent.path();
        if p.extension().and_then(|s| s.to_str()) != Some("gguf") {
            continue;
        }
        let Some(fname) = p.file_stem().and_then(|s| s.to_str()) else { continue };
        let fl = fname.to_ascii_lowercase();
        if !fl.contains("dspark") {
            continue;
        }
        let fn_norm = fl.replace('.', "").replace('-', "");
        if fn_norm.contains(&norm) {
            return Some(p);
        }
        if best.is_none() {
            best = Some(p);
        }
    }
    best
}

/// Auto-discover a sibling `mmproj` GGUF for vision-capable models (`qwen4exp`, `inkling2_loop`, `qwen35`).
#[cfg(feature = "vulkan")]
fn discover_mmproj(model: &Path) -> Option<std::path::PathBuf> {
    let dir = model.parent()?;
    let stem = model.file_stem()?.to_str()?;
    // Strip shard suffix (`-00001-of-00002`) and quant suffix (`-UD-...`, `-IQ...`, `-Q4...`, `-Q8...`, `-F16`, `-BF16`)
    let mut base = stem;
    for marker in ["-00001-of-", "-UD-", "-IQ", "-Q2_", "-Q3_", "-Q4_", "-Q5_", "-Q6_", "-Q8_", "-BF16", "-F16", "-NVFP4"] {
        if let Some(idx) = base.find(marker) {
            base = &base[..idx];
        }
    }
    let candidates = [
        dir.join(format!("{base}-mmproj-F16.gguf")),
        dir.join(format!("{base}-mmproj-BF16.gguf")),
        dir.join("mmproj-F16.gguf"),
        dir.join("mmproj-BF16.gguf"),
        dir.join("mmproj-model-f16.gguf"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Resolve the advertised model ID from GGUF `general.name`, falling back to the
/// model file stem when metadata is missing, blank, or the generic placeholder `"Model"`.
pub fn resolve_model_name(meta_name: Option<&str>, model_path: &Path) -> String {
    if let Some(name) = meta_name.map(str::trim) {
        if !name.is_empty() && !name.eq_ignore_ascii_case("model") {
            return name.to_string();
        }
    }
    if let Some(stem) = model_path.file_stem().and_then(|s| s.to_str()).map(str::trim) {
        if !stem.is_empty() {
            return stem.to_string();
        }
    }
    "lunatic-local".to_string()
}

pub struct Engine {
    pub backend: Backend,
    pub tok: Arc<Tokenizer>,
    pub model_name: String,
    pub max_model_len: u32,
    extra_stops: Vec<u32>,
}

impl Engine {
    pub fn open(model: &Path, ctx: u32) -> Result<Self> {
        Self::open_with_draft(model, None, 3, ctx)
    }

    pub fn open_with_draft(model: &Path, draft_path: Option<&Path>, n_draft: usize, ctx: u32) -> Result<Self> {
        Self::open_with_cuda_opts(model, draft_path, n_draft, ctx, None, false)
    }

    pub fn open_with_cuda_opts(
        model: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx: u32,
        chunk: Option<usize>,
        kv_fp8: bool,
    ) -> Result<Self> {
        Self::open_with_cuda_flags(model, draft_path, n_draft, ctx, chunk, false, false, kv_fp8)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_cuda_flags(
        model: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx: u32,
        chunk: Option<usize>,
        bf16: bool,
        kv_bf16: bool,
        _kv_fp8_compat: bool,
    ) -> Result<Self> {
        let tp_size = std::env::var("LUNATIC_TP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        let devs = std::env::var("LUNATIC_DEVICES").ok();
        Self::open_with_all_opts(
            model,
            draft_path,
            n_draft,
            ctx,
            chunk,
            bf16,
            kv_bf16,
            _kv_fp8_compat,
            tp_size,
            devs.as_deref(),
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_cuda_tp_flags(
        model: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx: u32,
        chunk: Option<usize>,
        bf16: bool,
        kv_bf16: bool,
        kv_fp8_compat: bool,
        tp_size: usize,
        devices_spec: Option<&str>,
    ) -> Result<Self> {
        Self::open_with_all_opts(
            model,
            draft_path,
            n_draft,
            ctx,
            chunk,
            bf16,
            kv_bf16,
            kv_fp8_compat,
            tp_size,
            devices_spec,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_mmproj(
        model: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx: u32,
        chunk: Option<usize>,
        bf16: bool,
        kv_bf16: bool,
        kv_fp8_compat: bool,
        mmproj_path: Option<&Path>,
        no_mmproj: bool,
    ) -> Result<Self> {
        let tp_size = std::env::var("LUNATIC_TP")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        let devs = std::env::var("LUNATIC_DEVICES").ok();
        Self::open_with_all_opts(
            model,
            draft_path,
            n_draft,
            ctx,
            chunk,
            bf16,
            kv_bf16,
            kv_fp8_compat,
            tp_size,
            devs.as_deref(),
            mmproj_path,
            no_mmproj,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_with_all_opts(
        model: &Path,
        draft_path: Option<&Path>,
        n_draft: usize,
        ctx: u32,
        chunk: Option<usize>,
        bf16: bool,
        kv_bf16: bool,
        _kv_fp8_compat: bool,
        tp_size: usize,
        devices_spec: Option<&str>,
        mmproj_path: Option<&Path>,
        no_mmproj: bool,
    ) -> Result<Self> {
        let _ = (mmproj_path, no_mmproj);
        if model.is_dir() {
            #[cfg(feature = "cuda")]
            {
                let tok = Arc::new(Tokenizer::from_hf_dir(model)?);
                let ctx_usize = ctx as usize;
                let auto_long = tp_size <= 1 && ctx_usize > cuda::runner::AUTO_FP8_KV_CTX_THRESHOLD;
                let slots = std::env::var("LUNATIC_SLOTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                let mut opts = cuda::CudaOpts::fast(n_draft > 0);
                if bf16 {
                    opts.disable_fp8_weights();
                }
                if kv_bf16 {
                    opts.kv_fp8 = false;
                    opts.fp8_prefill_attn_auto = false;
                }
                if cuda::qwen4_config::Qwen4HfConfig::is_qwen4_dir(model) {
                    let extra_stops = tok.extra_stops().to_vec();
                    let model_name = model
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("qwen4-35b-a3b")
                        .to_string();
                    let vram0 = cuda::runtime::min_device_total_vram_bytes(tp_size.max(1), devices_spec);
                    let eff_chunk = chunk.unwrap_or(if vram0 > 0 && vram0 < 20 * (1usize << 30) {
                        1024
                    } else if tp_size <= 1 && vram0 >= 30 * (1usize << 30) && ctx_usize <= 65_536 {
                        4096
                    } else {
                        2048
                    });
                    if tp_size > 1 {
                        anyhow::ensure!(tp_size == 2, "HF Qwen4 CUDA currently supports --tp 1 or --tp 2, got --tp {tp_size}");
                        let runner = cuda::engine::Tp2Qwen4Hf::open(
                            model,
                            draft_path,
                            ctx_usize,
                            eff_chunk,
                            opts,
                            devices_spec,
                        )?;
                        let max_model_len = runner.slot_ctx_cap() as u32;
                        return Ok(Self {
                            backend: Backend::Cuda(CudaGraph::Qwen4HfTp2(Box::new(runner))),
                            tok,
                            model_name,
                            max_model_len,
                            extra_stops,
                        });
                    }
                    let runner = cuda::Qwen4Cuda::open_with_device(
                        model,
                        draft_path,
                        ctx_usize,
                        eff_chunk,
                        opts,
                        devices_spec,
                    )?;
                    let max_model_len = runner.slot_ctx_cap() as u32;
                    return Ok(Self {
                        backend: Backend::Cuda(CudaGraph::Qwen4Hf(Box::new(runner))),
                        tok,
                        model_name,
                        max_model_len,
                        extra_stops,
                    });
                }
                let eff_chunk = chunk.unwrap_or(if auto_long { 1024 } else { 3072 });
                let runner = cuda::CudaEngine::open_auto(
                    model,
                    None,
                    ctx_usize,
                    eff_chunk,
                    opts,
                    slots,
                    tp_size,
                    devices_spec,
                )?;
                let mut extra_stops = Vec::new();
                if let Ok(v) = tok.encode("<|end_message|>") {
                    if v.len() == 1 {
                        extra_stops.push(v[0]);
                    }
                }
                let model_name = model
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("inkling-2-mini")
                    .to_string();
                let max_model_len = runner.slot_ctx_cap() as u32;
                return Ok(Self {
                    backend: Backend::Cuda(CudaGraph::Engine(Box::new(runner))),
                    tok,
                    model_name,
                    max_model_len,
                    extra_stops,
                });
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (draft_path, n_draft, ctx, chunk, bf16, kv_bf16, _kv_fp8_compat, tp_size, devices_spec);
                bail!(
                    "{} is a HuggingFace safetensors directory; pass a .gguf model file on Apple Silicon Metal 4 / Vulkan, or rebuild with `--features cuda` to run on NVIDIA GPUs",
                    model.display()
                );
            }
        }

        // Native CUDA `.gguf` + `.qsc` path (used automatically on pure-CUDA builds, when `--tp > 1`,
        // or whenever an NVIDIA CUDA GPU is available for supported CUDA architectures!)
        #[cfg(feature = "cuda")]
        {
            let prefer_cuda = !cfg!(feature = "vulkan") || tp_size > 1 || cuda::runtime::has_cuda_gpu();
            if prefer_cuda {
                let g = gguf::Gguf::open(model)?;
                let arch = g.meta.get_str("general.architecture").unwrap_or("");
                if matches!(arch, "inkling2_loop" | "inkling2" | "qwen4exp" | "flint" | "qwen35") || !cfg!(feature = "vulkan") || tp_size > 1 {
                    let tok = Arc::new(Tokenizer::from_gguf(&g)?);
                    let model_name = resolve_model_name(g.meta.get_str("general.name"), model);
                    let is_qwen4 = arch == "qwen4exp";
                    let is_flint = arch == "flint";
                    let is_qwen35 = arch == "qwen35";
                    drop(g);
                    let ctx_usize = ctx as usize;
                    let pp_size = std::env::var("LUNATIC_PP")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .filter(|&p| (1..=8).contains(&p))
                        .unwrap_or(1);
                    let vram0 = cuda::runtime::min_device_total_vram_bytes_pp_tp(pp_size, tp_size, devices_spec);
                    let def_qsc_chunk = cuda::runtime::default_prefill_chunk(tp_size, vram0);
                    let runner = if is_qwen4 {
                        let eff_nd = if n_draft == usize::MAX { 1 } else { n_draft };
                        let eff_chunk = chunk.unwrap_or_else(|| cuda::qwen4::default_qwen4_prefill_chunk(pp_size * tp_size, vram0, ctx_usize));
                        cuda::CudaEngine::open_qwen4_pp_tp(
                            model,
                            ctx_usize,
                            eff_chunk,
                            eff_nd,
                            None,
                            cuda::PleModePref::from_env(),
                            pp_size,
                            tp_size,
                            devices_spec,
                        )?
                    } else if is_flint {
                        let eff_chunk = chunk.unwrap_or(def_qsc_chunk);
                        cuda::CudaEngine::open_flint(model, ctx_usize, eff_chunk, tp_size, devices_spec)?
                    } else if is_qwen35 {
                        let eff_nd = if n_draft == usize::MAX { 1 } else { n_draft };
                        let eff_chunk = chunk.unwrap_or(def_qsc_chunk);
                        cuda::CudaEngine::open_qwen35(model, ctx_usize, eff_chunk, eff_nd, tp_size, devices_spec)?
                    } else {
                        let auto_fp8_kv = cuda::runner::should_auto_fp8_kv(vram0, tp_size, ctx_usize);
                        let def_ink_chunk = if auto_fp8_kv {
                            1024
                        } else if tp_size <= 1 && vram0 >= 30 * (1usize << 30) && ctx_usize <= 65_536 {
                            4096
                        } else {
                            2048
                        };
                        let eff_chunk = chunk.unwrap_or(def_ink_chunk);
                        let slots = std::env::var("LUNATIC_SLOTS")
                            .ok()
                            .and_then(|s| s.parse::<usize>().ok())
                            .unwrap_or(1);
                        let mut opts = cuda::CudaOpts::fast(n_draft > 0 && draft_path.is_some());
                        if auto_fp8_kv && !kv_bf16 {
                            opts.kv_fp8 = true;
                        }
                        if bf16 {
                            opts.disable_fp8_weights();
                        }
                        if kv_bf16 {
                            opts.kv_fp8 = false;
                            opts.fp8_prefill_attn_auto = false;
                        }
                        cuda::CudaEngine::open_auto(
                            model,
                            draft_path,
                            ctx_usize,
                            eff_chunk,
                            opts,
                            slots,
                            tp_size,
                            devices_spec,
                        )?
                    };
                    let mut extra_stops = Vec::new();
                    let stop_strs: &[&str] = if is_qwen4 || is_qwen35 {
                        &["<|im_end|>"]
                    } else if is_flint {
                        &["<|end_of_text|>", "<|user|>", "<|observation|>"]
                    } else {
                        &["<|end_message|>"]
                    };
                    for s in stop_strs {
                        if let Ok(v) = tok.encode(s) {
                            if v.len() == 1 {
                                extra_stops.push(v[0]);
                            }
                        }
                    }
                    // `from_gguf` parks the file's declared EOS (e.g. `<|endoftext|>` for Qwen4) here.
                    for &t in tok.extra_stops() {
                        if !extra_stops.contains(&t) {
                            extra_stops.push(t);
                        }
                    }
                    let max_model_len = runner.slot_ctx_cap() as u32;
                    return Ok(Self {
                        backend: Backend::Cuda(CudaGraph::Engine(Box::new(runner))),
                        tok,
                        model_name,
                        max_model_len,
                        extra_stops,
                    });
                }
            }
        }

        #[cfg(feature = "vulkan")]
        {
            let g = gguf::Gguf::open(model)?;
            let sc = sidecar::Sidecar::open(&model.with_extension("qsc"))?;
            let gpu = vk::Gpu::new()?;
            let tok = Arc::new(Tokenizer::from_gguf(&g)?);
            let arch = g.meta.get_str("general.architecture").unwrap_or("qwen35");
            let (graph, extra_stops) = if arch == "inkling2_loop" {
                let eff_nd = if n_draft == usize::MAX { 3 } else { n_draft };
                let cfg = model::inkling::InklingConfig::from_gguf(&g)?;
                let auto_ds = if draft_path.is_none() && eff_nd > 0 {
                    discover_dspark(model)
                } else {
                    None
                };
                let eff_draft = draft_path.or(auto_ds.as_deref());
                let batch_m = if eff_draft.is_some() && eff_nd > 0 { eff_nd + 1 } else { 4 };
                let slots = std::env::var("LUNATIC_SLOTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                let ig = model::inkling_gpu::InklingGpu::new_with_slots(&g, &cfg, &sc, &gpu, ctx, batch_m, slots)?;
                let dspark = if let Some(dp) = eff_draft.filter(|_| eff_nd > 0) {
                    let gd = gguf::Gguf::open(dp)?;
                    let dcfg = model::dspark::DsparkConfig::from_gguf(&gd)?;
                    Some(model::dspark_gpu::DsparkGpu::new(&gd, &dcfg, &ig, &gpu, ctx, eff_nd)?)
                } else {
                    None
                };
                let mut stops = Vec::new();
                if let Ok(v) = tok.encode("<|end_message|>") {
                    if v.len() == 1 {
                        stops.push(v[0]);
                    }
                }
                (ModelGraph::Inkling(ig, dspark), stops)
            } else if arch == "qwen4exp" {
                // On Metal & Vulkan (`ReplaySSM`, single-slot FP16 GDN state), `batch_m = 8` costs ~0 extra state RAM
                // and powers both block-8 DFlash 2 (`dflash-Qwen4-35B-A3B-*.gguf`) and 8-token `ShadowBurstDrafter` / `prediction`!
                let eff_nd = if n_draft == usize::MAX { 7 } else { n_draft };
                let cfg = model::qwen4::Qwen4Config::from_gguf(&g)?;
                let load_mtp = eff_nd > 0 || draft_path.is_some();
                let batch_m = if load_mtp { (eff_nd + 1).max(8) } else { 1 };
                let slots = std::env::var("LUNATIC_SLOTS")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(1);
                let mut q4 = model::qwen4_gpu::Qwen4Gpu::new_with_slots(
                    &g,
                    &cfg,
                    &sc,
                    &gpu,
                    ctx,
                    batch_m,
                    None,
                    load_mtp,
                    draft_path,
                    slots,
                )?;
                if chunk.is_some() {
                    q4.set_prefill_chunk_cap(chunk);
                }
                let final_nd = if q4.dflash2.is_some() {
                    q4.dflash2.as_ref().unwrap().cfg.block_size - 1
                } else if n_draft == usize::MAX {
                    1
                } else {
                    eff_nd
                };
                let mut stops = Vec::new();
                if let Ok(v) = tok.encode("<|im_end|>") {
                    if v.len() == 1 {
                        stops.push(v[0]);
                    }
                }
                // `from_gguf` parks the file's declared EOS (e.g. `<|endoftext|>` for Qwen4) here.
                for &t in tok.extra_stops() {
                    if !stops.contains(&t) {
                        stops.push(t);
                    }
                }
                (ModelGraph::Qwen4(q4, final_nd), stops)
            } else if arch == "flint" {
                let cfg = model::flint::FlintConfig::from_gguf(&g)?;
                let fl = model::flint_gpu::FlintGpu::new(&g, &cfg, &sc, &gpu, ctx)?;
                let mut stops = Vec::new();
                for s in ["<|end_of_text|>", "<|user|>", "<|observation|>"] {
                    if let Ok(v) = tok.encode(s) {
                        if v.len() == 1 {
                            stops.push(v[0]);
                        }
                    }
                }
                (ModelGraph::Flint(fl), stops)
            } else if cfg!(target_os = "macos") && arch == "qwen35" {
                let enable_spec = n_draft > 0;
                let auto_df = if draft_path.is_none() && enable_spec {
                    discover_dflash(model)
                } else {
                    None
                };
                let eff_df = draft_path.or(auto_df.as_deref());
                let qm = model::qwen35_metal::Qwen35MetalEngine::open(&g, &sc, &gpu, ctx, eff_df, enable_spec)?;
                let mut stops = Vec::new();
                if let Ok(v) = tok.encode("<|im_end|>") {
                    if v.len() == 1 {
                        stops.push(v[0]);
                    }
                }
                (ModelGraph::Qwen35Metal(Box::new(qm)), stops)
            } else if arch == "qwen35moe" || (arch == "qwen35" && gpu.coopmat.supported && gpu.coopmat.f16_m == 8) {
                let cfg = model::qwen35::Qwen35Config::from_gguf(&g)?;
                // Enable MTP (n_draft=1, M=2) by default on MoE and non-IQ4_XS dense; dense UD-IQ4_XS defaults to M=1 decode
                // (while still getting full XMX CoopMat prefill + prefix cache!). Explicit `--n-draft N` always overrides.
                let dense_iq4xs = !cfg.is_moe()
                    && sc.tensor("blk.0.ffn_gate.weight").is_some_and(|e| e.canonical.name().starts_with("IQ"));
                let eff_nd = if n_draft == usize::MAX {
                    if cfg.has_mtp_block() && !dense_iq4xs { 1 } else { 0 }
                } else {
                    n_draft
                };
                let load_mtp = eff_nd > 0 && cfg.has_mtp_block();
                let batch_m = if load_mtp { eff_nd + 1 } else { 1 };
                let q35 = model::qwen35_gpu::Qwen35Gpu::new(&g, &cfg, &sc, &gpu, ctx, batch_m, load_mtp)?;
                let mut stops = Vec::new();
                if let Ok(v) = tok.encode("<|im_end|>") {
                    if v.len() == 1 {
                        stops.push(v[0]);
                    }
                }
                (ModelGraph::Qwen35(q35, eff_nd), stops)
            } else {
                let cfg = model::Config::from_gguf(&g)?;
                let qg = model::gpu::GpuDecode::new(&g, &cfg, &sc, &gpu, ctx)?;
                (ModelGraph::Qwen(cfg, qg), Vec::new())
            };
            let resolved_mmproj = if no_mmproj || arch == "flint" {
                None
            } else if let Some(p) = mmproj_path {
                Some(p.to_path_buf())
            } else {
                discover_mmproj(model)
            };
            let vision = if let Some(ref mp) = resolved_mmproj {
                let expected_proj_dim = match &graph {
                    ModelGraph::Qwen(cfg, _) => cfg.n_embd,
                    ModelGraph::Qwen35Metal(qm) => qm.cfg.n_embd,
                    ModelGraph::Qwen35(q35, _) => q35.cfg.n_embd,
                    ModelGraph::Qwen4(q4, _) => q4.cfg.n_embd,
                    ModelGraph::Inkling(ig, _) => ig.cfg.n_embd as u32,
                    ModelGraph::Flint(_) => 0,
                };
                if cfg!(target_os = "macos") {
                    // Lazy UMA vision residency: validate the projector header, its full tensor
                    // contract, `proj_dim`, and the coopmat capability now (<1 ms, 0 MB GPU wired
                    // memory); materialize `VisionEncoder` GPU buffers only when the first image
                    // request arrives. An unopenable projector is rejected up front instead of
                    // accepting it as `vision: true` and failing on every image request.
                    let probe = (|| -> Result<model::vision::VisionConfig> {
                        if !gpu.coopmat.supported {
                            bail!("VisionEncoder requires VK_KHR_cooperative_matrix (Intel Xe2/Xe3 XMX)");
                        }
                        let vg = gguf::Gguf::open(mp)?;
                        let vcfg = model::vision::VisionConfig::from_gguf(&vg)?;
                        vcfg.validate_contract(&vg)?;
                        Ok(vcfg)
                    })();
                    match probe {
                        Ok(vcfg) if expected_proj_dim == 0 || vcfg.proj_dim == expected_proj_dim as usize => {
                            eprintln!(
                                "lunatic-local: registered lazy vision encoder {} ({:?}, {}L, proj_dim={}, 0 MB UMA until first image)",
                                mp.display(),
                                vcfg.arch,
                                vcfg.n_layer,
                                vcfg.proj_dim
                            );
                            Some(Mutex::new(VisionSlot::Lazy(mp.clone())))
                        }
                        Ok(vcfg) => {
                            if mmproj_path.is_some() {
                                bail!(
                                    "mmproj {} proj_dim={} does not match model n_embd={expected_proj_dim}",
                                    mp.display(),
                                    vcfg.proj_dim
                                );
                            }
                            eprintln!(
                                "lunatic-local: ignoring sibling {} (proj_dim={} != model n_embd={expected_proj_dim})",
                                mp.display(),
                                vcfg.proj_dim
                            );
                            None
                        }
                        Err(e) => {
                            if mmproj_path.is_some() {
                                return Err(e);
                            }
                            eprintln!("lunatic-local: skipping auto-discovered {}: {e:#}", mp.display());
                            None
                        }
                    }
                } else {
                    match model::vision::VisionEncoder::open(mp, &gpu) {
                        Ok(v) if expected_proj_dim == 0 || v.cfg.proj_dim == expected_proj_dim as usize => {
                            eprintln!(
                                "lunatic-local: loaded vision encoder {} ({:?}, {}L, proj_dim={})",
                                mp.display(),
                                v.cfg.arch,
                                v.cfg.n_layer,
                                v.cfg.proj_dim
                            );
                            Some(Mutex::new(VisionSlot::Loaded(v)))
                        }
                        Ok(v) => {
                            if mmproj_path.is_some() {
                                bail!(
                                    "mmproj {} proj_dim={} does not match model n_embd={expected_proj_dim}",
                                    mp.display(),
                                    v.cfg.proj_dim
                                );
                            }
                            eprintln!(
                                "lunatic-local: ignoring sibling {} (proj_dim={} != model n_embd={expected_proj_dim})",
                                mp.display(),
                                v.cfg.proj_dim
                            );
                            None
                        }
                        Err(e) => {
                            if mmproj_path.is_some() {
                                return Err(e);
                            }
                            eprintln!("lunatic-local: skipping auto-discovered {}: {e:#}", mp.display());
                            None
                        }
                    }
                }
            } else {
                None
            };
            let model_name = resolve_model_name(g.meta.get_str("general.name"), model);
            return Ok(Self {
                backend: Backend::Vulkan { g, sc, gpu, graph, vision },
                tok,
                model_name,
                max_model_len: ctx,
                extra_stops,
            });
        }
        #[cfg(not(feature = "vulkan"))]
        {
            let _ = (draft_path, n_draft, ctx, chunk, bf16, kv_bf16, _kv_fp8_compat, tp_size, devices_spec);
            bail!(
                "{} is a GGUF file; rebuild with `--features vulkan` or `--features cuda` to serve GGUF models",
                model.display()
            );
        }
    }

    pub fn backend_summary(&self) -> String {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { gpu, graph, .. } => {
                #[cfg(target_os = "macos")]
                {
                    let rt = if gpu.has_metal4() { "metal4" } else { "metal3" };
                    if let ModelGraph::Qwen35Metal(qm) = graph {
                        return format!("{rt} ({})", qm.mode_summary());
                    }
                    if let ModelGraph::Qwen4(q4, nd) = graph {
                        let spec = if q4.dflash2.is_some() && *nd > 0 {
                            "dflash2+burst"
                        } else if q4.has_mtp && *nd > 0 {
                            "mtp+burst"
                        } else if q4.batch_m >= 2 {
                            "burst"
                        } else {
                            "plain"
                        };
                        return format!("{rt} ({spec}+f16gdn)");
                    }
                    if let ModelGraph::Inkling(_, ds) = graph {
                        return format!("{rt} ({})", if ds.is_some() { "dspark" } else { "plain" });
                    }
                    return rt.into();
                }
                #[cfg(not(target_os = "macos"))]
                {
                    let _ = gpu;
                    if let ModelGraph::Qwen4(q4, nd) = graph {
                        if q4.dflash2.is_some() && *nd > 0 {
                            return "vulkan (dflash2+burst)".into();
                        }
                    }
                    "vulkan".into()
                }
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.backend_summary(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn has_draft(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => match graph {
                ModelGraph::Qwen(_, _) => true,
                ModelGraph::Qwen35Metal(qm) => qm.has_dflash(),
                ModelGraph::Qwen35(q35, nd) => q35.has_mtp && *nd > 0,
                ModelGraph::Qwen4(q4, nd) => (q4.dflash2.is_some() || q4.has_mtp) && *nd > 0,
                ModelGraph::Flint(_) => false,
                ModelGraph::Inkling(_, ds) => ds.is_some(),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.has_draft(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn kv_fp8(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { .. } => false,
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.kv_fp8(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_inkling(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => matches!(graph, ModelGraph::Inkling(_, _)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.is_inkling(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_qwen4(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { .. } => self.tok.is_qwen4(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.is_qwen4(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_flint(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => matches!(graph, ModelGraph::Flint(_)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.is_flint(),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn model_dialect(&self) -> ModelDialect {
        if self.is_inkling() {
            ModelDialect::Inkling
        } else if self.is_flint() {
            ModelDialect::Flint
        } else {
            ModelDialect::Qwen
        }
    }

    /// True when the active engine has a vision encoder (`mmproj`) loaded.
    pub fn supports_vision(&self) -> bool {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { vision, .. } => vision.is_some(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => false,
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => false,
        }
    }

    /// Encode raw PNG/JPEG/WebP image bytes through the loaded Vulkan/Metal `mmproj` ViT encoder.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<VisionImage> {
        let _ = bytes;
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan { gpu, vision: Some(slot_mu), .. } = &self.backend {
            let mut guard = slot_mu.lock().unwrap();
            if let VisionSlot::Lazy(path) = &*guard {
                let enc = model::vision::VisionEncoder::open(path, gpu)?;
                eprintln!(
                    "lunatic-local: materialized lazy vision encoder {} on first image request",
                    path.display()
                );
                *guard = VisionSlot::Loaded(enc);
            }
            if let VisionSlot::Loaded(v) = &*guard {
                return v.encode_image_bytes(gpu, bytes);
            }
        }
        anyhow::bail!("no vision encoder (mmproj) loaded")
    }

    /// Tokenize one rendered prompt chunk: guard-marked data spans never recognize special
    /// tokens; unguarded text is template scaffolding tokenized with specials enabled.
    fn tokenize_rendered_chunk(&self, s: &str) -> Result<Vec<u32>> {
        if !s.contains(DATA_GUARD_OPEN) {
            return if s.is_empty() { Ok(Vec::new()) } else { self.tok.encode(s) };
        }
        let mut out = Vec::new();
        let mut rest = s;
        while let Some(open) = rest.find(DATA_GUARD_OPEN) {
            if open > 0 {
                out.extend(self.tok.tokenize_segment(&rest[..open], true)?);
            }
            let after_open = &rest[open + DATA_GUARD_OPEN.len()..];
            match after_open.find(DATA_GUARD_CLOSE) {
                Some(close) => {
                    out.extend(self.tok.tokenize_segment(&after_open[..close], false)?);
                    rest = &after_open[close + DATA_GUARD_CLOSE.len()..];
                }
                None => {
                    out.extend(self.tok.tokenize_segment(after_open, false)?);
                    rest = "";
                }
            }
        }
        if !rest.is_empty() {
            out.extend(self.tok.tokenize_segment(rest, true)?);
        }
        Ok(out)
    }

    /// Split a rendered prompt containing `n_images` occurrences of `IMAGE_SENTINEL` into `n_images + 1`
    /// tokenized text chunks with model-specific image start/end markers attached cleanly.
    ///
    /// Invariant: the rendered prompt contains exactly one `IMAGE_SENTINEL` per supplied image, in
    /// request order (renderers emit genuine placeholders in `allow_special` segments and escape
    /// literal sentinel text in user data). A count mismatch is a renderer/protocol bug, so fail
    /// closed instead of deleting text or splicing the image after the generation header.
    pub fn split_prompt_with_images(&self, prompt: &str, n_images: usize) -> Result<Vec<Vec<u32>>> {
        let dialect = self.model_dialect();
        let parts = split_image_sentinel_parts(prompt, n_images)?;
        let mut text_strs: Vec<String> = Vec::with_capacity(n_images + 1);
        for p in parts {
            text_strs.push(p.to_string());
        }
        // Attach architecture-native vision delimiters around each image slot:
        // - Qwen4 / Qwen3.8: `<|vision_start|>` [IMG] `<|vision_end|>`
        // - Inkling-2-Mini:  `<|content_image|>` [IMG] `<|end_message|><|message_user|><|content_text|>`
        for i in 0..n_images {
            match dialect {
                ModelDialect::Qwen => {
                    text_strs[i].push_str("<|vision_start|>");
                    text_strs[i + 1].insert_str(0, "<|vision_end|>");
                }
                ModelDialect::Inkling => {
                    if text_strs[i].ends_with("<|content_text|>") {
                        let new_len = text_strs[i].len() - "<|content_text|>".len();
                        text_strs[i].truncate(new_len);
                        text_strs[i].push_str("<|content_image|>");
                    } else {
                        text_strs[i].push_str("<|end_message|><|message_user|><|content_image|>");
                    }
                    if !text_strs[i + 1].starts_with("<|end_message|>") {
                        text_strs[i + 1].insert_str(0, "<|end_message|><|message_user|><|content_text|>");
                    }
                }
                ModelDialect::Flint => {}
            }
        }
        let mut out = Vec::with_capacity(text_strs.len());
        for s in &text_strs {
            out.push(self.tokenize_rendered_chunk(s)?);
        }
        Ok(out)
    }

    /// Multimodal single-pass logits evaluation (`text_chunks.len() == images.len() + 1`).
    pub fn eval_logits_mm(
        &mut self,
        text_chunks: &[Vec<u32>],
        images: &[VisionImage],
    ) -> Result<(Vec<f32>, usize)> {
        let _ = (text_chunks, images);
        #[cfg(feature = "vulkan")]
        match &mut self.backend {
            Backend::Vulkan { g, gpu, graph, .. } => {
                let mut segs: Vec<model::vision::InputSegment<'_>> = Vec::with_capacity(text_chunks.len() + images.len());
                for (i, img) in images.iter().enumerate() {
                    if let Some(tc) = text_chunks.get(i) {
                        if !tc.is_empty() {
                            segs.push(model::vision::InputSegment::Text(tc));
                        }
                    }
                    segs.push(model::vision::InputSegment::Image(img));
                }
                if let Some(tail) = text_chunks.get(images.len()) {
                    if !tail.is_empty() {
                        segs.push(model::vision::InputSegment::Text(tail));
                    }
                }
                return match graph {
                    ModelGraph::Qwen(_, qg) => qg.eval_logits_mm(gpu, g, &segs),
                    ModelGraph::Qwen35Metal(qm) => qm.dec.eval_logits_mm(gpu, g, &segs),
                    ModelGraph::Qwen35(q35, _) => q35.eval_logits_mm(gpu, &segs),
                    ModelGraph::Qwen4(q4, _) => q4.eval_logits_mm(gpu, &segs),
                    ModelGraph::Inkling(ig, _) => ig.eval_logits_mm(gpu, &segs),
                    ModelGraph::Flint(_) => anyhow::bail!("Flint v1.1 is text-only and does not support vision"),
                };
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        anyhow::bail!("multimodal inference requires Vulkan + mmproj")
    }

    /// Multimodal streaming generation (`text_chunks.len() == images.len() + 1`).
    pub fn chat_tokens_mm(
        &mut self,
        text_chunks: &[Vec<u32>],
        images: &[VisionImage],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let _ = (text_chunks, images, max_new, sample);
        #[cfg(not(feature = "vulkan"))]
        let _ = sink;
        #[cfg(feature = "vulkan")]
        match &mut self.backend {
            Backend::Vulkan { g, gpu, graph, .. } => {
                let mut segs: Vec<model::vision::InputSegment<'_>> = Vec::with_capacity(text_chunks.len() + images.len());
                for (i, img) in images.iter().enumerate() {
                    if let Some(tc) = text_chunks.get(i) {
                        if !tc.is_empty() {
                            segs.push(model::vision::InputSegment::Text(tc));
                        }
                    }
                    segs.push(model::vision::InputSegment::Image(img));
                }
                if let Some(tail) = text_chunks.get(images.len()) {
                    if !tail.is_empty() {
                        segs.push(model::vision::InputSegment::Text(tail));
                    }
                }
                return match graph {
                    ModelGraph::Qwen(_, qg) => qg.generate_stream_mm(gpu, g, &segs, max_new, sample, sink).map(|v| v.len()),
                    ModelGraph::Qwen35Metal(qm) => qm.dec.generate_stream_mm(gpu, g, &segs, max_new, sample, sink).map(|v| v.len()),
                    ModelGraph::Qwen35(q35, _) => q35.generate_stream_mm(gpu, &segs, max_new, sample, sink),
                    ModelGraph::Qwen4(q4, _) => q4.generate_stream_mm(gpu, &segs, max_new, sample, sink),
                    ModelGraph::Inkling(ig, _) => ig.generate_stream_mm(gpu, g, &segs, max_new, sample, sink).map(|v| v.len()),
                    ModelGraph::Flint(_) => anyhow::bail!("Flint v1.1 is text-only and does not support vision"),
                };
            }
            #[allow(unreachable_patterns)]
            _ => {}
        }
        anyhow::bail!("multimodal inference requires Vulkan + mmproj")
    }

    /// Prime the GPU-resident prefix cache (no-op on architectures without prefix snapshots).
    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        let _ = prefix;
        #[allow(unreachable_code)]
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { g, gpu, graph, .. } => match graph {
                ModelGraph::Qwen35Metal(qm) => qm.prime_prefix(gpu, g, prefix),
                ModelGraph::Qwen35(q35, _) => q35.prime_prefix(gpu, prefix),
                ModelGraph::Qwen4(q4, _) => q4.prime_prefix(gpu, prefix),
                ModelGraph::Flint(fl) => fl.prime_prefix(gpu, prefix),
                ModelGraph::Inkling(ig, dspark) => ig.prime_prefix(gpu, g, prefix, dspark.as_mut()),
                _ => Ok(0),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(r) => r.prime_prefix(prefix),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    /// Evaluate `ids` in one forward pass and return `(final_step_logits, cached_prefix_tokens)`.
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let _ = ids;
        #[allow(unreachable_code)]
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { g, gpu, graph, .. } => match graph {
                ModelGraph::Qwen(_, qg) => qg.eval_logits(gpu, g, ids),
                ModelGraph::Qwen35Metal(qm) => qm.eval_logits(gpu, g, ids),
                ModelGraph::Qwen35(q35, _) => q35.eval_logits(gpu, ids),
                ModelGraph::Qwen4(q4, _) => q4.eval_logits(gpu, ids),
                ModelGraph::Flint(fl) => fl.eval_logits(gpu, ids),
                ModelGraph::Inkling(ig, _) => ig.eval_logits(gpu, g, ids),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(runner) => runner.eval_logits(ids),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    pub fn is_stop_token(&self, t: u32) -> bool {
        t == self.tok.eos() || self.extra_stops.contains(&t)
    }

    pub fn render_for_model(&self, system: Option<&str>, messages: &[(String, String)]) -> String {
        self.render_for_model_effort(system, messages, None)
    }

    pub fn render_for_model_effort(
        &self,
        system: Option<&str>,
        messages: &[(String, String)],
        reasoning_effort: Option<&str>,
    ) -> String {
        if self.is_inkling() {
            Self::render_chat_inkling_effort(system, messages, reasoning_effort)
        } else if self.is_qwen4() {
            qwen4_chat::render_qwen4_simple_string(system, messages, reasoning_effort)
        } else if self.is_flint() {
            Self::render_chat_flint(system, messages, reasoning_effort)
        } else {
            Self::render_chat_effort(system, messages, reasoning_effort)
        }
    }

    /// one request: reset, prefill ids, generate up to max_new tokens.
    pub fn chat_tokens(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        self.chat_tokens_with_opts(ids, max_new, sample, None, &[], sink)
            .map(|(n, _)| n)
    }

    /// Supply structural prompt boundary hints (`base_end`, `cache_control` breakpoints, session affinity)
    /// for the next prefix-cached prefill call.
    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        let _ = &hints;
        match &mut self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => match graph {
                ModelGraph::Qwen(_, _) => {}
                ModelGraph::Qwen35Metal(qm) => qm.set_prompt_hints(hints),
                ModelGraph::Qwen35(q35, _) => q35.set_prompt_hints(hints),
                ModelGraph::Qwen4(q4, _) => q4.set_prompt_hints(hints),
                ModelGraph::Flint(fl) => fl.set_prompt_hints(hints),
                ModelGraph::Inkling(ig, _) => ig.set_prompt_hints(hints),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(runner) => runner.set_prompt_hints(hints),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    /// Attributed prefix-cache lookup report from the most recent generation or eval call.
    pub fn last_prefix_report(&self, prompt_tokens: usize) -> prefix_cache::PrefixReport {
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => match graph {
                ModelGraph::Qwen(_, _) => prefix_cache::PrefixReport::disabled(prompt_tokens),
                ModelGraph::Qwen35Metal(qm) => qm.last_prefix_report().clone(),
                ModelGraph::Qwen35(q35, _) => q35.last_prefix_report().clone(),
                ModelGraph::Qwen4(q4, _) => q4.last_prefix_report().clone(),
                ModelGraph::Flint(fl) => fl.last_prefix_report().clone(),
                ModelGraph::Inkling(ig, _) => ig.last_prefix_report(),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(runner) => runner.last_prefix_report(prompt_tokens),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    /// Cached prefix tokens that would be reused if `ids` ran right now (CPU-only, across all backends).
    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        let _ = ids;
        match &self.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph, .. } => match graph {
                ModelGraph::Qwen(_, _) => 0,
                ModelGraph::Qwen35Metal(qm) => qm.reusable_prefix_len(ids),
                ModelGraph::Qwen35(q35, nd) => q35.reusable_prefix_len(ids, q35.has_mtp && *nd > 0),
                ModelGraph::Qwen4(q4, nd) => {
                    let use_mtp = q4.dflash2.is_none() && q4.has_mtp && *nd > 0 && q4.batch_m >= 2;
                    q4.reusable_prefix_len_with_mtp(ids, use_mtp)
                }
                ModelGraph::Flint(fl) => fl.reusable_prefix_len(ids),
                ModelGraph::Inkling(ig, dspark) => ig.reusable_prefix_len(ids, dspark.is_some()),
            },
            #[cfg(feature = "cuda")]
            Backend::Cuda(runner) => runner.reusable_prefix_len(ids),
            #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
            _ => unreachable!(),
        }
    }

    /// Prompt tokens a request would have to prefill if it ran now (prompt minus the reusable cached prefix).
    pub fn uncached_tokens(&self, ids: &[u32]) -> usize {
        ids.len() - self.reusable_prefix_len(ids).min(ids.len())
    }

    /// Generate up to `max_new` tokens, returning `(generated_count, cached_prefix_tokens)`.
    pub fn chat_tokens_with_opts(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(usize, usize)> {
        let _ = (prediction_tokens, shadow_views);
        let mut count = 0usize;
        let mut cached = 0usize;
        let mut s = |t: u32| -> bool {
            count += 1;
            sink(t)
        };
        let _ = (ids, max_new, sample, &mut s);
        #[allow(unreachable_code)]
        {
            match &mut self.backend {
                #[cfg(feature = "vulkan")]
                Backend::Vulkan { g, sc, gpu, graph, .. } => {
                    match graph {
                        ModelGraph::Qwen(_, qg) => {
                            qg.reset_state(gpu)?;
                            qg.reset_draft_kv(gpu)?;
                            let _ = qg.mtp_generate_stream(gpu, g, ids, max_new, sample, &mut s)?;
                        }
                        ModelGraph::Qwen35Metal(qm) => {
                            let (_, c_tok) = qm.generate_stream(
                                gpu,
                                g,
                                ids,
                                max_new,
                                sample,
                                prediction_tokens,
                                shadow_views,
                                &mut s,
                            )?;
                            cached = c_tok;
                        }
                        ModelGraph::Qwen35(q35, nd) => {
                            let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                            if greedy && model::suffix::suffix_enabled() {
                                q35.set_prediction_tokens(prediction_tokens);
                                if !shadow_views.is_empty() {
                                    q35.set_shadow_views(shadow_views.to_vec());
                                } else if ids.len() >= 32 {
                                    if let Ok(txt) = self.tok.decode(ids) {
                                        let views: Vec<Vec<u32>> = model::suffix::build_shadow_texts(&txt)
                                            .into_iter()
                                            .filter_map(|s| self.tok.encode(&s).ok())
                                            .collect();
                                        q35.set_shadow_views(views);
                                    }
                                }
                            }
                            let use_mtp = greedy && q35.has_mtp && *nd > 0;
                            let prefix = q35.restore_prefix_or_reset(gpu, ids, use_mtp)?;
                            cached = prefix;
                            let suffix = &ids[prefix..];
                            if use_mtp {
                                let _ = q35.generate_stream_mtp(gpu, suffix, max_new, *nd, &mut s)?;
                            } else {
                                let _ = q35.generate_stream(gpu, suffix, max_new, sample, &mut s)?;
                            }
                        }
                        ModelGraph::Qwen4(q4, nd) => {
                            let mut auto_views: Vec<Vec<u32>> = Vec::new();
                            let eff_views: &[Vec<u32>] = if shadow_views.is_empty()
                                && model::suffix::suffix_enabled()
                                && ids.len() >= 32
                            {
                                if let Ok(txt) = self.tok.decode(ids) {
                                    auto_views = model::suffix::build_shadow_texts(&txt)
                                        .into_iter()
                                        .filter_map(|s| self.tok.encode(&s).ok())
                                        .collect();
                                }
                                &auto_views
                            } else {
                                shadow_views
                            };
                            let use_mtp = q4.dflash2.is_none() && q4.has_mtp && *nd > 0 && q4.batch_m >= 2;
                            let prefix = q4.restore_prefix_or_reset(gpu, ids, use_mtp)?;
                            cached = prefix;
                            let suffix = &ids[prefix..];
                            let _ = q4.generate_stream_spec(
                                gpu,
                                Some(sc),
                                suffix,
                                max_new,
                                *nd,
                                sample,
                                prediction_tokens,
                                eff_views,
                                &mut s,
                            )?;
                        }
                        ModelGraph::Flint(fl) => {
                            let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
                            if greedy && model::suffix::suffix_enabled() {
                                fl.set_prediction_tokens(prediction_tokens);
                                if !shadow_views.is_empty() {
                                    fl.set_shadow_views(shadow_views.to_vec());
                                } else if ids.len() >= 32 {
                                    if let Ok(txt) = self.tok.decode(ids) {
                                        let views: Vec<Vec<u32>> = model::suffix::build_shadow_texts(&txt)
                                            .into_iter()
                                            .filter_map(|s| self.tok.encode(&s).ok())
                                            .collect();
                                        fl.set_shadow_views(views);
                                    }
                                }
                            }
                            let prefix = fl.restore_prefix_or_reset(gpu, ids)?;
                            cached = prefix;
                            let suffix = &ids[prefix..];
                            let _ = fl.generate_stream(gpu, suffix, max_new, sample, &mut s)?;
                        }
                        ModelGraph::Inkling(ig, dspark) => {
                            // Prefix restore/reset happens inside generate_stream(_spec).
                            // DSpark serves both greedy (argmax verify) and T > 0 (exact
                            // Leviathan/Chen rejection sampling) when the draft is present.
                            if let Some(ds) = dspark.as_mut() {
                                let _ = ig.generate_stream_spec(gpu, g, ds, ids, max_new, sample, &mut s)?;
                            } else {
                                let _ = ig.generate_stream(gpu, g, ids, max_new, sample, &mut s)?;
                            }
                            cached = ig.last_prefix_len();
                        }
                    }
                    let _ = sc;
                }
                #[cfg(feature = "cuda")]
                Backend::Cuda(runner) => {
                    let cuda_sc = sample.map(|(sc, seed)| {
                        (
                            cuda::CudaSampleCfg {
                                temp: sc.temp,
                                top_k: sc.top_k as usize,
                                top_p: sc.top_p,
                                min_p: sc.min_p,
                            },
                            seed,
                        )
                    });
                    let sc_ref = cuda_sc.as_ref().map(|(c, seed)| (c, *seed));
                    let _ = runner.chat_stream(ids, max_new, sc_ref, &mut s)?;
                    cached = runner.last_prefix_hit();
                }
                #[cfg(not(any(feature = "vulkan", feature = "cuda")))]
                _ => unreachable!(),
            }
            Ok((count, cached))
        }
    }

    pub fn render_chat(system: Option<&str>, messages: &[(String, String)]) -> String {
        Self::render_chat_effort(system, messages, None)
    }

    /// Non-echoed scaffold `render_chat_effort` appends after the `<|im_start|>assistant\n`
    /// header when thinking is disabled. History assistant turns render without it, so callers
    /// that anchor the prefix cache need this boundary to avoid collapsing the restored prefix.
    pub fn chat_effort_scaffold(reasoning_effort: Option<&str>) -> &'static str {
        if matches!(
            reasoning_effort.map(str::trim),
            Some("none") | Some("off") | Some("0") | Some("0.0")
        ) {
            "<think>\n</think>\n\n"
        } else {
            ""
        }
    }

    pub fn render_chat_effort(
        system: Option<&str>,
        messages: &[(String, String)],
        reasoning_effort: Option<&str>,
    ) -> String {
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
        for (role, content) in messages {
            s.push_str("<|im_start|>");
            s.push_str(role);
            s.push('\n');
            s.push_str(content);
            s.push_str("<|im_end|>\n");
        }
        s.push_str("<|im_start|>assistant\n");
        s.push_str(Self::chat_effort_scaffold(reasoning_effort));
        s
    }

    pub fn render_chat_flint(
        system: Option<&str>,
        messages: &[(String, String)],
        reasoning_effort: Option<&str>,
    ) -> String {
        let mut s = String::new();
        if let Some(sys) = system {
            s.push_str("<|system|>");
            s.push_str(sys);
        }
        for (role, content) in messages {
            match role.as_str() {
                "system" => { s.push_str("<|system|>"); s.push_str(content); }
                "developer" => { s.push_str("<|developer|>"); s.push_str(content); }
                "assistant" => { s.push_str("<|assistant|>"); s.push_str(content); }
                "tool" => { s.push_str("<|observation|><tool_response>"); s.push_str(content); s.push_str("</tool_response>"); }
                _ => { s.push_str("<|user|>"); s.push_str(content); }
            }
        }
        s.push_str("<|assistant|>");
        // Flint's generation prompt normally ends inside an open thinking block; the
        // non-thinking convention is an empty `<think></think>` pair (same rule as
        // `chat_effort_scaffold`, same prompt decisions.rs builds for Flint).
        if !Self::chat_effort_scaffold(reasoning_effort).is_empty() {
            s.push_str("<think></think>");
        }
        s
    }

    pub fn render_chat_inkling(system: Option<&str>, messages: &[(String, String)]) -> String {
        Self::render_chat_inkling_effort(system, messages, None)
    }

    pub fn render_chat_inkling_effort(
        system: Option<&str>,
        messages: &[(String, String)],
        reasoning_effort: Option<&str>,
    ) -> String {
        crate::inkling_chat::render_inkling_simple(system, messages, reasoning_effort)
    }

}

pub struct GenReq {
    pub messages: Vec<(String, String)>,
    pub system: Option<String>,
    pub max_new: usize,
    pub sample: Option<(SampleCfg, u64)>,
    pub stream: bool,
    pub reasoning_effort: Option<String>,
}

pub type SharedEngine = Arc<Mutex<Engine>>;

pub fn run_generation(
    engine: &SharedEngine,
    req: &GenReq,
    tx: tokio::sync::mpsc::UnboundedSender<u32>,
) -> Result<usize> {
    let mut eng = engine.lock().unwrap();
    let prompt = eng.render_for_model_effort(
        req.system.as_deref(),
        &req.messages,
        req.reasoning_effort.as_deref(),
    );
    let ids = eng.tok.encode(&prompt)?;
    let eos = eng.tok.eos();
    let thinking = !matches!(req.reasoning_effort.as_deref().map(str::trim), None | Some("none") | Some("0") | Some("0.0"));
    let extra = if thinking || eng.is_inkling() { Vec::new() } else { eng.extra_stops.clone() };
    let max = req.max_new;
    let sample = req.sample.as_ref().map(|(c, s)| (c, *s));
    eng.chat_tokens(&ids, max, sample, &mut |t| {
        if t == eos || extra.contains(&t) {
            return false;
        }
        tx.send(t).is_ok()
    })
}

pub struct QueuedGenReq {
    pub ids: Vec<u32>,
    /// Optional multimodal prompt: `(rendered_prompt_with_sentinels, raw_image_bytes_list)`.
    pub mm: Option<(String, Vec<Vec<u8>>)>,
    pub prediction_tokens: Option<Vec<u32>>,
    pub shadow_views: Vec<Vec<u32>>,
    pub prompt_hints: prefix_cache::PromptHints,
    pub cached_out: Option<Arc<std::sync::atomic::AtomicUsize>>,
    /// Real prompt token count once the worker knows it: the vision path replaces the HTTP
    /// handler's text-only estimate with `text chunk tokens + Σ image rows` before prefilling.
    pub prompt_tokens_out: Option<Arc<std::sync::atomic::AtomicUsize>>,
    pub prefix_report_out: Option<Arc<Mutex<Option<prefix_cache::PrefixReport>>>>,
    /// Worker-side generation failure, read by the HTTP handler after the token stream closes.
    pub error_out: Option<Arc<Mutex<Option<String>>>>,
    pub cancel: Arc<std::sync::atomic::AtomicBool>,
    pub enqueued_at: std::time::Instant,
    pub max_new: usize,
    pub sample: Option<(SampleCfg, u64)>,
    pub stops: Vec<u32>,
    pub tx: tokio::sync::mpsc::UnboundedSender<u32>,
}

fn set_gen_error(out: &Option<Arc<Mutex<Option<String>>>>, msg: &str) {
    if let Some(out) = out {
        *out.lock().unwrap() = Some(msg.to_string());
    }
}

fn log_prefix_enabled() -> bool {
    std::env::var("LUNATIC_LOG_PREFIX")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false)
}

/// Queue order (`LUNATIC_QUEUE`): `fifo` (default) or `sjf`, least uncached prefill first. The server runs one
/// request at a time on Metal Qwen4, so a short tool return otherwise waits behind every earlier request's whole
/// prefill and decode. Ranking only reorders; it never changes a request's tokens. Optional
/// `LUNATIC_QUEUE_MAX_WAIT_SECS` bounds how long a large cold request can wait under a continuous stream of short turns.
pub fn queue_policy_sjf() -> bool {
    std::env::var("LUNATIC_QUEUE")
        .map(|v| v.eq_ignore_ascii_case("sjf"))
        .unwrap_or(false)
}

fn queue_max_wait() -> Option<std::time::Duration> {
    std::env::var("LUNATIC_QUEUE_MAX_WAIT_SECS")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|&s| s.is_finite() && s > 0.0)
        .map(std::time::Duration::from_secs_f64)
}

/// Split a rendered multimodal prompt into `n_images + 1` text parts around genuine
/// `IMAGE_SENTINEL` placeholders. A mismatch means the renderer and the image list disagree;
/// erroring keeps user text intact and prevents placing image embeddings inside the assistant
/// prefill.
fn split_image_sentinel_parts<'a>(prompt: &'a str, n_images: usize) -> Result<Vec<&'a str>> {
    let parts: Vec<&str> = prompt.split(IMAGE_SENTINEL).collect();
    if parts.len() != n_images + 1 {
        bail!(
            "rendered prompt has {} image marker(s) for {n_images} supplied image(s)",
            parts.len() - 1
        );
    }
    Ok(parts)
}

/// Publish a request's prefix outcome and mirror it to the opt-in stderr log line.
fn publish_prefix_report(
    tok: &Tokenizer,
    report: prefix_cache::PrefixReport,
    report_out: &Option<Arc<Mutex<Option<prefix_cache::PrefixReport>>>>,
) {
    if log_prefix_enabled() {
        eprintln!(
            "{}",
            report.format_log_line(|ids| tok.decode(ids).unwrap_or_default())
        );
    }
    if let Some(ref out) = report_out {
        *out.lock().unwrap() = Some(report);
    }
}

/// Step constant the cuda c=1 samplers advance by between sampling calls (`next_seed` in the
/// engine, and the `+ 0x9E37...` the GPU sampler adds inside each call). Batched decode advances
/// each slot's seed by the same constant so an explicit client seed yields the same sequence
/// regardless of slot index or arrival order.
#[cfg(feature = "cuda")]
const BATCH_SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// A batched request never consults the prefix cache (its KV lives in the multi-slot pool, not the
/// single-slot arena the cache anchors into), so `cached_tokens = 0` is truthful and the outcome
/// is attributed as `disabled` at admit time, before the handler can read the report.
fn publish_batched_disabled_prefix(tok: &Tokenizer, req: &QueuedGenReq) {
    publish_prefix_report(
        tok,
        prefix_cache::PrefixReport::disabled(req.ids.len()),
        &req.prefix_report_out,
    );
}

/// Index of the request to run next: the least uncached work, ties to the earliest queued.
pub fn pick_next(uncached: &[usize]) -> Option<usize> {
    uncached.iter().enumerate().min_by_key(|(i, u)| (**u, *i)).map(|(i, _)| i)
}

/// Index of the request to run next with an optional `max_wait` starvation bound: if any queued request has
/// waited at least `max_wait`, promote the earliest-queued overdue request; otherwise run `pick_next(uncached)`.
pub fn pick_next_aged(
    uncached: &[usize],
    waited: &[std::time::Duration],
    max_wait: Option<std::time::Duration>,
) -> Option<usize> {
    if let Some(mw) = max_wait {
        if let Some(i) = waited.iter().take(uncached.len()).position(|&w| w >= mw) {
            return Some(i);
        }
    }
    pick_next(uncached)
}

/// Pop the next live request: drops already-cancelled/disconnected entries first, then pops the front (FIFO)
/// or under `sjf` the one with the least uncached prefill (honoring `LUNATIC_QUEUE_MAX_WAIT_SECS` if set).
/// Multimodal requests keep FIFO order when at the front and rank last behind text requests otherwise.
fn pop_next(eng: &Engine, queue: &Mutex<std::collections::VecDeque<QueuedGenReq>>, sjf: bool) -> Option<QueuedGenReq> {
    let mut q = queue.lock().unwrap();
    q.retain(|r| !r.tx.is_closed() && !r.cancel.load(std::sync::atomic::Ordering::Acquire));
    if !sjf || q.len() < 2 {
        return q.pop_front();
    }
    let now = std::time::Instant::now();
    let uncached: Vec<usize> = q
        .iter()
        .map(|r| if r.mm.is_some() { usize::MAX } else { eng.uncached_tokens(&r.ids) })
        .collect();
    let waited: Vec<std::time::Duration> = q
        .iter()
        .map(|r| now.saturating_duration_since(r.enqueued_at))
        .collect();
    let i = pick_next_aged(&uncached, &waited, queue_max_wait())?;
    q.remove(i)
}

/// Drain `queue` continuously:
/// - Single request alone -> runs full single-stream `chat_tokens` (adaptive DSpark + PLD!).
/// - 2..=N concurrent requests -> packs them into `InklingGpu`'s multi-slot continuous batcher
///   (ragged INT8-WMMA prefill + lockstep B=2..64 decode)!
pub fn drain_generation_queue(
    engine: &SharedEngine,
    queue: &Mutex<std::collections::VecDeque<QueuedGenReq>>,
) {
    loop {
        // Brief coalescing window when idle so simultaneous client bursts (c4/c8/c32) batch together
        let init_len = { queue.lock().unwrap().len() };
        if init_len == 0 {
            break;
        }
        let mut eng = engine.lock().unwrap();
        let max_slots = match &eng.backend {
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { graph: ModelGraph::Inkling(ig, _), .. } => ig.n_seq_slots,
            #[cfg(feature = "cuda")]
            Backend::Cuda(runner) => runner.num_slots(),
            #[allow(unreachable_patterns)]
            _ => 1,
        };
        if max_slots > 1 && init_len < max_slots {
            drop(eng);
            let mut prev_len = init_len;
            let mut quiet_ticks = 0u32;
            for _ in 0..8 {
                std::thread::sleep(std::time::Duration::from_millis(2));
                let cur_len = queue.lock().unwrap().len();
                if cur_len >= max_slots {
                    break;
                }
                if cur_len == prev_len {
                    quiet_ticks += 1;
                    // Give a 2nd request up to 6 ms (`3` ticks) to finish TCP accept, then stop immediately if idle
                    let max_quiet = if cur_len <= 1 { 3 } else { 1 };
                    if quiet_ticks >= max_quiet {
                        break;
                    }
                } else {
                    quiet_ticks = 0;
                    prev_len = cur_len;
                }
            }
            eng = engine.lock().unwrap();
        }

        // Single-request fast path: preserves full DSpark/MTP spec + prefix caching on `c = 1`.
        // On CUDA `--slots > 1` with `temp > 0`, only enter continuous batching early when `q_len == 1`
        // if there is no draft head AND no reusable cached prefix (never discard a prefix hit!).
        let (q_len, has_queued_mm, front_is_sampled_cuda, front_is_sampled_inkling) = {
            let mut q = queue.lock().unwrap();
            // Drop dead (disconnected/cancelled) entries before counting so a lone live request
            // is not pushed into the multi-slot batcher by a stale entry.
            q.retain(|r| !r.tx.is_closed() && !r.cancel.load(std::sync::atomic::Ordering::Acquire));
            // Any queued multimodal request, not just the head: the multi-slot batcher prefills
            // text ids only, so one behind a text request would lose its image payload.
            let is_mm = q.iter().any(|r| r.mm.is_some());
            let sampled_cuda = {
                #[cfg(feature = "cuda")]
                {
                    matches!(&eng.backend, Backend::Cuda(_))
                        && max_slots > 1
                        && !eng.has_draft()
                        && q.front().is_some_and(|r| {
                            r.sample.is_some() && eng.reusable_prefix_len(&r.ids) == 0
                        })
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            };
            // The Vulkan Inkling multi-slot arm is argmax-only; sampled requests must take the
            // c=1 fast path that honors temperature/top_p/top_k/min_p/seed.
            let sampled_inkling = {
                #[cfg(feature = "vulkan")]
                {
                    matches!(&eng.backend, Backend::Vulkan { graph: ModelGraph::Inkling(..), .. })
                        && q.front().is_some_and(|r| r.sample.is_some())
                }
                #[cfg(not(feature = "vulkan"))]
                {
                    false
                }
            };
            (q.len(), is_mm, sampled_cuda, sampled_inkling)
        };
        if q_len == 0 {
            break;
        }
        if has_queued_mm || max_slots <= 1 || front_is_sampled_inkling || (q_len == 1 && !front_is_sampled_cuda) {
            let Some(item) = pop_next(&eng, queue, queue_policy_sjf() && !has_queued_mm) else { continue };
            if item.tx.is_closed() || item.cancel.load(std::sync::atomic::Ordering::Acquire) {
                continue;
            }
            #[cfg(feature = "vulkan")]
            if let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. } = &mut eng.backend {
                q4.set_cancel_flag(Some(item.cancel.clone()));
            }
            let sample_ref = item.sample.as_ref().map(|(c, s)| (c, *s));
            let stops = item.stops;
            let tx = item.tx;
            let cancel = item.cancel;
            if let Some((prompt_str, img_bytes_list)) = item.mm {
                // Provisional disabled report (text-only token estimate) until the worker tokenizes
                // the multimodal chunks and publishes the exact count below.
                if let Some(ref rep_out) = item.prefix_report_out {
                    *rep_out.lock().unwrap() =
                        Some(prefix_cache::PrefixReport::disabled(item.ids.len()));
                }
                let res = (|| -> Result<usize> {
                    let mut enc_imgs = Vec::with_capacity(img_bytes_list.len());
                    for b in &img_bytes_list {
                        if tx.is_closed() || cancel.load(std::sync::atomic::Ordering::Acquire) {
                            bail!("client disconnected before image encoding completed");
                        }
                        enc_imgs.push(eng.encode_image_bytes(b)?);
                    }
                    let chunks = eng.split_prompt_with_images(&prompt_str, enc_imgs.len())?;
                    // `item.ids` is the sentinel-stripped text encode; the prefill also carries
                    // the per-image delimiter tokens and one row per encoded image, so report the
                    // count the engine will actually run instead of that estimate.
                    let prompt_toks: usize = chunks.iter().map(|c| c.len()).sum::<usize>()
                        + enc_imgs.iter().map(|i| i.n_tokens).sum::<usize>();
                    if let Some(ref p_out) = item.prompt_tokens_out {
                        p_out.store(prompt_toks, std::sync::atomic::Ordering::Release);
                    }
                    // Multimodal is a prefix-cache bypass; publish the disabled report and the
                    // LUNATIC_LOG_PREFIX line here because streaming responses have no header
                    // channel of their own for it.
                    publish_prefix_report(
                        &eng.tok,
                        prefix_cache::PrefixReport::disabled(prompt_toks),
                        &item.prefix_report_out,
                    );
                    eng.chat_tokens_mm(&chunks, &enc_imgs, item.max_new, sample_ref, &mut |t| {
                        if stops.contains(&t) || cancel.load(std::sync::atomic::Ordering::Acquire) {
                            return false;
                        }
                        if tx.send(t).is_err() {
                            cancel.store(true, std::sync::atomic::Ordering::Release);
                            return false;
                        }
                        true
                    })
                })();
                #[cfg(feature = "vulkan")]
                if let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. } = &mut eng.backend {
                    q4.set_cancel_flag(None);
                }
                if let Err(e) = res {
                    let msg = format!("{e:#}");
                    if !cancel.load(std::sync::atomic::Ordering::Acquire) && !tx.is_closed() {
                        eprintln!("multimodal chat error: {msg}");
                    }
                    set_gen_error(&item.error_out, &msg);
                }
                continue;
            }
            eng.set_prompt_hints(item.prompt_hints);
            match eng.chat_tokens_with_opts(
                &item.ids,
                item.max_new,
                sample_ref,
                item.prediction_tokens.as_deref(),
                &item.shadow_views,
                &mut |t| {
                    if stops.contains(&t) || cancel.load(std::sync::atomic::Ordering::Acquire) {
                        return false;
                    }
                    if tx.send(t).is_err() {
                        cancel.store(true, std::sync::atomic::Ordering::Release);
                        return false;
                    }
                    true
                },
            ) {
                Ok((_, cached)) => {
                    if let Some(ref c_out) = item.cached_out {
                        c_out.store(cached, std::sync::atomic::Ordering::Release);
                    }
                    let report = eng.last_prefix_report(item.ids.len());
                    if log_prefix_enabled() {
                        let tok = &eng.tok;
                        eprintln!(
                            "{}",
                            report.format_log_line(|ids| tok.decode(ids).unwrap_or_default())
                        );
                    }
                    if let Some(ref rep_out) = item.prefix_report_out {
                        *rep_out.lock().unwrap() = Some(report);
                    }
                }
                Err(e) => {
                    let msg = format!("{e:#}");
                    if !cancel.load(std::sync::atomic::Ordering::Acquire) && !tx.is_closed() {
                        eprintln!("chat generation error: {msg}");
                    }
                    set_gen_error(&item.error_out, &msg);
                }
            }
            #[cfg(feature = "vulkan")]
            if let Backend::Vulkan { graph: ModelGraph::Qwen4(q4, _), .. } = &mut eng.backend {
                q4.set_cancel_flag(None);
            }
            continue;
        }

        // Multi-slot continuous batching path for InklingGpu!
        let eng_tok = eng.tok.clone();
        #[cfg(feature = "vulkan")]
        if let Backend::Vulkan { gpu, graph: ModelGraph::Inkling(ig, _), .. } = &mut eng.backend {
            struct SlotState {
                slot: usize,
                cur_tok: u32,
                pos: u32,
                emitted: usize,
                max_new: usize,
                stops: Vec<u32>,
                error_out: Option<Arc<Mutex<Option<String>>>>,
                tx: tokio::sync::mpsc::UnboundedSender<u32>,
            }
            let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
            let mut active: Vec<SlotState> = Vec::with_capacity(max_slots);

            loop {
                // Admit any waiting greedy requests into free slots & ragged-prefill them together!
                let mut to_admit: Vec<(usize, QueuedGenReq)> = Vec::new();
                {
                    let mut q = queue.lock().unwrap();
                    while !free_slots.is_empty() && !q.is_empty() {
                        // This arm decodes greedily (kernels are argmax-only): leave sampled
                        // requests queued for the c=1 fast path instead of dropping them.
                        if q.front().is_some_and(|r| r.sample.is_some()) {
                            break;
                        }
                        // Ragged prefill carries text ids only; a multimodal request needs the
                        // c=1 image path, so leave it (and everything behind it) queued.
                        if q.front().is_some_and(|r| r.mm.is_some()) {
                            break;
                        }
                        let req = q.pop_front().unwrap();
                        if req.tx.is_closed() || req.cancel.load(std::sync::atomic::Ordering::Acquire) {
                            continue;
                        }
                        if req.ids.is_empty() || req.max_new == 0 || req.ids.len() as u32 >= ig.ctx {
                            set_gen_error(
                                &req.error_out,
                                &format!(
                                    "prompt length {} / max_new {} cannot be admitted to a batched slot (ctx {})",
                                    req.ids.len(),
                                    req.max_new,
                                    ig.ctx
                                ),
                            );
                            continue;
                        }
                        publish_batched_disabled_prefix(eng_tok.as_ref(), &req);
                        let sl = free_slots.pop().unwrap();
                        to_admit.push((sl, req));
                    }
                }

                if !to_admit.is_empty() {
                    let mut ok = true;
                    for &(sl, _) in &to_admit {
                        if let Err(e) = ig.reset_seq_slot(gpu, sl) {
                            let msg = format!("{e:#}");
                            eprintln!("reset_seq_slot failed: {msg}");
                            for (_, req) in &to_admit {
                                set_gen_error(&req.error_out, &msg);
                            }
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        let pairs: Vec<(usize, &[u32])> = to_admit.iter().map(|(sl, r)| (*sl, r.ids.as_slice())).collect();
                        match ig.prefill_ragged_slots(gpu, &pairs) {
                            Ok((first_toks, _)) => {
                                if first_toks.len() != to_admit.len() {
                                    let msg = format!(
                                        "prefill_ragged_slots returned {} token(s) for {} request(s)",
                                        first_toks.len(),
                                        to_admit.len()
                                    );
                                    for (sl, req) in &to_admit {
                                        set_gen_error(&req.error_out, &msg);
                                        free_slots.push(*sl);
                                    }
                                } else {
                                    for ((sl, req), tok0) in to_admit.into_iter().zip(first_toks) {
                                        if req.stops.contains(&tok0) || !req.tx.send(tok0).is_ok() || req.max_new <= 1 {
                                            free_slots.push(sl);
                                        } else {
                                            active.push(SlotState {
                                                slot: sl,
                                                cur_tok: tok0,
                                                pos: req.ids.len() as u32,
                                                emitted: 1,
                                                max_new: req.max_new,
                                                stops: req.stops,
                                                error_out: req.error_out,
                                                tx: req.tx,
                                            });
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                // Fail only the requests being admitted; already-active slots run on
                                // step_decode_slots (which surfaces its own errors if the device is
                                // genuinely broken).
                                let msg = format!("{e:#}");
                                eprintln!("prefill_ragged_slots failed: {msg}");
                                for (_, req) in &to_admit {
                                    set_gen_error(&req.error_out, &msg);
                                }
                                for (sl, _) in &to_admit {
                                    free_slots.push(*sl);
                                }
                            }
                        }
                    }
                }

                if active.is_empty() {
                    break;
                }

                let step_in: Vec<(usize, u32, u32)> = active.iter().map(|s| (s.slot, s.cur_tok, s.pos)).collect();
                let preds = match ig.step_decode_slots(gpu, &step_in) {
                    Ok((p, _)) => p,
                    Err(e) => {
                        let msg = format!("{e:#}");
                        eprintln!("step_decode_slots failed: {msg}");
                        for st in &active {
                            set_gen_error(&st.error_out, &msg);
                        }
                        break;
                    }
                };

                let mut next_active = Vec::with_capacity(active.len());
                for (mut st, tok) in active.into_iter().zip(preds) {
                    st.pos += 1;
                    if st.stops.contains(&tok) || !st.tx.send(tok).is_ok() {
                        free_slots.push(st.slot);
                        continue;
                    }
                    st.emitted += 1;
                    if st.emitted >= st.max_new || st.pos + 1 >= ig.ctx {
                        free_slots.push(st.slot);
                        continue;
                    }
                    st.cur_tok = tok;
                    next_active.push(st);
                }
                active = next_active;
            }
            continue;
        }

        // Multi-slot continuous batching path for `InklingCuda` (`--slots 2..64`, greedy & stochastic sampling)!
        #[cfg(feature = "cuda")]
        #[allow(irrefutable_let_patterns)]
        if let Backend::Cuda(runner) = &mut eng.backend {
            struct CudaSlotState {
                slot: usize,
                cur_tok: u32,
                pos: usize,
                emitted: usize,
                max_new: usize,
                sample: Option<(cuda::CudaSampleCfg, u64)>,
                stops: Vec<u32>,
                error_out: Option<Arc<Mutex<Option<String>>>>,
                tx: tokio::sync::mpsc::UnboundedSender<u32>,
            }
            let slot_ctx_cap = runner.slot_ctx_cap();
            let mut free_slots: Vec<usize> = (0..max_slots).rev().collect();
            let mut active: Vec<CudaSlotState> = Vec::with_capacity(max_slots);
            let mut spec_cooldown: usize = 0;
            let mut spec_low_streak: usize = 0;

            loop {
                let mut to_admit: Vec<(usize, QueuedGenReq)> = Vec::new();
                {
                    let mut q = queue.lock().unwrap();
                    while !free_slots.is_empty() && !q.is_empty() {
                        // Ragged prefill carries text ids only; a multimodal request needs the
                        // c=1 image path, so leave it (and everything behind it) queued.
                        if q.front().is_some_and(|r| r.mm.is_some()) {
                            break;
                        }
                        let req = q.pop_front().unwrap();
                        if req.tx.is_closed() || req.cancel.load(std::sync::atomic::Ordering::Acquire) {
                            continue;
                        }
                        if req.ids.is_empty() || req.max_new == 0 || req.ids.len() >= slot_ctx_cap {
                            set_gen_error(
                                &req.error_out,
                                &format!(
                                    "prompt length {} / max_new {} cannot be admitted to a batched slot (slot_ctx_cap {})",
                                    req.ids.len(),
                                    req.max_new,
                                    slot_ctx_cap
                                ),
                            );
                            continue;
                        }
                        publish_batched_disabled_prefix(eng_tok.as_ref(), &req);
                        let sl = free_slots.pop().unwrap();
                        to_admit.push((sl, req));
                    }
                }

                if !to_admit.is_empty() {
                    let mut ok = true;
                    for &(sl, _) in &to_admit {
                        if let Err(e) = runner.reset_seq_slot(sl) {
                            let msg = format!("{e:#}");
                            eprintln!("cuda reset_seq_slot({sl}) failed: {msg}");
                            for (_, req) in &to_admit {
                                set_gen_error(&req.error_out, &msg);
                            }
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        // Pass the client seed unchanged so the batched prefill sampler gets the
                        // same first seed as the c=1 path; slot/arrival jitter broke explicit-seed
                        // reproducibility. Each later step advances by `BATCH_SEED_STEP` below.
                        let admit_samples: Vec<Option<(cuda::CudaSampleCfg, u64)>> = to_admit
                            .iter()
                            .map(|(_, r)| {
                                r.sample.as_ref().map(|(c, seed)| {
                                    (
                                        cuda::CudaSampleCfg {
                                            temp: c.temp,
                                            top_k: c.top_k as usize,
                                            top_p: c.top_p,
                                            min_p: c.min_p,
                                        },
                                        *seed,
                                    )
                                })
                            })
                            .collect();
                        let prefill_res = {
                            let req_views: Vec<(usize, &[u32], Option<(cuda::CudaSampleCfg, u64)>)> = to_admit
                                .iter()
                                .zip(&admit_samples)
                                .map(|((sl, r), cs)| (*sl, r.ids.as_slice(), *cs))
                                .collect();
                            runner.prefill_ragged_slots(&req_views)
                        };
                        match prefill_res {
                            Ok(first_toks) => {
                                if first_toks.len() != to_admit.len() {
                                    let msg = format!(
                                        "cuda prefill_ragged_slots returned {} token(s) for {} request(s)",
                                        first_toks.len(),
                                        to_admit.len()
                                    );
                                    for (sl, req) in &to_admit {
                                        set_gen_error(&req.error_out, &msg);
                                        free_slots.push(*sl);
                                    }
                                } else {
                                    for (((sl, req), tok0), cs) in
                                        to_admit.into_iter().zip(first_toks).zip(admit_samples)
                                    {
                                        if req.stops.contains(&tok0) || req.tx.send(tok0).is_err() || req.max_new <= 1 {
                                            free_slots.push(sl);
                                        } else {
                                            let next_cs = cs.map(|(cfg, s)| (cfg, s.wrapping_add(BATCH_SEED_STEP)));
                                            active.push(CudaSlotState {
                                                slot: sl,
                                                cur_tok: tok0,
                                                pos: req.ids.len(),
                                                emitted: 1,
                                                max_new: req.max_new,
                                                sample: next_cs,
                                                stops: req.stops,
                                                error_out: req.error_out,
                                                tx: req.tx,
                                            });
                                        }
                                    }
                                }
                            }
                            Err(e) => {
                                // Fail only the requests being admitted; already-active slots keep
                                // stepping and surface their own errors if the device is broken.
                                let msg = format!("{e:#}");
                                eprintln!("cuda prefill_ragged_slots failed: {msg}");
                                for (_, req) in &to_admit {
                                    set_gen_error(&req.error_out, &msg);
                                }
                                for (sl, _) in &to_admit {
                                    free_slots.push(*sl);
                                }
                            }
                        }
                    }
                }

                if active.is_empty() {
                    break;
                }

                let b_slots: Vec<usize> = active.iter().map(|s| s.slot).collect();
                let b_toks: Vec<u32> = active.iter().map(|s| s.cur_tok).collect();
                let b_pos: Vec<usize> = active.iter().map(|s| s.pos).collect();
                let b_samp: Vec<Option<(cuda::CudaSampleCfg, u64)>> = active.iter().map(|s| s.sample).collect();
                let all_greedy = b_samp.iter().all(|s| s.is_none_or(|(c, _)| c.temp <= 0.0));

                if all_greedy && spec_cooldown == 0 && runner.can_batched_spec(&b_slots, &b_pos) {
                    let multi_preds = match runner.step_batched_spec_slots(&b_slots, &b_toks, &b_pos) {
                        Ok(p) => p,
                        Err(e) => {
                            let msg = format!("{e:#}");
                            eprintln!("cuda step_batched_spec_slots failed: {msg}");
                            for st in &active {
                                set_gen_error(&st.error_out, &msg);
                            }
                            break;
                        }
                    };
                    let tot_prod: usize = multi_preds.iter().map(|v| v.len()).sum();
                    if tot_prod * 10 < multi_preds.len() * 19 {
                        spec_low_streak += 1;
                        if spec_low_streak >= 3 {
                            spec_cooldown = 16;
                            spec_low_streak = 0;
                        }
                    } else {
                        spec_low_streak = 0;
                    }
                    let mut next_active = Vec::with_capacity(active.len());
                    for (mut st, toks) in active.into_iter().zip(multi_preds) {
                        let mut done = false;
                        for tok in toks {
                            st.pos += 1;
                            if st.stops.contains(&tok) || st.tx.send(tok).is_err() {
                                done = true;
                                break;
                            }
                            st.emitted += 1;
                            st.cur_tok = tok;
                            if st.emitted >= st.max_new || st.pos + 1 >= slot_ctx_cap {
                                done = true;
                                break;
                            }
                        }
                        if done {
                            free_slots.push(st.slot);
                        } else {
                            next_active.push(st);
                        }
                    }
                    active = next_active;
                    continue;
                }

                spec_cooldown = spec_cooldown.saturating_sub(1);
                let preds = match runner.step_batched_slots(&b_slots, &b_toks, &b_pos, &b_samp) {
                    Ok(p) => p,
                    Err(e) => {
                        let msg = format!("{e:#}");
                        eprintln!("cuda step_batched_slots failed: {msg}");
                        for st in &active {
                            set_gen_error(&st.error_out, &msg);
                        }
                        break;
                    }
                };

                let mut next_active = Vec::with_capacity(active.len());
                for (mut st, tok) in active.into_iter().zip(preds) {
                    st.pos += 1;
                    if st.stops.contains(&tok) || st.tx.send(tok).is_err() {
                        free_slots.push(st.slot);
                        continue;
                    }
                    st.emitted += 1;
                    if st.emitted >= st.max_new || st.pos + 1 >= slot_ctx_cap {
                        free_slots.push(st.slot);
                        continue;
                    }
                    st.cur_tok = tok;
                    if let Some((_, ref mut seed)) = st.sample {
                        *seed = seed.wrapping_add(BATCH_SEED_STEP);
                    }
                    next_active.push(st);
                }
                active = next_active;
            }
        }
        let _ = &eng_tok;
    }
}

#[cfg(test)]
mod queue_order_tests {
    use super::{
        escape_literal_sentinels, pick_next, pick_next_aged, split_image_sentinel_parts,
        IMAGE_SENTINEL, IMAGE_SENTINEL_TEXT,
    };
    use std::time::Duration;

    #[test]
    fn least_uncached_goes_first() {
        assert_eq!(pick_next(&[30_000, 1_200, 9_000]), Some(1));
    }

    #[test]
    fn ties_go_to_the_earliest_queued() {
        assert_eq!(pick_next(&[500, 500, 800]), Some(0));
    }

    #[test]
    fn empty_queue_picks_nothing() {
        assert_eq!(pick_next(&[]), None);
    }

    #[test]
    fn max_wait_promotes_earliest_overdue_request() {
        let uncached = [33_000, 800, 1_500];
        let waited = [Duration::from_secs(125), Duration::from_secs(2), Duration::from_secs(130)];
        assert_eq!(pick_next_aged(&uncached, &waited, None), Some(1));
        assert_eq!(pick_next_aged(&uncached, &waited, Some(Duration::from_secs(180))), Some(1));
        assert_eq!(pick_next_aged(&uncached, &waited, Some(Duration::from_secs(120))), Some(0));
    }

    #[test]
    fn literal_sentinel_escape_preserves_user_text() {
        let s = format!("before {IMAGE_SENTINEL} after");
        let e = escape_literal_sentinels(&s);
        assert_eq!(e.matches(IMAGE_SENTINEL).count(), 0);
        assert!(e.contains("before") && e.contains("after"));
        assert!(e.contains(IMAGE_SENTINEL_TEXT));
    }

    #[test]
    fn split_image_sentinel_parts_requires_exact_count_and_keeps_text() {
        let prompt = format!("a{IMAGE_SENTINEL}b");
        let parts = split_image_sentinel_parts(&prompt, 1).unwrap();
        assert_eq!(parts, vec!["a", "b"]);
        // A mismatch fails closed instead of deleting sentinel-like text or splicing an image
        // after the generation header.
        let extra = format!("a{IMAGE_SENTINEL}b{IMAGE_SENTINEL}c");
        assert!(split_image_sentinel_parts(&extra, 1).is_err());
        assert!(split_image_sentinel_parts(&prompt, 0).is_err());
    }
}
